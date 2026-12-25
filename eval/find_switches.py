"""Find real ID switches from MOT17 GT vs tracker predictions and render PNGs.

Saves side-by-side before/after images into docs/id_switches/ and writes a JSON
summary with frame numbers, GT ID, old/new predicted IDs, and IoU diagnostics.
"""

from __future__ import annotations

import argparse
import configparser
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tracker.association import iou_matrix  # noqa: E402

TRAIN_DIR = ROOT / "data" / "train"
VIDEOS_DIR = ROOT / "data" / "videos"
SWITCH_DIR = ROOT / "docs" / "id_switches"


def load_mot_file(path: Path, is_gt: bool) -> dict[int, list[tuple[int, np.ndarray]]]:
    data: dict[int, list[tuple[int, np.ndarray]]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            p = line.split(",")
            frame_id = int(float(p[0]))
            obj_id = int(float(p[1]))
            x, y, w, h = float(p[2]), float(p[3]), float(p[4]), float(p[5])
            if is_gt:
                mark = int(float(p[6]))
                cls = int(float(p[7]))
                vis = float(p[8])
                if mark == 0 or cls != 1 or vis <= 0.05:
                    continue
            data.setdefault(frame_id, []).append((obj_id, np.array([x, y, x + w, y + h], dtype=np.float64)))
    return data


def read_frame(video_path: Path, frame_id_1based: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(frame_id_1based - 1, 0))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Failed to read frame {frame_id_1based} from {video_path}")
    return frame


def read_seqinfo(seq_name: str) -> tuple[int, int]:
    parser = configparser.ConfigParser()
    parser.read(TRAIN_DIR / seq_name / "seqinfo.ini")
    s = parser["Sequence"]
    return int(s["imwidth"]), int(s["imheight"])


def draw_annotated(
    frame: np.ndarray,
    scale_x: float,
    scale_y: float,
    gt_box: np.ndarray | None,
    gt_id: int,
    preds: list[tuple[int, np.ndarray]],
    focus_pred_id: int | None,
    title: str,
) -> np.ndarray:
    img = frame.copy()
    if gt_box is not None:
        gx1, gy1, gx2, gy2 = [int(round(v)) for v in [gt_box[0] / scale_x, gt_box[1] / scale_y, gt_box[2] / scale_x, gt_box[3] / scale_y]]
        cv2.rectangle(img, (gx1, gy1), (gx2, gy2), (0, 220, 0), 2)
        cv2.putText(img, f"GT {gt_id}", (gx1, max(gy1 - 6, 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 0), 2)

    for pid, pbox in preds:
        color = (0, 60, 255) if pid == focus_pred_id else (255, 180, 0)
        thickness = 3 if pid == focus_pred_id else 1
        px1, py1, px2, py2 = [int(round(v)) for v in [pbox[0] / scale_x, pbox[1] / scale_y, pbox[2] / scale_x, pbox[3] / scale_y]]
        cv2.rectangle(img, (px1, py1), (px2, py2), color, thickness)
        if pid == focus_pred_id:
            cv2.putText(img, f"Pred ID {pid}", (px1, min(py2 + 18, img.shape[0] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    cv2.rectangle(img, (0, 0), (img.shape[1], 30), (15, 15, 15), -1)
    cv2.putText(img, title, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (240, 240, 240), 2)

    # Add a 3x zoomed inset around the focus GT box so tiny distant swaps are easy to see.
    if gt_box is not None:
        gx1, gy1, gx2, gy2 = [
            gt_box[0] / scale_x,
            gt_box[1] / scale_y,
            gt_box[2] / scale_x,
            gt_box[3] / scale_y,
        ]
        cx, cy = int(round(0.5 * (gx1 + gx2))), int(round(0.5 * (gy1 + gy2)))
        half = 45
        h_img, w_img = img.shape[:2]
        x1c, x2c = max(cx - half, 0), min(cx + half, w_img)
        y1c, y2c = max(cy - half, 0), min(cy + half, h_img)
        crop = img[y1c:y2c, x1c:x2c]
        if crop.size > 0:
            inset_sz = 180
            inset = cv2.resize(crop, (inset_sz, inset_sz), interpolation=cv2.INTER_NEAREST)
            cv2.rectangle(inset, (0, 0), (inset_sz - 1, inset_sz - 1), (255, 255, 255), 2)
            cv2.putText(inset, "Zoom", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            ox = w_img - inset_sz - 8
            oy = 38
            img[oy : oy + inset_sz, ox : ox + inset_sz] = inset
    return img


def find_switches(seq_name: str, pred_txt: Path, max_switches: int = 10) -> list[dict]:
    gt = load_mot_file(TRAIN_DIR / seq_name / "gt" / "gt.txt", is_gt=True)
    pred = load_mot_file(pred_txt, is_gt=False)

    last_match: dict[int, tuple[int, int, np.ndarray, np.ndarray]] = {}
    switches: list[dict] = []

    for frame_id in sorted(gt.keys()):
        gt_items = gt.get(frame_id, [])
        pred_items = pred.get(frame_id, [])
        if not gt_items or not pred_items:
            continue
        gt_boxes = np.stack([b for _, b in gt_items], axis=0)
        pred_boxes = np.stack([b for _, b in pred_items], axis=0)
        ious = iou_matrix(gt_boxes, pred_boxes)
        cost = 1.0 - ious
        cost[ious < 0.5] = 1e5
        r_idx, c_idx = linear_sum_assignment(cost)

        for r, c in zip(r_idx, c_idx):
            if ious[r, c] < 0.5:
                continue
            gid, gbox = gt_items[r]
            pid, pbox = pred_items[c]
            prev = last_match.get(gid)
            if prev is not None and prev[1] != pid:
                prev_frame, old_pid, prev_gbox, prev_pbox = prev
                switches.append(
                    {
                        "sequence": seq_name,
                        "gt_id": gid,
                        "before_frame": prev_frame,
                        "after_frame": frame_id,
                        "gap_frames": frame_id - prev_frame,
                        "old_pred_id": old_pid,
                        "new_pred_id": pid,
                        "after_iou": round(float(ious[r, c]), 3),
                        "before_gt_box": prev_gbox.tolist(),
                        "after_gt_box": gbox.tolist(),
                        "before_pred_box": prev_pbox.tolist(),
                        "after_pred_box": pbox.tolist(),
                    }
                )
            last_match[gid] = (frame_id, pid, gbox, pbox)

    # Prefer switches with short gaps (clearest visual evidence) and well-separated frames.
    switches.sort(key=lambda s: (s["gap_frames"], s["after_frame"]))
    chosen: list[dict] = []
    seen_gt: set[int] = set()
    for sw in switches:
        if sw["gt_id"] in seen_gt:
            continue
        chosen.append(sw)
        seen_gt.add(sw["gt_id"])
        if len(chosen) >= max_switches:
            break
    return chosen


def save_switch_image(sw: dict, pred_txt: Path, out_path: Path) -> None:
    seq_name = sw["sequence"]
    video_path = VIDEOS_DIR / f"{seq_name}-raw.webm"
    seq_w, seq_h = read_seqinfo(seq_name)
    pred_all = load_mot_file(pred_txt, is_gt=False)

    f_before = read_frame(video_path, sw["before_frame"])
    f_after = read_frame(video_path, sw["after_frame"])
    scale_x = seq_w / f_before.shape[1]
    scale_y = seq_h / f_before.shape[0]

    before_img = draw_annotated(
        f_before,
        scale_x,
        scale_y,
        np.array(sw["before_gt_box"]),
        sw["gt_id"],
        pred_all.get(sw["before_frame"], []),
        sw["old_pred_id"],
        f"BEFORE  f={sw['before_frame']}  GT {sw['gt_id']} -> Pred {sw['old_pred_id']}",
    )
    after_img = draw_annotated(
        f_after,
        scale_x,
        scale_y,
        np.array(sw["after_gt_box"]),
        sw["gt_id"],
        pred_all.get(sw["after_frame"], []),
        sw["new_pred_id"],
        f"AFTER   f={sw['after_frame']} (gap={sw['gap_frames']})  GT {sw['gt_id']} -> Pred {sw['new_pred_id']}",
    )

    combined = np.hstack([before_img, after_img])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), combined)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tracker", default="cmc_test", help="Folder name inside eval/outputs/")
    parser.add_argument("--seqs", nargs="+", default=["MOT17-13-FRCNN", "MOT17-04-FRCNN"])
    args = parser.parse_args()

    all_switches: list[dict] = []
    for seq in args.seqs:
        pred_txt = ROOT / "eval" / "outputs" / args.tracker / "data" / f"{seq}.txt"
        found = find_switches(seq, pred_txt, max_switches=5)
        all_switches.extend(found)

    picked = all_switches[:3]
    for i, sw in enumerate(picked, start=1):
        pred_txt = ROOT / "eval" / "outputs" / args.tracker / "data" / f"{sw['sequence']}.txt"
        out_png = SWITCH_DIR / f"switch_{i}.png"
        save_switch_image(sw, pred_txt, out_png)
        sw["image"] = f"docs/id_switches/switch_{i}.png"
        print(
            f"[saved] {out_png.name}: {sw['sequence']} GT={sw['gt_id']} "
            f"f={sw['before_frame']}->{sw['after_frame']} (gap={sw['gap_frames']}) "
            f"Pred {sw['old_pred_id']}->{sw['new_pred_id']}"
        )

    out_json = ROOT / "eval" / "id_switches.json"
    out_json.write_text(json.dumps(picked, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
