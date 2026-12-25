"""Run our tracker on MOT17 -FRCNN detections and score with TrackEval.

Strict sequence separation:
    --split tune  -> MOT17-09-FRCNN, MOT17-11-FRCNN (safe for tuning)
    --split test  -> MOT17-04-FRCNN, MOT17-13-FRCNN (run ONLY after both versions are frozen)

Example:
    python eval/run_eval.py --split tune --mode baseline
    python eval/run_eval.py --split tune --mode cmc
"""

from __future__ import annotations

import argparse
import configparser
import json
import sys
import time
from pathlib import Path

import numpy as np

# Compatibility shim so unmodified TrackEval runs on NumPy >= 1.24 (Python 3.12).
for _alias, _target in (("float", float), ("int", int), ("bool", bool)):
    if not hasattr(np, _alias):
        setattr(np, _alias, _target)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "TrackEval"))

from tracker import TrackConfig, Tracker  # noqa: E402

TRAIN_DIR = ROOT / "data" / "train"
VIDEOS_DIR = ROOT / "data" / "videos"
OUTPUTS_DIR = ROOT / "eval" / "outputs"

SPLITS = {
    "tune": ["MOT17-09-FRCNN", "MOT17-11-FRCNN"],
    "test": ["MOT17-04-FRCNN", "MOT17-13-FRCNN"],
}


def read_seqinfo(seq_name: str) -> dict[str, str]:
    ini = TRAIN_DIR / seq_name / "seqinfo.ini"
    parser = configparser.ConfigParser()
    parser.read(ini)
    return dict(parser["Sequence"])


def load_detections(seq_name: str) -> dict[int, np.ndarray]:
    """Load MOT17 det.txt into {frame_idx (1-based): (N, 5) [x1, y1, x2, y2, conf]}."""
    det_path = TRAIN_DIR / seq_name / "det" / "det.txt"
    by_frame: dict[int, list[list[float]]] = {}
    with det_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            frame_id = int(float(parts[0]))
            x, y, w, h = (float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5]))
            conf = float(parts[6])
            by_frame.setdefault(frame_id, []).append([x, y, x + w, y + h, conf])
    return {k: np.asarray(v, dtype=np.float64) for k, v in by_frame.items()}


def run_sequence(
    seq_name: str,
    cfg: TrackConfig,
    mode: str,
    out_txt: Path,
    cmc_kwargs: dict | None = None,
) -> dict[str, float]:
    info = read_seqinfo(seq_name)
    fps = float(info["framerate"])
    seq_len = int(info["seqlength"])
    seq_w = int(info["imwidth"])
    seq_h = int(info["imheight"])
    dt = 1.0 / fps

    dets_by_frame = load_detections(seq_name)

    cap = None
    cmc = None
    if mode == "cmc":
        import cv2
        from tracker.cmc import AffineCMC

        video_path = VIDEOS_DIR / f"{seq_name}-raw.webm"
        if not video_path.exists():
            raise FileNotFoundError(f"Missing preview video: {video_path}")
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")
        vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        # Scale CMC translations from preview video coordinates -> seqinfo detection coordinates.
        cmc = AffineCMC(
            scale_x=(seq_w / vw) if vw else 1.0,
            scale_y=(seq_h / vh) if vh else 1.0,
            **(cmc_kwargs or {}),
        )

    tracker = Tracker(config=cfg, cmc=cmc)
    out_txt.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    lines: list[str] = []
    for frame_id in range(1, seq_len + 1):
        frame = None
        if cap is not None:
            ok, frame = cap.read()
            if not ok:
                frame = None

        dets = dets_by_frame.get(frame_id, np.zeros((0, 5), dtype=np.float64))
        outputs = tracker.update(dets, dt=dt, frame=frame)
        for trk in outputs:
            x1, y1, x2, y2 = trk.box
            w = max(x2 - x1, 0.0)
            h = max(y2 - y1, 0.0)
            lines.append(
                f"{frame_id},{trk.track_id},{x1:.2f},{y1:.2f},{w:.2f},{h:.2f},{trk.score:.4f},-1,-1,-1\n"
            )

    if cap is not None:
        cap.release()

    elapsed = time.perf_counter() - t0
    out_txt.write_text("".join(lines), encoding="utf-8")

    stats: dict[str, float] = {
        "frames": float(seq_len),
        "elapsed_s": elapsed,
        "ms_per_frame": (elapsed * 1000.0) / max(seq_len, 1),
    }
    if cmc is not None:
        stats["cmc_fallbacks"] = float(cmc.fallback_count)
        stats["cmc_calls"] = float(cmc.call_count)
    return stats


def score_with_trackeval(tracker_name: str, seq_names: list[str]) -> dict[str, dict[str, float]]:
    """Invoke TrackEval programmatically and return HOTA/IDF1/MOTA/IDSW per sequence."""
    import trackeval

    eval_config = trackeval.Evaluator.get_default_eval_config()
    eval_config["PRINT_RESULTS"] = False
    eval_config["PRINT_ONLY_COMBINED"] = False
    eval_config["PRINT_CONFIG"] = False
    eval_config["TIME_PROGRESS"] = False
    eval_config["OUTPUT_SUMMARY"] = False
    eval_config["OUTPUT_DETAILED"] = False
    eval_config["PLOT_CURVES"] = False
    eval_config["USE_PARALLEL"] = False
    eval_config["DISPLAY_LESS_PROGRESS"] = True

    dataset_config = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    dataset_config["GT_FOLDER"] = str(TRAIN_DIR)
    dataset_config["TRACKERS_FOLDER"] = str(OUTPUTS_DIR)
    dataset_config["TRACKERS_TO_EVAL"] = [tracker_name]
    dataset_config["BENCHMARK"] = "MOT17"
    dataset_config["SPLIT_TO_EVAL"] = "train"
    dataset_config["DO_PREPROC"] = True
    dataset_config["SEQ_INFO"] = {
        s: int(read_seqinfo(s)["seqlength"]) for s in seq_names
    }
    dataset_config["SKIP_SPLIT_FOL"] = True
    dataset_config["TRACKER_SUB_FOLDER"] = "data"
    dataset_config["PRINT_CONFIG"] = False

    metrics_config = {"METRICS": ["HOTA", "CLEAR", "Identity"], "THRESHOLD": 0.5, "PRINT_CONFIG": False}

    evaluator = trackeval.Evaluator(eval_config)
    dataset_list = [trackeval.datasets.MotChallenge2DBox(dataset_config)]
    metrics_list = [
        trackeval.metrics.HOTA(metrics_config),
        trackeval.metrics.CLEAR(metrics_config),
        trackeval.metrics.Identity(metrics_config),
    ]
    output_res, _ = evaluator.evaluate(dataset_list, metrics_list)
    seq_results = output_res["MotChallenge2DBox"][tracker_name]

    summary: dict[str, dict[str, float]] = {}
    for key in seq_names + ["COMBINED_SEQ"]:
        if key not in seq_results:
            continue
        ped = seq_results[key]["pedestrian"]
        summary[key] = {
            "HOTA": float(np.mean(ped["HOTA"]["HOTA"])) * 100.0,
            "IDF1": float(ped["Identity"]["IDF1"]) * 100.0,
            "MOTA": float(ped["CLEAR"]["MOTA"]) * 100.0,
            "IDSW": float(ped["CLEAR"]["IDSW"]),
            "DetA": float(np.mean(ped["HOTA"]["DetA"])) * 100.0,
            "AssA": float(np.mean(ped["HOTA"]["AssA"])) * 100.0,
        }
    return summary


def evaluate(
    split: str,
    mode: str,
    cfg: TrackConfig,
    cmc_kwargs: dict | None = None,
    tracker_name: str | None = None,
    verbose: bool = True,
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]]:
    seq_names = SPLITS[split]
    name = tracker_name or f"{mode}_{split}"
    out_dir = OUTPUTS_DIR / name / "data"

    run_stats: dict[str, dict[str, float]] = {}
    for seq in seq_names:
        run_stats[seq] = run_sequence(seq, cfg, mode, out_dir / f"{seq}.txt", cmc_kwargs=cmc_kwargs)

    scores = score_with_trackeval(name, seq_names)

    if verbose:
        print(f"\n=== {name} ({split}) | {cfg} | cmc={cmc_kwargs} ===")
        print(f"{'Sequence':<18} {'HOTA':>7} {'IDF1':>7} {'MOTA':>7} {'IDSW':>6} {'ms/fr':>7}")
        print("-" * 58)
        for seq in seq_names:
            m = scores[seq]
            ms = run_stats[seq]["ms_per_frame"]
            extra = ""
            if "cmc_fallbacks" in run_stats[seq]:
                fb = int(run_stats[seq]["cmc_fallbacks"])
                calls = int(run_stats[seq]["cmc_calls"])
                extra = f"  (cmc fallback {fb}/{calls})"
            print(
                f"{seq:<18} {m['HOTA']:7.2f} {m['IDF1']:7.2f} {m['MOTA']:7.2f} "
                f"{int(m['IDSW']):6d} {ms:7.2f}{extra}"
            )
        if "COMBINED_SEQ" in scores:
            c = scores["COMBINED_SEQ"]
            print("-" * 58)
            print(
                f"{'COMBINED':<18} {c['HOTA']:7.2f} {c['IDF1']:7.2f} {c['MOTA']:7.2f} "
                f"{int(c['IDSW']):6d}"
            )
    return scores, run_stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["tune", "test"], default="tune")
    parser.add_argument("--mode", choices=["baseline", "cmc"], default="baseline")
    parser.add_argument("--config", type=Path, help="Optional JSON file with frozen parameters.")
    parser.add_argument("--name", type=str, default=None)
    parser.add_argument("--iou", type=float, default=0.3)
    parser.add_argument("--min-hits", type=int, default=3)
    parser.add_argument("--max-lost", type=float, default=2.5)
    parser.add_argument("--det-conf", type=float, default=0.5)
    parser.add_argument("--min-inliers", type=int, default=15)
    parser.add_argument("--save-json", type=Path, default=None)
    args = parser.parse_args()

    if args.config is not None:
        raw = json.loads(args.config.read_text(encoding="utf-8"))
        cfg = TrackConfig(**raw["tracker"])
        cmc_kwargs = raw.get("cmc") if args.mode == "cmc" else None
    else:
        cfg = TrackConfig(
            iou_threshold=args.iou,
            min_hits=args.min_hits,
            max_lost_seconds=args.max_lost,
            det_conf_threshold=args.det_conf,
        )
        cmc_kwargs = {"min_inliers": args.min_inliers} if args.mode == "cmc" else None

    scores, stats = evaluate(args.split, args.mode, cfg, cmc_kwargs=cmc_kwargs, tracker_name=args.name)

    if args.save_json is not None:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        args.save_json.write_text(
            json.dumps(
                {
                    "split": args.split,
                    "mode": args.mode,
                    "tracker_config": cfg.__dict__,
                    "cmc_config": cmc_kwargs,
                    "scores": scores,
                    "run_stats": stats,
                },
                indent=2,
            ),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
