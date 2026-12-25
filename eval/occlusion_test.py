"""Controlled 2-second occlusion experiment for the CV-2 tracker.

Tests three scenarios with the frozen tracker configuration:
  1. Stationary target occluded for 2.0 s
  2. Constant-velocity moving target occluded for 2.0 s
  3. Target occluded past max_lost_seconds (control: should get a new ID)

Outputs JSON summary to eval/occlusion_results.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tracker import TrackConfig, Tracker, iou_matrix  # noqa: E402


def run_case(
    name: str,
    cfg: TrackConfig,
    vx_px_per_s: float,
    gap_seconds: float,
    fps: float = 30.0,
) -> dict:
    dt = 1.0 / fps
    tracker = Tracker(config=cfg)
    w, h = 60.0, 140.0
    x0, y0 = 200.0, 200.0

    # Warm up for 1.0 s so Kalman velocity estimate converges.
    warmup_frames = int(round(1.0 * fps))
    orig_id = None
    for k in range(warmup_frames):
        x = x0 + vx_px_per_s * (k * dt)
        dets = np.array([[x, y0, x + w, y0 + h, 0.95]], dtype=np.float64)
        out = tracker.update(dets, dt=dt)
        if out:
            orig_id = out[0].track_id

    gap_frames = int(round(gap_seconds * fps))
    for k in range(gap_frames):
        tracker.update(np.zeros((0, 5), dtype=np.float64), dt=dt)

    # Record predicted box and IoU against true reappearing position.
    t_reappear = (warmup_frames + gap_frames) * dt
    x_true = x0 + vx_px_per_s * t_reappear
    true_box = np.array([[x_true, y0, x_true + w, y0 + h]], dtype=np.float64)
    alive_before = len(tracker.tracks) > 0
    pred_iou = (
        float(iou_matrix(tracker.tracks[0].box_xyxy[None, :], true_box)[0, 0])
        if alive_before
        else 0.0
    )

    reappear_id = None
    for extra in range(cfg.min_hits):
        x = x0 + vx_px_per_s * (t_reappear + extra * dt)
        dets = np.array([[x, y0, x + w, y0 + h, 0.95]], dtype=np.float64)
        out = tracker.update(dets, dt=dt)
        if out:
            reappear_id = out[0].track_id
            break

    return {
        "scenario": name,
        "vx_px_per_s": vx_px_per_s,
        "gap_seconds": gap_seconds,
        "orig_id": orig_id,
        "reappear_id": reappear_id,
        "id_preserved": (orig_id is not None and orig_id == reappear_id),
        "track_alive_at_reappear": alive_before,
        "predicted_iou_at_reappear": round(pred_iou, 3),
    }


def main() -> None:
    cfg_path = ROOT / "eval" / "frozen_baseline.json"
    cfg = (
        TrackConfig(**json.loads(cfg_path.read_text(encoding="utf-8"))["tracker"])
        if cfg_path.exists()
        else TrackConfig()
    )
    results = [
        run_case("stationary_2s_gap", cfg, vx_px_per_s=0.0, gap_seconds=2.0),
        run_case("moving_60px_s_2s_gap", cfg, vx_px_per_s=60.0, gap_seconds=2.0),
        run_case(
            "moving_accel_miss_expired",
            cfg,
            vx_px_per_s=60.0,
            gap_seconds=cfg.max_lost_seconds + 0.5,
        ),
    ]
    out_path = ROOT / "eval" / "occlusion_results.json"
    out_path.write_text(json.dumps({"config": cfg.__dict__, "results": results}, indent=2), encoding="utf-8")

    print(f"Config: {cfg}")
    for r in results:
        print(
            f"- {r['scenario']}: preserved={r['id_preserved']} "
            f"(orig={r['orig_id']} -> new={r['reappear_id']}, "
            f"alive={r['track_alive_at_reappear']}, pred_iou={r['predicted_iou_at_reappear']})"
        )


if __name__ == "__main__":
    main()
