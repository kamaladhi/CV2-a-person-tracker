"""Benchmark tracker scaling (N=20 vs N=500), CMC, and CPU YOLO11n latency.

Writes JSON report to eval/benchmark_results.json for Scaling Questions 1 & 2.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tracker import KalmanBoxFilter, iou_matrix, match_detections  # noqa: E402
from tracker.cmc import AffineCMC  # noqa: E402


def _random_boxes(n: int, rng: np.random.Generator) -> np.ndarray:
    x1 = rng.uniform(0, 1800, size=n)
    y1 = rng.uniform(0, 960, size=n)
    w = rng.uniform(30, 80, size=n)
    h = rng.uniform(60, 180, size=n)
    return np.stack([x1, y1, x1 + w, y1 + h], axis=1)


def bench_tracker_n(n: int, repeats: int = 30) -> dict[str, float]:
    rng = np.random.default_rng(123)
    filters = [KalmanBoxFilter(b) for b in _random_boxes(n, rng)]
    tracks = _random_boxes(n, rng)
    dets = tracks + rng.normal(0, 3.0, size=tracks.shape)

    t_pred = 0.0
    t_iou = 0.0
    t_match = 0.0

    for _ in range(repeats):
        t0 = time.perf_counter()
        for kf in filters:
            kf.predict(1.0 / 30.0)
        t1 = time.perf_counter()
        _ = iou_matrix(tracks, dets)
        t2 = time.perf_counter()
        match_detections(tracks, dets, iou_threshold=0.3)
        t3 = time.perf_counter()
        t_pred += t1 - t0
        t_iou += t2 - t1
        t_match += t3 - t2

    scale = 1000.0 / repeats
    # match_detections includes iou_matrix internally, so subtract for Hungarian-only.
    iou_ms = t_iou * scale
    match_total_ms = t_match * scale
    return {
        "n_targets": n,
        "predict_ms": round(t_pred * scale, 4),
        "iou_matrix_ms": round(iou_ms, 4),
        "hungarian_only_ms": round(max(match_total_ms - iou_ms, 0.0), 4),
        "match_total_ms": round(match_total_ms, 4),
    }


def bench_cmc(repeats: int = 20) -> dict[str, float]:
    rng = np.random.default_rng(7)
    frame_a = rng.integers(0, 255, size=(540, 960, 3), dtype=np.uint8)
    frame_b = np.roll(frame_a, shift=5, axis=1)
    cmc = AffineCMC(scale_x=1.0, scale_y=1.0, min_inliers=15)
    t0 = time.perf_counter()
    for _ in range(repeats):
        cmc.estimate(frame_a, frame_b)
    ms = ((time.perf_counter() - t0) * 1000.0) / repeats
    return {"cmc_960x540_ms": round(ms, 3)}


def bench_detector_cpu(repeats: int = 20) -> dict[str, float] | None:
    model_path = ROOT / "models" / "yolo11n.onnx"
    if not model_path.exists():
        return None
    from service.detector import YOLO11ONNXDetector

    det = YOLO11ONNXDetector(model_path)
    dummy = np.random.default_rng(9).integers(0, 255, size=(720, 1280, 3), dtype=np.uint8)
    # Warm up ONNX Runtime thread pool.
    for _ in range(3):
        det.detect(dummy)
    t0 = time.perf_counter()
    for _ in range(repeats):
        det.detect(dummy)
    ms = ((time.perf_counter() - t0) * 1000.0) / repeats
    return {
        "yolo11n_onnx_cpu_ms_per_frame": round(ms, 2),
        "total_cpu_fps": round(1000.0 / ms, 2),
        "speedup_needed_for_40x15fps": round(600.0 * ms / 1000.0, 2),
    }


def main() -> None:
    n20 = bench_tracker_n(20, repeats=100)
    n500 = bench_tracker_n(500, repeats=15)
    cmc = bench_cmc(repeats=20)
    det_cpu = bench_detector_cpu(repeats=20)

    report = {
        "n20": n20,
        "n500": n500,
        "growth_factors": {
            "predict": round(n500["predict_ms"] / max(n20["predict_ms"], 1e-6), 1),
            "iou_matrix": round(n500["iou_matrix_ms"] / max(n20["iou_matrix_ms"], 1e-6), 1),
            "hungarian_only": round(n500["hungarian_only_ms"] / max(n20["hungarian_only_ms"], 1e-6), 1),
        },
        "cmc": cmc,
        "detector_cpu": det_cpu,
    }
    out_path = ROOT / "eval" / "benchmark_results.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
