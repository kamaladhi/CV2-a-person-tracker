# CV-2: Keep the ID — Moving-Camera Person Tracker

A custom multi-object tracker (own NumPy constant-velocity Kalman filter + gated Hungarian IoU matching + 4-DOF affine camera motion correction) served behind a CPU-only FastAPI + Nginx web tool.

**Measured on:** `12th Gen Intel Core i5-12500H` (12 cores / 16 threads), `16 GB RAM`, `NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM)` (Docker runs **CPU-only**, targeting `≤ 8 GB RAM`), Windows 11, Python `3.12.9` / `3.11` (Docker), `onnxruntime`.

## Run It (One Command)

```bash
docker compose up --build
```

Open `http://localhost:8080`. Sample clips are included in `samples/` (`sample_good.mp4` and `sample_bad.txt`).

## Example API Calls

```bash
# 1. Readiness & tracker version
curl http://localhost:8080/health

# 2. Submit a clip (<= 20 s, <= 200 MB) -> returns job_id
curl -X POST http://localhost:8080/track -F "file=@samples/sample_good.mp4"

# 3. Poll progress, then read annotated video_url and track list
curl http://localhost:8080/track/<job_id>
```

Bad inputs return structured JSON errors (`400` wrong type / corrupt / audio-only / 0-frame / >20 s, `413` >200 MB, `404` unknown job ID).

## MOT17 Results (Blind Test Set)

> **Fairness note:** MOT17 scoring uses the provided `-FRCNN` detections (`data/train/`, not committed). The live web tool runs pretrained `YOLO11n-ONNX` (CPU) in front of the exact same tracker. Sequence split ([`SEQUENCES.md`](SEQUENCES.md)) was committed in `c1bbd8c` **before any tuning**: **Tune** = `09, 11` · **Test** = `04, 13`. Both baseline and CMC configs were frozen using **only** `09` and `11` (`eval/frozen_*.json`), then evaluated once on `04` and `13`.

| Version | Sequence | HOTA | IDF1 | MOTA | ID switches |
|---|---|---:|---:|---:|---:|
| Baseline | still (`MOT17-04-FRCNN`) | 54.22 | 63.28 | 53.99 | 23 |
| Baseline | moving (`MOT17-13-FRCNN`) | 38.10 | 47.39 | 44.12 | 334 |
| With CMC | still (`MOT17-04-FRCNN`) | **54.22** | **63.29** | **54.01** | **23** |
| With CMC | moving (`MOT17-13-FRCNN`) | **47.42** | **58.48** | **48.39** | **173** |

Frozen config: `iou_threshold=0.2, min_hits=2, max_lost_seconds=4.0, det_conf_threshold=0.4`, CMC `min_inliers=10, ransac_threshold=3.0, max_corners=300`.  
*(Note: MOT17 preview `.webm` videos are `960×540` — half of `seqinfo.ini`'s `1920×1080` — so `tracker/cmc.py` conjugates `S @ M @ S⁻¹` with `scale = 2.0`.)*

## One Decision and What It Cost

**Decision:** Add **4-DOF partial-affine CMC** (`cv2.estimateAffinePartial2D` with RANSAC, person boxes masked, applied to the Kalman state mean & covariance) before matching (`predict → CMC → match`).  
**What it bought:** On the unseen moving-bus sequence (`MOT17-13`), **IDF1 +11.09, HOTA +9.32, MOTA +4.27, ID switches 334 → 173 (−48.2%)**, with zero regression on still camera `MOT17-04`.  
**What it cost:** Tracker latency increased from `~1.6–2.5 ms/frame` to **`~12.3–14.6 ms/frame`** on CPU (still >65 fps), and CMC assumes static background corners exist (falls back cleanly to identity if `< min_inliers` or implausible motion).

## Evidence & Deep Dives

- **Three ID switches (before/after PNGs + exact code causes):** [`docs/id_switches.md`](docs/id_switches.md)
- **2-second occlusion analysis:** [`docs/occlusion.md`](docs/occlusion.md) (stationary 2 s: kept `IoU=1.000`; constant `60 px/s` 2 s: kept `IoU=0.939`; past `4.0 s` TTL: expired cleanly)
- **Scaling answers (with measured benchmarks):** [`docs/scaling_answers.md`](docs/scaling_answers.md)

## What Still Fails

1. **IoU-only association in crowds:** Without appearance cues, two overlapping pedestrians with a few pixels of jitter can still swap IDs (`MOT17-13` still has `173` switches).
2. **Distant/tiny targets & detector misses:** Small boxes (`~14–20 px` wide) suffer huge relative IoU drops from tiny jitter; `YOLO11n-ONNX` at `640` also misses small/occluded targets compared to larger detectors.
3. **Non-linear motion during long gaps:** Constant-velocity prediction drifts when someone turns or stops behind an occluder for 2+ seconds.
4. **Next steps:** Add a second-pass low-score association (ByteTrack style) and lightweight appearance embeddings for close crossings; add Mahalanobis/distance gating for low-FPS clips.

## AI Usage & Attribution

Full breakdown: [`AI_USAGE.md`](AI_USAGE.md). Uses pretrained **YOLO11n** (Ultralytics, AGPL-3.0, exported to `models/yolo11n.onnx` — no Ultralytics/PyTorch inside Docker), **TrackEval** (MIT, run with a 3-line NumPy ≥ 1.24 alias shim in `eval/run_eval.py`), **SciPy**, and **OpenCV**.
