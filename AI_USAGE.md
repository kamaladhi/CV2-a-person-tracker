# AI Usage & Third-Party Code Attribution

Per the CV-2 ground rules, this log tracks where AI tools and third-party libraries/code were used, and how each part was verified manually.

## Third-Party Code & Models

| Component | Source | License | How used |
|---|---|---|---|
| `YOLO11n` detector weights | [Ultralytics](https://github.com/ultralytics/ultralytics) | AGPL-3.0 | Exported to `models/yolo11n.onnx` (CPU inference via ONNX Runtime; no Ultralytics/PyTorch inside Docker) |
| `TrackEval` | [JonathonLuiten/TrackEval](https://github.com/JonathonLuiten/TrackEval) | MIT | Programmatic scoring of HOTA, IDF1, MOTA, and ID switches on MOT17 `-FRCNN` detections |
| `SciPy` (`linear_sum_assignment`) | SciPy | BSD-3-Clause | Optimal bipartite assignment for Hungarian matching |
| `OpenCV` | OpenCV | Apache-2.0 | Video I/O, Shi-Tomasi corners, Lucas-Kanade optical flow, RANSAC `estimateAffinePartial2D`, NMS, drawing |
| `MOT17` labels & previews | [MOTChallenge](https://motchallenge.net) | Academic / public | Evaluation only; **not** committed to this repository |

## AI Assistance Log

| Module / Step | AI tool used | What AI helped write | How I checked / verified it |
|---|---|---|---|
| `SEQUENCES.md`, `.gitignore`, plan | Antigravity (Gemini) | Drafted initial plan, sequence split doc, and `.gitignore` | Reviewed against every brief line; committed `c1bbd8c` before any tuning |
| `tracker/kalman.py`, `tracker/association.py`, `tracker/tracker.py` | Antigravity (Gemini) | Constant-velocity Kalman filter, vectorized IoU + gated Hungarian, `dt`-based lifecycle | Verified with 7 unit tests (`tests/test_tracker.py`): tentative miss deletion, uneven `dt` TTL, crossing targets, size clamping |
| `tracker/cmc.py` | Antigravity (Gemini) | 4-DOF partial affine CMC with person-box masking and `S @ M @ S^-1` scaling | Verified `960x540 -> 1920x1080` (`2.0x`) translation recovery, foreground masking, and blank-frame fallback (`tests/test_cmc.py`) |
| `eval/run_eval.py`, `eval/tune.py`, `eval/tune_cmc.py` | Antigravity (Gemini) | MOT17 loader, NumPy>=1.24 compatibility shim for unmodified TrackEval (`np.float`/`int`/`bool`), tune-only grid search | Confirmed strict tune/test isolation (`09, 11` frozen before running `04, 13` once) and verified metrics against TrackEval output |
| `service/`, `web/`, `gateway/`, `docker-compose.yml` | Antigravity (Gemini) | FastAPI async job queue, streaming `ffmpeg` H.264 pipeline, ONNX wrapper, Nginx gateway, HTML/JS UI | Will verify via `tests/test_api.py`, fresh-clone `docker compose up`, good/bad uploads, and manual code walkthrough |
| `docs/occlusion.md`, `eval/find_switches.py`, `eval/benchmark.py` | Antigravity (Gemini) | Scripts for 2 s occlusion check, ID-switch image extraction, and scaling benchmarks | Manually inspect outputs and all 3 rendered PNGs before citing in README |
