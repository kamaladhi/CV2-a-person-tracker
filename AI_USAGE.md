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

I used Antigravity (Gemini) as a coding assistant alongside my own design reviews, testing, and manual changes. Every module was reviewed, run locally, and verified before submission.

| Module / Step | AI tool used | AI contribution | My review, changes & verification |
|---|---|---|---|
| `SEQUENCES.md`, `.gitignore`, plan | Antigravity (Gemini) | Drafted initial plan, sequence split doc, and `.gitignore` | Reviewed against every requirement, enforced strict blind-test freeze (`09/11` before `04/13`), raised upload limit to `200 MB`, kept README concise, and committed `c1bbd8c` before any tuning |
| `tracker/kalman.py`, `tracker/association.py`, `tracker/tracker.py` | Antigravity (Gemini) | Helped draft Kalman filter, vectorized IoU + gated Hungarian, and lifecycle code | Changed TTL from frame-count rounding to true `seconds_since_update += dt`, enforced deleting tentative tracks on first miss, enforced `predict -> CMC -> match`, tightened docstrings, and verified with 7 tests (`tests/test_tracker.py`) |
| `tracker/cmc.py` | Antigravity (Gemini) | Helped draft 4-DOF partial affine CMC with person-box masking | Verified `960x540 -> 1920x1080` (`2.0x`) scaling recovery, foreground masking, and blank-frame fallback (`tests/test_cmc.py`) |
| `eval/run_eval.py`, `eval/tune.py`, `eval/tune_cmc.py`, `eval/test_image.py` | Antigravity (Gemini) | Helped draft MOT17 runner, NumPy>=1.24 TrackEval shim, tuning scripts, and single-image check | Executed tuning strictly on `09, 11`, verified frozen test run once on `04, 13`, and inspected all TrackEval metrics |
| `service/`, `web/`, `gateway/`, `docker-compose.yml` | Antigravity (Gemini) | Helped draft FastAPI queue, streaming `ffmpeg` H.264 pipeline, ONNX wrapper, Nginx config, and UI | Fixed portrait phone-video orientation handling, switched healthcheck to Python `urllib`, verified `15/15` tests (`pytest`), launched Docker Compose locally, and tested `MOT17-09` (17.5 s), `MOT17-04` (35 s rejection), and bad input |
| `docs/occlusion.md`, `docs/id_switches.md`, `docs/scaling_answers.md`, `eval/benchmark.py` | Antigravity (Gemini) | Helped draft scripts and writeup structure | Ran `eval/occlusion_test.py`, `eval/find_switches.py`, and `eval/benchmark.py` locally, corrected Scaling Q2 arithmetic (`600 * t_det / 1000`), inspected the 3 zoomed PNGs, and caught the live `#8 -> #3` coasting switch on `MOT17-09` |
