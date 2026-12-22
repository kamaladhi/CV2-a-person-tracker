# AI Usage & Third-Party Code Log

This log is updated as the project is built to track where AI tools and third-party libraries/code were used, and how each piece was verified manually.

## Third-Party Code & Models
| Component | Source / License | How it is used |
|---|---|---|
| YOLO11n (exported to ONNX) | Ultralytics YOLO11 (`AGPL-3.0`) | Pretrained person detector (class 0) running on CPU via `onnxruntime` |
| TrackEval | `github.com/JonathonLuiten/TrackEval` (`MIT`) | Standard HOTA, IDF1, MOTA, and IDSW evaluation (isolated eval env) |
| SciPy `linear_sum_assignment` | SciPy (`BSD-3-Clause`) | Optimal Hungarian/Jonker-Volgenant bipartite matching |
| OpenCV | `opencv-python-headless` (`Apache-2.0`) | Video decoding, corner detection, Lucas-Kanade flow, `estimateAffinePartial2D`, drawing |
| MOT17 labels & preview videos | MOTChallenge | Public pedestrian tracking benchmark data (not committed to repo) |

## AI Tool Usage Log
| Date | Module / File | AI Contribution | Manual Verification / Fix |
|---|---|---|---|
| 2026-12-22 | `cv2_execution_plan.md`, `SEQUENCES.md`, `.gitignore` | Drafted project plan, repo layout, and initial docs with Antigravity | Reviewed plan against every PDF brief line; caught and fixed TTL (`seconds_since_update += dt`), tentative deletion on first miss, zero test-set peeking, 200 MB upload limit, Python stdlib healthcheck, and Q2 formula |
