# Scaling Questions (Ready for Submission Form — ≤ 200 Words Each)

All numbers below were measured on my laptop (`12th Gen Intel Core i5-12500H`, 16 GB RAM, CPU-only ONNX Runtime) via `python eval/benchmark.py` and `eval/run_eval.py`.

---

## 1. Crowded scene (20 → 500 targets)

On my CPU, growing synthetic targets from `N = 20` to `N = 500` (`25×`) gave:
- Kalman `predict`: `0.184 ms → 4.681 ms` (**`25.4×`**, linear $O(N)$)
- `iou_matrix`: `0.023 ms → 6.742 ms` (**`291.9×`**, theoretical $25^2 = 625\times$, $O(N^2)$)
- Hungarian (`linear_sum_assignment` only): `0.013 ms → 2.017 ms` (**`155.2×`**, worst-case dense $25^3 = 15,625\times$, $O(N^3)$)
- CMC (`960×540`): `12.90 ms` (independent of `N`)

Surprisingly, on non-overlapping random boxes, building the `(500, 500)` NumPy IoU matrix (`6.74 ms`) actually dominated over SciPy's C++ Jonker-Volgenant solver (`2.02 ms`), though in dense crowds Hungarian's worst-case $O(N^3)$ dominates.

**Fix:** Partition the image into a spatial grid / radius gate so each track checks only nearby detections (turning `iou_matrix` near-linear), then split the sparse bipartite graph into connected components and run `linear_sum_assignment` per component. **Cost:** extra bookkeeping code and a risk of missing legitimate fast-moving targets if the gate radius is too tight.

*(~158 words)*

---

## 2. Many streams (40 cameras × 15 fps = 600 fps)

My single-frame CPU `YOLO11n-ONNX` latency is `27.89 ms/frame` at `1280×720` input (letterboxed to `640×640`), so **total** CPU detector throughput is `1000 / 27.89 = 35.85 fps` across the machine. Reaching `40 × 15 = 600 fps` requires a **`600 × 27.89 / 1000 = 16.73×` speed-up** before even counting decode (`cv2`), CMC (`12.9 ms/frame`), or encode — so one CPU laptop cannot run it.

**Shared / batched:** detector weights in memory and batched GPU inference (FP16/INT8 TensorRT/ONNX Runtime) across cameras.  
**Strictly ordered per camera:** CMC frame pair `(t-1, t)`, Kalman state `(x, P)`, track lifecycle, and ID assignment — because frame ordering preserves velocity and association continuity.  
**Slow-stream isolation:** give each camera a dedicated bounded queue (`maxsize = 1–2`, drop-oldest policy), per-camera worker state, and decode timeouts plus dropped-frame metrics so one stalled RTSP stream never blocks the batcher or other 39 cameras. **Cost:** hardware capex (server GPU + CPU cores for decode/CMC) and dropped frames during transient stalls.

*(~168 words)*

---

## 3. Uneven frames (2–15 fps, late arrival)

My tracker already accumulates elapsed time (`seconds_since_update += dt`) rather than counting frames, so `max_lost_seconds = 4.0 s` works across variable frame rates. However, **four parts break** under `2–15 fps` bursts and late packets:
1. **`min_hits = 2`:** takes `0.13 s` to confirm at `15 fps`, but `1.0 s` at `2 fps`. Fix: confirm using elapsed time or hit count with a max confirmation-latency cap.
2. **Kalman `F(dt)` / `Q(dt)`:** already accept `dt`, but must be fed true capture-timestamp deltas (`t_curr - t_prev`), not fixed `1/fps`.
3. **IoU gate (`iou_threshold = 0.2`):** across a `0.5 s` gap (`2 fps`), a moving target can leave its old box completely (`IoU = 0`). Fix: add velocity-inflated covariance and Mahalanobis or normalized center-distance gating fallback when `dt` is large.
4. **CMC optical flow:** Lucas-Kanade fails over large `0.5 s` camera jumps. Fix: lower confidence / fall back cleanly to identity or IMU gyro prior when inliers drop.

**Late frames:** add a bounded reorder buffer (e.g. `250–500 ms` keyed by capture timestamp) with a watermark; drop packets older than the watermark. **Cost:** adds end-to-end latency equal to the buffer window.

*(~192 words)*

---

## 4. Same vessel, two overlapping cameras (0.5 s clock offset)

At sea, a vessel moving at `10 m/s` (~20 knots) travels **`5.0 m` in `0.5 s`** — enough to break naive timestamp matching and create duplicate IDs across cameras.

**What to pass between cameras (not raw video):** lightweight timestamped tracklets: `(camera_id, local_id, ts_corrected, ground_xy, velocity_xy, covariance/uncertainty, box_aspect, appearance_embedding, conf)`. That keeps inter-node traffic to kilobytes/second rather than megabits/second.

**Handling the `0.5 s` clock offset:** Prefer hardware/network sync (GPS PPS, PTP, or local NTP) to eliminate offset at the source. When clocks still drift by `~0.5 s`, estimate the relative offset `Δt` online over a sliding window by projecting both cameras' tracks onto a shared ground/sea plane via homography (or camera extrinsics) and solving for the `Δt` that minimizes spatial distance error across matched trajectories and sharp maneuvers; linearly interpolate track positions to a common timestamp before global Hungarian association. **Assumption & cost:** a fixed flat-plane homography assumes minimal camera pitch/roll/waves — on a rolling small boat you need IMU stabilization or horizon-relative projection, plus periodic calibration.

*(~177 words)*

---

## 5. Air-gapped site (heavy rain, no remote, no video leaves)

Because raw video cannot leave the site and I cannot remote in, observability must be local, structured, and privacy-preserving:

- **Save locally (bounded ring buffer on-site):** per-frame metadata (detections, scores, track IDs, association cost matrices, CMC inlier counts/fallback flags, `dt`), model/config SHA-256 hashes, software version, and operator-flagged rain timestamps, plus short event-triggered video clips stored strictly inside the site perimeter.
- **Who reviews it:** a **cleared on-site operator or designated reviewer** inspects the flagged rain clips locally, classifies failure modes (detector drop vs CMC blur/fallback vs crowded swap), and sends out only anonymized statistics, failure counts, and parameter summaries — never video.
- **Deliver and prove a fix:** reproduce rain-like blur/low-contrast failures on public test data, tune/fix offline, and ship a **signed, versioned offline bundle** (Docker image tarball + ONNX weights + config + SHA-256 manifest) via approved sanitized media. On site, run a replay harness against the saved local rain clips comparing IDF1/HOTA/IDSW before vs after in shadow mode before promoting, keeping the previous image for instant rollback. **Cost:** slower iteration cycle, on-site storage, and operator review time.

*(~192 words)*
