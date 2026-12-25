# 2-Second Occlusion Analysis

This document records what happens when a confirmed person track receives **no detections for 2.0 seconds** (60 frames at 30 fps) under the frozen baseline tracker configuration (`eval/frozen_baseline.json`):

```json
{
  "iou_threshold": 0.2,
  "min_hits": 2,
  "max_lost_seconds": 4.0,
  "det_conf_threshold": 0.4
}
```

Reproduce with:

```powershell
python eval/occlusion_test.py
```

## Results

| Scenario | Velocity | Gap (s) | Track alive at reappear? | Predicted IoU at reappear | Original ID -> New ID | ID preserved? |
|---|---|---:|---|---:|---|---|
| Stationary target | `0 px/s` | `2.0 s` | Yes | `1.000` | `1 -> 1` | **Yes** |
| Moving target (constant speed) | `60 px/s` | `2.0 s` | Yes | `0.939` | `1 -> 1` | **Yes** |
| Moving target past TTL (control) | `60 px/s` | `4.5 s` | No | `0.000` | `1 -> 2` | **No** (expired) |

## What Happens Inside the Tracker

1. During the gap, each frame still runs `track.predict(dt)` inside `tracker/tracker.py`, advancing:
   - `seconds_since_update += dt` (true elapsed time, not a frame count)
   - the 8D constant-velocity Kalman state `[cx, cy, w, h, vx, vy, vw, vh]` and covariance `P` (with `w, h >= 1.0` clamped).
2. Because `confirmed == True`, the track is **not** deleted during the 2.0 s gap (unlike a `tentative` track, which is deleted on its first miss so stray false detections cannot linger).
3. When the target reappears with detections before `seconds_since_update > max_lost_seconds` (`4.0 s`), the predicted box still overlaps the detection strongly (`IoU = 1.000` stationary, `0.939` at constant `60 px/s`), so Hungarian matching recovers the **original ID**.
4. **Why real-world 2-second occlusions still fail:**
   - **Acceleration / turns:** Constant-velocity prediction drifts linearly when a person stops, turns behind a pillar, or changes speed; once predicted IoU drops below `0.2`, matching rejects the pair and starts a new ID.
   - **Scale / bbox noise:** Size velocities (`vw, vh`) extrapolate noisy frame-to-frame box jitter; if un-damped over long occlusions, predicted box area drifts.
   - **Camera motion:** Without CMC (`tracker/cmc.py`), a panning camera shifts every target across the image in 2.0 s and drives IoU to `0`. With CMC enabled, the internal Kalman mean and covariance are warped each frame to compensate for background ego-motion.
   - **TTL expiry:** Past `max_lost_seconds` (`4.0 s`), the track is deleted cleanly (control row: `1 -> 2`), preventing stale ghost predictions from stealing future passersby.
