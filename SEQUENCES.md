# MOT17 Sequence Split (Committed Before Any Tuning)

This split was chosen and committed **before** running any tracker evaluation or hyperparameter tuning, following the CV-2 brief requirement: two sequences to tune on and two sequences to test on, with a moving camera in each pair.

All experiments evaluate using the provided `-FRCNN` detections from `MOT17Labels.zip`.

| Role | Sequence | Camera | Notes |
|---|---|---|---|
| **Tune** | `MOT17-09-FRCNN` | Still | Eye-level daytime street view, moderate crowding |
| **Tune** | `MOT17-11-FRCNN` | Moving | Handheld walking camera inside a shopping mall |
| **Test** | `MOT17-04-FRCNN` | Still | High elevated night scene, dense crowds and heavy occlusion |
| **Test** | `MOT17-13-FRCNN` | Moving | Bus-mounted moving camera with panning and smaller distant pedestrians |

## Why This Split
- **Balanced motion:** Both tune and test pairs contain one still camera and one moving camera.
- **Hard generalization test:** The test set shifts camera height (eye-level to elevated), lighting (daytime/indoor to night), crowd density, camera motion speed (walking to vehicle-mounted), and frame rate (`04/09/11` vs `13`).
- **Strict isolation:**
  1. Baseline hyperparameters are tuned and frozen using **only** `09` and `11`.
  2. Camera Motion Correction (CMC) parameters are tuned and frozen using **only** `09` and `11`.
  3. Only after both versions are frozen will `04` and `13` be evaluated once. No parameters are modified after inspecting test scores.
