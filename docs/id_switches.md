# Three ID Switch Explanations (Test Sequence `MOT17-13-FRCNN`)

All three switches below were extracted from the blind test run of our frozen CMC tracker (`eval/outputs/cmc_test/data/MOT17-13-FRCNN.txt`) via:

```powershell
python eval/find_switches.py --tracker cmc_test --seqs MOT17-13-FRCNN MOT17-04-FRCNN
```

Green boxes show ground-truth (`GT`) pedestrians; red thick boxes show the matched predicted track ID before/after the switch; blue thin boxes show other active tracks. Note that `MOT17-13-FRCNN` is a bus-mounted forward-moving camera (`25 fps`, `1920×1080` labels / `960×540` preview video).

---

## Switch 1 — Distant Overlapping Pair (`GT 47`, `f = 13 → 14`, `Pred 16 → 18`)

![Switch 1: MOT17-13-FRCNN GT 47 frames 13 to 14](id_switches/switch_1.png)

- **Frames:** `13 → 14` (`gap = 1` frame, `0.04 s` at 25 fps)
- **Before (`f = 13`):** `GT 47` `[793, 502, 813, 546]` (`20×44 px`) matched `Pred 16` `[790.65, 501.83, 809.73, 548.15]`
- **After (`f = 14`):** `GT 47` `[792, 506, 812, 550]` matched `Pred 18` `[792.46, 506.50, 811.39, 551.27]` (`IoU = 0.911`)
- **What went wrong (line of logic):** `tracker/association.py:55-59` scores pairs using **only** `cost = 1.0 - ious` with zero appearance or motion-direction cue. On a tiny `20 px`-wide distant pedestrian standing right beside another pedestrian (adjacent blue box), a `~4–5 px` vertical jitter between the predicted box and the FRCNN detection flips which track achieves the lowest total IoU cost in `linear_sum_assignment(cost)`, handing `GT 47` from `Pred 16` to `Pred 18`.

---

## Switch 2 — Tiny-Box Jitter Lets a New Track Steal the Target (`GT 44`, `f = 23 → 24`, `Pred 22 → 30`)

![Switch 2: MOT17-13-FRCNN GT 44 frames 23 to 24](id_switches/switch_2.png)

- **Frames:** `23 → 24` (`gap = 1` frame, `0.04 s` at 25 fps)
- **Before (`f = 23`):** `GT 44` `[1302, 501, 1316, 546]` (`14×45 px`) matched `Pred 22` `[1297.81, 498.13, 1314.31, 545.37]`
- **After (`f = 24`):** `GT 44` `[1303, 503, 1317, 548]` matched newly spawned `Pred 30` `[1304.74, 499.23, 1322.11, 548.10]` (`IoU = 0.595`)
- **What went wrong (line of logic):** `GT 44` is only **`14 px` wide** in `1080p` (`7 px` wide in the `960×540` preview). `Pred 22` (`x1 = 1297.8` on frame 23) and newly spawned `Pred 30` (`x1 = 1304.7` on frame 24) sit only `~7 px` apart — **50% of the target's entire width**. Because IoU is disproportionately sensitive to small pixel offsets on narrow boxes, `iou_matrix` (`tracker/association.py:55`) favored the newer `Pred 30` box (`IoU = 0.595`), and `tracker/tracker.py:163-167` blindly accepts the Hungarian winner without appearance or track-age preference.

---

## Switch 3 — Crowded Sidewalk Three-Way Overlap (`GT 15`, `f = 54 → 55`, `Pred 11 → 17`)

![Switch 3: MOT17-13-FRCNN GT 15 frames 54 to 55](id_switches/switch_3.png)

- **Frames:** `54 → 55` (`gap = 1` frame, `0.04 s` at 25 fps)
- **Before (`f = 54`):** `GT 15` `[587, 548, 619, 636]` (`32×88 px`) matched `Pred 11` `[592.91, 549.06, 626.67, 639.76]`
- **After (`f = 55`):** `GT 15` `[584, 547, 617, 635]` matched `Pred 17` `[579.37, 551.74, 609.79, 639.31]` (`IoU = 0.628`)
- **What went wrong (line of logic):** Three pedestrians overlap tightly on the left sidewalk. `Pred 11` sits slightly right (`x1 = 592.9`) while `Pred 17` sits slightly left (`x1 = 579.4`). When `GT 15` steps `3 px` left, `linear_sum_assignment` on `cost = 1.0 - ious` (`tracker/association.py:56-59`) minimizes global overlap cost by swapping `GT 15` to `Pred 17`. Because our matcher has no appearance embedding (ReID) and no second-pass low-confidence recovery, there is no visual cue to keep `Pred 11` bound to the same person.

---

## Pattern & Next Step

All three early switches share the exact same root cause: **geometry-only (`1 - IoU`) association on small or tightly packed pedestrians**. Adding (1) a normalized center-distance / Mahalanobis term for narrow boxes and (2) lightweight appearance embeddings for close crossings directly targets this failure mode.
