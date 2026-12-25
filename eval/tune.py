"""Grid search strictly on the TUNE sequences (MOT17-09-FRCNN, MOT17-11-FRCNN).

Never touches test sequences (04, 13). Saves frozen baseline parameters to
eval/frozen_baseline.json.
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.run_eval import evaluate  # noqa: E402
from tracker import TrackConfig  # noqa: E402


def main() -> None:
    iou_vals = [0.2, 0.3, 0.4]
    conf_vals = [0.4, 0.5, 0.6]
    max_lost_vals = [1.5, 2.5, 4.0]
    min_hits_vals = [2, 3]

    results = []
    best_key = (-1.0, -1.0)
    best_entry = None

    grid = list(itertools.product(iou_vals, conf_vals, max_lost_vals, min_hits_vals))
    print(f"Tuning baseline on MOT17-09 & MOT17-11 ({len(grid)} configs)...")

    for idx, (iou, conf, max_lost, min_hits) in enumerate(grid, start=1):
        cfg = TrackConfig(
            iou_threshold=iou,
            det_conf_threshold=conf,
            max_lost_seconds=max_lost,
            min_hits=min_hits,
        )
        scores, _ = evaluate(
            split="tune",
            mode="baseline",
            cfg=cfg,
            tracker_name="tune_tmp",
            verbose=False,
        )
        comb = scores["COMBINED_SEQ"]
        # Rank primarily by IDF1 (identity keeping), tie-break by HOTA.
        rank = (comb["IDF1"], comb["HOTA"])
        entry = {
            "tracker": cfg.__dict__,
            "combined": comb,
            "per_seq": {k: v for k, v in scores.items() if k != "COMBINED_SEQ"},
        }
        results.append(entry)
        if rank > best_key:
            best_key = rank
            best_entry = entry
            print(
                f"[{idx:2d}/{len(grid)}] NEW BEST iou={iou} conf={conf} lost={max_lost} hits={min_hits} "
                f"-> IDF1={comb['IDF1']:.2f} HOTA={comb['HOTA']:.2f} MOTA={comb['MOTA']:.2f} IDSW={int(comb['IDSW'])}"
            )

    assert best_entry is not None
    frozen_path = ROOT / "eval" / "frozen_baseline.json"
    frozen_path.write_text(
        json.dumps(
            {
                "note": "Frozen strictly on MOT17-09-FRCNN and MOT17-11-FRCNN before any test evaluation.",
                "tracker": best_entry["tracker"],
                "tune_combined": best_entry["combined"],
                "tune_per_seq": best_entry["per_seq"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved frozen baseline -> {frozen_path}")
    print(json.dumps(best_entry, indent=2))


if __name__ == "__main__":
    main()
