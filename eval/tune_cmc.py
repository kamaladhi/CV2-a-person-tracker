"""Tune CMC parameters strictly on TUNE sequences (MOT17-09-FRCNN, MOT17-11-FRCNN).

Uses the frozen baseline tracker parameters from eval/frozen_baseline.json so the
comparison is a strict controlled experiment (only CMC added). Saves frozen CMC
config to eval/frozen_cmc.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.run_eval import evaluate  # noqa: E402
from tracker import TrackConfig  # noqa: E402


def main() -> None:
    baseline_path = ROOT / "eval" / "frozen_baseline.json"
    if not baseline_path.exists():
        raise FileNotFoundError("Run eval/tune.py first to produce eval/frozen_baseline.json.")
    base_data = json.loads(baseline_path.read_text(encoding="utf-8"))
    cfg = TrackConfig(**base_data["tracker"])

    print(f"Tuning CMC on MOT17-09 & MOT17-11 with frozen tracker={cfg}...")

    candidates = [
        {"min_inliers": 10, "ransac_threshold": 3.0, "max_corners": 300},
        {"min_inliers": 15, "ransac_threshold": 3.0, "max_corners": 300},
        {"min_inliers": 25, "ransac_threshold": 2.5, "max_corners": 300},
        {"min_inliers": 15, "ransac_threshold": 2.0, "max_corners": 400},
    ]

    best_key = (-1.0, -1.0)
    best_entry = None
    for idx, cmc_kwargs in enumerate(candidates, start=1):
        scores, stats = evaluate(
            split="tune",
            mode="cmc",
            cfg=cfg,
            cmc_kwargs=cmc_kwargs,
            tracker_name="tune_cmc_tmp",
            verbose=False,
        )
        comb = scores["COMBINED_SEQ"]
        print(
            f"[{idx}/{len(candidates)}] {cmc_kwargs} -> "
            f"IDF1={comb['IDF1']:.2f} HOTA={comb['HOTA']:.2f} MOTA={comb['MOTA']:.2f} IDSW={int(comb['IDSW'])}"
        )
        rank = (comb["IDF1"], comb["HOTA"])
        if rank > best_key:
            best_key = rank
            best_entry = {
                "tracker": base_data["tracker"],
                "cmc": cmc_kwargs,
                "tune_combined": comb,
                "tune_per_seq": {k: v for k, v in scores.items() if k != "COMBINED_SEQ"},
                "tune_stats": stats,
            }

    assert best_entry is not None
    frozen_path = ROOT / "eval" / "frozen_cmc.json"
    frozen_path.write_text(
        json.dumps(
            {
                "note": "CMC tuned strictly on MOT17-09-FRCNN and MOT17-11-FRCNN with frozen baseline tracker params.",
                **best_entry,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved frozen CMC config -> {frozen_path}")
    print(json.dumps(best_entry, indent=2))


if __name__ == "__main__":
    main()
