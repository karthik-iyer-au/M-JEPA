"""Check the published Tox21 table against the surviving W&B run record.

The manuscript's Table 2 (per-assay) and its abstract/text (aggregate means)
should describe the same run. This script tests that, by:

  1. averaging each Table 2 column and comparing with the mean the text states;
  2. asking, for every cell, which archived run reproduces it to 3 dp;
  3. reporting whether any single (hybrid, baseline) run pair reproduces all
     eight stated means.

Published values are transcribed from ``pdftotext -layout`` of the accepted
manuscript, page 13, not read off a rendered image -- an earlier by-eye reading
of that rotated table was off by one row in the ROC-AUC (Base) column, which is
exactly the kind of error this script exists to remove.

Usage:
    python tools/archive/verify_published_table.py reports/wandb_record/tox21_run_candidates.csv
"""

from __future__ import annotations

import csv
import statistics
import sys
from pathlib import Path

ASSAYS = [
    "NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase", "NR-ER", "NR-ER-LBD",
    "NR-PPAR-gamma", "SR-ARE", "SR-ATAD5", "SR-HSE", "SR-MMP", "SR-p53",
]

# Table 2, accepted manuscript page 13.
PUBLISHED_TABLE: dict[str, list[float]] = {
    "roc_auc_base": [0.545, 0.678, 0.626, 0.477, 0.499, 0.534, 0.427, 0.526, 0.571, 0.505, 0.537, 0.554],
    "roc_auc_hybrid": [0.625, 0.696, 0.739, 0.561, 0.569, 0.545, 0.635, 0.532, 0.674, 0.556, 0.554, 0.553],
    "pr_auc_base": [0.078, 0.081, 0.212, 0.103, 0.170, 0.069, 0.053, 0.240, 0.059, 0.098, 0.259, 0.125],
    "pr_auc_hybrid": [0.118, 0.098, 0.312, 0.143, 0.189, 0.061, 0.085, 0.244, 0.082, 0.122, 0.272, 0.134],
    "brier_base": [0.040, 0.031, 0.258, 0.253, 0.257, 0.180, 0.057, 0.254, 0.255, 0.252, 0.255, 0.224],
    "brier_hybrid": [0.040, 0.028, 0.395, 0.089, 0.252, 0.041, 0.057, 0.213, 0.052, 0.077, 0.237, 0.163],
    "ece_base": [0.0149, 0.0100, 0.363, 0.406, 0.361, 0.372, 0.022, 0.275, 0.456, 0.427, 0.299, 0.346],
    "ece_hybrid": [0.0107, 0.0276, 0.153, 0.025, 0.220, 0.001, 0.022, 0.185, 0.021, 0.077, 0.266, 0.097],
}

# Means asserted in the abstract and in Results, each attributed to Table 2.
PUBLISHED_MEANS: dict[str, float] = {
    "roc_auc_base": 0.561, "roc_auc_hybrid": 0.609,
    "pr_auc_base": 0.136, "pr_auc_hybrid": 0.161,
    "brier_base": 0.193, "brier_hybrid": 0.125,
    "ece_base": 0.279, "ece_hybrid": 0.064,
}

METRICS = ("roc_auc", "pr_auc", "brier", "ece")


def load_runs(csv_path: Path) -> dict[str, dict[str, str]]:
    with csv_path.open(encoding="utf-8") as fh:
        return {r["run"]: r for r in csv.DictReader(fh) if r["n_assays_reported"] == "12"}


def value(run: dict[str, str], assay: str, metric: str) -> float | None:
    raw = run.get(f"{assay}_{metric}")
    return float(raw) if raw not in (None, "") else None


def run_mean(run: dict[str, str], metric: str) -> float | None:
    vals = [value(run, a, metric) for a in ASSAYS]
    return statistics.mean(vals) if all(v is not None for v in vals) else None


def check_column_means() -> list[str]:
    """Does each Table 2 column average to the mean the text states for it?"""
    problems = []
    print("1. Table 2 column means vs the means stated in the text")
    for key, col in PUBLISHED_TABLE.items():
        got, want = statistics.mean(col), PUBLISHED_MEANS[key]
        ok = abs(round(got, 3) - want) <= 0.0005
        if not ok:
            problems.append(f"{key}: table averages {got:.4f}, text states {want:.3f}")
        print(f"   {'ok ' if ok else 'XX '}{key:16s} table {got:.4f}   text {want:.3f}")
    return problems


def attribute_cells(runs: dict[str, dict[str, str]]) -> dict[str, list[str]]:
    """For each Table 2 hybrid ROC-AUC cell, which runs reproduce it?"""
    print("\n2. Which archived run reproduces each Table 2 ROC-AUC (Hybrid) cell?")
    attribution: dict[str, list[str]] = {}
    for i, assay in enumerate(ASSAYS):
        target = PUBLISHED_TABLE["roc_auc_hybrid"][i]
        hits = [
            name for name, run in runs.items()
            if "hybrid" in (run.get("jobType") or "")
            and (v := value(run, assay, "roc_auc")) is not None
            and round(v, 3) == target
        ]
        attribution[assay] = hits
        print(f"   {assay:15s} {target:.3f}  <- {', '.join(hits) if hits else 'NO RUN REPRODUCES THIS'}")
    return attribution


def find_consistent_pair(runs: dict[str, dict[str, str]]) -> list[tuple[str, str]]:
    """Which (hybrid, baseline) pairs reproduce all eight stated means?"""
    print("\n3. Run pairs reproducing all eight stated means")
    hybrids = [n for n, r in runs.items() if "hybrid" in (r.get("jobType") or "")]
    baselines = [n for n, r in runs.items() if "baseline" in (r.get("jobType") or "")]
    found = []
    for h in hybrids:
        for b in baselines:
            if all(
                (hm := run_mean(runs[h], m)) is not None
                and (bm := run_mean(runs[b], m)) is not None
                and round(hm, 3) == PUBLISHED_MEANS[f"{m}_hybrid"]
                and round(bm, 3) == PUBLISHED_MEANS[f"{m}_base"]
                for m in METRICS
            ):
                found.append((h, b))
                print(f"   {h}  +  {b}")
    if not found:
        print("   none")
    return found


def main(argv: list[str]) -> int:
    csv_path = Path(argv[1]) if len(argv) > 1 else Path("reports/wandb_record/tox21_run_candidates.csv")
    runs = load_runs(csv_path)
    print(f"{len(runs)} archived runs report all 12 assays.\n")

    problems = check_column_means()
    attribution = attribute_cells(runs)
    pairs = find_consistent_pair(runs)

    print("\n--- verdict ---")
    sources = {frozenset(v) for v in attribution.values() if v}
    distinct = sorted({r for v in attribution.values() for r in v})
    if len(sources) > 1:
        print(f"Table 2's hybrid column is NOT from one run: {len(distinct)} runs appear "
              f"across its 12 cells -- {', '.join(distinct)}")
    if problems:
        print(f"{len(problems)} of 8 columns do not average to the mean the text states:")
        for p in problems:
            print(f"  - {p}")
    if pairs:
        print(f"The stated means ARE reproduced, by: {pairs[0][0]} + {pairs[0][1]}")
        print("So the text's aggregates and the table's cells come from different runs.")
    return 1 if (problems or len(sources) > 1) else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
