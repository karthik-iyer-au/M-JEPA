"""Recompute per-assay Tox21 metrics from the archived per-molecule predictions.

Independent of W&B summaryMetrics and of any reading of the paper's table.
"""
import csv, statistics, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

ASSAYS = ['NR-AR','NR-AR-LBD','NR-AhR','NR-Aromatase','NR-ER','NR-ER-LBD',
          'NR-PPAR-gamma','SR-ARE','SR-ATAD5','SR-HSE','SR-MMP','SR-p53']


def ece(y, p, bins=10):
    """Expected calibration error, 10 equal-width bins over [0,1] (paper's definition)."""
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p > lo) & (p <= hi) if i else (p >= lo) & (p <= hi)
        if not m.any():
            continue
        total += m.sum() / len(p) * abs(p[m].mean() - y[m].mean())
    return total


def main(root):
    root = Path(root)
    out = {}
    for a in ASSAYS:
        f = root / f"tox21_{a}_scores.csv"
        if not f.exists():
            continue
        y, p = [], []
        with f.open() as fh:
            for row in csv.DictReader(fh):
                y.append(float(row["true_label"]))
                p.append(float(row["ensemble_probability"]))
        y, p = np.array(y), np.array(p)
        out[a] = {
            "n": len(y), "pos": int(y.sum()), "pos_frac": y.mean(),
            "roc_auc": roc_auc_score(y, p),
            "pr_auc": average_precision_score(y, p),
            "brier": brier_score_loss(y, p),
            "ece": ece(y, p),
        }
    print(f"{'assay':15s} {'n':>5s} {'+ve':>4s} {'+frac':>7s} {'ROC-AUC':>9s} {'PR-AUC':>8s} {'Brier':>8s} {'ECE':>8s}")
    for a, m in out.items():
        print(f"{a:15s} {m['n']:5d} {m['pos']:4d} {m['pos_frac']:7.4f} "
              f"{m['roc_auc']:9.4f} {m['pr_auc']:8.4f} {m['brier']:8.4f} {m['ece']:8.4f}")
    print()
    for k in ("roc_auc", "pr_auc", "brier", "ece"):
        print(f"  mean {k:8s} = {statistics.mean(m[k] for m in out.values()):.4f}")
    return out


if __name__ == "__main__":
    main(sys.argv[1])
