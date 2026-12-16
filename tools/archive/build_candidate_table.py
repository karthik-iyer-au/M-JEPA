"""Build the candidate table for identifying the published Tox21 run.

Reads a wandb_export.json and writes one row per run that reports per-assay
Tox21 metrics, so the published table can be matched by eye.
"""
import csv, json, sys
from pathlib import Path

ASSAYS = [
    "NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase", "NR-ER", "NR-ER-LBD",
    "NR-PPAR-gamma", "SR-ARE", "SR-ATAD5", "SR-HSE", "SR-MMP", "SR-p53",
]
CONFIG_KEYS = ["gnn_type", "hidden_dim", "num_layers", "finetune_epochs",
               "pretrain_epochs", "encoder_lr", "head_lr", "seed"]


def cfg_value(config, key):
    """W&B wraps each config value as {"value": x, "desc": ...}."""
    if not isinstance(config, dict):
        return ""
    v = config.get(key)
    if isinstance(v, dict) and "value" in v:
        v = v["value"]
    return "" if v is None else v


def main(export_path, out_dir):
    data = json.loads(Path(export_path).read_text())
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for run in data["runs"]:
        sm = run.get("summaryMetrics")
        if not isinstance(sm, dict):
            continue
        aucs = {a: sm.get(f"{a}/metrics/roc_auc") for a in ASSAYS}
        if not any(v is not None for v in aucs.values()):
            continue
        row = {
            "run": run.get("name"),
            "display_name": run.get("displayName"),
            "jobType": run.get("jobType"),
            "state": run.get("state"),
            "createdAt": run.get("createdAt"),
            "group": run.get("group"),
            "n_assays_reported": sum(v is not None for v in aucs.values()),
        }
        for k in CONFIG_KEYS:
            row[k] = cfg_value(run.get("config"), k)
        for a in ASSAYS:
            row[f"{a}_roc_auc"] = aucs[a]
            row[f"{a}_pr_auc"] = sm.get(f"{a}/metrics/pr_auc")
            row[f"{a}_brier"] = sm.get(f"{a}/metrics/brier")
            row[f"{a}_ece"] = sm.get(f"{a}/metrics/ece")
        vals = [v for v in aucs.values() if isinstance(v, (int, float))]
        row["mean_roc_auc"] = round(sum(vals) / len(vals), 6) if vals else ""
        rows.append(row)

    rows.sort(key=lambda r: (-r["n_assays_reported"], r["createdAt"] or ""), reverse=False)

    csv_path = out / "tox21_run_candidates.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # A compact markdown view: the 12 AUROCs are what the paper prints.
    md = ["# Tox21 run candidates for matching the published table", "",
          f"{len(rows)} runs in the W&B export report per-assay Tox21 metrics.",
          "Find the row whose AUROCs match the published table; that run's",
          "config is the one a reproduction should use.", "",
          "| run | type | date | n | mean AUROC | " + " | ".join(ASSAYS) + " |",
          "| --- | --- | --- | --- | --- | " + " | ".join("---" for _ in ASSAYS) + " |"]
    for r in rows:
        cells = []
        for a in ASSAYS:
            v = r[f"{a}_roc_auc"]
            cells.append(f"{v:.4f}" if isinstance(v, (int, float)) else "")
        md.append(
            f"| `{r['run']}` | {r['jobType'] or ''} | {(r['createdAt'] or '')[:10]} | "
            f"{r['n_assays_reported']} | {r['mean_roc_auc']} | " + " | ".join(cells) + " |"
        )
    (out / "tox21_run_candidates.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print(f"{len(rows)} candidate runs")
    print(f"  {csv_path}")
    print(f"  {out / 'tox21_run_candidates.md'}")
    full = [r for r in rows if r["n_assays_reported"] == 12]
    print(f"  runs reporting all 12 assays: {len(full)}")
    for r in full[:20]:
        print(f"    {r['run']:12s} {r['jobType'] or '':16s} {(r['createdAt'] or '')[:10]}  "
              f"mean AUROC {r['mean_roc_auc']}  gnn={r['gnn_type']} hid={r['hidden_dim']} ft_ep={r['finetune_epochs']}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
