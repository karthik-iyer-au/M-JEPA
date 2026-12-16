# Rescued W&B run record

The manuscript-run weights are gone (see `tools/archive/README.md`). This
directory holds what *did* survive, copied out of
`karthik-iyer-la-trobe-university/m-jepa` on **2026-12-16** while that account
was still reachable. It is committed rather than left in object storage because
it is small, it is text, and it was at that point the only copy outside an
account tied to a university affiliation that is ending.

## What is here

| File | What it is |
| --- | --- |
| `tox21_run_candidates.md` | Per-assay AUROC for every run in the project that reports the Tox21 panel, as a table to read. |
| `tox21_run_candidates.csv` | The same, plus PR-AUC, Brier and ECE per assay, and the resolved config columns. |
| `tox21_candidates.json` | The full `config` and `summaryMetrics` of those 76 runs, unabridged. |
| `wandb_export_recent200.json` | The 200 newest runs in full, as exported. |
| `PUBLISHED_TABLE_AUDIT.md` | Which run each published number comes from, and the discrepancy that found. |
| `tox21_table2_corrected.csv` | Table 2 regenerated from the one run pair that reproduces the stated means. |
| `tox21-hybrid-64dad328/` | **The published hybrid run.** `config.yaml` (11,096 B, the resolved hyperparameters) and all 12 assays' per-molecule predictions, per-seed predictions and reliability bins. |
| `tox21-baseline-8b104ecf/` | The published supervised-from-scratch baseline, same contents. |
| `tox21-hybrid-0fd4605e/`, `tox21-hybrid-174d366a/`, `tox21-baseline-83308b52/` | Same-config repeats. Table 2's rows trace to the first two; kept as the evidence for the audit and as a measure of run-to-run spread. |

Regenerate the tables from any export with:

```bash
python tools/archive/build_candidate_table.py <wandb_export.json> <out-dir>
```

The underlying 6000-run export is 38 MB and is **not** committed. Re-pull it
with `python -m tools.archive.wandb_export --out <dir> --max-runs 6000`.

## Scope of the export

6000 runs, newest first, covering **2025-10-10 to 2026-01-17**. The project
reports 16,210 runs in total, so this is the most recent ~37%; anything older
than October 2025 was not pulled. 750 of the 6000 returned a null file list and
are recorded as gaps in `tox21_candidates.json`.

Of the 6000, **76 report per-assay Tox21 metrics** and 49 report all twelve
assays. The rest are sweep, grid and pretrain runs.

## The published run IS here — identified 2026-12-16

Against the accepted manuscript, `tox21-hybrid-64dad328` (with baseline
`tox21-baseline-8b104ecf`) reproduces **all eight** aggregate means the abstract
and Results state, to three decimal places. The published numbers are in the
0.56–0.61 range, so reading (1) below — that the project held only CI runs — is
**wrong**, and the reproduction has a real target config: `dmpnn`, hidden 256,
4 layers, 100 fine-tune epochs.

One discrepancy came out of the same comparison: **Table 2's per-assay rows are
not from that run.** Rows 1–5 reproduce `tox21-hybrid-0fd4605e` and rows 6–12
reproduce `tox21-hybrid-174d366a`, so six of its eight columns do not average to
the means the text attributes to them. See **`PUBLISHED_TABLE_AUDIT.md`**, and
`tox21_table2_corrected.csv` for the table regenerated from the single
consistent pair.

## What the raw numbers look like

Kept because it is the context in which the above was found. Measured, not
inferred:

| | mean AUROC over the 12 assays |
| --- | --- |
| Best run reporting all 12 assays (`tox21-hybrid-0fd4605e`, 2026-01-15) | **0.6089** |
| `tox21-hybrid-64dad328`, the run whose files are archived here | 0.6086 |
| Median across the 76 candidates | 0.5819 |
| Worst | 0.4972 |

Per assay for `tox21-hybrid-64dad328`: NR-AhR 0.739 is the best and NR-ER-LBD
**0.486** is below chance. Calibration is not uniformly good either — ECE
reaches 0.214 on NR-ER.

Two readings fitted this before the manuscript was available, and reading 2 is
the correct one:

1. ~~The project holds only CI and reduced-budget runs, so the manuscript's runs
   were never logged to W&B.~~ **Ruled out** — the published means match runs
   that are here.
2. **The published numbers are in this range.** Confirmed: the abstract reports
   mean ROC-AUC 0.561 → 0.609 and mean ECE 0.279 → 0.064, matched exactly by
   `tox21-hybrid-64dad328` + `tox21-baseline-8b104ecf`.

The low absolute values are a property of the published protocol, not evidence
of a missing run: pretraining is capped at 2–3 epochs as a deliberate
compute-matched screening budget, and the paper says so ("the absolute magnitude
of proxy RMSE is not the object of interpretation") and treats scaffold-split
Tox21 transfer, not leaderboard performance, as the claim.

## What it is good for regardless

`tox21-hybrid-64dad328/tox21/*_scores.csv` holds per-molecule test predictions
for all 12 assays (`graph_id, assay, true_label, ensemble_logit,
ensemble_probability`), with per-seed variants and reliability bins. Every
prediction-derived quantity — ROC, PR, Brier, ECE, reliability curves, the
per-assay tables — is recomputable from these without retraining and without
the weights. Only Integrated Gradients, the motif coherence built on it, and
anything on new molecules or new splits needs a run.
