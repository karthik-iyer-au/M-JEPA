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
| `tox21-hybrid-64dad328/` | One run's `config.yaml` (11,096 B, the resolved hyperparameters) and all 12 assays' per-molecule predictions, per-seed predictions and reliability bins. |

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

## What this record does not settle

**No run in the export reaches the AUROC range usually seen in published Tox21
GNN results.** Measured, not inferred:

| | mean AUROC over the 12 assays |
| --- | --- |
| Best run reporting all 12 assays (`tox21-hybrid-0fd4605e`, 2026-01-15) | **0.6089** |
| `tox21-hybrid-64dad328`, the run whose files are archived here | 0.6086 |
| Median across the 76 candidates | 0.5819 |
| Worst | 0.4972 |

Per assay for `tox21-hybrid-64dad328`: NR-AhR 0.739 is the best and NR-ER-LBD
**0.486** is below chance. Calibration is not uniformly good either — ECE
reaches 0.214 on NR-ER.

Two readings fit this, and the export cannot choose between them:

1. **The project holds only CI and reduced-budget runs.** The workflow behind
   them is `scripts/ci/train_jepa_ci.yml`, and the pretrain budgets in it are 2
   to 3 epochs. On that reading the manuscript's runs were never logged to W&B,
   and the published numbers have **no surviving run record at all** — a larger
   provenance gap than the missing weights.
2. **The published numbers are in this range**, in which case
   `tox21-hybrid-0fd4605e` or `64dad328` is the likely source and its config
   (`dmpnn`, `hidden_dim` 256, 100 fine-tune epochs) is a real target for a
   reproduction.

Deciding needs the published table, which is behind
<https://doi.org/10.1021/acs.jcim.6c00828> and cannot be fetched from here.
Compare `tox21_run_candidates.md` against it. **Until that comparison is made,
no run in this directory should be described as the published run.**

## What it is good for regardless

`tox21-hybrid-64dad328/tox21/*_scores.csv` holds per-molecule test predictions
for all 12 assays (`graph_id, assay, true_label, ensemble_logit,
ensemble_probability`), with per-seed variants and reliability bins. Every
prediction-derived quantity — ROC, PR, Brier, ECE, reliability curves, the
per-assay tables — is recomputable from these without retraining and without
the weights. Only Integrated Gradients, the motif coherence built on it, and
anything on new molecules or new splits needs a run.
