# ig_ablation — provenance

**These are not the published ESOL/Tox21 numbers, and they are superseded.**
Read this before quoting anything in this directory.

Every figure below is read from a file in this directory; nothing is inferred
except where the text says so.

## What this is

A **single cell**: one assay, one seed, one split, two arms (`jepa` and
`contrastive`). It is not the grid.

| Fact | Value | Source |
| --- | --- | --- |
| Split strategy | scaffold | `ablation_summary.json` → `diagnostics.split_strategy` |
| Split seed | 42 | `ablation_summary.json` → `diagnostics.split_attempts[0].seed` |
| Split sizes | train 5806 / val 726 / test 726 | `jepa_result_summary.json` → `split_summary` |
| Test positives | 30 | same |
| Labels retained / dropped NA | 7258 / 565 | `ablation_summary.json` → `diagnostics.label_filter_counts` |
| Encoder | `mpnn`, hidden 256, 3 layers, `add_3d` false, edge_dim 7 | `ablation_summary.json` → `diagnostics.encoder_config` |
| Head ensemble size | 1 | `ablation_summary.json` → `diagnostics.head_ensemble_size` |
| Pretrain epochs reached | 25 | `run_excerpt.log` (`Epoch n/25`) |
| Molecules explained | 722 (726 with a motif) | `coherence_metrics.json` → `n_molecules` |
| Evaluation name | `full_finetune` | both `*_result_summary.json` |

Recorded metrics, verbatim:

| Arm | roc_auc | pr_auc | brier | ece |
| --- | --- | --- | --- | --- |
| jepa | 0.6358716475095785 | 0.06685506985652066 | 0.0396014185873478 | 0.010636679567093466 |
| contrastive | 0.7068965517241379 | 0.15634398462441768 | 0.03867015604667624 | 0.009861362645487193 |

## Which assay

**Not recorded.** No file in this directory names an assay. The positive rate
is 308/7258 = 4.24%, which matches the rate `../ig_grid_data/README.md`
attributes to NR-AR, but that is an inference, not a record. Treat the assay as
unidentified until a run log confirms it.

## Why it is superseded

`../ig_grid_data/README.md` says of exactly this kind of result:

> NOTE ON EARLIER PARTIAL SNAPSHOTS: 2/4/8-cell intermediate aggregates were
> NR-AR-heavy (the noisy 4.2%-positive assay) and over-indexed on atom-level
> metrics; they suggested "contrastive wins decisively." The balanced 12-cell
> grid does not support that.

This directory is one such snapshot, and it shows the pattern that warning
describes: contrastive ahead on roc_auc (0.707 vs 0.636) and on atom-level
concentration (`atom_top20pct_mass_mean` 0.537 vs 0.502). The balanced grid in
`../ig_grid_data/` — 4 assays x 3 seeds x 3 arms, 2964 paired molecules — is the
result to cite. Its motif-level finding runs the other way.

## Relationship to the manuscript

None of these numbers are the published ESOL/Tox21 results
(<https://doi.org/10.1021/acs.jcim.6c00828>). This is a reduced-budget
exploratory cell. Archives built from it take
`result_class: "reduced_budget_ablation"` — see `tools/archive/manifest.py`.
