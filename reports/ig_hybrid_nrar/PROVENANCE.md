# ig_hybrid_nrar — provenance

**These are not the published ESOL/Tox21 numbers, and they are superseded.**
Read this before quoting anything in this directory.

Every figure below is read from a file in this directory.

## What this is

A **single cell** in hybrid evaluation mode: one assay (the directory name says
NR-AR), one seed, one split, two arms (`jepa` and `contrastive`).

| Fact | Value | Source |
| --- | --- | --- |
| Split strategy | scaffold | `jepa_result_summary.json` → `diagnostics.split_strategy` |
| Split sizes | train 5806 / val 726 / test 726 | `jepa_result_summary.json` → `split_summary` |
| Test positives | 30 | same |
| Molecules explained | 722 (726 with a motif) | `coherence_metrics.json` → `n_molecules` |
| Evaluation name | `full_finetune` | both `*_result_summary.json` |

Recorded metrics, verbatim:

| Arm | roc_auc | pr_auc | brier | ece |
| --- | --- | --- | --- | --- |
| jepa | 0.6206417624521072 | 0.06077436143176353 | 0.03965510088010005 | 0.011831715819250244 |
| contrastive | 0.6457375478927203 | 0.07296076033157306 | 0.041387379585496285 | 0.020946688377959835 |

Coherence, verbatim from `coherence_metrics.json`:

| Metric | jepa | contrastive |
| --- | --- | --- |
| `motif_top1_share_mean` | 0.5455265166423859 | 0.5344267349946139 |
| `atom_gini_mean` | 0.511163762735645 | 0.5647641525565896 |
| `atom_top20pct_mass_mean` | 0.48466611581833563 | 0.5416163516455217 |
| `salient_top20pct_largest_cc_frac_mean` | 0.7068068469037536 | 0.7128587677032013 |

## What is not recorded

`run_excerpt.log` here is 12 lines and names no epoch count, no IG step count,
no molecule cap and no seed. The split sizes match `../ig_ablation`, so the two
are probably the same split, but nothing in either directory states that. The
training budget for this cell is **unknown from the artifacts alone**.

## Why it is superseded

Single assay, single seed. `../ig_grid_data/README.md` warns that NR-AR-only
snapshots are noisy at a 4.2% positive rate and over-index on atom-level
metrics; this cell shows that signature (contrastive ahead on roc_auc, jepa
ahead only on `motif_top1_share_mean`). Cite the balanced 12-cell grid in
`../ig_grid_data/` instead.

## Relationship to the manuscript

None of these numbers are the published ESOL/Tox21 results
(<https://doi.org/10.1021/acs.jcim.6c00828>). Archives built from this cell take
`result_class: "reduced_budget_ablation"` — see `tools/archive/manifest.py`.
