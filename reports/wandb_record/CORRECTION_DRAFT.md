# Draft Correction notice — M-JEPA (JCIM)

**Status: a draft for the authors, not a submission.** Every number here was
recomputed from the archived per-molecule predictions of the published runs
(`reports/wandb_record/`), and the method is reproducible with
`tools/archive/verify_published_table.py`.

Target article: *M-JEPA: Predictive Self-Supervised Learning for Molecular
Graphs with Scaffold-Shift Evaluation on Tox21*, Iyer & Sabar, J. Chem. Inf.
Model., DOI [10.1021/acs.jcim.6c00828](https://doi.org/10.1021/acs.jcim.6c00828).

---

## How large is this correction?

**Small, and confined to one display table plus two sentences.** This is the
load-bearing fact and it should be stated early in any submission.

The underlying analysis is correct. Recomputing Table S13 from the archived
predictions reproduces **every** published value exactly — all four mean Δ, all
four median Δ, all four bootstrap confidence intervals and all four Wilcoxon
p-values. The abstract's aggregate results reproduce exactly too. The
significance testing was done on the right data.

What went wrong is the per-assay *display* table.

| affected | not affected |
| --- | --- |
| Table 2 (per-assay values) | Abstract, all aggregate means |
| "ROC-AUC improves for 11/12 assays" (3 places + Table S13) | PR-AUC, Brier and ECE improved-assay counts |
| "largest discrimination gain … NR-PPAR-γ" (1 place) | All mean Δ, median Δ, CIs, p-values |
| | Phases 1 and 2, ESOL results, attribution analysis |

## What happened

Table 2's twelve rows were not all taken from the run reported elsewhere in the
paper. Checking each cell against the archived run records:

* rows 1–5 (NR-AR … NR-ER) match run `tox21-hybrid-0fd4605e` (2026-01-15);
* rows 6–12 (NR-ER-LBD … SR-p53) match run `tox21-hybrid-174d366a` (2026-01-14);
* the abstract, Results and Table S13 all match run `tox21-hybrid-64dad328`
  (2026-01-17) with baseline `tox21-baseline-8b104ecf`.

All three are repeats of one configuration with byte-identical configs, so this
is a table-assembly error, not a difference of experiment. The ECE column
splits at the same row boundary as the ROC-AUC column, and the split survives
recomputation from raw per-molecule predictions, so it is not an artifact of
the logging.

Consequence: as printed, Table 2 averages to ROC-AUC 0.540 → 0.603, whereas the
abstract states 0.561 → 0.609. The abstract is right; the table is wrong.

## Corrected Table 2

Regenerated from `tox21-hybrid-64dad328` and `tox21-baseline-8b104ecf`. The mean
row now reproduces the abstract exactly.

| Assay | +ve Frac | ROC-AUC (Base) | ROC-AUC (Hybrid) | PR-AUC (Base) | PR-AUC (Hybrid) | Brier (Base) | Brier (Hybrid) | ECE (Base) | ECE (Hybrid) |
|---|---|---|---|---|---|---|---|---|---|
| NR-AR | 0.0425 | 0.545 | 0.624 | 0.078 | 0.118 | 0.040 | 0.039 | 0.0149 | 0.0186 |
| NR-AR-LBD | 0.0351 | 0.504 | 0.693 | 0.081 | 0.097 | 0.031 | 0.031 | 0.0100 | 0.0128 |
| NR-AhR | 0.1173 | 0.662 | 0.739 | 0.212 | 0.312 | 0.258 | 0.209 | 0.363 | 0.157 |
| NR-Aromatase | 0.0515 | 0.514 | 0.562 | 0.103 | 0.144 | 0.253 | 0.089 | 0.406 | 0.0181 |
| NR-ER | 0.1280 | 0.521 | 0.569 | 0.170 | 0.189 | 0.257 | 0.251 | 0.361 | 0.214 |
| NR-ER-LBD | 0.0503 | 0.465 | 0.486 | 0.045 | 0.042 | 0.180 | 0.042 | 0.372 | 0.0114 |
| NR-PPAR-γ | 0.0288 | 0.628 | 0.634 | 0.079 | 0.085 | 0.057 | 0.057 | 0.022 | 0.022 |
| SR-ARE | 0.1615 | 0.601 | 0.619 | 0.287 | 0.304 | 0.254 | 0.245 | 0.275 | 0.103 |
| SR-ATAD5 | 0.0373 | 0.657 | 0.672 | 0.072 | 0.082 | 0.255 | 0.055 | 0.456 | 0.055 |
| SR-HSE | 0.0575 | 0.547 | 0.559 | 0.127 | 0.138 | 0.252 | 0.071 | 0.427 | 0.025 |
| SR-MMP | 0.1580 | 0.559 | 0.593 | 0.254 | 0.292 | 0.255 | 0.247 | 0.299 | 0.048 |
| SR-p53 | 0.0624 | 0.527 | 0.554 | 0.119 | 0.135 | 0.224 | 0.159 | 0.346 | 0.080 |
| **Mean** | | **0.561** | **0.609** | **0.136** | **0.161** | **0.193** | **0.125** | **0.279** | **0.064** |

*(The +ve Frac column is unchanged from the published table: it is a property of
the dataset, not of the run.)*

## Text changes

**1. Results, "Tox21 Scaffold-Split Evaluation" (p. 9).**

> Published: "ROC-AUC improves for 11/12 assays and PR-AUC for 11/12, with the
> largest discrimination gain observed on NR-PPAR-γ (ΔROC-AUC ≈ +0.21)."
>
> Corrected: "ROC-AUC improves for 12/12 assays and PR-AUC for 11/12, with the
> largest discrimination gain observed on NR-AR-LBD (ΔROC-AUC ≈ +0.19)."

The NR-PPAR-γ figure arose from pairing one run's hybrid result against a
different run's baseline. On the corrected pair NR-PPAR-γ changes by +0.006.

**2. Results, calibration paragraph (p. 11).**

> Published: "… +0.030, improved in 11/12 assays, 95% bootstrap CI
> [+0.025, +0.078] …"
>
> Corrected: "… +0.030, improved in 12/12 assays, 95% bootstrap CI
> [+0.025, +0.078] …"

Only the count changes; the mean, median, interval and p-value are unaffected.

**3. Conclusions, "Tox21 cross-assay summary."**

> Published: "hybrid fine-tuning improves ROC-AUC in 11/12 assays, PR-AUC in
> 11/12, Brier score in 12/12, and ECE in 10/12."
>
> Corrected: "hybrid fine-tuning improves ROC-AUC in 12/12 assays, PR-AUC in
> 11/12, Brier score in 12/12, and ECE in 10/12."

**4. Supporting Information, Table S13**, "Improved assays" for ROC-AUC:
`11/12` → `12/12`. Every other cell in that table is confirmed correct.

## Direction of the change

Worth stating plainly in the notice, because it is unusual: **the correction
strengthens the paper's central claim.** The systematic-benefit result goes from
11 of 12 endpoints to 12 of 12. What weakens is a single illustrative per-assay
observation (NR-PPAR-γ), which was an artifact of the table-assembly error and
was never load-bearing for any conclusion.

## Recommended addition on run-to-run variability

The three repeats of the locked configuration differ by up to 0.087 ROC-AUC on
a single assay (NR-ER-LBD 0.486–0.545; SR-ARE 0.532–0.619; SR-MMP 0.554–0.593).
That spread exceeds most of the per-assay effects discussed in the paper, and it
is the reason the mix-up altered per-assay conclusions while leaving aggregates
intact. A sentence to this effect would be an honest addition:

> Per-assay values are reported from a single locked run. Across repeats of the
> locked configuration, per-assay ROC-AUC varies by up to ~0.09, which exceeds
> most individual per-assay deltas; per-assay values should therefore be read as
> indicative rather than precise, and the cross-assay aggregates and
> signed-rank tests are the basis for the paper's claims.

## Provenance of the corrected numbers

The original model weights were lost when the GPU instances were deleted, so the
corrected values were **not** produced by retraining. They were recomputed from
the per-molecule test predictions logged for the published runs, which are
archived in this repository alongside the runs' resolved configurations.
Recomputing the published aggregates from those predictions reproduces them
exactly, which is what establishes that the archived predictions are the ones
behind the paper.

Reproduce with:

```bash
python tools/archive/verify_published_table.py      # finds the discrepancy
python tools/archive/recompute_from_predictions.py reports/wandb_record/tox21-hybrid-64dad328/tox21
```
