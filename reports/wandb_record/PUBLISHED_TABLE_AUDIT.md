# Audit: the published Tox21 table against the surviving run record

**Status: a reproducible discrepancy, found 2026-12-16. The aggregate claims
hold. Several per-assay claims do not. The paper is published and is not being
changed — this is the provenance record for work that follows it.**

Reproduce with:

```bash
python tools/archive/verify_published_table.py reports/wandb_record/tox21_run_candidates.csv
```

It exits non-zero while the discrepancy stands.

## The published run is identified

The abstract states mean ROC-AUC 0.561 → 0.609 and mean ECE 0.279 → 0.064.
Searching the 49 archived runs that report all twelve assays, exactly one
hybrid run reproduces **all eight** stated means together with a baseline:

| | run | date | config |
| --- | --- | --- | --- |
| Hybrid | `tox21-hybrid-64dad328` | 2026-01-17 | `dmpnn`, hidden 256, 4 layers, 100 fine-tune epochs, `encoder_lr` 1e-05, `head_lr` 3e-04 |
| Baseline | `tox21-baseline-8b104ecf` | 2026-01-17 | same |

All eight agree to three decimal places — ROC-AUC 0.561/0.609, PR-AUC
0.136/0.161, Brier 0.193/0.125, ECE 0.279/0.064. That is not a coincidence
across eight independent statistics. **The text's aggregates are sound and
traceable**, and this run's per-molecule predictions are archived here, so they
are recomputable without the weights. Recomputing ROC-AUC and PR-AUC directly
from `tox21-hybrid-64dad328/tox21/*_scores.csv` reproduces the run's own
reported values, so the pipeline is self-consistent.

(`tox21-baseline-83308b52`, 2026-01-15, also matches; the two baselines agree to
four decimal places, so the pair cannot be narrowed further on these numbers.)

## Table 2 is not from that run

Taking each Table 2 ROC-AUC (Hybrid) cell and asking which archived run
reproduces it to three decimal places gives a clean split at row 6:

| Table 2 rows | assays | reproduced by |
| --- | --- | --- |
| 1–5 | NR-AR … NR-ER | `tox21-hybrid-0fd4605e` (2026-01-15) |
| 6–12 | NR-ER-LBD … SR-p53 | `tox21-hybrid-174d366a` (2026-01-14) |

The ECE (Hybrid) column splits at the same boundary, and the split survives
recomputation from each run's raw per-molecule predictions, so it is not an
artifact of W&B's summary metrics. `tox21-hybrid-64dad328` — the run the text's
aggregates come from — appears only where it happens to coincide with
`0fd4605e`.

All three runs have **byte-identical configs**; they are three repeats of the
same experiment on three dates. So this is not a mixture of different
experiments, it is a table assembled from more than one repeat of one.

The consequence is arithmetic: **six of the eight Table 2 columns do not average
to the mean the text attributes to them.**

| column | Table 2 averages | text states |
| --- | --- | --- |
| ROC-AUC (Base) | 0.5399 | 0.561 |
| ROC-AUC (Hybrid) | 0.6033 | 0.609 |
| PR-AUC (Base) | 0.1289 | 0.136 |
| PR-AUC (Hybrid) | 0.1550 | 0.161 |
| Brier (Base) | 0.1930 | 0.193 ✓ |
| Brier (Hybrid) | 0.1370 | 0.125 |
| ECE (Base) | 0.2793 | 0.279 ✓ |
| ECE (Hybrid) | 0.0921 | 0.064 |

## Which claims this touches

The prose about per-assay patterns follows Table 2; the aggregates follow
`64dad328`. Where those disagree, the per-assay claims change:

| claim in the text | as published (Table 2) | from the consistent pair |
| --- | --- | --- |
| "largest discrimination gain observed on NR-PPAR-γ (ΔROC-AUC ≈ +0.21)" | NR-PPAR-γ, **+0.208** | NR-PPAR-γ is **+0.006**; the largest is NR-AR-LBD at +0.189 |
| "ROC-AUC improves for 11/12 assays" | 11/12 | **12/12** |
| "ROC-AUC mean Δ = +0.048" | +0.063 | **+0.048** ✓ |

So the headline per-assay result — a large gain on NR-PPAR-γ — comes from
pairing one run's hybrid number against another run's baseline. Under the run
the abstract reports, that assay barely moves. The aggregate claim of a
systematic benefit is, if anything, *strengthened*: 12/12 rather than 11/12.

Run-to-run spread at a fixed config is itself large on some assays —
NR-ER-LBD 0.486–0.545, SR-ARE 0.532–0.619, SR-MMP 0.554–0.593 across the three
repeats — which is worth reporting whatever is done about the table.

## What this is for

**The paper is published and is not being changed.** This audit is not a list of
edits; it is the provenance record for work that comes *after* the paper, and it
exists so that nobody — including a future reproduction — silently inherits a
per-assay number that no single run produces.

`tox21_table2_corrected.csv` is Table 2 regenerated from the single consistent
pair. Its mean row is 0.5609 / 0.6086 / 0.1355 / 0.1615 / 0.1930 / 0.1246 /
0.2794 / 0.0637, which rounds to exactly the eight numbers the abstract states.
Every value comes from predictions archived in this directory, so it needs no
retraining.

Three practical consequences:

1. **Use the corrected column, not published Table 2, as the reproduction
   target.** A rerun compared against the published per-assay column would be
   scored against a mixture of two runs, and would appear to fail on NR-PPAR-γ,
   SR-ARE and NR-AR-LBD for reasons that have nothing to do with the rerun.
2. **Do not carry the per-assay claims forward.** Any follow-up work, talk or
   grant text that repeats "largest gain on NR-PPAR-γ, ΔROC-AUC ≈ +0.21" would
   be propagating the artifact rather than citing the paper's own run. The
   aggregate claims carry forward safely — they are sound and traceable.
3. **Report run-to-run spread in anything new.** Three identically configured
   repeats differ by up to 0.087 ROC-AUC on a single assay, which is larger than
   most of the per-assay effects discussed. Single-run per-assay numbers at
   three decimal places are not stable at this budget.

Whether a correction notice to the journal is warranted is the authors' call and
is deliberately not argued here.

## Caveat on provenance of the published values

Table 2's values here were transcribed with `pdftotext -layout` from page 13 of
the accepted manuscript, not read off a rendered image. An earlier by-eye
reading of that rotated table was off by one row in the ROC-AUC (Base) column
and briefly suggested a different conclusion; the transcription now lives in
`tools/archive/verify_published_table.py` so it can be checked directly against
the PDF rather than taken on trust.
