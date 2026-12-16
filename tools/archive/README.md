# Checkpoint archive

Tooling to make a training run recoverable after the GPU instance that produced
it is gone. Written before a reproduction run, not after one, because every
check here is cheaper to fail now than to discover later.

## Why this exists

The manuscript-run weights for this project are not recoverable. The audit
behind that statement:

| Place checked | Result |
| --- | --- |
| Git, all 314 refs (`git ls-tree -r` over every branch tip) | The only `.pt`/`.pth`/`.ckpt` files anywhere are two vendored MolCLR baselines under `third_party/`. No M-JEPA encoder or fine-tuned checkpoint on any branch. |
| GitHub Actions artifacts | `total_count: 0`. The collectors in `scripts/ci/collect-phase*-artifacts.sh` use `actions/upload-artifact@v4` with no `retention-days`, so the 90-day default applied and the records are gone. |
| GitHub releases | None. |
| Git LFS | `.gitattributes` tracks `*.parquet` only. No weights. |
| Off-instance upload in the code | None. A search for `s3://`, `gs://`, `boto3`, `google.cloud.storage`, `huggingface_hub`, `wandb.Artifact`, `log_artifact`, `rclone`, `azure` across the tree matches one file, `reports/REPORTING_DIAGNOSTICS.md`, and only about W&B *reports*. The `wandb-history` and `wandb-events` artifacts that do exist in the project are created by the W&B client itself, not by this code, and hold run history, not weights. |
| Checkpoint paths in the code | `ckpts/pretrain`, `outputs/grid_ckpts`, `outputs/sweep_ckpts`, `${PRETRAIN_DIR}/encoder.pt` — all relative, all local to a Vast.ai instance that no longer exists. |
| The Vast.ai volume (`/data/mjepa/experiments/<run-id>`) | **Gone.** The instances no longer exist (author, 2026-12-16), so the volume cannot be mounted or listed. This was the last remaining place the weights could have been, and it closes the audit. |
| W&B (`karthik-iyer-la-trobe-university/m-jepa`) | **Measured, not assumed:** `python -m tools.archive.wandb_export --verdict` inspected 163 runs across the pretrain, finetune, tox21, grid and sweep stages — 1,791 attached files, **0 with a weight extension**. W&B stores `config.yaml`, `output.log`, `wandb-metadata.json`, per-assay score CSVs and its own history/event artifacts. No `encoder.pt`, no `model` or `checkpoint` artifact type. |

The weights are gone. A reproduction run is the only way to get them back.

What W&B *does* still hold changes what a reproduction has to cover. Verified
by downloading them from run `tox21-hybrid-64dad328`:

- **`config.yaml`, 11,096 bytes** — the fully resolved run config, which is the
  22 values `pin` reports as unpinnable (see below).
- **`tox21/tox21_<assay>_scores.csv`** — per-molecule test predictions
  (`graph_id, assay, true_label, ensemble_logit, ensemble_probability`); 727
  molecules for NR-AR, one file per assay.
- **`tox21/tox21_<assay>_scores_by_seed.csv`** and
  `tox21/tox21_<assay>_reliability_bins.json` — the same per seed, plus the
  calibration bins.
- `wandb-metadata.json`, `output.log`, and 16,210 runs' summary metrics.

So anything computed *from predictions* — ROC/PR, Brier, ECE, reliability
curves, the per-assay tables — is recomputable from the archive without
retraining. Only work that needs the weights themselves (Integrated Gradients
and the motif coherence built on it, any new molecule, any new split) requires a
run. Worth deciding which of those the resubmission actually needs before paying
for GPU time.

## The commands

```bash
# 1. What config would a rerun actually use, and what is missing from it?
PYTHONPATH=. python -m tools.archive.pin --stage tox21 --out pin_tox21.json

# 2. Can a checkpoint survive save -> storage -> fresh process -> evaluation?
PYTHONPATH=. python -m tools.archive.roundtrip \
    --archive-root /data/mjepa/archive --report proof.json

# 3. Does W&B hold the weights? (it does not; this measures it)
PYTHONPATH=. python -m tools.archive.wandb_export --verdict

# 4. Copy the run record out of W&B while the account is still reachable,
#    including one run's config and per-molecule score CSVs.
PYTHONPATH=. python -m tools.archive.wandb_export \
    --out /data/mjepa/archive/wandb --download tox21-hybrid-64dad328

# 5. Is an existing archive still intact?
PYTHONPATH=. python -c "
from pathlib import Path
from tools.archive.manifest import load_manifest, verify_manifest
root = Path('/data/mjepa/archive')
print(verify_manifest(load_manifest(root/'<run_id>/manifest.json'), root))"
```

`roundtrip` exits non-zero on any failed check. Run it on the GPU box, with the
real `--archive-root`, before launching the reproduction.

Commands 3 and 4 need credentials for `api.wandb.ai`: either `WANDB_API_KEY` in
the environment, or a network proxy that injects HTTP Basic auth for that host.
They talk to the GraphQL endpoint directly rather than through the `wandb`
client, which on 0.31 defaults to a different host and blocks on a local service
process.

## What cannot be pinned

`pin` resolves `scripts/ci/train_jepa_ci.yml` against the workflow's `env:`
block and sorts every value into three buckets. For the `tox21` stage on a push
event: **64 pinned, 2 runtime-supplied, 22 not pinnable**.

The 22 are not incidental. They include `gnn_type`, `hidden_dim`, `num_layers`,
`mask_ratio`, `ema_decay`, `temperature`, `lr`/`learning_rate`, both batch
sizes, and both epoch counts — the architecture and the optimisation recipe.
`scripts/ci/bestcfg_policy.yml` declares them `bestcfg_only`, meaning they are
read at run time from the best-config exported by the W&B hyperparameter sweep,
and the workflow pins the sweeps it came from:

```
WANDB_ENTITY  = karthik-iyer-la-trobe-university
WANDB_PROJECT = m-jepa
WANDB_SWEEP_ID1 = ey6pd85u
WANDB_SWEEP_ID2 = ongqx38g
GRID_MODE = wandb
CI_PHASE1_FORCE_REUSE_GRID = 1
CI_PHASE2_FORCE_REUSE_PHASE2_IDS = 1
```

Those last two mean the manuscript run *reused* earlier grid results rather than
recomputing them, so the chosen values exist only in W&B. Note also that
`hidden_dim` and `num_layers` appear in the stage YAML with defaults (384 and 4)
*and* are declared `bestcfg_only`; which of the two won is not determinable from
the repository.

### The gap is real, and only the W&B record can close it

The exported config of the newest finished `tox21-hybrid` run
(`tox21-hybrid-64dad328`, 2026-01-17) does **not** match the repository's
defaults:

| Value | What the repository would give | W&B run config |
| --- | --- | --- |
| `gnn_type` | not set in the `tox21` stage at all; `mpnn` is what `reports/ig_ablation` recorded | `dmpnn` |
| `hidden_dim` | 384 (`TOX21_HIDDEN_DIM` default) | 256 |
| `num_layers` | 4 | 4 |
| `pretrain_epochs` | 3 | 2 |
| `finetune_epochs` | 30 | 100 |
| `encoder_lr` | 3.0e-6 stage default, 1e-5 under the `__hybrid__` override | 1e-05 |
| `head_lr` | 0.00025 stage default, 3e-4 under `__hybrid__` | 0.0003 |

Two of these resolve cleanly: the learning rates match the `__hybrid__` block in
`scripts/ci/per_task_hparams/tox21_hparams.yaml`, which is what a hybrid run
should use. The rest do not. A rerun from the repository's own defaults would
use a different architecture (`mpnn` rather than `dmpnn`), a *wider* hidden
dimension (384 rather than 256) and a much shorter fine-tuning schedule (30
epochs rather than 100) than the run W&B records.

Also worth knowing before planning a sweep: of the two sweep ids the workflow
pins, `ey6pd85u` has 17 runs and `ongqx38g` has **0 runs, state `PENDING`** —
it never ran.

Consequence, stated plainly: **a rerun from this commit's defaults alone would
be a new experiment, not a reproduction of the published numbers.**

That is now avoidable. The export was done on 2026-12-16 and the published run
identified: `tox21-hybrid-64dad328`, whose resolved `config.yaml` is committed
at `reports/wandb_record/tox21-hybrid-64dad328/config.yaml`. Supply those values
via `extra_env` at step 3 rather than letting the stage defaults apply, and the
rerun targets the published configuration instead of the repository's.

## Were the old weights ever exported? No.

`scripts/ci/collect-tox21-artifacts.sh` exported stage outputs, IG
explanations, metrics CSVs, the gate env file and logs. It referenced no
checkpoint of any kind. Worse, every copy helper returned 0 on failure — when
the remote directory was missing, and after rsync, scp and tar had all failed —
so `set -e` could not see a failed copy, and `if-no-files-found: warn` on the
upload step let an empty artifact through. **A green CI run therefore proves
that the Tox21 numbers were printed, not that the model behind them survived.**

That is now gated. See *Requiring the weights* below.

### The old Vast volume is gone

The place to look would have been
`/data/mjepa/experiments/<paper workflow run id>` on the Vast volume. **Those
instances no longer exist** (author, 2026-12-16), so the volume cannot be
checked and the published weights are not recoverable. This section is kept as
the record of why, not as a task.

One false positive to rule out, because a future session will hit it: a path of
that name *does* exist inside the development container.

```
$ findmnt -T /data
TARGET SOURCE   FSTYPE OPTIONS
/      /dev/vda ext4   rw,relatime,...
```

`/data` is on the container's own root disk, not an attached volume. Its 177
`experiments/` subdirectories are named with Unix timestamps from the current
day and were still being created while the test suite ran; they are this
repository's test fixtures. A recursive search for `*.pt`, `*.ckpt` and
`*.safetensors` anywhere under `/data` returns **zero files**. Finding that path
is not finding the archive.

The consequence: there is nothing to archive and re-evaluate, so the cheap path
is closed and a rerun is the only path. See *What a rerun can and cannot claim*
below for what that rerun is allowed to say.

### Requiring the weights

`scripts/ci/verify_weight_export.py` hashes every collected checkpoint into
`weights_manifest.json` (path, size, SHA-256) and checks it against an
expectation the caller declares:

| declaration | what is required |
| --- | --- |
| `TOX21_TASKS` + `TOX21_SEEDS` | every `<assay>/seed_<seed>/ft_best.pt` |
| `TOX21_TASKS` only | at least one usable checkpoint per assay |
| neither | only that *some* checkpoint was collected |

The expectation is declared, never inferred from what landed on disk: inferring
it would make a run that exported nothing expect nothing and pass, which is the
defect being fixed. A file under 256 bytes counts as truncated, which catches a
failed transfer that left a short file in place. `TOX21_REQUIRE_WEIGHTS=0`
downgrades the gate to a warning, and the `baseline` stage sets it, because that
stage evaluates the frozen encoder and fine-tunes nothing.

## What a rerun can and cannot claim

One route back to the published results is closed, one is open:

| route | status |
| --- | --- |
| The weights themselves | **Gone.** The Vast instances no longer exist (author, 2026-12-16), and nothing was ever exported — see above. |
| The config that produced them | **Recovered, 2026-12-16.** The published run is `tox21-hybrid-64dad328` with baseline `tox21-baseline-8b104ecf`: `dmpnn`, hidden 256, 4 layers, 100 fine-tune epochs, `encoder_lr` 1e-05, `head_lr` 3e-04. Identified by matching the manuscript's eight aggregate means; see `reports/wandb_record/PUBLISHED_TABLE_AUDIT.md`. |
| The published run's predictions | **Archived.** All 12 assays, per-molecule and per-seed, for both runs. |

So a rerun now has a real target, and it **can** claim to be a reproduction
attempt of a named run under a known config, with hash-verified checkpoints
this time. That is what this archive is built to deliver.

Three things still constrain what it may say:

1. **Compare against `reports/wandb_record/tox21_table2_corrected.csv`, not
   published Table 2.** The published per-assay column mixes two
   identically-configured repeats, so a rerun scored against it would appear to
   miss on NR-PPAR-γ, SR-ARE and NR-AR-LBD for reasons unrelated to the rerun.
2. **Expect run-to-run spread to dominate small per-assay effects.** Three
   repeats of this config differ by up to 0.087 ROC-AUC on one assay. A single
   rerun landing near, but not on, a published per-assay value is the expected
   outcome, not a failure to reproduce. Run enough repeats to say which.
3. **The paper stands as published.** A rerun is new work that cites it; it does
   not revise it, and nothing here is a proposed edit to it.

Much of what a rerun was wanted for no longer needs one: every
prediction-derived quantity (ROC, PR, Brier, ECE, reliability curves, the
per-assay tables) is recomputable from the archived predictions with
`tools/archive/recompute_from_predictions.py`. Only Integrated Gradients, the
motif coherence built on it, and anything on new molecules or splits needs the
weights back.

## Order of work

Each step is cheap and the next one depends on it, so run them in this order.
Only the last costs GPU money.

0. ~~Look for the old weights first.~~ **Closed.** The Vast instances that held
   them are gone (author, 2026-12-16), so there is nothing to recover and
   steps 3–5 are the only path. Do not spend time re-checking
   `/data/mjepa/experiments` from a container; see *The old Vast volume is
   gone* above for why that path looks like a hit and is not.
1. ~~Export the W&B run record~~ **Done, 2026-12-16.** 6000 runs pulled and the
   surviving part committed to `reports/wandb_record/`, including one run's
   resolved `config.yaml` and all 12 assays' per-molecule predictions. Read
   that directory's README: it holds the published run's config and both the
   hybrid and baseline runs' per-molecule predictions.
2. ~~Identify the published run.~~ **Done, 2026-12-16**, once the author
   supplied the accepted manuscript. It is `tox21-hybrid-64dad328` with
   baseline `tox21-baseline-8b104ecf`; all eight aggregate means match to three
   decimals. Re-check at any time with
   `python tools/archive/verify_published_table.py`.
2b. **Decide what actually needs a rerun.** Metrics, calibration and the
   per-assay tables can be recomputed from the downloaded per-molecule scores.
   Only attribution work (IG, motif coherence) and anything on new molecules or
   splits needs the weights.
3. ~~Pin with that run's config.~~ **Done, 2026-12-16.** The 22 unpinnable
   values are recovered from the archived run records by
   `python tools/archive/published_config.py`, which writes
   `reports/wandb_record/published_config.json` and exits non-zero if the
   recovered values stop matching manuscript Table S16. Note it takes **two**
   runs: `pretrain-67eb7b94` fixes masking and the objective,
   `tox21-hybrid-64dad328` fixes the fine-tuning recipe.
4. **Prove the archive.** Half done.
   - *Architecture:* **done.** `roundtrip` now passes 18/18 on the published
     `dmpnn` 256/4, and on `mpnn`, `gcn`, `gat`, `gine` and `attentivefp`.
     Three of those could not be built by the proof before 2026-12-16.
   - *Durable storage:* **not done, and it cannot be done from here.** The
     passing run used `--allow-ephemeral-root` because no persistent volume
     exists in this environment. Before paying for anything, rerun on the GPU
     box **without** that flag and with the real `--archive-root`:

     ```bash
     PYTHONPATH=. python -m tools.archive.roundtrip \
       --archive-root <persistent-volume>/archive \
       --gnn-type dmpnn --hidden-dim 256 --num-layers 4 \
       --report proof.json
     ```

     If that fails, nothing after it is worth paying for.
5. **Run.** Archive each pretrained encoder and each fine-tuned checkpoint as it
   is produced, not at the end — a reclaimed instance takes everything still on
   local disk.
6. **Verify** (command 5) from a different machine, before trusting the archive.

## Archive layout

```
<archive-root>/<run_id>/
    manifest.json        # the record below
    checkpoint.pt        # or encoder.pt, head.pt, ... one entry per artifact
```

`manifest.json` (`tools/archive/manifest.py`, schema version 1) carries:

- `run_id`, `stage`, `dataset`, `seeds`
- `config` and `config_sha256` — the effective config, hashed canonically
- `splits[]` — per split: `size`, `positives`, and `members_sha256`, a hash over
  the **sorted** member SMILES. Sorted so it identifies the set rather than one
  loader's emission order; over SMILES rather than row indices so it survives a
  re-read of the CSV. `split_id` is its first 16 hex characters.
- `artifacts[]` — per file: `role`, `bytes`, `file_sha256`, and
  `encoder_state_sha256`
- `metrics`
- `source` — commit, branch, and whether the tree was dirty
- `environment` — Python, torch, CUDA, numpy, PyG, RDKit, scikit-learn, GPU names
- `result_class` — `production`, `reduced_budget_ablation`, or `smoke`

### Two hashes, deliberately

`file_sha256` hashes the serialised bytes and proves transport. `encoder_state_sha256`
is `utils.checkpoint.compute_state_dict_hash` over tensor contents and proves the
weights are the ones the run produced, independent of how they were written. A
file hash alone is defeated by re-serialising altered weights, which
`tests/tools/test_archive.py::test_altered_weight_fails_the_encoder_state_hash`
demonstrates.

### `result_class` keeps the ablation separate

The reduced-budget IG ablation in `reports/ig_grid_data/` is directional
evidence at 20/20 epochs with IG capped at 250 molecules per assay, as its own
README states. Any archive of that work takes
`result_class: "reduced_budget_ablation"`; the published ESOL/Tox21 protocol
takes `"production"`. The field is validated on construction, so the two cannot
be conflated by omission.

## What the proof actually proves

`roundtrip` trains a small model on real bundled Tox21 data with a real
Bemis–Murcko scaffold split, archives it, then restores it **in a separate
Python process** and re-evaluates. Eighteen checks, all of which must pass:

1. the evaluation was not empty, and
2. no split was empty, and
3. the test split held both classes, and
4. the metrics were defined — four guards against a *vacuous* pass, below;
5. the restore ran in a different PID;
6. the archived file's SHA-256 matches the manifest;
7. every encoder tensor is bitwise equal to the one saved;
8. every head tensor likewise;
9. the raw logits hash identically before and after;
10–13. `roc_auc`, `pr_auc`, `n` and `positives` are *exactly* equal, not within
   a tolerance — a restored model in `eval()` mode on the same inputs has no
   legitimate source of drift, and a tolerance would only hide one;
14. the test split's `split_id` is reproduced from the manifest's config alone;
15. the calibrator was actually fitted, not recorded as skipped;
16. its state is restored from the archived JSON exactly;
17. calibration is **not** the identity — a temperature of exactly 1.0 would
   make check 18 pass while proving nothing;
18. the calibrated probabilities — the numbers a paper reports — hash
   identically before and after the round trip.

### Why the calibrator is checked separately

Encoder and head are not the last thing between a molecule and a published
number. The pipeline fits a calibrator on the validation split and applies it
to the test logits, so an archive can restore both weight tensors bitwise and
still report different probabilities. Checks 15–18 close that gap; the clause
about the identity calibrator is there because the comparison is otherwise
satisfiable by a calibrator that does nothing.

Only two of the three calibration methods this repository supports can be
archived at all:

| method | persisted state | restorable |
| --- | --- | --- |
| `temperature` (the default) | one float | yes |
| `platt` | `coef`, `intercept` | yes |
| `isotonic` | `status`, `type`, `n_samples` | **no** |

`experiments/case_study.py` fits an `IsotonicRegression` on the validation
probabilities and discards it, persisting only the three descriptive fields.
An isotonic-calibrated run therefore cannot have its calibrator restored from
the archive; it would have to be refitted, which needs the validation split
*and* that split's logits from the restored model. `fit_calibrator` refuses
isotonic with that explanation rather than appearing to cover it.

Tox21 assays are heavily imbalanced, so a reduced molecule budget routinely
yields a validation split with one class and no calibrator can be fitted. That
is a property of the budget, not a defect in the archive, but it must never
pass silently: the proof fails by default and `--allow-uncalibrated` makes it
continue while recording `calibrator_restore_proven` as **NOT PROVEN**, with
the headline reading `PROOF PASSED WITH GAPS`.

The first four exist because the harness once passed without them. Run after
`tests/data`, which replaces `data.scaffold_split` in `sys.modules`, the proof
got an empty test split, evaluated nothing, and reported success: two empty
logit vectors hash identically (`e3b0c442…`, the SHA-256 of the empty string)
and every metric is `None` on both sides. A proof that compares nothing must
fail, so now it does.

Measured on this repository, CPU, 400 molecules of `NR-AR`, 3 epochs:
**18/18 passed** in 8.1–8.9 s across repeated runs (6 to 19 s historically,
depending on what else the box is doing). Splits 320/40/40 with 6/1/4 positives; test `roc_auc`
0.6319444444444444 identical across the process boundary. Across three
independent runs the split ids (`6cf62db0d132524c`, `de2d3dd55ccc0bae`,
`039b7019502c5e11`), the logits hash (`bbd44ba2ec3e2dd3…`) and even the
checkpoint's file SHA-256 (`ae5b49395fdb5565…`) were byte-identical, so the
proof is reproducible and not only self-consistent. The fitted temperature was
0.8907723426818848, moving the reported probability by up to 1.667e-02, and the
calibrated probability vector hashed to `f47a2cf6064b86dc…` on both sides of
the process boundary. The roc_auc is a smoke number and means nothing about
the model.

Both failure modes were confirmed by mutation rather than assumed. Tampering
with the archived `calibrator.json` is caught by the manifest's file SHA-256
before the calibrator is even applied. Making the restoring process apply a
temperature 1.000001x off — a change too small to alter any rounded metric —
fails check 18 with `before=f47a2cf6064b86dc… after=85fddc87598596ae…`.
Disabling the identity guard while calibration was a no-op fails check 17.

### Why the restore is strict

The repository's normal load path is not. `utils.checkpoint.load_state_dict_forgiving`
resizes and drops tensors whose shapes disagree and reports success;
`safe_load_checkpoint(allow_missing=True)` returns `{"encoder": {}}` and lets
training continue from random initialisation; and `scripts/commands/tox21.py`
retries with `allow_shape_coercion` enabled after a mismatch, overriding the
`allow_shape_coercion: false` in the stage config. Each is reasonable for a
smoke test and ruinous for an archive: together they produce a run that reports
numbers while having silently failed to restore. `roundtrip` therefore loads
with `strict=True`, raises `RestoreError` on any mismatch, and compares tensors
bitwise.

## Storage

`tools/archive/storage.py` implements one backend, `local`, and refuses the
others by name rather than pretending. `LocalDirBackend` rejects an archive root
under `/tmp`, `/var/tmp`, `/dev/shm` or `/run`, and rejects any path inside the
git working tree, so a run cannot finish and only then reveal that its weights
were ephemeral or about to be committed. Durability is the directory's property:
point it at a mounted persistent volume.

`s3`, `gcs`, `zenodo` and `hf` are declared and unconfigured — no credentials
exist in this environment. Requesting one raises `NotConfigured` with the reason.
Archive locally first, then transfer with a tool that holds the credentials.

## Tests

```bash
PYTHONPATH=. python -m pytest tests/tools -o addopts="" -q
```

55 tests. Most are negative controls: a flipped bit, a truncated file, an
altered weight with a corrected file hash, a dropped state-dict key, an empty
encoder state, a width mismatch the forgiving loader accepts, a `/tmp` archive
root, a path traversal, an unknown schema version, an unknown `result_class`.
Each was confirmed to fail against the unguarded code before being committed.

`tests/tools/test_conftest_cleanup_is_safe.py` covers a separate bug found
while running the suite: `tests/conftest.py` ended every session with
`shutil.rmtree` over `outputs`, `reports`, `ckpts`, `analysis`, `cache` and
`wandb`, relative to the working directory. Run from the repository root that
**deleted the committed `reports/` tree** — the IG-grid snapshot and the
round-2 response letter included — and on a Vast instance it deleted live stage
outputs. The fixture now skips any directory that existed when the session
started or that git tracks. The tests run the real fixture in a throwaway git
repository and were confirmed to go red against the unguarded version.

One consequence worth knowing: because cleanup no longer wipes `reports/`, a
suite run now leaves `reports/benchmark_<timestamp>.csv` and `.json` behind.
Delete them before committing, or add them to `.gitignore`.

Several tests in `tests/data`, `tests/experiments`, `tests/training` and
`tests/utils` fail in a container without `pyarrow`/`fastparquet`, `seaborn`, or
a working `pydantic` build. Those are environment gaps, not regressions.
