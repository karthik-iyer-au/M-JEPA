# archive/ — the checkpoint archive

Weights from reproduction runs live here, tracked by Git LFS, so that one
`git clone` plus `git lfs pull` yields the code, the data and the weights
together.

**This directory is empty of weights until a reproduction run fills it.** The
manuscript-run weights are *not* recoverable — see `tools/archive/README.md`
for the audit that establishes that, and
`reports/wandb_record/CORRECTION_DRAFT.md` for what is being said about it.
Nothing here reconstructs them; a run produces new weights from the pinned
config.

## Layout

```
archive/
  README.md
  pretrain/
    encoder.pt                      # the pretrained encoder (~4.4 MB fp32)
    encoder.manifest.json
  finetune/
    tox21_<ASSAY>_seed<N>.pt        # 12 assays x 3 seeds = 36 checkpoints
    tox21_<ASSAY>_seed<N>.manifest.json
```

Every `.pt` has a sibling manifest written by `tools/archive/manifest.py`,
carrying the config and its canonical hash, the split record, the seed, the
metrics, the environment (library versions, hardware), the git description, and
both hashes: the file's SHA-256 and the state-dict hash. The file hash proves
the bytes survived transport; the state-dict hash proves the weights are the
ones the run produced.

## Fetching

A fresh clone writes a ~130-byte pointer in place of each file:

```bash
git lfs install
git lfs pull --include="archive/**"
```

`GitLfsBackend.get` detects an unfetched pointer and says so, rather than
handing a 130-byte text file to `torch.load`.

## Writing

```python
from tools.archive.storage import get_backend
backend = get_backend("git-lfs")           # defaults to archive/
backend.put("/path/to/encoder.pt", "pretrain/encoder.pt")
```

The backend copies, verifies the SHA-256 round-trip, and **refuses any key that
`.gitattributes` does not route through Git LFS** — asking Git itself via
`git check-attr`, not matching the pattern by hand. That refusal is the point:
a 250 MB blob committed as a raw Git object cannot be removed without
rewriting history for everyone who cloned.

It does not stage or commit. A training run can write here; it cannot push.

## Why Git, when the brief said not Git

The original instruction was durable storage, *not* Git. That was written when
the artifact sizes were unknown. They were then measured: the published encoder
is 1,102,848 parameters, about **4.4 MB** in fp32, and a full set of one encoder
plus 36 fine-tuned checkpoints is roughly **250 MB**. At that size the reason to
keep weights out of Git — that a clone should not drag hundreds of gigabytes —
does not apply, and being able to clone code, data and weights together is worth
more than the separation. The decision was taken deliberately on 2026-12-19,
and `LocalDirBackend` still refuses in-repo destinations, so the change is
scoped to this one backend rather than being a hole in the old guard.

The cost is quota: the repository already holds ~977 MB of LFS objects against
GitHub's 1 GB free allowance, so this needs a paid data pack (50 GB storage and
50 GB bandwidth). Bandwidth is the constraint to watch — each full LFS clone
pulls over a gigabyte.

A Zenodo deposit remains the right home for a *citable* copy, because a DOI
survives a repository being renamed, rewritten or deleted and has no bandwidth
cliff. The Git copy is for people reproducing; the DOI is for people citing.
