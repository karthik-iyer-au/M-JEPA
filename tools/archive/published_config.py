"""Resolve the published configuration from the archived W&B run records.

``pin.py`` reports 22 values for the ``tox21`` stage that the repository cannot
supply: they came from the W&B sweep at run time. This module fills them from
the run records rescued into ``reports/wandb_record/``, and says for each value
where it came from, so a rerun can be launched against the published
configuration rather than the repository's defaults (which differ).

Two runs are needed, because the published result is the product of two:

* a **pretrain** run, which wrote ``/data/mjepa/cache/pretrain/encoder.pt`` and
  fixes the masking and objective hyperparameters;
* a **tox21** run, which loads that encoder and fixes the fine-tuning recipe.

A W&B ``config.yaml`` holds the resolved config keys *and*, under
``_wandb.value.e.<hash>.args``, the literal command line. Neither alone is
complete -- ``mask_ratio`` and ``ema_decay`` are only in the args, and
``finetune_epochs`` and the class weights are only in the config keys -- so
both are parsed and merged.

Usage:
    python tools/archive/published_config.py reports/wandb_record
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import yaml

PUBLISHED_TOX21_RUN = "tox21-hybrid-64dad328"
PUBLISHED_BASELINE_RUN = "tox21-baseline-8b104ecf"
# The encoder path is a mutable cache location, so the pretrain run is
# identified by being the last finished one before the tox21 run, not by a
# recorded hash. See `caveats` in the emitted JSON.
PUBLISHED_PRETRAIN_RUN = "pretrain-67eb7b94"

# Table S16 rank 1 of the manuscript: the locked Phase-3 configuration.
# Checking the recovered values against it is what makes the identification
# more than a guess.
PUBLISHED_LOCKED_CONFIG = {
    "gnn_type": "dmpnn",
    "hidden_dim": 256,
    "num_layers": 4,
    "add_3d": 0,
    "contiguity": 0,
    "mask_ratio": 0.151,
    "ema_decay": 0.952,
}

_ARGS_RE = re.compile(r"args:\n((?:\s+- .*\n)+)")


def parse_args_block(text: str) -> dict[str, str | list[str] | bool]:
    """Pull the literal command line out of a W&B config.yaml."""
    match = _ARGS_RE.search(text)
    if not match:
        return {}
    tokens = [line.strip()[2:].strip('"') for line in match.group(1).splitlines()]
    out: dict[str, str | list[str] | bool] = {}
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if not token.startswith("--"):
            i += 1
            continue
        key = token[2:].replace("-", "_")
        values: list[str] = []
        j = i + 1
        while j < len(tokens) and not tokens[j].startswith("--"):
            values.append(tokens[j])
            j += 1
        out[key] = True if not values else (values[0] if len(values) == 1 else values)
        i = j
    return out


def resolved_keys(text: str) -> dict[str, object]:
    """Pull the resolved config keys (everything but the _wandb block)."""
    cfg = yaml.safe_load(text) or {}
    return {
        k: (v.get("value") if isinstance(v, dict) and "value" in v else v)
        for k, v in cfg.items()
        if k != "_wandb"
    }


def load_run(record_root: Path, run: str) -> dict[str, object]:
    path = record_root / run / "config.yaml"
    if not path.exists():
        raise FileNotFoundError(f"no archived config for {run!r} at {path}")
    text = path.read_text(encoding="utf-8")
    args, keys = parse_args_block(text), resolved_keys(text)
    merged = dict(args)
    merged.update(keys)  # resolved keys win: they are post-resolution
    return {"run": run, "args": args, "config_keys": keys, "merged": merged}


def _coerce(value: object) -> object:
    if isinstance(value, str):
        for cast in (int, float):
            try:
                return cast(value)
            except ValueError:
                continue
    return value


def check_against_published(pretrain_merged: dict[str, object]) -> list[tuple[str, object, object, bool]]:
    """Compare the recovered pretrain values with manuscript Table S16."""
    results = []
    for key, published in PUBLISHED_LOCKED_CONFIG.items():
        got = _coerce(pretrain_merged.get(key))
        if key == "contiguity":
            # the resolved key is named `contiguous` and is a bool
            got = 1 if pretrain_merged.get("contiguous") else 0
        if isinstance(published, float) and isinstance(got, (int, float)):
            ok = round(float(got), 3) == published
        elif isinstance(published, int) and not isinstance(published, bool):
            ok = isinstance(got, (int, float)) and int(got) == published
        else:
            ok = str(got).lower() == str(published).lower()
        results.append((key, published, got, ok))
    return results


def main(argv: list[str]) -> int:
    root = Path(argv[1]) if len(argv) > 1 else Path("reports/wandb_record")
    pretrain = load_run(root, PUBLISHED_PRETRAIN_RUN)
    tox21 = load_run(root, PUBLISHED_TOX21_RUN)

    print(f"pretrain : {pretrain['run']}  ({len(pretrain['merged'])} values)")
    print(f"tox21    : {tox21['run']}  ({len(tox21['merged'])} values)\n")

    print("Recovered pretrain config vs manuscript Table S16 (locked configuration):")
    checks = check_against_published(pretrain["merged"])
    for key, published, got, ok in checks:
        print(f"  {'ok ' if ok else 'XX '}{key:12s} published {str(published):10s} recovered {got}")
    all_ok = all(ok for *_, ok in checks)
    print(f"\n{'All locked values agree.' if all_ok else 'MISMATCH -- do not rerun from this.'}\n")

    payload = {
        "published_runs": {
            "pretrain": pretrain["run"],
            "tox21_hybrid": tox21["run"],
            "tox21_baseline": PUBLISHED_BASELINE_RUN,
            "workflow_run_id": "20752315698",
        },
        "matches_published_locked_config": all_ok,
        "table_s16_check": [
            {"key": k, "published": p, "recovered": g, "agrees": ok} for k, p, g, ok in checks
        ],
        "pretrain": pretrain,
        "tox21": tox21,
        "caveats": [
            "The pretrain run is identified by timing and by its --output path "
            "(/data/mjepa/cache/pretrain/encoder.pt), which is a mutable cache location. "
            "The tox21 run records no hash of the encoder it loaded, so the link is "
            "inferred, not recorded. Every pretrain run from 2026-01-06 onward used the "
            "same values, so the recovered config is robust to which one it was.",
            "The tox21 command line carries --pretrain-epochs 2 and --contiguity 0 as "
            "inert pass-throughs: that stage loads an encoder rather than pretraining. "
            "The pretraining budget that produced the encoder was 70 epochs.",
            "Table S16 reports the Phase-2 selection learning rate (2.57e-05); the "
            "Phase-3 production pretrain ran with --lr 0.001. These are different "
            "phases and the difference is not necessarily an inconsistency.",
        ],
    }
    out_path = root / "published_config.json"
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8")
    print(f"wrote {out_path}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
