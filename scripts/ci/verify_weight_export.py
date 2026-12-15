#!/usr/bin/env python3
"""Verify that a collected artifact tree really contains the fine-tuned weights.

The Tox21 collector copies reports, metrics and logs. Those are enough to
*report* a result and not enough to *reproduce* one: without the fine-tuned
weights a green CI run proves only that the numbers were printed, not that the
model behind them survived. This module turns "the weights are there" into a
checked postcondition.

It does two jobs:

``manifest``
    Walk a collected directory, hash every checkpoint with SHA-256, and write
    ``weights_manifest.json`` recording path, size and digest. That manifest is
    what makes a later restore verifiable rather than hopeful.

``verify``
    Check the manifest against a declared expectation -- one checkpoint per
    (assay, seed) -- and exit non-zero naming every file that is missing,
    empty or unreadable.

The expectation is *declared by the caller*, never inferred from what happens
to be on disk. Inferring it would make the check vacuous: a run that exported
nothing would "expect" nothing and pass.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import sys
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

# Torch checkpoints. ``.bin``/``.safetensors`` are included so a future change
# of serialisation format does not silently fall outside the check.
WEIGHT_SUFFIXES = (".pt", ".pth", ".ckpt", ".bin", ".safetensors")

MANIFEST_NAME = "weights_manifest.json"

# A torch.save of even an empty dict is a few hundred bytes; a real checkpoint
# is far larger. Anything under this is a truncated or failed copy, which is
# exactly what the collector's `ssh ... cat > file` fallback can leave behind.
MIN_PLAUSIBLE_BYTES = 256


def _sha256(path: pathlib.Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def iter_weight_files(root: pathlib.Path) -> Iterable[pathlib.Path]:
    """Yield every checkpoint under ``root``, in a stable order.

    Symlinks are followed but reported at the link's own path: the finetune
    code writes ``head.pt`` and ``encoder_ft.pt`` as links to the real file,
    and both the link and its target are worth recording.
    """

    if not root.is_dir():
        return
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames.sort()
        for name in sorted(filenames):
            if name.lower().endswith(WEIGHT_SUFFIXES):
                yield pathlib.Path(dirpath) / name


def build_manifest(root: pathlib.Path) -> Dict[str, object]:
    """Hash every checkpoint under ``root``.

    A file that cannot be read is recorded with an ``error`` rather than
    skipped, so verification can fail on it instead of quietly not seeing it.
    """

    entries: List[Dict[str, object]] = []
    for path in iter_weight_files(root):
        rel = path.relative_to(root).as_posix()
        record: Dict[str, object] = {"path": rel}
        try:
            stat = path.stat()
        except OSError as exc:
            record["error"] = f"stat failed: {exc}"
            entries.append(record)
            continue
        record["bytes"] = int(stat.st_size)
        record["is_symlink"] = path.is_symlink()
        try:
            record["sha256"] = _sha256(path)
        except OSError as exc:
            record["error"] = f"read failed: {exc}"
        entries.append(record)

    return {
        "root": str(root),
        "weight_count": len(entries),
        "weights": entries,
    }


def _normalise(values: Optional[Sequence[str]]) -> List[str]:
    """Split a comma- or whitespace-separated declaration into clean tokens."""

    out: List[str] = []
    for raw in values or ():
        for piece in str(raw).replace(",", " ").split():
            piece = piece.strip()
            if piece:
                out.append(piece)
    return out


def expected_relpaths(
    assays: Sequence[str],
    seeds: Sequence[str],
    *,
    filename: str = "ft_best.pt",
) -> List[str]:
    """The checkpoint each (assay, seed) cell must have produced.

    Mirrors the layout written by ``scripts/commands/finetune.py``:
    ``<ckpt_dir>/<assay>/seed_<seed>/ft_best.pt``.
    """

    return [
        f"{assay}/seed_{seed}/{filename}" for assay in assays for seed in seeds
    ]


def verify(
    manifest: Dict[str, object],
    expected: Sequence[str],
    *,
    min_bytes: int = MIN_PLAUSIBLE_BYTES,
    allow_empty: bool = False,
    assays_any_seed: Sequence[str] = (),
    filename: str = "ft_best.pt",
) -> Tuple[bool, List[str]]:
    """Check a manifest against the declared expectation.

    Returns ``(ok, problems)``. ``problems`` names each failing file and why,
    so a CI log says what to re-export rather than only that something is off.

    With ``allow_empty`` the "nothing declared, nothing found" case is treated
    as a pass, for stages that genuinely produce no weights. It does not
    weaken any other check: a declared cell that is missing still fails.

    ``assays_any_seed`` is the weaker expectation used when the seed grid is
    not known to the caller: each named assay must have produced at least one
    usable checkpoint, at any seed. It catches a whole assay going missing --
    the failure mode that loses a column of the results table -- without
    requiring the caller to guess which seeds ran.
    """

    weights = manifest.get("weights")
    if not isinstance(weights, list):
        return False, ["manifest is malformed: no 'weights' list"]

    by_path: Dict[str, Dict[str, object]] = {}
    for entry in weights:
        if isinstance(entry, dict) and isinstance(entry.get("path"), str):
            by_path[entry["path"]] = entry

    problems: List[str] = []

    for rel in expected:
        entry = by_path.get(rel)
        if entry is None:
            problems.append(f"missing: {rel}")
            continue
        if entry.get("error"):
            problems.append(f"unreadable: {rel} ({entry['error']})")
            continue
        size = entry.get("bytes")
        if not isinstance(size, int) or size < min_bytes:
            problems.append(
                f"truncated: {rel} is {size} bytes, under the {min_bytes}-byte "
                "floor for a real checkpoint"
            )
            continue
        if not entry.get("sha256"):
            problems.append(f"unhashed: {rel}")

    for assay in assays_any_seed:
        prefix = f"{assay}/"
        usable = [
            rel
            for rel, entry in by_path.items()
            if rel.startswith(prefix)
            and rel.endswith("/" + filename)
            and not entry.get("error")
            and isinstance(entry.get("bytes"), int)
            and entry["bytes"] >= min_bytes
        ]
        if not usable:
            problems.append(
                f"no usable {filename} for assay {assay!r} at any seed"
            )

    # Guard against a vacuous pass: an empty expectation with an empty tree
    # would otherwise report success and prove nothing.
    if not expected and not assays_any_seed and not by_path and not allow_empty:
        problems.append(
            "no checkpoints were collected and none were declared -- refusing "
            "to report success; declare the expected assays and seeds with "
            "--assays/--seeds, or pass --allow-empty if this stage genuinely "
            "produces no weights"
        )

    return (not problems), problems


def _load_manifest(path: pathlib.Path) -> Dict[str, object]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"{path} does not contain a JSON object")
    return data


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_man = sub.add_parser("manifest", help="hash the checkpoints under a root")
    p_man.add_argument("root", type=pathlib.Path)
    p_man.add_argument(
        "--out",
        type=pathlib.Path,
        default=None,
        help=f"manifest path (default: <root>/{MANIFEST_NAME})",
    )

    p_ver = sub.add_parser("verify", help="check a manifest against expectations")
    p_ver.add_argument("root", type=pathlib.Path)
    p_ver.add_argument("--manifest", type=pathlib.Path, default=None)
    p_ver.add_argument(
        "--assays",
        action="append",
        default=None,
        help="comma/space separated assay labels; repeatable",
    )
    p_ver.add_argument(
        "--seeds",
        action="append",
        default=None,
        help="comma/space separated seeds; repeatable",
    )
    p_ver.add_argument("--filename", default="ft_best.pt")
    p_ver.add_argument("--min-bytes", type=int, default=MIN_PLAUSIBLE_BYTES)
    p_ver.add_argument(
        "--allow-empty",
        action="store_true",
        help="permit a stage that genuinely exports no weights",
    )

    args = parser.parse_args(argv)

    if args.command == "manifest":
        manifest = build_manifest(args.root)
        out = args.out or (args.root / MANIFEST_NAME)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2, sort_keys=True)
        print(
            f"[weights] hashed {manifest['weight_count']} checkpoint(s) -> {out}",
            file=sys.stderr,
        )
        return 0

    manifest_path = args.manifest or (args.root / MANIFEST_NAME)
    if not manifest_path.is_file():
        print(
            f"[weights][fatal] no manifest at {manifest_path}; run "
            "'verify_weight_export.py manifest' first",
            file=sys.stderr,
        )
        return 3

    manifest = _load_manifest(manifest_path)
    assays = _normalise(args.assays)
    seeds = _normalise(args.seeds)

    # With both declared, require the full (assay, seed) grid. With assays
    # only -- the common case, since the seed grid lives in the stage config
    # rather than the workflow -- require each assay to have produced at least
    # one checkpoint. Seeds without assays cannot form an expectation.
    expected: List[str] = []
    assays_any_seed: List[str] = []
    if assays and seeds:
        expected = expected_relpaths(assays, seeds, filename=args.filename)
    elif assays:
        assays_any_seed = assays
        print(
            "[weights] no --seeds given: requiring at least one "
            f"{args.filename} per declared assay rather than a full grid",
            file=sys.stderr,
        )
    elif seeds:
        print(
            "[weights][fatal] --seeds given without --assays; the expectation "
            "would be empty and the check vacuous",
            file=sys.stderr,
        )
        return 3

    ok, problems = verify(
        manifest,
        expected,
        min_bytes=args.min_bytes,
        allow_empty=args.allow_empty,
        assays_any_seed=assays_any_seed,
        filename=args.filename,
    )

    if ok:
        count = manifest.get("weight_count", 0)
        satisfied = (
            f"{len(expected)} required cell(s)"
            if expected
            else f"{len(assays_any_seed)} required assay(s)"
        )
        print(
            f"[weights] ok: {count} checkpoint(s) present, {satisfied} satisfied",
            file=sys.stderr,
        )
        return 0

    print(
        f"[weights][fatal] {len(problems)} problem(s) with the exported weights:",
        file=sys.stderr,
    )
    for problem in problems:
        print(f"[weights][fatal]   {problem}", file=sys.stderr)
    print(
        "[weights][hint] the run's reports were collected but its weights were "
        "not; the checkpoints are still on the remote machine until that disk "
        "is reclaimed. Re-run the collector before the instance is destroyed.",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
