"""Prove one checkpoint can be saved, restored in a fresh process, and evaluated.

Run this *before* paying for a GPU reproduction.  It is deliberately small: a
few hundred real Tox21 molecules, a real Bemis-Murcko scaffold split, the
repository's real encoder, a handful of CPU epochs.  What it exercises is not
model quality but the archive contract:

1. the checkpoint's bytes survive storage (file SHA-256),
2. the weights inside it are the ones the run produced
   (:func:`utils.checkpoint.compute_state_dict_hash`),
3. a **separate Python process** can load it with ``strict=True`` and no
   missing or unexpected keys,
4. every restored tensor is bitwise equal to the one that was saved, and
5. re-evaluating the restored model gives *exactly* the same metrics.

Point 3 matters because this repository's normal load path does not do it.
``utils.checkpoint.load_state_dict_forgiving`` resizes and drops tensors whose
shapes disagree, and ``safe_load_checkpoint(allow_missing=True)`` returns
``{"encoder": {}}`` and lets training continue from random initialisation.  Both
behaviours are reasonable for a smoke test and ruinous for an archive: they
produce a run that reports numbers while having silently failed to restore.  So
the restore step here is strict, and the comparison is bitwise.

Point 5 is checked on exact equality rather than a tolerance.  A restored model
on the same device with the same inputs and ``eval()`` mode has no legitimate
source of drift; a tolerance would only hide one.

Usage::

    PYTHONPATH=. python -m tools.archive.roundtrip \\
        --archive-root /data/mjepa/archive --allow-ephemeral-root

Exit status is 0 only if every check passed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from data.mdataset import GraphDataset
from data.scaffold_split import scaffold_split_indices
from models.factory import build_encoder
from tools.archive.manifest import (
    ArchiveManifest,
    ArtifactRecord,
    build_split_record,
    canonical_config_hash,
    capture_environment,
    git_describe,
    load_manifest,
    verify_manifest,
)
from tools.archive.storage import get_backend, sha256_file

__all__ = ["ProofConfig", "RestoreError", "evaluate", "main", "run_proof"]


class RestoreError(AssertionError):
    """A checkpoint did not restore cleanly into the model it claims to fit.

    Subclasses :class:`AssertionError` so a failed proof is a failed assertion
    however it is run, rather than a ``RuntimeError`` the caller has to know to
    expect from PyTorch's internals.
    """

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CSV = REPO_ROOT / "data" / "tox21" / "data.csv"


class ProofConfig:
    """Everything that decides the numbers, in one hashable place."""

    def __init__(
        self,
        *,
        csv: str = str(DEFAULT_CSV),
        assay: str = "NR-AR",
        smiles_col: str = "smiles",
        max_molecules: int = 400,
        hidden_dim: int = 64,
        num_layers: int = 3,
        gnn_type: str = "mpnn",
        epochs: int = 3,
        batch_size: int = 32,
        lr: float = 1e-3,
        seed: int = 42,
        split_seed: int = 42,
        train_frac: float = 0.8,
        val_frac: float = 0.1,
    ) -> None:
        self.csv = csv
        self.assay = assay
        self.smiles_col = smiles_col
        self.max_molecules = max_molecules
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.gnn_type = gnn_type
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.seed = seed
        self.split_seed = split_seed
        self.train_frac = train_frac
        self.val_frac = val_frac

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


class ProofModel(nn.Module):
    """Repository encoder + mean pooling + linear head.

    The encoder is the real :func:`models.factory.build_encoder` product, so the
    state dict this proof round-trips has the same structure as a production
    one.  The head is a single linear layer: the proof is about the archive
    contract, not about the fine-tuning recipe.
    """

    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int, gnn_type: str) -> None:
        super().__init__()
        self.encoder = build_encoder(
            gnn_type=gnn_type,
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
        )
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        node_emb = self.encoder(x, adj)
        graph_emb = node_emb.mean(dim=0, keepdim=True)
        return self.head(graph_emb).squeeze(-1)


def _set_determinism(seed: int) -> None:
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def load_molecules(cfg: ProofConfig) -> tuple[list[str], list[float], list[tuple]]:
    """Featurise real molecules from the bundled Tox21 CSV."""

    frame = pd.read_csv(cfg.csv)
    if cfg.assay not in frame.columns:
        raise KeyError(
            f"assay {cfg.assay!r} not in {cfg.csv}; columns: {list(frame.columns)[:20]}"
        )
    smiles_col = cfg.smiles_col
    if smiles_col not in frame.columns:
        candidates = [c for c in frame.columns if c.lower() in ("smiles", "canonical_smiles")]
        if not candidates:
            raise KeyError(f"no SMILES column in {cfg.csv}; columns: {list(frame.columns)[:20]}")
        smiles_col = candidates[0]

    frame = frame[[smiles_col, cfg.assay]].dropna()
    # Deterministic subset: first N rows of the CSV as written, not a sample,
    # so the proof's split is reproducible from the file alone.
    frame = frame.head(cfg.max_molecules)

    smiles: list[str] = []
    labels: list[float] = []
    graphs: list[tuple] = []
    for raw_smiles, label in zip(frame[smiles_col].astype(str), frame[cfg.assay].astype(float)):
        try:
            graph = GraphDataset.smiles_to_graph(raw_smiles, add_3d=False)
            tensors = graph.to_tensors()
        except Exception:
            continue
        if tensors[0].shape[0] == 0:
            continue
        smiles.append(raw_smiles)
        labels.append(float(label))
        graphs.append(tensors)

    if not smiles:
        raise RuntimeError(f"no molecules featurised from {cfg.csv}")
    return smiles, labels, graphs


def evaluate(
    model: nn.Module, graphs: Sequence[tuple], labels: Sequence[float]
) -> dict[str, Any]:
    """Score a split and return metrics plus a hash of the raw logits.

    The logits hash is the sharpest check available: two models agreeing on
    ROC-AUC to 15 decimal places can still differ, but they cannot produce
    byte-identical logits unless their weights match.
    """

    model.eval()
    logits: list[float] = []
    with torch.no_grad():
        for x, adj in graphs:
            logits.append(float(model(x, adj).item()))

    digest = hashlib.sha256()
    for value in logits:
        # repr of a Python float round-trips exactly, so this hash is stable
        # across processes without depending on tensor serialisation.
        digest.update(repr(value).encode("utf-8"))
        digest.update(b"\n")

    metrics: dict[str, Any] = {
        "n": len(logits),
        "positives": int(sum(1 for v in labels if v > 0.5)),
        "logits_sha256": digest.hexdigest(),
        "logit_sum": float(np.sum(logits)),
    }
    try:
        from sklearn.metrics import average_precision_score, roc_auc_score

        if metrics["positives"] and metrics["positives"] < len(labels):
            metrics["roc_auc"] = float(roc_auc_score(list(labels), logits))
            metrics["pr_auc"] = float(average_precision_score(list(labels), logits))
        else:
            metrics["roc_auc"] = None
            metrics["pr_auc"] = None
            metrics["metric_note"] = "single-class split; AUC undefined"
    except Exception as exc:  # pragma: no cover - sklearn is a hard dep in practice
        metrics["metric_error"] = str(exc)
    return metrics


def _train(model: nn.Module, graphs: Sequence[tuple], labels: Sequence[float], cfg: ProofConfig) -> None:
    """A few real optimisation steps, so the saved weights are not the init."""

    optimiser = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    loss_fn = nn.BCEWithLogitsLoss()
    model.train()
    order = list(range(len(graphs)))
    rng = np.random.RandomState(cfg.seed)
    for _ in range(cfg.epochs):
        rng.shuffle(order)
        for start in range(0, len(order), cfg.batch_size):
            batch = order[start : start + cfg.batch_size]
            optimiser.zero_grad()
            preds = torch.cat([model(*graphs[i]) for i in batch])
            target = torch.tensor([labels[i] for i in batch], dtype=torch.float32)
            loss = loss_fn(preds, target)
            loss.backward()
            optimiser.step()


def _restore_strict(model: nn.Module, payload: dict[str, Any]) -> dict[str, Any]:
    """Load a checkpoint the way an archive must: strictly, or not at all."""

    report: dict[str, Any] = {}
    for attr in ("encoder", "head"):
        state = payload.get(attr)
        if not isinstance(state, dict) or not state:
            raise RestoreError(
                f"checkpoint has no non-empty {attr!r} state dict; the repository's "
                "safe_load_checkpoint would have silently continued from random "
                "initialisation here"
            )
        module = getattr(model, attr)
        try:
            result = module.load_state_dict(state, strict=True)
        except RuntimeError as exc:
            # Shape and key mismatches arrive as RuntimeError. They mean the
            # checkpoint does not fit this model, which for an archive is a
            # failure, not something to coerce past.
            raise RestoreError(f"{attr}: strict load rejected the checkpoint: {exc}") from exc
        missing = list(getattr(result, "missing_keys", []) or [])
        unexpected = list(getattr(result, "unexpected_keys", []) or [])
        if missing or unexpected:
            raise RestoreError(
                f"{attr}: strict load reported missing={missing} unexpected={unexpected}"
            )
        report[attr] = {"keys": len(state), "missing": missing, "unexpected": unexpected}
    return report


def _compare_state_dicts(saved: dict[str, Any], restored: dict[str, Any]) -> dict[str, Any]:
    """Bitwise tensor comparison, reported rather than merely asserted."""

    if set(saved.keys()) != set(restored.keys()):
        raise AssertionError(
            f"key sets differ: only-saved={sorted(set(saved) - set(restored))} "
            f"only-restored={sorted(set(restored) - set(saved))}"
        )
    compared = 0
    for key in sorted(saved):
        a, b = saved[key], restored[key]
        if torch.is_tensor(a) and torch.is_tensor(b):
            if a.shape != b.shape:
                raise AssertionError(f"{key}: shape {tuple(a.shape)} != {tuple(b.shape)}")
            if not torch.equal(a, b):
                max_diff = float((a.double() - b.double()).abs().max())
                raise AssertionError(f"{key}: tensors not bitwise equal (max |diff| {max_diff})")
            compared += 1
        elif a != b:
            raise AssertionError(f"{key}: {a!r} != {b!r}")
    return {"tensors_compared": compared, "keys": len(saved)}


# --------------------------------------------------------------------------
# Child-process half: restore and evaluate, nothing else.
# --------------------------------------------------------------------------


def _restore_and_evaluate(archive_root: Path, manifest_path: Path, out_path: Path) -> int:
    manifest = load_manifest(manifest_path)
    verification = verify_manifest(manifest, archive_root)

    cfg = ProofConfig(**manifest.config["proof"])
    _set_determinism(cfg.seed)
    smiles, labels, graphs = load_molecules(cfg)
    _, _, test_idx = scaffold_split_indices(
        smiles, train_frac=cfg.train_frac, val_frac=cfg.val_frac, seed=cfg.split_seed
    )
    test_graphs = [graphs[i] for i in test_idx]
    test_labels = [labels[i] for i in test_idx]
    if not test_graphs:
        raise RestoreError(
            "the test split is empty, so re-evaluation would compare nothing; "
            f"featurised {len(smiles)} molecules and split into "
            f"{len(test_idx)} test rows"
        )

    ckpt_record = next(a for a in manifest.artifacts if a.role == "finetuned_checkpoint")
    from utils.checkpoint import load_checkpoint

    payload = load_checkpoint(str(archive_root / ckpt_record.path))

    input_dim = int(graphs[0][0].shape[1])
    model = ProofModel(input_dim, cfg.hidden_dim, cfg.num_layers, cfg.gnn_type)
    load_report = _restore_strict(model, payload)
    metrics = evaluate(model, test_graphs, test_labels)

    test_smiles = [smiles[i] for i in test_idx]
    test_record = build_split_record("test", test_smiles, test_labels)

    out_path.write_text(
        json.dumps(
            {
                "pid": os.getpid(),
                "metrics": metrics,
                "load_report": load_report,
                "verification": verification,
                "test_split_id": test_record.split_id,
                "test_members": test_record.size,
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    # Hand the restored tensors back for bitwise comparison in the parent.
    # Tensors do not go through JSON, so they travel as a separate .pt file.
    torch.save(payload, out_path.with_suffix(".restored.pt"))
    return 0


# --------------------------------------------------------------------------
# Parent-process half: train, save, archive, then spawn the child.
# --------------------------------------------------------------------------


def run_proof(
    cfg: ProofConfig,
    archive_root: Path,
    *,
    allow_ephemeral_root: bool,
    run_id: str | None = None,
) -> dict[str, Any]:
    started = time.time()
    run_id = run_id or f"proof-{int(started)}"
    _set_determinism(cfg.seed)

    smiles, labels, graphs = load_molecules(cfg)
    train_idx, val_idx, test_idx = scaffold_split_indices(
        smiles, train_frac=cfg.train_frac, val_frac=cfg.val_frac, seed=cfg.split_seed
    )
    splits = {"train": train_idx, "val": val_idx, "test": test_idx}
    split_records = [
        build_split_record(
            name,
            [smiles[i] for i in idx],
            [labels[i] for i in idx],
        )
        for name, idx in splits.items()
    ]

    input_dim = int(graphs[0][0].shape[1])
    model = ProofModel(input_dim, cfg.hidden_dim, cfg.num_layers, cfg.gnn_type)
    _train(model, [graphs[i] for i in train_idx], [labels[i] for i in train_idx], cfg)

    test_graphs = [graphs[i] for i in test_idx]
    test_labels = [labels[i] for i in test_idx]
    metrics_before = evaluate(model, test_graphs, test_labels)

    saved_encoder = {k: v.detach().clone() for k, v in model.encoder.state_dict().items()}
    saved_head = {k: v.detach().clone() for k, v in model.head.state_dict().items()}

    backend = get_backend("local", root=archive_root, allow_ephemeral=allow_ephemeral_root)
    with tempfile.TemporaryDirectory() as staging:
        local_ckpt = Path(staging) / "checkpoint.pt"
        from utils.checkpoint import compute_state_dict_hash, save_checkpoint

        save_checkpoint(
            str(local_ckpt),
            encoder=model.encoder.state_dict(),
            head=model.head.state_dict(),
            epoch=cfg.epochs,
            seeds=[cfg.seed],
            config=cfg.as_dict(),
        )
        upload = backend.put(local_ckpt, f"{run_id}/checkpoint.pt")
        encoder_state_hash = compute_state_dict_hash(saved_encoder)

    config_payload = {"proof": cfg.as_dict()}
    manifest = ArchiveManifest(
        run_id=run_id,
        stage="proof_roundtrip",
        dataset=f"tox21:{cfg.assay}",
        seeds=[cfg.seed, cfg.split_seed],
        config=config_payload,
        config_sha256=canonical_config_hash(config_payload),
        splits=split_records,
        artifacts=[
            ArtifactRecord(
                path=f"{run_id}/checkpoint.pt",
                role="finetuned_checkpoint",
                file_sha256=upload.sha256,
                bytes=upload.bytes_written,
                encoder_state_sha256=encoder_state_hash,
            )
        ],
        metrics={"test_before_restore": metrics_before},
        source=git_describe(REPO_ROOT),
        environment=capture_environment(),
        result_class="smoke",
        notes=(
            "Save/restore/evaluate proof on a reduced CPU budget. Not a model "
            "result; proves the archive contract only."
        ),
    )
    manifest_path = Path(archive_root) / run_id / "manifest.json"
    manifest.write(manifest_path)

    # --- the actual proof: a fresh interpreter ---
    with tempfile.TemporaryDirectory() as out_dir:
        child_out = Path(out_dir) / "child.json"
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "tools.archive.roundtrip",
                "--restore-only",
                "--archive-root",
                str(archive_root),
                "--manifest",
                str(manifest_path),
                "--child-out",
                str(child_out),
            ],
            cwd=REPO_ROOT,
            env={**os.environ, "PYTHONPATH": str(REPO_ROOT)},
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise AssertionError(
                f"restore process failed (exit {proc.returncode}):\n"
                f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
            )
        child = json.loads(child_out.read_text(encoding="utf-8"))
        restored_payload = torch.load(child_out.with_suffix(".restored.pt"), map_location="cpu", weights_only=False)

    metrics_after = child["metrics"]
    checks: list[dict[str, Any]] = []

    def _check(name: str, ok: bool, detail: str) -> None:
        checks.append({"check": name, "passed": bool(ok), "detail": detail})
        if not ok:
            raise AssertionError(f"{name}: {detail}")

    # Nothing below means anything if there was nothing to evaluate. Two empty
    # logit vectors hash identically and every metric is None on both sides, so
    # without this the proof passes vacuously -- which is exactly what happened
    # when another test module replaced ``data.scaffold_split`` in sys.modules
    # and the test split came back empty.
    _check(
        "evaluation_was_not_empty",
        metrics_before["n"] > 0,
        f"{metrics_before['n']} molecules scored before restore",
    )
    _check(
        "every_split_is_non_empty",
        all(record.size > 0 for record in split_records),
        ", ".join(f"{r.name}={r.size}" for r in split_records),
    )
    _check(
        "test_split_has_both_classes",
        0 < metrics_before["positives"] < metrics_before["n"],
        f"{metrics_before['positives']} positives of {metrics_before['n']}",
    )
    _check(
        "metrics_are_defined",
        metrics_before.get("roc_auc") is not None,
        f"roc_auc = {metrics_before.get('roc_auc')}",
    )
    _check(
        "separate_process",
        int(child["pid"]) != os.getpid(),
        f"saved in pid {os.getpid()}, restored in pid {child['pid']}",
    )
    _check(
        "manifest_file_sha256",
        sha256_file(Path(archive_root) / f"{run_id}/checkpoint.pt") == upload.sha256,
        f"file sha256 {upload.sha256}",
    )
    encoder_cmp = _compare_state_dicts(saved_encoder, restored_payload["encoder"])
    _check(
        "encoder_tensors_bitwise_equal",
        True,
        f"{encoder_cmp['tensors_compared']} tensors compared, all equal",
    )
    head_cmp = _compare_state_dicts(saved_head, restored_payload["head"])
    _check(
        "head_tensors_bitwise_equal",
        True,
        f"{head_cmp['tensors_compared']} tensors compared, all equal",
    )
    _check(
        "logits_identical",
        metrics_before["logits_sha256"] == metrics_after["logits_sha256"],
        f"logits sha256 {metrics_before['logits_sha256'][:16]}... both sides",
    )
    for key in ("roc_auc", "pr_auc", "n", "positives"):
        _check(
            f"metric_identical:{key}",
            metrics_before.get(key) == metrics_after.get(key),
            f"{key} = {metrics_before.get(key)!r} both sides",
        )
    test_record = next(s for s in split_records if s.name == "test")
    _check(
        "split_id_stable",
        child["test_split_id"] == test_record.split_id,
        f"test split_id {test_record.split_id} reproduced after reload",
    )

    return {
        "run_id": run_id,
        "archive_root": str(archive_root),
        "manifest": str(manifest_path),
        "elapsed_s": round(time.time() - started, 2),
        "splits": {s.name: asdict(s) for s in split_records},
        "metrics_before_restore": metrics_before,
        "metrics_after_restore": metrics_after,
        "load_report": child["load_report"],
        "verification": child["verification"],
        "checks": checks,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Checkpoint save/restore/evaluate proof")
    parser.add_argument("--archive-root", required=True, help="durable directory for the archive")
    parser.add_argument(
        "--allow-ephemeral-root",
        action="store_true",
        help="permit an archive root under /tmp (tooling tests only, never a real run)",
    )
    parser.add_argument("--assay", default="NR-AR")
    parser.add_argument("--max-molecules", type=int, default=400)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--report", help="write the proof report as JSON here")
    # Child-process mode.
    parser.add_argument("--restore-only", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--manifest", help=argparse.SUPPRESS)
    parser.add_argument("--child-out", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args.restore_only:
        return _restore_and_evaluate(
            Path(args.archive_root), Path(args.manifest), Path(args.child_out)
        )

    cfg = ProofConfig(
        assay=args.assay,
        max_molecules=args.max_molecules,
        epochs=args.epochs,
        hidden_dim=args.hidden_dim,
        seed=args.seed,
    )
    try:
        report = run_proof(
            cfg, Path(args.archive_root), allow_ephemeral_root=args.allow_ephemeral_root
        )
    except AssertionError as exc:
        print("PROOF FAILED")
        print(str(exc))
        return 1

    print(f"PROOF PASSED  ({report['elapsed_s']}s, {len(report['checks'])} checks)")
    print(f"  archive     : {report['manifest']}")
    for name, split in report["splits"].items():
        print(
            f"  split {name:5s}: n={split['size']:4d} positives={split['positives']} "
            f"id={split['members_sha256'][:16]}"
        )
    before = report["metrics_before_restore"]
    print(
        f"  test metrics: roc_auc={before.get('roc_auc')} pr_auc={before.get('pr_auc')} "
        f"logits={before['logits_sha256'][:16]}"
    )
    for check in report["checks"]:
        print(f"  [ok] {check['check']}: {check['detail']}")
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        print(f"  wrote {args.report}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
