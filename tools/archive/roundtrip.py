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
4. every restored tensor is bitwise equal to the one that was saved,
5. re-evaluating the restored model gives *exactly* the same metrics, and
6. the **calibrator** restored from its archived JSON turns the restored
   model's logits into exactly the probabilities that were reported.

Point 6 exists because encoder and head are not the last thing between a
molecule and a published number.  The pipeline fits a calibrator on the
validation split and applies it to the test logits, so an archive that
restores both weight tensors perfectly can still report different
probabilities.  The check is guarded against vacuity: an identity calibrator
(temperature exactly 1.0) would make the comparison pass while proving
nothing, so the proof first asserts that calibration moves the numbers.

Note that only two of the three calibration methods this repository supports
can be archived at all.  ``isotonic`` fits an ``IsotonicRegression`` and
persists only ``{status, type, n_samples}``, discarding the fitted step
function -- see :func:`fit_calibrator`.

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
import inspect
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
        calibration_method: str = "temperature",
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
        self.calibration_method = calibration_method

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


# --------------------------------------------------------------------------
# Calibrator
#
# The fine-tuned head is not the last thing between a molecule and a reported
# probability: the pipeline fits a calibrator on the validation split and
# applies it to the test logits. Archiving encoder and head but not the
# calibrator would restore a model that reports *different probabilities* from
# the ones published, while every weight check passed.
#
# Only two of the three supported methods can be restored from what the
# pipeline persists:
#
#   temperature  a single float            -> restorable
#   platt        coef + intercept          -> restorable
#   isotonic     a fitted step function    -> NOT persisted, NOT restorable
#
# ``experiments/case_study.py`` records only ``{"status", "type", "n_samples"}``
# for isotonic; the fitted ``IsotonicRegression`` is discarded. An
# isotonic-calibrated run therefore cannot have its calibrator restored from
# the archive at all -- it would have to be refitted, which needs the
# validation split *and* that split's logits from the restored model. This
# proof refuses isotonic rather than pretending to cover it.
# --------------------------------------------------------------------------

RESTORABLE_CALIBRATION_METHODS = ("temperature", "platt")


def fit_calibrator(
    method: str, logits: np.ndarray, targets: np.ndarray
) -> dict[str, Any]:
    """Fit a calibrator and return *only* what will be persisted.

    Returning the serialisable state rather than a fitted object is
    deliberate: if a method cannot be expressed this way, it cannot be
    archived, and that should be visible here rather than at restore time.
    """

    method = (method or "temperature").strip().lower()
    if method == "isotonic":
        raise RestoreError(
            "calibration_method='isotonic' cannot be archived: the pipeline "
            "persists only {status, type, n_samples} for isotonic and discards "
            "the fitted IsotonicRegression, so the calibrator cannot be "
            "restored from the archive. Use 'temperature' or 'platt', or "
            "archive the validation logits so it can be refitted."
        )
    if method not in RESTORABLE_CALIBRATION_METHODS:
        raise RestoreError(
            f"unsupported calibration_method={method!r}; expected one of "
            f"{RESTORABLE_CALIBRATION_METHODS} or 'isotonic' (unarchivable)"
        )

    logits = np.asarray(logits, dtype=np.float64).reshape(-1)
    targets = np.asarray(targets, dtype=np.float64).reshape(-1)
    mask = np.isfinite(logits) & np.isfinite(targets)
    logits, targets = logits[mask], targets[mask]
    if logits.size == 0:
        raise RestoreError("calibration split is empty after filtering")
    if not (0 < int((targets > 0.5).sum()) < targets.size):
        raise RestoreError(
            "calibration split has a single class, so no calibrator can be "
            f"fitted ({int((targets > 0.5).sum())} positives of {targets.size})"
        )

    if method == "temperature":
        # Same procedure as training/supervised.py::_temperature_scale_logits.
        logits_t = torch.tensor(logits, dtype=torch.float32)
        targets_t = torch.tensor(targets, dtype=torch.float32)
        temperature = torch.ones(1, requires_grad=True)
        optimiser = torch.optim.LBFGS([temperature], lr=0.1, max_iter=50)
        loss_fn = nn.BCEWithLogitsLoss()

        def _closure():
            optimiser.zero_grad()
            loss = loss_fn(logits_t / temperature.clamp(min=1e-3), targets_t)
            loss.backward()
            return loss.detach()

        optimiser.step(_closure)
        return {
            "status": "fitted",
            "type": "temperature",
            "temperature": float(temperature.detach().clamp(min=1e-3).item()),
            "n_samples": int(targets.size),
        }

    from sklearn.linear_model import LogisticRegression

    platt = LogisticRegression(max_iter=1000)
    platt.fit(logits.reshape(-1, 1), (targets > 0.5).astype(int))
    return {
        "status": "fitted",
        "type": "platt",
        "coef": platt.coef_.reshape(-1).astype(float).tolist(),
        "intercept": float(platt.intercept_.reshape(-1)[0]),
        "n_samples": int(targets.size),
    }


def apply_calibrator(state: dict[str, Any], logits: np.ndarray) -> np.ndarray:
    """Turn logits into calibrated probabilities using a persisted state.

    This is the function whose output must be identical before and after the
    round trip; it reads only from ``state``, never from a fitted object held
    in memory, so it works the same in the restoring process.
    """

    logits = np.asarray(logits, dtype=np.float64).reshape(-1)
    kind = str(state.get("type", "")).lower()
    if kind == "temperature":
        temp = float(state["temperature"])
        if temp <= 0:
            raise RestoreError(f"non-positive temperature {temp}")
        return 1.0 / (1.0 + np.exp(-logits / temp))
    if kind == "platt":
        coef = float(np.asarray(state["coef"], dtype=np.float64).reshape(-1)[0])
        intercept = float(state["intercept"])
        return 1.0 / (1.0 + np.exp(-(coef * logits + intercept)))
    raise RestoreError(f"cannot apply calibrator of type {kind!r}")


def _hash_floats(values: Sequence[float]) -> str:
    digest = hashlib.sha256()
    for value in values:
        digest.update(repr(float(value)).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _encoder_takes_graphdata(encoder: nn.Module) -> bool:
    """Which calling convention does this encoder use?

    The repository has two. ``GNNEncoder`` (mpnn, gcn, gat) takes
    ``(x, adj)``; the edge-aware family (gine, dmpnn, attentivefp, schnet3d)
    takes a single ``GraphData``. Dispatching on the signature rather than on a
    hard-coded list of names means a backbone added later is handled without
    silently taking the wrong branch.
    """

    params = [
        p for name, p in inspect.signature(encoder.forward).parameters.items()
        if name != "self" and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
    ]
    return len(params) == 1


class ProofModel(nn.Module):
    """Repository encoder + mean pooling + linear head.

    The encoder is the real :func:`models.factory.build_encoder` product, so the
    state dict this proof round-trips has the same structure as a production
    one.  The head is a single linear layer: the proof is about the archive
    contract, not about the fine-tuning recipe.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_layers: int,
        gnn_type: str,
        edge_dim: int | None = None,
    ) -> None:
        super().__init__()
        # Edge-aware backbones (dmpnn, gine, attentivefp) refuse to build
        # without edge_dim, so the proof could not cover the published
        # architecture at all until this was threaded through.
        kwargs = {"edge_dim": edge_dim} if edge_dim is not None else {}
        self.encoder = build_encoder(
            gnn_type=gnn_type,
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            **kwargs,
        )
        self.head = nn.Linear(hidden_dim, 1)
        self._takes_graphdata = _encoder_takes_graphdata(self.encoder)

    def forward(self, graph: "GraphData") -> torch.Tensor:
        if self._takes_graphdata:
            node_emb = self.encoder(graph)
        else:
            x, adj = graph.to_tensors()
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
    graphs: list = []
    for raw_smiles, label in zip(frame[smiles_col].astype(str), frame[cfg.assay].astype(float)):
        try:
            graph = GraphDataset.smiles_to_graph(raw_smiles, add_3d=False)
        except Exception:
            continue
        if graph.x.shape[0] == 0:
            continue
        smiles.append(raw_smiles)
        labels.append(float(label))
        graphs.append(graph)

    if not smiles:
        raise RuntimeError(f"no molecules featurised from {cfg.csv}")
    return smiles, labels, graphs


def collect_logits(model: nn.Module, graphs: Sequence) -> list[float]:
    """Score every graph and return the raw logits.

    Separate from :func:`evaluate` because the calibrator needs the logits
    themselves, and they must not end up in the manifest's metrics block.
    """

    model.eval()
    out: list[float] = []
    with torch.no_grad():
        for graph in graphs:
            out.append(float(model(graph).item()))
    return out


def evaluate(
    model: nn.Module, graphs: Sequence, labels: Sequence[float]
) -> dict[str, Any]:
    """Score a split and return metrics plus a hash of the raw logits.

    The logits hash is the sharpest check available: two models agreeing on
    ROC-AUC to 15 decimal places can still differ, but they cannot produce
    byte-identical logits unless their weights match.
    """

    model.eval()
    logits: list[float] = []
    with torch.no_grad():
        for graph in graphs:
            logits.append(float(model(graph).item()))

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


def _train(model: nn.Module, graphs: Sequence, labels: Sequence[float], cfg: ProofConfig) -> None:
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
            preds = torch.cat([model(graphs[i]) for i in batch])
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

    input_dim = int(graphs[0].x.shape[1])
    edge_dim = int(graphs[0].edge_attr.shape[1]) if graphs[0].edge_attr is not None else None
    model = ProofModel(input_dim, cfg.hidden_dim, cfg.num_layers, cfg.gnn_type, edge_dim)
    load_report = _restore_strict(model, payload)
    metrics = evaluate(model, test_graphs, test_labels)

    # Restore the calibrator from its archived JSON -- not from anything held
    # in memory -- and recompute the reported probabilities with it. This is
    # the step that catches an archive which restores the weights correctly and
    # still reports different numbers.
    # Whether a calibrator *should* be here is the parent's call -- it knows
    # whether it archived one. The child restores whatever the manifest
    # records and reports what it found, so the policy lives in one place.
    calibrator_record = next(
        (a for a in manifest.artifacts if a.role == "calibrator"), None
    )
    calibrator_state = None
    if calibrator_record is not None:
        calibrator_state = json.loads(
            (archive_root / calibrator_record.path).read_text(encoding="utf-8")
        )
        test_logits = collect_logits(model, test_graphs)
        calibrated = apply_calibrator(calibrator_state, np.asarray(test_logits))
        metrics["calibrated_probs_sha256"] = _hash_floats(calibrated.tolist())
        metrics["calibrated_prob_sum"] = float(np.sum(calibrated))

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
                "calibrator_state": calibrator_state,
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
    allow_uncalibrated: bool = False,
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

    input_dim = int(graphs[0].x.shape[1])
    edge_dim = int(graphs[0].edge_attr.shape[1]) if graphs[0].edge_attr is not None else None
    model = ProofModel(input_dim, cfg.hidden_dim, cfg.num_layers, cfg.gnn_type, edge_dim)
    _train(model, [graphs[i] for i in train_idx], [labels[i] for i in train_idx], cfg)

    test_graphs = [graphs[i] for i in test_idx]
    test_labels = [labels[i] for i in test_idx]
    metrics_before = evaluate(model, test_graphs, test_labels)

    # Fit the calibrator on the validation split, exactly as the pipeline does,
    # and apply it to the test logits. These calibrated probabilities -- not
    # the raw logits -- are what a paper reports, so they are what the round
    # trip has to reproduce.
    val_graphs = [graphs[i] for i in val_idx]
    val_labels = [labels[i] for i in val_idx]
    calibrator_state: dict[str, Any] | None = None
    calibrator_skip_reason: str | None = None
    try:
        calibrator_state = fit_calibrator(
            cfg.calibration_method,
            np.asarray(collect_logits(model, val_graphs)),
            np.asarray(val_labels),
        )
    except RestoreError as exc:
        # A reduced-budget config can land a validation split with one class,
        # which is a property of the budget rather than a defect in the
        # archive. Skipping is allowed, but only when asked for, and the
        # result then says plainly that calibrator restore was not proven --
        # Tox21 assays are heavily imbalanced, so this must never be the
        # silent default.
        if not allow_uncalibrated:
            raise
        calibrator_skip_reason = str(exc)

    test_logits_before = collect_logits(model, test_graphs)
    uncalibrated_probs = 1.0 / (1.0 + np.exp(-np.asarray(test_logits_before)))
    calibrated_before = None
    if calibrator_state is not None:
        calibrated_before = apply_calibrator(
            calibrator_state, np.asarray(test_logits_before)
        )
        metrics_before["calibrated_probs_sha256"] = _hash_floats(
            calibrated_before.tolist()
        )
        metrics_before["calibrated_prob_sum"] = float(np.sum(calibrated_before))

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

        # The calibrator travels as its own artifact, in the same JSON shape
        # the pipeline writes, so restoring it exercises the real format.
        cal_upload = None
        if calibrator_state is not None:
            local_cal = Path(staging) / "calibrator.json"
            local_cal.write_text(
                json.dumps(calibrator_state, indent=2, sort_keys=True), encoding="utf-8"
            )
            cal_upload = backend.put(local_cal, f"{run_id}/calibrator.json")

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
            ),
        ]
        + (
            [
                ArtifactRecord(
                    path=f"{run_id}/calibrator.json",
                    role="calibrator",
                    file_sha256=cal_upload.sha256,
                    bytes=cal_upload.bytes_written,
                )
            ]
            if cal_upload is not None
            else []
        ),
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
    # _compare_state_dicts raises on any mismatch, so reaching the _check means
    # the tensors agreed. The condition asserts a non-zero comparison count:
    # an empty state dict would otherwise "compare equal" and prove nothing.
    encoder_cmp = _compare_state_dicts(saved_encoder, restored_payload["encoder"])
    _check(
        "encoder_tensors_bitwise_equal",
        encoder_cmp["tensors_compared"] > 0,
        f"{encoder_cmp['tensors_compared']} tensors compared, all equal",
    )
    head_cmp = _compare_state_dicts(saved_head, restored_payload["head"])
    _check(
        "head_tensors_bitwise_equal",
        head_cmp["tensors_compared"] > 0,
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

    # --- calibrator ---
    #
    # Checking that the calibrated probabilities match is only meaningful if
    # the calibrator does something. A temperature of exactly 1.0, or a Platt
    # fit of (1, 0), makes calibration the identity: the probabilities would
    # then agree because nothing was applied, not because the calibrator was
    # restored. So assert first that it moved the numbers.
    restored_cal = child["calibrator_state"]
    if calibrator_state is None:
        # Explicitly recorded as not proven, so a reader of the report cannot
        # mistake a skipped check for a passed one.
        checks.append(
            {
                "check": "calibrator_restore_proven",
                "passed": False,
                "skipped": True,
                "detail": (
                    "NOT PROVEN: no calibrator was fitted, so calibrator "
                    f"restore was not exercised. Reason: {calibrator_skip_reason}"
                ),
            }
        )
        _check(
            "calibrator_absent_on_both_sides",
            restored_cal is None,
            "no calibrator archived and none restored, consistently",
        )
    else:
        _check(
            "calibrator_was_fitted",
            isinstance(restored_cal, dict)
            and restored_cal.get("status") == "fitted",
            f"status={(restored_cal or {}).get('status')!r} "
            f"type={(restored_cal or {}).get('type')!r}",
        )
        _check(
            "calibrator_state_identical",
            restored_cal == calibrator_state,
            f"{calibrator_state.get('type')} state reproduced exactly: {calibrator_state}",
        )
        max_shift = float(np.max(np.abs(calibrated_before - uncalibrated_probs)))
        _check(
            "calibrator_is_not_a_no_op",
            max_shift > 1e-9,
            f"calibration moves the reported probability by up to {max_shift:.3e}; "
            "an identity calibrator would make the comparison below vacuous",
        )
        before_hash = metrics_before["calibrated_probs_sha256"]
        after_hash = metrics_after.get("calibrated_probs_sha256")
        _check(
            "calibrated_probs_identical",
            before_hash == after_hash,
            (
                f"calibrated probability vector sha256 {before_hash[:16]}... "
                "on both sides"
            )
            if before_hash == after_hash
            else (
                "calibrated probabilities differ after restore: "
                f"before={before_hash[:16]}... after={str(after_hash)[:16]}... "
                f"(sum {metrics_before.get('calibrated_prob_sum')} vs "
                f"{metrics_after.get('calibrated_prob_sum')})"
            ),
        )

    return {
        "run_id": run_id,
        "archive_root": str(archive_root),
        "manifest": str(manifest_path),
        "elapsed_s": round(time.time() - started, 2),
        "splits": {s.name: asdict(s) for s in split_records},
        "metrics_before_restore": metrics_before,
        "metrics_after_restore": metrics_after,
        "calibrator": calibrator_state,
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
    # Exposed because the proof is only worth as much as the architecture it
    # covers: the published run is dmpnn with 4 layers, and until these were
    # settable the proof had only ever exercised the mpnn/3-layer default.
    parser.add_argument(
        "--gnn-type",
        default="mpnn",
        help="encoder backbone to archive and restore (the published run used dmpnn)",
    )
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--report", help="write the proof report as JSON here")
    parser.add_argument(
        "--allow-uncalibrated",
        action="store_true",
        help=(
            "continue when the validation split cannot support a calibrator "
            "(one class only, common on a reduced molecule budget). The report "
            "then records calibrator restore as NOT PROVEN rather than passed."
        ),
    )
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
        num_layers=args.num_layers,
        gnn_type=args.gnn_type,
        seed=args.seed,
    )
    try:
        report = run_proof(
            cfg,
            Path(args.archive_root),
            allow_ephemeral_root=args.allow_ephemeral_root,
            allow_uncalibrated=args.allow_uncalibrated,
        )
    except AssertionError as exc:
        print("PROOF FAILED")
        print(str(exc))
        return 1

    skipped = [c for c in report["checks"] if c.get("skipped")]
    headline = "PROOF PASSED" if not skipped else "PROOF PASSED WITH GAPS"
    print(
        f"{headline}  ({report['elapsed_s']}s, "
        f"{len(report['checks']) - len(skipped)} checks"
        + (f", {len(skipped)} NOT PROVEN)" if skipped else ")")
    )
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
        marker = "[--]" if check.get("skipped") else "[ok]"
        print(f"  {marker} {check['check']}: {check['detail']}")
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        print(f"  wrote {args.report}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
