"""Archive manifest: what has to travel with a checkpoint for it to be usable.

A ``.pt`` file on its own is not a reproducible artifact.  Restoring weights
tells you nothing unless you also know which molecules were in which split,
which seed produced them, which config was in force, and what the run measured.
This module defines that record, builds it, and verifies it.

Two different hashes appear here and they are not interchangeable:

``file_sha256``         SHA-256 of the serialised bytes.  Proves transport.
``encoder_state_sha256``  :func:`utils.checkpoint.compute_state_dict_hash` over
                        the tensor contents.  Proves the weights are the ones
                        the run produced, independent of how they were written.

Split identity is recorded as ``members_sha256``: a hash over the *sorted*
member keys of each split.  Sorted, so it is invariant to iteration order;
over keys (SMILES) rather than row indices, so it survives a re-read of the CSV
in a different order.  Counts and positive counts are stored alongside, because
a hash mismatch tells you the split changed but not how.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from tools.archive.storage import sha256_file

__all__ = [
    "MANIFEST_SCHEMA_VERSION",
    "ArchiveManifest",
    "ArtifactRecord",
    "SplitRecord",
    "VerificationError",
    "build_split_record",
    "capture_environment",
    "git_describe",
    "load_manifest",
    "verify_manifest",
]

# Bump when a field's meaning changes, never when one is added. Readers refuse
# a manifest whose major version they do not know.
MANIFEST_SCHEMA_VERSION = 1


class VerificationError(AssertionError):
    """An archive did not match its manifest."""


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class SplitRecord:
    """Identity of one split, verifiable without shipping the dataset."""

    name: str
    size: int
    members_sha256: str
    positives: int | None = None
    # Kept so a mismatch can be localised; the hash is what is checked.
    first_members: list[str] = field(default_factory=list)

    @property
    def split_id(self) -> str:
        """Short handle for this exact split membership."""

        return self.members_sha256[:16]


def build_split_record(
    name: str,
    members: Sequence[str],
    labels: Sequence[float] | None = None,
    *,
    preview: int = 5,
) -> SplitRecord:
    """Hash a split's membership.

    ``members`` are row keys (SMILES in this repository).  They are sorted
    before hashing, so the record identifies the *set* of molecules rather than
    the order a particular loader happened to emit them in.
    """

    ordered = sorted(str(m) for m in members)
    digest = hashlib.sha256()
    for key in ordered:
        digest.update(key.encode("utf-8"))
        digest.update(b"\n")
    positives: int | None = None
    if labels is not None:
        if len(labels) != len(members):
            raise ValueError(
                f"labels length {len(labels)} does not match members length {len(members)}"
            )
        positives = int(sum(1 for value in labels if float(value) > 0.5))
    return SplitRecord(
        name=name,
        size=len(ordered),
        members_sha256=digest.hexdigest(),
        positives=positives,
        first_members=ordered[:preview],
    )


@dataclass(frozen=True)
class ArtifactRecord:
    """One file in the archive."""

    path: str
    role: str  # "pretrained_encoder" | "finetuned_checkpoint" | "metrics" | ...
    file_sha256: str
    bytes: int
    encoder_state_sha256: str | None = None


def git_describe(repo_root: str | Path | None = None) -> dict[str, Any]:
    """Record exactly which source tree produced the artifact."""

    cwd = Path(repo_root) if repo_root else Path(__file__).resolve().parents[2]

    def _git(*args: str) -> str | None:
        try:
            out = subprocess.run(
                ["git", *args], cwd=cwd, capture_output=True, text=True, check=True
            )
        except Exception:
            return None
        return out.stdout.strip()

    status = _git("status", "--porcelain")
    return {
        "commit": _git("rev-parse", "HEAD"),
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        # A dirty tree means the commit does not describe the code that ran.
        "dirty": bool(status),
        "dirty_paths": sorted(line[3:] for line in (status or "").splitlines())[:50],
    }


def capture_environment() -> dict[str, Any]:
    """Library and hardware facts that change results."""

    env: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
    }
    try:
        import torch

        env["torch"] = torch.__version__
        env["cuda_available"] = bool(torch.cuda.is_available())
        env["cuda_version"] = getattr(torch.version, "cuda", None)
        if torch.cuda.is_available():  # pragma: no cover - no GPU in CI
            env["gpu"] = [
                torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
            ]
    except Exception:
        env["torch"] = None
    for module_name, key in (
        ("numpy", "numpy"),
        ("torch_geometric", "torch_geometric"),
        ("rdkit", "rdkit"),
        ("sklearn", "scikit_learn"),
    ):
        try:
            module = __import__(module_name)
            env[key] = getattr(module, "__version__", None)
        except Exception:
            env[key] = None
    return env


@dataclass
class ArchiveManifest:
    """The complete record that travels with an archived checkpoint."""

    run_id: str
    stage: str  # "pretrain" | "finetune" | "bench" | "tox21" | ...
    dataset: str
    seeds: list[int]
    config: dict[str, Any]
    config_sha256: str
    splits: list[SplitRecord]
    artifacts: list[ArtifactRecord]
    metrics: dict[str, Any]
    source: dict[str, Any]
    environment: dict[str, Any]
    schema_version: int = MANIFEST_SCHEMA_VERSION
    notes: str = ""
    # Set when the numbers in ``metrics`` are NOT the published protocol, so a
    # reduced-budget ablation can never be read as an ESOL/Tox21 headline.
    result_class: str = "production"

    VALID_RESULT_CLASSES = ("production", "reduced_budget_ablation", "smoke")

    def __post_init__(self) -> None:
        if self.result_class not in self.VALID_RESULT_CLASSES:
            raise ValueError(
                f"result_class must be one of {self.VALID_RESULT_CLASSES}, "
                f"got {self.result_class!r}"
            )

    def to_json(self) -> str:
        payload = asdict(self)
        payload["splits"] = [asdict(s) for s in self.splits]
        payload["artifacts"] = [asdict(a) for a in self.artifacts]
        return json.dumps(payload, indent=2, sort_keys=True, default=str)

    def write(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.to_json(), encoding="utf-8")
        return target


def canonical_config_hash(config: Mapping[str, Any]) -> str:
    """Hash a config so two runs can be compared field-for-field."""

    return _sha256_text(json.dumps(config, indent=None, sort_keys=True, default=str))


def load_manifest(path: str | Path) -> ArchiveManifest:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    version = int(data.get("schema_version", 0))
    if version != MANIFEST_SCHEMA_VERSION:
        raise VerificationError(
            f"manifest schema version {version} is not {MANIFEST_SCHEMA_VERSION}; "
            "refusing to read it rather than guess what its fields mean"
        )
    splits = [SplitRecord(**s) for s in data.pop("splits", [])]
    artifacts = [ArtifactRecord(**a) for a in data.pop("artifacts", [])]
    data.pop("schema_version", None)
    return ArchiveManifest(schema_version=version, splits=splits, artifacts=artifacts, **data)


def verify_manifest(
    manifest: ArchiveManifest,
    archive_root: str | Path,
    *,
    check_encoder_state: bool = True,
) -> dict[str, Any]:
    """Check every artifact against its recorded hashes.

    Raises :class:`VerificationError` on the first mismatch.  Returns a summary
    so a caller can log what was actually checked rather than asserting it was.
    """

    root = Path(archive_root)
    checked: list[str] = []
    for record in manifest.artifacts:
        path = root / record.path
        if not path.is_file():
            raise VerificationError(f"artifact missing from archive: {path}")
        size = path.stat().st_size
        if size != record.bytes:
            raise VerificationError(
                f"{record.path}: size {size} != recorded {record.bytes}"
            )
        digest = sha256_file(path)
        if digest != record.file_sha256:
            raise VerificationError(
                f"{record.path}: file sha256 {digest} != recorded {record.file_sha256}"
            )
        if check_encoder_state and record.encoder_state_sha256:
            from utils.checkpoint import compute_state_dict_hash, load_checkpoint

            payload = load_checkpoint(str(path))
            encoder_state = payload.get("encoder") if isinstance(payload, Mapping) else None
            if not isinstance(encoder_state, Mapping) or not encoder_state:
                raise VerificationError(
                    f"{record.path}: manifest records an encoder state hash but the "
                    "checkpoint has no non-empty 'encoder' state dict"
                )
            state_hash = compute_state_dict_hash(encoder_state)
            if state_hash != record.encoder_state_sha256:
                raise VerificationError(
                    f"{record.path}: encoder state hash {state_hash} != recorded "
                    f"{record.encoder_state_sha256}"
                )
        checked.append(record.path)

    config_hash = canonical_config_hash(manifest.config)
    if config_hash != manifest.config_sha256:
        raise VerificationError(
            f"config hash {config_hash} != recorded {manifest.config_sha256}"
        )

    return {
        "artifacts_checked": checked,
        "splits": {s.name: {"split_id": s.split_id, "size": s.size} for s in manifest.splits},
        "config_sha256": config_hash,
        "result_class": manifest.result_class,
    }
