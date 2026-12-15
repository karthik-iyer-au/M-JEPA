"""Durable storage backends for checkpoint archives.

The requirement this module serves is: *archives must not live in Git or on the
GPU machine's temporary disk*.  Vast.ai instances are reclaimed, and GitHub
Actions artifacts expire (the default retention is 90 days, and this project
already lost its manuscript-run artifacts that way).

Design rule: a backend either works or says plainly that it is not configured.
There is no backend here that silently writes to a local path while pretending
to be remote, because that is the failure mode that loses weights.

Only :class:`LocalDirBackend` is implemented.  It is durable *only* if the
directory it points at is itself durable (a mounted persistent volume, not
``/tmp`` and not the repository).  It refuses paths that are obviously not.
"""

from __future__ import annotations

import abc
import hashlib
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

__all__ = [
    "Backend",
    "LocalDirBackend",
    "NotConfigured",
    "RejectedLocation",
    "UploadResult",
    "get_backend",
    "sha256_file",
]


class NotConfigured(RuntimeError):
    """A backend was requested but its credentials/endpoint are absent."""


class RejectedLocation(ValueError):
    """The requested destination is known not to be durable."""


@dataclass(frozen=True)
class UploadResult:
    """What a backend actually wrote, so the caller can verify it."""

    uri: str
    bytes_written: int
    sha256: str


def sha256_file(path: str | os.PathLike[str], chunk: int = 1 << 20) -> str:
    """SHA-256 of a file's bytes.

    This is a *file* hash.  It is not the same as
    :func:`utils.checkpoint.compute_state_dict_hash`, which hashes tensor
    contents and is invariant to serialisation details.  An archive needs both:
    the file hash proves the bytes survived transport, the state-dict hash
    proves the weights are the ones the run produced.
    """

    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


class Backend(abc.ABC):
    """Somewhere an archive can be put and read back."""

    name: str

    @abc.abstractmethod
    def put(self, local_path: str | os.PathLike[str], key: str) -> UploadResult:
        """Store ``local_path`` under ``key`` and return what was written."""

    @abc.abstractmethod
    def get(self, key: str, local_path: str | os.PathLike[str]) -> str:
        """Fetch ``key`` to ``local_path`` and return the path."""

    @abc.abstractmethod
    def list(self, prefix: str = "") -> list[str]:
        """List keys under ``prefix``."""


# Paths that are not durable, however much the caller insists.  The repository
# root is included because committing weights to Git is the thing this tooling
# exists to avoid.
_EPHEMERAL_PREFIXES: tuple[str, ...] = (
    "/tmp",
    "/var/tmp",
    "/dev/shm",
    "/run",
)


def _repo_root() -> Path | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).resolve().parent,
        )
    except Exception:
        return None
    root = out.stdout.strip()
    return Path(root).resolve() if root else None


def _reject_if_ephemeral(root: Path, *, allow_ephemeral: bool) -> None:
    resolved = root.resolve()
    if not allow_ephemeral:
        for prefix in _EPHEMERAL_PREFIXES:
            if resolved == Path(prefix) or prefix in (str(p) for p in resolved.parents):
                raise RejectedLocation(
                    f"{resolved} is under {prefix}, which does not survive instance "
                    "reclamation. Point --archive-root at a mounted persistent "
                    "volume, or pass --allow-ephemeral-root if you are only "
                    "testing the tooling."
                )
    repo = _repo_root()
    if repo is not None and (resolved == repo or repo in resolved.parents):
        raise RejectedLocation(
            f"{resolved} is inside the Git working tree at {repo}. Checkpoints "
            "must not be committed; choose a destination outside the repository."
        )


class LocalDirBackend(Backend):
    """Write archives into a directory on a mounted filesystem.

    Durability is the *directory's* property, not this class's.  On a Vast.ai
    box that means a persistent volume; the constructor rejects the obvious
    non-durable choices rather than letting a run finish and then discovering
    the weights were in ``/tmp``.
    """

    name = "local"

    def __init__(self, root: str | os.PathLike[str], *, allow_ephemeral: bool = False) -> None:
        self.root = Path(root)
        _reject_if_ephemeral(self.root, allow_ephemeral=allow_ephemeral)
        self.root.mkdir(parents=True, exist_ok=True)

    def _resolve(self, key: str) -> Path:
        if key.startswith("/") or ".." in Path(key).parts:
            raise ValueError(f"key must be a relative path without '..': {key!r}")
        return self.root / key

    def put(self, local_path: str | os.PathLike[str], key: str) -> UploadResult:
        dest = self._resolve(key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        # Write to a sibling temp name then rename, so an interrupted copy never
        # leaves a short file sitting at the real key looking complete.
        staging = dest.with_name(dest.name + ".partial")
        shutil.copyfile(local_path, staging)
        os.replace(staging, dest)
        digest = sha256_file(dest)
        source_digest = sha256_file(local_path)
        if digest != source_digest:
            raise IOError(
                f"copy of {local_path} to {dest} changed the bytes "
                f"({source_digest} -> {digest})"
            )
        return UploadResult(uri=dest.as_uri(), bytes_written=dest.stat().st_size, sha256=digest)

    def get(self, key: str, local_path: str | os.PathLike[str]) -> str:
        src = self._resolve(key)
        if not src.is_file():
            raise FileNotFoundError(str(src))
        Path(local_path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, local_path)
        return str(local_path)

    def list(self, prefix: str = "") -> list[str]:
        base = self.root / prefix if prefix else self.root
        if not base.exists():
            return []
        return sorted(
            str(p.relative_to(self.root))
            for p in base.rglob("*")
            if p.is_file() and not p.name.endswith(".partial")
        )


# Backends that are named in the archive design but have no credentials in this
# environment.  They are listed so that `--backend s3` gives a useful refusal
# rather than a KeyError, and so the set of intended targets is documented.
_UNCONFIGURED: dict[str, str] = {
    "s3": "boto3 is not installed and no AWS credentials are configured",
    "gcs": "google-cloud-storage is not installed and no GCP credentials are configured",
    "zenodo": "no Zenodo deposition token is configured",
    "hf": "huggingface_hub is not installed and no HF token is configured",
}


def get_backend(
    kind: str,
    *,
    root: str | os.PathLike[str] | None = None,
    allow_ephemeral: bool = False,
) -> Backend:
    """Return a backend by name, or refuse with a usable message."""

    if kind == "local":
        if root is None:
            raise ValueError("the local backend requires root=")
        return LocalDirBackend(root, allow_ephemeral=allow_ephemeral)
    if kind in _UNCONFIGURED:
        raise NotConfigured(
            f"backend {kind!r} is not configured in this environment: "
            f"{_UNCONFIGURED[kind]}. Archive locally first, then transfer with a "
            "tool that holds the credentials."
        )
    raise ValueError(f"unknown backend {kind!r}; known: local, {', '.join(sorted(_UNCONFIGURED))}")


def available_backends() -> Iterable[str]:
    return ("local", *sorted(_UNCONFIGURED))
