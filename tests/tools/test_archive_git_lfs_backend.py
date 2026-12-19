"""Tests for GitLfsBackend, the one backend allowed to write inside the repo.

The property worth testing is not that a copy works -- it is that the backend
*refuses* a key Git LFS does not claim.  A checkpoint written to an untracked
path gets committed as a raw Git object, which cannot be removed afterwards
without rewriting history for everyone who cloned.  That refusal is the whole
reason the in-repo ban could be narrowed instead of simply deleted.

Each test builds its own throwaway repository rather than touching the real
one, so none of this depends on the state of the working tree it runs in.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from tools.archive.storage import (
    GitLfsBackend,
    NotConfigured,
    RejectedLocation,
    available_backends,
    get_backend,
    sha256_file,
)

pytestmark = pytest.mark.skipif(
    shutil.which("git") is None or shutil.which("git-lfs") is None,
    reason="needs git and git-lfs on PATH",
)


def _repo(tmp_path: Path, gitattributes: str) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    (root / ".gitattributes").write_text(gitattributes)
    return root


def _payload(tmp_path: Path, name: str = "ckpt.pt", body: bytes = b"\x00weights") -> Path:
    p = tmp_path / name
    p.write_bytes(body)
    return p


TRACKED = "archive/**/*.pt filter=lfs diff=lfs merge=lfs -text\n"


def test_a_key_git_lfs_does_not_track_is_refused(tmp_path):
    root = _repo(tmp_path, TRACKED)
    backend = GitLfsBackend("archive", repo_root=root)
    src = _payload(tmp_path)

    with pytest.raises(RejectedLocation) as excinfo:
        backend.put(src, "pretrain/encoder.bin")

    assert "not tracked by Git LFS" in str(excinfo.value)
    assert not (root / "archive" / "pretrain" / "encoder.bin").exists(), \
        "the file was written despite the refusal"


def test_a_tracked_key_round_trips_byte_for_byte(tmp_path):
    root = _repo(tmp_path, TRACKED)
    backend = GitLfsBackend("archive", repo_root=root)
    src = _payload(tmp_path)
    expected = sha256_file(src)

    result = backend.put(src, "pretrain/encoder.pt")
    assert result.sha256 == expected
    assert result.bytes_written == src.stat().st_size

    out = tmp_path / "fetched.pt"
    backend.get("pretrain/encoder.pt", out)
    assert sha256_file(out) == expected
    assert backend.list() == ["pretrain/encoder.pt"]


def test_git_stages_the_archived_file_as_a_pointer_not_the_bytes(tmp_path):
    """The end-to-end property: Git must store a pointer, not a 250 MB blob.

    Everything else here could pass while Git still committed the raw bytes,
    which is the failure that cannot be undone.
    """
    root = _repo(tmp_path, TRACKED)
    subprocess.run(["git", "lfs", "install", "--local"], cwd=root, check=True,
                   capture_output=True)
    backend = GitLfsBackend("archive", repo_root=root)
    src = _payload(tmp_path, body=b"\x01" * 4096)
    expected = sha256_file(src)

    backend.put(src, "pretrain/encoder.pt")
    subprocess.run(["git", "add", "archive/pretrain/encoder.pt"], cwd=root,
                   check=True, capture_output=True)
    staged = subprocess.run(
        ["git", "cat-file", "-p", ":archive/pretrain/encoder.pt"],
        cwd=root, check=True, capture_output=True, text=True).stdout

    assert staged.startswith("version https://git-lfs.github.com/spec/v1"), \
        f"staged as raw bytes, not an LFS pointer: {staged[:60]!r}"
    assert f"oid sha256:{expected}" in staged, \
        "the pointer does not name the file's digest"


def test_an_unfetched_pointer_is_reported_rather_than_handed_back(tmp_path):
    """A fresh clone leaves pointers. Returning one would fail inside torch.load."""
    root = _repo(tmp_path, TRACKED)
    backend = GitLfsBackend("archive", repo_root=root)
    pointer = root / "archive" / "pretrain" / "encoder.pt"
    pointer.parent.mkdir(parents=True)
    pointer.write_bytes(
        b"version https://git-lfs.github.com/spec/v1\n"
        b"oid sha256:" + b"0" * 64 + b"\nsize 4194304\n"
    )

    with pytest.raises(FileNotFoundError, match="git lfs pull"):
        backend.get("pretrain/encoder.pt", tmp_path / "out.pt")


def test_a_key_escaping_the_archive_directory_is_refused(tmp_path):
    root = _repo(tmp_path, TRACKED)
    backend = GitLfsBackend("archive", repo_root=root)
    src = _payload(tmp_path)

    for key in ("../escaped.pt", "/absolute.pt"):
        with pytest.raises(ValueError):
            backend.put(src, key)


def test_the_local_backend_still_refuses_in_repo_destinations(tmp_path):
    """The narrowing must be scoped to git-lfs, not a hole in the old guard."""
    with pytest.raises(RejectedLocation, match="inside the Git working tree"):
        get_backend("local", root=Path(__file__).resolve().parent)


def test_the_backend_is_discoverable_and_unknown_names_still_refuse():
    assert "git-lfs" in available_backends()
    with pytest.raises(ValueError, match="git-lfs"):
        get_backend("not-a-backend")
    with pytest.raises(NotConfigured):
        get_backend("zenodo")


def test_outside_a_git_tree_it_refuses_rather_than_writing_somewhere_odd(tmp_path):
    plain = tmp_path / "not-a-repo"
    plain.mkdir()
    with pytest.raises(RejectedLocation, match="Git working tree"):
        GitLfsBackend("archive", repo_root=plain)
