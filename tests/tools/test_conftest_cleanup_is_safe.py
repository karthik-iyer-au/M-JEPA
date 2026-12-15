"""The session cleanup fixture must not delete committed artifacts.

``tests/conftest.py`` ends every session by removing artifact directories. Run
from the repository root, the original version deleted the committed
``reports/`` tree, which holds the IG-ablation snapshot its own README says is
"committed so the data survives container reclamation", plus the round-2
reviewer response letter. On a Vast instance it also deleted live stage
outputs.

These tests exercise the fixture for real, in a throwaway git repository, so
they can go red against the unguarded version without touching this checkout.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


def _git(args: list[str], cwd: Path) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)


@pytest.fixture
def sandbox(tmp_path: Path) -> Path:
    """A git repo with a committed ``reports/`` tree, standing in for this one."""

    root = tmp_path / "repo"
    (root / "reports" / "ig_grid_data").mkdir(parents=True)
    (root / "reports" / "ig_grid_data" / "snapshot.txt").write_text(
        "irreplaceable evidence", encoding="utf-8"
    )
    _git(["init", "-q"], root)
    _git(["config", "user.email", "test@example.invalid"], root)
    _git(["config", "user.name", "test"], root)
    _git(["add", "-A"], root)
    _git(["commit", "-q", "-m", "committed evidence"], root)
    return root


def _run_session(sandbox_root: Path, probe_body: str) -> subprocess.CompletedProcess:
    """Run pytest inside ``sandbox_root`` with this repository's conftest loaded."""

    probe = sandbox_root / "test_probe.py"
    probe.write_text(probe_body, encoding="utf-8")
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-o",
            "addopts=",
            "-q",
            "-p",
            "no:cacheprovider",
            "-p",
            "tests.conftest",
            "test_probe.py",
        ],
        cwd=sandbox_root,
        capture_output=True,
        text=True,
        env={"PYTHONPATH": str(REPO_ROOT), "PATH": os.environ.get("PATH", "")},
    )


def test_committed_reports_survive_a_session(sandbox: Path):
    evidence = sandbox / "reports" / "ig_grid_data" / "snapshot.txt"
    result = _run_session(sandbox, "def test_nothing():\n    assert True\n")
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
    assert evidence.is_file(), (
        "the committed reports/ tree was deleted by the cleanup fixture\n"
        f"{result.stdout}\n{result.stderr}"
    )
    assert evidence.read_text(encoding="utf-8") == "irreplaceable evidence"


def test_a_pre_existing_untracked_artifact_dir_also_survives(sandbox: Path):
    """Live stage outputs on a GPU box are not committed, and still matter."""

    live = sandbox / "outputs"
    live.mkdir()
    (live / "stage.json").write_text("{}", encoding="utf-8")
    result = _run_session(sandbox, "def test_nothing():\n    assert True\n")
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
    assert (live / "stage.json").is_file(), "a pre-existing outputs/ tree was deleted"


def test_cleanup_still_removes_what_the_session_created(sandbox: Path):
    """The guards must not turn the fixture into a no-op."""

    result = _run_session(
        sandbox,
        "from pathlib import Path\n"
        "def test_make_outputs():\n"
        "    Path('analysis').mkdir(exist_ok=True)\n"
        "    Path('analysis/scratch.txt').write_text('x')\n",
    )
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
    assert not (sandbox / "analysis").exists(), (
        "cleanup no longer removes untracked directories the session created"
    )
