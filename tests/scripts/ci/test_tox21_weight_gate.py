"""End-to-end tests for the Tox21 collector's fine-tuned-weight gate.

These drive the real ``collect-tox21-artifacts.sh`` with stubbed transport.
The "remote" paths are genuine local paths, so the stub ``ssh`` can simply run
the command it is handed -- ``test -d``, ``find``, ``stat`` and ``cat`` then do
real work against real files, and the script's own logic is what is under test.

The stub deliberately does **not** read stdin. The equivalent stub in
``test_phase2_artifacts.py`` does ``payload="$(cat)"`` whenever stdin is not a
tty, which blocks forever under pytest's captured stdin; that test is a known
hang. Nothing here reads stdin, and every subprocess call passes
``stdin=DEVNULL``.
"""

from __future__ import annotations

import json
import os
import pathlib
import subprocess

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
COLLECTOR = REPO_ROOT / "scripts" / "ci" / "collect-tox21-artifacts.sh"

ASSAYS = ["NR-AR", "SR-ARE"]
SEEDS = ["1", "2"]


def _write_stub(path: pathlib.Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")
    path.chmod(0o755)


def _make_stubs(stub_dir: pathlib.Path) -> None:
    stub_dir.mkdir(parents=True, exist_ok=True)

    # ssh: drop the transport flags and the user@host argument, then run the
    # remaining command locally. No stdin is read.
    _write_stub(
        stub_dir / "ssh",
        """#!/usr/bin/env bash
args=()
while (($#)); do
  case "$1" in
    -i|-p|-o) shift 2; continue ;;
    -*) shift; continue ;;
  esac
  args+=("$1")
  shift
done
if ((${#args[@]} < 2)); then exit 0; fi
cmd=("${args[@]:1}")
exec bash -c "${cmd[*]}" </dev/null
""",
    )

    # rsync: report itself as unusable so the script takes the per-file path,
    # which is the branch that propagates copy failures.
    _write_stub(
        stub_dir / "rsync",
        """#!/usr/bin/env bash
if [[ "${1:-}" == "--version" ]]; then exit 1; fi
exit 1
""",
    )

    # scp: no-op failure, so copy_file falls through to the ssh stream.
    _write_stub(stub_dir / "scp", "#!/usr/bin/env bash\nexit 1\n")


def _make_remote(root: pathlib.Path, assays, seeds, *, ckpt_bytes: int = 4096):
    """Build a plausible remote experiment tree."""

    tox21 = root / "tox21"
    (tox21 / "stage-outputs").mkdir(parents=True, exist_ok=True)
    (tox21 / "stage-outputs" / "tox21_summary.json").write_text("{}", encoding="utf-8")
    (tox21 / "tox21_fine_tuned_metrics.csv").write_text("task,auc\n", encoding="utf-8")

    finetune = root / "finetune"
    for assay in assays:
        for seed in seeds:
            seed_dir = finetune / assay / f"seed_{seed}"
            seed_dir.mkdir(parents=True, exist_ok=True)
            (seed_dir / "ft_best.pt").write_bytes(bytes([seed_dir.__hash__() & 0xFF]) * ckpt_bytes)
            (seed_dir / "ft_epoch_1.pt").write_bytes(b"\x02" * ckpt_bytes)
        (finetune / assay / "head.pt").write_bytes(b"\x03" * ckpt_bytes)
        (finetune / assay / "encoder_ft_main.pt").write_bytes(b"\x04" * ckpt_bytes)
    return tox21, finetune


def _run(tmp_path, remote_root, dest, *, env_extra=None, stage="evaluation"):
    stub_dir = tmp_path / "stubs"
    _make_stubs(stub_dir)

    env = dict(os.environ)
    env.update(
        {
            "PATH": f"{stub_dir}:{env['PATH']}",
            "SSH_KEY": "dummy-key",
            "VAST_USER": "user",
            "VAST_HOST": "host",
            "VAST_PORT": "22",
            "EXPERIMENTS_ROOT": str(remote_root.parent),
            "EXP_ROOT": str(remote_root),
            "TOX21_TASKS": ",".join(ASSAYS),
            "TOX21_SEEDS": ",".join(SEEDS),
            "HOME": str(tmp_path / "home"),
        }
    )
    (tmp_path / "home" / ".ssh").mkdir(parents=True, exist_ok=True)
    env.update(env_extra or {})

    return subprocess.run(
        ["bash", str(COLLECTOR), stage, str(dest)],
        env=env,
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        timeout=180,
    )


@pytest.fixture
def remote(tmp_path):
    root = tmp_path / "experiments" / "run-123"
    root.mkdir(parents=True)
    return root


def test_a_complete_run_collects_every_declared_weight(tmp_path, remote):
    _make_remote(remote, ASSAYS, SEEDS)
    dest = tmp_path / "out"

    proc = _run(tmp_path, remote, dest)
    assert proc.returncode == 0, proc.stderr

    weights = dest / "evaluation" / "weights"
    for assay in ASSAYS:
        for seed in SEEDS:
            assert (weights / assay / f"seed_{seed}" / "ft_best.pt").is_file()
        assert (weights / assay / "head.pt").is_file()
        assert (weights / assay / "encoder_ft_main.pt").is_file()

    manifest = json.loads((weights / "weights_manifest.json").read_text())
    collected = {e["path"] for e in manifest["weights"]}
    assert "NR-AR/seed_1/ft_best.pt" in collected
    for entry in manifest["weights"]:
        assert len(entry["sha256"]) == 64


def test_a_missing_seed_fails_the_collector(tmp_path, remote):
    """The defect: this used to exit 0 and upload reports without weights."""

    _, finetune = _make_remote(remote, ASSAYS, SEEDS)
    (finetune / "SR-ARE" / "seed_2" / "ft_best.pt").unlink()
    dest = tmp_path / "out"

    proc = _run(tmp_path, remote, dest)
    assert proc.returncode != 0
    assert "SR-ARE/seed_2/ft_best.pt" in proc.stderr
    assert "failing so the run is not recorded as reproducible" in proc.stderr


def test_no_weights_at_all_fails_the_collector(tmp_path, remote):
    _make_remote(remote, [], [])
    dest = tmp_path / "out"

    proc = _run(tmp_path, remote, dest)
    assert proc.returncode != 0
    # Every declared cell should be named, not just the first.
    for assay in ASSAYS:
        for seed in SEEDS:
            assert f"{assay}/seed_{seed}/ft_best.pt" in proc.stderr


def test_reports_are_still_collected_even_when_the_gate_fails(tmp_path, remote):
    """A failing gate must not cost the diagnostics needed to fix the run."""

    tox21, finetune = _make_remote(remote, ASSAYS, SEEDS)
    (finetune / "NR-AR" / "seed_1" / "ft_best.pt").unlink()
    dest = tmp_path / "out"

    proc = _run(tmp_path, remote, dest)
    assert proc.returncode != 0
    assert (dest / "evaluation" / "stage-outputs" / "tox21_summary.json").is_file()
    assert (dest / "evaluation" / "tox21_fine_tuned_metrics.csv").is_file()


def test_require_weights_zero_downgrades_the_gate_to_a_warning(tmp_path, remote):
    _, finetune = _make_remote(remote, ASSAYS, SEEDS)
    (finetune / "SR-ARE" / "seed_2" / "ft_best.pt").unlink()
    dest = tmp_path / "out"

    proc = _run(tmp_path, remote, dest, env_extra={"TOX21_REQUIRE_WEIGHTS": "0"})
    assert proc.returncode == 0, proc.stderr
    assert "weight export incomplete" in proc.stderr


def test_epoch_snapshots_are_excluded_by_default(tmp_path, remote):
    _make_remote(remote, ASSAYS, SEEDS)
    dest = tmp_path / "out"

    proc = _run(tmp_path, remote, dest)
    assert proc.returncode == 0, proc.stderr
    weights = dest / "evaluation" / "weights"
    assert not (weights / "NR-AR" / "seed_1" / "ft_epoch_1.pt").exists()


def test_epoch_snapshots_are_collected_when_requested(tmp_path, remote):
    _make_remote(remote, ASSAYS, SEEDS)
    dest = tmp_path / "out"

    proc = _run(
        tmp_path, remote, dest, env_extra={"TOX21_COLLECT_EPOCH_CKPTS": "1"}
    )
    assert proc.returncode == 0, proc.stderr
    weights = dest / "evaluation" / "weights"
    assert (weights / "NR-AR" / "seed_1" / "ft_epoch_1.pt").is_file()


def test_a_truncated_transfer_is_discarded_rather_than_kept(tmp_path, remote):
    """copy_file streams to a .partial file and checks the byte count.

    Writing straight to the destination would leave a truncated checkpoint in
    place -- present and non-empty, so an existence check would pass.
    """

    _make_remote(remote, ASSAYS, SEEDS)
    dest = tmp_path / "out"
    stub_dir = tmp_path / "stubs"
    _make_stubs(stub_dir)

    # Make `cat` of a checkpoint emit fewer bytes than `stat` reports.
    _write_stub(
        stub_dir / "ssh",
        """#!/usr/bin/env bash
args=()
while (($#)); do
  case "$1" in
    -i|-p|-o) shift 2; continue ;;
    -*) shift; continue ;;
  esac
  args+=("$1")
  shift
done
if ((${#args[@]} < 2)); then exit 0; fi
cmd=("${args[@]:1}")
joined="${cmd[*]}"
if [[ "$joined" == cat* && "$joined" == *ft_best.pt* ]]; then
  printf 'x'
  exit 0
fi
exec bash -c "$joined" </dev/null
""",
    )

    env = dict(os.environ)
    env.update(
        {
            "PATH": f"{stub_dir}:{env['PATH']}",
            "SSH_KEY": "k",
            "VAST_USER": "u",
            "VAST_HOST": "h",
            "VAST_PORT": "22",
            "EXPERIMENTS_ROOT": str(remote.parent),
            "EXP_ROOT": str(remote),
            "TOX21_TASKS": ",".join(ASSAYS),
            "TOX21_SEEDS": ",".join(SEEDS),
            "HOME": str(tmp_path / "home"),
        }
    )
    (tmp_path / "home" / ".ssh").mkdir(parents=True, exist_ok=True)

    proc = subprocess.run(
        ["bash", str(COLLECTOR), "evaluation", str(dest)],
        env=env,
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        timeout=180,
    )

    assert proc.returncode != 0
    assert "truncated" in proc.stderr
    # The one-byte file must not be sitting there pretending to be a checkpoint.
    stray = dest / "evaluation" / "weights" / "NR-AR" / "seed_1" / "ft_best.pt"
    assert not stray.exists(), "a truncated checkpoint was left in place"
    assert not list((dest / "evaluation" / "weights").rglob("*.partial"))
