"""Tests for the fine-tuned-weight export check.

The defect these guard against: the Tox21 collector exported reports, metrics
and logs but never the fine-tuned weights, and every copy helper returned 0 on
failure, so a green run proved nothing about whether the checkpoints survived.
"""

from __future__ import annotations

import importlib.util
import json
import pathlib

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
MODULE_PATH = REPO_ROOT / "scripts" / "ci" / "verify_weight_export.py"

_spec = importlib.util.spec_from_file_location("verify_weight_export", MODULE_PATH)
vwe = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(vwe)


def _write_ckpt(path: pathlib.Path, size: int = 2048, fill: bytes = b"\x01") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(fill * size)


def _tree(root: pathlib.Path, assays, seeds, *, size: int = 2048) -> None:
    for assay in assays:
        for seed in seeds:
            _write_ckpt(root / assay / f"seed_{seed}" / "ft_best.pt", size=size)


# --------------------------------------------------------------------------
# manifest
# --------------------------------------------------------------------------


def test_manifest_hashes_every_checkpoint(tmp_path):
    _tree(tmp_path, ["NR-AR", "SR-ARE"], [1, 2])
    manifest = vwe.build_manifest(tmp_path)

    assert manifest["weight_count"] == 4
    paths = {entry["path"] for entry in manifest["weights"]}
    assert paths == {
        "NR-AR/seed_1/ft_best.pt",
        "NR-AR/seed_2/ft_best.pt",
        "SR-ARE/seed_1/ft_best.pt",
        "SR-ARE/seed_2/ft_best.pt",
    }
    for entry in manifest["weights"]:
        assert len(entry["sha256"]) == 64
        assert entry["bytes"] == 2048


def test_manifest_digest_matches_content_and_distinguishes_files(tmp_path):
    _write_ckpt(tmp_path / "a" / "seed_1" / "ft_best.pt", fill=b"\xaa")
    _write_ckpt(tmp_path / "b" / "seed_1" / "ft_best.pt", fill=b"\xbb")
    entries = {e["path"]: e for e in vwe.build_manifest(tmp_path)["weights"]}

    import hashlib

    expected = hashlib.sha256(b"\xaa" * 2048).hexdigest()
    assert entries["a/seed_1/ft_best.pt"]["sha256"] == expected
    # Different content must hash differently, or the manifest cannot detect a
    # swapped or corrupted checkpoint.
    assert (
        entries["a/seed_1/ft_best.pt"]["sha256"]
        != entries["b/seed_1/ft_best.pt"]["sha256"]
    )


def test_manifest_ignores_reports_and_logs(tmp_path):
    _write_ckpt(tmp_path / "NR-AR" / "seed_1" / "ft_best.pt")
    (tmp_path / "tox21_metrics.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "tox21.log").write_text("hello", encoding="utf-8")

    manifest = vwe.build_manifest(tmp_path)
    assert manifest["weight_count"] == 1


def test_manifest_covers_every_checkpoint_suffix(tmp_path):
    for name in ("a.pt", "b.pth", "c.ckpt", "d.bin", "e.safetensors"):
        _write_ckpt(tmp_path / name)
    (tmp_path / "f.txt").write_text("x" * 2048, encoding="utf-8")

    assert vwe.build_manifest(tmp_path)["weight_count"] == 5


def test_manifest_of_a_missing_root_is_empty_not_an_error(tmp_path):
    manifest = vwe.build_manifest(tmp_path / "nope")
    assert manifest["weight_count"] == 0


# --------------------------------------------------------------------------
# expectation
# --------------------------------------------------------------------------


def test_expected_relpaths_matches_the_finetune_layout():
    assert vwe.expected_relpaths(["NR-AR"], [1, 2]) == [
        "NR-AR/seed_1/ft_best.pt",
        "NR-AR/seed_2/ft_best.pt",
    ]


def test_normalise_accepts_commas_and_repeats():
    assert vwe._normalise(["NR-AR,SR-ARE", "NR-AhR"]) == ["NR-AR", "SR-ARE", "NR-AhR"]
    assert vwe._normalise(["1 2", "3"]) == ["1", "2", "3"]
    assert vwe._normalise(None) == []
    assert vwe._normalise([" , "]) == []


# --------------------------------------------------------------------------
# verify -- the actual gate
# --------------------------------------------------------------------------


def test_complete_export_passes(tmp_path):
    assays, seeds = ["NR-AR", "SR-ARE"], [1, 2, 3]
    _tree(tmp_path, assays, seeds)
    ok, problems = vwe.verify(
        vwe.build_manifest(tmp_path), vwe.expected_relpaths(assays, seeds)
    )
    assert ok, problems
    assert problems == []


def test_one_missing_seed_fails_and_names_it(tmp_path):
    assays, seeds = ["NR-AR", "SR-ARE"], [1, 2, 3]
    _tree(tmp_path, assays, seeds)
    (tmp_path / "SR-ARE" / "seed_2" / "ft_best.pt").unlink()

    ok, problems = vwe.verify(
        vwe.build_manifest(tmp_path), vwe.expected_relpaths(assays, seeds)
    )
    assert not ok
    assert problems == ["missing: SR-ARE/seed_2/ft_best.pt"]


def test_an_entire_missing_assay_fails_for_every_seed(tmp_path):
    assays, seeds = ["NR-AR", "SR-ARE"], [1, 2]
    _tree(tmp_path, ["NR-AR"], seeds)

    ok, problems = vwe.verify(
        vwe.build_manifest(tmp_path), vwe.expected_relpaths(assays, seeds)
    )
    assert not ok
    assert sorted(problems) == [
        "missing: SR-ARE/seed_1/ft_best.pt",
        "missing: SR-ARE/seed_2/ft_best.pt",
    ]


def test_a_truncated_checkpoint_fails_even_though_the_file_exists(tmp_path):
    """The collector's `ssh ... cat > file` fallback truncates on failure.

    The file is then present and non-empty, so an existence check passes while
    the checkpoint is unloadable. Size is what catches it.
    """

    _tree(tmp_path, ["NR-AR"], [1])
    (tmp_path / "NR-AR" / "seed_1" / "ft_best.pt").write_bytes(b"\x01" * 12)

    ok, problems = vwe.verify(
        vwe.build_manifest(tmp_path), vwe.expected_relpaths(["NR-AR"], [1])
    )
    assert not ok
    assert len(problems) == 1
    assert problems[0].startswith("truncated: NR-AR/seed_1/ft_best.pt is 12 bytes")


def test_a_zero_byte_checkpoint_fails(tmp_path):
    _tree(tmp_path, ["NR-AR"], [1])
    (tmp_path / "NR-AR" / "seed_1" / "ft_best.pt").write_bytes(b"")

    ok, problems = vwe.verify(
        vwe.build_manifest(tmp_path), vwe.expected_relpaths(["NR-AR"], [1])
    )
    assert not ok
    assert "truncated" in problems[0]


def test_extra_checkpoints_do_not_fail_the_check(tmp_path):
    """Per-epoch snapshots and links are expected extras, not problems."""

    _tree(tmp_path, ["NR-AR"], [1])
    _write_ckpt(tmp_path / "NR-AR" / "seed_1" / "ft_epoch_3.pt")
    _write_ckpt(tmp_path / "NR-AR" / "head.pt")

    ok, problems = vwe.verify(
        vwe.build_manifest(tmp_path), vwe.expected_relpaths(["NR-AR"], [1])
    )
    assert ok, problems


def test_an_empty_tree_with_no_declaration_refuses_to_pass(tmp_path):
    """The vacuous case: nothing exported, nothing expected.

    Reporting success here is exactly the defect being fixed -- it is what a
    green run currently means.
    """

    ok, problems = vwe.verify(vwe.build_manifest(tmp_path), [])
    assert not ok
    assert "refusing to report success" in problems[0]


def test_allow_empty_permits_a_stage_with_no_weights(tmp_path):
    ok, problems = vwe.verify(vwe.build_manifest(tmp_path), [], allow_empty=True)
    assert ok, problems


def test_allow_empty_still_fails_a_declared_but_missing_cell(tmp_path):
    """--allow-empty must not become a blanket override."""

    ok, problems = vwe.verify(
        vwe.build_manifest(tmp_path),
        vwe.expected_relpaths(["NR-AR"], [1]),
        allow_empty=True,
    )
    assert not ok
    assert problems == ["missing: NR-AR/seed_1/ft_best.pt"]


def test_any_seed_mode_accepts_any_seed_number(tmp_path):
    _tree(tmp_path, ["NR-AR"], [41])
    ok, problems = vwe.verify(
        vwe.build_manifest(tmp_path), [], assays_any_seed=["NR-AR"]
    )
    assert ok, problems


def test_any_seed_mode_fails_a_missing_assay(tmp_path):
    _tree(tmp_path, ["NR-AR"], [1])
    ok, problems = vwe.verify(
        vwe.build_manifest(tmp_path), [], assays_any_seed=["NR-AR", "SR-ARE"]
    )
    assert not ok
    assert problems == ["no usable ft_best.pt for assay 'SR-ARE' at any seed"]


def test_any_seed_mode_rejects_an_assay_whose_only_checkpoint_is_truncated(tmp_path):
    """A present-but-truncated file must not satisfy the assay."""

    _tree(tmp_path, ["NR-AR"], [1])
    (tmp_path / "NR-AR" / "seed_1" / "ft_best.pt").write_bytes(b"\x01" * 8)
    ok, problems = vwe.verify(
        vwe.build_manifest(tmp_path), [], assays_any_seed=["NR-AR"]
    )
    assert not ok
    assert problems == ["no usable ft_best.pt for assay 'NR-AR' at any seed"]


def test_any_seed_mode_is_not_satisfied_by_a_head_or_encoder_export(tmp_path):
    """head.pt and encoder_ft_*.pt sit beside the seed dirs; neither is a
    per-seed fine-tuned checkpoint, so neither should satisfy the assay."""

    (tmp_path / "NR-AR").mkdir(parents=True)
    _write_ckpt(tmp_path / "NR-AR" / "head.pt")
    _write_ckpt(tmp_path / "NR-AR" / "encoder_ft_main.pt")

    ok, problems = vwe.verify(
        vwe.build_manifest(tmp_path), [], assays_any_seed=["NR-AR"]
    )
    assert not ok


def test_any_seed_mode_does_not_match_an_assay_by_prefix(tmp_path):
    """'NR-AR' must not be satisfied by a checkpoint under 'NR-AR-LBD'."""

    _tree(tmp_path, ["NR-AR-LBD"], [1])
    ok, problems = vwe.verify(
        vwe.build_manifest(tmp_path), [], assays_any_seed=["NR-AR"]
    )
    assert not ok
    assert problems == ["no usable ft_best.pt for assay 'NR-AR' at any seed"]


def test_a_malformed_manifest_fails_rather_than_passing(tmp_path):
    ok, problems = vwe.verify({"weights": "not-a-list"}, [])
    assert not ok
    assert "malformed" in problems[0]


def test_an_unreadable_file_is_reported_not_skipped(tmp_path):
    manifest = {
        "weights": [{"path": "NR-AR/seed_1/ft_best.pt", "error": "read failed: EIO"}]
    }
    ok, problems = vwe.verify(manifest, ["NR-AR/seed_1/ft_best.pt"])
    assert not ok
    assert problems[0].startswith("unreadable: NR-AR/seed_1/ft_best.pt")


def test_an_entry_without_a_digest_fails(tmp_path):
    manifest = {"weights": [{"path": "a/seed_1/ft_best.pt", "bytes": 4096}]}
    ok, problems = vwe.verify(manifest, ["a/seed_1/ft_best.pt"])
    assert not ok
    assert problems == ["unhashed: a/seed_1/ft_best.pt"]


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def test_cli_manifest_then_verify_round_trip(tmp_path, capsys):
    assays, seeds = ["NR-AR", "SR-ARE"], [1, 2]
    _tree(tmp_path, assays, seeds)

    assert vwe.main(["manifest", str(tmp_path)]) == 0
    manifest_path = tmp_path / vwe.MANIFEST_NAME
    assert manifest_path.is_file()
    assert json.loads(manifest_path.read_text())["weight_count"] == 4

    rc = vwe.main(
        ["verify", str(tmp_path), "--assays", "NR-AR,SR-ARE", "--seeds", "1,2"]
    )
    assert rc == 0


def test_cli_verify_exits_nonzero_when_a_weight_is_missing(tmp_path):
    _tree(tmp_path, ["NR-AR"], [1])
    vwe.main(["manifest", str(tmp_path)])

    rc = vwe.main(["verify", str(tmp_path), "--assays", "NR-AR", "--seeds", "1,2"])
    assert rc == 1


def test_cli_verify_without_a_manifest_exits_nonzero(tmp_path):
    rc = vwe.main(["verify", str(tmp_path), "--assays", "NR-AR", "--seeds", "1"])
    assert rc == 3


def test_cli_rejects_seeds_without_assays(tmp_path):
    """Otherwise the expectation is empty and the check silently proves nothing."""

    _tree(tmp_path, ["NR-AR"], [1])
    vwe.main(["manifest", str(tmp_path)])
    rc = vwe.main(["verify", str(tmp_path), "--seeds", "1"])
    assert rc == 3


def test_cli_assays_without_seeds_requires_one_checkpoint_per_assay(tmp_path):
    """The seed grid lives in the stage config, so the workflow often knows
    only the assay list. That must still be a real check."""

    _tree(tmp_path, ["NR-AR", "SR-ARE"], [7])  # an undeclared seed
    vwe.main(["manifest", str(tmp_path)])
    assert vwe.main(["verify", str(tmp_path), "--assays", "NR-AR,SR-ARE"]) == 0

    # Drop one assay entirely -- a lost column of the results table.
    import shutil

    shutil.rmtree(tmp_path / "SR-ARE")
    vwe.main(["manifest", str(tmp_path)])
    assert vwe.main(["verify", str(tmp_path), "--assays", "NR-AR,SR-ARE"]) == 1


def test_cli_manifest_writes_to_an_explicit_out_path(tmp_path):
    _tree(tmp_path, ["NR-AR"], [1])
    out = tmp_path / "nested" / "m.json"
    assert vwe.main(["manifest", str(tmp_path), "--out", str(out)]) == 0
    assert out.is_file()
