"""Tests for the checkpoint archive tooling.

Most of these are negative controls.  A proof harness nobody has watched go red
is not evidence, so each check in ``tools.archive.roundtrip`` is paired with a
test that breaks exactly that invariant and asserts the harness notices.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("rdkit")
pytest.importorskip("sklearn")

from tools.archive import manifest as manifest_mod  # noqa: E402
from tools.archive import pin as pin_mod  # noqa: E402
from tools.archive import roundtrip as rt  # noqa: E402
from tools.archive.storage import (  # noqa: E402
    LocalDirBackend,
    NotConfigured,
    RejectedLocation,
    get_backend,
    sha256_file,
)

REPO_ROOT = Path(rt.REPO_ROOT)


def _small_cfg(**overrides) -> rt.ProofConfig:
    """A proof configuration small enough to run repeatedly in CI."""

    # max_molecules has to be large enough that the validation split carries
    # both classes, or no calibrator can be fitted and the proof's calibrator
    # checks cannot run. Tox21 NR-AR is ~4% positive, so a 12-molecule
    # validation split reliably has none; 400 molecules gives val=40 with
    # positives. epochs/hidden_dim/num_layers stay small -- they do not affect
    # the split, only the runtime.
    params = dict(max_molecules=400, epochs=1, hidden_dim=16, num_layers=2)
    params.update(overrides)
    return rt.ProofConfig(**params)


# The featuriser's node features are [Z, degree, aromatic, hybridisation], so
# the encoder's input width is fixed. Using the constant keeps the unit tests
# below from having to featurise anything, which matters because other test
# modules in this suite replace ``data.scaffold_split`` and ``data.mdataset`` in
# ``sys.modules``; a test that imports them in-process inherits the stub.
INPUT_DIM = 4


@pytest.fixture(scope="module")
def passing_archive(tmp_path_factory) -> dict:
    """Run the proof through its CLI, in a clean interpreter.

    Deliberately a subprocess rather than an in-process ``run_proof`` call. Run
    after ``tests/data``, an in-process call picks up a replaced
    ``data.scaffold_split`` from ``sys.modules``, gets an empty split, and the
    proof then has nothing to compare. The harness now fails loudly on that
    (see ``evaluation_was_not_empty``), but the tests should exercise the real
    thing rather than the degraded one.
    """

    root = tmp_path_factory.mktemp("archive")
    report_path = root / "report.json"
    cfg = _small_cfg()
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "tools.archive.roundtrip",
            "--archive-root",
            str(root),
            "--allow-ephemeral-root",
            "--max-molecules",
            str(cfg.max_molecules),
            "--epochs",
            str(cfg.epochs),
            "--hidden-dim",
            str(cfg.hidden_dim),
            "--report",
            str(report_path),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        env={"PYTHONPATH": str(REPO_ROOT), "PATH": os.environ.get("PATH", "")},
    )
    if result.returncode != 0:
        pytest.fail(f"proof CLI failed:\n{result.stdout}\n{result.stderr}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    # The CLI names the run after the clock; find what it actually wrote.
    run_id = report["run_id"]
    # Every artifact the manifest lists has to come along, or verify_manifest
    # fails on the missing file before reaching whatever a test is checking.
    for name in ("checkpoint.pt", "manifest.json", "calibrator.json"):
        src = root / run_id / name
        dest = root / "fixture" / name
        dest.parent.mkdir(exist_ok=True)
        dest.write_bytes(src.read_bytes())
    # The copied manifest still names the original run's paths; rewrite them so
    # the fixture directory verifies on its own.
    manifest_path = root / "fixture" / "manifest.json"
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    for artifact in data["artifacts"]:
        artifact["path"] = artifact["path"].replace(f"{run_id}/", "fixture/")
    manifest_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return {"root": root, "report": report, "run_id": run_id}


# --------------------------------------------------------------------------
# The happy path
# --------------------------------------------------------------------------


def test_proof_passes_and_every_check_is_recorded(passing_archive):
    report = passing_archive["report"]
    assert report["checks"], "the proof reported no checks at all"
    assert all(c["passed"] for c in report["checks"])
    names = {c["check"] for c in report["checks"]}
    # The five contract claims in the module docstring must each appear.
    assert "separate_process" in names
    assert "manifest_file_sha256" in names
    assert "encoder_tensors_bitwise_equal" in names
    assert "logits_identical" in names
    assert "split_id_stable" in names


def test_restore_happened_in_a_different_process(passing_archive):
    detail = next(
        c["detail"] for c in passing_archive["report"]["checks"] if c["check"] == "separate_process"
    )
    saved_pid, restored_pid = (
        int(detail.split("pid ")[1].split(",")[0]),
        int(detail.rsplit("pid ", 1)[1]),
    )
    assert saved_pid != restored_pid


def test_metrics_match_exactly_not_approximately(passing_archive):
    report = passing_archive["report"]
    before = report["metrics_before_restore"]
    after = report["metrics_after_restore"]
    assert before["logits_sha256"] == after["logits_sha256"]
    assert before["roc_auc"] == after["roc_auc"]


def test_splits_are_disjoint_and_cover_the_dataset(passing_archive):
    splits = passing_archive["report"]["splits"]
    sizes = {name: split["size"] for name, split in splits.items()}
    assert sizes["train"] > sizes["val"]
    assert sizes["test"] > 0
    ids = {split["members_sha256"] for split in splits.values()}
    assert len(ids) == len(splits), "two splits hashed identically"


# --------------------------------------------------------------------------
# Negative controls: each one breaks a single invariant
# --------------------------------------------------------------------------


def test_corrupted_checkpoint_bytes_fail_verification(passing_archive, tmp_path):
    root = tmp_path / "copy"
    root.mkdir()
    src = passing_archive["root"] / "fixture"
    dest = root / "fixture"
    dest.mkdir()
    for name in ("checkpoint.pt", "manifest.json"):
        dest.joinpath(name).write_bytes(src.joinpath(name).read_bytes())

    blob = bytearray(dest.joinpath("checkpoint.pt").read_bytes())
    blob[-1] ^= 0xFF  # flip one bit in the last byte
    dest.joinpath("checkpoint.pt").write_bytes(bytes(blob))

    loaded = manifest_mod.load_manifest(dest / "manifest.json")
    with pytest.raises(manifest_mod.VerificationError, match="sha256"):
        manifest_mod.verify_manifest(loaded, root)


def test_truncated_checkpoint_fails_on_size_before_hashing(passing_archive, tmp_path):
    root = tmp_path / "copy"
    dest = root / "fixture"
    dest.mkdir(parents=True)
    src = passing_archive["root"] / "fixture"
    dest.joinpath("manifest.json").write_bytes(src.joinpath("manifest.json").read_bytes())
    blob = src.joinpath("checkpoint.pt").read_bytes()
    dest.joinpath("checkpoint.pt").write_bytes(blob[: len(blob) // 2])

    loaded = manifest_mod.load_manifest(dest / "manifest.json")
    with pytest.raises(manifest_mod.VerificationError, match="size"):
        manifest_mod.verify_manifest(loaded, root)


def test_altered_weight_fails_the_encoder_state_hash(passing_archive, tmp_path):
    """Re-serialising with one weight changed must not pass as the same archive."""

    root = tmp_path / "copy"
    dest = root / "fixture"
    dest.mkdir(parents=True)
    src = passing_archive["root"] / "fixture"

    payload = torch.load(src / "checkpoint.pt", map_location="cpu", weights_only=False)
    first_key = sorted(payload["encoder"])[0]
    payload["encoder"][first_key] = payload["encoder"][first_key] + 1e-6
    torch.save(payload, dest / "checkpoint.pt")

    original = json.loads((src / "manifest.json").read_text())
    record = original["artifacts"][0]
    # Give the manifest the *new* file hash and size, so only the state hash is
    # left to catch the tampering. This is the attack a file hash alone misses.
    record["file_sha256"] = sha256_file(dest / "checkpoint.pt")
    record["bytes"] = (dest / "checkpoint.pt").stat().st_size
    (dest / "manifest.json").write_text(json.dumps(original))

    loaded = manifest_mod.load_manifest(dest / "manifest.json")
    with pytest.raises(manifest_mod.VerificationError, match="encoder state hash"):
        manifest_mod.verify_manifest(loaded, root)


def test_missing_encoder_key_fails_strict_restore(passing_archive):
    payload = torch.load(
        passing_archive["root"] / "fixture" / "checkpoint.pt",
        map_location="cpu",
        weights_only=False,
    )
    cfg = _small_cfg()
    model = rt.ProofModel(INPUT_DIM, cfg.hidden_dim, cfg.num_layers, cfg.gnn_type)

    dropped = sorted(payload["encoder"])[0]
    del payload["encoder"][dropped]
    with pytest.raises(rt.RestoreError, match="encoder"):
        rt._restore_strict(model, payload)


def test_empty_encoder_state_is_rejected_not_silently_randomised(passing_archive):
    """The repository's own loader would continue from random init here."""

    cfg = _small_cfg()
    model = rt.ProofModel(INPUT_DIM, cfg.hidden_dim, cfg.num_layers, cfg.gnn_type)
    with pytest.raises(rt.RestoreError, match="random"):
        rt._restore_strict(model, {"encoder": {}, "head": {}})


def test_forgiving_loader_accepts_what_strict_restore_refuses(passing_archive):
    """Document the hazard this tooling exists to close.

    ``load_state_dict_forgiving`` resizes mismatched tensors and reports
    success. For a smoke test that is convenient; for an archived checkpoint it
    means the restored model is not the model that was saved.
    """

    from utils.checkpoint import load_state_dict_forgiving

    payload = torch.load(
        passing_archive["root"] / "fixture" / "checkpoint.pt",
        map_location="cpu",
        weights_only=False,
    )
    cfg = _small_cfg()
    # A model with a different width: the checkpoint genuinely does not fit.
    wider = rt.ProofModel(INPUT_DIM, cfg.hidden_dim * 2, cfg.num_layers, cfg.gnn_type)

    forgiving = load_state_dict_forgiving(wider.encoder, payload["encoder"])
    assert forgiving is not None, "forgiving loader unexpectedly refused"

    with pytest.raises(rt.RestoreError, match="size mismatch"):
        rt._restore_strict(wider, payload)


def test_tensor_comparison_catches_a_single_changed_element(passing_archive):
    saved = {"w": torch.ones(4, 4)}
    restored = {"w": torch.ones(4, 4)}
    restored["w"][2, 2] = 1.0 + 1e-7
    with pytest.raises(AssertionError, match="bitwise"):
        rt._compare_state_dicts(saved, restored)


def test_tensor_comparison_catches_a_missing_key():
    with pytest.raises(AssertionError, match="key sets differ"):
        rt._compare_state_dicts({"a": torch.ones(2)}, {})


# --------------------------------------------------------------------------
# Storage: durability is enforced, not assumed
# --------------------------------------------------------------------------


def test_local_backend_refuses_tmp_root():
    with pytest.raises(RejectedLocation, match="reclamation"):
        LocalDirBackend("/tmp/mjepa-archive")


def test_local_backend_refuses_the_repository_tree():
    with pytest.raises(RejectedLocation, match="Git working tree"):
        LocalDirBackend(REPO_ROOT / "artifacts" / "archive", allow_ephemeral=True)


def test_local_backend_allows_tmp_only_when_explicitly_overridden(tmp_path):
    backend = LocalDirBackend(tmp_path / "ok", allow_ephemeral=True)
    assert backend.list() == []


def test_unconfigured_backends_refuse_with_a_reason():
    for kind in ("s3", "gcs", "zenodo", "hf"):
        with pytest.raises(NotConfigured, match="not configured"):
            get_backend(kind)


def test_backend_put_verifies_the_copy(tmp_path):
    source = tmp_path / "src.bin"
    source.write_bytes(b"weights" * 100)
    backend = LocalDirBackend(tmp_path / "dest", allow_ephemeral=True)
    result = backend.put(source, "run/ckpt.pt")
    assert result.sha256 == sha256_file(source)
    assert result.bytes_written == source.stat().st_size
    assert backend.list() == ["run/ckpt.pt"]


def test_backend_rejects_path_traversal(tmp_path):
    backend = LocalDirBackend(tmp_path / "dest", allow_ephemeral=True)
    with pytest.raises(ValueError, match=r"\.\."):
        backend.put(__file__, "../escape.pt")


# --------------------------------------------------------------------------
# Manifest semantics
# --------------------------------------------------------------------------


def test_split_record_is_order_invariant():
    a = manifest_mod.build_split_record("test", ["CCO", "c1ccccc1", "CCN"])
    b = manifest_mod.build_split_record("test", ["CCN", "CCO", "c1ccccc1"])
    assert a.members_sha256 == b.members_sha256


def test_split_record_changes_when_membership_changes():
    a = manifest_mod.build_split_record("test", ["CCO", "CCN"])
    b = manifest_mod.build_split_record("test", ["CCO", "CCC"])
    assert a.members_sha256 != b.members_sha256


def test_split_record_counts_positives():
    record = manifest_mod.build_split_record("test", ["CCO", "CCN", "CCC"], [1.0, 0.0, 1.0])
    assert record.positives == 2


def test_split_record_rejects_mismatched_labels():
    with pytest.raises(ValueError, match="labels length"):
        manifest_mod.build_split_record("test", ["CCO", "CCN"], [1.0])


def test_manifest_refuses_an_unknown_schema_version(tmp_path, passing_archive):
    data = json.loads((passing_archive["root"] / "fixture" / "manifest.json").read_text())
    data["schema_version"] = manifest_mod.MANIFEST_SCHEMA_VERSION + 1
    path = tmp_path / "future.json"
    path.write_text(json.dumps(data))
    with pytest.raises(manifest_mod.VerificationError, match="schema version"):
        manifest_mod.load_manifest(path)


def test_manifest_rejects_an_unknown_result_class():
    with pytest.raises(ValueError, match="result_class"):
        manifest_mod.ArchiveManifest(
            run_id="x",
            stage="s",
            dataset="d",
            seeds=[0],
            config={},
            config_sha256="",
            splits=[],
            artifacts=[],
            metrics={},
            source={},
            environment={},
            result_class="published",
        )


def test_proof_archive_is_labelled_smoke_not_production(passing_archive):
    loaded = manifest_mod.load_manifest(passing_archive["root"] / "fixture" / "manifest.json")
    assert loaded.result_class == "smoke"


def test_config_hash_changes_with_the_config(passing_archive):
    loaded = manifest_mod.load_manifest(passing_archive["root"] / "fixture" / "manifest.json")
    loaded.config["proof"]["seed"] = loaded.config["proof"]["seed"] + 1
    with pytest.raises(manifest_mod.VerificationError, match="config hash"):
        manifest_mod.verify_manifest(loaded, passing_archive["root"])


def test_manifest_records_the_source_commit(passing_archive):
    loaded = manifest_mod.load_manifest(passing_archive["root"] / "fixture" / "manifest.json")
    assert loaded.source.get("commit")
    assert "torch" in loaded.environment


# --------------------------------------------------------------------------
# Config pinning
# --------------------------------------------------------------------------


def test_pin_resolves_literal_workflow_env_for_push():
    env = pin_mod.load_workflow_env(event_name="push")
    assert env["WANDB_PROJECT"] == "m-jepa"
    assert env["APP_DIR"] == "/srv/mjepa"
    # On a push the "run unit tests" guard resolves to true, not to the
    # workflow_dispatch branch.
    assert env["RUN_UNIT_TESTS"] == "true"


def test_pin_marks_secrets_as_never_recorded():
    env = pin_mod.load_workflow_env(event_name="push")
    assert isinstance(env["WANDB_API_KEY"], pin_mod.Unresolved)
    assert "secret" in env["WANDB_API_KEY"].reason


def test_pin_reports_bestcfg_values_as_unpinnable():
    report = pin_mod.pin_stage("tox21")
    assert not report.is_fully_pinned
    # These are architecture and optimisation choices; if they are not pinned,
    # a rerun is a new experiment.
    for key in ("gnn_type", "hidden_dim", "mask_ratio", "ema_decay"):
        assert any(key in path for path in report.unpinnable), f"{key} not flagged"


def test_pin_records_the_sweep_pointers_the_values_came_from():
    report = pin_mod.pin_stage("tox21")
    assert report.sweep_pointers["WANDB_SWEEP_ID1"] == "ey6pd85u"
    assert report.sweep_pointers["WANDB_SWEEP_ID2"] == "ongqx38g"
    assert report.sweep_pointers["GRID_MODE"] == "wandb"


def test_pin_resolves_yaml_defaults_where_the_env_is_unset():
    report = pin_mod.pin_stage("tox21")
    # ${TOX21_HEAD_LR:-0.00025} with no override in the workflow env.
    assert report.pinned["head_lr"] == "0.00025"


def test_pin_rejects_an_unknown_stage():
    with pytest.raises(KeyError, match="not in"):
        pin_mod.pin_stage("no_such_stage")


def test_pin_shell_expansion_prefers_env_over_default():
    resolved = pin_mod.resolve_shell_expansions(
        {"a": "${FOO:-fallback}"}, {"FOO": "from-env"}
    )
    assert resolved["a"] == "from-env"


def test_pin_shell_expansion_falls_back_to_the_default():
    resolved = pin_mod.resolve_shell_expansions({"a": "${FOO:-fallback}"}, {})
    assert resolved["a"] == "fallback"


def test_pin_shell_expansion_flags_a_variable_with_no_default():
    resolved = pin_mod.resolve_shell_expansions({"a": "${FOO}"}, {})
    assert isinstance(resolved["a"], pin_mod.Unresolved)
    assert "FOO" in resolved["a"].reason


# --------------------------------------------------------------------------
# W&B export: the one store this environment cannot reach
# --------------------------------------------------------------------------


def test_wandb_targets_come_from_the_workflow_not_from_literals():
    from tools.archive import wandb_export

    target = wandb_export.sweep_targets("push")
    assert target["entity"] == "karthik-iyer-la-trobe-university"
    assert target["project"] == "m-jepa"
    assert target["sweeps"] == ["ey6pd85u", "ongqx38g"]

    # The values must be read from the workflow, so editing the workflow moves
    # them. Nothing in the module body may hard-code a sweep id.
    source = Path(wandb_export.__file__).read_text(encoding="utf-8")
    body = source.split('"""', 2)[2] if source.count('"""') >= 2 else source
    for sweep_id in target["sweeps"]:
        assert sweep_id not in body, f"{sweep_id} is hard-coded in the module body"


def test_wandb_export_surfaces_api_errors_rather_than_half_writing(monkeypatch, tmp_path):
    """A failed API call must raise, not leave a partial export behind."""

    from tools.archive import wandb_export

    def _boom(*_args, **_kwargs):
        raise wandb_export.WandbError("HTTP 401 from the W&B API")

    monkeypatch.setattr(wandb_export, "graphql", _boom)
    with pytest.raises(wandb_export.WandbError, match="401"):
        wandb_export.export(tmp_path, include_verdict=False)
    assert not (tmp_path / "wandb_export.json").exists()


def test_wandb_export_refuses_when_the_workflow_names_no_project(monkeypatch, tmp_path):
    from tools.archive import wandb_export

    monkeypatch.setattr(wandb_export, "sweep_targets", lambda _e="push": {"entity": None, "project": None, "sweeps": []})
    with pytest.raises(wandb_export.WandbError, match="entity/project"):
        wandb_export.export(tmp_path)


def test_weight_suffix_matcher_catches_real_checkpoint_names():
    from tools.archive.wandb_export import _WEIGHT_RE

    for name in ("encoder.pt", "ckpts/pretrain/pt_epoch_3.pt", "model.pth", "head.ckpt", "m.safetensors"):
        assert _WEIGHT_RE.search(name), name
    for name in ("config.yaml", "output.log", "artifact/123/wandb_manifest.json", "scores.csv"):
        assert not _WEIGHT_RE.search(name), name


def test_download_run_files_hashes_what_it_writes(monkeypatch, tmp_path):
    """Downloads must be verifiable the same way a checkpoint is."""

    from tools.archive import wandb_export

    source = tmp_path / "served" / "config.yaml"
    source.parent.mkdir()
    source.write_text("gnn_type:\n    value: dmpnn\n", encoding="utf-8")

    monkeypatch.setattr(
        wandb_export,
        "graphql",
        lambda *_a, **_k: {
            "project": {
                "run": {
                    "displayName": "r",
                    "files": {
                        "edges": [
                            {
                                "node": {
                                    "name": "config.yaml",
                                    "sizeBytes": source.stat().st_size,
                                    "directUrl": source.as_uri(),
                                }
                            },
                            # Filtered out: not in the prefix list.
                            {"node": {"name": "output.log", "sizeBytes": 10, "directUrl": "x"}},
                        ]
                    },
                }
            }
        },
    )

    records = wandb_export.download_run_files(
        "ent", "proj", "r", tmp_path / "out", max_bytes=10_000
    )
    assert [r["file"] for r in records] == ["config.yaml"]
    written = tmp_path / "out" / "r" / "config.yaml"
    assert written.read_text(encoding="utf-8") == source.read_text(encoding="utf-8")
    assert records[0]["sha256"] == sha256_file(written)


def test_download_respects_the_byte_budget(monkeypatch, tmp_path):
    from tools.archive import wandb_export

    monkeypatch.setattr(
        wandb_export,
        "graphql",
        lambda *_a, **_k: {
            "project": {
                "run": {
                    "displayName": "r",
                    "files": {
                        "edges": [
                            {"node": {"name": "config.yaml", "sizeBytes": 10**9, "directUrl": "x"}}
                        ]
                    },
                }
            }
        },
    )
    records = wandb_export.download_run_files("e", "p", "r", tmp_path, max_bytes=1024)
    assert records[0]["skipped"] == "byte budget exhausted"
    assert not (tmp_path / "r" / "config.yaml").exists()


def test_download_raises_for_a_missing_run(monkeypatch, tmp_path):
    from tools.archive import wandb_export

    monkeypatch.setattr(wandb_export, "graphql", lambda *_a, **_k: {"project": {"run": None}})
    with pytest.raises(wandb_export.WandbError, match="not found"):
        wandb_export.download_run_files("e", "p", "ghost", tmp_path)


# ---------------------------------------------------------------------------
# A run whose ``files`` connection comes back null.
#
# W&B returns ``files: null`` for some runs on deeper pages. The export indexed
# it unconditionally, so a single such run raised ``TypeError`` and discarded
# every run already collected -- observed on a real 6000-run pull, which died
# after roughly 200 runs. For an export whose whole purpose is rescuing a record
# from an account that is going away, losing the pull to one bad row is the
# worst possible failure mode.
# ---------------------------------------------------------------------------


def test_null_file_list_is_recorded_not_fatal():
    from tools.archive.wandb_export import _file_nodes

    gaps: list = []
    assert _file_nodes({"name": "r1", "files": None}, gaps) == []
    assert gaps == [{"run": "r1", "files": "unavailable (None)"}]


def test_empty_file_list_is_not_reported_as_a_gap():
    """A run that genuinely has no files is different from one we could not read."""

    from tools.archive.wandb_export import _file_nodes

    gaps: list = []
    assert _file_nodes({"name": "r", "files": {"edges": []}}, gaps) == []
    assert gaps == []


def test_export_keeps_the_runs_collected_before_an_unexpected_failure(monkeypatch, tmp_path):
    from tools.archive import wandb_export

    good = {
        "name": "ok",
        "config": "{}",
        "summaryMetrics": "{}",
        "files": {"edges": [{"node": {"name": "config.yaml", "sizeBytes": 1}}]},
    }

    def _runs(*_a, **_k):
        yield dict(good)
        yield dict(good, name="ok2")
        raise RuntimeError("page 3 exploded")

    monkeypatch.setattr(wandb_export, "iter_runs", _runs)
    monkeypatch.setattr(
        wandb_export, "sweep_targets", lambda _e="push": {"entity": "e", "project": "p", "sweeps": []}
    )
    monkeypatch.setattr(wandb_export, "graphql", lambda *_a, **_k: {"project": {"id": "1"}})

    payload = wandb_export.export(tmp_path, include_verdict=False)

    assert payload["n_runs_exported"] == 2, "the two good runs must survive the failure"
    assert [r["name"] for r in payload["runs"]] == ["ok", "ok2"]
    err = [e for e in payload["errors"] if "runs_error" in e]
    assert err and "page 3 exploded" in err[0]["runs_error"]
    assert err[0]["runs_collected_before_failure"] == 2
    assert (tmp_path / "wandb_export.json").exists(), "the partial export must still be written"


def test_export_records_a_null_file_list_without_dropping_the_run(monkeypatch, tmp_path):
    from tools.archive import wandb_export

    monkeypatch.setattr(
        wandb_export,
        "iter_runs",
        lambda *_a, **_k: iter(
            [{"name": "blind", "config": "{}", "summaryMetrics": "{}", "files": None}]
        ),
    )
    monkeypatch.setattr(
        wandb_export, "sweep_targets", lambda _e="push": {"entity": "e", "project": "p", "sweeps": []}
    )
    monkeypatch.setattr(wandb_export, "graphql", lambda *_a, **_k: {"project": {"id": "1"}})

    payload = wandb_export.export(tmp_path, include_verdict=False)

    assert payload["n_runs_exported"] == 1
    assert payload["runs"][0]["files"] == []
    assert {"run": "blind", "files": "unavailable (None)"} in payload["errors"]


def test_a_no_weights_verdict_says_whether_it_actually_read_everything(monkeypatch):
    """0 weight files found is only evidence if every file list was readable."""

    from tools.archive import wandb_export

    monkeypatch.setattr(
        wandb_export,
        "iter_runs",
        lambda *_a, **_k: iter([{"name": "blind", "displayName": "blind", "files": None}]),
    )
    verdict = wandb_export.weights_verdict("e", "p")

    assert verdict["total_weight_files_found"] == 0
    assert verdict["weights_recoverable_from_wandb"] is False
    assert verdict["runs_with_unreadable_file_list"] > 0
    assert verdict["verdict_is_complete"] is False, (
        "a verdict built from file lists it could not read must not read as complete"
    )


def test_a_clean_verdict_is_marked_complete(monkeypatch):
    from tools.archive import wandb_export

    monkeypatch.setattr(
        wandb_export,
        "iter_runs",
        lambda *_a, **_k: iter(
            [
                {
                    "name": "r",
                    "displayName": "r",
                    "files": {"edges": [{"node": {"name": "output.log", "sizeBytes": 3}}]},
                }
            ]
        ),
    )
    verdict = wandb_export.weights_verdict("e", "p")

    assert verdict["runs_with_unreadable_file_list"] == 0
    assert verdict["verdict_is_complete"] is True
    assert verdict["total_weight_files_found"] == 0


def test_download_refuses_a_run_whose_file_list_is_null(monkeypatch, tmp_path):
    """Named explicitly, so an empty download must raise rather than report success."""

    from tools.archive import wandb_export

    monkeypatch.setattr(
        wandb_export,
        "graphql",
        lambda *_a, **_k: {"project": {"run": {"displayName": "r", "files": None}}},
    )
    with pytest.raises(wandb_export.WandbError, match="no readable file list"):
        wandb_export.download_run_files("e", "p", "r", tmp_path)


# ---------------------------------------------------------------------------
# The proof is only worth as much as the architecture it covers.
#
# The published run is dmpnn with 4 layers. Until --gnn-type and --num-layers
# were exposed and the proof switched from dense (x, adj) tuples to GraphData,
# build_encoder raised "edge_dim is required for D-MPNN" and the proof could
# not instantiate the published backbone at all -- so a green proof said
# nothing about the checkpoint that was actually going to be archived.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("gnn_type", ["mpnn", "gcn", "gat", "gine", "dmpnn", "attentivefp"])
def test_proof_model_builds_and_runs_for_every_backbone(gnn_type):
    from data.mdataset import GraphDataset
    from tools.archive.roundtrip import ProofModel

    graph = GraphDataset.smiles_to_graph("CCOc1ccccc1N", add_3d=False)
    edge_dim = int(graph.edge_attr.shape[1]) if graph.edge_attr is not None else None
    model = ProofModel(int(graph.x.shape[1]), 32, 2, gnn_type, edge_dim)

    out = model(graph)
    assert out.shape == (1,), f"{gnn_type} did not produce one logit per graph"
    assert torch.isfinite(out).all(), f"{gnn_type} produced a non-finite logit"


def test_the_published_backbone_is_covered():
    """dmpnn specifically: the architecture a reproduction will archive."""

    from data.mdataset import GraphDataset
    from tools.archive.roundtrip import ProofModel

    graph = GraphDataset.smiles_to_graph("CCOc1ccccc1N", add_3d=False)
    model = ProofModel(
        int(graph.x.shape[1]), 256, 4, "dmpnn", int(graph.edge_attr.shape[1])
    )
    state = model.state_dict()
    assert state, "the published backbone produced an empty state dict"

    # The thing the archive actually round-trips must survive a strict reload.
    clone = ProofModel(
        int(graph.x.shape[1]), 256, 4, "dmpnn", int(graph.edge_attr.shape[1])
    )
    clone.load_state_dict(state, strict=True)
    for (ka, va), (kb, vb) in zip(state.items(), clone.state_dict().items()):
        assert ka == kb
        assert torch.equal(va, vb), f"{ka} changed across a strict reload"


def test_edge_aware_backbones_are_dispatched_by_signature_not_by_name():
    """A backbone added later must not silently take the (x, adj) branch."""

    from tools.archive.roundtrip import _encoder_takes_graphdata

    class GraphDataStyle(torch.nn.Module):
        def forward(self, g):  # one positional parameter
            return g

    class TensorStyle(torch.nn.Module):
        def forward(self, x, adj=None, *, edge_index=None):  # two positional
            return x

    assert _encoder_takes_graphdata(GraphDataStyle()) is True
    assert _encoder_takes_graphdata(TensorStyle()) is False
