"""Reduced-budget IG results must stay distinguishable from the published ones.

The IG coherence work under ``reports/`` is a reduced-budget ablation: one of
its directories says so itself, and the other two held single-cell snapshots
that the balanced 12-cell grid superseded. Unlabelled, those snapshots are how a
figure or a response letter ends up quoting a superseded number as if it were
the published ESOL/Tox21 result.

These tests require each IG directory to carry a provenance note that says
plainly it is not the published protocol, and that the note's numbers match the
artifacts beside it.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
REPORTS = REPO_ROOT / "reports"

# Each IG directory and the file that carries its disclaimer.
IG_DIRS = {
    "ig_ablation": "PROVENANCE.md",
    "ig_hybrid_nrar": "PROVENANCE.md",
    "ig_grid_data": "README.md",
}

# Phrases that mark a directory as not-the-published-protocol. A note must
# carry at least one; the wording may change, the disclaimer may not vanish.
DISCLAIMERS = (
    "not the published",
    "reduced-budget",
    "reduced budget",
    "directional evidence, not production",
)


@pytest.mark.parametrize("directory,note_name", sorted(IG_DIRS.items()))
def test_every_ig_directory_carries_a_provenance_note(directory: str, note_name: str):
    note = REPORTS / directory / note_name
    assert note.is_file(), f"reports/{directory} has no {note_name}"
    text = note.read_text(encoding="utf-8").lower()
    assert any(phrase in text for phrase in DISCLAIMERS), (
        f"reports/{directory}/{note_name} does not say it is not the published "
        f"protocol; expected one of {DISCLAIMERS}"
    )


@pytest.mark.parametrize("directory", ["ig_ablation", "ig_hybrid_nrar"])
def test_the_note_cites_the_split_sizes_its_artifacts_record(directory: str):
    """A note whose numbers drift from the artifacts is worse than none."""

    summary = json.loads(
        (REPORTS / directory / "jepa_result_summary.json").read_text(encoding="utf-8")
    )
    splits = summary["split_summary"]
    note = (REPORTS / directory / "PROVENANCE.md").read_text(encoding="utf-8")
    for name in ("train", "val", "test"):
        size = splits[name]["size"]
        assert str(size) in note, (
            f"reports/{directory}/PROVENANCE.md does not mention the {name} split "
            f"size {size} recorded in jepa_result_summary.json"
        )
    assert str(splits["test"]["positives"]) in note


@pytest.mark.parametrize("directory", ["ig_ablation", "ig_hybrid_nrar"])
def test_the_note_quotes_the_recorded_metrics_exactly(directory: str):
    """Rounded metrics in a note invite quoting the rounded value."""

    note = (REPORTS / directory / "PROVENANCE.md").read_text(encoding="utf-8")
    for arm in ("jepa", "contrastive"):
        summary = json.loads(
            (REPORTS / directory / f"{arm}_result_summary.json").read_text(encoding="utf-8")
        )
        metrics = summary["evaluations"][0]["metrics"]
        for key in ("roc_auc", "pr_auc"):
            assert repr(metrics[key]) in note, (
                f"reports/{directory}/PROVENANCE.md does not carry the exact "
                f"{arm} {key} ({metrics[key]!r}) from {arm}_result_summary.json"
            )


def test_the_grid_is_named_as_the_result_to_cite():
    """Each superseded cell must point at what replaced it."""

    for directory in ("ig_ablation", "ig_hybrid_nrar"):
        note = (REPORTS / directory / "PROVENANCE.md").read_text(encoding="utf-8")
        assert "ig_grid_data" in note, (
            f"reports/{directory}/PROVENANCE.md does not point at the balanced grid"
        )


def test_manifest_offers_a_distinct_result_class_for_these():
    from tools.archive.manifest import ArchiveManifest

    assert "reduced_budget_ablation" in ArchiveManifest.VALID_RESULT_CLASSES
    assert "production" in ArchiveManifest.VALID_RESULT_CLASSES
