"""Tests for the calibrator half of the archive round-trip proof.

Encoder and head are not the last thing between a molecule and a published
number: the pipeline fits a calibrator on the validation split and applies it
to the test logits. An archive that restores both weight tensors perfectly can
still report different probabilities, so the proof has to cover the calibrator
too -- and these tests have to show that it would fail if it did not.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from tools.archive.roundtrip import (
    RESTORABLE_CALIBRATION_METHODS,
    RestoreError,
    apply_calibrator,
    fit_calibrator,
    _hash_floats,
)


@pytest.fixture
def separable():
    """Logits that carry real signal, so a fitted calibrator is not the identity."""

    rng = np.random.default_rng(0)
    targets = np.concatenate([np.zeros(60), np.ones(40)])
    logits = np.concatenate([rng.normal(-1.0, 1.0, 60), rng.normal(1.5, 1.0, 40)])
    return logits, targets


# --------------------------------------------------------------------------
# fit_calibrator
# --------------------------------------------------------------------------


def test_temperature_fit_returns_only_serialisable_state(separable):
    state = fit_calibrator("temperature", *separable)
    assert state["status"] == "fitted"
    assert state["type"] == "temperature"
    assert isinstance(state["temperature"], float)
    assert state["temperature"] > 0
    # Must survive a JSON round trip unchanged -- that is how it is archived.
    assert json.loads(json.dumps(state)) == state


def test_platt_fit_returns_only_serialisable_state(separable):
    state = fit_calibrator("platt", *separable)
    assert state["type"] == "platt"
    assert isinstance(state["coef"], list)
    assert isinstance(state["intercept"], float)
    assert json.loads(json.dumps(state)) == state


def test_isotonic_is_refused_with_the_reason(separable):
    """isotonic fits a step function the pipeline never persists.

    Accepting it would mean the proof passes for a configuration whose
    calibrator genuinely cannot be restored from the archive.
    """

    with pytest.raises(RestoreError) as exc:
        fit_calibrator("isotonic", *separable)
    message = str(exc.value)
    assert "isotonic" in message
    assert "cannot be archived" in message
    assert "IsotonicRegression" in message


def test_an_unknown_method_is_refused(separable):
    with pytest.raises(RestoreError, match="unsupported calibration_method"):
        fit_calibrator("sigmoid-ish", *separable)


def test_isotonic_is_not_in_the_restorable_set():
    assert "isotonic" not in RESTORABLE_CALIBRATION_METHODS


def test_a_single_class_split_is_refused_rather_than_fitted():
    """Fitting on one class yields a meaningless calibrator; the pipeline
    records 'insufficient_variance' for this, and the proof must not pretend
    it succeeded."""

    logits = np.linspace(-2, 2, 30)
    with pytest.raises(RestoreError, match="single class"):
        fit_calibrator("temperature", logits, np.zeros(30))
    with pytest.raises(RestoreError, match="single class"):
        fit_calibrator("temperature", logits, np.ones(30))


def test_an_empty_split_is_refused(separable):
    with pytest.raises(RestoreError, match="empty"):
        fit_calibrator("temperature", np.array([]), np.array([]))


def test_non_finite_rows_are_dropped_before_fitting(separable):
    logits, targets = separable
    padded_logits = np.concatenate([logits, [np.nan, np.inf]])
    padded_targets = np.concatenate([targets, [1.0, 0.0]])
    state = fit_calibrator("temperature", padded_logits, padded_targets)
    assert state["n_samples"] == len(targets)


# --------------------------------------------------------------------------
# apply_calibrator
# --------------------------------------------------------------------------


def test_apply_temperature_matches_the_closed_form():
    state = {"type": "temperature", "temperature": 2.0}
    logits = np.array([-1.0, 0.0, 1.0])
    expected = 1.0 / (1.0 + np.exp(-logits / 2.0))
    assert np.allclose(apply_calibrator(state, logits), expected, rtol=0, atol=0)


def test_apply_platt_matches_the_closed_form():
    state = {"type": "platt", "coef": [1.5], "intercept": -0.25}
    logits = np.array([-1.0, 0.0, 1.0])
    expected = 1.0 / (1.0 + np.exp(-(1.5 * logits - 0.25)))
    assert np.allclose(apply_calibrator(state, logits), expected, rtol=0, atol=0)


def test_apply_is_deterministic_across_calls(separable):
    """The whole proof rests on this: the same state and logits must give
    byte-identical probabilities in a different process."""

    logits, targets = separable
    state = fit_calibrator("temperature", logits, targets)
    first = apply_calibrator(state, logits)
    second = apply_calibrator(json.loads(json.dumps(state)), logits)
    assert _hash_floats(first.tolist()) == _hash_floats(second.tolist())


def test_apply_rejects_an_unknown_type():
    with pytest.raises(RestoreError, match="cannot apply calibrator"):
        apply_calibrator({"type": "isotonic"}, np.array([0.0]))


def test_apply_rejects_a_non_positive_temperature():
    """A zero or negative temperature would divide by zero or invert the
    ranking; it must not be applied silently."""

    with pytest.raises(RestoreError, match="non-positive temperature"):
        apply_calibrator({"type": "temperature", "temperature": 0.0}, np.array([1.0]))


# --------------------------------------------------------------------------
# The properties the proof's checks depend on
# --------------------------------------------------------------------------


def test_a_fitted_calibrator_actually_moves_the_probabilities(separable):
    """`calibrator_is_not_a_no_op` would be unfalsifiable if fitting always
    returned temperature 1.0."""

    logits, targets = separable
    state = fit_calibrator("temperature", logits, targets)
    uncalibrated = 1.0 / (1.0 + np.exp(-logits))
    calibrated = apply_calibrator(state, logits)
    assert float(np.max(np.abs(calibrated - uncalibrated))) > 1e-9


def test_a_corrupted_temperature_changes_the_probability_hash(separable):
    """What the proof relies on to detect a calibrator that did not survive."""

    logits, targets = separable
    state = fit_calibrator("temperature", logits, targets)
    good = _hash_floats(apply_calibrator(state, logits).tolist())

    tampered = dict(state)
    tampered["temperature"] = state["temperature"] * 1.01
    bad = _hash_floats(apply_calibrator(tampered, logits).tolist())
    assert good != bad


def test_hash_floats_distinguishes_a_single_changed_value():
    base = [0.1, 0.2, 0.3]
    assert _hash_floats(base) == _hash_floats(list(base))
    assert _hash_floats(base) != _hash_floats([0.1, 0.2, 0.3000000001])


def test_hash_floats_is_order_sensitive():
    """Two models producing the same multiset of probabilities in a different
    order are not the same model."""

    assert _hash_floats([0.1, 0.9]) != _hash_floats([0.9, 0.1])


# --------------------------------------------------------------------------
# End-to-end: the proof's own behaviour when a calibrator cannot be fitted
#
# Tox21 assays are heavily imbalanced, so a reduced molecule budget routinely
# produces a single-class validation split. The proof must refuse by default
# and record an explicit gap when told to continue -- never pass silently.
# --------------------------------------------------------------------------

import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _run_cli(tmp_path, *extra):
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "tools.archive.roundtrip",
            "--archive-root",
            str(tmp_path / "archive"),
            "--allow-ephemeral-root",
            "--max-molecules",
            "120",
            "--epochs",
            "1",
            "--hidden-dim",
            "16",
            *extra,
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        env={"PYTHONPATH": str(REPO_ROOT), "PATH": os.environ.get("PATH", "")},
        timeout=900,
    )


@pytest.mark.slow
def test_proof_refuses_a_budget_that_cannot_fit_a_calibrator(tmp_path):
    proc = _run_cli(tmp_path)
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert "PROOF FAILED" in proc.stdout
    assert "single class" in proc.stdout


@pytest.mark.slow
def test_allow_uncalibrated_passes_but_records_the_gap(tmp_path):
    proc = _run_cli(tmp_path, "--allow-uncalibrated", "--report", str(tmp_path / "r.json"))
    assert proc.returncode == 0, proc.stdout + proc.stderr
    # The headline must not read as an unqualified pass.
    assert "PROOF PASSED WITH GAPS" in proc.stdout
    assert "NOT PROVEN" in proc.stdout

    report = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    gaps = [c for c in report["checks"] if c.get("skipped")]
    assert len(gaps) == 1
    assert gaps[0]["check"] == "calibrator_restore_proven"
    assert gaps[0]["passed"] is False
    # And the weight checks must still have run for real.
    names = {c["check"] for c in report["checks"] if not c.get("skipped")}
    assert "encoder_tensors_bitwise_equal" in names
    assert "logits_identical" in names
