"""Tests for the bitwise-stability checker.

These test the *checker*, deliberately -- they do not assert that any encoder is
deterministic. Asserting that would make CI fail intermittently on exactly the
behaviour the checker exists to report, which is the opposite of useful. See
``docs/hot_path_optimisation.md`` for the incident behind it.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from utils.determinism import bitwise_stability  # noqa: E402


def test_a_deterministic_function_is_reported_stable():
    x = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    report = bitwise_stability(lambda: x * 2.0, repeats=6)

    assert report.stable
    assert report.worst_rel == 0.0
    assert report.first_differing_repeat is None
    assert report.warmup_signature is False
    assert "stable over 6 repeats" in str(report)


def test_a_drifting_function_is_caught_with_its_magnitude():
    """A function whose output changes must be reported, not averaged away."""
    state = {"n": 0}
    base = torch.ones(4)

    def drifting():
        state["n"] += 1
        # One ulp-ish perturbation, the scale the real incident showed.
        return base + (5e-06 if state["n"] > 1 else 0.0)

    report = bitwise_stability(drifting, repeats=5)

    assert not report.stable
    assert report.first_differing_repeat == 1
    # float32 cannot hold 1.0 + 5e-06 exactly; the realised delta is 0.14% out.
    assert report.worst_rel == pytest.approx(5e-06, rel=1e-2)
    assert "NOT bitwise stable" in str(report)


def test_a_first_call_difference_is_flagged_as_a_warmup_not_a_race():
    """Call 0 odd, the rest agreeing, is the signature of one-time setup."""
    state = {"n": 0}

    def warm_up_effect():
        state["n"] += 1
        return torch.ones(4) * (1.0 if state["n"] == 1 else 1.0 + 1e-05)

    report = bitwise_stability(warm_up_effect, repeats=6)

    assert not report.stable
    assert report.warmup_signature is True
    assert "warm-up" in str(report)


def test_disagreement_among_later_calls_is_not_called_a_warmup():
    state = {"n": 0}

    def racy():
        state["n"] += 1
        return torch.ones(4) * (1.0 + state["n"] * 1e-06)

    report = bitwise_stability(racy, repeats=6)

    assert not report.stable
    assert report.warmup_signature is False
    assert "race" in str(report)


def test_disagreement_only_among_later_calls_is_still_caught():
    """Call 0 may match call 1 while a later call drifts; that must not pass."""
    state = {"n": 0}

    def late_drift():
        state["n"] += 1
        return torch.ones(4) * (1.0 if state["n"] <= 2 else 1.0 + 1e-05)

    report = bitwise_stability(late_drift, repeats=6)

    assert not report.stable
    assert report.worst_rel == pytest.approx(1e-05, rel=1e-2)


def test_worst_rel_covers_spread_between_later_calls():
    """Call 0 can sit between two that straddle it, so the widest gap is theirs.

    Comparing only against call 0 would under-report the magnitude by half.
    """
    state = {"n": 0}

    def straddling():
        state["n"] += 1
        return torch.ones(4) * (1.0, 1.0 - 1e-05, 1.0 + 1e-05)[min(state["n"] - 1, 2)]

    report = bitwise_stability(straddling, repeats=3)

    assert not report.stable
    # 2e-05 between calls 1 and 2, not the 1e-05 either shows against call 0.
    assert report.worst_rel == pytest.approx(2e-05, rel=1e-2)


def test_repeats_below_two_is_rejected():
    with pytest.raises(ValueError, match="at least 2"):
        bitwise_stability(lambda: torch.ones(2), repeats=1)


def test_a_non_tensor_return_is_rejected():
    with pytest.raises(TypeError, match="must return a tensor"):
        bitwise_stability(lambda: 3.0, repeats=2)


def test_it_works_on_a_real_encoder_call():
    """Smoke test against the actual hot path, asserting only that it runs."""
    from models.encoder import GNNEncoder

    torch.manual_seed(0)
    enc = GNNEncoder(input_dim=4, hidden_dim=8, num_layers=2, gnn_type="gat").eval()
    x = torch.randn(20, 4)
    edge_index = torch.randint(0, 20, (2, 60))

    with torch.no_grad():
        report = bitwise_stability(
            lambda: enc(x, edge_index=edge_index), repeats=4
        )

    # No assertion on `stable`: see the module docstring.
    assert report.repeats == 4
    assert report.worst_rel >= 0.0
