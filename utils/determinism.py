"""Check whether a computation is bitwise reproducible across repeated calls.

This exists because of a concrete incident, documented in
``docs/hot_path_optimisation.md``: the ``gat`` encoder branch was observed
producing results that differed between repeated calls on identical inputs, at
~5e-06 relative, on roughly one in ten trials, at four CPU threads. It was never
reproduced on a second host and so was never explained or fixed. The point of
this module is that the next occurrence should be *detected* rather than
discovered later, which matters most for an evaluation whose purpose is to match
previously published numbers.

Usage, before trusting an evaluation's numbers::

    from utils.determinism import bitwise_stability

    report = bitwise_stability(lambda: encode_and_pool(batch), repeats=8)
    if not report.stable:
        logger.warning("Evaluation is not bitwise reproducible: %s", report)

Nothing here enforces determinism; it only measures it. ``torch.set_num_threads(1)``
is the blunt instrument that made the observed case exactly reproducible.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional

import torch


@dataclass
class StabilityReport:
    """Outcome of :func:`bitwise_stability`.

    Attributes:
        repeats: How many calls were made.
        stable: True when every call returned a bitwise identical tensor.
        worst_rel: Largest relative difference seen, scaled by the magnitude of
            the first result. Zero when stable.
        first_differing_repeat: Index of the earliest call that differed from
            call 0, or ``None`` when stable.
        warmup_signature: True when call 0 differs from the others but the
            others all agree with each other. That pattern points at one-time
            setup -- lazy kernel selection, a first-touch allocation -- rather
            than a race between threads, and means a single warm-up call before
            measuring would hide it. False means later calls disagree among
            themselves too, which is the signature of a genuine race.
    """

    repeats: int
    stable: bool
    worst_rel: float
    first_differing_repeat: Optional[int]
    warmup_signature: bool

    def __str__(self) -> str:  # pragma: no cover - formatting only
        if self.stable:
            return f"stable over {self.repeats} repeats"
        kind = "warm-up" if self.warmup_signature else "race"
        return (
            f"NOT bitwise stable over {self.repeats} repeats: "
            f"worst {self.worst_rel:.3e} relative, first differed at repeat "
            f"{self.first_differing_repeat}, pattern looks like a {kind}"
        )


def bitwise_stability(
    fn: Callable[[], torch.Tensor],
    repeats: int = 8,
) -> StabilityReport:
    """Call ``fn`` ``repeats`` times and report whether the output ever changes.

    ``fn`` must take no arguments, be free of randomness (put modules in
    ``eval()`` first -- a module with dropout active will differ between calls
    for reasons that have nothing to do with determinism) and return a tensor.

    Args:
        fn: The computation to repeat.
        repeats: Number of calls; at least 2.

    Returns:
        A :class:`StabilityReport`.

    Raises:
        ValueError: If ``repeats`` is less than 2.
    """

    if repeats < 2:
        raise ValueError(f"repeats must be at least 2, got {repeats}")

    outs: List[torch.Tensor] = []
    for _ in range(repeats):
        out = fn()
        if not torch.is_tensor(out):
            raise TypeError(
                f"fn must return a tensor, got {type(out).__name__}"
            )
        outs.append(out.detach().clone())

    scale = max(float(outs[0].abs().max()), 1e-12)

    def rel(a: torch.Tensor, b: torch.Tensor) -> float:
        return float((a - b).abs().max()) / scale

    first_differing = next(
        (i for i, o in enumerate(outs[1:], start=1) if not torch.equal(outs[0], o)),
        None,
    )
    worst = max((rel(outs[0], o) for o in outs[1:]), default=0.0)

    # Do the calls after the first agree among themselves? If they do and only
    # call 0 is the odd one out, this is setup, not a race.
    rest_agree = all(torch.equal(outs[1], o) for o in outs[2:])

    # Spread among the later calls can exceed every comparison against call 0 --
    # call 0 may sit between two that straddle it -- so it widens `worst`. It
    # cannot change `stable`: if every later call equals call 0 they equal each
    # other, so `first_differing is None` already implies they all agree.
    worst = max(worst, max((rel(outs[1], o) for o in outs[2:]), default=0.0))

    stable = first_differing is None
    return StabilityReport(
        repeats=repeats,
        stable=stable,
        worst_rel=0.0 if stable else worst,
        first_differing_repeat=first_differing,
        warmup_signature=(not stable) and first_differing == 1 and rest_agree,
    )
