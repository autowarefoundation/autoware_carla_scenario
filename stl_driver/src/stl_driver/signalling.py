# SPDX-License-Identifier: Apache-2.0
"""The turn indicators, decided by STL like everything else the policy does.

When to signal is written as formulas in :func:`stl_driver.rules.build_signalling_rules`,
next to the driving rules; this module builds the signal those formulas read
and picks the indicator that satisfies them best. Change *when* the car
signals there, not here.

Why a signal of its own
-----------------------
The driving rules read the plan, sampled in time over a four-second horizon.
A turn has to be signalled before that horizon sees it -- the law asks for the
signal 30 m before the turn, and at 30 km/h four seconds cover 33 m, not the
turn's sweep as well. So the signalling rules read the *route ahead*, which
the runtime already publishes, sampled every metre from the ego
(`Signalling.sample_m`): their temporal operators count metres, and
``◇[0, 45]`` reads "somewhere in the next 45 m of route".

The columns (`SCol`) are slacks like the driving signal's:

``LEFT_SWING`` / ``RIGHT_SWING``
    How far the route's heading at that point has swung from the ego's own,
    to the left / to the right, in degrees. Measured from where the vehicle
    points, so one part way round a corner sees only what is left of it.
``INDICATE_LEFT`` / ``INDICATE_RIGHT``
    ``+gate`` when the candidate shows that indicator, ``-gate`` when not --
    constant along the route. These are the decision.
``LIT_LEFT`` / ``LIT_RIGHT``
    The same for what the policy showed last step, so a rule can keep an
    indicator lit round the corner rather than let it go out at the threshold
    that lit it.

How one is picked
-----------------
Each of ``DISABLE``, ``ENABLE_LEFT`` and ``ENABLE_RIGHT`` is evaluated against
the rules, and the one with the greatest robustness -- the minimum over the
rules -- is shown; a tie keeps what is lit. Three candidates, so an exhaustive
look is cheaper than any search.

The answer is a change, not a state: the runtime holds the indicators as last
set (`DriveResult.turn_indicator`), so the policy sends ``ENABLE_LEFT`` /
``ENABLE_RIGHT`` / ``DISABLE`` when its choice changes and ``NO_COMMAND``
otherwise -- leaving alone indicators a scenario set on the ego itself.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum

import numpy as np
import torch
from carla_driver_interface.driver import TurnIndicator

from stl_driver.stl_backend import Predicate

__all__ = [
    "CANDIDATES",
    "N_SIGNALLING_COLUMNS",
    "SCol",
    "Signalling",
    "choose_indicator",
    "indicator_command",
    "signalling_column",
    "signalling_signal",
    "swing_ahead_deg",
]


@dataclass(frozen=True)
class Signalling:
    """The constants the signalling rules are written with."""

    #: How far along the route, from the ego, a turn is looked for, m. The
    #: 30 m the law asks for, plus about half a junction turn's arc: the
    #: heading has swung `on_deg` roughly halfway round a right-angle turn.
    lookahead_m: float = 45.0
    #: Spacing of the route-ahead signal, m: one sample per this many metres.
    sample_m: float = 1.0
    #: A swing ahead of at least this much is a turn to signal, degrees.
    on_deg: float = 40.0
    #: A lit indicator stays lit while at least this much swing is left
    #: ahead, degrees; below it the turn is done.
    off_deg: float = 12.0
    #: Magnitude of the indicator columns, degrees: large enough that a gate
    #: decides an implication outright rather than trading against a swing.
    gate_deg: float = 90.0

    def __post_init__(self) -> None:
        for name in ("lookahead_m", "sample_m", "gate_deg"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be positive, got {value}")
        if not 0.0 < self.off_deg < self.on_deg < 180.0:
            raise ValueError(
                f"need 0 < off_deg < on_deg < 180, got off_deg={self.off_deg}, on_deg={self.on_deg}"
            )

    @property
    def n_samples(self) -> int:
        """Samples in the route-ahead signal: the ego's point and the lookahead."""
        return int(round(self.lookahead_m / self.sample_m)) + 1

    @property
    def last(self) -> int:
        """Index of the last sample, for a window over the whole lookahead."""
        return self.n_samples - 1


class SCol(IntEnum):
    """Column index of each quantity in the signalling signal."""

    LEFT_SWING = 0
    RIGHT_SWING = 1
    INDICATE_LEFT = 2
    INDICATE_RIGHT = 3
    LIT_LEFT = 4
    LIT_RIGHT = 5


N_SIGNALLING_COLUMNS = len(SCol)

#: What the policy may show, in the order a tie is broken after "keep what is lit".
CANDIDATES = (TurnIndicator.DISABLE, TurnIndicator.ENABLE_LEFT, TurnIndicator.ENABLE_RIGHT)


def signalling_column(name: str, index: SCol) -> Predicate:
    """A predicate that reads one column out of the signalling signal."""
    position = int(index)

    def read(signal: torch.Tensor, position: int = position) -> torch.Tensor:
        return signal[..., position]

    return Predicate(name, read)


def swing_ahead_deg(route_in_rig: np.ndarray, signalling: Signalling) -> np.ndarray:
    """The route's heading at each sample ahead, less the ego's, degrees.

    ``(Signalling.n_samples,)``, positive to the left (the rig frame's y
    axis), from the route point nearest the ego. Past the route's end the
    last heading is held: a route that ends is not one that turns.
    """
    out = np.zeros(signalling.n_samples, dtype=np.float64)
    xy = np.asarray(route_in_rig, dtype=np.float64)[:, :2]
    if len(xy) < 2:
        return out
    nearest = int(np.argmin(np.einsum("ij,ij->i", xy, xy)))
    segment = np.diff(xy[nearest:], axis=0)
    length = np.hypot(segment[:, 0], segment[:, 1])
    keep = length > 1e-6
    segment, length = segment[keep], length[keep]
    if len(segment) == 0:
        return out
    # Each segment's heading, unwrapped along the route and referred to the
    # rig's x axis, which is where the vehicle points.
    heading = np.unwrap(np.arctan2(segment[:, 1], segment[:, 0]))
    heading = heading - heading[0] + math.atan2(segment[0, 1], segment[0, 0])
    starts = np.cumsum(length) - length
    stations = np.arange(signalling.n_samples) * signalling.sample_m
    index = np.clip(np.searchsorted(starts, stations, side="right") - 1, 0, len(heading) - 1)
    return np.degrees(heading[index])


def signalling_signal(
    swing_deg: np.ndarray,
    candidate: TurnIndicator,
    lit: TurnIndicator,
    signalling: Signalling,
) -> torch.Tensor:
    """The ``[n_samples, N_SIGNALLING_COLUMNS]`` signal for one candidate."""
    gate = signalling.gate_deg
    swing = torch.as_tensor(swing_deg, dtype=torch.float32)
    signal = torch.empty((len(swing), N_SIGNALLING_COLUMNS), dtype=torch.float32)

    def flag(on: bool) -> float:
        return gate if on else -gate

    signal[:, SCol.LEFT_SWING] = swing
    signal[:, SCol.RIGHT_SWING] = -swing
    signal[:, SCol.INDICATE_LEFT] = flag(candidate == TurnIndicator.ENABLE_LEFT)
    signal[:, SCol.INDICATE_RIGHT] = flag(candidate == TurnIndicator.ENABLE_RIGHT)
    signal[:, SCol.LIT_LEFT] = flag(lit == TurnIndicator.ENABLE_LEFT)
    signal[:, SCol.LIT_RIGHT] = flag(lit == TurnIndicator.ENABLE_RIGHT)
    return signal


def choose_indicator(
    rules: object,
    route_in_rig: np.ndarray,
    lit: TurnIndicator,
    signalling: Signalling,
) -> tuple[TurnIndicator, dict[TurnIndicator, float]]:
    """The candidate the signalling rules are most robustly satisfied by.

    ``rules`` is a :class:`~stl_driver.ruleset.RuleSet` (typed loosely to keep
    this module free of the ruleset's torch device handling). Returns the
    choice and every candidate's robustness, for reporting.
    """
    swing = swing_ahead_deg(route_in_rig, signalling)
    scores: dict[TurnIndicator, float] = {}
    for candidate in CANDIDATES:
        signal = signalling_signal(swing, candidate, lit, signalling)
        scores[candidate] = float(rules.spec_robustness(signal))  # type: ignore[attr-defined]
    best = max(scores.values())
    if lit in scores and scores[lit] >= best:
        return lit, scores
    return next(c for c in CANDIDATES if scores[c] >= best), scores


def indicator_command(wanted: TurnIndicator, lit: TurnIndicator) -> TurnIndicator:
    """What to send for ``wanted`` when ``lit`` is showing: the change, or
    ``NO_COMMAND`` when there is none."""
    return TurnIndicator.NO_COMMAND if wanted == lit else wanted
