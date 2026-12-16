# SPDX-License-Identifier: Apache-2.0
"""Passing a stopped vehicle, decided by STL like the rest of the policy.

The driving rules keep the ego in a corridor round its route
(`lane_keeping`), so a vehicle stopped in that corridor -- parked half on the
kerb, broken down -- is something the ego queues behind for ever: every rule
holds while it waits, and `makes_progress` excuses it, because it is
obstructed. A driver goes round it. This module is what lets the policy do
the same: when the passing rules say so, the route is shifted sideways round
the vehicle, as it is when the runtime asks for a lateral offset, and the
driving rules plan on the shifted route. They still guard the manoeuvre:
`collision_free` keeps clear of oncoming traffic in the lane the shift moves
into, and the shift is kept on the road when the policy has the map
(`stl_driver.road`).

When to pass is written as formulas in
:func:`stl_driver.rules.build_passing_rules`; change it there.

The signal
----------
The passing rules read the ego's recent past, sampled every
`Passing.sample_s` from now backwards: index 0 is now, index ``k`` is ``k``
samples ago, so ``□[0, W]`` reads "for the last ``W`` samples". The columns
(`PCol`) are gates, ``+gate`` when the thing holds and ``-gate`` when not:

``BLOCKED``
    A stopped vehicle is in our corridor ahead, within `Passing.reach_m`, or
    still alongside.
``PARKED``
    That vehicle is parked, which is three things (`is_parked`): it sits off
    the centre of the lane, towards an edge -- a vehicle stopped in the
    middle of the lane is traffic, and the queue it heads is not the ego's
    to jump; it lies along the lane, within `Passing.aligned_deg` -- one
    stopped across our path, in a junction, is waiting to go, not parked;
    and going round it takes no more than `Passing.max_shift_m`.
``RED``
    A red or amber light governs us.
``PASS``
    The candidate shifts round it. The decision.
``PASSING``
    What the policy did last step, so a pass under way is finished.

How one is picked
-----------------
"Stay" and "pass" are both evaluated, and the one the rules are more
robustly satisfied by is taken; a tie keeps what the policy was doing.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np
import torch

from stl_driver.frenet import RouteTable, project_to_frenet
from stl_driver.stl_backend import Predicate

__all__ = [
    "N_PASSING_COLUMNS",
    "Obstacle",
    "PCol",
    "Passing",
    "PassingHistory",
    "choose_pass",
    "find_stopped_obstacle",
    "inside_box",
    "is_parked",
    "pass_offsets",
    "pass_shift",
    "passing_column",
    "passing_signal",
]


@dataclass(frozen=True)
class Passing:
    """The constants the passing rules and the shift are written with."""

    #: How long a stopped vehicle has to have blocked us before we go round,
    #: s: long enough that one pulling away is not overtaken.
    wait_s: float = 3.0
    #: Spacing of the history signal, s.
    sample_s: float = 0.1
    #: Below this speed a vehicle counts as stopped, m/s.
    stopped_speed_mps: float = 0.3
    #: How far ahead of the ego's front a stopped vehicle blocks us, m.
    reach_m: float = 20.0
    #: How far off the route's centreline a stopped vehicle's centre must sit
    #: to count as parked rather than queued, m.
    aside_m: float = 0.3
    #: Largest angle between a stopped vehicle and the route at which it
    #: still lies along the lane and can be parked, deg.
    aligned_deg: float = 30.0
    #: Room kept between the ego's side and the vehicle it passes, m.
    side_margin_m: float = 0.6
    #: Largest shift asked for, m: about a lane.
    max_shift_m: float = 3.5
    #: Distance over which the shift is taken on and given back, m.
    taper_m: float = 12.0
    #: Magnitude of the gate columns.
    gate: float = 10.0

    def __post_init__(self) -> None:
        for name in (
            "wait_s",
            "sample_s",
            "stopped_speed_mps",
            "reach_m",
            "aligned_deg",
            "side_margin_m",
            "max_shift_m",
            "taper_m",
            "gate",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be positive, got {value}")
        if self.aligned_deg > 90.0:
            raise ValueError(f"aligned_deg must be at most 90, got {self.aligned_deg}")
        if not math.isfinite(self.aside_m) or self.aside_m < 0.0:
            raise ValueError(f"aside_m must be non-negative, got {self.aside_m}")

    @property
    def n_samples(self) -> int:
        """Samples in the history signal: now and `wait_s` back."""
        return int(round(self.wait_s / self.sample_s)) + 1

    @property
    def last(self) -> int:
        """Index of the oldest sample, for a window over the whole wait."""
        return self.n_samples - 1


class PCol(IntEnum):
    """Column index of each quantity in the passing signal."""

    BLOCKED = 0
    PARKED = 1
    RED = 2
    PASS = 3
    PASSING = 4


N_PASSING_COLUMNS = len(PCol)


def passing_column(name: str, index: PCol) -> Predicate:
    """A predicate that reads one column out of the passing signal."""
    position = int(index)

    def read(signal: torch.Tensor, position: int = position) -> torch.Tensor:
        return signal[..., position]

    return Predicate(name, read)


@dataclass(frozen=True)
class Obstacle:
    """A stopped vehicle in our corridor, in the route's Frenet frame."""

    #: Nearest and farthest station of its box along the route, m.
    rear_m: float
    front_m: float
    #: Signed offset of its centre from the route, positive left, m.
    offset_m: float
    #: Half its extent across the route, m.
    half_width_m: float
    #: Its box in the rig frame: centre, unit heading, length and width.
    centre_xy: np.ndarray = field(default_factory=lambda: np.zeros(2))
    heading_xy: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0]))
    length_m: float = 0.0
    width_m: float = 0.0
    #: Cosine of the angle between it and the route, either way along.
    alignment: float = 1.0

    @property
    def aside(self) -> float:
        """How far off the centreline it sits, m."""
        return abs(self.offset_m)


def find_stopped_obstacle(
    actors: list[tuple[np.ndarray, np.ndarray, float, float, float]],
    table: RouteTable,
    station0_m: float,
    *,
    ego_front_m: float,
    ego_rear_m: float,
    ego_half_width_m: float,
    passing: Passing,
) -> Obstacle | None:
    """The nearest stopped vehicle in our corridor, ahead or still alongside.

    ``actors`` holds, in the rig frame, each vehicle's ``(centre_xy,
    heading_xy, speed_mps, length_m, width_m)``. "In our corridor" is its box
    reaching within the ego's half width of the centreline; "ahead or
    alongside" is its front not yet behind the ego's rear and its rear within
    `Passing.reach_m` of the ego's front.
    """
    best: Obstacle | None = None
    for centre, heading, speed, length, width in actors:
        if speed > passing.stopped_speed_mps:
            continue
        along = heading * (length / 2.0)
        across = np.array([-heading[1], heading[0]]) * (width / 2.0)
        corners = np.stack(
            [
                centre + along + across,
                centre + along - across,
                centre - along + across,
                centre - along - across,
            ]
        )
        stations, offsets = project_to_frenet(table, corners)
        ends, (centre_offset, _) = project_to_frenet(table, np.stack([centre, centre + heading]))
        rear, front = float(stations.min()), float(stations.max())
        near_edge = float(np.min(np.abs(offsets)))
        straddles = bool(offsets.min() < 0.0 < offsets.max())
        if not straddles and near_edge >= ego_half_width_m:
            continue
        if front < station0_m - ego_rear_m or rear > station0_m + ego_front_m + passing.reach_m:
            continue
        candidate = Obstacle(
            rear_m=rear,
            front_m=front,
            offset_m=float(centre_offset),
            half_width_m=float(np.max(np.abs(offsets - centre_offset))),
            centre_xy=np.asarray(centre, dtype=np.float64),
            heading_xy=np.asarray(heading, dtype=np.float64),
            length_m=float(length),
            width_m=float(width),
            alignment=float(min(1.0, abs(ends[1] - ends[0]))),
        )
        if best is None or candidate.rear_m < best.rear_m:
            best = candidate
    return best


@dataclass
class PassingHistory:
    """What the passing rules read of the past: ``(time_s, blocked, parked, red)``
    per policy step, newest last, kept for `Passing.wait_s` and a little."""

    entries: deque[tuple[float, bool, bool, bool]] = field(default_factory=deque)

    def record(self, time_s: float, blocked: bool, parked: bool, red: bool, keep_s: float) -> None:
        self.entries.append((time_s, blocked, parked, red))
        while self.entries and self.entries[0][0] < time_s - keep_s - 1.0:
            self.entries.popleft()


def inside_box(
    points_xy: np.ndarray,
    centre_xy: np.ndarray,
    heading_xy: np.ndarray,
    length_m: float,
    width_m: float,
    margin_m: float,
) -> np.ndarray:
    """``(N,)`` whether each point lies in the box grown by ``margin_m``."""
    relative = np.asarray(points_xy, dtype=np.float64) - centre_xy
    along = relative @ heading_xy
    across = relative @ np.array([-heading_xy[1], heading_xy[0]])
    return (np.abs(along) <= length_m / 2.0 + margin_m) & (
        np.abs(across) <= width_m / 2.0 + margin_m
    )


def passing_signal(
    history: PassingHistory, now_s: float, candidate: bool, passing_now: bool, passing: Passing
) -> torch.Tensor:
    """The ``[n_samples, N_PASSING_COLUMNS]`` signal for one candidate.

    Sample ``k`` holds the newest entry at or before ``now_s - k *
    sample_s``; a time before the oldest entry reads as not blocked, so a
    wait is never assumed that was not seen.
    """
    gate = passing.gate
    signal = torch.full((passing.n_samples, N_PASSING_COLUMNS), -gate, dtype=torch.float32)
    times = np.array([entry[0] for entry in history.entries], dtype=np.float64)
    for k in range(passing.n_samples):
        at = now_s - k * passing.sample_s + 1e-6
        index = int(np.searchsorted(times, at, side="right")) - 1
        if index < 0:
            continue
        _, blocked, parked, red = history.entries[index]
        signal[k, PCol.BLOCKED] = gate if blocked else -gate
        signal[k, PCol.PARKED] = gate if parked else -gate
        signal[k, PCol.RED] = gate if red else -gate
    signal[:, PCol.PASS] = gate if candidate else -gate
    signal[:, PCol.PASSING] = gate if passing_now else -gate
    return signal


def choose_pass(
    rules: object,
    history: PassingHistory,
    now_s: float,
    passing_now: bool,
    passing: Passing,
) -> tuple[bool, dict[bool, float]]:
    """Whether the passing rules are better satisfied by passing than by
    staying; a tie keeps ``passing_now``. ``rules`` is a
    :class:`~stl_driver.ruleset.RuleSet`."""
    scores: dict[bool, float] = {}
    for candidate in (False, True):
        signal = passing_signal(history, now_s, candidate, passing_now, passing)
        scores[candidate] = float(rules.spec_robustness(signal))  # type: ignore[attr-defined]
    if scores[True] == scores[False]:
        return passing_now, scores
    return scores[True] > scores[False], scores


def pass_shift(obstacle: Obstacle, *, ego_half_width_m: float, passing: Passing) -> float:
    """How far sideways to go round ``obstacle``, positive left, unclipped:
    to the side away from it, by enough that the ego's side keeps
    `Passing.side_margin_m` from its near side."""
    clearance = ego_half_width_m + passing.side_margin_m
    if obstacle.offset_m >= 0.0:
        # Parked on the left: go round it on the right.
        return min(0.0, obstacle.offset_m - obstacle.half_width_m - clearance)
    return max(0.0, obstacle.offset_m + obstacle.half_width_m + clearance)


def is_parked(obstacle: Obstacle, *, ego_half_width_m: float, passing: Passing) -> bool:
    """Whether ``obstacle`` is parked, so one the passing rules may go round:
    off the centre of the lane, along it, and passable within the largest
    shift (the ``PARKED`` column)."""
    return (
        obstacle.aside >= passing.aside_m
        and abs(obstacle.alignment) >= math.cos(math.radians(passing.aligned_deg))
        and abs(pass_shift(obstacle, ego_half_width_m=ego_half_width_m, passing=passing))
        <= passing.max_shift_m
    )


def pass_offsets(
    waypoint_stations_m: np.ndarray,
    ramp_from_m: float,
    obstacle: Obstacle,
    *,
    ego_half_width_m: float,
    ego_front_m: float,
    ego_rear_m: float,
    passing: Passing,
) -> np.ndarray:
    """The lateral offset at each route waypoint that takes the ego round
    ``obstacle``, positive left.

    To the side away from it, by enough that the ego's side keeps
    `Passing.side_margin_m` from its near side; taken on from ``ramp_from_m``
    -- where the ego was when the pass began, held there so the ramp does
    not slide along with the ego -- to where the ego's front reaches its rear
    (over at least 3 m), and given back over `Passing.taper_m` once its front
    has cleared the ego's rear.
    """
    shift = pass_shift(obstacle, ego_half_width_m=ego_half_width_m, passing=passing)
    shift = float(np.clip(shift, -passing.max_shift_m, passing.max_shift_m))

    stations = np.asarray(waypoint_stations_m, dtype=np.float64)
    full_from = obstacle.rear_m - ego_front_m
    ramp_on_from = max(ramp_from_m, full_from - passing.taper_m)
    ramp_length = max(full_from - ramp_on_from, 3.0)
    full_to = obstacle.front_m + ego_rear_m
    on = np.clip((stations - ramp_on_from) / ramp_length, 0.0, 1.0)
    off = np.clip(1.0 - (stations - full_to) / passing.taper_m, 0.0, 1.0)
    return shift * np.minimum(on, off)
