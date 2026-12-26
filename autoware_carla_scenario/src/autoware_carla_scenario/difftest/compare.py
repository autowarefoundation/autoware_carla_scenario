"""Two sets of runs compared case by case.

Cases pair up by their key (:mod:`.runs`); a case only one side ran is a
difference of its own.  A pair is compared on

* ``outcome`` -- the verdict (``pass``, ``fail``, ``invalid``, ``error``,
  ``none``);
* ``condition`` -- each condition's verdict;
* ``timing`` -- when each condition first held (by more than ``time_s``, or on
  one side only: a condition that held for a while and then let go);
* ``elapsed`` -- the scenario time the run took (by more than ``time_s``);
* ``actor`` -- an actor only one side's log has;
* ``trajectory`` -- an actor's position (by more than ``position_m``) or speed
  (by more than ``speed_mps``) on a tick both logs have, reported with the
  largest gap and the first tick past the tolerance; and a tick only one
  side has, when the logs end apart;
* ``collision`` -- the collisions begun, and when (by more than ``time_s``);
* ``metric`` -- a metric's value on a tick (by more than ``metric``).

The log's numbers are rounded to 3 decimals, so the default tolerances
(0.5 mm, 0.5 mm/s, half the logs' tick: half the log's resolution, as a 1 mm
step can come out a hair under 1e-3 in floating point, #3357) report every
change of a position, or of a speed, in the log.  Two logs on different ticks
(``fixed_delta_seconds``) do not pair tick by tick: that is a ``log``
difference, and the rest of their logs is not compared (#4136).  Speed is compared as a magnitude, so a
change in one velocity component moves it by less (or not at all); yaw is not
compared.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from .runs import RunCase, pair_keys
from .trajectory import (
    DEFAULT_TICK_S,
    Trajectory,
    TrajectoryError,
    read_trajectory,
    time_digits,
    time_of,
)

__all__ = [
    "KINDS",
    "OUTCOME_KINDS",
    "CaseDiff",
    "DiffReport",
    "Difference",
    "Tolerances",
    "compare_cases",
    "compare_runs",
]

#: Every kind of difference, in the order a case's are reported.
KINDS = (
    "missing",
    "outcome",
    "condition",
    "timing",
    "elapsed",
    "actor",
    "trajectory",
    "collision",
    "metric",
    "log",
)

#: The kinds ``--fail-on outcome`` fails on: what the verdicts say.
OUTCOME_KINDS = frozenset({"missing", "outcome", "condition"})


@dataclass(frozen=True)
class Tolerances:
    """How far apart two values may be and still be the same."""

    # Half the log's resolution (3 decimals), not the resolution itself:
    # 100.124 - 100.123 is 0.000999999999990564, not > 1e-3 (#3357).
    position_m: float = 5e-4
    speed_mps: float = 5e-4
    #: ``None``: half the logs' tick (0.025 s at the default 0.05 s).
    time_s: float | None = None
    metric: float = 1e-6

    def time_for(self, tick_s: float) -> float:
        """The time tolerance for logs ticking every *tick_s* seconds."""
        return 0.5 * tick_s if self.time_s is None else self.time_s


@dataclass(frozen=True)
class Difference:
    """One way a case differs between the sides."""

    kind: str
    #: What differs: a condition's label, an actor's name, a metric's.
    subject: str
    base: Any
    candidate: Any
    #: A sentence for a person.
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "subject": self.subject,
            "base": self.base,
            "candidate": self.candidate,
            "detail": self.detail,
        }


@dataclass
class CaseDiff:
    """A case's differences (none: the sides ran it alike)."""

    key: str
    label: str
    base: RunCase | None
    candidate: RunCase | None
    differences: list[Difference] = field(default_factory=list)
    #: The base's and the candidate's log's tick, when both logs were read.
    ticks: tuple[float, float] | None = None

    @property
    def same(self) -> bool:
        return not self.differences

    def kinds(self) -> set[str]:
        return {d.kind for d in self.differences}

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "label": self.label,
            "base_outcome": self.base.outcome if self.base else None,
            "candidate_outcome": self.candidate.outcome if self.candidate else None,
            "same": self.same,
            "differences": [d.to_dict() for d in self.differences],
        }


@dataclass
class DiffReport:
    """Every case of the two sides, compared."""

    cases: list[CaseDiff]
    tolerances: Tolerances

    @property
    def time_s(self) -> float | None:
        """The time tolerance the cases were compared with: the one given,
        else half the logs' tick (the default's without a log); ``None``
        when the logs have different ticks, each case's its own."""
        if self.tolerances.time_s is not None:
            return self.tolerances.time_s
        ticks = {t for c in self.cases if c.ticks is not None for t in c.ticks}
        if len(ticks) > 1:
            return None
        return self.tolerances.time_for(ticks.pop() if ticks else DEFAULT_TICK_S)

    @property
    def changed(self) -> list[CaseDiff]:
        return [c for c in self.cases if not c.same]

    def failing(self, kinds: Iterable[str] | None = None) -> list[CaseDiff]:
        """The cases with a difference of *kinds* (any, without)."""
        wanted = None if kinds is None else set(kinds)
        return [
            c
            for c in self.cases
            if (c.kinds() if wanted is None else c.kinds() & wanted)
        ]

    def counts(self) -> dict[str, int]:
        return {
            "cases": len(self.cases),
            "same": sum(1 for c in self.cases if c.same),
            "changed": len(self.changed),
            "only_base": sum(1 for c in self.cases if c.candidate is None),
            "only_candidate": sum(1 for c in self.cases if c.base is None),
        }


def _round(value: float | None, digits: int = 3) -> float | None:
    return None if value is None else round(value, digits)


def _compare_conditions(
    base: RunCase, candidate: RunCase, out: list[Difference]
) -> None:
    for label in sorted(set(base.conditions) | set(candidate.conditions)):
        before = base.conditions.get(label)
        after = candidate.conditions.get(label)
        if before == after:
            continue
        out.append(
            Difference(
                "condition",
                label,
                before,
                after,
                f"{label}: {_verdict(before)} -> {_verdict(after)}",
            )
        )


def _verdict(satisfied: bool | None) -> str:
    if satisfied is None:
        return "absent"
    return "satisfied" if satisfied else "not satisfied"


def _compare_timing(
    base: Trajectory,
    candidate: Trajectory,
    time_s: float,
    digits: int,
    out: list[Difference],
) -> None:
    for label in sorted(set(base.conditions) | set(candidate.conditions)):
        before = base.first_satisfied(label)
        after = candidate.first_satisfied(label)
        if before is None and after is None:
            continue
        if before is not None and after is not None and abs(before - after) <= time_s:
            continue
        out.append(
            Difference(
                "timing",
                f"{label} first held",
                before,
                after,
                f"{label} first held at "
                f"{_seconds(before, digits)} -> {_seconds(after, digits)}",
            )
        )
    _compare_collisions(base, candidate, time_s, digits, out)


def _seconds(t: float | None, digits: int = 2) -> str:
    return "never" if t is None else f"{t:.{digits}f}s"


def _compare_collisions(
    base: Trajectory,
    candidate: Trajectory,
    time_s: float,
    digits: int,
    out: list[Difference],
) -> None:
    pairs = sorted(
        {p for _, p in base.collisions} | {p for _, p in candidate.collisions}
    )
    for pair in pairs:
        before = [t for t, p in base.collisions if p == pair]
        after = [t for t, p in candidate.collisions if p == pair]
        if len(before) == len(after) and all(
            abs(a - b) <= time_s for a, b in zip(before, after)
        ):
            continue
        out.append(
            Difference(
                "collision",
                pair,
                before,
                after,
                f"{pair}: collisions at "
                f"[{', '.join(_seconds(t, digits) for t in before)}] -> "
                f"[{', '.join(_seconds(t, digits) for t in after)}]",
            )
        )


def _compare_actor(
    name: str,
    before: dict[int, Any],
    after: dict[int, Any],
    tol: Tolerances,
    tick_s: float,
    out: list[Difference],
) -> None:
    common = sorted(set(before) & set(after))
    worst_position = 0.0
    worst_speed = 0.0
    first_step: int | None = None
    for step in common:
        a, b = before[step], after[step]
        position = math.dist((a.x, a.y, a.z), (b.x, b.y, b.z))
        speed = abs(a.speed - b.speed)
        worst_position = max(worst_position, position)
        worst_speed = max(worst_speed, speed)
        if first_step is None and (position > tol.position_m or speed > tol.speed_mps):
            first_step = step
    if first_step is not None:
        out.append(
            Difference(
                "trajectory",
                name,
                None,
                None,
                f"{name}: apart from "
                f"t={_seconds(time_of(first_step, tick_s), time_digits(tick_s))}, "
                f"up to {worst_position:.3f} m and {worst_speed:.3f} m/s",
            )
        )
    only_before = len(set(before) - set(after))
    only_after = len(set(after) - set(before))
    if only_before or only_after:
        out.append(
            Difference(
                "trajectory",
                f"{name} ticks",
                len(before),
                len(after),
                f"{name}: {len(before)} -> {len(after)} ticks "
                f"({only_before} only in base, {only_after} only in candidate)",
            )
        )


def _compare_metrics(
    base: Trajectory, candidate: Trajectory, tol: Tolerances, out: list[Difference]
) -> None:
    for name in sorted(set(base.metrics) | set(candidate.metrics)):
        before = base.metrics.get(name, {})
        after = candidate.metrics.get(name, {})
        if not before or not after:
            out.append(
                Difference(
                    "metric",
                    name,
                    len(before),
                    len(after),
                    f"{name}: recorded on {len(before)} -> {len(after)} ticks",
                )
            )
            continue
        gaps = [abs(before[s] - after[s]) for s in set(before) & set(after)]
        worst = max(gaps, default=0.0)
        if worst > tol.metric or set(before) != set(after):
            out.append(
                Difference(
                    "metric",
                    name,
                    _round(before[max(before)], 6),
                    _round(after[max(after)], 6),
                    f"{name}: up to {worst:.6g} apart; last "
                    f"{before[max(before)]:.6g} -> {after[max(after)]:.6g}",
                )
            )


def _read_logs(
    base: RunCase, candidate: RunCase, out: list[Difference]
) -> tuple[Trajectory, Trajectory] | None:
    """The two sides' trajectory logs, or ``None`` (and why, in *out*, unless
    neither side has one)."""
    before_path, after_path = base.trajectory, candidate.trajectory
    if before_path is None or after_path is None:
        if (before_path is None) != (after_path is None):
            out.append(
                Difference(
                    "log",
                    "trajectory log",
                    before_path is not None,
                    after_path is not None,
                    "a trajectory log on one side only",
                )
            )
        return None
    try:
        return read_trajectory(before_path), read_trajectory(after_path)
    except TrajectoryError as exc:
        out.append(Difference("log", "trajectory log", None, None, str(exc)))
        return None


def _tick(tick_s: float) -> str:
    return f"{tick_s:g}s ({1 / tick_s:g} Hz)"


def _compare_trajectories(
    before: Trajectory,
    after: Trajectory,
    tol: Tolerances,
    time_s: float,
    digits: int,
    out: list[Difference],
) -> None:
    if not math.isclose(before.tick_s, after.tick_s, rel_tol=1e-9):
        # Ticks of one keyed by the other's clock collapse or spread out: no
        # tick pairs with its own, so nothing of the logs is compared (#4136).
        out.append(
            Difference(
                "log",
                "tick",
                before.tick_s,
                after.tick_s,
                f"ticks of {_tick(before.tick_s)} -> {_tick(after.tick_s)}: "
                "the logs' trajectories, timing, collisions and metrics are "
                "not compared",
            )
        )
        return
    tick_s = before.tick_s
    for name in sorted(set(before.actors) | set(after.actors)):
        if name not in after.actors or name not in before.actors:
            out.append(
                Difference(
                    "actor",
                    name,
                    before.types.get(name),
                    after.types.get(name),
                    f"{name}: only in "
                    f"{'base' if name in before.actors else 'candidate'}",
                )
            )
            continue
        if before.types.get(name) != after.types.get(name):
            out.append(
                Difference(
                    "actor",
                    name,
                    before.types.get(name),
                    after.types.get(name),
                    f"{name}: {before.types.get(name)} -> {after.types.get(name)}",
                )
            )
        _compare_actor(name, before.actors[name], after.actors[name], tol, tick_s, out)
    _compare_timing(before, after, time_s, digits, out)
    _compare_metrics(before, after, tol, out)


def _compare_pair(
    base: RunCase, candidate: RunCase, tolerances: Tolerances
) -> tuple[list[Difference], tuple[float, float] | None]:
    """:func:`compare_cases`, and the two logs' ticks (``None`` without
    both logs)."""
    out: list[Difference] = []
    if base.outcome != candidate.outcome:
        out.append(
            Difference(
                "outcome",
                "verdict",
                base.outcome,
                candidate.outcome,
                f"{base.outcome} -> {candidate.outcome}"
                + (f" ({candidate.message})" if candidate.message else ""),
            )
        )
    _compare_conditions(base, candidate, out)
    logs = _read_logs(base, candidate, out)
    ticks = None if logs is None else (logs[0].tick_s, logs[1].tick_s)
    # On ticks that differ (a ``log`` difference), the coarser one's.
    tick_s = DEFAULT_TICK_S if ticks is None else max(ticks)
    time_s = tolerances.time_for(tick_s)
    digits = (
        time_digits(DEFAULT_TICK_S)
        if ticks is None
        else max(time_digits(t) for t in ticks)
    )
    if (
        base.elapsed_seconds is not None
        and candidate.elapsed_seconds is not None
        and abs(base.elapsed_seconds - candidate.elapsed_seconds) > time_s
    ):
        out.append(
            Difference(
                "elapsed",
                "elapsed_seconds",
                _round(base.elapsed_seconds),
                _round(candidate.elapsed_seconds),
                f"took {_seconds(base.elapsed_seconds, digits)} -> "
                f"{_seconds(candidate.elapsed_seconds, digits)}",
            )
        )
    if logs is not None:
        _compare_trajectories(logs[0], logs[1], tolerances, time_s, digits, out)
    order = {kind: i for i, kind in enumerate(KINDS)}
    return sorted(out, key=lambda d: order.get(d.kind, len(order))), ticks


def compare_cases(
    base: RunCase, candidate: RunCase, tolerances: Tolerances
) -> list[Difference]:
    """How *candidate* differs from *base*, the same case run by each side."""
    return _compare_pair(base, candidate, tolerances)[0]


def compare_runs(
    base: list[RunCase],
    candidate: list[RunCase],
    tolerances: Tolerances | None = None,
) -> DiffReport:
    """Every case of either side, compared with the other side's run of it."""
    tol = tolerances or Tolerances()
    base, candidate = pair_keys(base, candidate)
    before = {case.key: case for case in base}
    after = {case.key: case for case in candidate}
    keys = list(before) + [key for key in after if key not in before]
    cases: list[CaseDiff] = []
    for key in keys:
        b, c = before.get(key), after.get(key)
        either = b if b is not None else c
        label = either.label if either is not None else key
        diff = CaseDiff(key=key, label=label, base=b, candidate=c)
        if b is None or c is None:
            side = "base" if c is None else "candidate"
            diff.differences.append(
                Difference(
                    "missing",
                    "case",
                    b is not None,
                    c is not None,
                    f"run by the {side} only",
                )
            )
        else:
            differences, diff.ticks = _compare_pair(b, c, tol)
            diff.differences.extend(differences)
        cases.append(diff)
    return DiffReport(cases=cases, tolerances=tol)
