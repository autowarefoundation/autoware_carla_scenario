"""Compare two runs of one scenario: is the second still the same scenario?

An upgrade (:mod:`.package_upgrade`) changes the framework a scenario runs
on, and may change its document's format: what it must not change is what the
scenario *does*.  This module answers that for two runs -- typically the
preview (:mod:`.preview`, mini-carla with the STL driver as the ego, so the
run is deterministic) of the package before the upgrade, on the old release,
and after it, on the new one:

- **breaking**: the verdict changed (passed / failed), a condition was
  satisfied in one run and not the other, a condition or an actor is in only
  one of them, a condition was first satisfied more than *time_tolerance*
  seconds apart, or an actor's path drifted more than *position_tolerance*
  metres (horizontally, at the same simulated time);
- **notes**: what changed but does not change the scenario -- a condition's
  message, the run's length within tolerance, the largest drift within it.

The runs are read from what every run writes into its output directory:
``*_result.json`` and ``*.trajectory.jsonl`` (``trajectory_recorder``), whose
format both releases share.  Actors are matched by role (the ``role_name``
the scenario gives them), conditions by their label; ids and frame numbers
are each run's own and are not compared.  Nothing here imports the run's
framework, so the two runs can come from releases far apart.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

from ..run_results.cases import loads_displayable

__all__ = [
    "DEFAULT_POSITION_TOLERANCE_M",
    "DEFAULT_TIME_TOLERANCE_S",
    "RunComparison",
    "RunReadError",
    "compare_runs",
]

#: How far (m) an actor may drift between the runs at the same simulated time.
DEFAULT_POSITION_TOLERANCE_M = 0.5

#: How far apart (s) a condition may first be satisfied, and the runs end.
DEFAULT_TIME_TOLERANCE_S = 0.5

#: Simulated times closer than this are the same tick (the log rounds ``t``).
_SAME_TICK_S = 1e-3


class RunReadError(ValueError):
    """A run directory does not hold one readable run."""


@dataclass
class _Run:
    directory: Path
    passed: Optional[bool]
    message: str
    elapsed: Optional[float]
    #: label -> (satisfied, message)
    conditions: dict[str, tuple[bool, str]]
    #: label -> the simulated time it was first satisfied
    first_satisfied: dict[str, float]
    #: role -> [(t, x, y)]
    paths: dict[str, list[tuple[float, float, float]]]


@dataclass
class RunComparison:
    """How two runs of a scenario differ."""

    before: str
    after: str
    #: Differences that make the runs different scenarios.
    breaking: list[str] = field(default_factory=list)
    #: Differences that do not.
    notes: list[str] = field(default_factory=list)
    #: The largest horizontal drift (m) of each actor both runs have.
    max_drift_m: dict[str, float] = field(default_factory=dict)

    @property
    def compatible(self) -> bool:
        """Whether nothing breaking was found."""
        return not self.breaking

    def to_json(self) -> str:
        data = asdict(self)
        data["compatible"] = self.compatible
        return json.dumps(data, indent=2, sort_keys=True)


def _one(directory: Path, pattern: str) -> Path:
    found = sorted(directory.rglob(pattern))
    if not found:
        raise RunReadError(f"{directory} holds no {pattern}")
    if len(found) > 1:
        raise RunReadError(
            f"{directory} holds more than one {pattern}: "
            + ", ".join(str(p.relative_to(directory)) for p in found)
        )
    return found[0]


def _number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def _roles(records: list[dict[str, Any]]) -> dict[int, str]:
    """Each actor id's name: its role, with ``#n`` after the first of a role
    several actors share (in the order they appeared), or ``id <n>`` for an
    actor with none."""
    names: dict[int, str] = {}
    seen: dict[str, int] = {}
    for record in records:
        if record.get("type") != "actor" or not isinstance(record.get("id"), int):
            continue
        role = record.get("role") or ""
        if not role:
            names[record["id"]] = f"id {record['id']}"
            continue
        count = seen.get(role, 0)
        seen[role] = count + 1
        names[record["id"]] = role if count == 0 else f"{role}#{count + 1}"
    return names


def _read(directory: Path) -> _Run:
    directory = Path(directory)
    if not directory.is_dir():
        raise RunReadError(f"{directory} is not a directory")
    result_path = _one(directory, "*_result.json")
    try:
        # A lone surrogate (a file name that is not UTF-8) reads as U+FFFD,
        # as every reader of a run's files reads it (#2767, #3789).
        result = loads_displayable(result_path.read_text(encoding="utf-8"))
    # RecursionError: nested near the limit, json.loads() on Python 3.10 and
    # 3.11 can still run out of stack (#2543).
    except (OSError, ValueError, RecursionError) as exc:
        raise RunReadError(f"{result_path} cannot be read: {exc}") from exc
    if not isinstance(result, dict):
        raise RunReadError(f"{result_path} is not a result")

    conditions: dict[str, tuple[bool, str]] = {}
    for status in result.get("condition_statuses") or []:
        if isinstance(status, dict) and isinstance(status.get("label"), str):
            conditions[status["label"]] = (
                bool(status.get("satisfied")),
                str(status.get("message") or ""),
            )

    trajectory_path = _one(directory, "*.trajectory.jsonl")
    records: list[dict[str, Any]] = []
    try:
        with trajectory_path.open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                record = loads_displayable(line)
                if not isinstance(record, dict):
                    raise RunReadError(f"{trajectory_path}:{number}: not a record")
                records.append(record)
    except RunReadError:
        raise
    except (OSError, ValueError, RecursionError) as exc:
        raise RunReadError(f"{trajectory_path} cannot be read: {exc}") from exc

    names = _roles(records)
    paths: dict[str, list[tuple[float, float, float]]] = {}
    first_satisfied: dict[str, float] = {}
    for record in records:
        kind = record.get("type")
        t = _number(record.get("t"))
        if kind == "tick" and t is not None:
            for state in record.get("actors") or []:
                if not isinstance(state, list) or len(state) < 3:
                    continue
                name = names.get(state[0])
                x, y = _number(state[1]), _number(state[2])
                if name is None or x is None or y is None:
                    continue
                paths.setdefault(name, []).append((t, x, y))
        elif kind == "condition" and t is not None and record.get("satisfied"):
            # The result's label: "<role>[<index>](<label>)".
            label = (
                f"{record.get('role')}[{record.get('index')}]({record.get('label')})"
            )
            first_satisfied.setdefault(label, t)

    passed = result.get("passed")
    return _Run(
        directory=directory,
        passed=passed if isinstance(passed, bool) else None,
        message=str(result.get("message") or ""),
        elapsed=_number(result.get("elapsed_seconds")),
        conditions=conditions,
        first_satisfied=first_satisfied,
        paths=paths,
    )


def _verdict(passed: Optional[bool]) -> str:
    return {True: "passed", False: "failed", None: "no verdict"}[passed]


def _max_drift(
    before: list[tuple[float, float, float]], after: list[tuple[float, float, float]]
) -> tuple[float, Optional[float], int]:
    """The largest horizontal distance between the two paths at the same
    simulated time, when, and at how many times both have a position."""
    positions = {round(t / _SAME_TICK_S): (x, y) for t, x, y in after}
    worst, when, shared = 0.0, None, 0
    for t, x, y in before:
        other = positions.get(round(t / _SAME_TICK_S))
        if other is None:
            continue
        shared += 1
        drift = math.hypot(x - other[0], y - other[1])
        if drift > worst:
            worst, when = drift, t
    return worst, when, shared


def _check_tolerance(name: str, value: float) -> float:
    """*value*, the tolerance *name*, checked: a number >= 0 (#3728).

    Every comparison with NaN is false, so a NaN tolerance let any drift
    through; a negative one broke identical runs.  ``inf`` is kept, as
    ``scenario-difftest`` keeps it: a tolerance that ignores that change.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not value >= 0:
        raise ValueError(f"{name} must be a number >= 0, not {value!r}")
    return value


def compare_runs(
    before: str | Path,
    after: str | Path,
    *,
    position_tolerance: float = DEFAULT_POSITION_TOLERANCE_M,
    time_tolerance: float = DEFAULT_TIME_TOLERANCE_S,
) -> RunComparison:
    """Compare the run in *before* with the run in *after*.

    Each is a run's output directory (or any directory holding exactly one
    ``*_result.json`` and one ``*.trajectory.jsonl``).

    Raises:
        ValueError: A tolerance is not a number >= 0 (NaN, negative, a bool).
        RunReadError: Either directory does not hold one readable run.
    """
    _check_tolerance("position_tolerance", position_tolerance)
    _check_tolerance("time_tolerance", time_tolerance)
    a, b = _read(Path(before)), _read(Path(after))
    comparison = RunComparison(before=str(a.directory), after=str(b.directory))
    breaking, notes = comparison.breaking, comparison.notes

    if a.passed != b.passed:
        breaking.append(
            f"verdict: {_verdict(a.passed)} before, {_verdict(b.passed)} after "
            f"({b.message or 'no message'})"
        )
    for label in sorted(a.conditions.keys() | b.conditions.keys()):
        if label not in b.conditions:
            breaking.append(f"condition {label}: only before")
            continue
        if label not in a.conditions:
            breaking.append(f"condition {label}: only after")
            continue
        (sat_a, msg_a), (sat_b, msg_b) = a.conditions[label], b.conditions[label]
        if sat_a != sat_b:
            breaking.append(
                f"condition {label}: "
                + (
                    "satisfied before, not after"
                    if sat_a
                    else "satisfied after, not before"
                )
                + f" ({msg_b or msg_a})"
            )
        elif msg_a != msg_b:
            notes.append(f"condition {label}: message {msg_a!r} -> {msg_b!r}")
        t_a, t_b = a.first_satisfied.get(label), b.first_satisfied.get(label)
        if t_a is not None and t_b is not None and abs(t_a - t_b) > _SAME_TICK_S:
            line = f"condition {label}: first satisfied at {t_a:.2f} s -> {t_b:.2f} s"
            (breaking if abs(t_a - t_b) > time_tolerance else notes).append(line)

    if a.elapsed is not None and b.elapsed is not None:
        if abs(a.elapsed - b.elapsed) > _SAME_TICK_S:
            line = f"run length: {a.elapsed:.2f} s -> {b.elapsed:.2f} s"
            (breaking if abs(a.elapsed - b.elapsed) > time_tolerance else notes).append(
                line
            )

    for role in sorted(a.paths.keys() | b.paths.keys()):
        if role not in b.paths:
            breaking.append(f"actor {role}: only before")
            continue
        if role not in a.paths:
            breaking.append(f"actor {role}: only after")
            continue
        drift, when, shared = _max_drift(a.paths[role], b.paths[role])
        if shared == 0:
            breaking.append(f"actor {role}: the runs share no simulated time")
            continue
        comparison.max_drift_m[role] = round(drift, 3)
        if drift > position_tolerance:
            breaking.append(
                f"actor {role}: drifted {drift:.2f} m (more than "
                f"{position_tolerance:g} m)"
                + (f" at {when:.2f} s" if when is not None else "")
            )
        elif drift > 0:
            notes.append(f"actor {role}: drifted at most {drift:.3f} m")
    return comparison
