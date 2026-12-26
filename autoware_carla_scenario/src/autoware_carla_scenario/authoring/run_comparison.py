"""Compare two runs of one scenario: is the second still the same scenario?

An upgrade (:mod:`.package_upgrade`) changes the framework a scenario runs
on, and may change its document's format: what it must not change is what the
scenario *does*.  This module answers that for two runs -- typically the
preview (:mod:`.preview`, mini-carla with the STL driver as the ego, so the
run is deterministic) of the package before the upgrade, on the old release,
and after it, on the new one:

- **breaking**: the verdict changed (passed / failed / invalid: a run an
  invalid condition ended did not test its scenario), a condition was
  satisfied in one run and not the other, a condition or an actor is in only
  one of them, a condition was first satisfied more than *time_tolerance*
  seconds apart, an actor's path drifted more than *position_tolerance*
  metres (horizontally, at the same simulated time), an actor or a prop
  appeared or was gone more than *time_tolerance* seconds apart or was gone
  (``actor_gone``, ``prop_gone``) in one run only (#3817), or a prop is in
  one run only, stood more than *position_tolerance* metres apart or has
  another blueprint (#3818);
- **notes**: what changed but does not change the scenario -- a condition's
  message, the run's length within tolerance, the largest drift within it,
  an actor or a prop appearing or gone a little earlier or later, a prop
  standing a little apart.

The runs are read from what every run writes into its output directory:
``*_result.json`` and ``*.trajectory.jsonl`` (``trajectory_recorder``), whose
format both releases share.  Actors are matched by role (the ``role_name``
the scenario gives them), props by name (the one the action gave them;
unnamed ones of a blueprint, by where they stand), conditions by their
label; ids and frame numbers are each run's own and are not compared.
Nothing here imports the run's framework, so the two runs can come from
releases far apart.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, Optional

from ..run_results.cases import loads_displayable
from ..run_results.comparison import is_invalid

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
    #: ``passed``, ``failed``, ``invalid`` (an invalid condition held) or
    #: ``None`` (no verdict).
    verdict: Optional[str]
    message: str
    elapsed: Optional[float]
    #: label -> (satisfied, message)
    conditions: dict[str, tuple[bool, str]]
    #: label -> the simulated time it was first satisfied
    first_satisfied: dict[str, float]
    #: role -> [(t, x, y)]
    paths: dict[str, list[tuple[float, float, float]]]
    #: role -> the simulated time of its ``actor_gone`` record
    gone: dict[str, float] = field(default_factory=dict)
    #: a prop's name (or, for one with none, its blueprint) -> those props
    props: dict[str, list[_Prop]] = field(default_factory=dict)


@dataclass
class _Prop:
    """A prop, from its ``prop`` records (one when it appears, one each time
    it moved) and its ``prop_gone`` record."""

    type_id: str
    #: the simulated time of its first ``prop`` record
    first_t: Optional[float]
    #: (x, y) of its first and of its last ``prop`` record
    first: Optional[tuple[float, float]]
    last: Optional[tuple[float, float]]
    #: the simulated time of its ``prop_gone`` record
    gone_t: Optional[float] = None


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
    gone: dict[str, float] = {}
    props: dict[str, list[_Prop]] = {}
    #: the props standing, by id (an id CARLA may hand a later actor once
    #: the prop is gone)
    standing: dict[int, _Prop] = {}
    for record in records:
        kind = record.get("type")
        t = _number(record.get("t"))
        if kind in ("actor_gone", "prop", "prop_gone") and not isinstance(
            record.get("id"), int
        ):
            continue
        if kind == "actor_gone":
            name = names.get(record["id"])
            if name is not None and t is not None:
                gone[name] = t
            continue
        if kind == "prop":
            _read_prop(record, t, standing, props)
            continue
        if kind == "prop_gone":
            prop = standing.pop(record["id"], None)
            if prop is not None:
                prop.gone_t = t
            continue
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
        verdict=_verdict_of(passed if isinstance(passed, bool) else None, result),
        message=str(result.get("message") or ""),
        elapsed=_number(result.get("elapsed_seconds")),
        conditions=conditions,
        first_satisfied=first_satisfied,
        paths=paths,
        gone=gone,
        props=props,
    )


def _read_prop(
    record: dict[str, Any],
    t: Optional[float],
    standing: dict[int, _Prop],
    props: dict[str, list[_Prop]],
) -> None:
    """Take in a ``prop`` record: a prop appearing, or one standing moved."""
    pose = record.get("pose")
    where: Optional[tuple[float, float]] = None
    if isinstance(pose, list) and len(pose) >= 2:
        x, y = _number(pose[0]), _number(pose[1])
        if x is not None and y is not None:
            where = (x, y)
    prop = standing.get(record["id"])
    if prop is not None:
        if where is not None:
            prop.last = where
        return
    type_id = str(record.get("type_id") or "")
    name = record.get("name")
    key = f"prop {name}" if isinstance(name, str) and name else f"prop ({type_id})"
    prop = _Prop(type_id=type_id, first_t=t, first=where, last=where)
    standing[record["id"]] = prop
    props.setdefault(key, []).append(prop)


def _verdict_of(passed: Optional[bool], result: dict[str, Any]) -> Optional[str]:
    """The verdict of the run whose *result* says it *passed*: ``invalid``
    when an invalid condition held (a result of a version before invalid
    conditions is never invalid), else ``passed``, ``failed`` or ``None``."""
    if is_invalid(result):
        return "invalid"
    if passed is None:
        return None
    return "passed" if passed else "failed"


def _verdict(verdict: Optional[str]) -> str:
    return "no verdict" if verdict is None else verdict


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


def _pair_props(before: list[_Prop], after: list[_Prop]) -> list[tuple[_Prop, _Prop]]:
    """The props of one name (or unnamed of one blueprint) paired: each, in
    the order they appeared, with the nearest one left of the other run."""
    if len(before) == 1 and len(after) == 1:
        return [(before[0], after[0])]

    def order(prop: _Prop) -> tuple[float, float, float]:
        x, y = prop.first or (math.inf, math.inf)
        return (math.inf if prop.first_t is None else prop.first_t, x, y)

    left = sorted(after, key=order)
    pairs = []
    for prop in sorted(before, key=order):
        nearest = min(left, key=partial(_sort_apart, prop))
        left.remove(nearest)
        pairs.append((prop, nearest))
    return pairs


def _sort_apart(a: _Prop, b: _Prop) -> float:
    apart = _apart(a, b)
    return math.inf if apart is None else apart


def _apart(a: _Prop, b: _Prop) -> Optional[float]:
    """How far apart (m, horizontally) two props stood: where they appeared
    or where they were last, whichever is further; ``None`` when a pose is
    unknown (a record without a finite one)."""
    worst = 0.0
    for p, q in ((a.first, b.first), (a.last, b.last)):
        if p is None or q is None:
            return None
        worst = max(worst, math.hypot(p[0] - q[0], p[1] - q[1]))
    return worst


def _compare_lifetime(
    what: str,
    first: tuple[Optional[float], Optional[float]],
    gone: tuple[Optional[float], Optional[float]],
    time_tolerance: float,
    breaking: list[str],
    notes: list[str],
) -> None:
    """Compare when *what* first appeared and when it was gone in the two
    runs (#3817): gone in one run only, or either more than *time_tolerance*
    apart, is breaking; less is a note."""
    for event, (t_a, t_b) in (("appeared", first), ("gone", gone)):
        if t_a is None and t_b is None:
            continue
        if t_a is None or t_b is None:
            # Only a ``gone`` time can be missing in one run: the other
            # run kept it to the end.
            breaking.append(
                f"{what}: {event} at {t_a:.2f} s before, not after"
                if t_a is not None
                else f"{what}: {event} at {t_b:.2f} s after, not before"
            )
            continue
        if abs(t_a - t_b) > _SAME_TICK_S:
            line = f"{what}: {event} at {t_a:.2f} s -> {t_b:.2f} s"
            (breaking if abs(t_a - t_b) > time_tolerance else notes).append(line)


def _compare_props(
    a: _Run,
    b: _Run,
    position_tolerance: float,
    time_tolerance: float,
    breaking: list[str],
    notes: list[str],
) -> None:
    """Compare the props of the two runs (#3818): in one run only, another
    blueprint, standing more than *position_tolerance* apart, or appearing
    or gone at another time."""
    for key in sorted(a.props.keys() | b.props.keys()):
        before, after = a.props.get(key, []), b.props.get(key, [])
        if not after:
            breaking.append(f"{key}: only before")
            continue
        if not before:
            breaking.append(f"{key}: only after")
            continue
        if len(before) != len(after):
            breaking.append(f"{key}: {len(before)} before, {len(after)} after")
            continue
        pairs = _pair_props(before, after)
        for index, (p, q) in enumerate(pairs):
            what = key if len(pairs) == 1 else f"{key} #{index + 1}"
            if p.type_id != q.type_id:
                breaking.append(
                    f"{what}: blueprint {p.type_id or 'none'} before, "
                    f"{q.type_id or 'none'} after"
                )
            apart = _apart(p, q)
            if apart is None:
                pass
            elif apart > position_tolerance:
                breaking.append(
                    f"{what}: stood {apart:.2f} m apart (more than "
                    f"{position_tolerance:g} m)"
                )
            elif apart > 0:
                notes.append(f"{what}: stood at most {apart:.3f} m apart")
            _compare_lifetime(
                what,
                (p.first_t, q.first_t),
                (p.gone_t, q.gone_t),
                time_tolerance,
                breaking,
                notes,
            )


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

    if a.verdict != b.verdict:
        breaking.append(
            f"verdict: {_verdict(a.verdict)} before, {_verdict(b.verdict)} after "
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
        _compare_lifetime(
            f"actor {role}",
            (a.paths[role][0][0], b.paths[role][0][0]),
            (a.gone.get(role), b.gone.get(role)),
            time_tolerance,
            breaking,
            notes,
        )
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
    _compare_props(a, b, position_tolerance, time_tolerance, breaking, notes)
    return comparison
