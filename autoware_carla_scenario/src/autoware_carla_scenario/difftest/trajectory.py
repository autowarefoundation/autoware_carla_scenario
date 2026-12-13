"""What a trajectory log holds that a difftest compares (docs/trajectory_log.md).

Actors are named by their role (``ego``, ``npc1``), else by their blueprint;
two with one name are told apart by the order they appear in (``name#2``).
Ticks are keyed by their step on the 20 Hz clock (``round(t * 20)``), so
the two sides' ticks pair up although ``t`` is rounded to 3 decimals.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = [
    "ActorState",
    "Trajectory",
    "TrajectoryError",
    "read_trajectory",
    "step_of",
]

#: Ticks per simulated second (``FIXED_DELTA_SECONDS`` is 0.05).
TICK_HZ = 20


class TrajectoryError(ValueError):
    """A trajectory log that cannot be read."""


def step_of(t: float) -> int:
    """The tick *t* (scenario seconds) is on."""
    return round(t * TICK_HZ)


@dataclass(frozen=True)
class ActorState:
    """An actor on one tick: where it is (m), its yaw (deg), its speed (m/s)."""

    x: float
    y: float
    z: float
    yaw: float
    speed: float


@dataclass
class Trajectory:
    """One run's trajectory log, as far as a difftest reads it."""

    #: Each actor's states by tick step, by actor name.
    actors: dict[str, dict[int, ActorState]] = field(default_factory=dict)
    #: The blueprint of each actor, by actor name.
    types: dict[str, str] = field(default_factory=dict)
    #: The ``t`` of each condition's changes, by ``role[index](label)``:
    #: ``(t, satisfied)`` in order.
    conditions: dict[str, list[tuple[float, bool]]] = field(default_factory=dict)
    #: The collisions begun: ``(t, "a<->b")`` in order.
    collisions: list[tuple[float, str]] = field(default_factory=list)
    #: The metrics' values by name, by tick step.
    metrics: dict[str, dict[int, float]] = field(default_factory=dict)
    #: The last tick's ``t``.
    end_t: float | None = None

    def first_satisfied(self, condition: str) -> float | None:
        """When *condition* first held, or ``None``."""
        for t, satisfied in self.conditions.get(condition, []):
            if satisfied:
                return t
        return None


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def _state(row: list[Any]) -> ActorState | None:
    """``[id, x, y, z, roll, pitch, yaw, vx, vy, vz]``, or ``None`` when a
    position is unknown (``null``)."""
    if len(row) < 10:
        return None
    values = [_number(v) for v in row[1:10]]
    x, y, z, _roll, _pitch, yaw, vx, vy, vz = values
    if x is None or y is None or z is None:
        return None
    speed = math.sqrt(sum(v * v for v in (vx, vy, vz) if v is not None))
    return ActorState(x, y, z, yaw if yaw is not None else math.nan, speed)


def _lines(path: Path) -> list[dict[str, Any]]:
    """The log's records, a line at a time.

    The file is split at each newline byte before anything is decoded: the
    recorder writes U+2028, U+2029 and U+0085 inside strings raw, which
    ``str.splitlines`` would split a record on, and a killed run's last line
    can be cut inside a multi-byte character, which must drop that line only
    (as a cut that leaves it not JSON does), not the whole log.  Lines end
    with ``\\n`` (or ``\\r\\n``), as the recorder writes them; a lone ``\\r``
    ends none.
    """
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise TrajectoryError(f"{path}: {exc}") from exc
    lines = data.split(b"\n")
    if lines[-1] == b"":
        # The newline that ends the last line starts no line of its own.
        lines.pop()
    records: list[dict[str, Any]] = []
    for number, raw in enumerate(lines, 1):
        if not raw.strip():
            continue
        try:
            # A UnicodeDecodeError is a ValueError: refused like a JSON error.
            record = json.loads(raw.decode("utf-8"))
        except ValueError as exc:
            if number == len(lines):
                # A run killed mid-write: its last line is cut off.
                break
            raise TrajectoryError(f"{path}:{number}: not JSON ({exc})") from exc
        if isinstance(record, dict):
            records.append(record)
    return records


def read_trajectory(path: Path) -> Trajectory:
    """The actors, conditions, collisions and metrics of the log at *path*."""
    trajectory = Trajectory()
    names: dict[int, str] = {}
    seen: Counter[str] = Counter()
    for record in _lines(path):
        kind = record.get("type")
        if kind == "actor":
            actor_id = record.get("id")
            if not isinstance(actor_id, int):
                continue
            role = record.get("role")
            type_id = str(record.get("type_id") or "actor")
            base = role if isinstance(role, str) and role else type_id
            seen[base] += 1
            name = base if seen[base] == 1 else f"{base}#{seen[base]}"
            names[actor_id] = name
            trajectory.actors.setdefault(name, {})
            trajectory.types[name] = type_id
        elif kind == "tick":
            t = _number(record.get("t"))
            rows = record.get("actors")
            if t is None or not isinstance(rows, list):
                continue
            trajectory.end_t = t
            step = step_of(t)
            for row in rows:
                if not isinstance(row, list) or not row:
                    continue
                actor = names.get(row[0]) if isinstance(row[0], int) else None
                state = _state(row)
                if actor is not None and state is not None:
                    trajectory.actors[actor][step] = state
        elif kind == "condition":
            t = _number(record.get("t"))
            satisfied = record.get("satisfied")
            if t is None or not isinstance(satisfied, bool):
                continue
            label = (
                f"{record.get('role')}[{record.get('index')}]({record.get('label')})"
            )
            trajectory.conditions.setdefault(label, []).append((t, satisfied))
        elif kind == "collision":
            t = _number(record.get("t"))
            actors = record.get("actors")
            if t is None or record.get("phase") != "start":
                continue
            pair = (
                "<->".join(sorted(str(a) for a in actors))
                if isinstance(actors, list)
                else "?"
            )
            trajectory.collisions.append((t, pair))
        elif kind == "metric":
            t = _number(record.get("t"))
            values = record.get("values")
            if t is None or not isinstance(values, dict):
                continue
            step = step_of(t)
            for name, value in values.items():
                # A yes/no metric (collision_any, offroad, ...) is written
                # true/false: it reads 1 while it holds and 0 while not (#3199).
                number = float(value) if isinstance(value, bool) else _number(value)
                if number is not None:
                    trajectory.metrics.setdefault(str(name), {})[step] = number
    return trajectory
