# SPDX-License-Identifier: Apache-2.0
"""Where a policy step's time goes: an opt-in timing of its phases.

Set :data:`PROFILE_ENV` (``STL_DRIVER_PROFILE``) before the policy is made:

- unset, empty, ``0``, ``false`` or ``off``: nothing is timed (the default);
- ``1``, ``true``, ``on`` or ``log``: each session's summary is logged when
  it closes;
- anything else: a file path, to which a JSON line is appended for every
  step (``"kind": "step"``) and for every session's summary
  (``"kind": "summary"``), besides the log. ``{pid}`` in the path is
  replaced with the process id, so the workers of a batch can write a file
  each; lines are appended whole, so they can share one too.

A step's phases are timed in order, each from where the last ended
(:data:`PHASES`, ``README.md``): the Python side's reading of the world and
the map, and the Rust core's own (``core.*``, ``Driver.profile``). Off, a
step pays one call that does nothing per phase. The timing reads a clock of
its own: a step plans the same profiled or not.

``stl-driver profile FILE...`` sums the files' steps up, as the summary does.
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, TextIO

__all__ = ["PHASES", "PROFILE_ENV", "Profiler", "StepTimer", "profiler_from_env", "summarise"]

logger = logging.getLogger(__name__)

#: The variable that turns the profile on (this module's docstring).
PROFILE_ENV = "STL_DRIVER_PROFILE"

#: The phases a step is timed in, in order, and what each covers.
PHASES: Mapping[str, str] = {
    "snapshot": "the session's route, pose and speed, read under its lock",
    "observation": "the step input: the route, the anchor, the road users, the light",
    "junction": "the junction ahead, off the map",
    "stop_lines": "the stop lines the route crosses, off the map",
    "speed_limits": "the posted speeds along the route, off the map",
    "crosswalks": "the crosswalks the route crosses, off the map",
    "route_lanes": "how the route runs along the map's lanes",
    "actor_lanes": "the road users' ways along the map's lanes",
    "driving_side": "the side traffic keeps to, off the map",
    "encode": "the step input written as JSON",
    "core": "the Rust core's step, all of it (the core.* phases)",
    "core.parse": "the core: the step input read",
    "core.route": "the core: where the ego is on its route, going round, the indicator",
    "core.inputs": "the core: the rollout's inputs (predictions, the rules' gates)",
    "core.search": "the core: the search for the plan",
    "core.output": "the core: the plan's trajectories and debug scalars",
    "core.serialize": "the core: the step output written",
    "core.map_queries": "the core: asking the map where the road is (inside the core's phases)",
    "decode": "the step output read, into the runtime's result",
}

#: The phases inside another (``core``'s), left out of a step's total.
_NESTED = frozenset(name for name in PHASES if name.startswith("core."))

_OFF = frozenset({"", "0", "false", "off", "no"})
_LOG = frozenset({"1", "true", "on", "yes", "log"})


class StepTimer:
    """One step's phases: :meth:`mark` ends the phase named, timed from
    where the last one ended (or from the timer's making)."""

    __slots__ = ("_last", "spans")

    def __init__(self) -> None:
        self._last = time.perf_counter()
        #: ``(phase, seconds)``, in the order they were marked.
        self.spans: list[tuple[str, float]] = []

    def mark(self, name: str) -> None:
        now = time.perf_counter()
        self.spans.append((name, now - self._last))
        self._last = now

    def extend(self, spans: Iterable[tuple[str, float]]) -> None:
        """Adds phases timed elsewhere (the core's), as they are."""
        self.spans.extend((str(name), float(seconds)) for name, seconds in spans)


class _NoTimer:
    """A :class:`StepTimer` that times nothing: a step unprofiled."""

    __slots__ = ()

    def mark(self, name: str) -> None:
        pass

    def extend(self, spans: Iterable[tuple[str, float]]) -> None:
        pass


NO_TIMER = _NoTimer()


class Profiler:
    """Collects the timed steps of each session, logs a session's summary
    when it closes and, given a ``path``, appends a JSON line for each step
    and each summary to it."""

    def __init__(self, path: str | None = None) -> None:
        self.path = None if path is None else path.replace("{pid}", str(os.getpid()))
        self._lock = threading.Lock()
        self._sessions: dict[str, list[dict[str, float]]] = {}
        self._file: TextIO | None = None

    def timer(self) -> StepTimer:
        return StepTimer()

    def record(self, session: str, time_now_us: int, timer: StepTimer | _NoTimer) -> None:
        """Keeps one step's phases, under its session's uuid."""
        if not isinstance(timer, StepTimer):
            return
        spans: dict[str, float] = {}
        for name, seconds in timer.spans:
            spans[name] = spans.get(name, 0.0) + seconds
        with self._lock:
            self._sessions.setdefault(session, []).append(spans)
            self._write(
                {
                    "kind": "step",
                    "pid": os.getpid(),
                    "session": session,
                    "time_now_us": int(time_now_us),
                    "total_s": _total(spans),
                    "spans": spans,
                }
            )

    def close_session(self, session: str) -> None:
        """Logs (and writes) the summary of ``session``'s steps, and forgets them."""
        with self._lock:
            steps = self._sessions.pop(session, None)
            if not steps:
                return
            summary = summarise(steps)
            self._write(
                {
                    "kind": "summary",
                    "pid": os.getpid(),
                    "session": session,
                    "steps": len(steps),
                    "phases": summary,
                }
            )
            if self._file is not None:
                self._file.flush()
        logger.info(
            "stl_driver profile of session %s, %d step(s):\n%s",
            session,
            len(steps),
            format_summary(summary),
        )

    def _write(self, row: dict[str, Any]) -> None:
        if self.path is None:
            return
        if self._file is None:
            directory = os.path.dirname(self.path)
            if directory:
                os.makedirs(directory, exist_ok=True)
            # Line-buffered, appended: whole lines, whoever else writes.
            self._file = open(self.path, "a", buffering=1, encoding="utf-8")  # noqa: SIM115
        self._file.write(json.dumps(row, separators=(",", ":")) + "\n")


def profiler_from_env(environ: Mapping[str, str] | None = None) -> Profiler | None:
    """The profiler :data:`PROFILE_ENV` asks for, ``None`` when it asks for none."""
    value = (os.environ if environ is None else environ).get(PROFILE_ENV, "").strip()
    if value.lower() in _OFF:
        return None
    if value.lower() in _LOG:
        return Profiler()
    return Profiler(value)


def _total(spans: Mapping[str, float]) -> float:
    return sum(seconds for name, seconds in spans.items() if name not in _NESTED)


def _quantile(ordered: Sequence[float], q: float) -> float:
    """The ``q`` quantile of ``ordered`` (ascending), by linear interpolation."""
    if len(ordered) == 1:
        return ordered[0]
    at = q * (len(ordered) - 1)
    low = math.floor(at)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (at - low)


def summarise(steps: Sequence[Mapping[str, float]]) -> dict[str, dict[str, float]]:
    """Each phase's time over ``steps`` (each ``{phase: seconds}``), and the
    steps' ``total`` (the phases not inside another): how many steps had it,
    its total in s, its mean, median, 95th percentile and largest in ms, and
    its share of the total."""
    names: list[str] = []
    for spans in steps:
        names.extend(n for n in spans if n not in names)
    ordered = [n for n in PHASES if n in names] + [n for n in names if n not in PHASES]
    series = {name: [float(s[name]) for s in steps if name in s] for name in ordered}
    series["total"] = [_total(s) for s in steps]
    grand = sum(series["total"]) or 1.0
    found: dict[str, dict[str, float]] = {}
    for name, values in series.items():
        values = sorted(values)
        total = sum(values)
        found[name] = {
            "steps": len(values),
            "total_s": total,
            "mean_ms": 1e3 * total / len(values),
            "p50_ms": 1e3 * _quantile(values, 0.5),
            "p95_ms": 1e3 * _quantile(values, 0.95),
            "max_ms": 1e3 * values[-1],
            "share": total / grand,
        }
    return found


def format_summary(summary: Mapping[str, Mapping[str, float]]) -> str:
    """:func:`summarise`'s result as a table."""
    lines = [
        f"{'phase':<18} {'steps':>6} {'total s':>9} {'mean ms':>9} {'p50 ms':>9} "
        f"{'p95 ms':>9} {'max ms':>9} {'share':>6}"
    ]
    for name, row in summary.items():
        lines.append(
            f"{name:<18} {int(row['steps']):>6d} {row['total_s']:>9.3f} {row['mean_ms']:>9.3f} "
            f"{row['p50_ms']:>9.3f} {row['p95_ms']:>9.3f} {row['max_ms']:>9.3f} "
            f"{100.0 * row['share']:>5.1f}%"
        )
    return "\n".join(lines)


def read_steps(paths: Iterable[str]) -> list[dict[str, float]]:
    """The steps' phases written to the profile files at ``paths``."""
    steps: list[dict[str, float]] = []
    for path in paths:
        with open(path, encoding="utf-8") as lines:
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if row.get("kind") == "step":
                    steps.append({str(k): float(v) for k, v in row["spans"].items()})
    return steps
