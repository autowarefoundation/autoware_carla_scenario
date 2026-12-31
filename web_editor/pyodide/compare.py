"""Compare a preview run in Pyodide with the same document run natively.

    python web_editor/pyodide/compare.py NATIVE_DIR PYODIDE_DIR

Each directory holds one run's files (``authoring.preview``'s ``run/``, or
what ``run.mjs`` copied out): ``*_result.json`` and ``*.trajectory.jsonl``.
The two runs are the same framework on the same simulator (mini-carla, a
process of its own natively, in-process in Pyodide), so they must agree
except where they differ by construction:

- what names the machine or the moment: the environment record, file paths,
  the world's episode id, and the wall-clock timings (``inference_seconds``,
  ``stl_solve_seconds``);
- what the policy reads off the driver's map, where the Pyodide run had
  none (no roadgen there, by design: #3621): the junction ahead
  (``junction_ahead_m``, ``junction_exit_m``);
- actor ids and frame numbers: each server numbers its actors and frames
  from its own start (a launched mini-carla has loaded maps and ticked
  before the run).  Ids are renamed (an actor by its role, a traffic light
  by its OpenDRIVE id, with an index where several share one, assigned in
  an order both runs agree on), frames counted from the warm-up's first;
- what the simulator lists from unordered maps (a tick's actors, the
  per-actor records written once): compared as multisets;
- floats: a few ulps apart where they come from libm or from times counted
  from another start (``math.isclose`` with ``FLOAT_REL_TOL``); in the
  trajectory log, which rounds them to ``LOG_QUANTUM``, one step of that
  rounding apart (``LOG_QUANTUM``): the last bits libm leaves, which the
  policy's optimizer can carry into a plan a little apart where two of its
  candidates nearly tie, put a value on one side of a rounding boundary in
  one run and on the other in the other.

Exits non-zero, listing the differences, when the runs do not agree.
Standard library only, so it runs under any Python.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

#: Relative tolerance for floats: about 4500 ulps of the value at hand, far
#: inside the 1e-3 the trajectory log rounds to, and far outside what libm's
#: last-bit differences and an epoch's rounding add (a few ulps each).
FLOAT_REL_TOL = 1e-12
FLOAT_ABS_TOL = 1e-12

#: What the trajectory log rounds its floats to (``trajectory_recorder._r``).
#: Two of its values one step apart are the same to the log: a difference
#: below it rounds to the same value or to the next one.  The starter
#: document's run on master (#4327; Web Editor run 52157530394) had the plan
#: published at 6.05 s 1.5e-5 m apart (libm's last bits through the
#: optimizer), the throttle next tick 4.0e-4 apart: 0.037 natively, 0.038 in
#: Pyodide.  The tolerance holds a little over one step, for the decimal
#: rounding of the step itself.
LOG_QUANTUM = 1e-3
LOG_ABS_TOL = LOG_QUANTUM * (1.0 + 1e-9)

#: Result fields that name the machine or the file system.
RESULT_IGNORED = {"environment", "rerun_recording"}
#: Result fields, by their dotted path below a top-level one, that name the
#: ports the run took: a native preview takes a slot of its own
#: (``server.port=auto``), an in-process one listens on none.
RESULT_PATHS_IGNORED = {("traffic", "port")}

#: (record type, dotted path) of trajectory fields that name the machine or
#: the moment.
TRAJECTORY_IGNORED = {
    ("world", "episode"),
    ("map", "lanelet2.path"),
    ("map", "opendrive.path"),
    ("plan", "inference_seconds"),
    ("plan", "debug_scalars.stl_solve_seconds"),
}

#: Trajectory fields the policy reads off the driver's map: left out only
#: where the Pyodide run had no map -- by design, as Pyodide has no roadgen
#: to write one (#3621) -- and compared otherwise.
MAP_FIELDS = {
    ("plan", "debug_scalars.junction_ahead_m"),
    ("plan", "debug_scalars.junction_exit_m"),
}

#: Fields holding a frame number.
FRAME_FIELDS = {"frame", "start_frame", "end_frame"}
#: Fields holding a simulator id (an actor's or a traffic light's).
ID_FIELDS = {"id", "actor", "ids"}
#: Per-tick mappings keyed by a simulator id.
ID_KEYED = {"control", "angular_velocity", "acceleration", "lights", "states"}


def _one(directory: Path, pattern: str) -> Path:
    found = sorted(directory.rglob(pattern))
    if len(found) != 1:
        raise SystemExit(f"{directory}: expected one {pattern}, found {len(found)}")
    return found[0]


#: Decimals a value is rounded to where it only orders actors (the trajectory
#: log rounds to 1e-3, so a few ulps never cross a boundary).
_ORDER_DECIMALS = 6


def _order_key(value: Any) -> Any:
    """*value* as a sort key: floats rounded, ``null`` before any number."""
    if isinstance(value, dict):
        return tuple((k, _order_key(v)) for k, v in sorted(value.items()))
    if isinstance(value, list):
        return tuple(_order_key(v) for v in value)
    if value is None:
        return (0, 0.0)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return (1, round(float(value), _ORDER_DECIMALS))
    return (2, str(value))


class _Ids:
    """Simulator ids renamed: an actor by its role, a traffic light by its
    OpenDRIVE id, a prop by its name, anything else in order of first
    appearance.

    Actors that share a role (an empty one included), lights that share an
    OpenDRIVE id, or props that share a name (none included), get an index
    too, ``"npc #0"``, assigned in an order both runs agree on: for an actor,
    the first tick it is in, its blueprint, its state in that tick and its
    box; for a light, its location; for a prop, the frame of its first
    ``prop`` record, its blueprint, its pose there and its box.  Each id gets a
    name of its own: two that cannot be told apart stop the comparison
    instead of being folded into one.
    """

    def __init__(self, records: list[dict[str, Any]]) -> None:
        self.names: dict[int, str] = {}
        self.taken: set[str] = set()
        first_seen: dict[int, tuple[int, list[Any]]] = {}
        ticks = 0
        for record in records:
            if record.get("type") == "tick":
                for row in record.get("actors", []):
                    if isinstance(row, list) and row:
                        first_seen.setdefault(int(row[0]), (ticks, row[1:]))
                ticks += 1
        actors: dict[str, dict[int, Any]] = {}
        lights: dict[str, dict[int, Any]] = {}
        props: dict[str, dict[int, Any]] = {}
        for record in records:
            kind = record.get("type")
            if kind == "actor":
                key = int(record["id"])
                tick, state = first_seen.get(key, (ticks, []))
                actors.setdefault(str(record.get("role") or ""), {}).setdefault(
                    key,
                    (
                        tick,
                        str(record.get("type_id")),
                        _order_key(state),
                        _order_key(record.get("extent")),
                        _order_key(record.get("center")),
                    ),
                )
            elif kind == "prop":
                name = record.get("name")
                props.setdefault(f"prop {name}" if name else "prop", {}).setdefault(
                    int(record["id"]),
                    (
                        int(record.get("frame") or 0),
                        str(record.get("type_id")),
                        _order_key(record.get("pose")),
                        _order_key(record.get("extent")),
                    ),
                )
            elif kind == "traffic_light":
                lights.setdefault(f"light {record.get('opendrive_id')}", {}).setdefault(
                    int(record["id"]), _order_key(record.get("location"))
                )
        for prefix, groups in (("", actors), ("light ", lights), ("prop ", props)):
            for name, members in groups.items():
                if name and len(members) == 1:
                    self._name(next(iter(members)), name)
                    continue
                ordered = sorted(members, key=lambda i: members[i])
                for a, b in zip(ordered, ordered[1:]):
                    if members[a] == members[b]:
                        raise SystemExit(
                            f"cannot tell {prefix or 'actor '}{a} and {b} apart"
                            f" ({name or 'no role'}): they would get one name"
                        )
                for index, key in enumerate(ordered):
                    self._name(
                        key, f"{name.rstrip()} #{index}" if name else f"#{index}"
                    )

    def _name(self, key: int, name: str) -> None:
        if name in self.taken:
            raise SystemExit(f"two simulator ids would both be named {name!r}")
        self.names[key] = name
        self.taken.add(name)

    def __call__(self, value: Any) -> Any:
        if isinstance(value, bool) or not isinstance(value, (int, str)):
            return value
        key = int(value)
        if key not in self.names:
            n = len(self.names)
            while f"#{n}" in self.taken:
                n += 1
            self._name(key, f"#{n}")
        return self.names[key]


#: Records written once per actor, in the order the server lists its actors
#: (from an unordered map): a run of them is compared sorted.
PER_ACTOR = {"actor", "rear_axle", "traffic_light", "prop", "prop_gone"}


def _sort_per_actor_runs(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    run: list[dict[str, Any]] = []
    for record in [*records, {"type": ""}]:
        if record.get("type") in PER_ACTOR:
            run.append(record)
            continue
        out += sorted(run, key=lambda r: (str(r.get("id")), r["type"]))
        run = []
        out.append(record)
    return out[:-1]


def _has_map_fields(records: list[dict[str, Any]]) -> bool:
    """Whether any record carries a :data:`MAP_FIELDS` field: whether the
    policy had a driver map."""
    for record in records:
        for kind, path in MAP_FIELDS:
            node: Any = record if record.get("type") == kind else None
            for key in path.split("."):
                node = node.get(key) if isinstance(node, dict) else None
            if node is not None:
                return True
    return False


def _normalise(
    records: list[dict[str, Any]], ignored: set[tuple[str, str]]
) -> list[dict[str, Any]]:
    ids = _Ids(records)
    first_frame = next(
        (r["start_frame"] for r in records if r.get("type") == "warmup"), 0
    )
    out = []
    for record in records:
        kind = record.get("type", "")
        rec = json.loads(json.dumps(record))
        for kind_ignored, path in ignored:
            if kind == kind_ignored:
                *parents, leaf = path.split(".")
                node = rec
                for p in parents:
                    node = node.get(p) or {}
                node.pop(leaf, None)
        for key in FRAME_FIELDS & rec.keys():
            if isinstance(rec[key], int):
                rec[key] -= first_frame
        # lanelet_ids, road ids and the like are the map's, not the server's.
        for key in ID_FIELDS & rec.keys():
            rec[key] = (
                [ids(v) for v in rec[key]]
                if isinstance(rec[key], list)
                else ids(rec[key])
            )
        if kind == "tick":
            rec["actors"] = sorted(
                ([ids(a[0]), *a[1:]] for a in rec.get("actors", [])),
                key=lambda a: a[0],
            )
        for key in ID_KEYED & rec.keys():
            if isinstance(rec[key], dict):
                rec[key] = {ids(k): v for k, v in rec[key].items()}
        out.append(rec)
    return _sort_per_actor_runs(out)


def _differences(
    a: Any, b: Any, path: str, out: list[str], abs_tol: float = FLOAT_ABS_TOL
) -> None:
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(a.keys() | b.keys(), key=str):
            if key not in a or key not in b:
                out.append(
                    f"{path}.{key}: only in {'native' if key in a else 'pyodide'}"
                )
                continue
            _differences(a[key], b[key], f"{path}.{key}", out, abs_tol)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: {len(a)} items natively, {len(b)} in Pyodide")
            return
        for i, (x, y) in enumerate(zip(a, b)):
            _differences(x, y, f"{path}[{i}]", out, abs_tol)
    elif (
        isinstance(a, float)
        and isinstance(b, (int, float))
        or isinstance(b, float)
        and isinstance(a, (int, float))
    ):
        if not math.isclose(a, b, rel_tol=FLOAT_REL_TOL, abs_tol=abs_tol):
            out.append(f"{path}: {a!r} natively, {b!r} in Pyodide")
    elif a != b:
        out.append(f"{path}: {a!r} natively, {b!r} in Pyodide")


def compare(native: Path, pyodide: Path) -> list[str]:
    """The differences between the runs in *native* and *pyodide*."""
    out: list[str] = []
    results = []
    for directory in (native, pyodide):
        result = json.loads(_one(directory, "*_result.json").read_text())
        kept = {k: v for k, v in result.items() if k not in RESULT_IGNORED}
        for top, key in RESULT_PATHS_IGNORED:
            if isinstance(kept.get(top), dict):
                kept[top] = {k: v for k, v in kept[top].items() if k != key}
        results.append(kept)
    _differences(results[0], results[1], "result", out)
    raw = []
    for directory in (native, pyodide):
        lines = _one(directory, "*.trajectory.jsonl").read_text().splitlines()
        raw.append([json.loads(line) for line in lines if line])
    ignored = set(TRAJECTORY_IGNORED)
    if not _has_map_fields(raw[1]):
        ignored |= MAP_FIELDS
    logs = [_normalise(records, ignored) for records in raw]
    if len(logs[0]) != len(logs[1]):
        out.append(
            f"trajectory: {len(logs[0])} records natively, {len(logs[1])} in Pyodide"
        )
    for i, (a, b) in enumerate(zip(*logs)):
        _differences(a, b, f"trajectory[{i}]({a.get('type')})", out, LOG_ABS_TOL)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("native", type=Path, help="the native run's directory")
    parser.add_argument("pyodide", type=Path, help="the Pyodide run's directory")
    parser.add_argument(
        "--max", type=int, default=50, help="differences to list (default 50)"
    )
    args = parser.parse_args(argv)
    differences = compare(args.native, args.pyodide)
    for line in differences[: args.max]:
        print(line)
    if len(differences) > args.max:
        print(f"... and {len(differences) - args.max} more")
    print("equivalent" if not differences else f"{len(differences)} difference(s)")
    return 1 if differences else 0


if __name__ == "__main__":
    sys.exit(main())
