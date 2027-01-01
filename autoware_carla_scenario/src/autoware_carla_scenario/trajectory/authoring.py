"""A route as a scenario document states it, and the one it builds.

The editor's *Set Goal* card says where the route goes in one of five ways
(:data:`PATH_SOURCES`):

* ``goal`` -- a goal lanelet (and ``s`` along it) and the lanelets to pass
  on the way: the destination an ego is given;
* ``vertices`` -- a list of map-frame vertices ``[x, y, yaw]`` kept in the
  document itself, ``yaw`` optional.  This is what a recording transcribes
  to, and what an author pastes or edits as text, one vertex per line;
* ``lanelets`` -- a route of lanelets picked on the map, followed along their
  centrelines at a lateral offset and timed at a constant speed;
* ``relative_lane`` -- vertices ``[ds, offset, d_lane, yaw]`` relative to an
  entity's lane (:class:`~.model.RelativeLanePose`), placed against where
  that entity is when the action starts: the shape of a manoeuvre -- pull out,
  overtake, cut in -- written once and played from wherever it begins;
* ``route`` -- vertices placed against the scenario's *route* (a logical
  scenario's route search, ``docs/logical_scenarios.md``): one mapping per
  vertex with a ``kind`` -- ``lane``, ``opposite``, ``crossing``,
  ``crosswalk`` or ``roadside`` -- and that kind's keys
  (:data:`ROUTE_ROW_FIELDS`), edited as text ``kind key=value ...``.

What a written vertex departs on -- a time included -- is not in its row: it
is the card's waypoint condition on that vertex (``advance_conditions``; a
time is a ``trajectory_time`` condition).  A row with a time cell, as
documents had before, is refused with a message saying so.

The parsing here is pure Python, so the editor process -- which never imports
CARLA or lanelet2 -- can check a document with it.  Building a lanelet path
needs the loaded map and imports it only then.  The builders that take
values already typed -- the goal, the via lanelets, the timing and the
lanelet path -- are :mod:`.authored`'s, re-exported here.
"""

from __future__ import annotations

import math
import operator
from typing import TYPE_CHECKING, Any, Iterable, Mapping, Optional, Sequence

from ..number_settings import finite_number_setting, number_setting
from ..route.model import KERB_PASS
from ..value_text import shown
from .authored import (
    LANELET_PATH_STEP_M,
    PATH_SOURCES,
    TIME_DOMAINS,
    _lanelet_path,
    authored_goal,
    authored_timing,
    authored_waypoints,
)
from .model import (
    MapPose,
    RelativeLanePose,
    RouteCrossingPose,
    RouteCrosswalkPose,
    RouteLanePose,
    RouteOppositePose,
    RouteRoadsidePose,
    Trajectory,
    TrajectoryVertex,
)
from .vertex_text import (
    RelativeVertexRow,
    VertexRow,
    cell_text,
    no_time,
    relative_vertices_summary,
    route_tokens,
    text_number,
    text_rows,
    vertex_count_problems,
    vertices_summary,
)

if TYPE_CHECKING:
    from ..conditions.base import BaseCondition

__all__ = [
    "LANELET_PATH_STEP_M",
    "PATH_SOURCES",
    "RELATIVE_FRAME_KEYS",
    "RELATIVE_LANE_KEYS",
    "ROUTE_ROW_FIELDS",
    "RelativeVertexRow",
    "TIME_DOMAINS",
    "VertexRow",
    "authored_body_point",
    "authored_goal",
    "authored_optional_place",
    "authored_place",
    "authored_relative_to",
    "authored_route",
    "authored_route_pose",
    "authored_timing",
    "authored_trajectory",
    "authored_waypoints",
    "format_relative_vertices",
    "format_route_vertices",
    "format_vertices",
    "parse_relative_vertices",
    "parse_route_vertices",
    "parse_vertices",
    "relative_to_form",
    "relative_trajectory_summary",
    "relative_vertex_problems",
    "route_pose",
    "route_trajectory_summary",
    "trajectory_summary",
    "vertex_problems",
]


def _no_time(index: int, time: Any) -> ValueError:
    """The error for a row that still states a time, saying how to write it now."""
    return no_time(index, f"{time}")


def _rows(value: Any) -> list[Any]:
    """The rows of a document value or of the editor's text."""
    if value is None:
        return []
    if isinstance(value, str):
        return text_rows(value)
    if isinstance(value, Mapping) or not isinstance(value, Iterable):
        # A stored scalar or a lone mapping is no list of rows: refused, as
        # the inspector reports a bad row, rather than a TypeError (#2709).
        raise ValueError(f"expected a list of rows, got {shown(value)}")
    return list(value)


def _number(index: int, cell: Any, name: str, required: bool) -> Optional[float]:
    """*cell* as a finite number; ``None`` for an empty optional one."""
    if isinstance(cell, str):
        return text_number(index, cell, name, required)
    if cell is None:
        if required:
            raise ValueError(f"vertex {index}: {name} is required")
        return None
    if isinstance(cell, bool):
        raise ValueError(f"vertex {index}: {cell!r} is not a number")
    try:
        number = float(cell)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"vertex {index}: {cell!r} is not a number") from exc
    except OverflowError:
        # An int too big for a float (10**400): not finite (#1652).
        raise ValueError(
            f"vertex {index}: {shown(cell)} is not a finite number"
        ) from None
    if not math.isfinite(number):
        raise ValueError(f"vertex {index}: {cell!r} is not a finite number")
    return number


def _field_float(name: str, value: Any) -> float:
    """The card's field *name* as a float, read by
    :func:`~autoware_carla_scenario.number_settings.number_setting` (#2398):
    a ``ValueError`` naming the field for a value that is no number -- a
    boolean among them, which is not read as 1 or 0 -- or an int too big for
    a float (``10**400``, #1660).  A numeric string is read as the number it
    spells, as it always was."""
    return number_setting(name, value, text=True)


def _unknown_keys(index: int, row: Mapping[Any, Any], keys: Sequence[str]) -> None:
    """Refuse a mapping row's keys other than *keys* (and ``time``, which
    :func:`_no_time` answers), as :func:`_route_row` does (#2608)."""
    unknown = sorted(str(key) for key in row if key != "time" and key not in keys)
    if unknown:
        raise ValueError(f"vertex {index}: a vertex takes {list(keys)}, not {unknown}")


def _field_int(name: str, value: Any) -> int:
    """``int(value)`` of the card's field *name*; for a value ``int()`` cannot
    read, a ``ValueError`` naming the field (#1660).  What ``int()`` reads is
    read as before."""
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} must be a whole number, got {shown(value)}") from None


def _raw_cell(cell: Any) -> str:
    """A stored cell as text, for rows that do not parse: empty for ``None``."""
    if cell is None:
        return ""
    if isinstance(cell, float):
        return cell_text(cell)
    if isinstance(cell, str):
        # Quoted where it would read back as other cells or rows, so saving
        # the shown text unchanged is refused rather than taken as new data.
        return shown(cell) if any(c in cell for c in ",=\n\r") else cell
    try:
        return str(cell)
    except ValueError:
        # An integer of more digits than str() writes (#1652).
        return shown(cell)


def _raw_rows_text(value: Any, keys: Sequence[str], route: bool = False) -> str:
    """The stored *value* as editable text, for rows that do not parse (#2709).

    The inspector shows the error in the summary line above the textarea, and
    the textarea gives the rows back as they are stored, so they can be
    corrected: one row per line, a list row's cells comma-separated (``None``
    as an empty cell), a mapping row's *keys* in order and its other entries
    as ``key=value`` -- or, for a route vertex (*route*), its kind followed by
    every entry as ``key=value``.
    """
    if not isinstance(value, (list, tuple)):
        # Not a list of rows at all: shown whole, as text no row reads.
        return f"not a list of rows: {shown(value)}"
    lines = []
    for row in value:
        if isinstance(row, str):
            lines.append(shown(row) if "\n" in row or "\r" in row else row)
        elif isinstance(row, Mapping):
            if route:
                cells = [_raw_cell(row.get("kind"))] if "kind" in row else []
                cells += [
                    f"{key}={_raw_cell(cell)}"
                    for key, cell in row.items()
                    if key != "kind"
                ]
                lines.append(" ".join(cells))
                continue
            cells = [_raw_cell(row.get(key)) for key in keys]
            while cells and not cells[-1]:
                cells.pop()
            cells += [
                f"{key}={_raw_cell(cell)}"
                for key, cell in row.items()
                if key not in keys
            ]
            lines.append(", ".join(cells))
        elif isinstance(row, (list, tuple)):
            lines.append(", ".join(_raw_cell(cell) for cell in row))
        else:
            lines.append(_raw_cell(row))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Vertices, as text and as data
# ---------------------------------------------------------------------------


#: The cells of a vertex, in order.
_CELLS = ("x", "y", "yaw")


def parse_vertices(value: Any) -> list[VertexRow]:
    """Read vertices from a document value or the editor's text.

    Accepts a list of rows (``[x, y]`` or ``[x, y, yaw]``, with ``null`` for an
    unstated yaw), a list of mappings with those keys, or text with one vertex
    per line and the cells separated by commas -- ``81234.5, 50123.0`` leaves
    the yaw unstated.  Blank lines and lines starting with ``#`` are skipped,
    and are not counted: vertex N is the Nth vertex.

    Raises:
        ValueError: On a row that is not two or three numbers, or a mapping
            with a key other than ``x``, ``y`` and ``yaw``, saying which --
            and, for a row that still has a time cell, how to give the vertex
            its time now.
    """
    return [_row(index, row) for index, row in enumerate(_rows(value), start=1)]


def _row(index: int, row: Any) -> VertexRow:
    expected = "x, y[, yaw]"
    if isinstance(row, dict):
        if row.get("time") is not None:
            raise _no_time(index, row["time"])
        _unknown_keys(index, row, _CELLS)
        cells: list[Any] = [row.get(name) for name in _CELLS]
    elif isinstance(row, (list, tuple)):
        cells = list(row)
    else:
        raise ValueError(f"vertex {index}: expected {expected}, got {row!r}")
    if len(cells) == 4:
        if cells[3] is None or (isinstance(cells[3], str) and not cells[3].strip()):
            cells = cells[:3]
        else:
            raise _no_time(index, cells[3])
    if not 2 <= len(cells) <= 3:
        raise ValueError(
            f"vertex {index}: expected {expected}, got {len(cells)} values"
        )
    cells += [None] * (3 - len(cells))
    x = _number(index, cells[0], "x", True)
    y = _number(index, cells[1], "y", True)
    yaw = _number(index, cells[2], "yaw", False)
    assert x is not None and y is not None
    return x, y, yaw


def format_vertices(rows: Any) -> str:
    """The editor's text for *rows*: one ``x, y[, yaw]`` line per vertex.

    Rows that do not parse come back as they are stored
    (:func:`_raw_rows_text`), so the inspector can show them to be corrected.
    """
    if isinstance(rows, str):
        return rows
    try:
        parsed = parse_vertices(rows)
    except ValueError:
        return _raw_rows_text(rows, _CELLS)
    lines = []
    for x, y, yaw in parsed:
        cells = [cell_text(x), cell_text(y), cell_text(yaw)]
        while cells and not cells[-1]:
            cells.pop()
        lines.append(", ".join(cells))
    return "\n".join(lines)


def vertex_problems(rows: Sequence[Any]) -> list[str]:
    """What keeps *rows* from being a trajectory, or nothing.

    The rule :class:`~.model.Trajectory` enforces on a row list, stated
    without building one, so a document can be checked where the runtime is
    not importable.  The timing rules are the waypoint conditions'.
    """
    return vertex_count_problems(len(rows))


def trajectory_summary(value: Any) -> str:
    """One line saying what a trajectory field holds, for the inspector."""
    try:
        rows = parse_vertices(value)
    except ValueError as exc:
        return str(exc)
    return vertices_summary(rows)


# ---------------------------------------------------------------------------
# Lane-relative vertices, as text and as data
# ---------------------------------------------------------------------------

#: The cells of a lane-relative vertex, in order.
_RELATIVE_CELLS = ("ds", "offset", "d_lane", "yaw")


def parse_relative_vertices(value: Any) -> list[RelativeVertexRow]:
    """Read lane-relative vertices from a document value or the editor's text.

    The same shapes as :func:`parse_vertices` -- rows, mappings with the keys
    ``ds``, ``offset``, ``d_lane`` and ``yaw``, or text with one vertex per
    line -- with the cells ``ds[, offset][, d_lane][, yaw]``.  Only ``ds`` is
    required: an empty ``offset`` is the centreline, an empty ``d_lane`` the
    reference entity's own lane, an empty ``yaw`` the direction of the path.
    ``d_lane`` must be a whole number.

    Raises:
        ValueError: On a row that is not one to four numbers, or a mapping
            with a key other than those four, saying which --
            and, for a row that still has a time cell, how to give the vertex
            its time now.
    """
    return [
        _relative_row(index, row) for index, row in enumerate(_rows(value), start=1)
    ]


def _relative_row(index: int, row: Any) -> RelativeVertexRow:
    expected = "ds[, offset][, d_lane][, yaw]"
    if isinstance(row, dict):
        if row.get("time") is not None:
            raise _no_time(index, row["time"])
        _unknown_keys(index, row, _RELATIVE_CELLS)
        cells: list[Any] = [row.get(name) for name in _RELATIVE_CELLS]
    elif isinstance(row, (list, tuple)):
        cells = list(row)
    else:
        raise ValueError(f"vertex {index}: expected {expected}, got {row!r}")
    if len(cells) == 5:
        if cells[4] is None or (isinstance(cells[4], str) and not cells[4].strip()):
            cells = cells[:4]
        else:
            raise _no_time(index, cells[4])
    if not 1 <= len(cells) <= 4:
        raise ValueError(
            f"vertex {index}: expected {expected}, got {len(cells)} values"
        )
    cells += [None] * (4 - len(cells))
    ds = _number(index, cells[0], "ds", True)
    offset = _number(index, cells[1], "offset", False)
    d_lane = _number(index, cells[2], "d_lane", False)
    yaw = _number(index, cells[3], "yaw", False)
    assert ds is not None
    if d_lane is not None and not float(d_lane).is_integer():
        raise ValueError(
            f"vertex {index}: d_lane is a number of lanes, a whole number, "
            f"got {cells[2]!r}"
        )
    return (
        ds,
        0.0 if offset is None else offset,
        0 if d_lane is None else int(d_lane),
        yaw,
    )


def format_relative_vertices(rows: Any) -> str:
    """The editor's text for *rows*: one ``ds, offset, d_lane[, yaw]`` line each.

    Rows that do not parse come back as they are stored, as
    :func:`format_vertices` does.
    """
    if isinstance(rows, str):
        return rows
    try:
        parsed = parse_relative_vertices(rows)
    except ValueError:
        return _raw_rows_text(rows, _RELATIVE_CELLS)
    lines = []
    for ds, offset, d_lane, yaw in parsed:
        # ds, offset and d_lane are always written out, so a line reads the
        # same whichever cells follow; only an unstated yaw is dropped.
        cells = [cell_text(ds), cell_text(offset), str(d_lane), cell_text(yaw)]
        if not cells[-1]:
            cells.pop()
        lines.append(", ".join(cells))
    return "\n".join(lines)


def relative_vertex_problems(rows: Sequence[Any]) -> list[str]:
    """What keeps lane-relative *rows* from being a trajectory, or nothing.

    Whether the lanes they name exist -- a lane to the left, a lanelet past
    the end of the reference's -- depends on where the reference entity is
    when the action starts, so that is only known then.
    """
    return vertex_problems(rows)


def relative_trajectory_summary(value: Any) -> str:
    """One line saying what a lane-relative trajectory field holds."""
    try:
        rows = parse_relative_vertices(value)
    except ValueError as exc:
        return str(exc)
    return relative_vertices_summary(rows)


# ---------------------------------------------------------------------------
# Route vertices, as text and as data
# ---------------------------------------------------------------------------

#: Each route vertex kind, its pose class, and its keys in order.
ROUTE_ROW_FIELDS: dict[str, tuple[type, tuple[str, ...]]] = {
    "lane": (
        RouteLanePose,
        (
            "ds",
            "offset",
            "d_lane",
            "side",
            "yaw",
            "anchor",
            "gap",
            "ref",
            "lateral_speed",
            "lateral_acceleration",
        ),
    ),
    "opposite": (
        RouteOppositePose,
        ("ds", "lane", "offset", "side", "yaw", "anchor", "gap", "ref"),
    ),
    "crossing": (
        RouteCrossingPose,
        (
            "junction",
            "approach",
            "distance",
            "turn",
            "offset",
            "yaw",
            "d_lane",
            "side",
            "path",
            "origin",
            "private",
        ),
    ),
    "crosswalk": (
        RouteCrosswalkPose,
        ("junction", "leg", "segment", "side", "along", "yaw"),
    ),
    "roadside": (
        RouteRoadsidePose,
        (
            "ds",
            "side",
            "kerb_distance",
            "yaw",
            "anchor",
            "kerb_to",
            "gap",
            "ref",
        ),
    ),
}

#: Why a kind does not take a ``gap`` (:mod:`~.gap`): it is not placed at a
#: route s, so there is no place along the route to put a gap on.
_NO_GAP: dict[str, str] = {
    "crossing": (
        "a crossing vertex is placed along its own path through the junction, "
        "not along the route: give its distance"
    ),
    "crosswalk": (
        "a crosswalk vertex is placed across the route on the crosswalk, not "
        "along it: give its along"
    ),
}

#: Keys holding text, not numbers.
_TEXT_KEYS = frozenset(
    {
        "approach",
        "turn",
        "leg",
        "side",
        "anchor",
        "origin",
        "private",
        "kerb_to",
        "ref",
    }
)
#: Keys holding a whole number.
_WHOLE_KEYS = frozenset({"d_lane", "lane", "junction", "path", "segment"})
#: Keys that may be left unstated (``None``).
_OPTIONAL_KEYS = frozenset(
    {
        "yaw",
        "turn",
        "anchor",
        "path",
        "segment",
        "gap",
        "ref",
        "lateral_speed",
        "lateral_acceleration",
    }
)
#: A ``lane`` vertex's keys that shape the stretch of a trajectory arriving
#: at it (a lane shift, :mod:`.lane_shift`): a place on its own has none.
_LANE_SHIFT_KEYS = ("lateral_speed", "lateral_acceleration")
#: Keys the editor's text always writes out, default or not, by kind: they
#: say *which* (a lane vertex's ``side`` only signs its offset).
_ALWAYS_WRITTEN: dict[str, frozenset[str]] = {
    "crossing": frozenset({"junction", "approach"}),
    "crosswalk": frozenset({"junction", "leg", "side"}),
    "roadside": frozenset({"side"}),
}


def _route_value(index: int, kind: str, key: str, raw: Any) -> Any:
    blank = raw is None or (
        isinstance(raw, str) and raw.strip().lower() in ("", "none", "null")
    )
    if blank:
        if key in _OPTIONAL_KEYS:
            return None
        raise ValueError(f"vertex {index}: {kind} {key} needs a value")
    if key in _TEXT_KEYS:
        return str(raw).strip()
    if key == "offset" and isinstance(raw, str) and raw.strip() == KERB_PASS:
        # In the middle of the room the route search's kerb_pass leaves.
        return KERB_PASS
    number = _number(index, raw, key, True)
    assert number is not None
    if key in _WHOLE_KEYS:
        if not float(number).is_integer():
            raise ValueError(f"vertex {index}: {key} is a whole number, got {raw!r}")
        return int(number)
    return number


def _route_row(index: int, row: Any) -> dict[str, Any]:
    if isinstance(row, str):
        kind, pairs = route_tokens(index, row)
        mapping: dict[str, Any] = {"kind": kind}
        for key, value in pairs:
            mapping[key] = value
        row = mapping
    if not isinstance(row, Mapping):
        raise ValueError(f"vertex {index}: expected a mapping with a kind, got {row!r}")
    kind = str(row.get("kind", "")).strip()
    if kind not in ROUTE_ROW_FIELDS:
        raise ValueError(
            f"vertex {index}: kind must be one of {list(ROUTE_ROW_FIELDS)}, got {kind!r}"
        )
    cls, keys = ROUTE_ROW_FIELDS[kind]
    unknown = sorted(set(row) - {"kind", *keys})
    if kind in _NO_GAP and {"gap", "ref"} & set(unknown):
        raise ValueError(
            f"vertex {index}: a {kind} vertex takes no gap (a gap is measured "
            f"along the route, and {_NO_GAP[kind]})"
        )
    if unknown:
        raise ValueError(f"vertex {index}: a {kind} vertex does not take {unknown}")
    defaults = cls()
    out: dict[str, Any] = {"kind": kind}
    for key in keys:
        raw = row.get(key, getattr(defaults, key))
        out[key] = _route_value(index, kind, key, raw)
    try:
        cls(**{k: v for k, v in out.items() if k != "kind"})
    except (TypeError, ValueError) as exc:
        raise ValueError(f"vertex {index}: {exc}") from exc
    return out


def parse_route_vertices(value: Any) -> list[dict[str, Any]]:
    """Read route vertices from a document value or the editor's text.

    A list of mappings (``{kind: lane, ds: 10, d_lane: 1}``) or text with one
    vertex per line, ``kind key=value ...`` (commas allowed between pairs);
    blank lines and ``#`` comments are skipped and not counted.  Each row comes
    back as a mapping with its kind and every one of that kind's keys
    (:data:`ROUTE_ROW_FIELDS`), unstated keys at their defaults.

    Raises:
        ValueError: On a row that is not a route vertex, saying which and why.
    """
    if value is None:
        return []
    if isinstance(value, str):
        lines = [
            line.strip()
            for line in value.splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        return [_route_row(i, line) for i, line in enumerate(lines, start=1)]
    return [_route_row(i, row) for i, row in enumerate(_rows(value), start=1)]


def route_pose(row: Mapping[str, Any]) -> Any:
    """The route pose a parsed route vertex row names."""
    cls, keys = ROUTE_ROW_FIELDS[str(row["kind"])]
    return cls(**{key: row[key] for key in keys})


def format_route_vertices(rows: Any) -> str:
    """The editor's text for route *rows*: ``kind key=value ...``, defaults left out.

    Rows that do not parse come back as they are stored, as
    :func:`format_vertices` does.
    """
    if isinstance(rows, str):
        return rows
    try:
        parsed = parse_route_vertices(rows)
    except ValueError:
        return _raw_rows_text(rows, (), route=True)
    lines = []
    for row in parsed:
        cls, keys = ROUTE_ROW_FIELDS[row["kind"]]
        defaults = cls()
        cells = [row["kind"]]
        for key in keys:
            value = row[key]
            if value == getattr(defaults, key) and key not in _ALWAYS_WRITTEN.get(
                row["kind"], frozenset()
            ):
                continue
            cells.append(
                f"{key}={cell_text(value) if isinstance(value, float) else value}"
            )
        lines.append(" ".join(cells))
    return "\n".join(lines)


def route_trajectory_summary(value: Any) -> str:
    """One line saying what a route trajectory field holds."""
    try:
        rows = parse_route_vertices(value)
    except ValueError as exc:
        return str(exc)
    if not rows:
        return "no vertices"
    kinds = sorted({row["kind"] for row in rows})
    return f"{len(rows)} route vertices ({', '.join(kinds)})"


# ---------------------------------------------------------------------------
# What the builder calls
# ---------------------------------------------------------------------------


def _check_advance(name: str, gates: Mapping[int, "BaseCondition"], count: int) -> None:
    """Refuse a waypoint condition on a vertex the trajectory does not have,
    as :meth:`Trajectory.gated` does, rather than drop it (#2261).

    Raises:
        ValueError: ``<name>: no vertex <i> (it has <count>)``.
    """
    for index in gates:
        # An int, or a number that is one (numpy's integers, which look up
        # the same vertex); not a bool.
        try:
            position = None if isinstance(index, bool) else operator.index(index)
        except TypeError:
            position = None
        if position is None or not (0 <= position < count):
            raise ValueError(f"{name}: no vertex {index!r} (it has {count})")


def _speed_kmh(name: str, speed_kmh: Any) -> Optional[float]:
    """The ``lanelets`` source's *speed_kmh* read as the card's other fields
    are (a numeric string included), ``None`` left as it is; a negative or
    non-finite speed refused rather than read as untimed (#2608)."""
    if speed_kmh is None:
        return None
    speed = finite_number_setting(f"{name}: speed_kmh", speed_kmh, text=True)
    if speed < 0.0:
        raise ValueError(
            f"{name}: speed_kmh must not be negative, got {shown(speed_kmh)}"
        )
    return speed


def authored_trajectory(
    path_source: str,
    vertices: Any = None,
    lanelet_ids: Optional[Sequence[int]] = None,
    speed_kmh: Optional[float] = None,
    lateral_offset_m: float = 0.0,
    name: str = "trajectory",
    relative_vertices: Any = None,
    reference_entity: Optional[str] = None,
    advance: Optional[Mapping[int, "BaseCondition"]] = None,
    route_vertices: Any = None,
) -> Trajectory:
    """The trajectory a *Set Goal* card's written-out waypoints describe.

    Args:
        path_source: ``vertices``, ``lanelets``, ``relative_lane`` or
            ``route`` (see :data:`PATH_SOURCES`).
        vertices: The ``vertices`` source's rows (see :func:`parse_vertices`).
        lanelet_ids: The ``lanelets`` source's route, in driving order.
        speed_kmh: The ``lanelets`` source's speed, which times its vertices.
            ``None`` or zero leaves them untimed.
        lateral_offset_m: The ``lanelets`` source's offset from the
            centreline, positive to the left.
        name: What the trajectory is called.
        relative_vertices: The ``relative_lane`` source's rows (see
            :func:`parse_relative_vertices`).
        reference_entity: The ``relative_lane`` source's reference: the
            ``role_name`` of the entity its vertices are relative to, ``None``
            for the entity the action moves.
        advance: The card's waypoint conditions, by vertex index counted from
            0: what each of those vertices departs on, a time included.  Only
            for the sources whose vertices are written out.
        route_vertices: The ``route`` source's rows (see
            :func:`parse_route_vertices`).

    Raises:
        ValueError: On an unknown source, a source without what it needs, a
            ``speed_kmh`` that is no number, negative or not finite, a
            waypoint condition on a vertex the trajectory does not have, or a
            lanelet path through a lanelet the map does not have or one that
            does not start within 8 m of where the one before it ends.
    """
    gates = dict(advance or {})
    if path_source == "vertices":
        rows = parse_vertices(vertices)
        problems = vertex_problems(rows)
        if problems:
            raise ValueError(f"{name}: {problems[0]}")
        _check_advance(name, gates, len(rows))
        return Trajectory(
            name,
            [
                TrajectoryVertex(MapPose(x, y, yaw), gates.get(index))
                for index, (x, y, yaw) in enumerate(rows)
            ],
        )
    if path_source == "relative_lane":
        relative_rows = parse_relative_vertices(relative_vertices)
        problems = relative_vertex_problems(relative_rows)
        if problems:
            raise ValueError(f"{name}: {problems[0]}")
        _check_advance(name, gates, len(relative_rows))
        reference = reference_entity or None
        return Trajectory(
            name,
            [
                TrajectoryVertex(
                    RelativeLanePose(
                        ds=ds,
                        offset=offset,
                        d_lane=d_lane,
                        yaw=yaw,
                        entity_ref=reference,
                    ),
                    gates.get(index),
                )
                for index, (ds, offset, d_lane, yaw) in enumerate(relative_rows)
            ],
        )
    if path_source == "route":
        route_rows = parse_route_vertices(route_vertices)
        problems = vertex_problems(route_rows)
        if problems:
            raise ValueError(f"{name}: {problems[0]}")
        _check_advance(name, gates, len(route_rows))
        return Trajectory(
            name,
            [
                TrajectoryVertex(route_pose(row), gates.get(index))
                for index, row in enumerate(route_rows)
            ],
        )
    if path_source == "lanelets":
        if gates:
            raise ValueError(
                f"{name}: a lanelet path's vertices are generated, so they take "
                "no waypoint conditions"
            )
        return _lanelet_path(
            name,
            list(lanelet_ids or ()),
            _speed_kmh(name, speed_kmh),
            _field_float(f"{name}: lateral_offset_m", lateral_offset_m or 0.0),
        )
    raise ValueError(f"{name}: unknown path source {path_source!r}")


def authored_route(
    path_source: str,
    vertices: Any = None,
    lanelet_ids: Optional[Sequence[int]] = None,
    speed_kmh: Optional[float] = None,
    lateral_offset_m: float = 0.0,
    relative_vertices: Any = None,
    reference_entity: Optional[str] = None,
    advance: Optional[Mapping[int, "BaseCondition"]] = None,
    route_vertices: Any = None,
) -> Optional[Trajectory]:
    """The waypoints a *Set Goal* card writes out, as a trajectory; ``None``
    for a ``goal`` card, whose route is its goal and via lanelets.

    Raises:
        ValueError: As :func:`authored_trajectory`, and on waypoint
            conditions on a ``goal`` card, which writes no waypoints out.
    """
    if path_source == "goal":
        if advance:
            raise ValueError(
                "a route given as a goal and via lanelets writes no waypoints "
                "out to give conditions to"
            )
        return None
    return authored_trajectory(
        path_source,
        vertices=vertices,
        lanelet_ids=lanelet_ids,
        speed_kmh=speed_kmh,
        lateral_offset_m=lateral_offset_m,
        name="route",
        relative_vertices=relative_vertices,
        reference_entity=reference_entity,
        advance=advance,
        route_vertices=route_vertices,
    )


def authored_body_point(record: Any = None) -> Optional[tuple[float, float]]:
    """An Arrive Together card's reference point, ``{x, y}`` in a body's
    frame (x forward from its origin, y to its left), as the point
    ``(x, y)`` the action takes; ``None`` when unset (the body's origin).
    A coordinate left out is 0."""
    if record is None:
        return None
    x = record.get("x")
    y = record.get("y")
    return (0.0 if x is None else float(x), 0.0 if y is None else float(y))


def authored_optional_place(
    lanelet_id: Optional[int] = 0,
    s: Optional[float] = 0.0,
    route_vertex: Any = None,
) -> Any:
    """An Arrive Together card's place: as :func:`authored_place` takes it
    (a route pose, else *s* metres along lanelet *lanelet_id*), or ``None``
    when neither is given -- no route pose and no lanelet (0) -- for a card
    that finds its places where two paths cross.

    Raises:
        ValueError: For a ``route_pose`` of more than one vertex.
    """
    if not parse_route_vertices(route_vertex) and not lanelet_id:
        return None
    return authored_place(lanelet_id=lanelet_id, s=s, route_vertex=route_vertex)


def _one_place(rows: list[dict[str, Any]], what: str) -> Any:
    """The route pose of the one route vertex *rows* holds, ``None`` for none.

    Raises:
        ValueError: For more than one vertex, or a lane shift's bounds
            (``lateral_speed``, ``lateral_acceleration``): they shape a
            trajectory's stretch arriving at a vertex, and a place has none.
    """
    if len(rows) > 1:
        raise ValueError(f"{what} is one route vertex, got {len(rows)}")
    if not rows:
        return None
    row = rows[0]
    given = [key for key in _LANE_SHIFT_KEYS if row.get(key) is not None]
    if given:
        raise ValueError(
            f"{what} takes no {' or '.join(given)}: a lane shift's bounds "
            "shape the stretch of a trajectory arriving at a vertex, and a "
            "place has none"
        )
    return route_pose(row)


def authored_route_pose(route_vertex: Any = None) -> Any:
    """A card's optional ``route_pose`` on its own (a construction zone's):
    the route pose its one route vertex names, or ``None`` for an empty field.

    Raises:
        ValueError: For a ``route_pose`` of more than one vertex, or one
            with a lane shift's bounds.
    """
    return _one_place(parse_route_vertices(route_vertex), "a route pose")


#: The keys of a ``relative_to`` record that place it in the reference
#: entity's frame, and those that place it along its lane (#4525).
RELATIVE_FRAME_KEYS: tuple[str, ...] = ("dx", "dy")
RELATIVE_LANE_KEYS: tuple[str, ...] = ("d_lane", "ds", "offset")


def relative_to_form(record: Mapping[str, Any]) -> str:
    """Which form a ``relative_to`` record is written in: ``"lane"`` with any
    of ``d_lane``, ``ds``, ``offset``; else ``"frame"`` (``dx``, ``dy``, or
    none: at the entity itself).

    Raises:
        ValueError: For a record that gives keys of both forms.
    """
    frame = [key for key in RELATIVE_FRAME_KEYS if record.get(key) is not None]
    lane = [key for key in RELATIVE_LANE_KEYS if record.get(key) is not None]
    if frame and lane:
        raise ValueError(
            "relative_to is in the entity's frame (dx, dy) or along its lane "
            f"(d_lane, ds, offset), not both: it gives {frame + lane}"
        )
    return "lane" if lane else "frame"


def authored_relative_to(record: Any = None) -> Any:
    """A ``spawn`` or ``teleport`` card's ``relative_to``: a place against
    where the entity it names is when the action fires; ``None`` when unset.

    ``{entity, dx, dy, dyaw}`` is a
    :class:`~.relative_to.RelativeObjectPose` in the entity's frame (``dx``
    ahead, ``dy`` to its left, m; turned ``dyaw`` rad from its heading,
    counter-clockwise); ``{entity, d_lane, ds, offset, dyaw}`` a
    :class:`~.model.RelativeLanePose` along its lane (``ds`` m on along it,
    ``d_lane`` lanes across, +1 left; ``offset`` m left of that lane's
    centre; turned ``dyaw`` from the lane).  A key left out is 0 (``dyaw``:
    the entity's heading, or along the lane).

    Raises:
        ValueError: For a record with no entity, keys of both forms, or a
            value that is no finite number (``d_lane`` no whole one).
    """
    from .relative_to import RelativeObjectPose  # noqa: PLC0415

    if record is None:
        return None
    entity = record.get("entity")
    if entity is None or not str(entity).strip():
        raise ValueError("relative_to names no entity")
    yaw = record.get("dyaw")
    dyaw = None if yaw is None else _field_float("relative_to.dyaw", yaw)

    def number(key: str) -> float:
        value = record.get(key)
        return 0.0 if value is None else _field_float(f"relative_to.{key}", value)

    if relative_to_form(record) == "lane":
        d_lane = record.get("d_lane")
        return RelativeLanePose(
            ds=number("ds"),
            offset=number("offset"),
            d_lane=0 if d_lane is None else _field_int("relative_to.d_lane", d_lane),
            yaw=dyaw,
            entity_ref=str(entity),
        )
    return RelativeObjectPose(
        dx=number("dx"), dy=number("dy"), yaw=dyaw, entity_ref=str(entity)
    )


def authored_place(
    lanelet_id: Optional[int] = 0,
    s: Optional[float] = 0.0,
    t: Optional[float] = 0.0,
    heading: Optional[float] = 0.0,
    route_vertex: Any = None,
    relative_to: Any = None,
) -> Any:
    """A ``spawn``, ``teleport`` or ``place_clear`` card's place: the place
    against another entity its ``relative_to`` names
    (:func:`authored_relative_to`), resolved when the action fires; else the
    route pose its ``route_pose`` names (one route vertex, as a
    ``route_vertices`` row), placed on the scenario's route when it is used;
    else *s* metres along lanelet *lanelet_id*, *t* off its centreline,
    turned *heading*.

    Raises:
        ValueError: For a ``route_pose`` of more than one vertex, or one
            with a lane shift's bounds; a ``relative_to`` that
            :func:`authored_relative_to` refuses.
    """
    from ..coordinate.poses import Lanelet2Pose  # noqa: PLC0415

    relative = authored_relative_to(relative_to)
    if relative is not None:
        return relative
    place = _one_place(parse_route_vertices(route_vertex), "a place")
    if place is not None:
        return place
    return Lanelet2Pose(
        lanelet_id=_field_int("lanelet_id", lanelet_id or 0),
        s=_field_float("s", s or 0.0),
        t=_field_float("t", t or 0.0),
        heading=_field_float("heading", heading or 0.0),
    )
