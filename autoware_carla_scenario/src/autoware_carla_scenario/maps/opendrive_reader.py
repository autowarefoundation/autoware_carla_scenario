"""A road's reference line and elevation, read from its OpenDRIVE XML.

What the framework takes of an OpenDRIVE road's geometry is its reference
line, sampled, with the elevation at each sample (#3876): the ``(s, t)``
projection, the lane offset, the lane widths and the links are worked out
from the XML by :mod:`.road_network`.  This module evaluates the two parts of
a ``<road>`` that define that line, with numpy alone:

* ``<planView>``: ``<line>``, ``<arc>``, ``<spiral>`` (an Euler spiral,
  integrated by Gauss-Legendre quadrature), ``<paramPoly3>`` (``pRange``
  ``normalized`` or ``arcLength``) and the deprecated ``<poly3>``, each
  sampled by arc length;
* ``<elevationProfile>``: its cubic ``<elevation>`` records.

Every number of those two parts is checked as it is read: a value that is not
finite (``inf``, ``nan``, ``1e400``) refuses the road, and so does a geometry
that starts or runs beyond :data:`ROAD_LENGTH_LIMIT_M` (#4093).
:func:`check_road` does that alone, without sampling, so a map loader can
refuse a bad map before any road is sampled.

:func:`sample_road` samples a road every :data:`RESOLUTION` metres or less, at
least twice however short it is, evaluating all of a road's geometries of one
kind together.  The document is not repaired first: no geometry here depends
on lane sections or lane links.

:func:`cubic_records` and :func:`evaluate_cubics` read and evaluate any of
OpenDRIVE's ``a + b·ds + c·ds² + d·ds³`` records: the elevation here, lane
widths and lane offsets in :mod:`.road_network`.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Optional

import numpy as np
import numpy.typing as npt

from ..utils.polyline import arc_lengths_2d

if TYPE_CHECKING:
    from lxml import etree

__all__ = [
    "RESOLUTION",
    "ROAD_LENGTH_LIMIT_M",
    "check_road",
    "cubic_records",
    "evaluate_cubics",
    "sample_road",
]

#: The longest step (m) between two samples of a reference line.
RESOLUTION = 0.1

#: The farthest (m) a road's plan view may reach: no ``<geometry>`` starts
#: farther than this from ``s = 0`` or is longer, and no road's geometries
#: span more, end to end.  The longest real OpenDRIVE roads are tens of
#: kilometres, so a road past a thousand kilometres is a broken map (a typo,
#: an exporter's overflow): refused when it is read, not sampled into ten
#: samples a metre, which for a length of ``1e8`` is gigabytes (#4093).
ROAD_LENGTH_LIMIT_M = 1e6

#: The most samples :func:`sample_road` takes of a road at :data:`RESOLUTION`:
#: those of a road :data:`ROAD_LENGTH_LIMIT_M` long.
_MAX_SAMPLES = math.ceil(ROAD_LENGTH_LIMIT_M / RESOLUTION) + 1

_Array = npt.NDArray[np.float64]

#: The longest stretch of a spiral (m) one Gauss-Legendre rule integrates.
_SPIRAL_PIECE = 1.0
#: Gauss-Legendre nodes and weights on ``[-1, 1]``, exact for polynomials of
#: degree up to 15: over a metre of any road spiral, the heading's cosine and
#: sine are integrated far below a micrometre.
_GAUSS_NODES, _GAUSS_WEIGHTS = np.polynomial.legendre.leggauss(8)

#: How many steps of the table a polynomial geometry's parameter is looked up
#: by arc length in make one sampling step.
_ARC_TABLE_STEPS_PER_SAMPLE = 4
#: The fewest steps of that table.
_ARC_TABLE_MIN_STEPS = 64

#: The kinds of ``<geometry>``, numbered by position.
_KINDS = ("line", "arc", "spiral", "paramPoly3", "poly3")
_ARC, _SPIRAL, _PARAM_POLY3, _POLY3 = 1, 2, 3, 4
#: Each kind's parameters in the order they are kept, with the value a missing
#: one takes (``None``: it must be there).  A ``paramPoly3`` keeps one more,
#: 1 where its ``pRange`` is ``arcLength``.
_PARAMETERS: dict[str, tuple[tuple[str, Optional[str]], ...]] = {
    "line": (),
    "arc": (("curvature", None),),
    "spiral": (("curvStart", None), ("curvEnd", None)),
    "paramPoly3": tuple(
        (name, "0") for name in ("aU", "bU", "cU", "dU", "aV", "bV", "cV", "dV")
    ),
    "poly3": tuple((name, "0") for name in "abcd"),
}
_PARAMETER_COUNT = 9


def cubic_records(
    elements: Iterable[etree._Element],
    starts: Sequence[str],
    coefficient_default: Optional[str] = None,
) -> _Array:
    """The cubic records *elements*, ``(N, 5)``, in the document's order: where
    each starts (its first attribute of *starts* it has, else 0), then its
    ``a``, ``b``, ``c`` and ``d``.

    Raises:
        KeyError: If a coefficient is missing and *coefficient_default* is
            ``None``.
    """
    rows = []
    for element in elements:
        attrib = element.attrib
        start = next((attrib[name] for name in starts if name in attrib), "0")
        if coefficient_default is None:
            coefficients = [attrib[name] for name in "abcd"]
        else:
            coefficients = [attrib.get(name, coefficient_default) for name in "abcd"]
        rows.append([float(start), *map(float, coefficients)])
    return np.array(rows, dtype=np.float64).reshape(-1, 5)


def evaluate_cubics(records: _Array, s: npt.ArrayLike, *, hold_first: bool) -> _Array:
    """*records* (:func:`cubic_records`) at each *s*: the record in force there,
    the last one before the first that starts after *s* -- for records in
    order, the last starting at or before it.  Before any starts, the first
    (*hold_first*) or 0; 0 without records."""
    s = np.asarray(s, dtype=np.float64).reshape(-1)
    if len(records) == 0:
        return np.zeros_like(s)
    # The first record starting after s is the first whose running maximum of
    # starts is past s, so a search on that running maximum finds it.
    reached = np.maximum.accumulate(records[:, 0])
    index = np.searchsorted(reached, s, side="right") - 1
    start, a, b, c, d = records[np.clip(index, 0, None)].T
    ds = s - start
    value = a + b * ds + c * ds**2 + d * ds**3
    if not hold_first:
        value[index < 0] = 0.0
    return value


def _attr(
    attrib: etree._Attrib, tag: str, name: str, default: Optional[str] = None
) -> float:
    """The attribute *name* of a ``<tag>``, a finite number.

    Raises:
        ValueError: If it is missing and has no *default*, is not a number, or
            is not finite.
    """
    value = attrib.get(name, default)
    if value is None:
        raise ValueError(f"<{tag}> has no {name!r} attribute")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"<{tag}> {name}={value!r} is not a finite number")
    return number


def _geometry_row(element: etree._Element) -> tuple[list[float], int, list[float]]:
    """``([s, x, y, hdg, length], kind, parameters)`` of one ``<geometry>``.

    Raises:
        ValueError: If it holds other than one known shape, a number of it or
            of its shape is missing, not a number or not finite, or it starts
            or runs beyond :data:`ROAD_LENGTH_LIMIT_M`.
    """
    attrib = element.attrib
    shapes = [child for child in element if isinstance(child.tag, str)]
    if len(shapes) != 1:
        raise ValueError(
            f"a <geometry> holds one shape, this one {[k.tag for k in shapes]}"
        )
    (shape,) = shapes
    tag = str(shape.tag)
    if tag not in _PARAMETERS:
        raise ValueError(f"unknown <geometry> shape <{tag}>")
    row = [
        _attr(attrib, "geometry", "s", "0"),
        _attr(attrib, "geometry", "x"),
        _attr(attrib, "geometry", "y"),
        _attr(attrib, "geometry", "hdg"),
        max(_attr(attrib, "geometry", "length"), 0.0),
    ]
    for name, value in (("s", abs(row[0])), ("length", row[4])):
        if value > ROAD_LENGTH_LIMIT_M:
            raise ValueError(
                f"<geometry> {name}={attrib.get(name)!r} is beyond "
                f"{ROAD_LENGTH_LIMIT_M:g} m (ROAD_LENGTH_LIMIT_M)"
            )
    parameters = [
        _attr(shape.attrib, tag, name, default) for name, default in _PARAMETERS[tag]
    ]
    if tag == "paramPoly3":
        parameters.append(float(shape.get("pRange", "normalized") == "arcLength"))
    return row, _KINDS.index(tag), parameters


def _geometries(
    road: etree._Element,
) -> tuple[list[list[float]], list[int], list[list[float]]]:
    """Every ``<planView>/<geometry>`` of *road*, in the document's order:
    their rows, kinds and parameters (:func:`_geometry_row`), the parameters
    padded to :data:`_PARAMETER_COUNT`; empty when the road has none.

    Raises:
        ValueError: ``OpenDRIVE road ...``, if a geometry cannot be read
            (:func:`_geometry_row`), or the geometries span more than
            :data:`ROAD_LENGTH_LIMIT_M` from the first's start to the farthest
            end.
    """
    rows: list[list[float]] = []
    kinds: list[int] = []
    parameters: list[list[float]] = []
    for element in road.findall("planView/geometry"):
        try:
            row, kind, values = _geometry_row(element)
        except ValueError as error:
            raise ValueError(f"OpenDRIVE road {road.get('id')!r}: {error}") from error
        rows.append(row)
        kinds.append(kind)
        parameters.append(values + [0.0] * (_PARAMETER_COUNT - len(values)))
    if rows:
        span = max(row[0] + row[4] for row in rows) - min(row[0] for row in rows)
        if span > ROAD_LENGTH_LIMIT_M:
            raise ValueError(
                f"OpenDRIVE road {road.get('id')!r}: its <planView> spans "
                f"{span:g} m, beyond {ROAD_LENGTH_LIMIT_M:g} m (ROAD_LENGTH_LIMIT_M)"
            )
    return rows, kinds, parameters


class _PlanView:
    """A road's ``<planView>`` geometries as arrays, by where they start.

    Raises:
        ValueError: If the road has no ``<planView>/<geometry>``, or one cannot
            be read (:func:`_geometries`).
    """

    def __init__(self, road: etree._Element) -> None:
        rows, kinds, parameters = _geometries(road)
        if not rows:
            raise ValueError(
                f"OpenDRIVE road {road.get('id')!r} has no <planView>/<geometry>"
            )
        order = np.argsort([row[0] for row in rows], kind="stable")
        self.s, self.x, self.y, self.hdg, self.length = np.array(rows)[order].T
        self.kind = np.array(kinds)[order]
        self.parameters = np.array(parameters, dtype=np.float64)[order]

    @property
    def start(self) -> float:
        """Where the first geometry starts (m)."""
        return float(self.s[0])

    @property
    def end(self) -> float:
        """Where the last geometry ends (m)."""
        return float(np.max(self.s + self.length))

    def at(self, s: _Array, resolution: float = RESOLUTION) -> _Array:
        """The points ``(N, 2)`` at each *s*, ascending, each held to the
        geometry it falls on: the last starting at or before it, the first
        before any starts.  A polynomial geometry's arc-length table is a
        quarter of *resolution* fine."""
        # Each geometry's samples are a contiguous run of the sorted s; of
        # geometries starting together, the last takes them.
        bounds = np.searchsorted(s, self.s, side="left")
        bounds[0] = 0
        counts = np.diff(np.append(bounds, len(s)))
        owner = np.repeat(np.arange(len(self.s)), counts)
        ds = np.clip(s - self.s[owner], 0.0, self.length[owner])
        u = ds.copy()
        v = np.zeros_like(ds)
        kind = self.kind[owner]

        arc = kind == _ARC
        if arc.any():
            u[arc], v[arc] = _arc(self.parameters[owner[arc], 0], ds[arc])
        for index in np.flatnonzero(self.kind == _SPIRAL):
            run = slice(bounds[index], bounds[index] + counts[index])
            curv_start, curv_end = self.parameters[index, :2]
            u[run], v[run] = _spiral(
                float(curv_start), float(curv_end), float(self.length[index]), ds[run]
            )
        polynomial = (kind == _PARAM_POLY3) | (kind == _POLY3)
        if polynomial.any():
            u[polynomial], v[polynomial] = self._polynomials(
                owner[polynomial], ds[polynomial], resolution
            )

        cos, sin = np.cos(self.hdg[owner]), np.sin(self.hdg[owner])
        return np.column_stack(
            [self.x[owner] + u * cos - v * sin, self.y[owner] + u * sin + v * cos]
        )

    def _polynomials(
        self, owner: npt.NDArray[np.intp], ds: _Array, resolution: float
    ) -> tuple[_Array, _Array]:
        """``(u, v)`` at each arc length *ds* along its polynomial geometry
        *owner*: every such geometry's parameter tabled by its own arc length
        at once, then looked up for every sample in one interpolation.

        A ``paramPoly3``'s arc length is stretched to its geometry's length, so
        it ends where its parameter does; a ``poly3``'s parameter ``u`` runs as
        far as the arc length takes it, never past the length."""
        geometries, local = np.unique(owner, return_inverse=True)
        length = self.length[geometries]
        parameters = self.parameters[geometries]
        param_poly3 = self.kind[geometries] == _PARAM_POLY3
        normalized = param_poly3 & (parameters[:, 8] == 0.0)
        upper = np.where(normalized, 1.0, length)
        steps = np.maximum(
            _ARC_TABLE_MIN_STEPS,
            np.ceil(length * _ARC_TABLE_STEPS_PER_SAMPLE / resolution),
        ).astype(np.intp)
        # Each geometry's table of steps + 1 parameter values, end to end.
        table = np.repeat(np.arange(len(geometries)), steps + 1)
        first = np.concatenate([[0], np.cumsum(steps + 1)[:-1]])
        last = first + steps
        p = upper[table] * (np.arange(len(table)) - first[table]) / steps[table]
        arc = arc_lengths_2d(
            np.column_stack(_polynomial_uv(param_poly3[table], parameters[table], p))
        )
        # Each table's own arc length: the running length over all the tables,
        # less where its table starts, which drops the step between tables.
        arc -= arc[first][table]
        total = arc[last]
        stretch = np.ones_like(total)
        scaled = param_poly3 & (total > 0.0)
        stretch[scaled] = length[scaled] / total[scaled]
        arc *= stretch[table]
        # The tables laid apart along one axis, so one interpolation serves all.
        offset = np.concatenate([[0.0], np.cumsum(arc[last] + 1.0)[:-1]])
        p_at = np.interp(ds + offset[local], arc + offset[table], p)
        return _polynomial_uv(param_poly3[local], parameters[local], p_at)


def _polynomial_uv(
    param_poly3: npt.NDArray[np.bool_], parameters: _Array, p: _Array
) -> tuple[_Array, _Array]:
    """``(u, v)`` at parameter *p*: a ``paramPoly3``'s two cubics, or a
    ``poly3``'s ``u`` and its cubic."""
    c = parameters
    first_cubic = c[:, 0] + p * (c[:, 1] + p * (c[:, 2] + p * c[:, 3]))
    u = np.where(param_poly3, first_cubic, p)
    v = np.where(
        param_poly3, c[:, 4] + p * (c[:, 5] + p * (c[:, 6] + p * c[:, 7])), first_cubic
    )
    return u, v


def _arc(curvature: _Array, ds: _Array) -> tuple[_Array, _Array]:
    """``(u, v)`` along circles of *curvature*, a line where it is 0."""
    straight = curvature == 0.0
    k = np.where(straight, 1.0, curvature)
    angle = curvature * ds
    # 2·sin²(a/2) is 1 - cos(a), without cancelling at small angles.
    u = np.where(straight, ds, np.sin(angle) / k)
    v = np.where(straight, 0.0, 2.0 * np.sin(0.5 * angle) ** 2 / k)
    return u, v


def _spiral(
    curv_start: float, curv_end: float, length: float, ds: _Array
) -> tuple[_Array, _Array]:
    """``(u, v)`` along an Euler spiral: the heading turns by
    ``k0·ds + c·ds²/2``, its curvature changing at the rate ``c`` from
    *curv_start* to *curv_end*."""
    if curv_start == curv_end or length <= 0.0:
        return _arc(np.full_like(ds, curv_start), ds)
    rate = (curv_end - curv_start) / length
    # Integrate (cos θ, sin θ) over pieces of at most _SPIRAL_PIECE between the
    # sorted samples, then add the pieces up to each sample.
    reach = float(np.max(ds)) if ds.size else 0.0
    edges = np.union1d(np.append(np.arange(0.0, reach, _SPIRAL_PIECE), 0.0), ds)
    start, end = edges[:-1], edges[1:]
    half = 0.5 * (end - start)
    u = (0.5 * (start + end))[:, None] + half[:, None] * _GAUSS_NODES
    heading = curv_start * u + 0.5 * rate * u * u
    pieces = (
        np.column_stack(
            [np.cos(heading) @ _GAUSS_WEIGHTS, np.sin(heading) @ _GAUSS_WEIGHTS]
        )
        * half[:, None]
    )
    at_edges = np.vstack([np.zeros((1, 2)), np.cumsum(pieces, axis=0)])
    uv = at_edges[np.searchsorted(edges, ds)]
    return uv[:, 0], uv[:, 1]


def _plan_view_at(road: etree._Element, s: npt.ArrayLike) -> _Array:
    """The points ``(N, 2)`` of *road*'s reference line at each *s* (m), in any
    order, each held to the geometry it falls on.

    Raises:
        ValueError: If the road has no ``<planView>/<geometry>``, or one cannot
            be read.
    """
    s = np.asarray(s, dtype=np.float64).reshape(-1)
    order = np.argsort(s, kind="stable")
    xy = np.empty((len(s), 2))
    xy[order] = _PlanView(road).at(s[order])
    return xy


def _elevation_records(road: etree._Element) -> _Array:
    """*road*'s ``<elevation>`` records (:func:`cubic_records`) by where they
    start (``s``, else ``sOffset``; a missing coefficient is 0).

    Raises:
        ValueError: ``OpenDRIVE road ...``, if a number of one is not a number
            or not finite.
    """
    try:
        records = cubic_records(
            road.findall("elevationProfile/elevation"), ("s", "sOffset"), "0"
        )
    except ValueError as error:
        raise ValueError(
            f"OpenDRIVE road {road.get('id')!r}: <elevation> {error}"
        ) from error
    if not np.isfinite(records).all():
        raise ValueError(
            f"OpenDRIVE road {road.get('id')!r}: an <elevation> record is not finite"
        )
    return records[np.argsort(records[:, 0], kind="stable")]


def _elevation_at(road: etree._Element, s: npt.ArrayLike) -> _Array:
    """*road*'s elevation (m) at each *s* (m): its ``<elevation>`` records
    (:func:`_elevation_records`), the one in force at *s* (the first, before
    any starts), 0 without one."""
    return evaluate_cubics(_elevation_records(road), s, hold_first=True)


def check_road(road: etree._Element) -> None:
    """Read every number :func:`sample_road` reads of *road* -- its
    geometries' and their shapes', its elevation records' -- without
    sampling it, so a map is refused when it is loaded rather than on the
    first measurement that samples the road (#4093).  A road without
    geometry passes: :func:`sample_road` refuses it.

    Raises:
        ValueError: ``OpenDRIVE road ...``, if one is not a finite number, or
            a geometry starts, runs or the plan view spans beyond
            :data:`ROAD_LENGTH_LIMIT_M`.
    """
    _geometries(road)
    _elevation_records(road)


def sample_road(
    road: etree._Element, resolution: float = RESOLUTION
) -> tuple[_Array, _Array]:
    """*road*'s reference line sampled every *resolution* metres or less from
    where its plan view starts to where it ends, and the elevation at each
    sample: ``(xy (N, 2), z (N,))``, ``N >= 2``.  A road of zero length is
    two samples at the same point.  No more samples are taken than of a road
    :data:`ROAD_LENGTH_LIMIT_M` long at :data:`RESOLUTION`.

    Raises:
        ValueError: If the road has no ``<planView>/<geometry>``, a number it
            is sampled from cannot be read, is not finite or is beyond its
            bound (:func:`check_road`), or the road would take more samples
            than that.
    """
    plan_view = _PlanView(road)
    start, end = plan_view.start, plan_view.end
    count = max(math.ceil((end - start) / resolution), 1) + 1
    if count > _MAX_SAMPLES:
        raise ValueError(
            f"OpenDRIVE road {road.get('id')!r}: {count} samples at {resolution:g} m, "
            f"more than the {_MAX_SAMPLES} of a road {ROAD_LENGTH_LIMIT_M:g} m long"
        )
    s = np.linspace(start, end, count, dtype=np.float64)
    return plan_view.at(s, resolution), _elevation_at(road, s)
