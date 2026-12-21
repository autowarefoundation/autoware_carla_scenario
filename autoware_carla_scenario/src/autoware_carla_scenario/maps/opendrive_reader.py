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

:func:`sample_road` samples a road every :data:`RESOLUTION` metres or less, at
least twice however short it is.  The document is not repaired first: no
geometry here depends on lane sections or lane links.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from lxml import etree

__all__ = ["RESOLUTION", "elevation_at", "plan_view_at", "sample_road"]

#: The longest step (m) between two samples of a reference line.
RESOLUTION = 0.1

_Array = npt.NDArray[np.float64]

#: A geometry's shape in its own frame: ``(u, v)`` at each arc length ``ds``
#: (m) from its start, ``u`` along its start heading, ``v`` left of it.
_Shape = Callable[[_Array], tuple[_Array, _Array]]

#: The longest stretch of a spiral (m) one Gauss-Legendre rule integrates.
_SPIRAL_PIECE = 1.0
#: Gauss-Legendre nodes and weights on ``[-1, 1]``, exact for polynomials of
#: degree up to 15: over a metre of any road spiral, the heading's cosine and
#: sine are integrated far below a micrometre.
_GAUSS_NODES, _GAUSS_WEIGHTS = np.polynomial.legendre.leggauss(8)

#: The longest step (m) of the table a polynomial geometry's parameter is
#: looked up by arc length in.
_ARC_TABLE_STEP = 0.01
#: The fewest steps of that table.
_ARC_TABLE_MIN_STEPS = 64


class _Geometry(NamedTuple):
    """One ``<geometry>`` of a plan view."""

    #: Where along the road it starts (m).
    s: float
    x: float
    y: float
    #: Its start heading (rad).
    hdg: float
    #: Its length (m).
    length: float
    shape: _Shape


def _attr(element: etree._Element, name: str, default: str | None = None) -> float:
    value = element.get(name, default)
    if value is None:
        raise ValueError(f"<{element.tag}> has no {name!r} attribute")
    return float(value)


def _line(ds: _Array) -> tuple[_Array, _Array]:
    return ds, np.zeros_like(ds)


def _arc(curvature: float) -> _Shape:
    if curvature == 0.0:
        return _line

    def shape(ds: _Array) -> tuple[_Array, _Array]:
        angle = curvature * ds
        # 2·sin²(a/2) is 1 - cos(a), without cancelling at small angles.
        return (
            np.sin(angle) / curvature,
            2.0 * np.sin(0.5 * angle) ** 2 / curvature,
        )

    return shape


def _spiral(curv_start: float, curv_end: float, length: float) -> _Shape:
    """An Euler spiral: the heading turns by ``k0·ds + c·ds²/2``, its
    curvature changing at the rate ``c`` from *curv_start* to *curv_end*."""
    if curv_start == curv_end or length <= 0.0:
        return _arc(curv_start)
    rate = (curv_end - curv_start) / length

    def shape(ds: _Array) -> tuple[_Array, _Array]:
        # Integrate (cos θ, sin θ) over pieces of at most _SPIRAL_PIECE
        # between the sorted samples, then add the pieces up to each sample.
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

    return shape


def _by_arc_length(
    curve: Callable[[_Array], tuple[_Array, _Array]],
    upper: float,
    length: float,
    scale: bool,
) -> _Shape:
    """*curve*, a polynomial in its parameter on ``[0, upper]``, sampled by arc
    length: the parameter at each ``ds`` is looked up in a table of the
    curve's own arc length.  *scale* stretches that arc length to the
    geometry's *length*, so the geometry ends where its parameter does
    (``paramPoly3``); otherwise ``ds`` is the curve's arc length as it is
    (``poly3``, whose parameter ``u`` runs as far as the arc length takes it,
    never past *length*)."""
    steps = max(_ARC_TABLE_MIN_STEPS, math.ceil(length / _ARC_TABLE_STEP))
    table = np.linspace(0.0, upper, steps + 1, dtype=np.float64)
    us, vs = curve(table)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(us), np.diff(vs)))])
    if scale and arc[-1] > 0.0:
        arc *= length / arc[-1]

    def shape(ds: _Array) -> tuple[_Array, _Array]:
        return curve(np.interp(ds, arc, table))

    return shape


def _param_poly3(element: etree._Element, length: float) -> _Shape:
    au, bu, cu, du, av, bv, cv, dv = (
        _attr(element, name, "0")
        for name in ("aU", "bU", "cU", "dU", "aV", "bV", "cV", "dV")
    )
    normalized = element.get("pRange", "normalized") == "normalized"

    def curve(p: _Array) -> tuple[_Array, _Array]:
        return (
            au + p * (bu + p * (cu + p * du)),
            av + p * (bv + p * (cv + p * dv)),
        )

    return _by_arc_length(curve, 1.0 if normalized else length, length, scale=True)


def _poly3(element: etree._Element, length: float) -> _Shape:
    a, b, c, d = (_attr(element, name, "0") for name in "abcd")

    def curve(u: _Array) -> tuple[_Array, _Array]:
        return u, a + u * (b + u * (c + u * d))

    return _by_arc_length(curve, length, length, scale=False)


def _shape(geometry: etree._Element, length: float) -> _Shape:
    """The shape of the one element *geometry* holds."""
    kinds = [child for child in geometry if isinstance(child.tag, str)]
    if len(kinds) != 1:
        raise ValueError(
            f"a <geometry> holds one shape, this one {[k.tag for k in kinds]}"
        )
    (kind,) = kinds
    if kind.tag == "line":
        return _line
    if kind.tag == "arc":
        return _arc(_attr(kind, "curvature"))
    if kind.tag == "spiral":
        return _spiral(_attr(kind, "curvStart"), _attr(kind, "curvEnd"), length)
    if kind.tag == "paramPoly3":
        return _param_poly3(kind, length)
    if kind.tag == "poly3":
        return _poly3(kind, length)
    raise ValueError(f"unknown <geometry> shape <{kind.tag}>")


def _geometries(road: etree._Element) -> list[_Geometry]:
    """*road*'s ``<planView>`` geometries, by where they start.

    Raises:
        ValueError: If it has none, or one cannot be read.
    """
    geometries: list[_Geometry] = []
    for element in road.findall("planView/geometry"):
        try:
            length = max(_attr(element, "length"), 0.0)
            geometries.append(
                _Geometry(
                    _attr(element, "s", "0"),
                    _attr(element, "x"),
                    _attr(element, "y"),
                    _attr(element, "hdg"),
                    length,
                    _shape(element, length),
                )
            )
        except ValueError as error:
            raise ValueError(f"OpenDRIVE road {road.get('id')!r}: {error}") from error
    if not geometries:
        raise ValueError(
            f"OpenDRIVE road {road.get('id')!r} has no <planView>/<geometry>"
        )
    geometries.sort(key=lambda geometry: geometry.s)
    return geometries


def _plan_view_at(geometries: list[_Geometry], s: _Array) -> _Array:
    starts = np.array([geometry.s for geometry in geometries])
    # Each s on the last geometry starting at or before it (the first before
    # any starts), held to that geometry's ends.
    owner = np.clip(np.searchsorted(starts, s, side="right") - 1, 0, None)
    xy = np.empty((len(s), 2))
    for index in np.unique(owner):
        geometry = geometries[index]
        mask = owner == index
        ds = np.clip(s[mask] - geometry.s, 0.0, geometry.length)
        u, v = geometry.shape(ds)
        cos, sin = math.cos(geometry.hdg), math.sin(geometry.hdg)
        xy[mask, 0] = geometry.x + u * cos - v * sin
        xy[mask, 1] = geometry.y + u * sin + v * cos
    return xy


def plan_view_at(road: etree._Element, s: npt.ArrayLike) -> _Array:
    """The points ``(N, 2)`` of *road*'s reference line at each *s* (m), each
    held to the geometry it falls on.

    Raises:
        ValueError: If the road has no ``<planView>/<geometry>``, or one cannot
            be read.
    """
    return _plan_view_at(_geometries(road), np.asarray(s, dtype=np.float64).reshape(-1))


def elevation_at(road: etree._Element, s: npt.ArrayLike) -> _Array:
    """*road*'s elevation (m) at each *s* (m): the ``<elevation>`` record in
    force there (the first, before any starts), 0 without one."""
    s = np.asarray(s, dtype=np.float64).reshape(-1)
    records = sorted(
        (
            (
                _attr(element, "s", element.get("sOffset", "0")),
                *(_attr(element, name, "0") for name in "abcd"),
            )
            for element in road.findall("elevationProfile/elevation")
        ),
        key=lambda record: record[0],
    )
    if not records:
        return np.zeros_like(s)
    table = np.array(records)
    index = np.clip(np.searchsorted(table[:, 0], s, side="right") - 1, 0, None)
    start, a, b, c, d = table[index].T
    ds = s - start
    return a + ds * (b + ds * (c + ds * d))


def sample_road(
    road: etree._Element, resolution: float = RESOLUTION
) -> tuple[_Array, _Array]:
    """*road*'s reference line sampled every *resolution* metres or less from
    where its plan view starts to where it ends, and the elevation at each
    sample: ``(xy (N, 2), z (N,))``, ``N >= 2``.  A road of zero length is
    two samples at the same point.

    Raises:
        ValueError: If the road has no ``<planView>/<geometry>``, or one cannot
            be read.
    """
    geometries = _geometries(road)
    start = geometries[0].s
    end = max(geometry.s + geometry.length for geometry in geometries)
    count = max(math.ceil((end - start) / resolution), 1) + 1
    s = np.linspace(start, end, count, dtype=np.float64)
    return _plan_view_at(geometries, s), elevation_at(road, s)
