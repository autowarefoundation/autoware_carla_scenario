"""The polyline geometry of a live T4Scene's route (``t4_scene._route_geometry``).

``_old_resample()``, ``_old_segment_distance()``,
``_old_segment_distance_dense()``, ``_old_unit_tangents()`` and the ``_OLD_*``
constants below are ``t4_scene/route.py``'s ``_resample()``,
``_segment_distance()``, ``_segment_distance_dense()``, ``_unit_tangents()``,
``_STATIONS`` and ``_DISTANCE_BLOCK`` as they were before they moved into the
library check, copied verbatim but for their names.  What
``t4_scene._route_geometry`` has now -- and ``t4_scene.route`` re-exports --
must answer the same, bit for bit, dtype and shape included.  The only change
in the code is the arc length's leading ``0`` written as an array, which
Codon needs, and the annotations.
"""

from __future__ import annotations

import random

import numpy as np
import numpy.typing as npt
import pytest

from autoware_carla_scenario.t4_scene import _route_geometry as geometry
from autoware_carla_scenario.t4_scene import route

# -- the oracle: t4_scene/route.py as it was -----------------------------------

#: Stations of a resampled centreline (T4's ``POINTS_PER_LANELET``).
_OLD_STATIONS = 20
#: Elements of one ``[points, lanelets, segments]`` block of
#: :func:`_segment_distance`: its ``[..., 2]`` float64 temporaries are about
#: 16 MB each, whatever the drive's length.
_OLD_DISTANCE_BLOCK = 1 << 20


def _old_resample(points: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """*points* at :data:`_STATIONS` stations of equal arc length; a degenerate
    polyline repeats its first point."""
    s = np.concatenate(
        [[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    )
    if len(points) < 2 or s[-1] <= 1e-9:
        return np.repeat(points[:1], _OLD_STATIONS, axis=0)
    at = np.linspace(0.0, s[-1], _OLD_STATIONS)
    return np.stack([np.interp(at, s, points[:, k]) for k in range(2)], axis=1)


def _old_segment_distance(
    points: npt.NDArray[np.float64],
    lines: npt.NDArray[np.float64],
    block: int = _OLD_DISTANCE_BLOCK,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.intp]]:
    """Distance from each of ``[R, 2]`` *points* to each of ``[L, P, 2]``
    *lines*, and the segment it falls on.  To the segments, not the stations:
    a long lanelet's stations can be tens of metres apart.

    A few points at a time, so that the temporaries stay near *block*
    ``[points, lanelets, segments]`` elements however long the route: a
    driven route has a point per metre, and its box takes in most of a map
    (#2726).  Each point's row is computed alone, so the result is the same.
    """
    rows = max(1, block // max(1, lines.shape[0] * (lines.shape[1] - 1)))
    if len(points) <= rows:
        return _old_segment_distance_dense(points, lines)
    parts = [
        _old_segment_distance_dense(points[i : i + rows], lines)
        for i in range(0, len(points), rows)
    ]
    return (
        np.concatenate([d for d, _ in parts]),
        np.concatenate([s for _, s in parts]),
    )


def _old_segment_distance_dense(
    points: npt.NDArray[np.float64], lines: npt.NDArray[np.float64]
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.intp]]:
    """:func:`_segment_distance` for every point at once."""
    start, step = lines[:, :-1], np.diff(lines, axis=1)  # [L, S, 2]
    length2 = np.maximum((step**2).sum(-1), 1e-12)
    offset = points[:, None, None, :] - start[None]  # [R, L, S, 2]
    t = np.clip((offset * step[None]).sum(-1) / length2[None], 0.0, 1.0)
    gap = np.linalg.norm(offset - t[..., None] * step[None], axis=-1)  # [R, L, S]
    segment = gap.argmin(axis=-1)
    return np.take_along_axis(gap, segment[..., None], axis=-1)[..., 0], segment


def _old_unit_tangents(lines: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Unit tangents of ``[..., P, 2]`` polylines, by central differences."""
    tangent = np.gradient(lines, axis=-2)
    return tangent / np.maximum(np.linalg.norm(tangent, axis=-1, keepdims=True), 1e-9)


# -- helpers -------------------------------------------------------------------


def _same(new: object, old: object) -> None:
    """*new* equals *old* bit for bit: values (NaN where NaN), dtype, shape."""
    if isinstance(old, tuple):
        assert isinstance(new, tuple) and len(new) == len(old)
        for n, o in zip(new, old):
            _same(n, o)
        return
    assert isinstance(new, np.ndarray) and isinstance(old, np.ndarray)
    assert new.dtype == old.dtype
    assert new.shape == old.shape
    np.testing.assert_array_equal(new, old)


def _polyline(rng: random.Random, count: int) -> npt.NDArray[np.float64]:
    """*count* points: a random walk, with repeated points and huge or tiny
    steps now and then."""
    points = []
    x, y = rng.uniform(-1e3, 1e3), rng.uniform(-1e3, 1e3)
    for _ in range(count):
        kind = rng.random()
        if kind < 0.1:
            pass  # a repeated point
        elif kind < 0.15:
            x += rng.uniform(-1e-10, 1e-10)
            y += rng.uniform(-1e-10, 1e-10)
        elif kind < 0.2:
            x += rng.uniform(-1e5, 1e5)
            y += rng.uniform(-1e5, 1e5)
        else:
            x += rng.uniform(-20.0, 20.0)
            y += rng.uniform(-20.0, 20.0)
        points.append((x, y))
    return np.array(points, dtype=np.float64).reshape(-1, 2)


def _lines(rng: random.Random) -> npt.NDArray[np.float64]:
    """``[L, P, 2]`` polylines, ``P`` at least 2."""
    count, stations = rng.randint(1, 6), rng.randint(2, 8)
    return np.stack([_polyline(rng, stations) for _ in range(count)])


# -- tests ---------------------------------------------------------------------


def test_route_re_exports_the_moved_names() -> None:
    for name in (
        "_DISTANCE_BLOCK",
        "_STATIONS",
        "_resample",
        "_segment_distance",
        "_segment_distance_dense",
        "_unit_tangents",
    ):
        assert getattr(route, name) is getattr(geometry, name)


def test_constants_are_unchanged() -> None:
    assert type(geometry._STATIONS) is int
    assert geometry._STATIONS == _OLD_STATIONS
    assert type(geometry._DISTANCE_BLOCK) is int
    assert geometry._DISTANCE_BLOCK == _OLD_DISTANCE_BLOCK


@pytest.mark.parametrize("seed", range(8))
def test_resample_matches_the_old_code(seed: int) -> None:
    rng = random.Random(seed)
    for _ in range(200):
        points = _polyline(rng, rng.randint(1, 12))
        _same(geometry._resample(points), _old_resample(points))


def test_resample_of_degenerate_polylines_matches_the_old_code() -> None:
    for points in (
        np.array([[1.0, 2.0]]),
        np.array([[1.0, 2.0], [1.0, 2.0]]),
        np.array([[0.0, 0.0], [1e-12, 0.0]]),
        np.zeros((0, 2)),
    ):
        try:
            old = _old_resample(points)
        except Exception as exc:  # noqa: BLE001 - compared below
            with pytest.raises(type(exc)):
                geometry._resample(points)
            continue
        _same(geometry._resample(points), old)


@pytest.mark.parametrize("seed", range(8))
def test_segment_distance_matches_the_old_code(seed: int) -> None:
    rng = random.Random(1000 + seed)
    for _ in range(60):
        points = _polyline(rng, rng.randint(1, 15))
        lines = _lines(rng)
        _same(
            geometry._segment_distance_dense(points, lines),
            _old_segment_distance_dense(points, lines),
        )
        _same(
            geometry._segment_distance(points, lines),
            _old_segment_distance(points, lines),
        )
        # A small block splits the points into several rows' worth.
        block = rng.randint(1, 40)
        _same(
            geometry._segment_distance(points, lines, block),
            _old_segment_distance(points, lines, block),
        )


@pytest.mark.parametrize("seed", range(8))
def test_unit_tangents_match_the_old_code(seed: int) -> None:
    rng = random.Random(2000 + seed)
    for _ in range(200):
        points = _polyline(rng, rng.randint(2, 15))
        _same(geometry._unit_tangents(points), _old_unit_tangents(points))


def test_fuzz_with_non_finite_values() -> None:
    """NaN and infinities where the points and lines have them: both
    answer the same, NaN in the same places."""
    rng = random.Random(3000)
    specials = (np.nan, np.inf, -np.inf, 0.0, -0.0, 1e308, -1e308, 5e-324)
    with np.errstate(all="ignore"):
        for _ in range(300):
            points = _polyline(rng, rng.randint(2, 8))
            lines = _lines(rng)
            for array in (points, lines):
                flat = array.reshape(-1)
                for _ in range(rng.randint(0, 2)):
                    flat[rng.randrange(len(flat))] = rng.choice(specials)
            _same(geometry._resample(points), _old_resample(points))
            _same(geometry._unit_tangents(points), _old_unit_tangents(points))
            block = rng.randint(1, 64)
            _same(
                geometry._segment_distance(points, lines, block),
                _old_segment_distance(points, lines, block),
            )
