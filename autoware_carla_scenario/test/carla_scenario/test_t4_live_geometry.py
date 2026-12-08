"""The array maths of a live T4Scene (``t4_scene._live_geometry``).

``_old_yaw_rotations`` and ``_old_t4_points`` below are ``t4_scene/live.py``'s
``_yaw_rotations()`` and ``_t4_points()`` as they were before they moved into
the library check, copied verbatim but for their names.  What
``t4_scene.live`` re-exports now must return the same arrays -- values, shapes
and dtypes, NaN and infinity included -- and raise the same errors, for any
input.  The only change in the code is the annotations (``np.ndarray`` of a
shape and dtype for ``npt.NDArray``, which Codon's numpy lacks).
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import numpy.typing as npt
import pytest

from autoware_carla_scenario.t4_scene import _live_geometry, live
from autoware_carla_scenario.t4_settings import t4_lidar_points
from autoware_carla_scenario.typecheck.library import CHECKED, EXCLUDED

_MODULE = "autoware_carla_scenario.t4_scene._live_geometry"


# -- the oracle: t4_scene/live.py's functions as they were ---------------------


def _old_yaw_rotations(poses: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """(N, 3, 3) rotations about z by the yaw of each of (N, 4, 4) *poses*:
    the level rig's axes in the scene's, the pitch and roll left out."""
    yaw = np.arctan2(poses[:, 1, 0], poses[:, 0, 0])
    cos, sin = np.cos(yaw), np.sin(yaw)
    rotations = np.zeros((len(poses), 3, 3))
    rotations[:, 0, 0] = cos
    rotations[:, 0, 1] = -sin
    rotations[:, 1, 0] = sin
    rotations[:, 1, 1] = cos
    rotations[:, 2, 2] = 1.0
    return rotations


def _old_t4_points(points: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """``[N, 4]`` ``base_link``-frame x, y, z, intensity in ``[0, 1]`` as T4's ``[N, 5]``:
    intensity on the 0-255 scale, as the T4 dataset's sweeps
    (:func:`~autoware_carla_scenario.t4_settings.t4_lidar_points`), the fifth
    (source-defined) column zero."""
    scaled = t4_lidar_points(points)
    out = np.zeros((len(scaled), 5), dtype=np.float32)
    out[:, :4] = scaled
    return out


# -- helpers --------------------------------------------------------------------


def _same(new: Callable[[Any], Any], old: Callable[[Any], Any], arg: Any) -> None:
    """*new* and *old* return equal arrays of one shape and dtype for *arg*, or
    raise the same error, and neither changes *arg*."""
    before = np.array(arg, copy=True)
    try:
        expected = old(np.array(arg, copy=True))
    except Exception as exc:  # noqa: BLE001 - the error is what is compared
        with pytest.raises(type(exc)):
            new(arg)
        return
    got = new(arg)
    assert got.shape == expected.shape
    assert got.dtype == expected.dtype
    np.testing.assert_array_equal(got, expected)
    np.testing.assert_array_equal(arg, before)


def _random_poses(rng: np.random.Generator, n: int) -> npt.NDArray[np.float64]:
    poses = np.zeros((n, 4, 4))
    poses[:] = np.eye(4)
    for i in range(n):
        yaw, pitch, roll = rng.uniform(-4 * np.pi, 4 * np.pi, 3)
        cz, sz = np.cos(yaw), np.sin(yaw)
        cy, sy = np.cos(pitch), np.sin(pitch)
        cx, sx = np.cos(roll), np.sin(roll)
        rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
        ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
        poses[i, :3, :3] = rz @ ry @ rx
        poses[i, :3, 3] = rng.normal(0.0, 1000.0, 3)
    return poses


# -- the manifest and the re-exports -----------------------------------------------


def test_the_module_is_checked_and_live_stays_excluded() -> None:
    assert _MODULE in CHECKED
    assert _MODULE not in EXCLUDED
    reason = EXCLUDED["autoware_carla_scenario.t4_scene.live"]
    assert "t4_scene._live_geometry" in reason
    assert "re-exports" in reason


def test_live_re_exports_the_moved_names() -> None:
    assert live._yaw_rotations is _live_geometry._yaw_rotations
    assert live._t4_points is _live_geometry._t4_points
    assert sorted(_live_geometry.__all__) == ["_t4_points", "_yaw_rotations"]


# -- _yaw_rotations ---------------------------------------------------------------


@pytest.mark.parametrize("seed", range(20))
def test_yaw_rotations_match_the_old_code(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n = int(rng.integers(0, 50))
    _same(_live_geometry._yaw_rotations, _old_yaw_rotations, _random_poses(rng, n))


@pytest.mark.parametrize("seed", range(20))
def test_yaw_rotations_of_arbitrary_matrices_match_the_old_code(seed: int) -> None:
    rng = np.random.default_rng(1000 + seed)
    poses = rng.normal(0.0, 10.0 ** float(rng.integers(-3, 6)), (17, 4, 4))
    _same(_live_geometry._yaw_rotations, _old_yaw_rotations, poses)


def test_yaw_rotations_of_edge_cases_match_the_old_code() -> None:
    specials = [0.0, -0.0, 1.0, -1.0, np.inf, -np.inf, np.nan, 1e-308, 1e308]
    poses = np.array(
        [np.diag([a, 1.0, 1.0, 1.0]) for a in specials]
        + [
            np.block([[np.array([[a], [b]]), np.zeros((2, 3))], [np.zeros((2, 4))]])
            for a in specials
            for b in specials
        ]
    )
    _same(_live_geometry._yaw_rotations, _old_yaw_rotations, poses)
    _same(_live_geometry._yaw_rotations, _old_yaw_rotations, np.zeros((0, 4, 4)))
    # float32 and integer poses compute in float64, as before.
    _same(
        _live_geometry._yaw_rotations,
        _old_yaw_rotations,
        _random_poses(np.random.default_rng(7), 5).astype(np.float32),
    )
    _same(
        _live_geometry._yaw_rotations,
        _old_yaw_rotations,
        np.tile(np.eye(4, dtype=np.int64), (3, 1, 1)),
    )


@pytest.mark.parametrize(
    "bad",
    [np.zeros((4, 4)), np.zeros((3, 1, 1)), np.zeros(5), np.zeros((2, 2, 2))],
)
def test_yaw_rotations_refuse_what_the_old_code_refused(bad: Any) -> None:
    _same(_live_geometry._yaw_rotations, _old_yaw_rotations, bad)


def test_yaw_rotations_are_the_level_rig() -> None:
    poses = _random_poses(np.random.default_rng(3), 8)
    out = _live_geometry._yaw_rotations(poses)
    np.testing.assert_allclose(
        out @ out.transpose(0, 2, 1), np.tile(np.eye(3), (8, 1, 1)), atol=1e-12
    )
    np.testing.assert_array_equal(out[:, 2, :], np.tile([0.0, 0.0, 1.0], (8, 1)))


# -- _t4_points -----------------------------------------------------------------


@pytest.mark.parametrize("seed", range(20))
def test_t4_points_match_the_old_code(seed: int) -> None:
    rng = np.random.default_rng(2000 + seed)
    n = int(rng.integers(0, 200))
    points = np.column_stack(
        [rng.normal(0.0, 50.0, (n, 3)), rng.uniform(0.0, 1.0, n)]
    ).astype(np.float32)
    _same(_live_geometry._t4_points, _old_t4_points, points)
    # float64 sweeps are cast as before.
    _same(_live_geometry._t4_points, _old_t4_points, points.astype(np.float64))


def test_t4_points_of_edge_cases_match_the_old_code() -> None:
    specials = [0.0, -0.0, 1.0, np.inf, -np.inf, np.nan, 3.4e38, -1.0, 2.0]
    points = np.array(
        [[a, b, a, b] for a in specials for b in specials], dtype=np.float32
    )
    _same(_live_geometry._t4_points, _old_t4_points, points)
    _same(_live_geometry._t4_points, _old_t4_points, np.zeros((0, 4), np.float32))
    # A flat sweep is reshaped to rows of four, as before.
    _same(_live_geometry._t4_points, _old_t4_points, np.arange(12, dtype=np.float32))


@pytest.mark.parametrize(
    "bad", [np.zeros((3, 3), np.float32), np.zeros(5, np.float32), np.zeros((2, 5))]
)
def test_t4_points_refuse_what_the_old_code_refused(bad: Any) -> None:
    _same(_live_geometry._t4_points, _old_t4_points, bad)
