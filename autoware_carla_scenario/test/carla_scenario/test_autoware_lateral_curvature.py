"""The MPC reference's curvature (``driver.autoware_lateral.MpcReference``), #4089.

``_old_curvature_at()`` below is ``MpcReference.__init__``'s curvature as it
was before #4089, copied verbatim but for its name: the whole path resampled
every ``traj_resample_dist``, so its cost grew with the path's length and one
far point stalled the run.  What ``MpcReference`` has now evaluates only the
grid points its interpolation reads, and must answer the same, bit for bit.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any, List

import numpy as np
import pytest
from scipy.interpolate import CubicSpline

from autoware_carla_scenario.driver import autoware_lateral
from autoware_carla_scenario.driver.autoware_lateral import (
    DEFAULT_MPC_PARAM_FILE,
    AutowareLateralChain,
    LateralChainConfig,
    MpcParams,
    MpcReference,
    _curvature,
    load_mpc_params,
)
from autoware_carla_scenario.driver.geometry import Pose, Trajectory

# -- the oracle: MpcReference.__init__ as it was ------------------------------


def _old_curvature_at(pts: np.ndarray, p: MpcParams) -> np.ndarray:
    x = pts[:, 0].copy()
    y = pts[:, 1].copy()
    s: np.ndarray = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    k = np.zeros(len(x))
    keep = np.r_[True, np.diff(s) > 1e-3]
    if s[-1] > 1e-6 and keep.sum() >= 3:
        ss = np.arange(0.0, s[-1], p.resample)
        if ss[-1] < s[-1] - 1e-6:
            ss = np.r_[ss, s[-1]]
        if len(ss) >= 3:
            sx = CubicSpline(s[keep], x[keep])(ss)
            sy = CubicSpline(s[keep], y[keep])(ss)
            k = np.interp(s, ss, _curvature(sx, sy, p.curv_num))
    return k


# -- the plans -----------------------------------------------------------------


def _points(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """A node trajectory through *x*, *y*: x, y, yaw, v, a, t."""
    pts = np.zeros((len(x), 6))
    pts[:, 0] = x
    pts[:, 1] = y
    pts[:, 3] = 5.0
    pts[:, 5] = 0.1 * np.arange(len(x))
    return pts


def _wander(rng: np.random.Generator, n: int, ds: float, turn: float) -> np.ndarray:
    head = np.cumsum(rng.normal(0.0, turn, n - 1))
    step = rng.exponential(ds, n - 1)
    x = np.r_[0.0, np.cumsum(step * np.cos(head))]
    y = np.r_[0.0, np.cumsum(step * np.sin(head))]
    return _points(x, y)


def _scaled(pts: np.ndarray, length: float) -> np.ndarray:
    """*pts* scaled to a path *length* m long."""
    s = np.sum(np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1])))
    return _points(pts[:, 0] * (length / s), pts[:, 1] * (length / s))


def _plans() -> List[np.ndarray]:
    rng = np.random.default_rng(4089)
    t = 0.1 * np.arange(61)
    plans = [_points(5.0 * t, 0.0 * t)]
    for radius in (5.0, 20.0, -60.0):
        phi = 5.0 * t / radius
        plans.append(_points(radius * np.sin(phi), radius * (1.0 - np.cos(phi))))
    for _ in range(8):
        plans.append(_wander(rng, int(rng.integers(3, 30)), 0.5, 0.05))  # short
        plans.append(_wander(rng, int(rng.integers(30, 300)), 1.0, 0.03))  # long
        plans.append(_wander(rng, int(rng.integers(5, 80)), 0.7, 0.4))  # curvy
        plans.append(_wander(rng, int(rng.integers(500, 1500)), 0.02, 0.01))  # dense
        # duplicate points: the keep mask drops them from the splines
        base = _wander(rng, int(rng.integers(5, 60)), 0.5, 0.1)
        at = np.sort(rng.integers(0, len(base), int(rng.integers(1, len(base)))))
        plans.append(
            _points(
                np.insert(base[:, 0], at, base[at, 0]),
                np.insert(
                    base[:, 1], at, base[at, 1] + rng.uniform(0.0, 9e-4, len(at))
                ),
            )
        )
        # shorter than one resample step, or a few
        short = _wander(rng, int(rng.integers(3, 12)), 1.0, 0.2)
        plans.append(_scaled(short, float(rng.uniform(1e-7, 0.35))))
        # the path's end just below, at or above a multiple of the step
        multiple = int(rng.integers(1, 300)) * 0.1
        near = _wander(rng, int(rng.integers(4, 40)), 1.0, 0.1)
        for eps in (0.0, 1e-12, -1e-12, 5e-7, -5e-7, 1e-6, -1e-6, 2e-6, -2e-6):
            plans.append(_scaled(near, multiple + eps))
        # one far point, within what the old code still answers quickly
        far = _wander(rng, int(rng.integers(5, 30)), 1.0, 0.05)
        i = int(rng.integers(1, len(far) + 1))
        x = np.insert(
            far[:, 0], i, float(rng.choice([-1.0, 1.0])) * rng.uniform(50, 400)
        )
        y = np.insert(far[:, 1], i, rng.normal(0.0, 20.0))
        plans.append(_points(x, y))
    return plans


_PARAMS, _ = load_mpc_params(DEFAULT_MPC_PARAM_FILE)


def _same(a: np.ndarray, b: np.ndarray) -> bool:
    return (
        a.dtype == b.dtype
        and a.shape == b.shape
        and bool(np.all(a.view(np.int64) == b.view(np.int64)))
    )


def test_the_curvature_matches_the_old_code() -> None:
    plans = _plans()
    assert len(plans) > 100
    curved = 0
    for pts in plans:
        old = _old_curvature_at(pts, _PARAMS)
        assert _same(MpcReference(pts, 0.0, _PARAMS).k, old)
        curved += bool(np.any(old))
    assert curved > len(plans) // 2  # not a comparison of zeros


@pytest.mark.parametrize(
    ("resample", "curv_num"), [(0.05, 15), (0.3, 4), (1.3, 1), (0.1, 0), (0.1, 40)]
)
def test_the_curvature_matches_the_old_code_on_other_grids(
    resample: float, curv_num: int
) -> None:
    params = dataclasses.replace(_PARAMS, resample=resample, curv_num=curv_num)
    for pts in _plans()[::4]:
        assert _same(MpcReference(pts, 0.0, params).k, _old_curvature_at(pts, params))


# -- the cost ------------------------------------------------------------------


class _CountingSpline:
    """CubicSpline, counting the points it is evaluated at."""

    evaluated: List[int] = []

    def __init__(self, *args: Any) -> None:
        self._spline = CubicSpline(*args)

    def __call__(self, at: np.ndarray) -> Any:
        _CountingSpline.evaluated.append(len(at))
        # Fail before the old code's curvature loop over every grid point.
        assert len(at) <= _LIMIT, f"the spline is evaluated at {len(at)} points"
        return self._spline(at)


_LIMIT = 200


def _counting(monkeypatch: pytest.MonkeyPatch) -> List[int]:
    evaluated: List[int] = []
    monkeypatch.setattr(_CountingSpline, "evaluated", evaluated)
    monkeypatch.setattr(autoware_lateral, "CubicSpline", _CountingSpline)
    return evaluated


def _far_plan(far: float, stamp_us: int) -> Trajectory:
    """Ten points along +x a metre apart, then one at *far* m."""
    plan = Trajectory.empty()
    for i, x in enumerate([*range(10), far]):
        plan.append(stamp_us + i * 100_000, Pose.from_xyz_yaw(float(x), 0.0, 0.0, 0.0))
    return plan


@pytest.mark.parametrize("far", [1e5, 1e6, 1e8])
def test_a_far_point_costs_a_few_grid_points(
    monkeypatch: pytest.MonkeyPatch, far: float
) -> None:
    """#4089: the cost is bounded by the plan's points, not by its length (the old
    code resampled 1e8 m into 1e9 points)."""
    evaluated = _counting(monkeypatch)
    chain = AutowareLateralChain(
        LateralChainConfig(controller="mpc", trajectory_optimizer="none")
    )
    pose = Pose.identity()
    chain.submit(_far_plan(far, 0), 0, pose, 5.0, 0.0, 0.0)
    command = chain.step(100_000, pose, 5.0, 0.0)
    assert command is not None and math.isfinite(command)
    assert evaluated and max(evaluated) <= 3 * (2 * 11 + 2)


def test_the_far_point_s_curvature_matches_the_old_code_s() -> None:
    pts = _points(np.r_[np.arange(10.0), 1e3], np.r_[np.zeros(10), 30.0])
    k = MpcReference(pts, 0.0, _PARAMS).k
    assert _same(k, _old_curvature_at(pts, _PARAMS))
    assert np.any(k)
