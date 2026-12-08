"""The trajectory samples the Autoware lateral chain reads
(``driver._autoware_lateral_samples``).

``_old_stage_samples()``, ``_old_previous_at()`` and
``_old_remaining_after_nearest()`` below are ``driver/autoware_lateral.py``'s
``_stage_samples()``, ``_previous_at()`` and ``_remaining_after_nearest()`` as
they were before they moved into the library check, copied verbatim but for
their names.  What ``driver._autoware_lateral_samples`` has now -- and
``driver.autoware_lateral`` re-exports -- must answer the same, bit for bit,
dtype and shape included, and fail as they did; only the annotations changed,
and ``np.c_[...]`` became ``np.column_stack((...))``, which Codon's numpy has.
"""

from __future__ import annotations

import math
import random
from typing import Any, Callable, Tuple

import numpy as np
import pytest

from autoware_carla_scenario.driver import _autoware_lateral_samples as samples
from autoware_carla_scenario.driver import autoware_lateral
from autoware_carla_scenario.driver.autoware_lateral_config import TsoParams
from autoware_carla_scenario.typecheck.library import CHECKED, EXCLUDED

# -- the oracle: driver/autoware_lateral.py as it was --------------------------


def _old_stage_samples(pts: np.ndarray, q: TsoParams) -> Tuple[np.ndarray, np.ndarray]:
    """The trajectory's poses at stages t = dt k (k = 1 .. horizon), as far as it
    reaches (sampled by time_from_start, a t = 0 point is the start, a shorter
    trajectory is tracked to its own end)."""
    t = pts[:, 5]
    yaw = np.unwrap(pts[:, 2])
    ts = q.dt * np.arange(1, q.horizon + 1)
    ts = ts[ts <= t[-1] + 1e-6]
    return (
        np.c_[
            np.interp(ts, t, pts[:, 0]),
            np.interp(ts, t, pts[:, 1]),
            np.interp(ts, t, yaw),
        ],
        ts,
    )


def _old_previous_at(prev_X: np.ndarray, age_s: float, N: int, dt: float) -> np.ndarray:
    """The previous solution (states [M + 1, 6], stage 0 = its x0) at this cycle's
    stages 1 .. N: index k + age/dt, clamped to its horizon end."""
    idx = np.clip(np.arange(1, N + 1) + age_s / dt, 0, len(prev_X) - 1)
    out = np.empty((N, 4))
    for j in range(4):
        out[:, j] = np.interp(idx, np.arange(len(prev_X)), prev_X[:, j])
    return out


def _old_remaining_after_nearest(
    pts: np.ndarray, pose: Tuple[float, float, float]
) -> Tuple[float, float]:
    """(min target speed within 1 m after the nearest point, arc length from it to the
    end): getMinTargetVelocityAhead, getReferenceRemainingArcLength (nearest without
    the soft yaw constraint)."""
    d = np.hypot(pts[:, 0] - pose[0], pts[:, 1] - pose[1])
    i = int(np.argmin(d))
    seg = np.hypot(np.diff(pts[i:, 0]), np.diff(pts[i:, 1]))
    covered = np.cumsum(seg)
    j = i + 1 + int(np.searchsorted(covered, 1.0, side="right")) if len(seg) else i
    min_v = float(np.min(pts[i : min(j + 1, len(pts)), 3]))
    return min_v, float(seg.sum())


# -- comparison ------------------------------------------------------------------

_NAMES = ("_previous_at", "_remaining_after_nearest", "_stage_samples")
_MODULE = "autoware_carla_scenario.driver._autoware_lateral_samples"


def _same(a: Any, b: Any) -> None:
    """*a* and *b* are the same value, bit for bit."""
    assert type(a) is type(b)
    if isinstance(a, np.ndarray):
        assert a.dtype == b.dtype
        assert a.shape == b.shape
        assert a.tobytes() == b.tobytes()
    elif isinstance(a, float):
        assert a.hex() == b.hex()
    elif isinstance(a, tuple):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            _same(x, y)
    else:
        assert a == b


def _outcome(fn: Callable[..., Any], *args: Any) -> Tuple[str, Any]:
    with np.errstate(all="ignore"):
        try:
            return "ok", fn(*args)
        except Exception as exc:  # noqa: BLE001 -- compared by type and message
            return "error", (type(exc), str(exc))


def _agree(old: Callable[..., Any], new: Callable[..., Any], *args: Any) -> str:
    copies = [a.copy() if isinstance(a, np.ndarray) else a for a in args]
    want = _outcome(old, *args)
    got = _outcome(new, *copies)
    assert want[0] == got[0], (want, got)
    if want[0] == "ok":
        _same(want[1], got[1])
    else:
        assert want[1] == got[1]
    # Neither changed its inputs.
    for a, b in zip(args, copies):
        if isinstance(a, np.ndarray):
            assert a.tobytes() == b.tobytes()
    return want[0]


_SPECIAL = [
    0.0,
    -0.0,
    1.0,
    -1.0,
    math.nan,
    math.inf,
    -math.inf,
    5e-324,
    -5e-324,
    2.2250738585072014e-308,
    1e-300,
    1e300,
]


def _number(rng: random.Random) -> float:
    r = rng.random()
    if r < 0.1:
        return rng.choice(_SPECIAL)
    if r < 0.2:
        return rng.uniform(-1e6, 1e6)
    return rng.uniform(-10.0, 10.0)


def _trajectory(rng: random.Random, n: int, columns: int = 7) -> np.ndarray:
    """*n* points of x, y, yaw, v, a, t (and more): mostly a drive with time
    increasing from 0, sometimes any numbers at all."""
    if rng.random() < 0.25:
        return np.array(
            [[_number(rng) for _ in range(columns)] for _ in range(n)],
            dtype=np.float64,
        ).reshape(n, columns)
    pts = np.zeros((n, columns))
    x = y = t = 0.0
    yaw = rng.uniform(-math.pi, math.pi)
    for k in range(n):
        if k:
            yaw += rng.uniform(-0.8, 0.8)  # wraps past +-pi now and then
            step = rng.choice([0.0, 1e-4, rng.uniform(0.0, 3.0)])
            x += step * math.cos(yaw)
            y += step * math.sin(yaw)
            t += rng.choice([0.1, 0.05, rng.uniform(0.0, 0.5)])
        wrapped = (yaw + math.pi) % (2 * math.pi) - math.pi
        row = [x, y, wrapped, rng.uniform(-1.0, 15.0), rng.uniform(-3, 3), t]
        pts[k, : min(6, columns)] = row[:columns]
        for c in range(6, columns):
            pts[k, c] = rng.uniform(-0.5, 0.5)
    if n and rng.random() < 0.1:
        pts[rng.randrange(n), rng.randrange(columns)] = rng.choice(_SPECIAL)
    return pts


# -- the moved names ---------------------------------------------------------------


@pytest.mark.parametrize("name", _NAMES)
def test_autoware_lateral_re_exports_the_moved_name(name: str) -> None:
    assert getattr(autoware_lateral, name) is getattr(samples, name)
    assert getattr(samples, name).__module__ == samples.__name__


def test_samples_all_lists_the_moved_names() -> None:
    assert sorted(samples.__all__) == sorted(_NAMES)


def test_the_manifest_checks_the_new_module_and_says_so() -> None:
    assert _MODULE in CHECKED
    assert _MODULE not in EXCLUDED
    reason = EXCLUDED["autoware_carla_scenario.driver.autoware_lateral"]
    assert "driver._autoware_lateral_samples" in reason
    for name in _NAMES:
        assert f"`{name}()`" in reason


# -- bit for bit against the oracle ------------------------------------------------


def _params(rng: random.Random) -> TsoParams:
    dt = rng.choice([0.1, 0.05, 0.2, rng.uniform(1e-3, 1.0), _number(rng)])
    horizon = rng.choice([80, 1, 0, -3, rng.randint(1, 120)])
    return TsoParams(dt=dt, horizon=horizon)


def test_stage_samples_matches_the_old_code() -> None:
    rng = random.Random(20261208)
    outcomes = set()
    for _ in range(600):
        n = rng.choice([0, 1, 2, rng.randint(3, 40), rng.randint(40, 120)])
        pts = _trajectory(rng, n, rng.choice([6, 7, 8]))
        outcomes.add(
            _agree(_old_stage_samples, samples._stage_samples, pts, _params(rng))
        )
    assert outcomes == {"ok", "error"}


def test_previous_at_matches_the_old_code() -> None:
    rng = random.Random(41)
    outcomes = set()
    for _ in range(600):
        m = rng.choice([0, 1, 2, rng.randint(3, 90)])
        prev = _trajectory(rng, m, 6)
        age = rng.choice([0.0, 0.05, 0.1, rng.uniform(0.0, 5.0), _number(rng)])
        n = rng.choice([0, 1, rng.randint(2, 90), -1])
        dt = rng.choice([0.1, 0.05, rng.uniform(1e-3, 1.0), _number(rng)])
        outcomes.add(_agree(_old_previous_at, samples._previous_at, prev, age, n, dt))
    assert outcomes == {"ok", "error"}


def test_remaining_after_nearest_matches_the_old_code() -> None:
    rng = random.Random(43)
    outcomes = set()
    for _ in range(800):
        n = rng.choice([0, 1, 2, rng.randint(3, 60)])
        pts = _trajectory(rng, n, rng.choice([4, 6, 7]))
        if n and rng.random() < 0.5:
            near = pts[rng.randrange(n)]
            pose = (
                float(near[0]) + rng.uniform(-2, 2),
                float(near[1]) + rng.uniform(-2, 2),
                _number(rng),
            )
        else:
            pose = (_number(rng), _number(rng), _number(rng))
        outcomes.add(
            _agree(
                _old_remaining_after_nearest,
                samples._remaining_after_nearest,
                pts,
                pose,
            )
        )
    assert outcomes == {"ok", "error"}


def test_edge_cases_fail_as_the_old_code_did() -> None:
    q = TsoParams()
    # No points: the trajectory has no end time, no nearest point.
    assert (
        _agree(_old_stage_samples, samples._stage_samples, np.zeros((0, 6)), q)
        == "error"
    )
    assert (
        _agree(
            _old_remaining_after_nearest,
            samples._remaining_after_nearest,
            np.zeros((0, 6)),
            (0.0, 0.0, 0.0),
        )
        == "error"
    )
    # Too few columns: no time, no speed.
    assert (
        _agree(_old_stage_samples, samples._stage_samples, np.zeros((5, 5)), q)
        == "error"
    )
    assert (
        _agree(
            _old_remaining_after_nearest,
            samples._remaining_after_nearest,
            np.zeros((5, 3)),
            (0.0, 0.0, 0.0),
        )
        == "error"
    )
    # No previous solution to read, or fewer than four states, or a negative
    # stage count.
    assert (
        _agree(_old_previous_at, samples._previous_at, np.zeros((0, 6)), 0.1, 5, 0.1)
        == "error"
    )
    assert (
        _agree(_old_previous_at, samples._previous_at, np.zeros((5, 3)), 0.1, 5, 0.1)
        == "error"
    )
    assert (
        _agree(_old_previous_at, samples._previous_at, np.zeros((5, 6)), 0.1, -1, 0.1)
        == "error"
    )
    # A zero step: age / dt is inf or nan, clamped (or not) the same way.
    for age in (0.0, 0.3, -0.3):
        _agree(_old_previous_at, samples._previous_at, np.ones((5, 6)), age, 4, 0.0)
        _agree(_old_previous_at, samples._previous_at, np.ones((5, 6)), age, 4, -0.0)
    # A one-point trajectory reaches no stage past t = 0; one point ahead of
    # the pose leaves no arc.
    one = np.array([[1.0, 2.0, 0.5, 3.0, 0.0, 0.0]])
    assert _agree(_old_stage_samples, samples._stage_samples, one, q) == "ok"
    assert (
        _agree(
            _old_remaining_after_nearest,
            samples._remaining_after_nearest,
            one,
            (0.0, 0.0, 0.0),
        )
        == "ok"
    )


# -- sanity ------------------------------------------------------------------------


def test_stage_samples_of_a_straight_drive() -> None:
    # 2 s at 5 m/s along x, 0.1 s apart.
    t = np.arange(21) * 0.1
    pts = np.zeros((21, 6))
    pts[:, 0] = 5.0 * t
    pts[:, 3] = 5.0
    pts[:, 5] = t
    ref, ts = samples._stage_samples(pts, TsoParams(dt=0.5, horizon=10))
    np.testing.assert_allclose(ts, [0.5, 1.0, 1.5, 2.0])
    want = np.array(
        [[2.5, 0.0, 0.0], [5.0, 0.0, 0.0], [7.5, 0.0, 0.0], [10.0, 0.0, 0.0]]
    )
    np.testing.assert_allclose(ref, want)


def test_stage_samples_unwraps_the_heading() -> None:
    pts = np.zeros((3, 6))
    pts[:, 2] = [3.0, -3.0, 3.0]
    pts[:, 5] = [0.0, 1.0, 2.0]
    ref, _ts = samples._stage_samples(pts, TsoParams(dt=1.0, horizon=5))
    np.testing.assert_allclose(ref[:, 2], [2 * math.pi - 3.0, 3.0])


def test_previous_at_is_clamped_to_its_horizon_end() -> None:
    prev = np.arange(24, dtype=np.float64).reshape(4, 6)
    out = samples._previous_at(prev, 0.1, 6, 0.1)
    assert out.shape == (6, 4)
    np.testing.assert_allclose(out[0], prev[2, :4])
    np.testing.assert_allclose(out[-1], prev[3, :4])


def test_remaining_after_nearest_reads_a_metre_ahead() -> None:
    pts = np.zeros((6, 6))
    pts[:, 0] = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]
    pts[:, 3] = [9.0, 8.0, 7.0, 1.0, 6.0, 5.0]
    min_v, ahead = samples._remaining_after_nearest(pts, (0.4, 0.1, 0.0))
    # Nearest is 0.5; within a metre after it: 1.0 and 1.5 (and 2.0 at the
    # searchsorted boundary).
    assert min_v == 1.0
    assert ahead == 2.0
