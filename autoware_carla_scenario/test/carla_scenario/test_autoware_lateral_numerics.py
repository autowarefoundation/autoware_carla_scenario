"""The NumPy maths of the Autoware lateral controller
(``driver._autoware_lateral_numerics``).

``_old_zoh_interp()``, ``_old_curvature()``, ``_old_tso_f()``,
``_old_tso_rk4()`` and ``_old_tso_step_jac()`` below are
``driver/autoware_lateral.py``'s ``_zoh_interp()``, ``_curvature()``,
``_tso_f()``, ``_tso_rk4()`` and ``_tso_step_jac()`` as they were before they
moved into the library check, copied verbatim but for their names.  What
``driver._autoware_lateral_numerics`` has now -- and
``driver.autoware_lateral`` re-exports -- must answer the same, bit for bit,
dtype and shape included; only the annotations changed.
"""

from __future__ import annotations

import math
import random
from typing import Any, Callable, Tuple

import numpy as np
import pytest

from autoware_carla_scenario.driver import _autoware_lateral_numerics as numerics
from autoware_carla_scenario.driver import autoware_lateral

# -- the oracle: driver/autoware_lateral.py as it was --------------------------


def _old_zoh_interp(table: Tuple[Tuple[float, float], ...], x: float) -> float:
    ref = np.array([a for a, _ in table])
    lim = np.array([b for _, b in table])
    return float(
        np.interp(x, ref, lim)
    )  # np.interp holds the end values, as the code does


def _old_curvature(x: np.ndarray, y: np.ndarray, num: int) -> np.ndarray:
    n = len(x)
    k = np.zeros(n)
    m = min(num, (n - 1) // 2)
    if m < 1:
        return k
    for i in range(m, n - m):
        p1 = np.array([x[i - m], y[i - m]])
        p2 = np.array([x[i], y[i]])
        p3 = np.array([x[i + m], y[i + m]])
        den = max(
            np.linalg.norm(p1 - p2) * np.linalg.norm(p2 - p3) * np.linalg.norm(p3 - p1),
            1e-4,
        )
        cross = (p2[0] - p1[0]) * (p3[1] - p1[1]) - (p2[1] - p1[1]) * (p3[0] - p1[0])
        k[i] = 2.0 * cross / den
    k[:m] = k[m]
    k[n - m :] = k[n - m - 1]
    return k


def _old_tso_f(x: np.ndarray, u: np.ndarray, L: float) -> np.ndarray:
    return np.array(
        [
            x[3] * np.cos(x[2]),
            x[3] * np.sin(x[2]),
            x[3] * np.tan(x[4]) / L,
            x[5],
            u[1],
            u[0],
        ]
    )


def _old_tso_rk4(x: np.ndarray, u: np.ndarray, L: float, dt: float) -> np.ndarray:
    k1 = _old_tso_f(x, u, L)
    k2 = _old_tso_f(x + 0.5 * dt * k1, u, L)
    k3 = _old_tso_f(x + 0.5 * dt * k2, u, L)
    k4 = _old_tso_f(x + dt * k3, u, L)
    return x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def _old_tso_step_jac(
    x: np.ndarray, u: np.ndarray, L: float, dt: float, eps: float = 1e-6
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    f0 = _old_tso_rk4(x, u, L, dt)
    A = np.empty((6, 6))
    B = np.empty((6, 2))
    for i in range(6):
        d = np.zeros(6)
        d[i] = eps
        A[:, i] = (_old_tso_rk4(x + d, u, L, dt) - f0) / eps
    for i in range(2):
        d = np.zeros(2)
        d[i] = eps
        B[:, i] = (_old_tso_rk4(x, u + d, L, dt) - f0) / eps
    return f0, A, B


# -- comparison ------------------------------------------------------------------

_NAMES = ("_zoh_interp", "_curvature", "_tso_f", "_tso_rk4", "_tso_step_jac")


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


def _agree(old: Callable[..., Any], new: Callable[..., Any], *args: Any) -> None:
    copies = [a.copy() if isinstance(a, np.ndarray) else a for a in args]
    want = _outcome(old, *args)
    got = _outcome(new, *copies)
    assert want[0] == got[0], (want, got)
    if want[0] == "ok":
        _same(want[1], got[1])
    else:
        assert want[1] == got[1]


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
    if r < 0.15:
        return rng.choice(_SPECIAL)
    if r < 0.25:
        return rng.uniform(-1e6, 1e6)
    return rng.uniform(-10.0, 10.0)


def _vector(rng: random.Random, n: int) -> np.ndarray:
    return np.array([_number(rng) for _ in range(n)], dtype=np.float64)


# -- the moved names ---------------------------------------------------------------


@pytest.mark.parametrize("name", _NAMES)
def test_autoware_lateral_re_exports_the_moved_name(name: str) -> None:
    assert getattr(autoware_lateral, name) is getattr(numerics, name)
    assert getattr(numerics, name).__module__ == numerics.__name__


def test_numerics_all_lists_the_moved_names() -> None:
    assert sorted(numerics.__all__) == sorted(_NAMES)


# -- bit for bit against the oracle ------------------------------------------------


def test_zoh_interp_matches_the_old_code() -> None:
    rng = random.Random(20261207)
    for _ in range(400):
        n = rng.randint(0, 6)
        refs = (
            sorted(_number(rng) for _ in range(n))
            if rng.random() < 0.8
            else [_number(rng) for _ in range(n)]
        )
        table = tuple((a, _number(rng)) for a in refs)
        _agree(_old_zoh_interp, numerics._zoh_interp, table, _number(rng))


def test_curvature_matches_the_old_code() -> None:
    rng = random.Random(7)
    for _ in range(300):
        n = rng.randint(0, 25)
        x, y = _vector(rng, n), _vector(rng, n)
        num = rng.randint(-1, 8)
        _agree(_old_curvature, numerics._curvature, x, y, num)


def _state(rng: random.Random) -> Tuple[np.ndarray, np.ndarray, float, float]:
    x = _vector(rng, 6)
    u = _vector(rng, 2)
    L = rng.choice([2.79, 1.0, _number(rng)])
    dt = rng.choice([0.1, 0.05, _number(rng)])
    return x, u, L, dt


def test_tso_f_matches_the_old_code() -> None:
    rng = random.Random(11)
    for _ in range(400):
        x, u, L, _dt = _state(rng)
        _agree(_old_tso_f, numerics._tso_f, x, u, L)


def test_tso_rk4_matches_the_old_code() -> None:
    rng = random.Random(13)
    for _ in range(400):
        x, u, L, dt = _state(rng)
        _agree(_old_tso_rk4, numerics._tso_rk4, x, u, L, dt)


def test_tso_step_jac_matches_the_old_code() -> None:
    rng = random.Random(17)
    for _ in range(200):
        x, u, L, dt = _state(rng)
        _agree(_old_tso_step_jac, numerics._tso_step_jac, x, u, L, dt)
        eps = rng.choice([1e-6, 1e-3, _number(rng)])
        _agree(_old_tso_step_jac, numerics._tso_step_jac, x, u, L, dt, eps)


def test_short_inputs_fail_as_the_old_code_did() -> None:
    short = np.zeros(3)
    _agree(_old_tso_f, numerics._tso_f, short, np.zeros(2), 2.79)
    _agree(_old_tso_rk4, numerics._tso_rk4, np.zeros(6), np.zeros(1), 2.79, 0.1)
    _agree(_old_zoh_interp, numerics._zoh_interp, (), 1.0)


# -- sanity ------------------------------------------------------------------------


def test_curvature_of_a_circle_is_its_inverse_radius() -> None:
    radius = 25.0
    a = np.linspace(0.0, math.pi, 200)
    k = numerics._curvature(radius * np.cos(a), radius * np.sin(a), 5)
    assert k.shape == a.shape
    np.testing.assert_allclose(k, 1.0 / radius, rtol=1e-3)
    k = numerics._curvature(radius * np.cos(-a), radius * np.sin(-a), 5)
    np.testing.assert_allclose(k, -1.0 / radius, rtol=1e-3)


def test_curvature_of_too_few_points_is_zero() -> None:
    k = numerics._curvature(np.array([0.0, 1.0]), np.array([0.0, 1.0]), 3)
    assert k.tolist() == [0.0, 0.0]


def test_zoh_interp_holds_the_end_values() -> None:
    table = ((0.0, 1.0), (10.0, 3.0))
    assert numerics._zoh_interp(table, -5.0) == 1.0
    assert numerics._zoh_interp(table, 50.0) == 3.0
    assert numerics._zoh_interp(table, 5.0) == 2.0


def test_tso_rk4_drives_a_straight_line() -> None:
    # x, y, yaw, v, steer, a; u = (jerk, steer rate): constant speed, no steer.
    x = np.array([1.0, 2.0, 0.0, 5.0, 0.0, 0.0])
    out = numerics._tso_rk4(x, np.zeros(2), 2.79, 0.1)
    np.testing.assert_allclose(out, [1.5, 2.0, 0.0, 5.0, 0.0, 0.0])


def test_tso_step_jac_shapes_and_step() -> None:
    x = np.array([0.0, 0.0, 0.3, 4.0, 0.05, 0.2])
    u = np.array([0.1, -0.02])
    f0, A, B = numerics._tso_step_jac(x, u, 2.79, 0.1)
    assert (f0.shape, A.shape, B.shape) == ((6,), (6, 6), (6, 2))
    _same(f0, numerics._tso_rk4(x, u, 2.79, 0.1))
