"""The NumPy maths of driver.autoware_lateral's lateral controller: the MPC's
zero-order-hold table lookup and its three-point curvature (`_zoh_interp()`,
`_curvature()`), and the trajectory optimiser's kinematic model, its RK4 step
and their finite-difference Jacobians (`_tso_f()`, `_tso_rk4()`,
`_tso_step_jac()`).

driver.autoware_lateral re-exports every name here under the name it has
always had there; this module is pure numpy, so Codon checks it.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "_curvature",
    "_tso_f",
    "_tso_rk4",
    "_tso_step_jac",
    "_zoh_interp",
]


def _zoh_interp(table: tuple[tuple[float, float], ...], x: float) -> float:
    ref = np.array([a for a, _ in table])
    lim = np.array([b for _, b in table])
    return float(
        np.interp(x, ref, lim)
    )  # np.interp holds the end values, as the code does


def _curvature(
    x: np.ndarray[tuple[int], np.dtype[np.float64]],
    y: np.ndarray[tuple[int], np.dtype[np.float64]],
    num: int,
) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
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


def _tso_f(
    x: np.ndarray[tuple[int], np.dtype[np.float64]],
    u: np.ndarray[tuple[int], np.dtype[np.float64]],
    L: float,
) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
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


def _tso_rk4(
    x: np.ndarray[tuple[int], np.dtype[np.float64]],
    u: np.ndarray[tuple[int], np.dtype[np.float64]],
    L: float,
    dt: float,
) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
    k1 = _tso_f(x, u, L)
    k2 = _tso_f(x + 0.5 * dt * k1, u, L)
    k3 = _tso_f(x + 0.5 * dt * k2, u, L)
    k4 = _tso_f(x + dt * k3, u, L)
    return x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def _tso_step_jac(
    x: np.ndarray[tuple[int], np.dtype[np.float64]],
    u: np.ndarray[tuple[int], np.dtype[np.float64]],
    L: float,
    dt: float,
    eps: float = 1e-6,
) -> tuple[
    np.ndarray[tuple[int], np.dtype[np.float64]],
    np.ndarray[tuple[int, int], np.dtype[np.float64]],
    np.ndarray[tuple[int, int], np.dtype[np.float64]],
]:
    f0 = _tso_rk4(x, u, L, dt)
    A = np.empty((6, 6))
    B = np.empty((6, 2))
    for i in range(6):
        d = np.zeros(6)
        d[i] = eps
        A[:, i] = (_tso_rk4(x + d, u, L, dt) - f0) / eps
    for i in range(2):
        d = np.zeros(2)
        d[i] = eps
        B[:, i] = (_tso_rk4(x, u + d, L, dt) - f0) / eps
    return f0, A, B
