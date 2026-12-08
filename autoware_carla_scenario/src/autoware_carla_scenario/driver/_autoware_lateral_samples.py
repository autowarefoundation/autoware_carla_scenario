"""The trajectory samples driver.autoware_lateral's lateral chain reads: the
trajectory optimiser's stage poses and its previous solution at this cycle's
stages (`_stage_samples()`, `_previous_at()`), and the MPC's stop handling's
look ahead of the nearest point (`_remaining_after_nearest()`).

driver.autoware_lateral re-exports every name here under the name it has
always had there; this module is pure numpy, so Codon checks it.
"""

from __future__ import annotations

import numpy as np

from .autoware_lateral_config import TsoParams

__all__ = [
    "_previous_at",
    "_remaining_after_nearest",
    "_stage_samples",
]


def _stage_samples(
    pts: np.ndarray[tuple[int, int], np.dtype[np.float64]], q: TsoParams
) -> tuple[
    np.ndarray[tuple[int, int], np.dtype[np.float64]],
    np.ndarray[tuple[int], np.dtype[np.float64]],
]:
    """The trajectory's poses at stages t = dt k (k = 1 .. horizon), as far as it
    reaches (sampled by time_from_start, a t = 0 point is the start, a shorter
    trajectory is tracked to its own end)."""
    t = pts[:, 5]
    yaw = np.unwrap(pts[:, 2])
    ts = q.dt * np.arange(1, q.horizon + 1)
    ts = ts[ts <= t[-1] + 1e-6]
    return (
        # np.column_stack, not np.c_, which Codon's numpy lacks: the same
        # (n, 3) array of the three columns.
        np.column_stack(
            (
                np.interp(ts, t, pts[:, 0]),
                np.interp(ts, t, pts[:, 1]),
                np.interp(ts, t, yaw),
            )
        ),
        ts,
    )


def _previous_at(
    prev_X: np.ndarray[tuple[int, int], np.dtype[np.float64]],
    age_s: float,
    N: int,
    dt: float,
) -> np.ndarray[tuple[int, int], np.dtype[np.float64]]:
    """The previous solution (states [M + 1, 6], stage 0 = its x0) at this cycle's
    stages 1 .. N: index k + age/dt, clamped to its horizon end."""
    idx = np.clip(np.arange(1, N + 1) + age_s / dt, 0, len(prev_X) - 1)
    out = np.empty((N, 4))
    for j in range(4):
        out[:, j] = np.interp(idx, np.arange(len(prev_X)), prev_X[:, j])
    return out


def _remaining_after_nearest(
    pts: np.ndarray[tuple[int, int], np.dtype[np.float64]],
    pose: tuple[float, float, float],
) -> tuple[float, float]:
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
