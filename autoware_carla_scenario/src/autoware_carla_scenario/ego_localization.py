"""Where the running ego's stack believes the ego is, and how far that is off.

An ego driven by a stack that localizes itself -- Autoware, through the
bridge (:meth:`~autoware_carla_scenario.autoware_bridge.base.AutowareBridge.latest_localization`)
-- publishes the newest estimate it has every tick
(:func:`publish_ego_localization`), in CARLA's world frame, and the run's
metric frames record it
(:class:`~autoware_carla_scenario.metric_frames.FrameRecorder`).  Once the
run is over, the replay of its frames
(:mod:`~autoware_carla_scenario.metric_batch`) compares each estimate with
where the ego really was at the estimate's stamp (:func:`truth_at`,
:func:`localization_reading`), and the localization metrics
(``localization_error_m``, ...; docs/metrics.md, "Localization") read the
result.

The estimate is compared at ``base_link``, where the stack localizes: the
ground truth is the ego actor's origin moved along its heading by the
``base_link`` offset the estimate carries.  Comparing at the actor's origin
instead would turn a heading error into a position error.  The comparison is
horizontal: the actor's origin is not at the height of the road, where
``base_link`` is.

Like :mod:`~autoware_carla_scenario.ego_base_link`, the published estimate
is process-wide and per run: the ego clears it when its scenario ends
(:func:`clear_ego_localization`), and
:class:`~autoware_carla_scenario.ScenarioRunner` clears it before each run.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from .kinematics.angle import normalize_angle_deg

__all__ = [
    "LocalizationEstimate",
    "LocalizationReading",
    "clear_ego_localization",
    "ego_localization",
    "localization_reading",
    "publish_ego_localization",
    "truth_at",
]

#: How far, in seconds, an estimate's stamp may lie outside the ground truth
#: recorded and still be compared with its nearest end: a stamp half a tick
#: (at 20 Hz) before the first frame or after the last.
TRUTH_SLACK_S = 0.025


@dataclass(frozen=True)
class LocalizationEstimate:
    """A localization estimate of the ego, in CARLA's world frame and units.

    Attributes:
        stamp_s: The estimate's stamp: CARLA's simulated time (the world
            snapshot's ``elapsed_seconds``), which the stack's ``/clock`` is.
        x: Where the stack puts its ``base_link``, CARLA world x (metres).
        y: CARLA world y (metres).
        z: CARLA world z (metres).
        yaw: The heading the stack estimates, CARLA's (degrees).
        base_link_offset_m: Metres along the ego's x axis from its actor's
            origin to the stack's ``base_link`` (negative: behind it), what
            the ground truth is moved by to be compared.
    """

    stamp_s: float
    x: float
    y: float
    z: float
    yaw: float
    base_link_offset_m: float


@dataclass(frozen=True)
class LocalizationReading:
    """How far a localization estimate was off, as a frame reads it.

    Every error is ``None`` when there was no ground truth at the estimate's
    stamp, and ``inf`` when the estimate's position or heading is not finite
    (a diverged filter), so that it fails a condition on it rather than
    reading nothing; :attr:`age_s` is ``None`` when the frame's simulated
    time is not known.

    Attributes:
        position_m: Horizontal distance from the true ``base_link``.
        lateral_m: Its part across the ego's true heading, unsigned.
        longitudinal_m: Its part along the ego's true heading, unsigned.
        yaw_deg: The heading error, unsigned, in ``[0, 180]`` degrees (``inf``
            for an estimate that is not finite).
        age_s: How old the estimate was in the frame: the frame's simulated
            time less the estimate's stamp.
    """

    position_m: Optional[float]
    lateral_m: Optional[float]
    longitudinal_m: Optional[float]
    yaw_deg: Optional[float]
    age_s: Optional[float]


#: The running ego's newest estimate; None when it published none.
_ESTIMATE: list[Optional[LocalizationEstimate]] = [None]


def publish_ego_localization(estimate: Optional[LocalizationEstimate]) -> None:
    """The running ego's stack's newest estimate is *estimate* (``None``: it
    has reported none yet)."""
    _ESTIMATE[0] = estimate


def ego_localization() -> Optional[LocalizationEstimate]:
    """The estimate :func:`publish_ego_localization` published last, or
    ``None``."""
    return _ESTIMATE[0]


def clear_ego_localization() -> None:
    """Forget the running ego's estimate: its scenario has ended."""
    _ESTIMATE[0] = None


def truth_at(
    track: list[tuple[float, float, float, float]], stamp_s: float
) -> Optional[tuple[float, float, float]]:
    """Where the ego was at *stamp_s*: its ``(x, y, yaw)`` interpolated
    linearly in *track*, the yaw the short way round.

    Args:
        track: ``(time, x, y, yaw)`` of the ego actor's origin, in CARLA's
            frame, by simulated time, increasing.
        stamp_s: The simulated time asked for.

    Returns:
        ``None`` when *stamp_s* is more than :data:`TRUTH_SLACK_S` outside
        the track, or the track is empty; the nearest end within it.
    """
    count = len(track)
    if count == 0:
        return None
    first = track[0]
    last = track[count - 1]
    if stamp_s <= first[0]:
        if first[0] - stamp_s > TRUTH_SLACK_S:
            return None
        return (first[1], first[2], first[3])
    if stamp_s >= last[0]:
        if stamp_s - last[0] > TRUTH_SLACK_S:
            return None
        return (last[1], last[2], last[3])
    # The last sample at or before the stamp, by bisection.
    low = 0
    high = count - 1
    while high - low > 1:
        middle = (low + high) // 2
        if track[middle][0] <= stamp_s:
            low = middle
        else:
            high = middle
    before = track[low]
    after = track[high]
    span = after[0] - before[0]
    if span <= 0.0:
        return (before[1], before[2], before[3])
    k = (stamp_s - before[0]) / span
    yaw = before[3] + k * normalize_angle_deg(after[3] - before[3])
    return (
        before[1] + k * (after[1] - before[1]),
        before[2] + k * (after[2] - before[2]),
        yaw,
    )


def localization_reading(
    estimate: LocalizationEstimate,
    truth: Optional[tuple[float, float, float]],
    frame_time_s: Optional[float],
) -> LocalizationReading:
    """How far *estimate* was off from *truth*, read in a frame at
    *frame_time_s*.

    Args:
        estimate: The estimate, at ``base_link``.
        truth: The ego actor's origin ``(x, y, yaw)`` at the estimate's stamp
            (:func:`truth_at`), or ``None`` when there is none.
        frame_time_s: The frame's simulated time, on the stamp's clock, or
            ``None`` when it is not known.
    """
    age: Optional[float] = None
    if frame_time_s is not None:
        known: float = frame_time_s
        age = known - estimate.stamp_s
    if truth is None:
        return LocalizationReading(None, None, None, None, age)
    if not (
        math.isfinite(estimate.x)
        and math.isfinite(estimate.y)
        and math.isfinite(estimate.yaw)
    ):
        # Broken, not unread: it fails the run loudly (docs/metrics.md).
        return LocalizationReading(math.inf, math.inf, math.inf, math.inf, age)
    true_x, true_y, true_yaw = truth
    heading = math.radians(true_yaw)
    cos_h = math.cos(heading)
    sin_h = math.sin(heading)
    offset = estimate.base_link_offset_m
    dx = estimate.x - (true_x + offset * cos_h)
    dy = estimate.y - (true_y + offset * sin_h)
    along = dx * cos_h + dy * sin_h
    across = -dx * sin_h + dy * cos_h
    return LocalizationReading(
        math.hypot(dx, dy),
        abs(across),
        abs(along),
        abs(normalize_angle_deg(estimate.yaw - true_yaw)),
        age,
    )
