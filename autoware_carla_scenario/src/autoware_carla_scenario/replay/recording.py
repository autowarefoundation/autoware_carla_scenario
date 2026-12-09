"""A recorded scene's road users, as tracks a replay places in the world.

A :class:`Recording` is what :class:`~autoware_carla_scenario.ReplayTrafficAction`
replays: every road user of a recorded scene but its ego, each a
:class:`RecordedTrack` of box centres and headings in Autoware's ``map``
frame, timed in seconds from the recording's first frame.  The readers of
the formats it comes from (:mod:`.t4_scene`, :mod:`.t4_dataset`) build one;
this module knows no format, and no CARLA: it is numpy alone.

Between two samples a track is interpolated -- its centre linearly, its
heading the short way round -- unless they are farther apart than the gap
the replay allows (``max_gap_s``): the road user was not seen in between,
so it is not shown.  Before its first sample and after its last a track is
held for half the recording's sample interval (:attr:`Recording.step_s`), so
a road user seen on one frame alone is shown for about that frame.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
import numpy.typing as npt

__all__ = [
    "KINDS",
    "PEDESTRIAN",
    "VEHICLE_KINDS",
    "RecordedPose",
    "RecordedTrack",
    "Recording",
    "frame_step",
    "track_from_samples",
]

#: The kinds of road user a recording's tracks have: the T4 categories the
#: framework writes (``t4_settings.category_of``) and reads back.
VEHICLE_KINDS: tuple[str, ...] = ("car", "truck", "bus", "motorcycle", "bicycle")
#: A pedestrian's kind.
PEDESTRIAN = "pedestrian"
#: Every kind a track may have.
KINDS: tuple[str, ...] = (*VEHICLE_KINDS, PEDESTRIAN)


@dataclass(frozen=True)
class RecordedPose:
    """Where a track is at a time, in the ``map`` frame: its box's centre
    ``(x, y, z)`` (m), its heading *yaw* (rad, counter-clockwise from x), and
    its velocity ``(vx, vy)`` (m/s) and *yaw_rate* (rad/s) on the samples it
    is between (0 for a track held at its first or last one)."""

    x: float
    y: float
    z: float
    yaw: float
    vx: float = 0.0
    vy: float = 0.0
    yaw_rate: float = 0.0


@dataclass(frozen=True)
class RecordedTrack:
    """One road user of a recording.

    Attributes:
        track_id: Its id in the recording, unique among the tracks.
        kind: One of :data:`KINDS`.
        size: Its box's ``(length, width, height)`` (m): the median of its
            samples', which a recording may give each frame.
        times_s: ``(N,)`` sample times, strictly increasing, seconds from the
            recording's first frame.
        centres: ``(N, 3)`` box centres, ``map`` frame (m).
        yaws: ``(N,)`` headings, ``map`` frame (rad).
    """

    track_id: str
    kind: str
    size: tuple[float, float, float]
    times_s: npt.NDArray[np.float64]
    centres: npt.NDArray[np.float64]
    yaws: npt.NDArray[np.float64]

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"track {self.track_id!r}: unknown kind {self.kind!r}")
        n = len(self.times_s)
        if n == 0:
            raise ValueError(f"track {self.track_id!r} has no samples")
        if self.centres.shape != (n, 3) or self.yaws.shape != (n,):
            raise ValueError(
                f"track {self.track_id!r}: {n} times, centres "
                f"{self.centres.shape} and yaws {self.yaws.shape}"
            )
        if n > 1 and not bool(np.all(np.diff(self.times_s) > 0.0)):
            raise ValueError(f"track {self.track_id!r}: times are not increasing")

    @property
    def start_s(self) -> float:
        """Its first sample's time."""
        return float(self.times_s[0])

    @property
    def end_s(self) -> float:
        """Its last sample's time."""
        return float(self.times_s[-1])

    def pose_at(
        self, t: float, max_gap_s: float, hold_s: float
    ) -> Optional[RecordedPose]:
        """Where the track is at recording time *t*, or ``None`` where it is
        not: before its first sample or after its last by more than *hold_s*,
        or between two samples more than *max_gap_s* apart."""
        times = self.times_s
        if t < times[0] - hold_s or t > times[-1] + hold_s:
            return None
        if t <= times[0]:
            return self._sample(0)
        if t >= times[-1]:
            return self._sample(len(times) - 1)
        i = int(np.searchsorted(times, t, side="right")) - 1
        t0, t1 = float(times[i]), float(times[i + 1])
        dt = t1 - t0
        if dt > max_gap_s:
            return None
        a = (t - t0) / dt
        c0, c1 = self.centres[i], self.centres[i + 1]
        turn = _wrap(float(self.yaws[i + 1]) - float(self.yaws[i]))
        x, y, z = (c0 + a * (c1 - c0)).tolist()
        return RecordedPose(
            x=float(x),
            y=float(y),
            z=float(z),
            yaw=_wrap(float(self.yaws[i]) + a * turn),
            vx=float(c1[0] - c0[0]) / dt,
            vy=float(c1[1] - c0[1]) / dt,
            yaw_rate=turn / dt,
        )

    def _sample(self, i: int) -> RecordedPose:
        x, y, z = self.centres[i].tolist()
        return RecordedPose(float(x), float(y), float(z), float(self.yaws[i]))


@dataclass(frozen=True)
class Recording:
    """A recorded scene's road users.

    Attributes:
        tracks: Every track, in the order the recording first has them.
        duration_s: From the recording's first frame to its last (s).
        step_s: Its frames' interval (s): the median of the intervals of its
            frames, or 0 for a recording of one frame.
        source: What it was read from, for the log.
    """

    tracks: tuple[RecordedTrack, ...]
    duration_s: float
    step_s: float
    source: str

    def __post_init__(self) -> None:
        seen: set[str] = set()
        for track in self.tracks:
            if track.track_id in seen:
                raise ValueError(f"{self.source}: track {track.track_id!r} twice")
            seen.add(track.track_id)

    @property
    def hold_s(self) -> float:
        """How long a track is held before its first and after its last
        sample: half of :attr:`step_s`."""
        return 0.5 * self.step_s


def frame_step(times_s: npt.NDArray[np.float64]) -> float:
    """The median interval of the frame times *times_s* (s); 0 for one."""
    if len(times_s) < 2:
        return 0.0
    return float(np.median(np.diff(times_s)))


def track_from_samples(
    track_id: str,
    kind: str,
    times_s: list[float],
    centres: list[tuple[float, float, float]],
    yaws: list[float],
    sizes: list[tuple[float, float, float]],
) -> RecordedTrack:
    """A track of samples a reader gathered, sorted by time; of samples at
    one time, the first is kept."""
    order = sorted(range(len(times_s)), key=lambda k: times_s[k])
    kept: list[int] = []
    for k in order:
        if kept and times_s[k] <= times_s[kept[-1]]:
            continue
        kept.append(k)
    size = np.median(np.array([sizes[k] for k in kept], dtype=np.float64), axis=0)
    return RecordedTrack(
        track_id=track_id,
        kind=kind,
        size=(float(size[0]), float(size[1]), float(size[2])),
        times_s=np.array([times_s[k] for k in kept], dtype=np.float64),
        centres=np.array([centres[k] for k in kept], dtype=np.float64).reshape(-1, 3),
        yaws=np.array([yaws[k] for k in kept], dtype=np.float64),
    )


def _wrap(angle: float) -> float:
    """*angle* (rad) in ``[-pi, pi)``."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi
