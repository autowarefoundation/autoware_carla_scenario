"""A recorded scene's road users, as tracks a replay places in the world.

A :class:`Recording` is what :class:`~autoware_carla_scenario.ReplayTrafficAction`
replays: every road user of a recorded scene but its ego, each a
:class:`RecordedTrack` of box centres and headings in Autoware's ``map``
frame, timed in seconds from the recording's first frame.  The readers of
the formats it comes from (:mod:`.t4_scene`, :mod:`.t4_dataset`) build one;
this module knows no format, and no CARLA: it is numpy alone.

Between two samples a track is interpolated -- its centre linearly, its
heading the short way round -- unless they are farther apart than the gap
the replay allows (``max_gap_s``, up to :data:`GAP_TOLERANCE`:
:func:`is_gap`): the road user was not seen in between, so it is not
shown.  Before its first sample and after its last -- and on
either side of such a gap -- a track is held for half the recording's sample
interval (:attr:`Recording.step_s`), so a road user seen on one frame alone
is shown for about that frame.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import numpy.typing as npt

from ..kinematics.angle import normalize_angle_rad
from .place import EgoPath

__all__ = [
    "KINDS",
    "PEDESTRIAN",
    "VEHICLE_KINDS",
    "RecordedPose",
    "RecordedTrack",
    "GAP_TOLERANCE",
    "Recording",
    "TrackSamples",
    "frame_step",
    "is_gap",
    "log_skipped",
    "tracks_of",
]

logger = logging.getLogger(__name__)

#: The kinds of road user a recording's tracks have: the T4 categories the
#: framework writes (``t4_settings.category_of``) and reads back.
VEHICLE_KINDS: tuple[str, ...] = ("car", "truck", "bus", "motorcycle", "bicycle")
#: A pedestrian's kind.
PEDESTRIAN = "pedestrian"
#: Every kind a track may have.
KINDS: tuple[str, ...] = (*VEHICLE_KINDS, PEDESTRIAN)

#: How far (relative) two samples may be farther apart than ``max_gap_s``
#: and still not be a gap: sample times are read from integer micro- or
#: nanosecond stamps, so a 10 Hz recording's intervals come out a hair either
#: side of 0.1 s, and a ``max_gap_s`` of 0.1 has to take them all (#3764).
GAP_TOLERANCE = 1e-3


def is_gap(dt: float, max_gap_s: float) -> bool:
    """Whether two samples *dt* (s) apart are a gap the road user was not
    seen in: more than *max_gap_s* apart, beyond :data:`GAP_TOLERANCE`."""
    return dt > max_gap_s * (1.0 + GAP_TOLERANCE)


@dataclass(frozen=True)
class RecordedPose:
    """Where a track is at a time, in the ``map`` frame: its box's centre
    ``(x, y, z)`` (m), its heading *yaw* (rad, counter-clockwise from x), and
    its velocity ``(vx, vy)`` (m/s) and *yaw_rate* (rad/s) on the samples it
    is between: at or before its first sample, those towards its second; 0
    after its last."""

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
        # A NaN pose would be sent to the world, an infinite yaw raise
        # mid-run in math.cos (#4157); the readers name the row first.
        for name, values in (
            ("times_s", self.times_s),
            ("centres", self.centres),
            ("yaws", self.yaws),
            ("size", np.asarray(self.size, dtype=np.float64)),
        ):
            if not bool(np.all(np.isfinite(values))):
                raise ValueError(
                    f"track {self.track_id!r}: its {name} are not all finite"
                )

    @property
    def end_s(self) -> float:
        """Its last sample's time."""
        return float(self.times_s[-1])

    def pose_at(
        self, t: float, max_gap_s: float, hold_s: float
    ) -> Optional[RecordedPose]:
        """Where the track is at recording time *t*, or ``None`` where it is
        not: before its first sample or after its last by more than *hold_s*,
        or between two samples more than *max_gap_s* apart by more than
        *hold_s* from both."""
        times = self.times_s
        if t < times[0] - hold_s or t > times[-1] + hold_s:
            return None
        if t <= times[0]:
            # Already moving, so that the tick it is placed on carries it on
            # to where the next sample has it rather than holding it a tick.
            return self._sample(0, self._rates(0, max_gap_s))
        if t >= times[-1]:
            return self._sample(len(times) - 1)
        i = int(np.searchsorted(times, t, side="right")) - 1
        t0, t1 = float(times[i]), float(times[i + 1])
        dt = t1 - t0
        if is_gap(dt, max_gap_s):
            # Not seen in between: held at either side of the gap as at the
            # track's ends, so a sample between two gaps shows too (#3190).
            if t - t0 <= hold_s:
                return self._sample(i)
            if t1 - t <= hold_s:
                return self._sample(i + 1, self._rates(i + 1, max_gap_s))
            return None
        a = (t - t0) / dt
        c0, c1 = self.centres[i], self.centres[i + 1]
        turn = normalize_angle_rad(float(self.yaws[i + 1]) - float(self.yaws[i]))
        x, y, z = (c0 + a * (c1 - c0)).tolist()
        return RecordedPose(
            x=float(x),
            y=float(y),
            z=float(z),
            yaw=normalize_angle_rad(float(self.yaws[i]) + a * turn),
            vx=float(c1[0] - c0[0]) / dt,
            vy=float(c1[1] - c0[1]) / dt,
            yaw_rate=turn / dt,
        )

    def _rates(self, i: int, max_gap_s: float) -> tuple[float, float, float]:
        """``(vx, vy, yaw_rate)`` between samples *i* and *i* + 1; zero where
        there is no next sample or the two are more than *max_gap_s* apart."""
        if i + 1 >= len(self.times_s):
            return (0.0, 0.0, 0.0)
        dt = float(self.times_s[i + 1] - self.times_s[i])
        if is_gap(dt, max_gap_s):
            return (0.0, 0.0, 0.0)
        c0, c1 = self.centres[i], self.centres[i + 1]
        turn = normalize_angle_rad(float(self.yaws[i + 1]) - float(self.yaws[i]))
        return (float(c1[0] - c0[0]) / dt, float(c1[1] - c0[1]) / dt, turn / dt)

    def _sample(
        self, i: int, rates: tuple[float, float, float] = (0.0, 0.0, 0.0)
    ) -> RecordedPose:
        x, y, z = self.centres[i].tolist()
        vx, vy, yaw_rate = rates
        return RecordedPose(
            float(x), float(y), float(z), float(self.yaws[i]), vx, vy, yaw_rate
        )


@dataclass(frozen=True)
class Recording:
    """A recorded scene's road users.

    Attributes:
        tracks: Every track, in the order the recording first has them.
        duration_s: From the recording's first frame to its last (s).
        step_s: Its frames' interval (s): the median of the intervals of its
            frames, or 0 for a recording of one frame.
        source: What it was read from, for the log.
        ego: The recorded ego's drive, where the recording's reader has it.
    """

    tracks: tuple[RecordedTrack, ...]
    duration_s: float
    step_s: float
    source: str
    ego: Optional[EgoPath] = None

    def __post_init__(self) -> None:
        seen: set[str] = set()
        for track in self.tracks:
            if track.track_id in seen:
                raise ValueError(f"{self.source}: track {track.track_id!r} twice")
            seen.add(track.track_id)

    @property
    def hold_s(self) -> float:
        """How long a track is held before its first and after its last
        sample, and on either side of a gap (#3190): half of :attr:`step_s`."""
        return 0.5 * self.step_s


def frame_step(times_s: npt.NDArray[np.float64]) -> float:
    """The median interval of the frame times *times_s* (s); 0 for one."""
    if len(times_s) < 2:
        return 0.0
    return float(np.median(np.diff(times_s)))


@dataclass
class TrackSamples:
    """The samples of one road user a reader gathers, in any order."""

    kind: str
    times_s: list[float] = field(default_factory=list)
    centres: list[tuple[float, float, float]] = field(default_factory=list)
    yaws: list[float] = field(default_factory=list)
    sizes: list[tuple[float, float, float]] = field(default_factory=list)

    def add(
        self,
        t: float,
        centre: tuple[float, float, float],
        yaw: float,
        size: tuple[float, float, float],
    ) -> None:
        """One sample: at *t* (s), its box centre, heading (rad) and
        ``(length, width, height)``."""
        self.times_s.append(t)
        self.centres.append(centre)
        self.yaws.append(yaw)
        self.sizes.append(size)

    def track(self, track_id: str) -> RecordedTrack:
        """The track of the samples, sorted by time; of samples at one time,
        the first is kept."""
        times = np.asarray(self.times_s, dtype=np.float64)
        # A stable sort keeps the first of a time first; np.unique the first.
        order = np.argsort(times, kind="stable")
        _, first = np.unique(times[order], return_index=True)
        kept = order[first]
        size = np.median(np.asarray(self.sizes, dtype=np.float64)[kept], axis=0)
        return RecordedTrack(
            track_id=track_id,
            kind=self.kind,
            size=(float(size[0]), float(size[1]), float(size[2])),
            times_s=times[kept],
            centres=np.asarray(self.centres, dtype=np.float64).reshape(-1, 3)[kept],
            yaws=np.asarray(self.yaws, dtype=np.float64)[kept],
        )


def tracks_of(gathered: Mapping[str, TrackSamples]) -> tuple[RecordedTrack, ...]:
    """The tracks of what a reader *gathered*, by when each is first seen."""
    tracks = (samples.track(track_id) for track_id, samples in gathered.items())
    return tuple(sorted(tracks, key=lambda track: float(track.times_s[0])))


def log_skipped(skipped: Counter[str], source: str) -> None:
    """Log what a reader of *source* left out, and why."""
    for why, count in skipped.items():
        logger.info("%s: %d %s left out of the replay", source, count, why)
