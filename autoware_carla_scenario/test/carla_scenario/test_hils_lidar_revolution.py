"""hils.lidar_revolution's LidarRevolution.

``_OriginalLidarRevolution`` is ``hils.measurements.LidarRevolution`` as it was
before the move (#838), copied verbatim.  Where the arcs end on revolution
boundaries (a tick's arc divides 360 degrees), the moved class must gather
every stream of arcs into the same revolutions, keeping the same state
between.  Elsewhere the original emitted the arc past 360 degrees with the
revolution it completed (#1122); the moved class splits that arc by azimuth,
which the tests below check on arcs laid out as CARLA's ray-cast LiDAR lays
them out.
"""

from __future__ import annotations

import math
import random
from typing import List, Optional, Tuple

import numpy as np
import numpy.typing as npt
import pytest

from autoware_carla_scenario.hils import measurements
from autoware_carla_scenario.hils.lidar_revolution import LidarRevolution

FloatPoints = npt.NDArray[np.float32]

_REVOLUTION_TOLERANCE_DEG = 1e-3


class _OriginalLidarRevolution:
    """Gathers a LiDAR's per-tick arcs into whole revolutions.

    A measurement sweeps ``rotation_frequency * 360 * dt`` degrees, ``dt``
    being the simulated time since the previous one; :meth:`add` returns the
    points of a revolution once the arcs add up to one, and keeps the rest
    for the next.  A LiDAR that turns once a tick (or once a ``sensor_tick``)
    yields each measurement as it comes.

    Args:
        rotation_frequency: The blueprint's ``rotation_frequency``, Hz.
        first_dt: The simulated time the first measurement covers (the
            world's tick length).
    """

    _per_second: float
    _first_dt: float
    _time: Optional[float]
    _swept: float
    _parts: List[FloatPoints]

    def __init__(self, rotation_frequency: float, first_dt: float) -> None:
        if rotation_frequency <= 0.0 or first_dt <= 0.0:
            raise ValueError("rotation_frequency and first_dt must be positive")
        self._per_second = 360.0 * rotation_frequency
        self._first_dt = first_dt
        self._time = None
        self._swept = 0.0
        self._parts = []

    def add(self, time: float, points: FloatPoints) -> Optional[FloatPoints]:
        """Add the measurement taken at *time*; a whole revolution, or ``None``."""
        dt = self._first_dt if self._time is None else time - self._time
        if dt <= 0.0:  # a new episode, its clock restarted: start over
            self._parts.clear()
            self._swept = 0.0
            dt = self._first_dt
        self._time = time
        self._parts.append(points)
        self._swept += self._per_second * dt
        if self._swept + _REVOLUTION_TOLERANCE_DEG < 360.0:
            return None
        self._swept = max(0.0, self._swept - 360.0)
        if self._swept < _REVOLUTION_TOLERANCE_DEG:
            self._swept = 0.0
        revolution = (
            self._parts[0] if len(self._parts) == 1 else np.concatenate(self._parts)
        )
        self._parts = []
        return revolution


def _points(rng: random.Random, serial: int) -> FloatPoints:
    """A few points (possibly none), each row tagged with *serial*."""
    count = rng.choice([0, 1, 2, 5])
    points = np.full((count, 4), float(serial), np.float32)
    points[:, 3] = np.float32(rng.random())
    return points


def _times(rng: random.Random, dt: float, steps: int) -> List[float]:
    """Tick times: steady, and restarted clocks (so arcs end on boundaries).

    Jittered and skipped ticks make arcs that cross a boundary, which the
    original emitted whole (#1122): :func:`test_a_carla_lidar_stream` covers
    them.
    """
    times: List[float] = []
    now = 0.0
    for _ in range(steps):
        kind = rng.random()
        if kind < 0.08:
            now = rng.choice([0.0, dt])  # a new episode
        elif kind < 0.12:
            pass  # the same time again
        else:
            now += dt
        times.append(now)
    return times


def _same(got: Optional[FloatPoints], want: Optional[FloatPoints]) -> None:
    if want is None:
        assert got is None
        return
    assert got is not None
    assert got.dtype == want.dtype
    assert got.shape == want.shape
    assert np.array_equal(got, want)


def _assert_same_state(
    moved: LidarRevolution, original: _OriginalLidarRevolution
) -> None:
    assert moved._per_second == original._per_second
    assert moved._first_dt == original._first_dt
    assert moved._time == original._time
    assert moved._swept == original._swept
    assert len(moved._parts) == len(original._parts)
    for a, b in zip(moved._parts, original._parts):
        assert a is b


def test_measurements_re_exports_the_moved_class() -> None:
    assert measurements.LidarRevolution is LidarRevolution
    assert "LidarRevolution" in measurements.__all__


@pytest.mark.parametrize(
    ("rotation_frequency", "first_dt"),
    [(0.0, 0.05), (-1.0, 0.05), (10.0, 0.0), (10.0, -0.1), (0.0, 0.0)],
)
def test_the_same_arguments_are_refused(
    rotation_frequency: float, first_dt: float
) -> None:
    with pytest.raises(ValueError, match="must be positive"):
        _OriginalLidarRevolution(rotation_frequency, first_dt)
    with pytest.raises(ValueError, match="must be positive"):
        LidarRevolution(rotation_frequency, first_dt)


@pytest.mark.parametrize(
    ("seed", "rotation_frequency", "first_dt"),
    [
        (seed, frequency, dt)
        for seed, (frequency, dt) in enumerate(
            # Every pair whose arc (frequency * 360 * dt) divides 360 degrees.
            [
                (0.5, 1.0),
                (5.0, 0.05),
                (5.0, 0.1),
                (10.0, 0.01),
                (10.0, 0.05),
                (10.0, 0.1),
                (20.0, 0.05),
                (30.0, 1.0 / 30.0),
                (100.0, 0.01),
            ]
        )
    ],
)
def test_streams_gather_into_the_same_revolutions(
    seed: int, rotation_frequency: float, first_dt: float
) -> None:
    rng = random.Random(seed)
    for _ in range(5):
        moved = LidarRevolution(rotation_frequency, first_dt)
        original = _OriginalLidarRevolution(rotation_frequency, first_dt)
        for serial, time in enumerate(_times(rng, first_dt, 200)):
            points = _points(rng, serial)
            got = moved.add(time, points)
            want = original.add(time, points)
            _same(got, want)
            if want is not None and len(original._parts) == 0 and want is points:
                assert got is points  # a single arc is yielded as it came
            _assert_same_state(moved, original)


def test_a_stream_of_steady_ticks_matches() -> None:
    # 10 Hz at 20 Hz ticks, with float sums of tick lengths.
    moved = LidarRevolution(10.0, 0.05)
    original = _OriginalLidarRevolution(10.0, 0.05)
    rng = random.Random(7)
    time = 0.0
    yielded = 0
    for serial in range(1000):
        time += 0.05
        points = _points(rng, serial)
        want = original.add(time, points)
        _same(moved.add(time, points), want)
        yielded += want is not None
        _assert_same_state(moved, original)
    assert yielded == 500


class _CarlaLidar:
    """Arcs as CARLA's ray-cast LiDAR measures them.

    Its horizontal angle starts at 0 and grows by ``rotation_frequency * 360
    * dt`` a tick; a ray at angle ``h`` points at yaw ``h - 180`` (``atan2(y,
    x)`` in the sensor frame), and the buffer holds the points channel by
    channel, each channel's in the order it turned.  A ray is shot every
    ``step`` degrees, at the middle of its step; each point's intensity is
    the ray's index (its angle ``(index + 0.5) * step``), its z the channel.
    """

    def __init__(self, rotation_frequency: float, channels: int, step: float):
        self.per_second = 360.0 * rotation_frequency
        self.channels = channels
        self.step = step
        self.next_ray = 0

    def arc(self, dt: float) -> FloatPoints:
        end = int(round(self.per_second * dt / self.step)) + self.next_ray
        rays = np.arange(self.next_ray, end)
        self.next_ray = end
        yaw = np.radians((rays + 0.5) * self.step - 180.0)
        per_channel = [
            np.stack(
                [
                    10.0 * np.cos(yaw),
                    10.0 * np.sin(yaw),
                    np.full(len(rays), float(channel)),
                    rays.astype(np.float64),
                ],
                axis=1,
            )
            for channel in range(self.channels)
        ]
        return np.concatenate(per_channel).astype(np.float32)


def _rays(revolution: FloatPoints, channel: int) -> List[int]:
    return sorted(int(r) for r in revolution[revolution[:, 2] == channel, 3])


@pytest.mark.parametrize(
    ("rotation_frequency", "dt"),
    [
        (15.0, 0.05),  # 270 degrees a tick (#1122)
        (10.0, 0.05),  # 180, dividing 360
        (7.0, 0.05),  # 126
        (13.0, 0.05),  # 234
        (19.0, 0.05),  # 342
        (10.0, 1.0 / 30.0),  # 120, dividing 360
        (25.0, 1.0 / 30.0),  # 300
        (2.5, 0.1),  # 90, dividing 360
        (8.0, 0.1),  # 288
    ],
)
def test_each_revolution_covers_every_azimuth_once(
    rotation_frequency: float, dt: float
) -> None:
    channels, step = 4, 0.5
    per_revolution = int(round(360.0 / step))
    lidar = _CarlaLidar(rotation_frequency, channels, step)
    revolution = LidarRevolution(rotation_frequency, dt)
    emitted: List[FloatPoints] = []
    time = 0.0
    for _ in range(60):
        time += dt
        whole = revolution.add(time, lidar.arc(dt))
        if whole is not None:
            emitted.append(whole)
    assert len(emitted) == int(60 * rotation_frequency * dt)
    for index, whole in enumerate(emitted):
        assert whole.dtype == np.float32 and whole.shape[1] == 4
        assert len(whole) == channels * per_revolution
        first = index * per_revolution
        for channel in range(channels):
            assert _rays(whole, channel) == list(range(first, first + per_revolution))
    # What is left is the start of the next revolution, nothing more.
    pending = np.concatenate(revolution._parts) if revolution._parts else None
    rays_pending = [] if pending is None else _rays(pending, 0)
    assert rays_pending == list(range(len(emitted) * per_revolution, lidar.next_ray))


@pytest.mark.parametrize("lost", [0, 1, 3])
@pytest.mark.parametrize(
    ("rotation_frequency", "dt"),
    [
        (15.0, 0.05),  # 270 degrees a tick
        (10.0, 0.05),  # 180, dividing 360
        (7.0, 0.05),  # 126
        (25.0, 1.0 / 30.0),  # 300
        (1.0, 0.05),  # 18: arcs that end before azimuth 0
    ],
)
def test_revolutions_start_at_the_start_angle(
    rotation_frequency: float, dt: float, lost: int
) -> None:
    # hilspy's rotating codecs date a revolution from azimuth 0, horizontal
    # angle 180 (#3989): every revolution starts there, from the ray the
    # sweep reaches there first, wherever the first arc that arrives starts.
    channels, step = 2, 0.5
    per_revolution = int(round(360.0 / step))
    lidar = _CarlaLidar(rotation_frequency, channels, step)
    revolution = LidarRevolution(rotation_frequency, dt, 360.0, start_angle=180.0)
    assert revolution.start_angle == 180.0
    time = 0.0
    for _ in range(lost):  # measured, never delivered
        time += dt
        lidar.arc(dt)
    emitted: List[FloatPoints] = []
    starts: List[float] = []
    for _ in range(int(round(4.0 / (rotation_frequency * dt))) + 2):
        time += dt
        whole = revolution.add(time, lidar.arc(dt))
        if whole is not None:
            emitted.append(whole)
            assert revolution.start_time is not None
            starts.append(revolution.start_time)
    assert len(emitted) >= 3
    # The first whole revolution from azimuth 0 after the first arc arrived.
    first_ray = (lost * rotation_frequency * dt * 360.0) / step
    first = per_revolution // 2 + per_revolution * math.ceil(
        (first_ray - per_revolution // 2) / per_revolution
    )
    for index, whole in enumerate(emitted):
        begin = first + index * per_revolution
        for channel in range(channels):
            assert _rays(whole, channel) == list(range(begin, begin + per_revolution))
        # It started when the sweep reached azimuth 0 (to a ray: the arcs'
        # starts are read off their points).
        per_ray = step / (360.0 * rotation_frequency)
        assert starts[index] == pytest.approx(begin * per_ray, abs=per_ray)


@pytest.mark.parametrize(
    ("rotation_frequency", "dt", "empty"),
    [
        # 57 degrees a tick; the first arc's leading 15 degrees hit nothing.
        (19.0, 1.0 / 120.0, (20.0, 195.0)),
        (10.0, 0.05, (180.0, 200.0)),
        (13.0, 0.05, (180.0, 190.0)),
    ],
)
def test_a_sweep_read_off_a_late_first_point_catches_up(
    rotation_frequency: float, dt: float, empty: Tuple[float, float]
) -> None:
    # A sweep read off the first arc's first point is ahead of the sensor's
    # by the leading rays that hit nothing.  With revolutions starting at
    # the codec's zero rather than at that point, the rays at the seam went
    # into two revolutions, the earlier copies dated late (#3989): the next
    # arcs' points show by how much, and the sweep catches up.
    per_second = 360.0 * rotation_frequency
    revolution = LidarRevolution(rotation_frequency, dt, 360.0, start_angle=180.0)
    angle = 0  # CARLA's horizontal angle, whole degrees: one ray each
    emitted: List[FloatPoints] = []
    delivered: List[int] = []
    starts: List[float] = []
    for tick in range(1, int(round(6.0 / (rotation_frequency * dt))) + 1):
        end = math.ceil(per_second * dt * tick - 1e-9)
        rays = np.arange(angle, end)
        angle = end
        azimuth = (rays - 180.0) % 360.0
        rays = rays[(azimuth < empty[0]) | (azimuth >= empty[1])]
        yaw = np.radians(rays - 180.0)
        points = np.stack(
            [10.0 * np.cos(yaw), 10.0 * np.sin(yaw), np.zeros(len(rays)), rays],
            axis=1,
        ).astype(np.float32)
        delivered.extend(rays.tolist())
        whole = revolution.add(dt * tick, points)
        if whole is not None:
            emitted.append(whole)
            assert revolution.start_time is not None
            starts.append(revolution.start_time)
    assert len(emitted) >= 4
    seen: List[int] = []
    for index, whole in enumerate(emitted):
        held = sorted(int(r) for r in whole[:, 3])
        seen.extend(held)
        # One revolution from the codec's zero (horizontal angle 180) ...
        window = (held[0] - 180) // 360
        assert (held[-1] - 180) // 360 == window, (index, held[0], held[-1])
        # ... with every ray it holds that the sensor measured.
        assert held == [r for r in delivered if (r - 180) // 360 == window], index
        # It started when the sweep reached it, to a ray.
        assert starts[index] == pytest.approx(
            (180 + 360 * window) / per_second, abs=1.0 / per_second
        )
    assert len(seen) == len(set(seen))  # no ray in two revolutions


def _revolution_starts(
    rotation_frequency: float,
    dt: float,
    lost: Tuple[int, ...],
    empty: Tuple[float, float],
    ticks: int = 40,
) -> List[float]:
    """When each revolution a sensor's stream (1 degree rays, from tick 1,
    *lost* ticks never delivered, no hits at azimuths [*empty*)) yields
    started, revolutions starting at azimuth 0."""
    per_second = 360.0 * rotation_frequency
    revolution = LidarRevolution(rotation_frequency, dt, 360.0, start_angle=180.0)
    angle = 0
    starts: List[float] = []
    for tick in range(1, ticks + 1):
        end = math.ceil(per_second * dt * tick - 1e-9)
        rays = np.arange(angle, end)
        angle = end
        if tick in lost:
            continue
        azimuth = (rays - 180.0) % 360.0
        rays = rays[(azimuth < empty[0]) | (azimuth >= empty[1])]
        yaw = np.radians(rays - 180.0)
        points = np.stack(
            [10.0 * np.cos(yaw), 10.0 * np.sin(yaw), np.zeros(len(rays)), rays],
            axis=1,
        ).astype(np.float32)
        if revolution.add(dt * tick, points) is not None:
            assert revolution.start_time is not None
            starts.append(revolution.start_time)
    return starts


def test_a_revolution_after_a_whole_one_starts_after_it_ended() -> None:
    # An arc of a whole revolution (two lost ticks) is one; the sweep read
    # off the next arc may reach back into it by the slack its missing hits
    # leave: the next revolution started 43 ms before the whole one ended,
    # and hilspy, pacing each from its stamp, sent packets back in time.
    period = 1.0 / 7.0
    starts = _revolution_starts(7.0, 0.05, (6, 7), (120.0, 270.0))
    assert len(starts) >= 5
    assert all(b - a >= period - 1e-9 for a, b in zip(starts, starts[1:])), starts


@pytest.mark.parametrize("rotation_frequency", [7.0, 10.0, 15.0])
@pytest.mark.parametrize(
    "empty",
    [(0.0, 0.0), (120.0, 270.0), (90.0, 180.0), (0.0, 150.0), (270.0, 360.0)],
)
def test_revolutions_are_a_period_apart_whatever_ticks_are_lost(
    rotation_frequency: float, empty: Tuple[float, float]
) -> None:
    period = 1.0 / rotation_frequency
    for first in range(2, 12):
        for count in (1, 2, 3):
            lost = tuple(range(first, first + count))
            starts = _revolution_starts(rotation_frequency, 0.05, lost, empty, 30)
            assert len(starts) >= 3, lost
            gaps = [b - a for a, b in zip(starts, starts[1:])]
            assert min(gaps) >= period - 1e-9, (lost, gaps)


def test_15_hz_at_20_hz_ticks_emits_360_degree_revolutions() -> None:
    lidar = _CarlaLidar(15.0, 1, 1.0)
    revolution = LidarRevolution(15.0, 0.05)
    sizes = []
    for tick in range(1, 9):
        whole = revolution.add(0.05 * tick, lidar.arc(0.05))
        if whole is not None:
            sizes.append(len(whole))
    assert sizes == [360] * 6


def test_an_arc_of_a_whole_revolution_or_more_is_one() -> None:
    # 15 Hz: 270 degrees a tick, then a tick of 0.1 s (540 degrees).
    lidar = _CarlaLidar(15.0, 2, 1.0)
    revolution = LidarRevolution(15.0, 0.05)
    assert revolution.add(0.05, lidar.arc(0.05)) is None
    slow = lidar.arc(0.1)
    assert revolution.add(0.15, slow) is slow  # the arc as it came
    assert revolution._parts == []
    # The next revolutions start where that arc ended (at 810 degrees).
    emitted = []
    time = 0.15
    for _ in range(8):
        time += 0.05
        whole = revolution.add(time, lidar.arc(0.05))
        if whole is not None:
            emitted.append(whole)
    assert len(emitted) == 6
    for index, whole in enumerate(emitted):
        first = 810 + 360 * index
        for channel in range(2):
            assert _rays(whole, channel) == list(range(first, first + 360))


def test_a_restart_after_a_split_starts_at_the_sensors_start() -> None:
    revolution = LidarRevolution(15.0, 0.05)
    lidar = _CarlaLidar(15.0, 1, 1.0)
    revolution.add(0.05, lidar.arc(0.05))
    assert revolution.add(0.10, lidar.arc(0.05)) is not None
    # A new episode (a new sensor turning from 0).
    lidar = _CarlaLidar(15.0, 1, 1.0)
    assert revolution.add(0.05, lidar.arc(0.05)) is None
    whole = revolution.add(0.10, lidar.arc(0.05))
    assert whole is not None and _rays(whole, 0) == list(range(360))


class _Sensor:
    """CARLA's ray-cast LiDAR as RayCastSemanticLidar.cpp turns it.

    Its horizontal angle starts at 0 when it is spawned and grows by
    ``rotation_frequency * 360 * dt`` every tick, measured or not; a tick
    shoots the rays from where the angle was, first ray included, each at yaw
    ``angle - 180``, and lays the hits out channel by channel.  Rays are
    ``step`` degrees apart, on multiples of ``step`` (so some fall exactly on
    a revolution's start); each point's intensity is the ray's index, its z
    the channel.  A ray misses with probability ``miss``.
    """

    def __init__(
        self,
        rotation_frequency: float,
        rng: random.Random,
        channels: int = 3,
        step: float = 0.5,
        miss: float = 0.1,
    ) -> None:
        self.per_second = 360.0 * rotation_frequency
        self.rng = rng
        self.channels = channels
        self.step = step
        self.miss = miss
        self.angle = 0.0
        self.np_rng = np.random.default_rng(rng.randrange(2**32))

    def tick(self, dt: float) -> FloatPoints:
        arc = self.per_second * dt
        first = math.ceil(self.angle / self.step - 1e-9)
        end = math.ceil((self.angle + arc) / self.step - 1e-9)
        self.angle += arc
        rays = np.tile(np.arange(first, end, dtype=np.float64), self.channels)
        channel = np.repeat(np.arange(self.channels, dtype=np.float64), end - first)
        hit = self.np_rng.random(len(rays)) >= self.miss
        rays, channel = rays[hit], channel[hit]
        yaw = np.radians(rays * self.step - 180.0)
        distance = 5.0 + 20.0 * self.np_rng.random(len(rays))
        return np.stack(
            [distance * np.cos(yaw), distance * np.sin(yaw), channel, rays], axis=1
        ).astype(np.float32)


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize(
    ("rotation_frequency", "dt"),
    [
        (15.0, 0.05),  # 270 degrees a tick (#1122)
        (10.0, 0.05),  # 180, dividing 360
        (7.0, 0.05),  # 126
        (19.0, 0.05),  # 342
        (25.0, 1.0 / 30.0),  # 300
        (10.0, 1.0 / 30.0),  # 120, dividing 360
        (1.0, 0.05),  # 18
    ],
)
def test_a_carla_lidar_stream(seed: int, rotation_frequency: float, dt: float) -> None:
    """Jittered and long ticks, lost measurements and new sensors.

    Every revolution holds the rays measured from the first ray of the
    first arc that arrived (a sensor's first measurements may not), through
    360 degrees, each ray once.  An arc of a whole revolution or more, by
    the time since the measurement before (which a lost one lengthens), is
    one as it came, and the next revolution starts with the next arc.
    """
    rng = random.Random(seed)
    revolution = LidarRevolution(rotation_frequency, dt)
    per_second = 360.0 * rotation_frequency
    per_revolution = 720  # rays 0.5 degrees apart
    time = 0.0
    last = 0.0  # when the measurement before was taken
    sensor: Optional[_Sensor] = None
    start: Optional[int] = None  # the first ray of the current revolution
    pending: List[FloatPoints] = []
    emitted = 0
    for _ in range(400):
        kind = rng.random()
        if sensor is None or (kind < 0.02 and time > 5.0 * dt):
            # A new episode: a new sensor, the clock started over (so the
            # first measurement that arrives is not after the last one),
            # its first measurements lost or not.
            sensor = _Sensor(rotation_frequency, rng)
            time = 0.0
            start = None
            pending = []
            for _ in range(rng.choice([0, 0, 1, 3])):
                time += dt
                sensor.tick(dt)
            step = dt  # a whole tick, as first_dt says
            last = time
        elif kind < 0.06:
            step = dt * rng.uniform(1.0, 30.0)  # a long tick
        elif kind < 0.35:
            step = dt * rng.uniform(0.75, 1.25)  # jitter
        else:
            step = dt
        lost = start is not None and rng.random() < 0.1
        short = 360.0 - per_second * (time + step - last)
        if not lost and 0.0 < short < 2.0:
            # Within a few rays of a whole revolution, an arc's first ray
            # (where its revolution starts) and its last fall either side of
            # the cut: make it a whole revolution.
            step += (short + 1.0) / per_second
        time += step
        points = sensor.tick(step)
        if lost:
            continue  # lost on the way
        whole = revolution.add(time, points)
        swept, last = per_second * (time - last), time
        if swept + _REVOLUTION_TOLERANCE_DEG >= 360.0:
            assert whole is points
            pending = []
            start = None
            continue
        if start is None and len(points):
            start = int(points[:, 3].min())
        pending.append(points)
        assert start is not None  # three channels: no arc misses every ray
        if whole is None:
            assert sensor.angle < (start + per_revolution + 1) * 0.5
            continue
        emitted += 1
        assert sensor.angle >= (start + per_revolution - 1) * 0.5
        gathered = np.concatenate(pending)
        rays = gathered[:, 3].astype(np.int64)
        inside = (rays >= start) & (rays < start + per_revolution)
        want = gathered[inside]
        assert np.array_equal(
            whole[np.lexsort((whole[:, 3], whole[:, 2]))],
            want[np.lexsort((want[:, 3], want[:, 2]))],
        )
        pending = [gathered[~inside]]
        start += per_revolution
    assert emitted > 0


@pytest.mark.parametrize("lost", [1, 2, 3])
def test_revolutions_start_where_the_first_arc_that_arrives_does(lost: int) -> None:
    # CARLA turns a LiDAR from the tick it is spawned on; the measurements
    # taken before the bridge's listen() took hold never arrive.
    sensor = _Sensor(15.0, random.Random(lost), miss=0.0)
    for _ in range(lost):
        sensor.tick(0.05)
    revolution = LidarRevolution(15.0, 0.05)
    first = 540 * lost  # 270 degrees, 540 rays a tick
    emitted = []
    for tick in range(1, 9):
        whole = revolution.add(0.05 * tick, sensor.tick(0.05))
        if whole is not None:
            emitted.append(whole)
    assert len(emitted) == 6
    for index, whole in enumerate(emitted):
        for channel in range(3):
            rays = sorted(int(r) for r in whole[whole[:, 2] == channel, 3])
            begin = first + 720 * index
            assert rays == list(range(begin, begin + 720))


class _FovSensor:
    """A ray-cast LiDAR with a ``horizontal_fov``, as RayCastSemanticLidar.cpp
    turns it (#1125).

    Its horizontal angle grows by ``rotation_frequency * fov * dt`` a tick,
    modulo ``fov``; a ray at angle ``h`` points at yaw ``h - fov / 2``, so the
    rays cover azimuths [-fov/2, fov/2).  Rays are ``step`` degrees apart on
    multiples of ``step`` of the angle turned since the sensor was spawned;
    each point's intensity is that ray's index, its z the channel.
    """

    def __init__(
        self,
        rotation_frequency: float,
        fov: float,
        channels: int = 2,
        step: float = 0.5,
    ) -> None:
        self.per_second = fov * rotation_frequency
        self.fov = fov
        self.channels = channels
        self.step = step
        self.turned = 0.0  # unbounded: the angle is this modulo fov

    def tick(self, dt: float) -> FloatPoints:
        arc = self.per_second * dt
        first = math.ceil(self.turned / self.step - 1e-9)
        end = math.ceil((self.turned + arc) / self.step - 1e-9)
        self.turned += arc
        rays = np.tile(np.arange(first, end, dtype=np.float64), self.channels)
        channel = np.repeat(np.arange(self.channels, dtype=np.float64), end - first)
        yaw = np.radians(np.fmod(rays * self.step, self.fov) - 0.5 * self.fov)
        return np.stack(
            [10.0 * np.cos(yaw), 10.0 * np.sin(yaw), channel, rays], axis=1
        ).astype(np.float32)


@pytest.mark.parametrize("horizontal_fov", [-1.0, 0.0, 360.5, 720.0, math.nan])
def test_a_field_of_view_outside_a_revolution_is_refused(
    horizontal_fov: float,
) -> None:
    with pytest.raises(ValueError, match="horizontal_fov must be in"):
        LidarRevolution(10.0, 0.05, horizontal_fov)


@pytest.mark.parametrize(
    ("rotation_frequency", "first_dt"),
    [
        (math.nan, 0.05),
        (math.inf, 0.05),
        (-math.inf, 0.05),
        (10.0, math.nan),
        (10.0, math.inf),
    ],
)
def test_a_non_finite_frequency_or_tick_is_refused(
    rotation_frequency: float, first_dt: float
) -> None:
    # NaN passes a ``<= 0`` check, which the original made alone (#1478).
    with pytest.raises(ValueError, match="must be finite"):
        LidarRevolution(rotation_frequency, first_dt)


@pytest.mark.parametrize("lost", [0, 1, 3])
@pytest.mark.parametrize(
    ("horizontal_fov", "rotation_frequency", "dt"),
    [
        (180.0, 15.0, 0.05),  # 135 degrees a tick
        (180.0, 10.0, 0.05),  # 90, dividing the field of view
        (120.0, 7.0, 0.05),  # 42
        (90.0, 19.0, 0.05),  # 85.5
        (270.0, 25.0, 1.0 / 30.0),  # 225
        (359.0, 15.0, 0.05),  # 269.25
    ],
)
def test_each_revolution_sweeps_the_field_of_view_once(
    horizontal_fov: float, rotation_frequency: float, dt: float, lost: int
) -> None:
    """A revolution is one sweep of ``horizontal_fov`` degrees, not 360."""
    sensor = _FovSensor(rotation_frequency, horizontal_fov)
    for _ in range(lost):  # measured before the bridge listened
        sensor.tick(dt)
    began = sensor.turned  # where the first arc to arrive starts
    first = math.ceil(began / sensor.step - 1e-9)  # its first ray
    per_revolution = int(round(horizontal_fov / sensor.step))
    revolution = LidarRevolution(rotation_frequency, dt, horizontal_fov)
    emitted: List[FloatPoints] = []
    for tick in range(1, 61):
        whole = revolution.add(dt * tick, sensor.tick(dt))
        if whole is not None:
            emitted.append(whole)
    assert len(emitted) == int((sensor.turned - began) / horizontal_fov + 1e-9)
    for index, whole in enumerate(emitted):
        begin = first + index * per_revolution
        for channel in range(sensor.channels):
            assert _rays(whole, channel) == list(range(begin, begin + per_revolution))


def test_an_arc_of_the_whole_field_of_view_is_one_revolution() -> None:
    # 180 degrees at 20 Hz, 20 Hz ticks: the field of view a tick.
    sensor = _FovSensor(20.0, 180.0)
    revolution = LidarRevolution(20.0, 0.05, 180.0)
    for tick in range(1, 5):
        points = sensor.tick(0.05)
        assert revolution.add(0.05 * tick, points) is points


@pytest.mark.parametrize("lost", [0, 2])
@pytest.mark.parametrize(
    ("horizontal_fov", "rotation_frequency", "dt", "drops"),
    [
        # #1128: 126 degrees a tick; measurement 19 sweeps 504 degrees (a
        # whole revolution), 21 sweeps 252 with the points of 126.
        (360.0, 7.0, 0.05, (16, 17, 18, 20)),
        (360.0, 7.0, 0.05, (16, 17, 18, 20, 23)),  # and one lost later
        (360.0, 5.0, 0.05, (10, 11, 12, 14, 15)),  # 90, dividing 360
        (120.0, 7.0, 0.05, (10, 11, 13)),  # 42 a tick
        (270.0, 7.0, 0.05, (10, 11, 13)),  # 94.5
        (180.0, 3.0, 0.05, (10, 11, 12, 13, 14, 15, 17, 18)),  # 27
    ],
)
def test_revolutions_after_a_whole_one_start_where_a_lost_arc_did(
    horizontal_fov: float,
    rotation_frequency: float,
    dt: float,
    drops: tuple[int, ...],
    lost: int,
) -> None:
    """Measurements lost right after an arc of a whole revolution (#1128).

    The next arc that arrives spans the lost ticks too, but holds only its
    own tick's points: the revolutions start where the arc did (where the
    sensor was when the first of those ticks began), not at its first
    point.
    """
    sensor = _FovSensor(rotation_frequency, horizontal_fov)
    for _ in range(lost):  # measured before the bridge listened
        sensor.tick(dt)
    per_revolution = int(round(horizontal_fov / sensor.step))
    revolution = LidarRevolution(rotation_frequency, dt, horizontal_fov)
    whole_arc = False  # the last arc that arrived was a whole revolution
    began: Optional[float] = None  # where the arc after it started
    arrived: Optional[int] = None  # the first ray that arc holds
    received: set[int] = set()  # the rays measured since
    emitted: List[FloatPoints] = []
    previous = -1
    for tick in range(60):
        if whole_arc and began is None:
            began = sensor.turned
        points = sensor.tick(dt)
        if tick in drops:
            continue
        whole = revolution.add(dt * (tick + 1), points)
        if (tick - previous) * dt * sensor.per_second >= horizontal_fov:
            assert whole is points
            whole_arc, began, emitted = True, None, []
        elif began is not None:
            if arrived is None:
                arrived = int(points[:, 3].min())
            received.update(int(ray) for ray in points[:, 3])
            if whole is not None:
                emitted.append(whole)
        previous = tick
    assert began is not None and arrived is not None
    first = math.ceil(began / sensor.step - 1e-9)
    assert arrived > first  # the arc's first ticks were lost
    assert len(emitted) >= 3
    for index, whole in enumerate(emitted):
        begin = first + index * per_revolution
        for channel in range(sensor.channels):
            assert _rays(whole, channel) == [
                ray for ray in range(begin, begin + per_revolution) if ray in received
            ]


def _missing(
    points: FloatPoints, step: float, fov: float, sector: tuple
) -> FloatPoints:
    """*points* less those of rays at horizontal angles in *sector*, (start,
    width) degrees: rays that hit nothing, across every channel."""
    start, width = sector
    angle = np.fmod(points[:, 3].astype(np.float64) * step, fov)
    return points[(angle - start) % fov >= width]


def test_a_long_tick_after_a_whole_revolution_starts_at_its_first_point() -> None:
    """A world that does not tick at a fixed step: an arc of 1.8 ticks is one
    long tick, not lost measurements, whichever of its rays hit (#1128)."""
    sensor = _FovSensor(7.0, 360.0)  # 126 degrees in the first 0.05 s
    revolution = LidarRevolution(7.0, 0.05, 360.0)
    time = 0.0
    for dt in (0.05, 0.05, 0.05, 0.2):  # the last: 504 degrees
        time += dt
        revolution.add(time, sensor.tick(dt))
    began = sensor.turned  # 882: 162 of a revolution
    first = math.ceil(began / sensor.step - 1e-9)
    per_revolution = int(round(360.0 / sensor.step))
    # 302.4 degrees, to 1184.4, its last 100 hitting nothing: [4.4, 104.4).
    long_tick = _missing(sensor.tick(0.12), sensor.step, 360.0, (4.4, 100.0))
    time += 0.12
    assert revolution.add(time, long_tick) is None
    emitted: List[FloatPoints] = []
    for _ in range(20):
        time += 0.05
        whole = revolution.add(time, sensor.tick(0.05))
        if whole is not None:
            emitted.append(whole)
    assert len(emitted) >= 3
    for index, whole in enumerate(emitted):
        begin = first + index * per_revolution
        rays = range(begin, begin + per_revolution)
        missed = range(math.ceil(1084.4 / sensor.step), math.ceil(1184.4 / sensor.step))
        want = [ray for ray in rays if ray not in missed]
        for channel in range(sensor.channels):
            assert _rays(whole, channel) == want


@pytest.mark.parametrize("ticks", [2, 3, 5])
@pytest.mark.parametrize("horizontal_fov", [360.0, 270.0, 120.0])
def test_an_arc_of_whole_ticks_that_swept_its_points_starts_at_its_first_point(
    horizontal_fov: float, ticks: int
) -> None:
    """An arc of whole ticks after a whole revolution whose points span more
    than a tick swept them all: a renderer that sweeps the time since the
    last measurement it rendered (carla_canvas, after a frame it did not
    render), or a long tick.  Its first point is where it started (#1128)."""
    sensor = _FovSensor(3.0, horizontal_fov)  # 0.15 of the fov a tick
    revolution = LidarRevolution(3.0, 0.05, horizontal_fov)
    time = 0.0
    for dt in (0.05, 0.05, 0.05, 0.4):  # the last: 1.2 revolutions
        time += dt
        revolution.add(time, sensor.tick(dt))
    began = sensor.turned
    first = math.ceil(began / sensor.step - 1e-9)
    per_revolution = int(round(horizontal_fov / sensor.step))
    time += 0.05 * ticks
    assert revolution.add(time, sensor.tick(0.05 * ticks)) is None
    emitted: List[FloatPoints] = []
    for _ in range(20):
        time += 0.05
        whole = revolution.add(time, sensor.tick(0.05))
        if whole is not None:
            emitted.append(whole)
    assert len(emitted) >= 3
    for index, whole in enumerate(emitted):
        begin = first + index * per_revolution
        for channel in range(sensor.channels):
            assert _rays(whole, channel) == list(range(begin, begin + per_revolution))


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("horizontal_fov", [360.0, 270.0, 120.0])
def test_revolutions_start_where_the_sweep_did_whatever_was_lost(
    horizontal_fov: float, seed: int
) -> None:
    """At a fixed world step, revolutions start where the sweep did, whatever
    measurements are lost: where the first arc that arrives started, then
    where each arc of a whole revolution ended (#1128).  The upper channel's
    rays hit nothing at random (sky); the lower one's all hit."""
    rng = random.Random(seed)
    rotation_frequency, dt = 7.0, 0.05
    sensor = _FovSensor(rotation_frequency, horizontal_fov)
    for _ in range(rng.randint(0, 3)):  # measured before the bridge listened
        sensor.tick(dt)
    revolution = LidarRevolution(rotation_frequency, dt, horizontal_fov)
    began = sensor.turned
    starts: List[float] = []  # where each revolution emitted should start
    emitted: List[FloatPoints] = []
    for tick in range(1, 81):
        points = sensor.tick(dt)
        if tick > 1 and rng.random() < 0.3:
            continue  # lost
        sky = np.array([rng.random() < 0.5 for _ in range(points.shape[0])])
        points = points[(points[:, 2] == 0.0) | ~sky]
        whole = revolution.add(dt * tick, points)
        if whole is points:
            began = sensor.turned
        elif whole is not None:
            emitted.append(whole)
            starts.append(began)
    assert len(emitted) >= 3
    for whole, start in zip(emitted, starts):
        angles = whole[:, 3].astype(np.float64) * sensor.step
        index = np.floor((angles - start + 1e-6) / horizontal_fov)
        assert np.all(index == index[0])  # one sweep of the sensor's


def _spin(
    xyz: List[tuple], measured: float, motion: tuple, timestamp: float, period: float
) -> np.ndarray:
    """Re-observe points measured at once; *motion* is ``(vx, vy, vz, wz)`` or all six."""
    if len(motion) == 4:
        motion = (*motion[:3], 0.0, 0.0, motion[3])
    # float64 points: Python takes any float dtype; hils.lidar_spin's
    # annotation names hils.bridge's float32 revolution, which the library
    # check calls it with (test_hils_lidar_spin.py pins both).
    points: np.ndarray = np.array([[x, y, z, 0.5] for x, y, z in xyz], np.float64)
    n = len(points)
    return measurements.spin_lidar_points(
        points,
        np.full(n, measured),
        np.tile(np.array(motion, np.float64), (n, 1)),
        timestamp,
        measurements.ray_times(points, period),
    )


def test_a_moving_sensor_sees_points_from_where_it_was_at_their_ray() -> None:
    # Driving forward at 10 m/s: the ray straight ahead fires 50 ms before the
    # arc was measured, from 0.5 m further back; the one straight behind 50 ms
    # after (azimuth 180: half a 0.2 s revolution after the timestamp).
    out = _spin(
        [(20.0, 0.0, 0.0), (-20.0, 0.0, 0.0)], 1.0, (10.0, 0.0, 0.0, 0.0), 0.95, 0.2
    )
    assert out[0, 0] == pytest.approx(20.5)
    assert out[1, 0] == pytest.approx(-20.5)
    assert out[:, 3].tolist() == [0.5, 0.5]


def test_a_turning_sensor_sees_points_turned_the_other_way() -> None:
    # Turning x toward y (CARLA's right) at 0.1 rad/s; the ray ahead fires
    # 0.1 s after the arc: the sensor turned 0.01 rad right, the point is
    # 0.01 rad to its left (negative y).  Small angles: first order.
    out = _spin([(10.0, 0.0, 1.0)], 0.0, (0.0, 0.0, 0.0, 0.1), 0.1, 0.1)
    assert out[0, 0] == pytest.approx(10.0 * math.cos(0.01), abs=1e-3)
    assert out[0, 1] == pytest.approx(-10.0 * math.sin(0.01), abs=1e-4)
    assert out[0, 2] == pytest.approx(1.0)


def test_a_pitching_sensor_sees_points_ahead_move_vertically() -> None:
    # Nose down at 0.2 rad/s: 0.1 s later the sensor looks 0.02 rad lower, so
    # a point 10 m ahead on its axis appears higher.  CARLA's angular velocity
    # follows the left-hand rule in its left-handed frame: positive about y
    # (right) turns z toward x, the nose down (its recorded pitch falls at
    # that rate).
    out = _spin([(10.0, 0.0, 0.0)], 0.0, (0.0, 0.0, 0.0, 0.0, 0.2, 0.0), 0.1, 0.1)
    assert out[0, 2] == pytest.approx(10.0 * 0.02, rel=1e-3)
    assert out[0, 0] == pytest.approx(10.0)


def test_a_spinning_sensor_s_cloud_round_trips() -> None:
    # A static world seen by a sensor moving and turning steadily: the points
    # CARLA casts at two instants, re-observed, are what a turning sensor sees
    # at each ray's time.
    v, w, period = (8.0, 0.5), 0.2, 0.1
    world = np.random.default_rng(3).uniform(-30, 30, (200, 2))

    def pose(t: float) -> tuple:
        return v[0] * t, v[1] * t, w * t

    def to_sensor(t: float, xy: np.ndarray) -> np.ndarray:
        px, py, th = pose(t)
        c, s = math.cos(th), math.sin(th)
        rel = xy - (px, py)
        return np.stack(
            [c * rel[:, 0] + s * rel[:, 1], -s * rel[:, 0] + c * rel[:, 1]], axis=1
        )

    pts, measured, motion = [], [], []
    for t in (0.05, 0.10):
        local = to_sensor(t, world)
        th = w * t
        vs = (
            math.cos(th) * v[0] + math.sin(th) * v[1],
            -math.sin(th) * v[0] + math.cos(th) * v[1],
        )
        pts.append(
            np.column_stack([local, np.zeros(len(local)), np.full(len(local), 0.5)])
        )
        measured.append(np.full(len(local), t))
        motion.append(np.tile([vs[0], vs[1], 0.0, 0.0, 0.0, w], (len(local), 1)))
    points, measured_a, motion_a = (
        np.concatenate(pts),
        np.concatenate(measured),
        np.concatenate(motion),
    )
    rays = measurements.ray_times(points, period)
    start = float(np.mean(measured_a - rays))
    out = measurements.spin_lidar_points(points, measured_a, motion_a, start, rays)
    for o, r in zip(out, rays):
        t = start + r
        px, py, th = pose(t)
        c, s = math.cos(th), math.sin(th)
        wx, wy = c * o[0] - s * o[1] + px, s * o[0] + c * o[1] + py
        assert np.min(np.hypot(world[:, 0] - wx, world[:, 1] - wy)) < 0.02


def test_float32_points_on_epoch_times_keep_their_time() -> None:
    # CARLA's points are float32; the wall clock's times are epoch seconds,
    # which a float32 holds to 128 s: the arithmetic must stay in float64.
    points = np.array([[20.0, 0.0, 0.0, 0.5]], np.float32)
    now = 1794402883.08
    out = measurements.spin_lidar_points(
        points,
        np.array([now + 0.05]),
        np.array([[10.0, 0.0, 0.0, 0.0, 0.0, 0.0]]),
        now,
        measurements.ray_times(points, 0.1),
    )
    assert out[0, 0] == pytest.approx(20.5)


def test_steady_starts_never_step_back_on_jittering_ticks() -> None:
    # CARLA's ticks on the wall clock, as measured on a HILS run: a revolution
    # every 100.35 ms on average, jittering by 3 ms.  Dated as measured, 4 in
    # 10 revolutions started before the last one's packets ended.
    period = 0.1
    rng = np.random.default_rng(7)
    now = 1794402883.08
    measured = now + np.arange(2000) * 0.10035 + rng.normal(0.0, 0.003, 2000)
    starts: List[float] = []
    for m in measured:
        starts.append(
            measurements.steady_revolution_start(
                float(m), starts[-1] if starts else None, period
            )
        )
    steps = np.diff(starts)
    assert starts[0] == measured[0]
    assert steps.min() >= period - 1e-6  # epoch seconds round at ~0.2 us
    # Close to the measurement still (the points are re-observed for the rest).
    assert np.abs(np.array(starts) - measured).max() < 0.02
    assert abs(np.mean(np.array(starts) - measured)) < 0.005


def test_a_steady_start_restarts_on_a_measurement_a_period_off() -> None:
    start = measurements.steady_revolution_start
    assert start(10.0, None, 0.1) == 10.0
    assert start(10.1, 10.0, 0.1) == pytest.approx(10.1)
    # Late by 10 ms: a fifth of it.
    assert start(10.11, 10.0, 0.1) == pytest.approx(10.102)
    # Early: kept on the period.
    assert start(10.09, 10.0, 0.1) == pytest.approx(10.1)
    # A revolution missed, or a stall: on the measurement again.
    assert start(10.25, 10.0, 0.1) == 10.25
    assert start(9.95, 10.0, 0.1) == 9.95


def _arc(start_deg: float, arc_deg: float, n: int = 90) -> FloatPoints:
    """*n* points over the horizontal angles [start, start + arc) of a 360
    degree LiDAR, as CARLA lays them out (azimuth = angle - 180)."""
    yaw = np.radians(start_deg + arc_deg * np.arange(n) / n - 180.0)
    points = np.zeros((n, 4), np.float32)
    points[:, 0] = 10.0 * np.cos(yaw)
    points[:, 1] = 10.0 * np.sin(yaw)
    return points


@pytest.mark.parametrize(
    ("times", "expected"),
    [
        # A quarter turn a tick: the revolution ends with the fourth arc.
        ([0.025, 0.05, 0.075, 0.1], 0.0),
        # Three ticks of 0.04 s (144 degrees each): the third arc crosses the
        # revolution's end 0.02 s before it was measured.
        ([0.04, 0.08, 0.12], 0.0),
        # A renderer that skipped frames: an arc of a whole revolution.
        ([0.15], 0.05),
    ],
)
def test_a_revolution_knows_when_it_started(
    times: List[float], expected: float
) -> None:
    first_dt = times[0] if len(times) > 1 else 0.15
    revolution = LidarRevolution(10.0, first_dt)
    assert revolution.start_time is None
    previous = 0.0
    result = None
    for time in times:
        arc = 3600.0 * (time - previous)
        result = revolution.add(time, _arc(3600.0 * previous % 360.0, min(arc, 360.0)))
        previous = time
    assert result is not None
    assert revolution.start_time == pytest.approx(expected, abs=1e-9)
