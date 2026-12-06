"""CARLA ray-cast LiDAR: one full revolution per sweep, a sweep every so many ticks.

Sweeps arrive asynchronously, like camera frames, into a small queue that drops
its oldest sweep when full and that the caller drains once per policy step;
:meth:`CarlaLidarSensor.latest_sweep` hands back the newest raw ``[N, 4]``
buffer in the sensor's own (left-handed) frame, with the frame it was taken on,
and the conversion into the rig frame is left to whoever sends it -- only a
sweep actually sent is worth converting.

A sweep costs the server one ray per point, every tick it is taken on: at a
million points a second that is most of what a tick costs.  A LiDAR read once a
policy step is therefore swept once a policy step (``sweep_interval_s``), not on
the ticks between, whose sweeps nobody would read.

The sweep a caller is handed carries the world's rain and fog as they are when
it is first read (:mod:`.lidar_weather`): on the frame it was taken on, or up to
one sweep interval after it, whose weather it then carries (#2265).  The
weather is read on the caller's thread: reading it in CARLA's listener would
be an RPC on the delivery thread, racing the next tick's weather all the same.
"""

from __future__ import annotations

import logging
import math
import queue
import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional, Tuple, Union

import numpy as np

from ..constants import FIXED_DELTA_SECONDS, tick_multiple
from ..seed import check_seed, check_whole_number, resolve_seed
from .base import FrameSchedule, drain, put_dropping_oldest, sensor_tick_s
from .lidar_weather import CARLA_FOG_DENSITY_SCALE, LidarWeather, apply_weather

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

logger = logging.getLogger(__name__)

__all__ = ["CarlaLidarSensor", "CarlaLidarSensorConfig"]

#: How long :meth:`CarlaLidarSensor.latest_sweep` waits for a sweep that is due, in
#: seconds.
_SWEEP_TIMEOUT: float = 1.0

#: How many sweeps the queue holds before the oldest is dropped.  Only the
#: newest sweep is ever read (:meth:`CarlaLidarSensor._keep`), and the newest is
#: always the last one put, so one would do; two also keeps the newest when a
#: sweep is delivered a frame late, after a newer one.
_SWEEP_QUEUE_SIZE: int = 2


#: The fewest points a laser casts each tick, on average, for CARLA to cast
#: any: it rounds the points per laser per tick half away from zero.
MIN_POINTS_PER_LASER_PER_TICK: float = 0.5


def min_points_per_second(channels: int, tick: float = FIXED_DELTA_SECONDS) -> int:
    """The fewest ``points_per_second`` a LiDAR of *channels* lasers (positive)
    can have and still sweep: :data:`MIN_POINTS_PER_LASER_PER_TICK` points a
    laser each *tick* (positive, in seconds; by default the runner's
    :data:`~autoware_carla_scenario.constants.FIXED_DELTA_SECONDS`), rounded up
    to a whole number (640 for 64 channels at the 0.05 s tick).  The HILS
    bridge checks its LiDARs by it too (:mod:`..hils.sensor_spec`, #2809)."""
    fewest = MIN_POINTS_PER_LASER_PER_TICK * channels / tick
    return max(1, int(math.ceil(fewest - 1e-9)))


def _points_per_sweep(channels: int, points_per_second: int) -> int:
    """The points CARLA casts in one sweep (one revolution, one tick): each of
    the *channels* lasers casts ``points_per_second * tick / channels`` rounded
    half away from zero, as the server's ``RoundHalfFromZero`` does -- not
    ``points_per_second * tick``, which the rounding is off from by up to half
    a point a laser (64 lasers at 2000 points a second cast 128, not 100).
    Rays that hit nothing, and those ``dropoff_general_rate`` drops, are not
    returned."""
    per_laser = points_per_second * FIXED_DELTA_SECONDS / channels
    return channels * int(math.floor(per_laser + 0.5))


@dataclass(frozen=True)
class CarlaLidarSensorConfig:
    """Blueprint attributes and mount of one ``sensor.lidar.ray_cast``.

    The mount is relative to the vehicle actor, in CARLA's convention (x forward,
    y right, z up, degrees), as for a camera.  The rotation frequency is not
    configurable: it is pinned to one revolution per simulation tick, so every
    sweep covers the full 360 degrees.  Left at CARLA's default, a sweep would be
    whatever arc the beam covered during one tick, and a policy trained on whole
    sweeps would see a pie slice.  Each sweep therefore casts
    ``channels * round(points_per_second * FIXED_DELTA_SECONDS / channels)``
    points, the per-laser count rounded half away from zero.

    Raises:
        ValueError: If a setting is out of its domain -- among them fewer than
            half a point per laser per tick (``points_per_second`` below
            :func:`min_points_per_second` of ``channels``), which CARLA casts
            as an empty sweep, and a field of view outside
            ``-90 <= lower_fov_deg < upper_fov_deg <= 90`` (#2766).
    """

    channels: int = 64
    range_m: float = 100.0
    points_per_second: int = 1_200_000
    upper_fov_deg: float = 15.0
    lower_fov_deg: float = -25.0
    #: CARLA drops this fraction of points at random by default (0.45); a policy
    #: expecting a real sensor's density wants none of that.  A fraction, from 0
    #: to 1.
    dropoff_general_rate: float = 0.0
    #: How much of the world's rain and fog the sweeps carry
    #: (:mod:`~autoware_carla_scenario.sensor.lidar_weather`): 0 none, as CARLA
    #: casts them; 1 the model as tuned; more exaggerates it.
    weather_noise: float = 1.0
    #: Seed of the weather noise, so a run repeats its sweeps; ``None`` takes
    #: the run's seed (:mod:`~autoware_carla_scenario.seed`) when it attaches,
    #: mixed with the sensor's own id (:class:`CarlaLidarSensor`'s
    #: ``sensor_id``), so that LiDARs left to the run's seed draw apart
    #: (#2018).  A seed given here is used as it is.
    noise_seed: Optional[int] = None
    #: The server's ``carla.Weather.FogDensityScale``, which the LiDAR's fog
    #: follows.  A scenario run sets it from ``server.fog_density_scale``;
    #: built by hand, match it to the server's.
    fog_density_scale: float = CARLA_FOG_DENSITY_SCALE
    position_x: float = 0.0
    position_y: float = 0.0
    position_z: float = 2.0
    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0

    def __post_init__(self) -> None:
        # The mapping is not coerced, so an int field may hold a float (a NaN
        # too), a bool or a string, and YAML reads 1.2e6 as a float.  A whole
        # number is kept as an int, so CARLA is handed "1200000", not
        # "1200000.0"; 64.5 is refused (#1472).
        object.__setattr__(
            self, "channels", check_whole_number("LiDAR channels", self.channels)
        )
        object.__setattr__(
            self,
            "points_per_second",
            check_whole_number("LiDAR points_per_second", self.points_per_second),
        )
        # Hydra reads ``=nan`` as a float, and a NaN fails every comparison
        # below, so the numbers are refused unless finite first (#1391); a
        # bool would be taken as 1.0 (range_m=true as 1 m) and a string
        # would fail with a TypeError naming no key, so neither is a number
        # (#1506).
        for key, value in (
            ("range_m", self.range_m),
            ("upper_fov_deg", self.upper_fov_deg),
            ("lower_fov_deg", self.lower_fov_deg),
            ("dropoff_general_rate", self.dropoff_general_rate),
            ("weather_noise", self.weather_noise),
            ("fog_density_scale", self.fog_density_scale),
            ("position_x", self.position_x),
            ("position_y", self.position_y),
            ("position_z", self.position_z),
            ("roll", self.roll),
            ("pitch", self.pitch),
            ("yaw", self.yaw),
        ):
            if isinstance(value, bool) or isinstance(value, str):
                raise ValueError(f"LiDAR {key} must be a number, got {value!r}")
            try:
                number = float(value)
            except TypeError:
                raise ValueError(f"LiDAR {key} must be a number, got {value!r}")
            if not math.isfinite(number):
                raise ValueError(f"LiDAR {key} must be finite, got {value}")
        seed = self.noise_seed
        if seed is not None:
            # A whole number, not negative: not 1.9 or True, which int()
            # would seed as 1.  Kept as an int, as the counts above are.
            object.__setattr__(self, "noise_seed", check_seed("LiDAR noise_seed", seed))
        if self.channels < 1:
            raise ValueError("LiDAR channels must be positive")
        if self.range_m <= 0.0 or self.points_per_second <= 0:
            raise ValueError("LiDAR range_m and points_per_second must be positive")
        # CARLA casts round(points_per_second * tick / channels) points per
        # laser each tick (the LiDAR turns once a tick) and none when that
        # rounds to 0: every sweep of the run would be empty, with only a
        # one-time "no LiDAR sweep" warning (#2766).
        fewest = min_points_per_second(self.channels)
        if self.points_per_second < fewest:
            raise ValueError(
                f"LiDAR points_per_second={self.points_per_second} over "
                f"channels={self.channels} casts "
                f"{self.points_per_second * FIXED_DELTA_SECONDS / self.channels:.3g} "
                f"points per laser per {FIXED_DELTA_SECONDS:g} s tick, which CARLA "
                f"rounds to none: points_per_second must be at least {fewest} "
                f"for {self.channels} channels"
            )
        # The lasers' elevations: CARLA takes any pair, but beyond straight up
        # or down a laser folds back over the vertical (#2766).
        if not -90.0 <= self.lower_fov_deg < self.upper_fov_deg <= 90.0:
            raise ValueError(
                "LiDAR lower_fov_deg must be below upper_fov_deg, both in "
                f"[-90, 90] degrees, got lower_fov_deg={self.lower_fov_deg}, "
                f"upper_fov_deg={self.upper_fov_deg}"
            )
        # CARLA takes the rate as the fraction of points it drops, and clamps
        # nothing: 45 empties every sweep and a negative rate drops none, both
        # without a word (#1767).
        if not 0.0 <= self.dropoff_general_rate <= 1.0:
            raise ValueError(
                "LiDAR dropoff_general_rate must be in [0, 1], "
                f"got {self.dropoff_general_rate}"
            )
        if self.weather_noise < 0.0:
            raise ValueError(
                f"LiDAR weather_noise must not be negative, got {self.weather_noise}"
            )
        if self.fog_density_scale <= 0.0:
            raise ValueError("LiDAR fog_density_scale must be positive")


class CarlaLidarSensor:
    """A ray-cast LiDAR attached to a CARLA actor.

    Args:
        config: Blueprint attributes and mount.
        sweep_interval_s: Simulated seconds between sweeps, a positive whole
            number of ticks; one tick (the default) sweeps on every tick.  Each
            sweep is still one whole revolution, taken within its tick.
        sensor_id: What tells this LiDAR from the others on the vehicle (a
            driver LiDAR's ``logical_id``); empty (the default) for its mount.
            Without a ``noise_seed`` of its own, its weather noise is drawn from
            the run's seed and this, so two LiDARs alike draw different noise
            and the same LiDAR the same in every run of a seed (#2018).  The
            noise of a sweep is drawn for its frame counted from the sensor's
            first read, not the server's frame, which a reused server keeps
            counting across runs (#2499).

    Raises:
        ValueError: If *sweep_interval_s* is not a positive whole number of ticks.
    """

    _config: CarlaLidarSensorConfig
    _sensor: Optional["carla.Actor"]
    #: ``(frame, raw [N, 4] float32)``, oldest first.  Bounded
    #: (:data:`_SWEEP_QUEUE_SIZE`): nothing drains it until the first
    #: :meth:`latest_sweep`, which may be many sweeps after attaching (a bridged
    #: stack still booting), so the listener drops the oldest sweep when it is
    #: full rather than block or hold every sweep.  A sweep dropped is one older
    #: than one kept, which :meth:`_keep` would have thrown away anyway.
    _sweeps: queue.Queue[Tuple[int, np.ndarray[tuple[int, int], np.dtype[np.float32]]]]
    _interval_ticks: int
    #: The newest sweep received, kept until a newer one arrives.
    _newest: Optional[Tuple[int, np.ndarray[tuple[int, int], np.dtype[np.float32]]]]
    #: The world whose weather the sweeps are degraded by, once attached.
    _world: Optional["carla.World"]
    #: The frame of the sweep the weather was last put on (in :attr:`_newest`).
    _weathered_frame: int
    #: The weather noise's seed: the config's, or the run's when it attaches.
    _noise_seed: int
    #: Mixed into the weather noise with :attr:`_noise_seed`: a hash of the
    #: sensor's id, when the config gives no ``noise_seed``; ``None`` when it
    #: does, whose noise is the seed's alone.
    _noise_stream: Optional[int]
    #: When :meth:`latest_sweep` waits for a sweep, and whether
    #: :attr:`_newest` is too old to hand out: a sweep is due an interval after
    #: the newest, or, before any, an interval after the attach, taken as the
    #: tick before the first read (#2228); one due that did not come is not
    #: waited for again until a sweep comes (#2018).  Its ``first_read`` also
    #: counts the weather noise's frames (:meth:`_noise_frame`).
    _schedule: FrameSchedule
    #: Moved on by :meth:`destroy`, under :attr:`_generation_lock`: a
    #: listener is bound to the generation it was attached in, and queues
    #: nothing once that is not the current one (#2323).
    _generation: int
    _generation_lock: threading.Lock

    def __init__(
        self,
        config: CarlaLidarSensorConfig,
        sweep_interval_s: float = FIXED_DELTA_SECONDS,
        sensor_id: str = "",
    ) -> None:
        ticks = tick_multiple(sweep_interval_s, "LiDAR sweep_interval_s")
        self._config = config
        self._sensor = None
        self._sweeps = queue.Queue(maxsize=_SWEEP_QUEUE_SIZE)
        self._interval_ticks = ticks
        self._newest = None
        self._world = None
        self._weathered_frame = -1
        self._noise_seed = resolve_seed(config.noise_seed)
        self._noise_stream = (
            None
            if config.noise_seed is not None
            else _stream_of(sensor_id if sensor_id else _mount_key(config))
        )
        self._schedule = FrameSchedule(ticks)
        self._generation = 0
        self._generation_lock = threading.Lock()

    @property
    def sweep_interval_ticks(self) -> int:
        """Ticks from one sweep to the next."""
        return self._interval_ticks

    @property
    def config(self) -> CarlaLidarSensorConfig:
        """Return the sensor configuration."""
        return self._config

    def attach(self, world: "carla.World", actor: "carla.Actor") -> None:
        """Spawn the LiDAR and attach it to *actor*.

        Raises:
            RuntimeError: If the sensor is already attached.
        """
        if self._sensor is not None:
            raise RuntimeError("CarlaLidarSensor is already attached")

        import typesafe_carla.carla as _carla  # noqa: PLC0415

        cfg = self._config
        self._noise_seed = resolve_seed(cfg.noise_seed)
        blueprint = world.get_blueprint_library().find("sensor.lidar.ray_cast")
        blueprint.set_attribute("channels", str(cfg.channels))
        blueprint.set_attribute("range", str(cfg.range_m))
        blueprint.set_attribute("points_per_second", str(cfg.points_per_second))
        blueprint.set_attribute("rotation_frequency", str(1.0 / FIXED_DELTA_SECONDS))
        blueprint.set_attribute("upper_fov", str(cfg.upper_fov_deg))
        blueprint.set_attribute("lower_fov", str(cfg.lower_fov_deg))
        if blueprint.has_attribute("dropoff_general_rate"):
            blueprint.set_attribute(
                "dropoff_general_rate", str(cfg.dropoff_general_rate)
            )
        if self._interval_ticks > 1:
            interval_s = self._interval_ticks * FIXED_DELTA_SECONDS
            blueprint.set_attribute("sensor_tick", str(sensor_tick_s(interval_s)))
        transform = _carla.Transform(
            _carla.Location(x=cfg.position_x, y=cfg.position_y, z=cfg.position_z),
            _carla.Rotation(roll=cfg.roll, pitch=cfg.pitch, yaw=cfg.yaw),
        )
        self._sensor = world.spawn_actor(blueprint, transform, attach_to=actor)
        self._world = world
        with self._generation_lock:
            generation = self._generation
        self._sensor.listen(lambda data: self._on_sensor_data(data, generation))
        logger.info(
            "CarlaLidarSensor attached: %d channels, %.0f m, %d pts/s "
            "(%d pts a sweep: one revolution a tick), "
            "a sweep every %d tick(s) -> %s",
            cfg.channels,
            cfg.range_m,
            cfg.points_per_second,
            _points_per_sweep(cfg.channels, cfg.points_per_second),
            self._interval_ticks,
            actor.type_id,
        )

    def _on_sensor_data(
        self,
        data: Union["carla.LidarMeasurement", "carla.SensorData"],
        generation: Optional[int] = None,
    ) -> None:
        """The sensor's listener, on a CARLA thread: hands the sweep to :meth:`_receive`.

        CARLA's Python API, and typesafe_carla's CPython package, call it with
        the ``carla.LidarMeasurement`` itself.  typesafe_carla's Codon library
        calls it with the ``carla.SensorData``, which ``as_lidar()`` turns into
        the measurement; the static check sees that branch, and Python, whose
        ``LidarMeasurement`` has no ``as_lidar``, never takes it.
        *generation* is the listener's (:meth:`_receive`).
        """
        if hasattr(data, "as_lidar"):
            self._receive(data.as_lidar(), generation)
        else:
            self._receive(data, generation)

    def _receive(
        self, measurement: "carla.LidarMeasurement", generation: Optional[int] = None
    ) -> None:
        """Queue the raw buffer; copying it is all the callback thread does.

        The queue is bounded: when it is full the oldest sweep is dropped, never
        this one, and the callback never blocks.  *generation* is the one the
        listener was attached in (``None`` for the current one): CARLA may
        still be inside the callback when ``stop()`` returns, so a sweep of a
        sensor :meth:`destroy` let go is dropped: the generation is checked,
        and the sweep queued, under the lock :meth:`destroy` moves it on under
        before draining the queue (#2323).
        """
        try:
            if TYPE_CHECKING:
                # typesafe_carla's Codon raw_data is a view, and Codon's
                # frombuffer takes the bytes (a str).
                raw = np.frombuffer(measurement.raw_data.tobytes(), dtype=np.float32)
            else:
                raw = np.frombuffer(measurement.raw_data, dtype=np.float32)
            sweep = (int(measurement.frame), raw.reshape(-1, 4).copy())
            with self._generation_lock:
                if generation is not None and generation != self._generation:
                    return
                put_dropping_oldest(self._sweeps, sweep)
        except Exception:  # noqa: BLE001 - a sensor thread must not die
            logger.exception("failed to receive a LiDAR sweep")

    def destroy(self) -> None:
        """Stop and destroy the CARLA sensor actor."""
        if self._sensor is not None:
            self._sensor.stop()
            self._sensor.destroy()
            self._sensor = None
        self._world = None
        with self._generation_lock:
            # A sweep the old sensor still delivers is stale from here.
            self._generation += 1
        # Attached again, the sensor starts over: its first read counts from
        # the new attach, as on the first one, and no sweep of the old actor
        # is taken for one of the new: neither the newest nor one still
        # queued (#2265).
        drain(self._sweeps)
        self._newest = None
        self._weathered_frame = -1
        self._schedule.reset()

    def latest_sweep(
        self, frame: int
    ) -> Optional[Tuple[int, np.ndarray[tuple[int, int], np.dtype[np.float32]]]]:
        """The newest sweep as of simulator frame *frame*: ``(its frame, raw [N, 4])``.

        The buffer is in the sensor frame, with the world's rain and fog on it
        as they are when it is first read (:meth:`_weather`), on *frame*:
        weather changed since the sweep was taken, within its interval, is
        put on it too.  A sweep is due on *frame* when the
        newest one is a whole interval old; then this waits up to
        :data:`_SWEEP_TIMEOUT` seconds for it.  When none comes, no read waits
        again until a sweep does (one already queued is still taken).  Between
        sweeps the newest one is the answer, taken on an earlier tick of the
        interval.  ``None`` when nothing within the last interval arrived -- an
        older sweep would be a stale one, and the policy is better told nothing
        than told the past.  The first call after attaching is taken as on
        the tick after the attach: CARLA first sweeps an interval after the
        attach (``sensor_tick`` counts from the spawn), so a LiDAR sweeping
        every tick waits for that tick's sweep, and one sweeping less often
        waits for none -- as :meth:`CarlaCameraSensor.latest_image
        <autoware_carla_scenario.sensor.carla_camera.CarlaCameraSensor.latest_image>`
        counts its first frame (#2228).
        """
        schedule = self._schedule
        schedule.start(frame)
        deadline = time.monotonic() + _SWEEP_TIMEOUT
        self._take_queued()
        while schedule.due(frame):
            remaining = deadline - time.monotonic()
            try:
                self._keep(
                    self._sweeps.get(timeout=remaining)
                    if remaining > 0.0
                    else self._sweeps.get_nowait()
                )
            except queue.Empty:
                logger.warning("no LiDAR sweep for frame %d in time; skipped", frame)
                # Not waited for again, on every read, until a sweep comes
                # (#2018): with a sweep every tick, counting the next one
                # from here, as the camera did (#951, #2571), would still
                # wait on every read.
                schedule.miss(frame)
                break
            self._take_queued()
        newest = self._newest
        if newest is None or not schedule.fresh(frame):
            return None
        if newest[0] != frame:
            logger.debug("LiDAR swept frame %d for frame %d", newest[0], frame)
        return self._weathered_sweep(newest)

    def get_sweep(
        self, frame: int
    ) -> Optional[np.ndarray[tuple[int, int], np.dtype[np.float32]]]:
        """:meth:`latest_sweep`'s raw buffer alone."""
        sweep = self.latest_sweep(frame)
        if sweep is None:
            return None
        return sweep[1]

    def _weathered_sweep(
        self, sweep: Tuple[int, np.ndarray[tuple[int, int], np.dtype[np.float32]]]
    ) -> Tuple[int, np.ndarray[tuple[int, int], np.dtype[np.float32]]]:
        """*sweep* (:attr:`_newest`) with the weather on it, put on once.

        The sweep counts as weathered only once the weather was read and put
        on (or none is to be): a failed read leaves it as it came, and the
        next read of the same sweep tries again.
        """
        if self._weathered_frame == sweep[0]:
            return sweep
        world = self._world
        if world is None or self._config.weather_noise <= 0.0:
            # No noise to put on: the sweep is as it should be.
            self._weathered_frame = sweep[0]
            return sweep
        weather = self._weather(world)
        if weather is None:
            # Not marked: the next read of this sweep reads the weather again.
            return sweep
        result = (
            sweep[0],
            apply_weather(
                sweep[1],
                weather,
                self._config.weather_noise,
                self._noise_seed,
                self._noise_frame(sweep[0]),
                self._noise_stream,
            ),
        )
        # Marked once it is on: a sweep left as it came is tried again.
        self._weathered_frame = sweep[0]
        self._newest = result
        return result

    def _noise_frame(self, frame: int) -> int:
        """The frame the weather noise of a sweep taken on *frame* is drawn for.

        Counted from the first read since attaching (:attr:`_schedule`),
        not the server's frame: that keeps counting across runs on a reused
        server (a soft world reset), so the same seed and scenario would
        draw different noise (#2499).  Offset by an interval, so it is never
        negative: a sweep kept is less than an interval older than the read.
        """
        return max(frame - self._schedule.first_read + self._interval_ticks, 0)

    def _weather(self, world: "carla.World") -> Optional[LidarWeather]:
        """*world*'s rain and fog now; ``None`` when reading them failed."""
        try:
            weather = world.get_weather()
        except Exception:  # noqa: BLE001 - a lost reading costs the noise, not the sweep
            logger.exception("failed to read the weather for the LiDAR noise")
            return None
        return LidarWeather(
            precipitation=float(weather.precipitation),
            fog_density=float(weather.fog_density),
            fog_distance=float(weather.fog_distance),
            fog_density_scale=self._config.fog_density_scale,
        )

    def _keep(
        self, sweep: Tuple[int, np.ndarray[tuple[int, int], np.dtype[np.float32]]]
    ) -> None:
        """Make *sweep* the newest, unless a later one already is."""
        if self._schedule.keep(sweep[0]):
            self._newest = sweep

    def _take_queued(self) -> None:
        """Move every sweep already queued into :attr:`_newest`; never waits."""
        while True:
            try:
                sweep = self._sweeps.get_nowait()
            except queue.Empty:
                break
            self._keep(sweep)


def _mount_key(config: CarlaLidarSensorConfig) -> str:
    """A LiDAR's mount as text: what tells it apart when it is given no id.

    Each number as a float, so a mount written ``position_z=2`` has the
    same key, and draws the same noise, as one written ``2.0`` (#2917);
    ``+ 0.0`` turns a ``-0.0`` into ``0.0``.
    """
    return ",".join(
        str(float(value) + 0.0)
        for value in (
            config.position_x,
            config.position_y,
            config.position_z,
            config.roll,
            config.pitch,
            config.yaw,
        )
    )


def _stream_of(key: str) -> int:
    """A stable 32-bit hash of *key* (FNV-1a), the same in every process.

    Python's ``hash()`` of a string is salted per process, so it would not
    repeat a run's noise.
    """
    value = 2166136261
    for char in key:
        value = ((value ^ ord(char)) * 16777619) & 0xFFFFFFFF
    return value
