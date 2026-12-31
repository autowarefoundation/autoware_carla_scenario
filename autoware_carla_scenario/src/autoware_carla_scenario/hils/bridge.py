"""The HILS bridge: a resident process between scenario runs and the ECUs under test.

It stays up on the HILS PC next to the ECUs and is a CARLA client of its own,
beside the scenario runner.  It never ticks the world: it waits for the
runner's ticks (``World.wait_for_tick``), so it works in synchronous mode too.

**Lifecycle.**  The configuration's ``lifecycle`` steps (send a message, wait
for an ECU's message, sleep) run at five points:

* ``startup`` -- when the bridge starts, its devices just opened;
* ``scenario_start`` -- when a scenario starts.  A run with
  ``ego.entity=hils`` says so over the link (:mod:`.link`, :mod:`.protocol`)
  and waits for the steps -- the ECUs initialized -- before its clock starts;
  without one, the ego appearing starts it -- not the ego of a run that went
  away, which its failure or end can leave in the world a while.  The
  periodic messages start first, so the ECUs have their inputs; the sensors
  are attached after the steps, so that nothing they measured while the
  steps waited (nothing is sent meanwhile) reaches the ECUs late, or piles
  up in memory;
* ``warmup`` -- right after, with the sensors attached and the world followed
  (the run ticks it, its vehicles held on their brakes): the ECUs getting
  ready to drive on what they measure.  The run waits for these steps too
  before its clock starts -- its warm-up, as for an ego whose stack has to
  localize, route and engage;
* ``scenario_end`` -- when it ends: the run's ``end``, the run going away, or
  the ego disappearing; the sensors go first, then the periodic messages stop
  once the steps are over;
* ``shutdown`` -- when the bridge stops (Ctrl-C, SIGTERM).

**Each tick** of a scenario: the ego's state (:class:`~.signals.EgoState`)
becomes the signals the periodic messages are updated with; what the sensors
measured is sent (LiDAR revolutions as a model's UDP packets, camera frames);
with ``clock: simulation`` the shared ``hilspy.Clock`` advances by the
simulated time that passed, sending what falls due in it.  While steps run the
world is not followed and the clock follows the wall clock, so periodic
messages keep flowing to an ECU being waited on.

**ECU to simulation.**  Devices with ``inputs`` are received on a thread each;
an input message's fields become command fields (:data:`~.protocol.COMMAND_FIELDS`)
merged into the ECUs' command, which is forwarded to the run as it changes.
The run's ego entity applies it to the ego (:mod:`~autoware_carla_scenario.entity.hils_entity`).

The sensors are CARLA's, or carla_canvas's when the configuration names a
``canvas`` file: :func:`~autoware_carla_scenario.canvas.use_canvas` points
typesafe_carla's sensor plugin at it before anything listens, and its
asynchronous rendering (``renderer.async``, carla_canvas's default) follows
the runner's ticks like this client does.
"""

from __future__ import annotations

import contextlib
import functools
import itertools
import logging
import math
import queue
import threading
import time
from collections import deque
from types import ModuleType
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Deque,
    Dict,
    FrozenSet,
    Iterator,
    List,
    Mapping,
    NamedTuple,
    Optional,
    Sequence,
    Set,
    Tuple,
    cast,
)

import numpy as np
import numpy.typing as npt

from ..canvas import use_canvas
from ..constants import FIXED_DELTA_SECONDS
from ..entity_role import find_actor_in_list, find_actor_in_world
from ..sensor.base import put_dropping_oldest
from .config import (
    DeviceSpec,
    HilsConfig,
    MessageSpec,
    SensorSpec,
    StepSpec,
    channel_options,
)
from .link import Event, RunnerLink
from .sensor_spec import check_lidar_tick

# Re-exported: the cuts' sides and what they stop together are
# .cuts' (#2386).
from .cuts import _DIRECTION_SIDES as _DIRECTION_SIDES
from .cuts import _SIDES as _SIDES
from .cuts import Side as Side
from .cuts import _Cut as _Cut
from .cuts import cut_refusal, messages_refusal, stopped_messages
from .ecus import EcuTrace
from .measurements import (
    LidarRevolution,
    camera_frame,
    lidar_points,
    lidar_scan_fields,
    ray_times,
    spin_lidar_points,
    steady_revolution_start,
)
from .signals import EgoState, ego_signals, grid_north_bearing

if TYPE_CHECKING:
    import hilspy
    import typesafe_carla.carla as carla

__all__ = [
    "INSTALL_HINT",
    "HilsBridge",
    "HilsListenError",
    "HilsOpenError",
    "HilsStepError",
    "HilsUnavailableError",
]

logger = logging.getLogger(__name__)

#: How to install what the bridge needs.
INSTALL_HINT = "pip install 'autoware-carla-scenario[hils]'"

#: Seconds between scans of the world for the ego while there is none.
_EGO_SCAN_INTERVAL_S = 1.0

#: Seconds between attempts to reach a CARLA server that is not up yet.
_CONNECT_RETRY_S = 2.0

#: How long the loop waits for a tick before it looks at the runs' requests.
_TICK_POLL_S = 0.1

#: How often a step waiting (for an ECU, or a sleep) looks again, seconds.
_STEP_POLL_S = 0.01

#: How long a receiving thread waits for a message before it looks at whether
#: it is to stop, seconds.
_RECV_POLL_S = 0.2

#: Sends a sensor device may have waiting with ``clock: wall`` before the
#: oldest is dropped: a device slower than its sensor gets the newest data.
_WALL_QUEUE = 2

#: How long a sensor's :meth:`_SensorDevice.detach` waits for a send under
#: way, seconds: a device that hangs in a send must not keep the scenario
#: from ending (nor the bridge from closing).
_SEND_WAIT_S = 5.0

#: A failing send is logged the first time and then once in this many.
_LOG_EVERY = 100

#: How many of the newest messages of each name a receiver keeps for a
#: ``wait`` it was not told of (:class:`_Receiver`); those it was told of are
#: followed exactly, however many messages come.
_HISTORY = 256

#: The device options that can change how a ``lidar:MODEL`` codec dates its
#: rays (a model a ``profiles`` file defines, the scan rate); the others
#: (``http`` above all, which serves a port) stay out of the probe.
_PROBE_OPTIONS = ("profiles", "angle_table", "rpm", "frame_rate")

#: How far apart, degrees, the azimuths a rotating codec dates its rays
#: from may be over its channels (an HDL-64E's spread about 19): a codec
#: that scans frames dates its rays along a raster, from all over the
#: circle; and the widest gap between the azimuths a codec keeps beyond
#: which it keeps a partial field (an AT128's about 120 degrees).
_ROTATING_SPREAD = 90.0
_PARTIAL_GAP = 90.0

#: Each ``lidar:MODEL`` codec (and its probe options, and hilspy) probed: the azimuth it
#: dates scans from, or ``None`` (a frame scanner, or a failed probe).
_ZEROS: Dict[str, Optional[float]] = {}

#: Each ``lidar:MODEL`` codec (and its probe options, and hilspy) probed: how
#: far counterclockwise of forward a ray it fires at the revolution's start
#: reaches (:func:`_codec_seam`), degrees.
_SEAMS: Dict[str, float] = {}

#: Guards :data:`_ZEROS` and :data:`_SEAMS`.
_PROBED_LOCK = threading.Lock()
_zero_probes = itertools.count()

#: The probe's scan's timestamp: a plausible epoch, as some models' packets
#: cannot hold 1970.
_PROBE_EPOCH = 1.7e9

#: The probe advances its clock in steps of a scan's period over this many,
#: or of :data:`_PROBE_STEP_S` seconds if that is longer, and reads what came
#: back after each (#3999): a ``mem://`` receiver keeps a bounded queue and
#: drops the oldest packets past it (65536 in hilspy 0.19), and a slow scan
#: is paced over its period.  hilspy caps a revolution's firings (about
#: 125000), so a fiftieth of one is well within the queue at any rate, and
#: so is a tenth of a second's (a LiDAR fires at most about 12000 packets a
#: second, whatever its rate); and at most about 160 steps keep a fast or a
#: very slow rate cheap.
_PROBE_STEPS = 50
_PROBE_STEP_S = 0.1

#: How much longer than the packets' usual spacing a gap in a probe's packet
#: train (or before its first packet) may be: hilspy paces a scan's packets
#: evenly from its timestamp, empty ones too, so a longer gap is packets lost.
_PROBE_GAP = 1.5

#: :func:`_codec_seam` looks for a codec's seam this many degrees
#: counterclockwise of forward at most (a firing step is about a degree at
#: most), and checks it this far either side at every elevation of
#: :data:`_SEAM_ELEVATIONS_DEG` too.
_SEAM_SPAN_DEG = 3.0
_SEAM_CHECK_DEG = 1e-4
#: Where :func:`_codec_seam` stops bisecting, degrees: finer than a float32
#: point's azimuth tells (its y a few float32 steps off at 10 m is ~1e-8
#: degrees), coarser than the doubles' (each probe encodes a revolution:
#: about 0.06 s at 3 rpm).
_SEAM_RESOLUTION_DEG = 1e-12
#: How much of a revolution :func:`_codec_seam`'s probes of single rays
#: watch (a ray within a few degrees of forward dated at the start comes
#: back in it), and its bracket's (one dated at the end does).
_SEAM_WINDOW = 0.05
_SEAM_WHOLE = 1.1
#: Elevations, degrees, a seam must hold at: a ray at each, one fan a
#: probe, reaches every channel of a codec (they span up to about +-52
#: degrees, a QT128's, some a few hundredths apart).  A codec whose
#: channels, or some of them, fire forward at azimuths of their own has no
#: one seam.
_SEAM_ELEVATIONS_DEG = np.round(np.arange(-89.0, 89.0 + 1e-9, 0.05), 2)
#: The longest period, seconds, :func:`_codec_seam` probes a codec at: 240
#: rpm (a LiDAR turns at 300 to 1200, a codec's default 600).  hilspy holds
#: on to each probe's revolution, more firings the slower it turns (an
#: HDL-64E's ~47 probes keep some 170 MB at 60 rpm, 3.7 GB at 3), and
#: each probe encodes it whole (9 s at 3 rpm); a slower one keeps no seam.
_SEAM_MAX_PERIOD_S = 0.25


def _probe_rays(
    hilspy: ModuleType,
    codec: str,
    options: Mapping[str, Any],
    period: float,
    fan: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    duration: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """The azimuths, degrees, of the rays of a ring of points, all around and
    over many elevations, that *codec* keeps, and the time, seconds after the
    scan's timestamp, it dates each at, read back through it in memory, the
    clock advanced over a few of its scans' *period*.  *fan*, the points'
    azimuths and elevations in degrees, replaces the ring.  Raises
    :class:`ValueError` when packets were lost on the way (#3999), or no ray
    came back.

    Given a *duration*, seconds, the clock advances that far only, and no
    ray coming back in it is none (empty arrays), not an error."""
    url = f"mem://hils-lidar-probe-{next(_zero_probes)}"
    clock = hilspy.Clock(_PROBE_EPOCH)
    receiver = hilspy.open(url, codec, frame="packet", **options)
    try:
        sender = hilspy.open(url, codec, clock=clock, **options)
        try:
            if fan is None:
                azimuth = np.radians(np.repeat(np.arange(0.0, 360.0, 2.0), 101))
                elevation = np.radians(np.tile(np.linspace(-25.0, 25.0, 101), 180))
            else:
                azimuth, elevation = np.radians(fan[0]), np.radians(fan[1])
            sender.send(
                "scan",
                {
                    "x": 10.0 * np.cos(azimuth) * np.cos(elevation),
                    "y": -10.0 * np.sin(azimuth) * np.cos(elevation),
                    "z": 10.0 * np.sin(elevation),
                    "intensity": np.full(len(azimuth), 100, np.uint8),
                    "timestamp": _PROBE_EPOCH,
                },
            )
            # Long enough for a slow sensor's packets, paced over its period,
            # in steps, each read back before the next can fill the queue.
            advance = 3.0 * period + 1.0 if duration is None else duration
            steps = max(
                1, math.ceil(advance / max(period / _PROBE_STEPS, _PROBE_STEP_S))
            )
            azimuths: List[np.ndarray] = []
            times: List[np.ndarray] = []
            stamps: List[float] = []
            for _ in range(steps):
                clock.advance(advance / steps)
                while True:
                    packet = receiver.recv(0.0)
                    if packet is None:
                        break
                    stamp = float(packet["timestamp"]) - _PROBE_EPOCH
                    offset = np.asarray(packet["time"], float)
                    azimuths.append(np.asarray(packet["azimuth"], float))
                    times.append(stamp + offset)
                    stamps.append(stamp)
        finally:
            sender.close()
    finally:
        receiver.close()
    if duration is not None and not sum(len(a) for a in azimuths):
        return np.zeros(0), np.zeros(0)
    if not azimuths:
        raise ValueError("no rays came back")
    # Some packets date their scans within the hour only.
    train = np.sort((np.asarray(stamps) + 1800.0) % 3600.0 - 1800.0)
    spacing = float(np.median(np.diff(train))) if len(train) > 1 else 0.0
    # Packets lost (a queue that overflowed drops the oldest): what came back
    # is not all the codec keeps, and would pass for a part of a circle.
    allowed = _PROBE_GAP * spacing + 1e-6
    if train[0] > allowed or (len(train) > 1 and np.diff(train).max() > allowed):
        raise ValueError(f"packets were lost: {len(train)} came back")
    after = (np.concatenate(times) + 1800.0) % 3600.0 - 1800.0
    return np.concatenate(azimuths) % 360.0, after


def _probe_options(options: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """The probe options of a device's *options*: those that change how a
    codec dates its rays, at 600 rpm if they set no rate."""
    given = {k: options[k] for k in _PROBE_OPTIONS if options and k in options}
    if "rpm" not in given and "frame_rate" not in given:
        given["rpm"] = 600.0
    return given


def _probe_period(given: Mapping[str, Any]) -> float:
    """A scan's period, seconds, at the probe options *given*."""
    if "frame_rate" in given:
        return 1.0 / float(given["frame_rate"])
    return 60.0 / float(given["rpm"])


def _codec_seam(
    hilspy: ModuleType, codec: str, options: Optional[Mapping[str, Any]] = None
) -> float:
    """How far, degrees, counterclockwise of forward (a negative CARLA
    azimuth) a ray *codec* fires at the revolution's start reaches (#4024):
    :func:`~.lidar_spin.ray_times`' *seam*.

    hilspy fires a ray at the firing azimuth nearest it, so a ray about half
    a firing step counterclockwise of the revolution's first firing is the
    revolution's first, not its last.  Bisected at elevation 0, one ray at
    a time, to :data:`_SEAM_RESOLUTION_DEG`: the seam is the nearest ray
    found dated at the end, so a ray as far or farther is too, and one
    nearer by more than the resolution is dated at the start, as hilspy
    does at elevation 0.  It must hold at every elevation: a fan of rays
    over :data:`_SEAM_ELEVATIONS_DEG` :data:`_SEAM_CHECK_DEG` nearer than
    the seam, and one a hair left of forward, are all dated at the start,
    and one as much farther all at the end, as many rays back of each.  A
    CARLA point's float32 azimuth, and ``ray_times``' radians, round about
    it.  0 for a codec that does not date a whole revolution from azimuth 0
    (:func:`_codec_zero`), one that dates a ray straight ahead at the end
    or one a few degrees counterclockwise at the start, or one whose
    channels' seams differ by elevation: only a ray a rounding error from
    forward is then dated at the start.  0 too, unprobed, for a codec
    turning slower than :data:`_SEAM_MAX_PERIOD_S`; and for a probe that
    failed, which says so once.
    """
    given = _probe_options(options)
    turn: Optional[float]
    try:
        turn = _probe_period(given)
    except Exception:  # noqa: BLE001 - the probe below says it failed
        turn = None
    if turn is not None and not turn <= _SEAM_MAX_PERIOD_S:
        logger.debug("%s: not probing the seam of a revolution of %s s", codec, turn)
        return 0.0
    # Before the lock, which it takes itself.
    if _codec_zero(hilspy, codec, options) != 0.0:
        return 0.0
    key = repr((id(hilspy), codec, sorted(given.items())))
    with _PROBED_LOCK:
        if key in _SEAMS:
            return _SEAMS[key]
    # Probed outside the lock (seconds for a slow codec); two devices
    # probing the same codec at once find the same seam.
    seam = 0.0
    try:
        period = _probe_period(given)

        def first(degrees: float, elevation: float = 0.0, whole: bool = False) -> bool:
            # Whether *codec* dates a ray at *degrees* at the start.  A
            # ray near forward is dated near the start or near the end:
            # but for a *whole* revolution, the clock only advances far
            # enough to see the first, and a ray not back by then is
            # dated at the end.
            _, dated = _probe_rays(
                hilspy,
                codec,
                given,
                period,
                (np.array([degrees]), np.array([elevation])),
                (_SEAM_WHOLE if whole else _SEAM_WINDOW) * period,
            )
            if len(dated) > 1 or (whole and len(dated) != 1):
                raise ValueError(f"{len(dated)} rays came back of one")
            return bool(len(dated) and dated[0] < 0.5 * period)

        # The bracket in whole revolutions: rays that come back at all.
        if first(0.0, whole=True) and not first(-_SEAM_SPAN_DEG, whole=True):
            last, start = -_SEAM_SPAN_DEG, 0.0
            while start - last > _SEAM_RESOLUTION_DEG:
                middle = 0.5 * (last + start)
                if first(middle):
                    start = middle
                else:
                    last = middle

            def fan(degrees: float) -> np.ndarray:
                # The times a fan over every elevation at *degrees* is
                # dated at, in a whole revolution.
                elevations = np.asarray(_SEAM_ELEVATIONS_DEG, float)
                _, dated = _probe_rays(
                    hilspy,
                    codec,
                    given,
                    period,
                    (np.full(len(elevations), degrees), elevations),
                    _SEAM_WHOLE * period,
                )
                return dated

            nearer = fan(last + _SEAM_CHECK_DEG)
            ahead = fan(-1e-9)
            farther = fan(last - _SEAM_CHECK_DEG)
            if (
                len(nearer) == len(ahead) == len(farther) > 0
                and bool(np.all(nearer < 0.5 * period))
                and bool(np.all(ahead < 0.5 * period))
                and bool(np.all(farther >= 0.5 * period))
            ):
                seam = -last
    except Exception:  # noqa: BLE001 - not knowing keeps the seam at 0
        logger.debug("could not probe %s's seam", codec, exc_info=True)
        failed = True
    else:
        failed = False
    with _PROBED_LOCK:
        if key in _SEAMS:
            # Probed meanwhile, and said so if it failed.
            return _SEAMS[key]
        _SEAMS[key] = seam
    if failed:
        logger.warning(
            "%s: could not probe where the LiDAR codec starts a revolution; "
            "a ray just counterclockwise of forward is dated at its end",
            codec,
        )
    return seam


def _codec_zero(
    hilspy: ModuleType, codec: str, options: Optional[Mapping[str, Any]] = None
) -> Optional[float]:
    """The azimuth, degrees, *codec* starts a scan at, dating each ray after
    the scan's timestamp by its azimuth: read off what it does, not its
    name, which hilspy takes in any case and by aliases, and a ``profiles``
    file can make up.  ``None`` for a codec that dates its rays along a
    frame's raster (Seyond, Cepton), or one it could not probe (logged
    once, a warning)."""
    given = _probe_options(options)
    key = repr((id(hilspy), codec, sorted(given.items())))
    with _PROBED_LOCK:
        if key in _ZEROS:
            return _ZEROS[key]
        zero: Optional[float] = None
        try:
            period = _probe_period(given)
            azimuth, dated = _probe_rays(hilspy, codec, given, period)
            # The azimuth each ray would be dated from, were the codec's a
            # rotation: the same for all, but for its channels' offsets.
            dated_from = (azimuth - dated / period * 360.0) % 360.0
            first = dated_from[int(np.argmin(dated))]
            spread = (dated_from - first + 180.0) % 360.0 - 180.0
            if spread.max() - spread.min() <= _ROTATING_SPREAD:
                kept = np.sort(azimuth)
                gap = np.diff(np.append(kept, kept[0] + 360.0)).max()
                # hilspy dates a whole revolution from azimuth 0; a partial
                # field from its earliest channel's start, cut just before.
                zero = (
                    float((first + spread.min() - 0.5) % 360.0)
                    if gap > _PARTIAL_GAP
                    else 0.0
                )
            _ZEROS[key] = zero
            return zero
        except Exception:  # noqa: BLE001 - not knowing keeps the old dating
            logger.debug("could not probe %s", codec, exc_info=True)
        logger.warning(
            "%s: could not probe the LiDAR codec's dating; keeping the "
            "first-ray dating (each revolution dated by when its sweep started)",
            codec,
        )
        _ZEROS[key] = None
        return None


def _start_angle(zero: float, fov: float) -> float:
    """CARLA's horizontal angle, degrees in [0, *fov*), at which a LiDAR of
    a *fov*-degree field crosses the codec's *zero* (an azimuth, degrees,
    in any turn: :func:`_codec_zero` gives it in [0, 360)).

    CARLA fires a ray at horizontal angle ``h`` toward azimuth
    ``h - fov / 2``, sweeping ``h`` from 0 up to *fov* and back to 0: the
    zero as a signed azimuth, in [-180, 180), plus half the field.  Taken
    mod 360 and then mod *fov* instead, a zero left of straight ahead (a
    partial field that starts at a negative azimuth) landed ``360 mod fov``
    degrees away, inside the codec's field, for a field that does not
    divide 360 (#4026).  A zero outside CARLA's field, which it never looks
    at, is crossed where the sweep jumps from the field's right edge back
    to its left one, horizontal angle 0: a revolution cut anywhere else
    would hold rays of two sweeps.  That also leaves no choice between
    -180 and +180, which a narrower field never looks at.
    """
    azimuth = (zero + 180.0) % 360.0 - 180.0
    angle = azimuth + 0.5 * fov
    return angle if 0.0 <= angle < fov else 0.0


OpenChannel = Callable[..., "hilspy.Channel"]


class HilsUnavailableError(RuntimeError):
    """hilspy (the ``hils`` extra) is not installed."""


class HilsStepError(RuntimeError):
    """A lifecycle step failed: a send was refused, or an ECU did not answer."""


class HilsListenError(RuntimeError):
    """The bridge could not listen for runs at ``runner.listen`` (the port is
    taken, or the address is not the machine's); raised before any startup
    step is sent."""


class HilsOpenError(RuntimeError):
    """A device's channel could not be opened (a ``vcan`` interface that is
    not there, a codec file that is missing, an option its codec does not
    take); raised before any startup step is sent, the devices opened
    before it closed again."""


class _Stopping(HilsStepError):
    """A step that waits was cut short: the bridge is stopping
    (:meth:`HilsBridge.stop`)."""


def _require_hilspy() -> ModuleType:
    try:
        import hilspy  # noqa: PLC0415
    except ImportError as exc:
        raise HilsUnavailableError(
            f"the HILS bridge needs hilspy: {INSTALL_HINT}"
        ) from exc
    return hilspy


#: How far along world -y (m) the bridge geolocates a second point to measure
#: the bearing of grid north at the ego (:func:`.signals.grid_north_bearing`).
_GRID_NORTH_STEP_M = 1.0


def _vector(v: Any) -> Tuple[float, float, float]:
    return (float(v.x), float(v.y), float(v.z))


def _matches(fields: Mapping[str, Any], expected: Mapping[str, Any]) -> bool:
    """Whether a decoded message's *fields* have the *expected* values."""
    for key, want in expected.items():
        if key not in fields:
            return False
        got = fields[key]
        numbers = (int, float)
        if isinstance(want, numbers) and isinstance(got, numbers):
            if abs(float(got) - float(want)) > 1e-9:
                return False
        elif got != want:
            return False
    return True


def _last_seen(fields: Optional[Mapping[str, Any]], expected: Mapping[str, Any]) -> str:
    """What a timed-out ``wait`` adds to its error: the *expected* fields'
    values in the newest message of its name (*fields*), and a hint when a
    label was waited for where a number came, or a number where a label came
    (a value table's signal, #4020)."""
    if fields is None or not expected:
        return ""
    got = {key: fields.get(key) for key in expected}

    def number(value: Any) -> bool:
        return isinstance(value, (int, float)) and not isinstance(value, bool)

    hint = ""
    if any(
        (isinstance(want, str) and number(got[key]))
        or (number(want) and isinstance(got[key], str))
        for key, want in expected.items()
    ):
        hint = (
            " (a value table's signal? the bridge reads it as its number "
            "unless the device's options set decode_choices: true, and then "
            "as its label)"
        )
    return f"; the last one had {got}{hint}"


class _Failures:
    """Logs a device's failing sends without flooding the log."""

    def __init__(self, device: str) -> None:
        self._device = device
        self._count = 0

    def report(self, what: str, exc: BaseException) -> None:
        if self._count % _LOG_EVERY == 0:
            logger.warning(
                "%s: %s failed (%d so far): %s",
                self._device,
                what,
                self._count + 1,
                exc,
            )
        self._count += 1


class _Received(NamedTuple):
    """A named message a :class:`_Receiver` hands on."""

    name: str
    fields: Mapping[str, Any]


class _Receiver:
    """Receives what an ECU sends on a device, on a thread of its own.

    Each decoded message is handed to *on_message* (the inputs) and remembered
    for the ``wait`` steps (:meth:`seen`): for each of the *patterns* (a
    message's name and the field values a ``wait`` step looks for), when a
    message last matched it, so that a matching message counts however many
    messages of its name follow it; and, for any other name and fields asked
    about, the newest :data:`_HISTORY` messages of each name (#2277).

    On a device of virtual ECUs, *ecus*, a message is an ECU and its fields
    every variable of it (:mod:`.ecus`), taken whenever one changes.

    Without *threaded*, nothing is received but by :meth:`drain`.
    """

    def __init__(
        self,
        spec: DeviceSpec,
        channel: "hilspy.Channel",
        on_message: Callable[[DeviceSpec, Any], None],
        patterns: Sequence[Tuple[str, Mapping[str, Any]]] = (),
        ecus: Optional[EcuTrace] = None,
        threaded: bool = True,
    ) -> None:
        self.spec = spec
        self.ecus = ecus
        #: The ECUs whose variables do not reach the command (a cut from the
        #: virtual ECUs): these, or every one (``None``).  hilspy's channel is
        #: not cut: it reports changes only, and a change lost would leave
        #: the values wrong once the cut is over.
        self.cut: Optional[FrozenSet[str]] = frozenset()
        self._threaded = threaded
        self._channel = channel
        self._on_message = on_message
        #: Each pattern, and when a message last matched it (``None``: never).
        self._patterns: List[Tuple[str, Dict[str, Any], Optional[float]]] = []
        for name, match in patterns:
            entry = (name, dict(match), None)
            if all(p[:2] != entry[:2] for p in self._patterns):
                self._patterns.append(entry)
        self._history: Dict[str, Deque[Tuple[float, Dict[str, Any]]]] = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._receive, name=f"hils-rx-{spec.name}", daemon=True
        )
        if ecus is not None:
            # What the ECUs are and their first values, reported as they open.
            self.drain()
        if threaded:
            self._thread.start()

    def _receive(self) -> None:
        while not self._stop.is_set():
            try:
                message = self._channel.recv(_RECV_POLL_S)
            except Exception as exc:  # noqa: BLE001 - closed, or a broken transport
                if not self._stop.is_set():
                    logger.warning("%s: receiving stopped: %s", self.spec.name, exc)
                return
            if message is not None:
                self._take(message)

    def drain(self) -> None:
        """Take what has been received, without waiting."""
        while True:
            message = self._channel.recv(0)
            if message is None:
                return
            self._take(message)

    def _take(self, message: Any) -> None:
        if self.ecus is None:
            name = message.name
            if name is None:
                return
            fields = dict(message.fields)
        else:
            name = self.ecus.take(message)
            if name is None:
                return
            fields = self.ecus.values(name) or {}
        self._remember(str(name), fields, time.monotonic())
        self._deliver(str(name), fields)

    def _deliver(self, name: str, fields: Mapping[str, Any]) -> None:
        if self.cut is None or name in self.cut:
            return
        try:
            self._on_message(self.spec, _Received(name, fields))
        except Exception:  # noqa: BLE001 - a receiving thread must not die
            logger.exception("%s: failed to handle %s", self.spec.name, name)

    def refresh(self) -> None:
        """Hand on the inputs of the virtual ECUs that run again: hilspy
        reports a variable when it changes, but an ECU whose output stays the
        same still drives the ego (its command is not stale)."""
        if self.ecus is None:
            return
        for name in dict.fromkeys(i.name for i in self.spec.inputs):
            if self.ecus.running(name):
                self._deliver(name, self.ecus.values(name) or {})

    def _remember(self, name: str, fields: Dict[str, Any], now: float) -> None:
        with self._lock:
            for i, (pattern, match, _) in enumerate(self._patterns):
                if pattern == name and _matches(fields, match):
                    self._patterns[i] = (pattern, match, now)
            history = self._history.get(name)
            if history is None:
                history = self._history[name] = deque(maxlen=_HISTORY)
            history.append((now, fields))

    def seen(self, name: str, match: Mapping[str, Any], since: float) -> bool:
        """Whether a message *name* with the *match*ing fields came at or after
        *since* (any such message, not only the newest of its name)."""
        wanted = dict(match)
        if self.ecus is not None:
            # A variable has its value until it changes, whenever it took it.
            values = self.ecus.values(name)
            if values is not None and _matches(values, wanted):
                return True
        with self._lock:
            for pattern, expected, last in self._patterns:
                if pattern == name and expected == wanted:
                    return last is not None and last >= since
            history = list(self._history.get(name, ()))
        return any(t >= since and _matches(f, wanted) for t, f in history)

    def latest(self, name: str) -> Optional[Dict[str, Any]]:
        """The fields of the newest message *name* received (``None``: none
        was)."""
        return self.latest_since(name, -math.inf)

    def latest_since(self, name: str, since: float) -> Optional[Dict[str, Any]]:
        """:meth:`latest`, if it was received at or after *since*
        (``time.monotonic()``); a virtual ECU's values are always current."""
        if self.ecus is not None:
            return self.ecus.values(name)
        with self._lock:
            history = self._history.get(name)
            if not history or history[-1][0] < since:
                return None
            return dict(history[-1][1])

    def close(self) -> None:
        self._stop.set()
        if self._threaded:
            self._thread.join(timeout=2.0)


class _MessageDevice:
    """A device sent periodic messages filled from the ego's signals, while a
    scenario runs."""

    def __init__(
        self,
        spec: DeviceSpec,
        channel: "hilspy.Channel",
        error: "type[Exception]",
    ) -> None:
        self.spec = spec
        self.channel = channel
        # What hilspy raises when it refuses a message (``hilspy.Error``).
        self._error = error
        self._periodics: List[Tuple[MessageSpec, "hilspy.Periodic"]] = []
        self._errors: Dict[str, Optional[str]] = {}

    def start(self, signals: Mapping[str, float]) -> None:
        """Start sending the messages, filled from *signals*.

        Raises:
            HilsStepError: hilspy refused a message (no period and no cycle
                time in the codec's network description, an unknown message
                or field name: its error, or a ``TypeError`` or
                ``ValueError``); none of the device's messages is left sent.
        """
        self.stop()
        for message in self.spec.messages:
            values = message.values(signals)
            try:
                periodic = self.channel.every(message.period, message.name, values)
            except (self._error, TypeError, ValueError) as exc:
                self.stop()
                raise HilsStepError(
                    f"{self.spec.name}: {message.name} cannot be sent "
                    f"periodically ({exc})"
                ) from exc
            self._periodics.append((message, periodic))
            logger.info(
                "%s: %s every %.3f s", self.spec.name, message.name, periodic.period
            )

    def update(self, signals: Mapping[str, float]) -> None:
        """Refill the messages from *signals*."""
        for message, periodic in self._periodics:
            periodic.update(message.name, message.values(signals))
            error = periodic.last_error
            if error != self._errors.get(message.name):
                self._errors[message.name] = error
                if error:
                    logger.warning("%s: %s: %s", self.spec.name, message.name, error)

    def stop(self) -> None:
        """Stop sending the messages."""
        for _, periodic in self._periodics:
            periodic.stop()
        self._periodics.clear()


class _EcuDevice(_MessageDevice):
    """Virtual ECUs whose inputs are filled from the ego's signals: a message
    is an ECU, set on every tick rather than sent periodically."""

    def start(self, signals: Mapping[str, float]) -> None:
        for message in self.spec.messages:
            try:
                self.channel.send(message.name, message.values(signals))
            except (self._error, TypeError, ValueError) as exc:
                raise HilsStepError(
                    f"{self.spec.name}: {message.name} cannot be set ({exc})"
                ) from exc

    def update(self, signals: Mapping[str, float]) -> None:
        for message in self.spec.messages:
            self.channel.send(message.name, message.values(signals))


class _SensorDevice:
    """A device sent what a sensor on the ego measures.

    The sensor's callback (a CARLA thread) only copies the data into a queue;
    :meth:`flush` turns it into messages and sends them -- on the bridge's
    thread with a simulated clock, so sends interleave with its advances in
    time order, or on the device's own thread with the wall clock, as a paced
    LiDAR send takes as long as the revolution it streams.

    Nothing a detached sensor measured is sent once :meth:`detach` returns.
    Each :meth:`attach` and :meth:`detach` starts a new *generation*; the
    callback tags what it queues with the generation it was attached in, and
    every send checks the tag against the current generation while holding
    :attr:`_send_lock`, which :meth:`detach` takes once it moved to the next
    generation.  So a measurement still queued, one waiting in the outbox, or
    one a callback in flight queues after :meth:`detach` drained the queues
    (CARLA may still be inside the callback when ``stop()`` returns) is
    dropped, and a send already under way finishes before :meth:`detach`
    returns, unless it hangs longer than :data:`_SEND_WAIT_S`.  A plain drain
    could not promise that: a callback can put after it.  :attr:`_convert_lock` guards the conversion (a LiDAR's revolution)
    apart from the send, so that with the wall clock :meth:`flush` never
    waits for the device's thread.  The two locks are leaves, never held
    together nor while taking the bridge's locks (:meth:`HilsBridge._finish`
    releases ``_forward_lock`` before it detaches the sensors).
    """

    def __init__(
        self,
        spec: DeviceSpec,
        sensor_spec: SensorSpec,
        channel: "hilspy.Channel",
        hilspy: ModuleType,
        threaded: bool,
        clock_time: Optional[Callable[[float], Optional[float]]] = None,
    ) -> None:
        self.spec = spec
        #: With a simulated clock, the clock's time of a simulated time (the
        #: world's elapsed seconds), or ``None`` when it is not known.
        self._clock_time = clock_time
        self.sensor_spec = sensor_spec
        self.channel = channel
        self._hilspy = hilspy
        self._actor: Optional["carla.Actor"] = None
        #: The ego the sensor rides (for its motion while a LiDAR turns).
        self._ego: Optional["carla.Actor"] = None
        #: With the wall clock, a LiDAR's arcs not yet sent whole: id -> (when it
        #: arrived, the sensor's motion then); its points carry the id (column
        #: 4, a float64: exact to 2**53, where a float32 rounds ids past 2**24,
        #: some ten days of arcs at a 0.05 s tick, #2662).  Both start over on
        #: :meth:`attach` (under :attr:`_convert_lock`).
        self._arcs: Dict[int, Tuple[float, Tuple[float, ...]]] = {}
        self._next_arc = 0
        #: When the last revolution sent started (wall clock), for the next.
        self._last_start: Optional[float] = None
        #: Gathers a LiDAR's arcs into revolutions (under :attr:`_convert_lock`).
        self._revolution: Optional[LidarRevolution] = None
        #: Whether a measurement without points was logged since :meth:`attach`.
        self._warned_empty = False
        #: The attach generation (:meth:`attach`, :meth:`detach`); written by
        #: the bridge's thread only, under :attr:`_generation_lock`.
        self._generation = 0
        self._generation_lock = threading.Lock()
        #: Held while a measurement is converted and sent, and by
        #: :meth:`detach` to wait for a send under way.
        self._send_lock = threading.Lock()
        #: Held while a measurement is converted into a message.
        self._convert_lock = threading.Lock()
        #: What the callback copied, tagged with its generation.
        self._received: "queue.Queue[Tuple[int, float, Any, Any, int, int]]" = (
            queue.Queue()
        )
        self._failures = _Failures(spec.name)
        #: With the wall clock, the messages for the device's thread, tagged
        #: with their generation (``None`` stops the thread).
        self._outbox: Optional["queue.Queue[Optional[Tuple[int, Any]]]"] = None
        self._thread: Optional[threading.Thread] = None
        if threaded:
            self._outbox = queue.Queue(maxsize=_WALL_QUEUE)
            self._thread = threading.Thread(
                target=self._send_loop, name=f"hils-{spec.name}", daemon=True
            )
            self._thread.start()
        #: Where a LiDAR codec dates its scans from, on the simulated clock
        #: (#3989): probed once, here.  Probes run on a clock of their own
        #: (``hilspy.Clock``), so the wall clock's seam probes it too.
        self._zero: Optional[float] = (
            _codec_zero(hilspy, spec.codec, spec.options)
            if self._outbox is None and sensor_spec.is_lidar
            else None
        )
        #: On the wall clock, how far counterclockwise of forward a ray the
        #: codec fires at the revolution's start reaches (#4024).
        self._seam = (
            _codec_seam(hilspy, spec.codec, spec.options)
            if self._outbox is not None and sensor_spec.is_lidar
            else 0.0
        )

    @property
    def attached(self) -> bool:
        return self._actor is not None

    def attach(
        self, carla_module: Any, world: "carla.World", ego: "carla.Actor", dt: float
    ) -> None:
        """Spawn the sensor on *ego* and listen; *dt* is the world's tick length.

        A LiDAR that would sweep no usable revolution at *dt* -- too few
        points for its channels, or more than a revolution a tick -- is
        refused (:class:`~.config.HilsConfigError`) before anything is
        spawned: the configuration checked it at the runner's tick, and the
        world may tick at another (#2809).
        """
        spec = self.sensor_spec
        if spec.is_lidar and dt > 0.0:
            check_lidar_tick(
                spec.attributes, dt, f"devices.{self.spec.name}.sensor.attributes"
            )
        blueprint = world.get_blueprint_library().find(spec.blueprint)
        for key, value in spec.attributes.items():
            blueprint.set_attribute(key, value)
        if blueprint.has_attribute("role_name"):
            blueprint.set_attribute("role_name", self.spec.name)
        x, y, z, roll, pitch, yaw = spec.transform
        transform = carla_module.Transform(
            carla_module.Location(x=x, y=y, z=z),
            carla_module.Rotation(roll=roll, pitch=pitch, yaw=yaw),
        )
        actor = world.spawn_actor(blueprint, transform, attach_to=ego)
        self._ego = ego
        # Until it is the device's, a failure must not leave the sensor on the
        # ego, measuring for nobody: the caller only logs it (#1478).
        try:
            generation = self._next_generation()
            revolution: Optional[LidarRevolution] = None
            if spec.is_lidar:
                attributes = actor.attributes
                frequency = (
                    float(attributes["rotation_frequency"])
                    if "rotation_frequency" in attributes
                    else 1.0 / dt
                )
                # A revolution sweeps the field of view (360 degrees, CARLA's
                # default); the config refused a sensor_tick.
                fov = (
                    float(attributes["horizontal_fov"])
                    if "horizontal_fov" in attributes
                    else 360.0
                )
                # On the simulated clock a rotating sensor's revolutions
                # start at the azimuth the codec dates them from (#3989):
                # horizontal angle zero + fov / 2 (_start_angle).
                zero = self._zero
                start_angle = None if zero is None else _start_angle(zero, fov)
                revolution = LidarRevolution(frequency, dt, fov, start_angle)
            with self._convert_lock:
                self._revolution = revolution
                self._last_start = None
                self._warned_empty = False
                # The arcs of a sensor attached before are never sent.
                self._arcs = {}
                self._next_arc = 0
            actor.listen(functools.partial(self._on_data, generation))
        except BaseException:
            _discard(actor, self.spec.name)
            raise
        self._actor = actor
        logger.info("%s: %s attached to ego %d", self.spec.name, spec.blueprint, ego.id)

    def _next_generation(self) -> int:
        with self._generation_lock:
            self._generation += 1
            return self._generation

    def _current(self, generation: int) -> bool:
        """Whether *generation* is the sensor's current one."""
        with self._generation_lock:
            return generation == self._generation

    def detach(self) -> None:
        """Remove the sensor; nothing it measured is sent once this returns."""
        # First, so that whatever is queued, and whatever a callback still
        # queues, is stale for every send that has not checked yet ...
        self._next_generation()
        # ... then wait for a conversion and a send that checked already.
        with self._convert_lock:
            self._revolution = None
        if self._send_lock.acquire(timeout=_SEND_WAIT_S):
            self._send_lock.release()
        else:
            logger.warning(
                "%s: a send still under way after %.0f s; detaching anyway",
                self.spec.name,
                _SEND_WAIT_S,
            )
        actor, self._actor = self._actor, None
        if actor is not None:
            # The ego (and its sensors) may be gone: not worth a warning.
            _discard(
                actor, self.spec.name, logging.DEBUG, "the sensor was gone already"
            )
        # Not needed for correctness (the generation is): what is stale need
        # not wait in memory for the next flush.
        _drain_queue(self._received)
        if self._outbox is not None:
            _drain_queue(self._outbox)

    def _on_data(self, generation: int, data: Any) -> None:
        """The sensor's listener, on a CARLA thread: copy, queue, return."""
        try:
            raw = np.frombuffer(data.raw_data, dtype=np.uint8).copy()
            width = int(getattr(data, "width", 0))
            height = int(getattr(data, "height", 0))
            arc = None
            if self._outbox is not None and self._revolution is not None:
                # The wall clock's moment of the measurement (give or take the
                # callback's delay) and how the sensor moved then.
                arc = (time.time(), self._sensor_motion(data))
            self._received.put(
                (generation, float(data.timestamp), arc, raw, width, height)
            )
        except Exception:  # noqa: BLE001 - a sensor thread must not die
            logger.exception("%s: failed to receive a measurement", self.spec.name)

    def _sensor_motion(self, data: Any) -> Tuple[float, ...]:
        """The sensor's velocity and angular velocity (its frame; m/s, rad/s) as *data*
        was measured.

        The ego's motion from the client's last snapshot (no call to the
        server), carried to the sensor's mount -- the ego origin's velocity
        plus ``w x r``, *r* the sensor's mount (its spawn offset on the ego)
        turned into world axes by the ego's rotation (#2499) -- and turned into
        the sensor's frame by the measurement's transform; still when it cannot
        be read.  *r* is not the measurement's location less the ego's: the
        snapshot may be a tick off the measurement, and the ego's travel in
        that tick would join the lever arm.
        """
        ego = self._ego
        if ego is None:
            return (0.0,) * 6
        try:
            v = ego.get_velocity()
            w = ego.get_angular_velocity()
            ego_rotation = np.asarray(
                ego.get_transform().get_matrix(), dtype=np.float64
            )[:3, :3]
            inverse = np.asarray(data.transform.get_inverse_matrix(), dtype=np.float64)[
                :3, :3
            ]
        except Exception:  # noqa: BLE001 - the ego may be gone; send the points as measured
            return (0.0,) * 6
        # CARLA's angular velocity is in deg/s, about the world axes.
        w_world = np.radians(np.array([w.x, w.y, w.z], dtype=np.float64))
        x, y, z = self.sensor_spec.transform[:3]
        lever = ego_rotation @ np.array([x, y, z], dtype=np.float64)
        # CARLA's axes are left-handed and its angular velocity follows the
        # left-hand rule, so the cross product's components are the usual
        # ones: a yaw rate (z) moves a mount ahead (+x) to the right (+y).
        v_world = np.array([v.x, v.y, v.z], dtype=np.float64) + np.cross(w_world, lever)
        vs = inverse @ v_world
        # A rotation turns the angular velocity as it does a vector.
        ws = inverse @ w_world
        return (*(float(c) for c in vs), *(float(c) for c in ws))

    def _message(self, measured: Tuple[float, Any, Any, int, int]) -> Optional[Any]:
        timestamp, arc, raw, width, height = measured
        spec = self.sensor_spec
        if self._revolution is not None:
            points = lidar_points(raw)
            if not len(points) and not self._warned_empty:
                # Nothing is sent of a revolution without points: say so,
                # once, rather than let the device go quiet (#2809).
                self._warned_empty = True
                logger.warning(
                    "%s: a LiDAR measurement without points (only sky or "
                    "nothing in range in view, a narrow field of view, or "
                    "dropoff_general_rate near 1); revolutions without points "
                    "are not sent",
                    self.spec.name,
                )
            if arc is not None:
                # The id in a float64 column (the points' float32 columns
                # widen exactly): ids are compared and looked up as numbers
                # (:meth:`_spin`), so they must not round, nor wrap.
                points = np.column_stack(
                    [points, np.full(len(points), self._next_arc, np.float64)]
                )
                self._arcs[self._next_arc] = arc
                self._next_arc += 1
            # Tagged with their arc the points are float64: the revolution
            # keeps the rows as they come, whatever their float type.
            revolution = self._revolution.add(
                timestamp,
                cast("npt.NDArray[np.float32]", points),
            )
            if revolution is None:
                return None
            fields: Dict[str, Any]
            if arc is None:
                if not len(revolution):
                    # Nothing is sent of a revolution without points, as
                    # on the wall clock: an empty scan would still go out
                    # as a revolution of empty packets (#2855).
                    return None
                # Date the revolution by when CARLA measured it, on the
                # simulated clock, not by its send: a renderer (carla_canvas)
                # can deliver a measurement ticks after the world took it.
                began = self._revolution.start_time
                if began is not None and self._revolution.start_angle is not None:
                    # A rotating sensor's revolution starts at the azimuth
                    # the codec dates it from, and the codec dates each ray
                    # after it as the sweep reached it.  CARLA measures a
                    # tick's rays at its end, from a sweep through the tick:
                    # half a tick later centres each ray on its measurement,
                    # and keeps the revolutions a period apart, so that no
                    # ray is dated before the last revolution's (#3989).
                    began += 0.5 * self._revolution.tick
                fields = dict(lidar_scan_fields(revolution, spec.intensity_scale))
                dated = (
                    None
                    if began is None or self._clock_time is None
                    else self._clock_time(began)
                )
                if dated is not None:
                    fields["timestamp"] = dated
                return ("scan", fields)
            if not len(revolution):
                # Nothing to date it by (no ray hit, #2742): its arcs are
                # done with, and the next revolution keeps the last one's
                # start to follow.  Nothing is sent: an empty scan would
                # need a time of its own, and no packet comes of it.
                for k in [k for k in self._arcs if k < self._next_arc - 1]:
                    del self._arcs[k]
                return None
            # Date the revolution by when CARLA measured it, not by its send, and
            # re-observe it as a turning sensor would (see spin_lidar_points).
            spun, start = self._spin(revolution)
            fields = dict(lidar_scan_fields(spun, spec.intensity_scale))
            fields["timestamp"] = start
            return ("scan", fields)
        frame = camera_frame(raw, width, height, spec.encoding)
        return self._hilspy.Message(data=frame)

    def _spin(self, revolution: np.ndarray) -> Tuple[np.ndarray, float]:
        """*revolution*'s points (tagged with their arc) as a spinning sensor's,
        and the time its first ray fires."""
        ids = revolution[:, 4].astype(np.int64)
        last = int(ids.max())
        try:
            known = np.array(sorted(self._arcs), np.int64)
            index = np.searchsorted(known, ids)
            arcs = [self._arcs[int(k)] for k in known]
            measured = np.array([a[0] for a in arcs])[index]
            motion = np.array([a[1] for a in arcs])[index]
            # Set: the revolution being spun came from it, under the same lock.
            period = cast(LidarRevolution, self._revolution).period
            rays = ray_times(revolution, period, self._seam)
            # The start that centres the rays' times on the measuring times,
            # kept on the sensor's period.
            start = steady_revolution_start(
                float(np.mean(measured - rays)), self._last_start, period
            )
            self._last_start = start
            return (
                spin_lidar_points(revolution, measured, motion, start, rays),
                start,
            )
        finally:
            # Arcs before the last one in this revolution are sent whole --
            # or failed: a stream failing every revolution must not keep
            # them all (#2742).
            for k in [k for k in self._arcs if k < last]:
                del self._arcs[k]

    def _send(self, message: Any) -> None:
        try:
            if isinstance(message, tuple):
                self.channel.send(*message)
            else:
                self.channel.send(message)
        except Exception as exc:  # noqa: BLE001 - one device must not stop the others
            self._failures.report("send", exc)

    def flush(self) -> None:
        """Send what the attached sensor measured since the last flush; what
        a sensor detached since measured is dropped."""
        while True:
            try:
                generation, timestamp, arrived, raw, width, height = (
                    self._received.get_nowait()
                )
            except queue.Empty:
                return
            with self._convert_lock:
                if not self._current(generation):
                    continue
                try:
                    message = self._message((timestamp, arrived, raw, width, height))
                except Exception as exc:  # noqa: BLE001
                    self._failures.report("conversion", exc)
                    continue
            if message is None:
                continue
            if self._outbox is not None:
                put_dropping_oldest(self._outbox, (generation, message))
                continue
            self._send_current(generation, message)

    def _send_loop(self) -> None:
        assert self._outbox is not None
        while True:
            item = self._outbox.get()
            if item is None:
                return
            self._send_current(*item)

    def _send_current(self, generation: int, message: Any) -> None:
        """Send *message* unless its sensor was detached since it measured it."""
        with self._send_lock:
            if self._current(generation):
                self._send(message)

    def close(self) -> None:
        self.detach()
        if self._outbox is not None and self._thread is not None:
            put_dropping_oldest(self._outbox, None)
            self._thread.join(timeout=5.0)


def _discard(
    actor: Any,
    name: str,
    level: int = logging.WARNING,
    failure: str = "failed to destroy the sensor",
) -> None:
    """Stop and destroy a sensor *actor* (by default one that never became a
    device's); a failure is logged at *level*, as *failure*."""
    try:
        actor.stop()
        if actor.is_alive:
            actor.destroy()
    except Exception:  # noqa: BLE001 - the failure being raised matters more
        logger.log(level, "%s: %s", name, failure, exc_info=True)


def _reply(link: Any, conn: Optional[int], message: Mapping[str, Any]) -> None:
    """Send *message* on *link* to connection *conn* (:meth:`RunnerLink.send`
    drops it once *conn* is not the current one); to whichever run is
    connected when *conn* is ``None`` (test-only: a test's two-item event,
    or its fake link, which takes no *conn*; :class:`RunnerLink`'s events
    always carry one)."""
    if conn is None:
        link.send(message)
    else:
        link.send(message, conn)


def _drain_queue(items: "queue.Queue[Any]") -> None:
    """Empty *items* without waiting."""
    while True:
        try:
            items.get_nowait()
        except queue.Empty:
            return


class HilsBridge:
    """The resident bridge the configuration *config* describes.

    Args:
        config: The bridge's configuration.
        carla_module: typesafe_carla's ``carla`` module (imported when ``None``).
        open_channel: Opens a device's channel (``hilspy.open`` when ``None``).

    Raises:
        HilsUnavailableError: hilspy is not installed.
        CanvasUnavailableError: ``canvas`` is set, but carla_canvas is not
            installed or the file is missing.
    """

    def __init__(
        self,
        config: HilsConfig,
        carla_module: Optional[Any] = None,
        open_channel: Optional[OpenChannel] = None,
    ) -> None:
        self.config = config
        self._hilspy = _require_hilspy()
        # Before typesafe_carla is imported and before any sensor listens:
        # typesafe_carla loads its sensor plugin then.
        use_canvas(config.canvas)
        if carla_module is None:
            import typesafe_carla.carla as _carla  # noqa: PLC0415

            carla_module = _carla
        self._carla: Any = carla_module
        self._open: OpenChannel = open_channel or self._hilspy.open
        self.clock: Optional["hilspy.Clock"] = (
            self._hilspy.Clock(start=self._clock_start())
            if config.clock == "simulation"
            else None
        )
        self._channels: Dict[str, "hilspy.Channel"] = {}
        self._messages: List[_MessageDevice] = []
        self._sensors: List[_SensorDevice] = []
        self._receivers: Dict[str, _Receiver] = {}
        self._events: "queue.Queue[Event]" = queue.Queue()
        self._link: Optional[RunnerLink] = None
        self._client: Optional["carla.Client"] = None
        self._world: Optional["carla.World"] = None
        #: Why the last attempt to reach CARLA failed (:meth:`run`).
        self._connect_error: Optional[BaseException] = None
        self._map: Optional["carla.Map"] = None
        self._ego: Optional["carla.Actor"] = None
        self._signals: Dict[str, float] = {}
        self._last_time: Optional[float] = None
        #: The tick :meth:`step` serves, until its simulated time is added to
        #: the clock (:meth:`_advance`): at the end of the step, or, when the
        #: step starts or ends a scenario, before its lifecycle steps move the
        #: clock on (:meth:`_catch_up`) -- never both.
        self._serving: Optional["carla.WorldSnapshot"] = None
        self._last_tick = time.monotonic()
        #: When the bridge was last without an ego from then on (it reached
        #: CARLA, or a scenario ended; wall clock), and whether that wait was
        #: warned about once it passed ``ego.wait`` (:meth:`_check_ego_wait`).
        self._without_ego_since = time.monotonic()
        self._without_ego_warned = False
        self._next_scan = 0.0
        self._started = False
        #: Whether a scenario runs (its scenario_start steps ran).
        self._active = False
        #: Whether a run is connected: then the run, not the ego appearing,
        #: starts scenarios (:meth:`_run_connected`).
        self._session = False
        #: The actor id of the last run's ego (its ``start``), while that
        #: actor lives.  Once the run is gone (it failed, or ended) its ego
        #: can stay in the world a while: it does not start a scenario of the
        #: bridge's own.  Forgotten once the actor is gone, so that an id
        #: CARLA hands out again is not ignored.
        self._run_ego: Optional[int] = None
        #: Whether the ECUs' commands go to the run (after its ``ready``).
        self._forwarding = False
        #: The number of the connection whose run the scenario is
        #: (:data:`~.link.Event`), ``None`` between scenarios: the commands go
        #: to that connection only, never to the next run's (under
        #: :attr:`_forward_lock`, #2742).  ``None`` during a scenario only
        #: for a test's event without a number, or one the ego appearing
        #: started, which forwards nothing.
        self._run_conn: Optional[int] = None
        #: Whether the scenario is a run's: its ``start`` began it (on
        #: :attr:`_run_conn`), rather than the ego appearing.  Only that
        #: run's connection going away ends it: a connection that sent no
        #: ``start`` (a health check, say) leaves a scenario the ego started
        #: running.
        self._run_scenario = False
        #: The ECUs' command fields merged, and how many times they changed
        #: (under :attr:`_command_lock`, which is never held while sending).
        self._command: Dict[str, float] = {}
        self._command_version = 0
        self._command_lock = threading.Lock()
        #: Serializes forwarding the command (:meth:`_forward`): whoever holds
        #: it sends the newest merged command, so the last one the run gets is
        #: the newest.  Taken before :attr:`_command_lock` and the link's own
        #: lock, never while holding either.
        self._forward_lock = threading.Lock()
        #: The :attr:`_command_version` the run was last sent (under
        #: :attr:`_forward_lock`).
        self._forwarded_version = -1
        #: What the scenario stops (:meth:`disconnect`), by cut id.
        self._cuts: Dict[str, _Cut] = {}
        #: What each channel side was last set to stop (:meth:`_apply_cuts`):
        #: these names (none when absent), or everything (``None``).
        self._applied: Dict[Tuple[str, Side], Optional[FrozenSet[str]]] = {}
        #: The channel sides whose last change failed: what they stop is not
        #: known, so :meth:`_apply_cuts` sets them again.
        self._unsettled: Set[Tuple[str, Side]] = set()
        #: What the run watches (:meth:`watch`): each watch's device and
        #: message, and the fields it was last sent.
        self._watches: Dict[str, Tuple[str, str]] = {}
        self._reported: Dict[str, Dict[str, Any]] = {}
        #: When the scenario started: older messages are not its own.
        self._begun = -math.inf
        self._stop = threading.Event()

    # -- set-up and shut-down ------------------------------------------------

    #: Whether each receiver has a thread (:class:`_Receiver`).
    _threaded = True

    def _clock_start(self) -> float:
        """Where the simulated clock starts: now, for plausible time stamps."""
        return time.time()

    def _ecu_trace(self, spec: DeviceSpec) -> Optional[EcuTrace]:
        """What follows the virtual ECUs of *spec*; ``None`` for other devices."""
        return EcuTrace(spec.name) if spec.is_ecus else None

    def _receive_on(
        self,
        spec: DeviceSpec,
        patterns: Sequence[Tuple[str, Mapping[str, Any]]] = (),
    ) -> _Receiver:
        receiver = self._receivers[spec.name] = _Receiver(
            spec,
            self._channels[spec.name],
            self._on_input,
            patterns,
            self._ecu_trace(spec),
            self._threaded,
        )
        return receiver

    def open_devices(self) -> None:
        """Open every device's channel, and receive on those that need it.

        Raises:
            HilsOpenError: A device's channel could not be opened (hilspy's
                error; an ``OSError``: a missing interface or file; a
                ``TypeError`` or ``ValueError``: an option hilspy refuses);
                the devices opened before it stay open, for :meth:`close`.
        """
        waited: Dict[str, List[Tuple[str, Mapping[str, Any]]]] = {}
        for phase in self.config.lifecycle.values():
            for step in phase:
                if step.kind == "wait" and step.name is not None:
                    waited.setdefault(step.device, []).append((step.name, step.match))
        for spec in self.config.devices:
            # A value table's signal decoded as its number, not its label
            # (#4020).
            options: Dict[str, Any] = channel_options(spec.codec, spec.options)
            if self.clock is not None:
                options["clock"] = self.clock
            try:
                channel = self._open(spec.url, spec.codec, **options)
            except (self._hilspy.Error, OSError, TypeError, ValueError) as exc:
                raise HilsOpenError(f"{spec.name}: {spec.url}: {exc}") from exc
            self._channels[spec.name] = channel
            logger.info("%s: %s (%s)", spec.name, spec.url, spec.codec)
            if spec.sensor is not None:
                self._sensors.append(
                    _SensorDevice(
                        spec,
                        spec.sensor,
                        channel,
                        self._hilspy,
                        self.clock is None,
                        self._clock_time,
                    )
                )
                continue
            if spec.messages:
                kind = _EcuDevice if spec.is_ecus else _MessageDevice
                self._messages.append(kind(spec, channel, self._hilspy.Error))
            if spec.inputs or spec.name in waited or spec.is_ecus:
                receiver = self._receive_on(spec, waited.get(spec.name, ()))
                self._check_ecus(receiver, waited.get(spec.name, ()))

    def _check_ecus(
        self,
        receiver: _Receiver,
        waited: Sequence[Tuple[str, Mapping[str, Any]]],
    ) -> None:
        """That the variables of virtual ECUs the configuration reads are there:
        one that is not would leave the ego without its command, or a step
        waiting for its timeout.

        Raises:
            HilsOpenError: One is not.
        """
        if receiver.ecus is None:
            return
        spec = receiver.spec
        read = [
            (f"inputs[{i}]", x.name, [s.field for s in x.command.values() if s.field])
            for i, x in enumerate(spec.inputs)
        ] + [("a wait", name, list(match)) for name, match in waited]
        for where, ecu, variables in read:
            refusal = receiver.ecus.refusal(ecu, variables)
            if refusal is not None:
                raise HilsOpenError(f"{spec.name}: {where}: {refusal}")

    def startup(self) -> None:
        """Listen for runs, open the devices and run the ``startup`` steps,
        then serve the runs.

        The link's address is taken first, so that one the bridge cannot
        listen at fails before anything reaches the ECUs (nor do the
        ``shutdown`` steps run then: no startup step did, #2277).  So does a
        device that cannot be opened: the devices opened before it are closed
        again, and the bridge is not started (#2557).

        Raises:
            HilsListenError: The bridge cannot listen at ``runner.listen``.
            HilsOpenError: A device's channel could not be opened.
            HilsStepError: A startup step failed.
        """
        if self._started:
            return
        address = self.config.runner_listen
        if address and self._link is None:
            try:
                self._link = RunnerLink(address, self._events)
            except OSError as exc:
                raise HilsListenError(
                    f"runner.listen {address}: {exc.strerror or exc}"
                ) from exc
        try:
            self.open_devices()
        except BaseException:
            # Nothing was sent: what opened closes again, no shutdown step.
            self._close_all()
            raise
        self._started = True
        self._run_steps("startup", strict=True)
        if self._link is not None:
            self._link.start()

    @property
    def link_address(self) -> Optional[Tuple[str, int]]:
        """Where runs reach the bridge, once started; ``None`` without a link."""
        return self._link.address if self._link is not None else None

    def connect(self) -> None:
        """Connect to CARLA."""
        cfg = self.config
        self._client = self._carla.Client(cfg.host, cfg.port)
        self._client.set_timeout(cfg.timeout)
        self._world = self._client.get_world()
        logger.info("connected to CARLA at %s:%d", cfg.host, cfg.port)
        if not self._active:
            self._wait_for_ego()

    def close(self) -> None:
        """End a running scenario, run the ``shutdown`` steps (once started),
        close everything.

        Everything is closed even when ending the scenario or a step fails
        (#2557); such a failure is raised after."""
        try:
            try:
                if self._active:
                    self._finish()
            finally:
                if self._started:
                    self._run_steps("shutdown", strict=False)
        finally:
            # A scenario whose end failed is over all the same: a second
            # close() does not end it again on closed devices.
            self._active = False
            self._ego = None
            self._started = False
            self._close_all()

    def _close_all(self) -> None:
        """Close the link, the receivers, the sensors, the periodic messages and
        the channels -- each, even when one before it fails (logged)."""
        link, self._link = self._link, None
        closers: List[Tuple[str, Callable[[], None]]] = []
        if link is not None:
            closers.append(("the run link", link.close))
        closers += [(name, r.close) for name, r in self._receivers.items()]
        closers += [(s.spec.name, s.close) for s in self._sensors]
        closers += [(m.spec.name, m.stop) for m in self._messages]
        closers += [(name, c.close) for name, c in self._channels.items()]
        self._receivers.clear()
        self._sensors.clear()
        self._messages.clear()
        self._channels.clear()
        for name, close in closers:
            try:
                close()
            except Exception:  # noqa: BLE001 - the others must still close
                logger.exception("%s: failed to close", name)

    # -- lifecycle steps -----------------------------------------------------

    def _run_steps(self, phase: str, strict: bool) -> None:
        """Run *phase*'s steps; the first failure raises when *strict*, else
        each is logged -- an unexpected error too -- and the rest still run.  The ``warmup`` steps follow
        the world while they wait (:meth:`_pump`).

        Once the bridge is stopping (:meth:`stop`), a step that waits (a
        ``wait`` or a ``sleep``) ends at once, as a failure of its own
        (:class:`_Stopping`), but in the ``shutdown`` phase, whose steps run
        whole: the bridge is stopping then."""
        live = phase == "warmup"
        stoppable = phase != "shutdown"
        steps = self.config.steps(phase)
        if not steps:
            return
        logger.info("%s: %d step(s)", phase, len(steps))
        since = time.monotonic()
        self._catch_up()
        before = self._clock_now()
        try:
            for step in steps:
                try:
                    self._run_step(step, since, live, stoppable)
                except _Stopping as exc:
                    if strict:
                        raise _Stopping(f"{phase}: {exc}") from exc
                    logger.info("%s: %s skipped (stopping)", phase, step.describe())
                except HilsStepError as exc:
                    if strict:
                        raise HilsStepError(f"{phase}: {exc}") from exc
                    logger.warning("%s: %s", phase, exc)
                except Exception:
                    if strict:
                        raise
                    # Not a step's own failure: the other steps still run.
                    logger.exception("%s: %s failed", phase, step.describe())
        finally:
            if not live and self._clock_now() != before:
                # The clock followed the wall clock meanwhile: the next tick
                # must not add the world time that passed as well.
                self._last_time = None

    def _run_step(
        self,
        step: StepSpec,
        since: float,
        live: bool = False,
        stoppable: bool = True,
    ) -> None:
        logger.info("  %s", step.describe())
        if step.kind == "sleep":
            self._pump(lambda: False, step.seconds, live, stoppable)
            return
        if step.kind == "wait":
            receiver = self._receivers.get(step.device)
            if receiver is None:
                raise HilsStepError(f"{step.describe()}: {step.device} is not open")
            assert step.name is not None
            name: str = step.name
            seen = receiver.seen
            if not self._pump(
                lambda: seen(name, step.match, since),
                step.seconds,
                live,
                stoppable,
            ):
                raise self._timed_out(step)
            return
        channel = self._channels.get(step.device)
        if channel is None:
            raise HilsStepError(f"{step.describe()}: {step.device} is not open")
        try:
            if step.name is None:
                channel.send(self._hilspy.Message(data=step.data, id=step.frame_id))
            else:
                values = {k: v.resolve(self._signals) for k, v in step.fields.items()}
                channel.send(step.name, values)
        except Exception as exc:  # noqa: BLE001 - hilspy.Error, or a missing signal
            raise HilsStepError(f"{step.describe()} failed: {exc}") from exc

    def _timed_out(self, step: StepSpec) -> HilsStepError:
        """The failure of a ``wait`` *step* nothing satisfied in time."""
        receiver = self._receivers[step.device]
        expected = f" with {dict(step.match)}" if step.match else ""
        return HilsStepError(
            f"{step.device} sent no {step.name}{expected} within "
            f"{step.seconds} s{_last_seen(receiver.latest(str(step.name)), step.match)}"
        )

    def _pump(
        self,
        done: Callable[[], bool],
        seconds: float,
        live: bool = False,
        stoppable: bool = True,
    ) -> bool:
        """Wait up to *seconds* for *done*; the simulated clock follows the wall
        clock meanwhile, or, *live*, the world's ticks are served
        (:meth:`step`).  Whether *done* came true.

        Raises:
            HilsStepError: *live*, and the scenario ended meanwhile (its ego
                went away).
            _Stopping: *stoppable*, and the bridge is stopping (:meth:`stop`):
                a SIGTERM does not wait out a long step (#2277).
        """
        start = last = time.monotonic()
        while True:
            if done():
                return True
            if stoppable and self._stop.is_set():
                raise _Stopping("the bridge is stopping")
            now = time.monotonic()
            if now - start >= seconds:
                return False
            if live:
                self.step(min(_TICK_POLL_S, seconds - (now - start)))
                if not self._active:
                    raise HilsStepError("the scenario ended")
                continue
            pause = min(_STEP_POLL_S, seconds - (now - start))
            if stoppable:
                self._stop.wait(pause)
            else:
                time.sleep(pause)
            now = time.monotonic()
            if self.clock is not None:
                self.clock.advance(now - last)
            last = now

    @contextlib.contextmanager
    def _clock_follows_wall(self) -> Iterator[None]:
        """While the bridge's thread is busy outside a step (a sensor
        attaching), the simulated clock follows the wall clock from another
        thread, as it does while steps wait (:meth:`_pump`), so periodic
        messages keep flowing to the ECUs.  Without a simulated clock,
        hilspy's own threads keep them flowing: nothing to do."""
        clock = self.clock
        if clock is None:
            yield
            return
        done = threading.Event()

        def follow() -> None:
            last = time.monotonic()
            while not done.wait(_STEP_POLL_S):
                now = time.monotonic()
                try:
                    clock.advance(now - last)
                except Exception:  # noqa: BLE001 - a send failing must not end the thread
                    logger.exception("failed to advance the clock")
                last = now

        self._catch_up()
        before = self._clock_now()
        follower = threading.Thread(target=follow, name="hils-clock", daemon=True)
        follower.start()
        try:
            yield
        finally:
            done.set()
            follower.join()
            if self._clock_now() != before:
                # The clock followed the wall clock meanwhile: the next tick
                # must not add the world time that passed as well.
                self._last_time = None

    def _clock_now(self) -> Optional[float]:
        return None if self.clock is None else float(self.clock.now)

    def _catch_up(self) -> None:
        """Add the tick being served to the clock now, before lifecycle steps
        move it on (following the wall clock, or serving ticks of their own):
        applied after them, its older world time would tie the clock to the
        past, and the next tick would add the steps' time again."""
        snapshot, self._serving = self._serving, None
        if snapshot is not None:
            self._advance(snapshot)

    def _clock_time(self, elapsed: float) -> Optional[float]:
        """The simulated clock's time of the world's *elapsed* seconds, never
        past the clock's present; ``None`` without a simulated clock, or
        before a tick ties the clock to the world's time again."""
        clock, last = self.clock, self._last_time
        if clock is None or last is None:
            return None
        now = float(clock.now)
        return now - max(0.0, last - elapsed)

    # -- scenarios -----------------------------------------------------------

    @property
    def ego(self) -> Optional["carla.Actor"]:
        """The ego of the scenario running, if any."""
        return self._ego

    @property
    def active(self) -> bool:
        """Whether a scenario runs."""
        return self._active

    def _begin(self, ego: "carla.Actor", scenario: str) -> None:
        """Start a scenario for *ego*: periodic messages, the
        ``scenario_start`` steps, the sensors, then the ``warmup`` steps.

        The sensors are attached once the steps are over, failed or not:
        nothing a sensor measures is sent until the scenario is live (the
        next :meth:`step` flushes it), and the steps can wait for seconds.
        A sensor attached before them would queue all it measured meanwhile
        -- unbounded -- for the first flush to send stale.  Nothing in a step
        needs a sensor.

        The ``warmup`` steps wait on what the ECUs make of the sensors, so
        they run with the world followed (:meth:`step`), as a scenario runs.

        No channel stops data when a scenario begins: what a previous
        scenario's cuts stopped is carried again first -- every channel side,
        those an earlier end failed to restore included (#2444).

        Nor does a command from before it: the merged command is cleared
        first, as :meth:`_finish` clears it, so what is forwarded at
        ``ready`` is what the ECUs sent during this scenario's start and
        warmup.  An input merged while no scenario ran (a last command as an
        ECU powers down) would otherwise reach the run at ``ready``, which
        dates a command by when it reads it: fresh, and with
        ``hils.on_stale=hold`` held for the whole run (#2662).

        Raises:
            HilsStepError: A channel still stops data, CARLA cannot be
                read (its map, its snapshot: the server is down or
                restarting, #2557), or hilspy refuses a periodic message
                (#3897) -- the scenario does not start -- or a
                scenario_start or warmup step failed (the scenario is still
                running, and ends as any other).
        """
        assert self._world is not None
        self._begun = time.monotonic()
        with self._command_lock:
            self._command = {}
            self._command_version += 1
        try:
            self._reconnect_all()
        except Exception as exc:  # noqa: BLE001 - refused, as a failed step
            raise HilsStepError(
                "the data a previous scenario cut cannot be carried again "
                f"({', '.join(self._still_cut())}: {exc}); the scenario does "
                "not start"
            ) from exc
        # Read before the scenario is active: a CARLA that fails here leaves
        # no scenario the run (or the bridge) waits on.
        try:
            self._map = self._world.get_map()
            snapshot = self._world.get_snapshot()
            self._ego = ego
            state = self._state(snapshot)
        except RuntimeError as exc:
            self._ego = None
            raise HilsStepError(
                f"CARLA cannot be read ({exc}); the scenario does not start"
            ) from exc
        if state is None:
            state = EgoState(
                time=float(snapshot.timestamp.elapsed_seconds),
                frame=int(snapshot.frame),
                location=(0.0, 0.0, 0.0),
                rotation=(0.0, 0.0, 0.0),
            )
        self._signals = ego_signals(state)
        # Started before the scenario is active: a message hilspy refuses
        # (#3897) stops those already started and leaves no scenario.
        try:
            for message_device in self._messages:
                message_device.start(self._signals)
        except HilsStepError as exc:
            for message_device in self._messages:
                message_device.stop()
            self._ego = None
            raise HilsStepError(f"{exc}; the scenario does not start") from exc
        self._active = True
        logger.info(
            "scenario %sstarts: ego %d (%s)",
            f"{scenario!r} " if scenario else "",
            ego.id,
            ego.type_id,
        )
        dt = float(snapshot.delta_seconds) or FIXED_DELTA_SECONDS
        failed: List[str] = []
        try:
            self._run_steps("scenario_start", strict=True)
        finally:
            # A failed step leaves the scenario running: it needs its sensors.
            # Attaching can take seconds (carla_canvas connects to its
            # renderer and loads the world at the first listen()): the
            # periodic messages keep flowing meanwhile.
            with self._clock_follows_wall():
                for sensor_device in self._sensors:
                    try:
                        sensor_device.attach(self._carla, self._world, ego, dt)
                    except Exception as exc:
                        logger.exception(
                            "%s: failed to attach the sensor", sensor_device.spec.name
                        )
                        failed.append(f"{sensor_device.spec.name} ({exc})")
        if failed:
            # The ECUs would run the scenario without the sensor's data: the
            # run fails, rather than pass on what they could not see.
            raise HilsStepError(
                f"sensor(s) failed to attach: {', '.join(failed)}; the ECUs "
                "would get none of their data"
            )
        self._run_steps("warmup", strict=True)

    def _finish(self) -> None:
        """End the scenario: remove the sensors, carry what its cuts stopped
        again, so that the ``scenario_end`` steps reach the ECUs (and hear
        back from them), run those steps, then stop the periodic messages.

        The sensors go first, as :meth:`_begin` attaches them last: the steps
        can wait for seconds, during which nothing is flushed, and a sensor
        still listening meanwhile would queue all it measured -- unbounded --
        only to be dropped when it is removed.  Nothing in a step needs a
        sensor, and nothing it measured is sent once it is removed."""
        with self._forward_lock:
            # A command being sent finishes first: none follows ``ended``.
            self._forwarding = False
            self._run_conn = None
        self._run_scenario = False
        self._watches.clear()
        self._reported.clear()
        for sensor_device in self._sensors:
            try:
                sensor_device.detach()
            except Exception:  # noqa: BLE001 - the scenario must still end
                logger.exception(
                    "%s: failed to remove the sensor", sensor_device.spec.name
                )
        try:
            self._reconnect_all()
        except Exception:  # noqa: BLE001 - the scenario must still end
            logger.exception("failed to restore the cut data")
        self._run_steps("scenario_end", strict=False)
        for message_device in self._messages:
            message_device.stop()
        with self._command_lock:
            self._command = {}
            self._command_version += 1
        self._ego = None
        self._active = False
        self._wait_for_ego()
        logger.info("scenario ended")

    def _wait_for_ego(self) -> None:
        """Start a wait without an ego, from now."""
        self._without_ego_since = time.monotonic()
        self._without_ego_warned = False

    def _check_ego_wait(self) -> None:
        """Warn, once a wait, when no scenario's ego came for ``ego.wait`` s
        (wall clock, as the run's own timeouts); the bridge keeps waiting."""
        if self._active or self._without_ego_warned:
            return
        waited = time.monotonic() - self._without_ego_since
        if waited < self.config.ego_wait:
            return
        self._without_ego_warned = True
        logger.warning(
            "no ego %r for %.0f s (ego.wait); still waiting for one",
            self.config.role_name,
            waited,
        )

    def disconnect(
        self,
        cut_id: str,
        device: Optional[str] = None,
        messages: Optional[Sequence[str]] = None,
        direction: str = "both",
    ) -> None:
        """Stop data, as a break in the communication path would, until
        :meth:`reconnect` with *cut_id* or the scenario's end: *messages* (by
        name; everything when ``None``) of *device* (every device when
        ``None``), in *direction* (:data:`~.protocol.LINK_DIRECTIONS`).

        Cuts add up: a device stops what any of its cuts stops, and a cut
        given again under its *cut_id* is replaced.

        Raises:
            ValueError: No scenario runs, no such device or direction,
                messages that are not a list of names or name none, or the
                device's channel refused the cut (which is then not made).
        """
        if not self._active:
            raise ValueError("no scenario runs")
        refusal = cut_refusal(direction, device, list(self._channels))
        if refusal is not None:
            raise ValueError(refusal)
        if messages is not None and (
            isinstance(messages, str) or not isinstance(messages, (list, tuple))
        ):
            raise ValueError("messages must be a list of names")
        names = None if messages is None else frozenset(str(m) for m in messages)
        refusal = messages_refusal(names)
        if refusal is not None:
            raise ValueError(refusal)
        saved = dict(self._cuts)
        self._cuts[cut_id] = _Cut(device, names, _DIRECTION_SIDES[direction])
        try:
            self._apply_cuts()
        except self._hilspy.Error as exc:
            # Undone, so the cut does not fail every later change of the cuts.
            self._cuts = saved
            try:
                self._apply_cuts()
            except Exception:  # noqa: BLE001 - the run must still hear of it
                # A side that still fails (this one, or one an earlier change
                # left unsettled) is set again by the next change (#2444).
                logger.exception("failed to undo the refused cut")
            raise ValueError(str(exc)) from exc
        logger.warning(
            "%s: %s stopped (%s)",
            device or "every device",
            "every message" if names is None else ", ".join(sorted(names)),
            direction,
        )

    def reconnect(self, cut_id: str) -> None:
        """Carry what the cut *cut_id* stopped again (nothing if there is none)."""
        if self._cuts.pop(cut_id, None) is not None:
            logger.info("cut %r restored", cut_id)
            self._apply_cuts()

    def _device_of(self, device: Optional[str], name: str) -> str:
        """The device a run means by *device*, sending or watching the message
        *name*; ``None`` is the one whose virtual ECU *name* is.

        Raises:
            ValueError: There is none, more than one, or it carries no named
                messages.
        """
        if device is None:
            found = [
                spec.name
                for spec in self.config.devices
                if (receiver := self._receivers.get(spec.name)) is not None
                and receiver.ecus is not None
                and name in receiver.ecus.names
            ]
            if len(found) == 1:
                return found[0]
            raise ValueError(
                f"{name!r} is an ECU of {', '.join(found)}; name the device"
                if found
                else f"no virtual ECU {name!r}; name the device for a message"
            )
        refusal = cut_refusal("both", device, list(self._channels))
        if refusal is not None:
            raise ValueError(refusal)
        spec = next(s for s in self.config.devices if s.name == device)
        if spec.sensor is not None or spec.codec.partition(":")[0].lower() == "raw":
            raise ValueError(f"device {device!r} carries no named messages")
        return device

    def send_message(
        self, device: Optional[str], name: str, fields: Mapping[str, Any]
    ) -> None:
        """Send the message *name* with *fields* to *device* once (a virtual
        ECU's inputs and parameters, which it keeps), for a run.

        Raises:
            ValueError: No scenario runs, no such device, or hilspy refused
                the message.
        """
        if not self._active:
            raise ValueError("no scenario runs")
        target = self._device_of(device, name)
        try:
            self._channels[target].send(name, dict(fields))
        except (self._hilspy.Error, TypeError, ValueError) as exc:
            raise ValueError(f"{target}: {name}: {exc}") from exc
        logger.info("%s: %s <- %s", target, name, dict(fields))

    def watch(self, watch_id: str, device: Optional[str], name: str) -> None:
        """Report the newest *name* received from *device* to the run, as
        *watch_id*, on every tick it changed, until the scenario ends.

        Raises:
            ValueError: No scenario runs, or no such device or virtual ECU.
        """
        if not self._active:
            raise ValueError("no scenario runs")
        target = self._device_of(device, name)
        receiver = self._receivers.get(target)
        if receiver is None:
            spec = next(s for s in self.config.devices if s.name == target)
            receiver = self._receive_on(spec)
        if receiver.ecus is not None:
            refusal = receiver.ecus.refusal(name)
            if refusal is not None:
                raise ValueError(f"{target}: {refusal}")
        self._watches[watch_id] = (target, name)
        self._report()

    def _report(self) -> None:
        """Send the run what it watches that changed."""
        link = self._link
        if link is None:
            return
        for watch_id, (device, name) in self._watches.items():
            fields = self._receivers[device].latest_since(name, self._begun)
            if fields is None:
                continue
            fields = {
                k: v for k, v in fields.items() if isinstance(v, (int, float, str))
            }
            if self._reported.get(watch_id) != fields:
                self._reported[watch_id] = fields
                _reply(
                    link,
                    self._run_conn,
                    {"type": "message", "id": watch_id, "fields": fields},
                )

    def _apply_cuts(self) -> None:
        """Set every device's channel to stop what its cuts stop together,
        changing only the sides whose combined cut changed -- or whose last
        change failed, which is tried again.

        Every side is set, even when one before it fails (#2444): a channel
        left cut would stop its data in the scenarios that follow.  A side
        that fails is set again by the next call.

        Raises:
            Exception: The first side's failure, once every side was tried
                (the others are logged).
        """
        cuts = list(self._cuts.values())
        errors: List[Exception] = []
        for name, channel in self._channels.items():
            for side in _SIDES:
                # Nothing (an empty set), everything (None), or these names.
                stopped = stopped_messages(cuts, name, side)
                if (name, side) not in self._unsettled and self._applied.get(
                    (name, side), frozenset()
                ) == stopped:
                    continue
                receiver = self._receivers.get(name)
                if side == "recv" and receiver is not None and receiver.ecus:
                    receiver.cut = stopped
                    self._applied[(name, side)] = stopped
                    continue
                try:
                    if stopped is None:
                        channel.disconnect(direction=side)
                    elif stopped:
                        channel.disconnect(direction=side, messages=sorted(stopped))
                    else:
                        channel.reconnect(direction=side)
                except Exception as exc:  # noqa: BLE001 - the others still
                    # What the side stops is not known: set it next time.
                    self._unsettled.add((name, side))
                    if errors:
                        logger.error(
                            "%s: failed to set what is stopped (%s): %s",
                            name,
                            side,
                            exc,
                        )
                    errors.append(exc)
                    continue
                self._unsettled.discard((name, side))
                self._applied[(name, side)] = stopped
        if errors:
            raise errors[0]

    def _reconnect_all(self) -> None:
        """Carry everything again: every channel side, even when one fails.

        Raises:
            Exception: A channel side failed to carry its data again
                (:meth:`_apply_cuts`); the others were.
        """
        if self._cuts:
            self._cuts.clear()
            logger.info("every cut restored")
        self._apply_cuts()

    def _still_cut(self) -> List[str]:
        """The channel sides that may still stop data (``"device (side)"``):
        those set to stop some, and those whose last change failed."""
        return [
            f"{name} ({side})"
            for name, side in sorted(set(self._applied) | self._unsettled)
            if (name, side) in self._unsettled
            or self._applied[(name, side)] != frozenset()
        ]

    def _on_input(self, spec: DeviceSpec, message: Any) -> None:
        """A receiving thread's message: merge its command fields, forward them."""
        values: Dict[str, float] = {}
        for input_spec in spec.inputs:
            if input_spec.name == message.name:
                values.update(input_spec.values(message.fields))
        if not values:
            return
        with self._command_lock:
            self._command.update(values)
            self._command_version += 1
        self._forward()

    def _forward(self, start: bool = False) -> None:
        """Send the run the newest merged command, unless it has it already;
        with *start*, start forwarding first (after ``ready``).

        The receiving threads of several devices call this at once: a thread
        merged its fields, but another may send before it does.  So the
        command is copied while :attr:`_forward_lock` is held, right before
        the send, and a thread whose fields went out with another's newer copy
        sends nothing -- the last command sent is always the newest.
        :attr:`_command_lock` is not held while sending: a slow link must not
        hold up merging, :attr:`command` or :meth:`_finish`.
        """
        with self._forward_lock:
            if start:
                self._forwarding = True
            link = self._link
            if not self._forwarding or link is None:
                return
            with self._command_lock:
                version = self._command_version
                if version == self._forwarded_version or not self._command:
                    return
                command = dict(self._command)
            _reply(
                link,
                self._run_conn,
                {"type": "command", "mode": self.config.command_mode, **command},
            )
            self._forwarded_version = version

    @property
    def command(self) -> Dict[str, float]:
        """The ECUs' latest command fields."""
        with self._command_lock:
            return dict(self._command)

    def _handle(self, event: "Event | Tuple[str, Dict[str, Any]]") -> None:
        """A run's request (:class:`~.link.RunnerLink`).

        The answers go to the connection the request came on
        (:data:`~.link.Event`'s number), and only while it is the current
        one: a run that gave up while its ``start`` was being served gets
        neither its ``ready`` nor its commands sent to the next run, and a
        ``start`` whose connection is gone by the time it is served is
        skipped (its ``gone`` follows it on the queue, #2742).
        """
        kind, message, *rest = event
        # A two-item event (no connection number) is test-only: the tests
        # drive _handle directly; RunnerLink's events always carry one.
        conn: Optional[int] = rest[0] if rest else None
        link = self._link
        if kind == "connect":
            self._session = True
            return
        if kind == "gone":
            self._session = False
            if (
                self._active
                and self._run_scenario
                and (conn is None or self._run_conn is None or conn == self._run_conn)
            ):
                logger.warning("the run went away during its scenario")
                self._finish()
            return
        assert link is not None
        if kind == "end":
            if self._active:
                self._finish()
            _reply(link, conn, {"type": "ended"})
            return
        if kind == "disconnect":
            device = message.get("device")
            try:
                self.disconnect(
                    str(message.get("id", "")),
                    None if device is None else str(device),
                    message.get("messages"),
                    str(message.get("direction", "both")),
                )
            except ValueError as exc:
                _reply(link, conn, {"type": "error", "message": f"disconnect: {exc}"})
            return
        if kind == "reconnect":
            self.reconnect(str(message.get("id", "")))
            return
        if kind in ("send", "watch"):
            device = message.get("device")
            device = None if device is None else str(device)
            name = str(message.get("name"))
            try:
                if kind == "send":
                    self.send_message(device, name, message.get("fields") or {})
                else:
                    self.watch(str(message.get("id", "")), device, name)
            except ValueError as exc:
                _reply(link, conn, {"type": "error", "message": f"{kind}: {exc}"})
            return
        # start
        if conn is not None and not link.current(conn):
            # The run gave up (its ready timeout) before its start came up:
            # nothing is started for it, nor answered to the next run.
            logger.debug("skipped the start of connection %d: it has gone", conn)
            return
        if self._world is None:
            # CARLA has not been reached yet (run() keeps trying): the run
            # fails at once rather than wait out its ready timeout (#3898).
            cfg = self.config
            reason = f"CARLA at {cfg.host}:{cfg.port} cannot be reached"
            if self._connect_error is not None:
                # The cause shows: a version mismatch, a wrong address, ...
                reason += f" ({self._connect_error})"
            logger.error("a run started while %s", reason)
            _reply(link, conn, {"type": "error", "message": reason})
            return
        if self._active:
            self._finish()
        with self._forward_lock:
            self._run_conn = conn
        ego_id = message.get("ego_id")
        self._run_ego = ego_id if isinstance(ego_id, int) else None
        try:
            if self._client is not None:
                # The run may have loaded another map: a new world.
                self._world = self._client.get_world()
            assert self._world is not None
            ego = (
                self._world.get_actor(int(ego_id)) if isinstance(ego_id, int) else None
            )
        except RuntimeError as exc:  # the server is down or restarting (#2557)
            logger.error("CARLA cannot be read: %s", exc)
            _reply(
                link, conn, {"type": "error", "message": f"CARLA cannot be read: {exc}"}
            )
            return
        if ego is None:
            _reply(
                link,
                conn,
                {"type": "error", "message": f"no ego with actor id {ego_id}"},
            )
            return
        self._run_scenario = True
        try:
            self._begin(ego, str(message.get("scenario", "")))
        except HilsStepError as exc:
            # A stop (SIGTERM) is no step failure: the run is still told.
            logger.log(
                logging.INFO if isinstance(exc, _Stopping) else logging.ERROR,
                "%s",
                exc,
            )
            _reply(link, conn, {"type": "error", "message": str(exc)})
            return
        self._answer_ready(conn)

    def _answer_ready(self, conn: Optional[int]) -> None:
        """Tell the run its scenario may start, and forward its commands."""
        _reply(self._link, conn, {"type": "ready"})
        # Through _forward, so that this command does not overtake a newer
        # one a receiving thread forwards as soon as forwarding starts.
        self._forward(start=True)

    def _run_connected(self) -> bool:
        """Whether a run is connected, by its ``connect`` event or by the link
        itself: a run connects before it spawns its ego (#4437), and its
        ``connect`` can still be queued behind the tick that first shows that
        ego, which the bridge was waiting for meanwhile."""
        if self._session:
            return True
        link = self._link
        return isinstance(link, RunnerLink) and link.connected

    def _find_ego(self) -> None:
        """Without a run connected, the ego appearing starts a scenario -- not
        the ego of a run that went away.

        While a run is connected, the ego that appears is left alone: a run
        connects before it spawns its ego (#4437), and the ECUs stay idle
        until its ``start``.  A connection that goes away without one (a
        health check, or a run that failed before its scenario) leaves the
        ego to this rule again: the bridge cannot tell the two apart."""
        now = time.monotonic()
        if now < self._next_scan:
            return
        self._next_scan = now + _EGO_SCAN_INTERVAL_S
        assert self._world is not None
        try:
            ego = find_actor_in_world(self._world, self.config.role_name)
            if ego is not None and ego.id == self._run_ego:
                # find_actor_in_world keeps answering the actor it found
                # while it lives: look past the run's ego for one spawned
                # beside it.
                run_ego = self._run_ego
                ego = find_actor_in_list(
                    [a for a in self._world.get_actors() if a.id != run_ego],
                    self.config.role_name,
                )
        except RuntimeError as exc:  # the server is down or restarting (#2557)
            logger.debug("no actors to look for the ego in: %s", exc)
            return
        if ego is None:
            return
        if self._run_connected():
            return
        self._run_scenario = False
        try:
            self._begin(ego, "")
        except HilsStepError as exc:
            logger.log(
                logging.INFO if isinstance(exc, _Stopping) else logging.ERROR,
                "%s",
                exc,
            )

    def _state(self, snapshot: "carla.WorldSnapshot") -> Optional[EgoState]:
        assert self._ego is not None and self._map is not None
        found = snapshot.find(self._ego.id)
        if found is None:
            return None
        transform = found.get_transform()
        location = transform.location
        geo = self._map.transform_to_geolocation(location)
        # Grid north (world -y) is not true north on a projected
        # geo-reference: its true bearing here, from the same geolocation
        # (#4340).  One more transform a tick, as cheap as the first.
        ahead = self._map.transform_to_geolocation(
            self._carla.Location(
                float(location.x),
                float(location.y) - _GRID_NORTH_STEP_M,
                float(location.z),
            )
        )
        grid_north = grid_north_bearing(
            (float(geo.latitude), float(geo.longitude)),
            (float(ahead.latitude), float(ahead.longitude)),
        )
        vehicle = (
            self._ego.as_vehicle() if hasattr(self._ego, "as_vehicle") else self._ego
        )
        control = vehicle.get_control()
        rotation = transform.rotation
        return EgoState(
            time=float(snapshot.timestamp.elapsed_seconds),
            frame=int(snapshot.frame),
            location=_vector(location),
            rotation=(float(rotation.pitch), float(rotation.yaw), float(rotation.roll)),
            velocity=_vector(found.get_velocity()),
            acceleration=_vector(found.get_acceleration()),
            angular_velocity=_vector(found.get_angular_velocity()),
            geolocation=(
                float(geo.latitude),
                float(geo.longitude),
                float(geo.altitude),
            ),
            throttle=float(control.throttle),
            brake=float(control.brake),
            steer=float(control.steer),
            hand_brake=bool(control.hand_brake),
            reverse=bool(control.reverse),
            gear=int(control.gear),
            grid_north=grid_north,
        )

    # -- the loop ------------------------------------------------------------

    def handle_events(self) -> None:
        """Serve the runs' requests that arrived."""
        while True:
            try:
                event = self._events.get_nowait()
            except queue.Empty:
                return
            try:
                self._handle(event)
            except Exception:
                logger.exception("failed to serve a run's %s", event[0])

    def step(self, timeout: Optional[float] = None) -> bool:
        """Wait up to *timeout* s (the configuration's when ``None``) for the next
        tick and serve it; ``False`` when none came."""
        assert self._world is not None
        try:
            snapshot = self._world.wait_for_tick(
                self.config.timeout if timeout is None else timeout
            )
        except RuntimeError as exc:
            if time.monotonic() - self._last_tick >= self.config.timeout:
                # Quiet for long: the runner is between runs, or loaded another
                # map (a new episode, whose world object is a new one).
                logger.debug("no tick: %s", exc)
                self._last_tick = time.monotonic()
                if self._refresh_world():
                    logger.info("the ego is gone")
                    self._finish()
            self._check_ego_wait()
            return False
        self._last_tick = time.monotonic()
        self._serve(snapshot)
        self._check_ego_wait()
        return True

    def _serve(self, snapshot: "carla.WorldSnapshot") -> None:
        """Serve the tick *snapshot* is of."""
        self._serving = snapshot
        try:
            stale = False
            if not self._active:
                if self._run_ego is not None and snapshot.find(self._run_ego) is None:
                    self._run_ego = None
                self._find_ego()
                # A scenario that just started here may have served newer
                # ticks already (its warmup steps follow the world,
                # :meth:`_pump`): this one's state is older, and the ECUs
                # would get it until the next tick, its time and frame going
                # backwards (#4474).
                stale = self._signals.get("frame", -math.inf) > snapshot.frame
            if self._active and self._ego is not None and not stale:
                state = self._state(snapshot)
                if state is None:
                    logger.info("the ego is gone")
                    self._finish()
                else:
                    self._signals = ego_signals(state)
                    for message_device in self._messages:
                        try:
                            message_device.update(self._signals)
                        except Exception:
                            logger.exception(
                                "%s: failed to update", message_device.spec.name
                            )
            for sensor_device in self._sensors:
                sensor_device.flush()
            # Unless a scenario's steps took it in already (:meth:`_catch_up`).
            self._catch_up()
        finally:
            # A step that failed partway: its snapshot is never applied later
            # (the next tick's difference from the last anchor covers its time).
            self._serving = None
        for receiver in self._receivers.values():
            if not self._threaded:
                receiver.drain()
            receiver.refresh()
        self._report()

    def _refresh_world(self) -> bool:
        """After a quiet period, take the server's world anew (the runner may
        have loaded another map); whether the scenario's ego is gone.

        A server that cannot be reached (down, or restarting) is still waited
        for (#2557): the world held is kept, the ego taken to be there, and
        the next quiet period tries again."""
        try:
            if self._client is not None:
                self._world = self._client.get_world()
            return self._ego is not None and not self._ego.is_alive
        except RuntimeError as exc:
            logger.debug("CARLA cannot be reached: %s; still waiting", exc)
            return False

    def _advance(self, snapshot: "carla.WorldSnapshot") -> None:
        """Advance the clock by the simulated time since the last tick."""
        elapsed = float(snapshot.timestamp.elapsed_seconds)
        last, self._last_time = self._last_time, elapsed
        if self.clock is None or last is None:
            return
        dt = elapsed - last
        if dt <= 0.0:  # a new episode restarted the world's clock
            dt = float(snapshot.delta_seconds)
        if dt > 0.0:
            self._move_clock(dt)

    def _move_clock(self, dt: float) -> None:
        """Move the simulated clock on by the *dt* seconds a tick took."""
        assert self.clock is not None
        self.clock.advance(dt)

    def run(self) -> None:
        """Start up, connect, and serve runs and ticks until :meth:`stop`.

        A CARLA server that is not up yet is waited for (the startup steps
        have run by then), the runs' requests served meanwhile: a run that
        starts then gets an ``error`` (#3898).

        A :meth:`stop` during the startup steps ends them (:meth:`_pump`), and
        the bridge returns without reaching CARLA; :meth:`close` still runs
        the ``shutdown`` steps.

        Once it is up, a CARLA server that goes down or restarts is waited
        for again (#2557): the quiet period's refresh of the world, and the
        scans for an ego, try again later.

        Raises:
            HilsListenError: The bridge cannot listen at ``runner.listen``.
            HilsOpenError: A device's channel could not be opened.
            HilsStepError: A startup step failed.
        """
        try:
            self.startup()
        except _Stopping:
            logger.info("stopped during the startup steps")
            return
        attempts = 0
        while self._world is None and not self._stop.is_set():
            try:
                self.connect()
            except RuntimeError as exc:
                self._connect_error = exc
                logger.log(
                    logging.DEBUG if attempts else logging.WARNING,
                    "no CARLA at %s:%d (%s); retrying every %.0f s",
                    self.config.host,
                    self.config.port,
                    exc,
                    _CONNECT_RETRY_S,
                )
                attempts += 1
                self._serve_while_waiting(_CONNECT_RETRY_S)
        if self._stop.is_set():
            return
        logger.info("ready: waiting for scenarios (ego %r)", self.config.role_name)
        while not self._stop.is_set():
            self.handle_events()
            self.step(_TICK_POLL_S)

    def _serve_while_waiting(self, seconds: float) -> None:
        """Wait *seconds* (less on :meth:`stop`), serving the runs' requests
        meanwhile: the run link is up before CARLA is reached (#3898)."""
        deadline = time.monotonic() + seconds
        while not self._stop.is_set():
            self.handle_events()
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return
            self._stop.wait(min(remaining, _TICK_POLL_S))

    def stop(self) -> None:
        """Have :meth:`run` return after the tick it is serving; a lifecycle
        step waiting meanwhile (but a ``shutdown`` one) ends at once."""
        self._stop.set()
