"""Record a scenario run -- its vehicles, pedestrians, traffic lights, the ego's
plan, its conditions and verdict -- as JSON lines.

The scenario runner steps the world itself, so it records right after each
``world.tick()`` from the snapshot that tick produced -- every tick, with no
second CARLA client following the world from outside (one that polls the server
while the runner loads a map can leave CARLA 0.10 answering every call with
``std::exception``).  Consumers (the carla-hub run report) replay the file.

One JSON object per line, in CARLA's (left-handed) frame, metres/degrees
(format version :data:`SCHEMA_VERSION`):

* ``{"type": "world", "schema_version": 2, "map": ..., "episode": ...}`` --
  once, when recording starts.
* ``{"type": "map", "name", "source", "lanelet2", "opendrive",
  "projector_info", "projector_type", "mgrs_offset", "z_offset"}`` -- once,
  next: the map files the run read, each with its path and SHA-256, and
  ``source``, where the map came from (``map.directory``,
  ``carla-pack:OWNER/REPO/PACK@VERSION`` for a content pack, or
  ``map.source``).
* ``{"type": "sensors", "renderer", "config", "client", "plugin"}`` -- once,
  next: what drew the run's frames.  ``"carla"`` is the server; with
  ``canvas.config`` it is ``"carla_canvas"``, and the configuration it drew
  them by is named and hashed, beside the client that read it
  (:mod:`~autoware_carla_scenario.canvas`).
* ``{"type": "actor", "id", "type_id", "role", "extent": [x,y,z],
  "center": [x,y,z]}`` -- the first time a vehicle/walker is seen; ``extent`` is
  the bounding box's half size, ``center`` its offset from the actor origin.
* ``{"type": "rear_axle", "id", "offset"}`` -- right after an ego's ``actor``
  record: where its rear axle (``base_link``) is along its x axis.
* ``{"type": "traffic_light", "id", "opendrive_id", "location": [x,y,z],
  "boxes": [[x, y, z, ex, ey, ez, yaw], ...], "stops": [[x, y, z, yaw], ...]}``
  -- every traffic light, once: its light heads' boxes (world frame, half
  sizes) and the waypoints of its stop lines.
* ``{"type": "run", "seed", "scenario_hash"}`` -- once, after the traffic
  lights: the run's seed and the digest of the concrete scenario it runs,
  its seed aside (:mod:`~autoware_carla_scenario.scenario_hash`; null when
  nothing set it).
* ``{"type": "warmup", "ticks", "start_frame", "end_frame"}`` -- once, before
  the first tick: how many frames of the CARLA recording are the warm-up,
  which the file leaves out.
* ``{"type": "actor_gone", "id", "frame", "t"}`` -- before the first tick a
  recorded vehicle/walker is missing from.
* ``driver_scene`` -- the current live observation and any new planning
  decision on its original clock when T4Scene export is enabled.
* ``{"type": "prop", "frame", "t", "id", "type_id", "name", "extent",
  "center", "pose": [x, y, z, roll, pitch, yaw]}`` -- a prop
  (``static.prop.*``: a cone, a barrier, a sign a ``SpawnAction`` or a
  ``ConstructionZoneAction`` put down), before the first tick it is in, and
  again whenever it has moved more than :data:`PROP_MOVED_M` or turned more
  than :data:`PROP_TURNED_DEG` from the pose its last ``prop`` record holds:
  a prop is static, so it is in no tick, and each ``prop`` record holds until
  the next of its ``id``.  ``name`` is the one the action gave it (null for a
  prop no action added).
* ``{"type": "prop_gone", "id", "frame", "t"}`` -- before the first tick a
  recorded prop is missing from (removed by a ``DespawnAction``, or the
  zone's end).
* ``{"type": "tick", "frame", "t", "actors": [[id, x, y, z, roll, pitch, yaw,
  vx, vy, vz], ...], "control": {id: [throttle, steer, brake, gear]},
  "lights": {id: "Red"|"Yellow"|"Green"|"Off"|"Unknown"}}`` -- ``t`` is the
  scenario's simulated time (the clock pass/fail conditions report);
  ``control`` only for the ego; ``lights`` only the lights whose state changed
  since the last written tick (all of them in the first); ``light_arrows``
  (``{id: ["left"|"right"|"straight", ...]}``) only those whose arrow lamps lit
  green changed -- ``[]`` when they went out -- and none lit before the first
  (:mod:`~autoware_carla_scenario.coordinate.traffic_light_arrows`).  A walker's
  ``vx, vy, vz`` is measured from where it stood the tick before (one
  walking on CARLA's walker controller reports 0), every other actor's is
  what CARLA reports.  An ego's tick
  also carries ``"angular_velocity": {id: [wx, wy, wz]}`` (deg/s, CARLA's
  axes), which a reader moving the ego's velocity to its ``base_link`` needs,
  and ``"acceleration": {id: [ax, ay, az]}`` (m/s^2, CARLA's world axes, as
  ``Actor.get_acceleration()`` reports it -- what the ``acceleration``
  condition reads), from which the acceleration the ego reached is measured
  against the plan's (a driver's tracking error); a file written before
  either was recorded has none.  Ticks without any
  vehicle/walker are not written.
* ``{"type": "turn_indicators", "frame", "t", "states": {id:
  "off"|"left"|"right"|"hazard"}}`` -- right after a tick on which a recorded
  vehicle's turn indicators changed (every vehicle's the first time it is
  seen): only the vehicles whose indicators changed.
* ``{"type": "markers", "frame", "t", "actor", "polylines": [...]}`` -- after
  a tick on which the ego's debug markers (its plan) changed.
* ``{"type": "route", "frame", "t", "actor", "lanelet_ids": [...],
  "points": [[x, y, z], ...]}`` -- after a tick on which the route the ego
  drives to its goal changed (:class:`~autoware_carla_scenario.ego_route.EgoRoute`:
  a driver policy's road ahead runs along it): its lanelets in order and
  their centre line, which is empty when the map could not draw it; both
  empty, the ego has no route from then on.
* ``{"type": "plan", "frame", "t", "actor", "step", "planned_at_us",
  "policy", "inference_seconds", "turn_indicator", "debug_scalars",
  "points": [[dt, x, y, z, yaw], ...]}`` -- right after the ``markers`` line
  of a driver's plan (:class:`~autoware_carla_scenario.ego_plan.PlanMarkers`):
  the plan itself, each point timed ``dt`` seconds after it was made.
* ``{"type": "condition", "frame", "t", "role", "index", "label",
  "satisfied"}`` -- when a pass/fail condition is first checked, and whenever
  it changes.
* ``{"type": "action", "frame", "t", "phase", "index", "label", "action_type",
  "state"}`` -- an action's lifecycle state (:class:`ActionState`'s value) on
  the first tick of the loop, and whenever it changes.
* ``{"type": "adversity", "frame", "t", "label", "agent", "kind", "location",
  "probability", "is_probability", "weight", "avoidable", "victims",
  "response", "run_weight"}`` -- an adversity NADE sampled, on its tick
  (#397): ``weight`` the sampling action's, ``run_weight`` (optional) the
  run's weight so far, every action's sampling up to and including that
  tick -- not the run's final weight, which the ``importance_sampling_weight``
  metric (or the coverage file's ``outcome.weight``) has (#2815).
* ``{"type": "waypoint_arrival", "frame", "t", "label", "entity", "vertex",
  "kind", "mode", "target_t", "actual_t", "error_s"}`` -- a routed entity
  reached a waypoint with a time or a departure condition: when it was due
  (its time; the moment its condition first held) and when it arrived.
* ``{"type": "collision", "frame", "t", "actors": [role, role], "ids":
  [id, id], "impulse", "ego", "phase", "duration", "start_frame"}`` -- a
  vehicle, the ego (``ego: true``) or another, began (``phase: "start"``)
  or ended (``"end"``, with how long it lasted) a contact with a vehicle or
  a walker
  (:mod:`~autoware_carla_scenario.collision_events`); ``frame`` and ``t`` are
  the tick that took it up or saw it end, ``start_frame`` (optional) the
  frame of its first event.
* ``{"type": "walker_fallen", "frame", "t", "id", "role", "drop", "tilt"}``
  -- a walker was seen fallen over, once per walker.
* ``{"type": "spawn", "frame", "t", "label", "entity", "id"}`` -- a
  ``SpawnAction`` brought an entity spawned hidden into the scene, or a
  ``ReplayTrafficAction`` a recorded road user: then with ``track``, its
  track id in the recording.
* ``{"type": "despawn", "frame", "t", "label", "entity", "id", "reason"}``
  -- a ``DespawnAction`` (``reason: "action"``), or the run for a walker
  lying fallen (``"fallen"``), took an entity out of the world.
* ``{"type": "metric", "frame", "t", "values": {key: value}}`` -- after the
  last tick, a run judged on a ``MetricCondition``: the metrics computed once
  the run was over for each frame they were computed for (a number, a
  boolean for a yes/no metric, a string for one that names its state, or
  null), the values unrounded; then each metric condition's ``condition``
  records, from its first frame again.
* ``{"type": "result", "passed", "verdict", "message", "elapsed_seconds",
  "conditions"}`` -- last, the verdict.

:data:`SCHEMA_PATH` is the JSON Schema (2020-12) of a line, the format's
contract for readers in any language, and :data:`DRAFT7_SCHEMA_PATH` the same
in draft-07 (docs/trajectory_log.md).

Lines are encoded with orjson (stdlib ``json``'s output, faster; non-ASCII
text is written as UTF-8 rather than escaped) and the file is unbuffered,
so each line reaches the OS in one write and a killed run loses at most the
tick being written.
Recording is best effort: an error here is logged once and recording stops, it
never fails the scenario.
"""

from __future__ import annotations

import dataclasses
import hashlib
import logging
import math
import os
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any, Optional, Union, cast

if TYPE_CHECKING:
    from .entity.ego import EgoVehicle
    from .t4_scene.decisions import DriverSample

import orjson
import typesafe_carla.carla as carla

from .constants import EGO_ROLES, FIXED_DELTA_SECONDS
from .adversity_event import AdversityEvent
from .canvas import CONFIG_ENV as CANVAS_CONFIG_ENV
from .canvas import PLUGIN_ENV as CANVAS_PLUGIN_ENV
from .coordinate.map_manager import MapManager, run_carla_map
from .driver.control_output import ControlOutput
from .ego_plan import PlanMarkers
from .ego_route import EgoRoute
from .maps.source import redacted_url
from .kinematics.angle import normalize_angle_deg
from .kinematics.walker_motion import WalkerVelocities, is_walker
from .coordinate.traffic_light_arrows import green_arrows
from .utils.traffic_light import traffic_light_state_name
from .utils.turn_indicator import turn_indicator_state
from .waypoint_arrival import WaypointArrival

logger = logging.getLogger(__name__)

#: The version of the format the recorder writes (``world.schema_version``).
SCHEMA_VERSION = 2
#: The JSON Schema (2020-12) every line of the file conforms to.
SCHEMA_PATH = Path(__file__).resolve().parent / "schemas" / "trajectory.schema.json"
#: The same schema in draft-07, for code generators that cannot read 2020-12
#: tuples (generated from SCHEMA_PATH by scripts/trajectory_schema_draft7.py).
DRAFT7_SCHEMA_PATH = Path(__file__).resolve().parent / "trajectory_recorder.schema.json"
#: Actor type prefixes whose motion is recorded.
RECORDED_KINDS = ("vehicle.", "walker.")
#: The actor type prefix of a prop (a cone, a barrier, a sign): static, so
#: recorded in ``prop`` records -- its pose when it appears and whenever it
#: has moved -- rather than in every tick.
PROP_KIND = "static.prop."
#: How far (m) a prop must move, or turn (deg), from the pose its last
#: ``prop`` record holds for a new one to be written: a prop knocked aside
#: is, one settling on its physics is not, tick after tick.
PROP_MOVED_M = 0.05
PROP_TURNED_DEG = 1.0


def _rear_axle(actor: Any) -> Optional[float]:
    """Where the run takes an ego's rear axle to be, along its x axis from its
    origin, by the T4 dataset's rule (:func:`~autoware_carla_scenario.t4.ego_rear_axle`:
    a driver entity's rig origin, else the ``base_link`` the running ego set,
    else ``driver.rear_axle_offset_m`` of the run's T4 dataset, else from its
    wheels or its box), so the two put ``base_link`` in one place; ``None``
    when none can be read, or it is not finite,
    for the readers to fall back as docs/t4_scene.md says."""
    # Inside: t4 imports this module (map_frame_offset, inside too), and
    # loads its sensors and CARLA, which a log without an ego never needs.
    from .t4 import ego_rear_axle  # noqa: PLC0415

    try:
        offset = ego_rear_axle(actor)
    except Exception:  # noqa: BLE001 - the log goes on without it
        logger.debug(
            "No rear axle for actor %s", getattr(actor, "id", "?"), exc_info=True
        )
        return None
    # The schema's offset is a number: null would fail every reader (#2887).
    return offset if math.isfinite(offset) else None


def _r(value: float) -> float:
    return round(value, 3)


def _moved(old: list[float], new: list[float]) -> bool:
    """Whether a prop at pose *new* ``[x, y, z, roll, pitch, yaw]`` has moved
    from *old*, the pose its last ``prop`` record holds, enough to write it
    again; a value finite on one side only counts as a move."""
    for index, (a, b) in enumerate(zip(old, new)):
        if math.isfinite(a) != math.isfinite(b):
            return True
        if not math.isfinite(a):
            continue
        if index < 3:
            moved = abs(a - b) > PROP_MOVED_M
        else:  # an angle: the turn between the two
            moved = abs(normalize_angle_deg(a - b)) > PROP_TURNED_DEG
        if moved:
            return True
    return False


def _metric_value(
    value: Optional[Union[float, bool, str]],
) -> Optional[Union[float, bool, str]]:
    """A metric's value as a ``metric`` record holds it: a boolean or a
    string as it is (a bool is not a number here), a number as a float, null
    for one that is not finite."""
    if value is None or isinstance(value, (bool, str)):
        return value
    number = float(value)
    return number if math.isfinite(number) else None


def _light_record(tl: Any) -> dict[str, Any]:
    loc = tl.get_location()
    boxes: list[list[float]] = []
    stops: list[list[float]] = []
    try:
        for b in tl.get_light_boxes():
            boxes.append(
                [
                    _r(b.location.x),
                    _r(b.location.y),
                    _r(b.location.z),
                    _r(b.extent.x),
                    _r(b.extent.y),
                    _r(b.extent.z),
                    _r(b.rotation.yaw),
                ]
            )
        for wp in tl.get_stop_waypoints():
            t = wp.transform
            stops.append(
                [
                    _r(t.location.x),
                    _r(t.location.y),
                    _r(t.location.z),
                    _r(t.rotation.yaw),
                ]
            )
    except RuntimeError:
        pass
    try:
        opendrive_id = tl.get_opendrive_id()
    except (RuntimeError, AttributeError):
        opendrive_id = ""
    return {
        "type": "traffic_light",
        "id": tl.id,
        "opendrive_id": opendrive_id,
        "location": [_r(loc.x), _r(loc.y), _r(loc.z)],
        "boxes": boxes,
        "stops": stops,
    }


def _prop_fields(actor: Any) -> dict[str, Any]:
    """A prop's ``prop`` record fields that do not change: what it is, its
    name (the one a ``SpawnAction`` gave it, if any) and its box."""
    # Inside: the actions are a large import a log of no prop never needs.
    from .actions.spawn import prop_name  # noqa: PLC0415

    box = actor.bounding_box
    return {
        "id": int(actor.id),
        "type_id": actor.type_id,
        "name": prop_name(int(actor.id)),
        "extent": [_r(box.extent.x), _r(box.extent.y), _r(box.extent.z)],
        "center": [_r(box.location.x), _r(box.location.y), _r(box.location.z)],
    }


def _light_state(tl: Any) -> str:
    return traffic_light_state_name(tl.state)


#: (path, size, mtime) -> SHA-256: a sweep reads the same map case after case.
_DIGESTS: dict[tuple[str, int, int], str] = {}


def _file_ref(path: Optional[Path]) -> Optional[dict[str, Any]]:
    """*path* as the map record names a file: where, how big, its SHA-256."""
    if path is None:
        return None
    resolved = Path(path).resolve()
    stat = resolved.stat()
    key = (str(resolved), stat.st_size, stat.st_mtime_ns)
    if key not in _DIGESTS:
        digest = hashlib.sha256()
        with resolved.open("rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                digest.update(block)
        _DIGESTS[key] = digest.hexdigest()
    return {"path": str(resolved), "sha256": _DIGESTS[key], "bytes": stat.st_size}


def _projector_info(lanelet2_path: Optional[Path]) -> Optional[dict[str, Any]]:
    """The Lanelet2 map's ``map_projector_info.yaml``, as read, or None.

    The descriptor the run read the map with
    (:func:`~autoware_carla_scenario.coordinate.projection.read_projector_info`):
    one that is a link out of the map directory was ignored there, so it is
    not recorded here either, nor is one that cannot be read or is not a
    mapping.
    """
    if lanelet2_path is None:
        return None
    from .coordinate.projection import read_projector_info  # noqa: PLC0415

    return read_projector_info(Path(lanelet2_path))


def map_frame_offset() -> Optional[tuple[float, float, float]]:
    """The loaded Lanelet2 map's MGRS offset and elevation offset, ``(x, y,
    z)``, which carry CARLA's frame (``y`` flipped) into the map frame;
    ``None`` without a Lanelet2 map.  The T4 dataset's too (``t4``)."""
    mm = MapManager.get_instance()
    try:
        ox, oy = mm.mgrs_offset
        z_offset = mm.z_offset
    except RuntimeError:  # no Lanelet2 map loaded
        return None
    return (float(ox), float(oy), float(z_offset))


def _map_offsets() -> tuple[Optional[list[float]], Optional[float]]:
    """The loaded Lanelet2 map's MGRS offset and elevation offset, if any, as
    the map record keeps them (:func:`map_frame_offset`, to the millimetre)."""
    offset = map_frame_offset()
    if offset is None:
        return None, None
    return [_r(offset[0]), _r(offset[1])], _r(offset[2])


def _canvas_client() -> Optional[dict[str, Any]]:
    """The installed carla_canvas distribution and its version, or None.

    The plugin is loaded from the installed client, so its version is what
    drew the frames; the distribution is named too, because the import name
    and the distribution name differ (``carla_canvas`` / ``carla-canvas``).
    """
    from importlib.metadata import PackageNotFoundError, version  # noqa: PLC0415

    name = "carla-canvas"
    try:
        return {"name": name, "version": version(name)}
    except PackageNotFoundError:
        return None


def _metadata(what: str, read: Any, default: Any = None) -> Any:
    """``read()``, or *default* with a warning when it fails: the map record's
    description of the map must not cost the run its trajectory log."""
    try:
        return read()
    except Exception:  # noqa: BLE001 - best effort, like the whole log
        logger.warning(
            "Trajectory recording: could not read %s; the map record leaves it null",
            what,
            exc_info=True,
        )
        return default


def _polylines(markers: Any) -> list[dict[str, Any]]:
    return [
        {
            "points": [[_r(x), _r(y), _r(z)] for x, y, z in polyline.points],
            "color": [int(c) for c in polyline.color],
            "thickness": _r(polyline.thickness),
            "point_size": _r(polyline.point_size),
        }
        for polyline in markers.polylines
    ]


class TrajectoryRecorder:
    """Writes a run to *path*: the world's motion, one :meth:`record` call per
    tick, and what the run made of it.

    Args:
        path: The ``.jsonl`` file to write.
        map_source: Where the map came from (the run's ``map.directory``,
            else ``carla-pack:OWNER/REPO/PACK@VERSION`` for a map read from
            a content pack, ``map.pack``, else its ``map.source``), for
            the ``map`` record, which holds it with any credentials in it
            redacted (:func:`~.maps.source.redacted_url`).
        lanelet2_path: The Lanelet2 map the run read.
        opendrive_path: The OpenDRIVE the run read.
        projector_type: The projection the config overrode the Lanelet2
            map's with, if any.
    """

    @staticmethod
    def _state_value(value: float) -> float:
        """An actor state's value as the log keeps it: to the millimetre (and
        the thousandth of a degree, of a metre per second)."""
        return _r(value)

    def __init__(
        self,
        path: Path,
        map_source: Optional[str] = None,
        lanelet2_path: Optional[Path] = None,
        opendrive_path: Optional[Path] = None,
        projector_type: Optional[str] = None,
        *,
        fixed_delta_seconds: float = FIXED_DELTA_SECONDS,
    ) -> None:
        self.path = path
        # A log is shared and archived; a token in the source URL is not.
        self._map_source = None if map_source is None else redacted_url(map_source)
        self._lanelet2_path = lanelet2_path
        self._opendrive_path = opendrive_path
        self._projector_type = projector_type
        self._fixed_delta_seconds = fixed_delta_seconds
        self._out: IO[bytes] | None = None
        self._known: dict[int, Any] = {}  # actor id -> actor, or None if not recorded
        self._egos: dict[int, Any] = {}
        self._lights: list[Any] = []
        self._shown: dict[int, str] = {}
        #: The arrows each light was last written with (none until then).
        self._shown_arrows: dict[int, tuple[str, ...]] = {}
        # Each recorded vehicle's turn indicators as last written; None once
        # the world could not say (its light states are then left out).
        self._indicators: Optional[dict[int, str]] = {}
        # The recorded actors of the last tick, to tell the ones gone.
        self._present: set[int] = set()
        # The tick last recorded (written or not): what later records refer to.
        self._frame = 0
        self._t = 0.0
        self._markers: Any = None
        self._driver_control: Optional[ControlOutput] = None
        self._sample: Optional[DriverSample] = None
        self._route: Optional[EgoRoute] = None
        self._conditions: dict[tuple[str, int], bool] = {}
        self._actions: dict[tuple[str, int], str] = {}
        # The recorded walkers, and their velocities measured from where each
        # stood the tick before: CARLA's walker controller places its walker,
        # which then reports 0 (#924).
        self._walker_ids: set[int] = set()
        self._walkers = WalkerVelocities()
        # The props seen, by id: their record's fields but the pose; and the
        # pose the last ``prop`` record of each standing one holds.
        self._props: dict[int, dict[str, Any]] = {}
        self._prop_poses: dict[int, list[float]] = {}

    @property
    def active(self) -> bool:
        return self._out is not None

    def start(self, world: carla.World) -> None:
        """Open the file and write the world and its traffic lights."""
        self._walkers.clear()
        try:
            self._out = self._open()
            # The run's map, not a fresh get_map(): only its name is wanted,
            # and CARLA builds the whole road network for one.
            map_name = run_carla_map(world).name
            record: dict[str, Any] = {
                "type": "world",
                "schema_version": SCHEMA_VERSION,
                "map": map_name,
                # A uint64, which CARLA's Python hands over signed: one
                # past 2^63 would be written negative.
                "episode": world.id & 0xFFFF_FFFF_FFFF_FFFF,
            }
            if self._fixed_delta_seconds != FIXED_DELTA_SECONDS:
                record["fixed_delta_seconds"] = self._fixed_delta_seconds
            self._emit(record)
            self._emit_map(map_name)
            self._emit_sensors()
            for tl in world.get_actors().filter("traffic.traffic_light"):
                self._lights.append(tl)
                self._emit(_light_record(tl))
        except Exception:
            opened = self._out is not None
            self._fail("could not start")
            if opened:
                self._discard_unstarted()

    def _open(self) -> IO[bytes]:
        """The stream the records go to: the file at :attr:`path`.

        A subclass whose stream is not that file overrides
        :meth:`_discard_unstarted` too."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        return self.path.open("wb", buffering=0)

    def _discard_unstarted(self) -> None:
        """Remove what :meth:`_open` created for a log that never started.

        A log that never started is no run's log (the runner neither keeps
        nor converts it): the file :meth:`_open` opened goes too.  Opened for
        writing, it held nothing of an earlier run's.  Only a file the
        recorder created itself is removed: a subclass whose :meth:`_open`
        writes elsewhere (the live T4Scene's recorder, built on
        ``os.devnull``) overrides this, or a failing start would remove
        ``/dev/null`` (#2762)."""
        try:
            self.path.unlink(missing_ok=True)
        except OSError:
            logger.warning(
                "Trajectory recording: removing %s failed",
                self.path,
                exc_info=True,
            )

    def record(self, world: carla.World, elapsed: float) -> None:
        """Write the tick the world was just stepped to, at scenario time *elapsed*."""
        if self._out is None:
            return
        try:
            self._record(world, elapsed)
        except Exception:
            self._fail("stopped")

    def record_run(self, seed: int, scenario_hash: Optional[str]) -> None:
        """Write what the run was asked to run: its *seed*, and the digest of
        the concrete scenario (``None`` when nothing set it), by which
        ``scenario-wosac`` tells a scenario's rollouts."""
        self._guarded(
            "stopped",
            lambda: self._emit(
                {"type": "run", "seed": int(seed), "scenario_hash": scenario_hash}
            ),
        )

    def record_warmup(self, ticks: int, start_frame: int, end_frame: int) -> None:
        """Write where the warm-up ended: it took *ticks* world ticks from the
        CARLA recorder's start at *start_frame* (``-1``: no recording) to the
        scenario clock's at *end_frame*."""
        self._guarded(
            "stopped",
            lambda: self._emit(
                {
                    "type": "warmup",
                    "ticks": max(int(ticks), 0),
                    "start_frame": None if start_frame < 0 else int(start_frame),
                    "end_frame": int(end_frame),
                }
            ),
        )

    def record_markers(self, markers: Any) -> None:
        """Write the ego's debug markers on the tick last recorded, when they
        are not the ones written last (an entity hands out one object per
        plan; no markers at all are written once, as none), and the plan
        they draw when they carry one (:class:`PlanMarkers`)."""
        if self._out is None:
            return
        if markers is not None and not markers:
            markers = None
        if markers is self._markers:
            return
        self._markers = markers
        egos = list(self._egos)
        head = {
            "frame": self._frame,
            "t": _r(self._t),
            "actor": egos[0] if egos else None,
        }
        self._guarded(
            "stopped",
            lambda: self._emit(
                {
                    "type": "markers",
                    **head,
                    "polylines": [] if markers is None else _polylines(markers),
                }
            ),
        )
        if isinstance(markers, PlanMarkers):
            plan = markers.plan
            # orjson writes a number that is not finite (a diagnostic, the
            # inference time) as null, which the schema allows there.
            self._guarded(
                "stopped",
                lambda: self._emit(
                    {
                        "type": "plan",
                        **head,
                        "step": plan.step,
                        "planned_at_us": plan.planned_at_us,
                        "policy": plan.policy_name,
                        "inference_seconds": _r(plan.inference_seconds),
                        "turn_indicator": plan.turn_indicator,
                        "debug_scalars": {
                            key: _r(value) for key, value in plan.debug_scalars.items()
                        },
                        "points": [[_r(v) for v in point] for point in plan.points],
                    }
                ),
            )

    def record_driver_scene(self, ego: EgoVehicle) -> None:
        """Save only new observations, including the plan used across control ticks."""

        def write() -> None:
            samples = ego.driver_samples()
            # At startup also include the plan held across the first tick.
            for sample in samples if self._sample is None else samples[-1:]:
                if sample is not self._sample:
                    self._emit(sample.record())
                    self._sample = sample

        self._guarded("stopped", write)

    def record_control(self, control: Optional[ControlOutput]) -> None:
        """Write a new driver target once, while the world holds it between updates."""
        if self._out is None or not isinstance(control, ControlOutput):
            return
        if control is self._driver_control:
            return
        self._driver_control = control
        self._guarded(
            "stopped",
            lambda: self._emit(
                {
                    "type": "control",
                    "frame": self._frame,
                    "t": _r(self._t),
                    "actor": next(iter(self._egos), None),
                    **{
                        field.name: value
                        for field, value in control.to_proto().ListFields()
                    },
                }
            ),
        )

    def record_route(self, route: Optional[EgoRoute]) -> None:
        """Write the ego's route on the tick last recorded, when it is not the
        one written last: a route is written once, however many ticks it holds
        for; ``None`` after a route, as one with no lanelets (the ego has none
        from then on), and nothing before the first."""
        if self._out is None or route == self._route:
            return
        self._route = route
        egos = list(self._egos)
        self._guarded(
            "stopped",
            lambda: self._emit(
                {
                    "type": "route",
                    "frame": self._frame,
                    "t": _r(self._t),
                    "actor": egos[0] if egos else None,
                    "lanelet_ids": [] if route is None else list(route.lanelet_ids),
                    "points": []
                    if route is None
                    else [[_r(x), _r(y), _r(z)] for x, y, z in route.points],
                }
            ),
        )

    def record_condition(
        self, role: str, index: int, label: str, satisfied: bool
    ) -> None:
        """Write a pass/fail condition's state on the tick last recorded, when
        it was not checked before or has changed since."""
        if self._out is None:
            return
        key = (role, index)
        satisfied = bool(satisfied)
        if key in self._conditions and self._conditions[key] == satisfied:
            return
        self._conditions[key] = satisfied
        self._guarded(
            "stopped",
            lambda: self._emit(
                {
                    "type": "condition",
                    "frame": self._frame,
                    "t": _r(self._t),
                    "role": role,
                    "index": index,
                    "label": label,
                    "satisfied": bool(satisfied),
                }
            ),
        )

    def record_action(
        self, phase: str, index: int, label: str, action_type: str, state: str
    ) -> None:
        """Write an action's lifecycle state (an :class:`ActionState` value) on
        the tick last recorded, when it was not written before or has changed
        since."""
        if self._out is None:
            return
        key = (phase, index)
        if self._actions.get(key) == state:
            return
        self._actions[key] = state
        self._guarded(
            "stopped",
            lambda: self._emit(
                {
                    "type": "action",
                    "frame": self._frame,
                    "t": _r(self._t),
                    "phase": phase,
                    "index": index,
                    "label": label,
                    "action_type": action_type,
                    "state": state,
                }
            ),
        )

    def record_adversity(
        self, label: str, event: AdversityEvent, run_weight: Optional[float] = None
    ) -> None:
        """Write an adversity NADE sampled (:class:`AdversityEvent`) on the
        tick last recorded, from the action labelled *label*.

        Its ``weight`` is that action's; *run_weight*, the run's weight so
        far (``BaseScenario.importance_sampling_weight`` at the end of the
        tick: every action's sampling up to and including that tick), is
        written beside it as ``run_weight`` when given.  The run's final
        weight, to reweight a run with, is the ``importance_sampling_weight``
        metric (or the coverage file's ``outcome.weight``) (#2815).
        """
        if self._out is None:
            return
        record: dict[str, Any] = {
            "type": "adversity",
            "frame": self._frame,
            "t": _r(self._t),
            "label": label,
            # Every field of the event, so none can be left out.
            **dataclasses.asdict(event),
        }
        if run_weight is not None:
            # Unrounded, as the event's weight.
            record["run_weight"] = float(run_weight)
        self._guarded("stopped", lambda: self._emit(record))

    def record_waypoint_arrival(self, label: str, arrival: WaypointArrival) -> None:
        """Write a timed waypoint reached (:class:`WaypointArrival`) by the
        routing action labelled *label*, on the tick last recorded."""
        if self._out is None:
            return
        self._guarded(
            "stopped",
            lambda: self._emit(
                {
                    "type": "waypoint_arrival",
                    "frame": self._frame,
                    "t": _r(self._t),
                    "label": label,
                    "entity": arrival.entity,
                    "vertex": int(arrival.vertex),
                    "kind": arrival.kind,
                    "mode": arrival.mode,
                    "target_t": _r(arrival.target_t),
                    "actual_t": _r(arrival.actual_t),
                    "error_s": _r(arrival.error_s),
                }
            ),
        )

    def record_metric(
        self,
        frame: int,
        t: float,
        values: "dict[str, Optional[Union[float, bool, str]]]",
    ) -> None:
        """Write the metrics computed once the run was over for the tick of
        CARLA frame *frame* at *t* (:mod:`~autoware_carla_scenario.metric_batch`).

        A value is a number in the metric's unit, a boolean (a yes/no
        metric) or a string (a metric that names one of its states); one that
        reads nothing, or no finite number, is written as null.  Numbers are
        written as they are, not to the millimetre: an importance-sampling
        weight is far smaller."""
        if self._out is None:
            return
        written = {key: _metric_value(value) for key, value in values.items()}
        self._guarded(
            "stopped",
            lambda: self._emit(
                {"type": "metric", "frame": int(frame), "t": _r(t), "values": written}
            ),
        )

    def record_condition_at(
        self, frame: int, t: float, role: str, index: int, label: str, satisfied: bool
    ) -> None:
        """Write a condition's state on the tick of CARLA frame *frame* at
        *t*: a metric condition's, judged once the run was over, whether its
        metric was NG then."""
        if self._out is None:
            return
        self._guarded(
            "stopped",
            lambda: self._emit(
                {
                    "type": "condition",
                    "frame": int(frame),
                    "t": _r(t),
                    "role": role,
                    "index": index,
                    "label": label,
                    "satisfied": bool(satisfied),
                }
            ),
        )

    def record_collision(self, collision: Any) -> None:
        """Write a collision of a vehicle, the ego or another
        (:class:`~autoware_carla_scenario.collision_events.CollisionEvent`):
        its ``frame`` and ``t`` are one tick's, the frame of the contact's
        first event is ``start_frame`` (left out when unknown)."""
        if self._out is None:
            return

        def record() -> dict[str, Any]:
            out: dict[str, Any] = {
                "type": "collision",
                "frame": int(collision.frame),
                "t": _r(collision.t),
                "actors": [str(name) for name in collision.actors],
                "ids": [int(i) for i in collision.ids],
                "impulse": _r(collision.impulse),
                "ego": bool(collision.ego),
                "phase": str(collision.phase),
                "duration": None
                if collision.duration is None
                else _r(collision.duration),
            }
            start_frame = int(getattr(collision, "start_frame", -1))
            if start_frame >= 0:
                out["start_frame"] = start_frame
            return out

        self._guarded("stopped", lambda: self._emit(record()))

    def record_walker_fallen(self, fallen: Any) -> None:
        """Write a walker seen fallen over
        (:class:`~autoware_carla_scenario.collision_events.WalkerFallen`)."""
        if self._out is None:
            return
        self._guarded(
            "stopped",
            lambda: self._emit(
                {
                    "type": "walker_fallen",
                    "frame": int(fallen.frame),
                    "t": _r(fallen.t),
                    "id": int(fallen.id),
                    "role": str(fallen.role),
                    "drop": _r(fallen.drop),
                    "tilt": _r(fallen.tilt),
                }
            ),
        )

    def record_spawn(
        self, label: str, entity: str, actor_id: int, track: Optional[str] = None
    ) -> None:
        """Write that the ``SpawnAction`` labelled *label* brought *entity*
        (its actor *actor_id*, ``-1`` if unknown) into the scene, on the tick
        last recorded; *track* is the recorded track it replays, if any."""
        if self._out is None:
            return
        self._guarded(
            "stopped",
            lambda: self._emit(
                {
                    "type": "spawn",
                    "frame": self._frame,
                    "t": _r(self._t),
                    "label": label,
                    "entity": entity,
                    "id": None if actor_id < 0 else int(actor_id),
                    **({} if track is None else {"track": track}),
                }
            ),
        )

    def record_despawn(
        self, label: str, entity: str, actor_id: int, reason: str = "action"
    ) -> None:
        """Write that *label* removed *entity* (its actor *actor_id*, ``-1``
        if it had none), on the tick last recorded: a ``DespawnAction``
        (*reason* ``"action"``) or the run, a walker down (``"fallen"``)."""
        if self._out is None:
            return
        self._guarded(
            "stopped",
            lambda: self._emit(
                {
                    "type": "despawn",
                    "frame": self._frame,
                    "t": _r(self._t),
                    "label": label,
                    "entity": entity,
                    "id": None if actor_id < 0 else int(actor_id),
                    "reason": reason,
                }
            ),
        )

    def record_result(self, result: Any) -> None:
        """Write the run's verdict (a :class:`ScenarioResult`), last."""
        self._guarded(
            "stopped",
            lambda: self._emit(
                {
                    "type": "result",
                    "passed": bool(result.passed),
                    "verdict": str(result.verdict),
                    "message": str(result.message),
                    "elapsed_seconds": _r(result.elapsed_seconds),
                    "conditions": [
                        {
                            "label": status.label,
                            "role": status.role,
                            "condition_type": status.condition_type,
                            "satisfied": bool(status.satisfied),
                            "message": status.message,
                        }
                        for status in result.condition_statuses
                    ],
                }
            ),
        )

    def close(self) -> None:
        """Close the file; a failing close (full disk, ...) is logged, never raised."""
        out, self._out = self._out, None
        self._walkers.clear()
        if out is None:
            return
        try:
            out.close()
        except Exception:
            logger.warning(
                "Trajectory recording: closing %s failed", self.path, exc_info=True
            )

    def _guarded(self, what: str, write: Any) -> None:
        if self._out is None:
            return
        try:
            write()
        except Exception:
            self._fail(what)

    def _emit_map(self, map_name: str) -> None:
        """Write the map record.  What it describes the map with is read from
        files that may be missing or unreadable: a field that cannot be read
        is null, with a warning, and the log goes on."""
        offsets = _metadata("the map offsets", _map_offsets, (None, None))
        record = {
            "type": "map",
            "name": map_name.split("/")[-1],
            "source": self._map_source,
            "lanelet2": _metadata(
                "the Lanelet2 map's digest", lambda: _file_ref(self._lanelet2_path)
            ),
            "opendrive": _metadata(
                "the OpenDRIVE's digest", lambda: _file_ref(self._opendrive_path)
            ),
            "projector_info": _metadata(
                "map_projector_info.yaml",
                lambda: _projector_info(self._lanelet2_path),
            ),
            "projector_type": self._projector_type,
            "mgrs_offset": offsets[0],
            "z_offset": offsets[1],
        }
        try:
            self._emit(record)
        except orjson.JSONEncodeError:
            # A projector file holding what orjson cannot write: a mapping
            # with keys that are not strings (YAML's `1: x`), or a set (YAML's
            # `!!set`).  orjson writes a YAML date, as an ISO 8601 string.
            logger.warning(
                "Trajectory recording: map_projector_info.yaml of %s is not "
                "JSON; the map record leaves it out",
                self._lanelet2_path,
                exc_info=True,
            )
            record["projector_info"] = None
            self._emit(record)

    def _emit_sensors(self) -> None:
        """Write the sensors record: what drew this run's frames.

        What the run's cameras and LiDARs are is not what its config asked for
        but what :func:`~autoware_carla_scenario.canvas.use_canvas` applied,
        which is the environment typesafe_carla reads when it loads its sensor
        plugin.  Both variables have to be set for carla_canvas to be drawing
        anything: the configuration alone is a file nothing reads.

        The configuration is hashed as the map's files are, because a
        ``canvas.yaml`` names the renderer and the sensors it draws, and two
        runs that named the same path need not have named the same file.  As
        in the map record, a field that cannot be read is null, with a
        warning, and the log goes on.
        """
        config = os.environ.get(CANVAS_CONFIG_ENV) or None
        plugin = os.environ.get(CANVAS_PLUGIN_ENV) or None
        if config is None or plugin is None:
            self._emit(
                {
                    "type": "sensors",
                    "renderer": "carla",
                    "config": None,
                    "client": None,
                    "plugin": None,
                }
            )
            return
        self._emit(
            {
                "type": "sensors",
                "renderer": "carla_canvas",
                "config": _metadata(
                    "the canvas configuration's digest",
                    lambda: _file_ref(Path(config)),
                ),
                "client": _metadata("carla_canvas's version", _canvas_client),
                "plugin": plugin,
            }
        )

    def _emit(self, record: dict[str, Any]) -> None:
        assert self._out is not None
        self._out.write(orjson.dumps(record, option=orjson.OPT_APPEND_NEWLINE))

    def _fail(self, what: str) -> None:
        logger.warning("Trajectory recording %s (%s)", what, self.path, exc_info=True)
        self.close()

    def _record(self, world: carla.World, elapsed: float) -> None:
        snapshot = world.get_snapshot()
        self._frame, self._t = int(snapshot.frame), elapsed
        new = [s.id for s in snapshot if s.id not in self._known]
        if new:
            for actor in world.get_actors(new):
                if not actor.type_id.startswith(RECORDED_KINDS):
                    self._known[actor.id] = None
                    if actor.type_id.startswith(PROP_KIND):
                        self._props[int(actor.id)] = _prop_fields(actor)
                    continue
                role = actor.attributes.get("role_name", "")
                box = actor.bounding_box
                self._known[actor.id] = actor
                if is_walker(actor):
                    self._walker_ids.add(int(actor.id))
                if role.lower() in EGO_ROLES:
                    self._egos[actor.id] = actor
                self._emit(
                    {
                        "type": "actor",
                        "id": actor.id,
                        "type_id": actor.type_id,
                        "role": role,
                        "extent": [
                            _r(box.extent.x),
                            _r(box.extent.y),
                            _r(box.extent.z),
                        ],
                        "center": [
                            _r(box.location.x),
                            _r(box.location.y),
                            _r(box.location.z),
                        ],
                    }
                )
                if role.lower() in EGO_ROLES:
                    offset = _rear_axle(actor)
                    if offset is not None:
                        self._emit(
                            {"type": "rear_axle", "id": actor.id, "offset": _r(offset)}
                        )
            for actor_id in new:  # gone before it could be looked up
                self._known.setdefault(actor_id, None)

        rows = []
        angular: dict[str, list[float]] = {}
        accelerations: dict[str, list[float]] = {}
        kept = self._state_value
        # The simulated time, to measure the walkers' velocities by.
        simulated = float(snapshot.timestamp.elapsed_seconds)
        for s in snapshot:
            if self._known.get(s.id) is None:
                continue
            tf = s.get_transform()
            loc, rot = tf.location, tf.rotation
            if s.id in self._walker_ids:
                # The snapshot answers what walker() reads of an actor (its
                # id and velocity), its location given.
                v = self._walkers.walker(cast("carla.Actor", s), simulated, loc)
            else:
                v = s.get_velocity()
            if s.id in self._egos:
                # The snapshot carries it: no request to the server.
                w = s.get_angular_velocity()
                angular[str(s.id)] = [kept(w.x), kept(w.y), kept(w.z)]
                acc = s.get_acceleration()
                accelerations[str(s.id)] = [kept(acc.x), kept(acc.y), kept(acc.z)]
            rows.append(
                [
                    s.id,
                    kept(loc.x),
                    kept(loc.y),
                    kept(loc.z),
                    kept(rot.roll),
                    kept(rot.pitch),
                    kept(rot.yaw),
                    kept(v.x),
                    kept(v.y),
                    kept(v.z),
                ]
            )
        present = {int(row[0]) for row in rows}
        for actor_id in sorted(self._present - present):
            self._emit(
                {
                    "type": "actor_gone",
                    "id": actor_id,
                    "frame": self._frame,
                    "t": _r(elapsed),
                }
            )
        self._present = present
        self._record_props(snapshot, elapsed)
        if not rows:
            return
        for actor_id in [i for i in self._egos if i not in present]:
            del self._egos[actor_id]  # destroyed: get_control() would return garbage
        control = {}
        for actor_id, actor in self._egos.items():
            try:
                c = actor.get_control()
            except RuntimeError:
                continue
            control[str(actor_id)] = [_r(c.throttle), _r(c.steer), _r(c.brake), c.gear]
        changed = {}
        changed_arrows: dict[str, list[str]] = {}
        for tl in self._lights:
            try:
                state = _light_state(tl)
                arrows = green_arrows(tl, tl.state)
            except RuntimeError:
                continue
            if self._shown.get(tl.id) != state:
                self._shown[tl.id] = changed[str(tl.id)] = state
            if self._shown_arrows.get(tl.id, ()) != arrows:
                self._shown_arrows[tl.id] = arrows
                changed_arrows[str(tl.id)] = list(arrows)
        record: dict[str, Any] = {
            "type": "tick",
            "frame": snapshot.frame,
            "t": _r(elapsed),
            "actors": rows,
            "control": control,
        }
        if angular:
            record["angular_velocity"] = angular
        if accelerations:
            record["acceleration"] = accelerations
        if changed:
            record["lights"] = changed
        if changed_arrows:
            record["light_arrows"] = changed_arrows
        self._emit(record)
        self._record_turn_indicators(world, present, elapsed)

    def _record_props(self, snapshot: Any, elapsed: float) -> None:
        """Write a ``prop`` record for each prop on its first tick and on each
        it has moved on, and a ``prop_gone`` for each that has gone."""
        present: set[int] = set()
        if self._props:
            kept = self._state_value
            for s in snapshot:
                prop_id = int(s.id)
                fields = self._props.get(prop_id)
                if fields is None:
                    continue
                present.add(prop_id)
                tf = s.get_transform()
                loc, rot = tf.location, tf.rotation
                pose = [
                    kept(loc.x),
                    kept(loc.y),
                    kept(loc.z),
                    kept(rot.roll),
                    kept(rot.pitch),
                    kept(rot.yaw),
                ]
                last = self._prop_poses.get(prop_id)
                if last is not None and not _moved(last, pose):
                    continue
                self._prop_poses[prop_id] = pose
                self._emit(
                    {
                        "type": "prop",
                        "frame": self._frame,
                        "t": _r(elapsed),
                        **fields,
                        "pose": pose,
                    }
                )
        for actor_id in sorted(self._prop_poses.keys() - present):
            del self._prop_poses[actor_id]
            # An id CARLA may hand a later actor: looked up afresh then.
            del self._props[actor_id]
            self._known.pop(actor_id, None)
            self._emit(
                {
                    "type": "prop_gone",
                    "id": actor_id,
                    "frame": self._frame,
                    "t": _r(elapsed),
                }
            )

    def _record_turn_indicators(
        self, world: carla.World, present: set[int], elapsed: float
    ) -> None:
        """Write the turn indicators of the recorded vehicles that changed
        since the last tick, from every vehicle's light state at once."""
        if self._indicators is None:
            return
        try:
            light_states = world.get_vehicles_light_states()
        except Exception:  # noqa: BLE001 - the log goes on without them
            logger.debug(
                "No vehicle light states; turn indicators left out", exc_info=True
            )
            self._indicators = None
            return
        changed: dict[str, str] = {}
        for actor_id, light_state in light_states.items():
            if actor_id not in present:
                continue
            state = turn_indicator_state(int(light_state)).name.lower()
            if self._indicators.get(actor_id) != state:
                self._indicators[actor_id] = changed[str(actor_id)] = state
        if changed:
            self._emit(
                {
                    "type": "turn_indicators",
                    "frame": self._frame,
                    "t": _r(elapsed),
                    "states": dict(
                        sorted(changed.items(), key=lambda item: int(item[0]))
                    ),
                }
            )


__all__ = [
    "DRAFT7_SCHEMA_PATH",
    "EGO_ROLES",
    "PROP_KIND",
    "PROP_MOVED_M",
    "PROP_TURNED_DEG",
    "RECORDED_KINDS",
    "SCHEMA_PATH",
    "SCHEMA_VERSION",
    "TrajectoryRecorder",
    "map_frame_offset",
]
