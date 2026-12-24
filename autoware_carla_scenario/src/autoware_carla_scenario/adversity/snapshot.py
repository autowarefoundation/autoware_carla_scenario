"""Read the agents and the signals of a CARLA world for a :class:`.observation.Scene`.

The only CARLA-facing part of the observation layer: an actor becomes an
:class:`.observation.AgentSnapshot` in the Lanelet2 map frame (the y axis
and the yaw flipped, the map's offsets added, its box's height kept), a
traffic light's state a :class:`.observation.SignalState` by the Lanelet2
regulatory element that names it.  Requires :class:`~..coordinate.map_manager.MapManager`.

A walker's speed is measured from where it stood when last read
(:class:`~..kinematics.walker_motion.WalkerVelocities`): one walked by
CARLA's controller (``controller.ai.walker``) is placed, not driven, and
reports a velocity of 0 while it walks (#923).  Read first, or last read
more than a tick ago -- no scene was built in between, as through NADE's
cooldown -- there is no tick's move to measure: the walker is measured
afresh from where it stands, and its speed is not known yet
(:attr:`~.observation.AgentSnapshot.speed_known`) unless CARLA reports it
moving, as :meth:`~..kinematics.walker_motion.WalkerVelocities.velocity`
reads it (#4128); so too one teleported (moved faster than
:data:`~..kinematics.walker_motion.TELEPORT_MPS`).  The next tick's scene
measures it: NADE, which builds a scene every tick once its cooldown is
over, asks its pedestrian triggers again then, and an adversarial action
given its own condition, whose scene is built only on the tick that
condition fires, asks its trigger once more on the next tick
(:class:`~..actions.adversarial.AdversarialAction`).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Optional

from ..coordinate.map_manager import MapManager
from ..coordinate.poses import CarlaWorldPose
from ..coordinate.traffic_light import find_traffic_lights_for_lanelet2_id
from ..coordinate.transform import _carla_to_lanelet2_frame
from ..entity_role import _role_name_in
from ..kinematics.vector import Vector3
from ..kinematics.walker_motion import WalkerVelocities, is_walker, simulated_seconds
from ..route.active import map_features
from ..utils.clearance import HIDDEN_BELOW_M
from ..utils.traffic_light import traffic_light_state_name
from .geometry import AgentFootprint
from .observation import AgentSnapshot, Scene, SignalState

if TYPE_CHECKING:
    import typesafe_carla.carla as carla
    from lanelet2.core import LaneletMap

__all__ = ["SignalReader", "scene_at", "snapshot_actor", "snapshot_world"]

_STATES = {
    "Red": SignalState.RED,
    "Yellow": SignalState.YELLOW,
    "Green": SignalState.GREEN,
}


def _speed_limit(actor: carla.Actor) -> Optional[float]:
    """The simulator's speed limit for a vehicle (km/h), as the ODD's
    ``speed_limit_kph`` falls back to it; None where it reports none."""
    # The speed limit is a vehicle's: a plain carla.Actor does not have it.
    vehicle = actor.as_vehicle() if hasattr(actor, "as_vehicle") else actor
    limit = float(vehicle.get_speed_limit() or 0.0)
    if limit > 0.0:
        return limit
    return None


def snapshot_actor(actor: carla.Actor, name: str) -> AgentSnapshot:
    """*actor*'s state now, as *name*, in the Lanelet2 map frame.

    The position is the centre of its bounding box, which a vehicle's origin
    is often behind; the offset is kept (``box_ahead``, ``box_left``) so a
    path planned for the centre can put the origin back on it (#889).  The
    speed is the horizontal one; the acceleration is along its heading; a
    vehicle's speed limit is CARLA's for it.  A ``vehicle.*`` blueprint is a
    vehicle, anything else (a ``walker.*``) is approximated by one circle.

    A walker's velocity is measured from where it stood when last read, on
    its world's clock (:func:`_velocity`); with no world to ask, it is what
    CARLA reports.  The world is only asked the time: ``get_world()`` makes
    a new wrapper on every call, which is no other world (unlike the one
    :func:`snapshot_world` is handed), so the walkers measured are kept.
    """
    transform = actor.get_transform()
    elapsed: Optional[float] = None
    if is_walker(actor):
        try:
            elapsed = simulated_seconds(actor.get_world())
        except (AttributeError, RuntimeError):
            elapsed = None  # no world to ask (a test double)
    velocity, known = _velocity(actor, elapsed, transform.location)
    return _snapshot(actor, transform, name, velocity, known)


#: The walkers' velocities, measured from where they stood when last read;
#: cleared when the world changes, and when the last read was more than a
#: tick ago (:func:`_walker_clock`).
_WALKERS = WalkerVelocities()


class _Walked:
    """The world :data:`_WALKERS` measures walkers in, and the frame
    :func:`snapshot_world` last read them on (``None`` where the world does
    not say)."""

    world: Optional[carla.World] = None
    frame: Optional[int] = None


_WALKED = _Walked()


def _clock_of(world: carla.World) -> tuple[Optional[float], Optional[int]]:
    """*world*'s simulated time (s) and frame, from one snapshot; each
    ``None`` where it does not say (a test double)."""
    try:
        taken = world.get_snapshot()
    except Exception:
        return None, None
    elapsed: Optional[float] = None
    frame: Optional[int] = None
    try:
        elapsed = float(taken.timestamp.elapsed_seconds)
    except Exception:
        elapsed = None
    try:
        frame = int(taken.frame)
    except Exception:
        frame = None
    return elapsed, frame


def _walker_clock(world: carla.World) -> Optional[float]:
    """*world*'s simulated time (s), the clock walkers are measured on, or
    ``None`` where it does not say.

    A world other than the last one asked about forgets every walker
    measured on that one.  So does a frame neither the last one read nor
    the next (#4128): a walker's move since a read more than a tick ago --
    no scene built in between, as through NADE's cooldown -- is its average
    over the gap, not its speed now, so it is measured afresh, as
    ``SetSpeedAction`` measures a walker afresh on each run (#2831)."""
    held = _WALKED.world
    if held is None or held is not world:
        _WALKED.world = world
        _WALKED.frame = None
        _WALKERS.clear()
    elapsed, frame = _clock_of(world)
    last = _WALKED.frame
    if frame is not None and last is not None and frame not in (last, last + 1):
        _WALKERS.clear()
    _WALKED.frame = frame
    return elapsed


def _velocity(
    actor: carla.Actor, elapsed: Optional[float], location: carla.Location
) -> tuple[Vector3, bool]:
    """*actor*'s velocity, and whether it is known: a walker's measured from
    where it stood when last read to *location*, *elapsed* the time now
    (:meth:`~..kinematics.walker_motion.WalkerVelocities.velocity`) -- not
    known yet, and 0, with nothing to measure from while CARLA reports it
    standing -- any other actor's what CARLA reports."""
    if is_walker(actor):
        read = _WALKERS.velocity(actor, elapsed, location)
        if read is None:
            return Vector3(0.0, 0.0, 0.0), False
        measured: Vector3 = read
        return measured, True
    return Vector3.from_carla_vector3d(actor.get_velocity()), True


def _snapshot(
    actor: carla.Actor,
    transform: carla.Transform,
    name: str,
    velocity: Vector3,
    speed_known: bool = True,
) -> AgentSnapshot:
    """:func:`snapshot_actor`, with *actor*'s transform and velocity already
    read, and whether its speed is known.

    The acceleration is what CARLA reports, a walker's too: a walker's
    measured one would be the difference of two speeds each measured from a
    tick's move, and so its noise divided by the tick twice.
    """
    pose = CarlaWorldPose.from_carla_transform(transform)
    x, y, yaw = _carla_to_lanelet2_frame(pose)
    box = actor.bounding_box
    # The box's centre in the map's elevation, pitch and roll ignored, as
    # utils.clearance's spans: which deck it is on (#1596).
    z = pose.z + MapManager.get_instance().z_offset + float(box.location.z)
    # The box's offset from the origin, in the actor's own axes: CARLA's y is
    # to the right, the map frame's to the left.
    ahead = float(box.location.x)
    left = -float(box.location.y)
    acceleration = actor.get_acceleration()
    forward = transform.get_forward_vector()
    # The dot product of two CARLA-frame vectors is the same in any frame.
    along = (
        float(acceleration.x) * float(forward.x)
        + float(acceleration.y) * float(forward.y)
        + float(acceleration.z) * float(forward.z)
    )
    is_vehicle = str(actor.type_id).startswith("vehicle.")
    return AgentSnapshot(
        name,
        x + ahead * math.cos(yaw) - left * math.sin(yaw),
        y + ahead * math.sin(yaw) + left * math.cos(yaw),
        yaw,
        math.hypot(velocity.x, velocity.y),
        along,
        AgentFootprint(
            2.0 * float(box.extent.x), 2.0 * float(box.extent.y), is_vehicle
        ),
        _speed_limit(actor) if is_vehicle else None,
        ahead,
        left,
        z,
        2.0 * float(box.extent.z),
        speed_known,
    )


class SignalReader:
    """The states of the traffic lights a map names, read off a CARLA world.

    Which CARLA lights answer for each Lanelet2 traffic-light element is
    resolved once, when the reader is made (the lights do not move); each
    :meth:`read` then only asks them their state.  An element no light
    answers for is left out (it reads as UNKNOWN in a scene); one several
    lights answer for takes the first.

    Args:
        world: The CARLA world.
        regulatory_ids: The elements to read, e.g.
            :meth:`~..route.geometry.MapFeatures.traffic_light_ids`.
    """

    _lights: dict[int, carla.Actor]

    def __init__(self, world: carla.World, regulatory_ids: list[int]) -> None:
        self._lights = {}
        for regulatory_id in regulatory_ids:
            lights = find_traffic_lights_for_lanelet2_id(world, regulatory_id)
            if lights:
                self._lights[regulatory_id] = lights[0]

    def read(self) -> dict[int, SignalState]:
        """The state of each light now, by its element's id."""
        states: dict[int, SignalState] = {}
        for regulatory_id, light in self._lights.items():
            name = traffic_light_state_name(light.get_state())
            states[regulatory_id] = _STATES.get(name, SignalState.UNKNOWN)
        return states


def snapshot_world(world: carla.World) -> list[AgentSnapshot]:
    """Every vehicle and walker of *world*, each named by its ``role_name``
    (or, with none, its actor id).

    One parked under the map (``z`` below ``HIDDEN_BELOW_M``), as an entity
    is until its spawn, is left out: it is not in the scene (#853).  A walker's speed is
    measured from where it stood when last read (:func:`snapshot_actor`);
    one parked is forgotten, so where it is brought in is not read as a
    walk from where it was before.  One read more than a tick ago is
    measured afresh, its speed not known yet (:func:`_walker_clock`)."""
    agents: list[AgentSnapshot] = []
    elapsed = _walker_clock(world)
    for pattern in ("vehicle.*", "walker.*"):
        for actor in world.get_actors().filter(pattern):
            # One RPC for the transform, shared with the snapshot itself.
            transform = actor.get_transform()
            location = transform.location
            if float(location.z) < HIDDEN_BELOW_M:
                if is_walker(actor):
                    _WALKERS.forget(int(actor.id))
                continue
            # Read once an actor for the world's episode (#2336).
            role = _role_name_in(world, actor)
            name = str(actor.id) if role is None else str(role)
            velocity, known = _velocity(actor, elapsed, location)
            agents.append(_snapshot(actor, transform, name, velocity, known))
    return agents


class _Shared:
    """What every ``scene_at`` caller shares: the signal reader for one map,
    and the scene of one frame of one world.

    The world is held too: a world freed and another made may get the same
    ``id()``, and its first frames would be read off the old one's scene."""

    lanelet_map: Optional[LaneletMap] = None
    signals: Optional[SignalReader] = None
    world: Optional[carla.World] = None
    frame: int = -1
    scene: Optional[Scene] = None


_SHARED = _Shared()


def scene_at(world: carla.World) -> Scene:
    """The :class:`~.observation.Scene` of *world*'s current frame.

    Built once a frame and shared by everything that asks on that frame --
    each adversarial action's condition, NADE -- so the world is read and
    its agents located on the map once a tick, however many ask.  The map's
    :class:`~..route.geometry.MapFeatures` (and its per-lanelet caches;
    :func:`~..route.active.map_features`) and the traffic lights'
    :class:`SignalReader` are made once per map.
    """
    manager = MapManager.get_instance()
    if _SHARED.lanelet_map is not manager.lanelet_map:
        _SHARED.lanelet_map = manager.lanelet_map
        _SHARED.signals = None
        _SHARED.scene = None
    held = _SHARED.world
    if held is None or held is not world:
        _SHARED.world = world
        _SHARED.signals = None
        _SHARED.scene = None
    frame = int(world.get_snapshot().frame)
    cached = _SHARED.scene
    if cached is not None and frame == _SHARED.frame:
        return cached
    features = map_features()
    reader = _SHARED.signals
    if reader is None:
        reader = SignalReader(world, features.traffic_light_ids())
        _SHARED.signals = reader
    scene = Scene(features, snapshot_world(world), reader.read())
    _SHARED.frame = frame
    _SHARED.scene = scene
    return scene
