"""Log the road users' collisions, the ego's among them, and walkers that fall.

The ego's collisions fail a run when the scenario says so
(:class:`~autoware_carla_scenario.conditions.CollisionCondition`);
everyone else's go unremarked, though a scenario whose NPCs crash into each
other, or knock a pedestrian over, is not the scenario that was written.
:class:`CollisionEventMonitor` makes them visible without judging them: each is
logged as a warning and written to the trajectory log (``collision`` and
``walker_fallen`` records).  The ego's are written too, whatever conditions
the scenario has, so every run's log says when the ego touched whom.
Nothing is put right: a crashed vehicle is left where it is, and a fallen
walker is taken out of the world once it has lain
``despawn_fallen_after_s`` seconds (:data:`FALLEN_DESPAWN_S` by default), or
left where it is when that is ``None``.

**Collisions** are heard the way the ego's condition hears its own: a
``sensor.other.collision`` on each vehicle, the ego included, attached as
the vehicle is first seen (the world's actors are listed once a second, not
every tick).  A vehicle's sensor hears it hit another vehicle or a walker;
walker-to-walker contact and contact with props or map geometry are not
recorded.  The ego's own sensor is what hears it hit a walker, which has no
sensor of its own.  The two vehicles of one crash each report it, and a
contact keeps reporting while it lasts: one pair's contact is recorded when
it begins and again when it ends -- once no event has come from the pair for
:data:`REPEAT_S` seconds, or when the run ends with it still going
(:meth:`CollisionEventMonitor.finish`) -- with how long it lasted.  Each
record's ``frame`` and ``t`` are one tick's: the tick that took the contact
up (its start) or saw it end; the frame CARLA heard the contact's first event
on is ``start_frame``.

**A fallen walker** is told from one world snapshot every few ticks: a walker
tipped over more than :data:`FALLEN_TILT_DEG`, or more than a quarter of its
height (and at least 0.2 m) below the lowest it stood over the last
:data:`_STANDING_LOOKS` looks -- one every :data:`FALL_CHECK_EVERY_TICKS`
ticks, about the last second -- while barely moving sideways (a ragdoll goes down; a walker going downhill or
teleported does not look like that, nor one pushed off its feet a moment that
lands where it stood).  It is
recorded once per walker.  A look whose pose is not finite (a NaN location
or angle) is no reading, as one where the walker is missing from the
snapshot: it is skipped, with a warning the first time for that walker.
"""

from __future__ import annotations

import logging
import math
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional, cast

from .constants import EGO_ROLE_NAME
from .entity_role import canonical_role_name
from .utils.clearance import HIDDEN_BELOW_M

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

    from .traffic.base import TrafficBackend

logger = logging.getLogger(__name__)

__all__ = [
    "FALLEN_TILT_DEG",
    "release_actor",
    "CollisionEvent",
    "CollisionEventMonitor",
    "REPEAT_S",
    "WalkerFallen",
]

#: How often (ticks) the world's actors are listed for new vehicles to hear.
SCAN_EVERY_TICKS = 20
#: How often (ticks) the walkers are looked at for a fall.
FALL_CHECK_EVERY_TICKS = 5
#: How long (s) without an event from a pair ends its contact.
REPEAT_S = 1.0
#: How long (s) a walker lies fallen before it is despawned (``None``: never).
FALLEN_DESPAWN_S: Optional[float] = 5.0
#: A walker tilted further than this (deg) has fallen.
FALLEN_TILT_DEG = 50.0
#: Looks a walker has to have been in the world for before a drop counts:
#: one that has just appeared settles onto the ground first.
_SETTLE_LOOKS = 8
#: Sideways (m) between two looks beyond which a drop is a teleport.
_TELEPORT_M = 2.0
#: Looks back a walker's standing height is the lowest of: a walker bumped
#: into the air comes down to where it stood, which is no fall.
_STANDING_LOOKS = 4


@dataclass(frozen=True)
class CollisionEvent:
    """A collision of a vehicle, the ego or another, as the log records it.

    Attributes:
        frame: The world frame of the tick the record is of: the tick that
            took the contact up at its start, the tick that saw it end at
            its end (the run's last tick, for a contact the run ended in).
        t: That tick's scenario time (s).
        actors: The ``role_name`` of each side (its type id when it has none).
        ids: The two actors' ids.
        impulse: The normal impulse's magnitude (N·s); at the end of a
            contact, the strongest during it.
        ego: Whether one side is the ego (whose own condition, if the
            scenario has one, fails the run).
        phase: ``"start"`` when the contact began, ``"end"`` when it ended.
        duration: How long (s) the contact lasted, at its end; ``None`` at
            its start.
        start_frame: The world frame of the contact's first collision event,
            as its sensor heard it (at or before the start record's
            ``frame``); ``-1`` when unknown.
    """

    frame: int
    t: float
    actors: list[str]
    ids: list[int]
    impulse: float
    ego: bool
    phase: str = "start"
    duration: Optional[float] = None
    start_frame: int = -1


class _Contact:
    """A contact between two actors under way: since when, and how hard.

    ``frame`` is the frame of its first collision event; ``start`` and
    ``last`` are the scenario times of the ticks that took up its first and
    latest events."""

    frame: int
    start: float
    last: float
    names: list[str]
    ids: list[int]
    impulse: float

    def __init__(
        self, frame: int, start: float, names: list[str], ids: list[int], impulse: float
    ) -> None:
        self.frame = frame
        self.start = start
        self.last = start
        self.names = names
        self.ids = ids
        self.impulse = impulse

    def record(
        self,
        frame: int,
        t: float,
        phase: str,
        duration: Optional[float],
        ego_role: str,
    ) -> CollisionEvent:
        return CollisionEvent(
            frame=frame,
            t=t,
            actors=self.names,
            ids=self.ids,
            impulse=self.impulse,
            ego=ego_role in self.names,
            phase=phase,
            duration=duration,
            start_frame=self.frame,
        )


@dataclass(frozen=True)
class WalkerFallen:
    """A walker that fell over, as the log records it.

    Attributes:
        frame: The world frame it was seen down on.
        t: Scenario time (s).
        id: The walker's actor id.
        role: Its ``role_name`` (its type id when it has none).
        drop: How far (m) it dropped below the lowest it stood over the
            last :data:`_STANDING_LOOKS` looks.
        tilt: How far (deg) it is tipped over.
    """

    frame: int
    t: float
    id: int
    role: str
    drop: float
    tilt: float


class _Sensed:
    """A vehicle heard: its sensor, and what to call it."""

    sensor: "carla.Actor"
    name: str

    def __init__(self, sensor: "carla.Actor", name: str) -> None:
        self.sensor = sensor
        self.name = name


def release_actor(actor_id: int) -> None:
    """Stop the run's monitor listening to *actor_id*, about to be destroyed
    (:class:`~autoware_carla_scenario.actions.despawn.DespawnAction`)."""
    if _ACTIVE is not None:
        _ACTIVE.release(actor_id)


class CollisionEventMonitor:
    """Hears the collisions of every vehicle, the ego's too; sees walkers fall.

    Call :meth:`tick` once per world tick, :meth:`finish` once the ticks
    are over, and :meth:`close` before the world goes, as the runner does for
    the conditions' sensors: a sensor is only stopped through the handle that
    started it listening.
    """

    _ego_role: str
    _ticks: int
    _frame: int
    _sensed: dict[int, _Sensed]
    _names: dict[int, str]
    _lock: threading.Lock
    _heard: list[tuple[int, int, int, str, float]]
    _contacts: dict[tuple[int, int], _Contact]
    _down: dict[int, float]
    _despawn_fallen_after: Optional[float]
    _walkers: dict[int, tuple[float, float, float, float]]
    _heights: dict[int, list[float]]
    _settled: dict[int, int]
    _gone: set[int]
    _fallen: set[int]
    _unreadable: set[int]
    _broken: bool
    _finished: bool
    _backend: Optional["TrafficBackend"]

    def __init__(
        self,
        ego_role: Optional[str] = None,
        despawn_fallen_after_s: Optional[float] = FALLEN_DESPAWN_S,
        traffic_backend: Optional["TrafficBackend"] = None,
    ) -> None:
        # As _name_of() names the actors: an ego spawned as ``ego`` or
        # ``hero`` (CARLA's native Autoware interface) is ``"Ego"``.
        self._ego_role = canonical_role_name(
            str(EGO_ROLE_NAME) if ego_role is None else ego_role
        )
        self._ticks = 0
        #: The world frame of the latest tick, which its records are of.
        self._frame = 0
        self._sensed: dict[int, _Sensed] = {}
        self._names: dict[int, str] = {}
        self._lock = threading.Lock()
        self._heard: list[tuple[int, int, int, str, float]] = []
        self._contacts: dict[tuple[int, int], _Contact] = {}
        #: When each walker seen fallen went down, until it is despawned.
        self._down: dict[int, float] = {}
        self._despawn_fallen_after = despawn_fallen_after_s
        self._walkers: dict[int, tuple[float, float, float, float]] = {}
        #: Each walker's height (m) at its last looks, the latest last.
        self._heights: dict[int, list[float]] = {}
        #: How many looks in a row each walker has been in the world for.
        self._settled: dict[int, int] = {}
        #: Actors released before they are destroyed: not heard again.
        self._gone: set[int] = set()
        self._fallen: set[int] = set()
        #: The walkers an unreadable (non-finite) pose was warned of, once.
        self._unreadable: set[int] = set()
        self._broken = False
        #: Whether :meth:`finish` has closed the contacts.
        self._finished = False
        #: The run's traffic backend, which a fallen walker no entity stands
        #: for (a SUMO pedestrian's mirror) is taken back from.
        self._backend = traffic_backend
        global _ACTIVE
        _ACTIVE = self

    # ------------------------------------------------------------------

    def prepare(self, world: "carla.World") -> None:
        """Attach the sensors of the vehicles in the world now, before the
        first :meth:`tick`: the runner calls it just before the vehicles are
        released, so a contact on the ticks before the tick loop's first
        check is heard, and logged on the first :meth:`tick` (#3122).
        Without it, the first :meth:`tick` attaches them."""
        if self._broken:
            return
        try:
            self._scan(world)
        except Exception:  # noqa: BLE001 - a log aid never fails the run
            logger.warning(
                "NPC collision logging stopped after an error", exc_info=True
            )
            self._broken = True

    def tick(
        self, world: "carla.World", elapsed: float
    ) -> tuple[list[CollisionEvent], list[WalkerFallen], list[tuple[str, int]]]:
        """What happened since the last tick: contacts begun and ended, falls,
        and the fallen walkers despawned (role, actor id), logged."""
        if self._broken:
            return [], [], []
        try:
            return self._tick(world, elapsed)
        except Exception:  # noqa: BLE001 - a log aid never fails the run
            logger.warning(
                "NPC collision logging stopped after an error", exc_info=True
            )
            self._broken = True
            return [], [], []

    def finish(self, elapsed: float, frame: int = -1) -> list[CollisionEvent]:
        """The run is over at *elapsed*, the last tick's time, on *frame*, its
        world frame: the records of the contacts it ends, all of that tick.

        *frame* is the frame *elapsed* belongs to, which may be past the last
        :meth:`tick`'s (a run that failed between the world's tick and the
        monitor's); ``-1`` takes the last :meth:`tick`'s.

        The events heard since the last tick are taken up first, as
        :meth:`tick` would; then each contact still under way is ended, as one
        is that goes quiet for :data:`REPEAT_S`, with how long it had lasted
        and its strongest impulse.  Only the first call does anything.
        """
        if self._broken or self._finished:
            return []
        self._finished = True
        if frame >= 0:
            self._frame = frame
        try:
            out = self._collisions(elapsed)
            for contact in self._contacts.values():
                out.append(
                    contact.record(
                        self._frame,
                        elapsed,
                        "end",
                        contact.last - contact.start,
                        self._ego_role,
                    )
                )
            self._contacts.clear()
            return out
        except Exception:  # noqa: BLE001 - a log aid never fails the run
            logger.warning(
                "NPC collision logging stopped after an error", exc_info=True
            )
            self._broken = True
            return []

    def release(self, actor_id: int) -> None:
        """Stop hearing *actor_id* and forget it: it is leaving the world."""
        sensed = self._sensed.pop(actor_id, None)
        if sensed is not None:
            _release(sensed.sensor)
        self._walkers.pop(actor_id, None)
        self._heights.pop(actor_id, None)
        self._settled.pop(actor_id, None)
        # Not despawned again as a fall: an actor that comes back under its
        # role is another one.
        self._down.pop(actor_id, None)
        self._fallen.discard(actor_id)
        self._gone.add(actor_id)

    def close(self) -> None:
        """Stop and destroy every sensor this attached, through its own handle."""
        global _ACTIVE
        for sensed in self._sensed.values():
            _release(sensed.sensor)
        self._sensed.clear()
        if _ACTIVE is self:
            _ACTIVE = None

    # ------------------------------------------------------------------

    def _tick(
        self, world: "carla.World", elapsed: float
    ) -> tuple[list[CollisionEvent], list[WalkerFallen], list[tuple[str, int]]]:
        # The frame this tick's records are of, read as the trajectory
        # recorder reads its tick's.
        self._frame = int(world.get_snapshot().frame)
        if self._ticks % SCAN_EVERY_TICKS == 0:
            self._scan(world)
        fallen: list[WalkerFallen] = []
        if self._ticks % FALL_CHECK_EVERY_TICKS == 0 and len(self._walkers) > 0:
            fallen = self._look_for_falls(world, elapsed)
            for fall in fallen:
                self._down[fall.id] = elapsed
        self._ticks += 1
        return self._collisions(elapsed), fallen, self._despawn_fallen(world, elapsed)

    def _despawn_fallen(
        self, world: "carla.World", elapsed: float
    ) -> list[tuple[str, int]]:
        """Despawn the walkers down :data:`FALLEN_DESPAWN_S` (never the ego).

        A walker an entity stands for goes as a ``DespawnAction`` takes it;
        any other -- a SUMO pedestrian's mirror, one with no ``role_name`` --
        by its actor (:meth:`_remove_walker`)."""
        after = self._despawn_fallen_after
        if after is None or len(self._down) == 0:
            return []
        from .actions.despawn import despawn_entity  # noqa: PLC0415

        out: list[tuple[str, int]] = []
        for walker_id, since in list(self._down.items()):
            # Within a tolerance: the scenario clock is the server's less the
            # run's start, so a whole number of ticks comes out a hair short.
            if elapsed - since < after - 1e-9:
                continue
            del self._down[walker_id]
            role = self._names.get(walker_id, "")
            if role == self._ego_role:
                continue
            if role and _entity_actor_id(role) == walker_id:
                gone = despawn_entity(world, role, "fallen walker")
                if gone is not None:
                    out.append((role, int(gone)))
                continue
            name = role if role else str(walker_id)
            if self._remove_walker(world, walker_id, name):
                out.append((name, walker_id))
        return out

    def _remove_walker(self, world: "carla.World", walker_id: int, name: str) -> bool:
        """Take the walker *walker_id* no entity stands for out of the world,
        as :func:`~.actions.despawn.despawn_entity` takes an entity's: its
        traffic backend lets go of it, its AI controller is stopped and
        destroyed, then the walker.  Whether it was there to remove."""
        found: Optional["carla.Actor"] = world.get_actor(walker_id)
        if found is None:
            logger.warning("fallen walker: '%s' is not in the world", name)
            self.release(walker_id)
            return False
        walker: "carla.Actor" = found
        backend = self._backend
        if backend is not None:
            owner: "TrafficBackend" = backend
            owner.remove_walker(world, walker)
        _release_controllers(world, walker_id)
        self.release(walker_id)
        try:
            walker.destroy()
        except RuntimeError:
            logger.info("fallen walker: '%s' was already gone from the world", name)
        else:
            logger.info("fallen walker: '%s' despawned", name)
        return True

    def _scan(self, world: "carla.World") -> None:
        """Hear new vehicles, let go of gone ones, note the walkers."""
        import typesafe_carla.carla as carla  # noqa: PLC0415

        actors = world.get_actors()
        present: set[int] = set()
        blueprint: Optional["carla.ActorBlueprint"] = None
        for actor in actors:
            type_id = str(actor.type_id)
            if not (type_id.startswith("vehicle.") or type_id.startswith("walker.")):
                continue
            if actor.id in self._gone:
                continue
            present.add(actor.id)
            name = _name_of(actor)
            self._names[actor.id] = name
            if type_id.startswith("walker."):
                if actor.id not in self._walkers:
                    extent = float(actor.bounding_box.extent.z)
                    self._walkers[actor.id] = (math.nan, math.nan, math.nan, extent)
                continue
            # The ego too: its sensor is the only one that hears it hit a
            # walker.  A contact two sensors hear is one pair's, recorded once.
            if actor.id in self._sensed:
                continue
            if blueprint is None:
                blueprint = world.get_blueprint_library().find("sensor.other.collision")
            try:
                sensor = world.spawn_actor(
                    blueprint, carla.Transform(), attach_to=actor
                )
            except RuntimeError:
                # Gone between the listing and now: a backend took it out of
                # CARLA (SUMO's mesoscopic far traffic does, every few ticks).
                # Not a reason to stop logging the others; a vehicle still
                # there is sensed at the next scan (SCAN_EVERY_TICKS).
                present.discard(actor.id)
                continue
            parent = actor.id
            # typesafe_carla passes the measurement's own class (a
            # CollisionEvent), but types a listener Callable[[SensorData],
            # object] for every sensor.
            sensor.listen(
                lambda data, parent=parent: self._on_sensor_data(
                    parent, cast("carla.CollisionEvent", data)
                )
            )
            self._sensed[parent] = _Sensed(sensor, name)
        for gone in [i for i in self._sensed if i not in present]:
            _release(self._sensed.pop(gone).sensor)
        for gone in [i for i in self._walkers if i not in present]:
            del self._walkers[gone]
            self._heights.pop(gone, None)
            self._settled.pop(gone, None)
            # A fallen one that left the world (a SUMO pedestrian that
            # reached its destination) is not despawned as a fall.
            self._down.pop(gone, None)
            self._fallen.discard(gone)

    def _on_sensor_data(self, parent: int, data: "carla.CollisionEvent") -> None:
        """*parent*'s sensor's listener, on CARLA's thread:
        typesafe_carla, like CARLA's Python API, calls it with the
        ``carla.CollisionEvent`` itself."""
        self._on_event(parent, data)

    def _on_event(self, parent: int, event: "carla.CollisionEvent") -> None:
        """Queue the collision *parent*'s sensor heard (on CARLA's thread)."""
        other = event.other_actor
        if other is None:
            return  # map geometry
        type_id = str(other.type_id)
        if not (type_id.startswith("vehicle.") or type_id.startswith("walker.")):
            return
        impulse = event.normal_impulse
        magnitude = math.sqrt(impulse.x**2 + impulse.y**2 + impulse.z**2)
        with self._lock:
            self._heard.append(
                (int(event.frame), parent, int(other.id), _name_of(other), magnitude)
            )

    def _collisions(self, elapsed: float) -> list[CollisionEvent]:
        """A record for each contact that began, and for each that ended
        (no event from the pair for :data:`REPEAT_S`), with how long it
        lasted; a warning when one begins.  Every record is of this tick:
        its frame and *elapsed*."""
        with self._lock:
            heard, self._heard = self._heard, []
        out: list[CollisionEvent] = []
        # The two actors' sensors queue from their own threads, so a batch
        # (or the next tick's) can hold a later frame before an earlier one:
        # take them in frame order, and keep a contact's earliest frame.
        heard.sort(key=lambda event: event[0])
        for frame, parent, other, other_name, impulse in heard:
            self._names.setdefault(other, other_name)
            pair = (min(parent, other), max(parent, other))
            contact = self._contacts.get(pair)
            if contact is not None:
                contact.frame = min(contact.frame, frame)
                contact.last = elapsed
                contact.impulse = max(contact.impulse, impulse)
                continue
            names = [self._names.get(parent, str(parent)), self._names[other]]
            contact = _Contact(frame, elapsed, names, [parent, other], impulse)
            self._contacts[pair] = contact
            logger.warning(
                "Collision at %.2fs between '%s' and '%s' (impulse %.0f N*s)",
                elapsed,
                names[0],
                names[1],
                impulse,
            )
            out.append(
                contact.record(self._frame, elapsed, "start", None, self._ego_role)
            )
        for pair, contact in list(self._contacts.items()):
            # A gap of exactly REPEAT_S reads 0.9999999999999998 or
            # 1.0000000000000002 on the run's clock, depending on where the
            # server's clock started: the 1e-9 s the run's clocks allow
            # (#3327).
            if elapsed - contact.last <= REPEAT_S + 1e-9:
                continue
            del self._contacts[pair]
            out.append(
                contact.record(
                    self._frame,
                    elapsed,
                    "end",
                    contact.last - contact.start,
                    self._ego_role,
                )
            )
        return out

    def _look_for_falls(
        self, world: "carla.World", elapsed: float
    ) -> list[WalkerFallen]:
        """The walkers seen down for the first time since the last look."""
        snapshot = world.get_snapshot()
        out: list[WalkerFallen] = []
        for walker_id, (x0, y0, z0, half) in list(self._walkers.items()):
            seen: Optional["carla.ActorSnapshot"] = snapshot.find(walker_id)
            if seen is None:
                continue
            transform = seen.get_transform()
            x, y, z = transform.location.x, transform.location.y, transform.location.z
            pitch, roll = transform.rotation.pitch, transform.rotation.roll
            if not all(math.isfinite(v) for v in (x, y, z, pitch, roll)):
                # An unreadable pose is no reading, as a walker missing from
                # the snapshot: a NaN would count as a fall (#3656).
                if walker_id not in self._unreadable:
                    self._unreadable.add(walker_id)
                    logger.warning(
                        "Walker '%s' has a non-finite pose at %.2fs; "
                        "not checked for a fall until it is finite again",
                        self._names.get(walker_id, str(walker_id)),
                        elapsed,
                    )
                continue
            self._walkers[walker_id] = (x, y, z, half)
            if z < HIDDEN_BELOW_M:
                self._settled[walker_id] = 0
                self._heights.pop(walker_id, None)
                continue
            heights = self._heights.setdefault(walker_id, [])
            standing = min(heights) if len(heights) > 0 else z
            heights.append(z)
            del heights[:-_STANDING_LOOKS]
            looks = self._settled.get(walker_id, 0) + 1
            self._settled[walker_id] = looks
            if walker_id in self._fallen or looks <= _SETTLE_LOOKS:
                # Just brought in: it may still be settling onto the ground.
                continue
            tilt = max(abs(pitch), abs(roll))
            drop = 0.0
            if not math.isnan(z0) and z0 >= HIDDEN_BELOW_M:
                if math.hypot(x - x0, y - y0) < _TELEPORT_M:
                    drop = standing - z
            # *half* is the box's half-height (extent.z), so this is a quarter
            # of the walker's height, never under 0.2 m (#2200).
            if tilt < FALLEN_TILT_DEG and drop < 0.5 * max(half, 0.4):
                continue
            self._fallen.add(walker_id)
            role = self._names.get(walker_id, str(walker_id))
            after = self._despawn_fallen_after
            if after is None:
                fate = "left where it is"
            else:
                fate = f"removed after {float(after):g}s"
            logger.warning(
                "Walker '%s' fell at %.2fs (dropped %.2f m, tipped %.0f deg); %s",
                role,
                elapsed,
                drop,
                tilt,
                fate,
            )
            out.append(
                WalkerFallen(
                    frame=int(snapshot.frame),
                    t=elapsed,
                    id=walker_id,
                    role=role,
                    drop=drop,
                    tilt=tilt,
                )
            )
        return out


#: The run's monitor, for :func:`release_actor`; ``None`` between runs.
_ACTIVE: Optional[CollisionEventMonitor] = None


def _name_of(actor: "carla.Actor") -> str:
    """*actor*'s ``role_name``, or its type id when it has none.

    The role name as :func:`canonical_role_name` reads it, so the ego is
    ``"Ego"`` even when it was spawned as ``ego`` or ``hero`` for CARLA's
    native Autoware interface: the monitor leaves it alone and its contacts
    are marked as the ego's.
    """
    attributes = actor.attributes
    role = attributes.get("role_name", "") if hasattr(attributes, "get") else ""
    return canonical_role_name(str(role)) if role else str(actor.type_id)


def _entity_actor_id(role: str) -> int:
    """The actor id of the entity answering to *role*; ``-1`` when none
    does, or it has no actor."""
    from .entity.registry import (  # noqa: PLC0415
        find_pedestrian_entity,
        find_vehicle_entity,
    )

    actor: Optional["carla.Actor"] = None
    pedestrian = find_pedestrian_entity(role)
    if pedestrian is not None:
        actor = pedestrian.actor
    else:
        vehicle = find_vehicle_entity(role)
        if vehicle is not None:
            # As despawn_entity reads it: BackendDriven, the mixin, declares
            # no actor.
            actor = cast("Optional[carla.Actor]", getattr(vehicle, "actor", None))
    if actor is None:
        return -1
    known: "carla.Actor" = actor
    return int(known.id)


def _release_controllers(world: "carla.World", walker_id: int) -> None:
    """Stop and destroy the AI controllers attached to *walker_id*: the
    framework's own (:mod:`.entity._walker_ai`) and any other in the world."""
    from .entity._walker_ai import release  # noqa: PLC0415

    release(walker_id)
    for controller in world.get_actors().filter("controller.ai.walker"):
        parent: Optional["carla.Actor"] = None
        try:
            parent = controller.parent
        except RuntimeError:  # destroyed since the listing
            continue
        if parent is None:
            continue
        attached: "carla.Actor" = parent
        if int(attached.id) == walker_id:
            _release(controller)


def _release(sensor: "carla.Actor") -> None:
    """Stop and destroy *sensor*; one already gone is let go."""
    try:
        sensor.stop()
    except RuntimeError:
        pass
    try:
        sensor.destroy()
    except RuntimeError:
        pass
