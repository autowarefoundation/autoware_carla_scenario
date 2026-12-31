"""Collision-based scenario fail condition using CARLA sensor.other.collision."""

from __future__ import annotations

import enum
import math
import threading
from typing import Any, ClassVar, Optional, Union, cast

import typesafe_carla.carla as carla

from ..constants import EGO_ROLE_NAME
from ..entity_role import EntityRole, _role_name, canonical_role_name
from ..enum_settings import enum_setting
from .base import BaseCondition, ScenarioResult
from ..failure import FailureCategory
from ..impact import (
    MPS_TO_KMH,
    ImpactMeasurement,
    contact_window_s,
    first_contact,
    measure_impact,
    moving_velocity,
    sweep_to_contact,
)
from ..utils.polygon import Box, box_centre, ground_box
from ..number_settings import is_finite

__all__ = ["CollisionCondition", "CollisionTargetType"]

#: What the details and the message name when the other side of the collision
#: is not an actor (``CollisionEvent.other_actor`` is ``None``).
_NOT_AN_ACTOR = "not an actor"

#: The speeds a collision event measures (:meth:`CollisionCondition._read_speeds`):
#: the ego's, the other's, the ego's relative to it along its own axis, and
#: the magnitude of the ego's velocity less the other's (m/s).
_Speeds = tuple[float, float, float, float]


def _relative_magnitude(
    velocity: tuple[float, float], other_velocity: tuple[float, float]
) -> float:
    """The magnitude (m/s) of *velocity* less *other_velocity*: how fast the
    two meet whatever face is hit, never less than the part of it along the
    ego's axis (*Vrel_impact*) or across it (#3077)."""
    return math.hypot(velocity[0] - other_velocity[0], velocity[1] - other_velocity[1])


#: How many ticks of the ego's and its neighbours' state are kept, to find
#: the last before a collision the sensor reports late: a tick or two, and up
#: to four for a car placed each tick that the ego runs into (Euro NCAP
#: CCCscp farside: the boxes meet 2-4 ticks before the sensor says so).
_HISTORY_TICKS = 8

#: How near (m) to the centre of the ego's box a road user's origin must be
#: for its state to be kept each tick: anything that can hit the ego before
#: the next tick, with a wide margin.
_NEIGHBOUR_RADIUS_M = 30.0

#: The blueprint ids of the actors whose state is kept: what a collision may
#: be with.
_COLLIDABLE_PREFIXES: tuple[str, ...] = ("vehicle.", "walker.", "static.")


class _Body:
    """A road user's box on the ground, heading (degrees) and velocity
    (``(vx, vy)``, m/s) in one tick."""

    box: Box
    yaw_deg: float
    velocity: tuple[float, float]

    def __init__(self, box: Box, yaw_deg: float, velocity: tuple[float, float]) -> None:
        self.box = box
        self.yaw_deg = yaw_deg
        self.velocity = velocity


class _Tick:
    """The ego's state and its neighbours' (by actor id) in one tick: its
    frame number and simulated time (s)."""

    frame: int
    time_s: float
    ego: _Body
    others: dict[int, _Body]

    def __init__(
        self, frame: int, time_s: float, ego: _Body, others: dict[int, _Body]
    ) -> None:
        self.frame = frame
        self.time_s = time_s
        self.ego = ego
        self.others = others


def _overlapping(tick: _Tick, key: int) -> bool:
    """Whether the ego's box and actor *key*'s overlap in *tick*."""
    body = tick.ego
    neighbour = tick.others[key]
    swept = sweep_to_contact(body.box, body.velocity, neighbour.box, neighbour.velocity)
    if swept is None:
        return False
    t_enter, t_exit = swept
    return t_enter <= 0.0 <= t_exit


class _Event:
    """A collision the sensor reported, waiting to be measured on the main
    thread (:meth:`CollisionCondition.check`): its frame and simulated time
    (``None`` when unreadable), the ego and the other actor (``None``: map
    geometry) and the other's blueprint id."""

    frame: Optional[int]
    time_s: Optional[float]
    ego: Optional["carla.Actor"]
    other: Optional["carla.Actor"]
    type_id: Optional[str]

    def __init__(
        self,
        frame: Optional[int],
        time_s: Optional[float],
        ego: Optional["carla.Actor"],
        other: Optional["carla.Actor"],
        type_id: Optional[str],
    ) -> None:
        self.frame = frame
        self.time_s = time_s
        self.ego = ego
        self.other = other
        self.type_id = type_id


def _measured(
    speeds: Optional[_Speeds], impact: Optional[ImpactMeasurement]
) -> tuple[Optional[_Speeds], Optional[ImpactMeasurement]]:
    """The speeds and the impact as :meth:`CollisionCondition._measure_event`
    returns them."""
    return (speeds, impact)


def _moved_body(body: _Body, before: _Body, span_s: float) -> _Body:
    """*body* with its velocity checked against its motion since *before*,
    its state *span_s* seconds earlier
    (:func:`~autoware_carla_scenario.impact.moving_velocity`): CARLA reports
    0 for a walker on its controller and for an actor placed each tick."""
    velocity = moving_velocity(
        body.velocity, box_centre(before.box), box_centre(body.box), span_s
    )
    return _Body(body.box, body.yaw_deg, velocity)


def _snapshot_ids(snapshot: "carla.WorldSnapshot") -> Optional[set[int]]:
    """The ids of the actors in *snapshot* (it iterates their actor
    snapshots), or ``None`` when they cannot be read.

    Read each tick to tell an actor spawned since the neighbours were last
    listed (:meth:`CollisionCondition._record_tick`) without the far dearer
    ``world.get_actors()``.
    """
    try:
        return {int(actor.id) for actor in snapshot}
    except Exception:
        return None


def _body(actor: "carla.Actor", transform: "carla.Transform") -> _Body:
    """*actor*'s state as the client's snapshot has it, *transform* where it
    is (raises what the reads raise)."""
    velocity = actor.get_velocity()
    return _Body(
        ground_box(actor, transform),
        float(transform.rotation.yaw),
        (float(velocity.x), float(velocity.y)),
    )


class CollisionTargetType(enum.Enum):
    """A class of object a collision may be with.

    OpenSCENARIO's ``ByObjectType``, narrowed to the kinds CARLA distinguishes.
    Each member carries the prefix of the blueprint ids it covers, because that
    is the one identifier every CARLA version spells the same way: semantic
    tags are integers whose meaning has moved between releases, and a scenario
    pinned to one would quietly start matching something else.

    Attributes:
        ANY: No restriction -- any collision counts.  The default, and what
            the condition meant before it could be told otherwise.
        VEHICLE: Cars, vans, motorcycles, bicycles: every ``vehicle.``.
        BICYCLE: Bicycles alone: vehicles whose blueprint's ``base_type`` is
            ``bicycle``, as CARLA's bicycles' is (a bicycle's id names no
            class).  Its value is that base type, not a prefix.
        PEDESTRIAN: Walkers.
        STATIC: Street furniture, barriers, props: actors whose blueprint id
            starts ``static.``.  Map geometry (a wall, a kerb) is no actor,
            so it is not of this class, nor of any but ``ANY``.
    """

    ANY = ""
    VEHICLE = "vehicle."
    PEDESTRIAN = "walker."
    STATIC = "static."
    BICYCLE = "bicycle"

    def matches(self, type_id: Optional[str], base_type: str = "") -> bool:
        """Whether a CARLA blueprint id belongs to this class; *base_type*
        is the blueprint's ``base_type`` attribute (empty when it has none),
        which :attr:`BICYCLE` reads."""
        if self is CollisionTargetType.ANY:
            return True
        if type_id is None:
            return False
        if self is CollisionTargetType.BICYCLE:
            return type_id.startswith("vehicle.") and base_type.lower() == self.value
        return type_id.startswith(self.value)


class CollisionCondition(BaseCondition):
    """Fail condition that triggers when the ego vehicle collides with anything.

    Uses the CARLA ``sensor.other.collision`` sensor attached to the ego vehicle
    (identified by ``role_name == EGO_ROLE_NAME``).  The runner attaches it in
    :meth:`prepare`, once the ego has spawned and just before the brakes that
    held every vehicle still come off, so a contact on the brake-release ticks
    (two at 20 Hz) or the tick loop's first is heard (#3122).  A condition checked outside
    the runner, never prepared, attaches it on its first call to :meth:`check`
    instead (lazily: the ego may spawn after the condition is registered).

    By default it fires on a collision with *anything*, which is the honest
    reading of "did the ego crash" but a poor pass/fail assertion in a scenario
    with several actors: "fail if the ego hits the pedestrian" then cannot be
    told apart from "fail if the ego clips a kerb".  Naming a *target* -- one
    entity, or a class of object -- narrows it to the collision the scenario is
    actually about.

    A collision with something that is not an actor -- map geometry such as a
    wall or a kerb, for which CARLA's ``CollisionEvent.other_actor`` is
    ``None`` -- counts when the condition is not targeted, and is ignored by a
    targeted one: it is neither the entity named nor of a type named.  Its
    details then say ``other_actor_type: "not an actor"``.

    The collision it latches is measured (:mod:`autoware_carla_scenario.impact`)
    from the last tick *before* the contact, not the tick it is reported in:
    by then CARLA's physics has applied the impact, the ego has lost most of
    its speed and the other has been pushed on, while Euro NCAP measures
    where and how fast the two first touch.  So :meth:`check` keeps, each
    tick, the ego's box, heading and velocity and those of every actor near
    it it could collide with; the sensor's listener only queues the event,
    and :meth:`check` measures it on the main thread from the last tick kept
    before the event's frame, the boxes swept along their motion to the
    instant they first touch
    (:func:`~autoware_carla_scenario.impact.first_contact`).  The first tick
    is kept where the sensor is attached.  In :meth:`prepare` that is a tick
    with every vehicle still held, before any initial speed: only a contact
    on the brake-release ticks is measured from it (at the speeds it had,
    none), and it is let go once the tick loop's first tick is kept, so
    nothing later -- the overlap walk back included -- reaches it.  An actor
    spawned during the run is kept from the first tick it is in (the actors
    are listed again on that tick, :meth:`_record_tick`).  An event
    with no tick kept before it (the other actor spawned the tick before, a
    contact on the tick loop's first tick, or, with a lazily attached
    sensor, on the tick it was attached on) is measured from the actors as
    they are.
    Its details say what it found -- Euro NCAP's impact measurements:

    * ``ego_speed_mps`` and ``ego_speed_kmh``: the ego's speed (*Vimpact*);
    * ``other_speed_mps`` and ``other_speed_kmh``: the other actor's;
    * ``relative_speed_mps`` and ``relative_speed_kmh``: the ego's velocity
      along its own axis less the other's along it (*Vrel_impact*), negative
      when the other runs into the ego from behind faster than it goes;
    * ``relative_speed_magnitude_mps`` and ``relative_speed_magnitude_kmh``:
      the magnitude of the ego's velocity less the other's on the ground,
      never less than the magnitude of ``relative_speed_kmh``: what
      *min_relative_speed_kmh* compares;
    * ``impact_face``: the face of the ego hit, ``front``, ``rear``,
      ``left`` or ``right``;
    * ``impact_location_pct``: Euro NCAP's impact location, across the ego's
      width from its right edge (``0``) to its left (``100``) on the front or
      the rear, along its length from its rear (``0``) to its front
      (``100``) on a side, the middle of the overlap where they first
      touch; and ``impact_lateral_pct`` and ``impact_longitudinal_pct``, the
      point both ways.

    With map geometry the other's speed is ``0``, and the face and the
    location are ``None``.  An event that cannot be measured (no ego on it,
    or an actor that cannot be read) latches all the same, without them; one
    whose speeds can be read and the location not, with the speeds only.

    Args:
        min_impulse: Minimum collision impulse magnitude (in N·s) required to
            trigger the condition.  Collisions below this threshold are ignored.
            Defaults to ``0.0`` (all collisions trigger).  Must be
            non-negative and finite: an infinite or NaN threshold would
            ignore every collision, so a crashing run would pass (#1501).
        target: ``role_name`` of the entity the ego must hit.  ``None`` (the
            default) accepts a collision with anything.
        target_type: A class of object the ego must hit.  Defaults to
            :attr:`CollisionTargetType.ANY`.
        label: Human-readable identifier for this condition.
        min_relative_speed_kmh: Ignore a collision whose relative velocity's
            magnitude (``relative_speed_magnitude_kmh`` above) is below
            this, in km/h: "fail on an impact faster than 10 km/h".  It is
            never less than the magnitude of ``relative_speed_kmh``, the
            part along the ego's axis, so a side impact is judged by its
            full speed: a car standing still hit on its side at 50 km/h
            counts, though its ``relative_speed_kmh`` is 0 (#3077).
            Such a collision does not consume the latch, as one below
            *min_impulse* does not.  A collision that cannot be measured
            counts.  Defaults to ``0.0``: every collision counts.

    Raises:
        ValueError: If *min_impulse* is negative or not finite.
        ValueError: If *min_relative_speed_kmh* is negative or not finite.
        ValueError: If *target_type* names no :class:`CollisionTargetType`.
        ValueError: If both *target* and a *target_type* other than
            :attr:`~CollisionTargetType.ANY` are given.  OpenSCENARIO's
            ``CollisionCondition`` takes an ``EntityRef`` *or* a ``ByType``,
            and a condition that said both would be asserting one thing twice
            in two vocabularies -- most likely because the author expected one
            of them to be ignored.
    """

    # Minimum interval between ego vehicle search attempts (seconds).
    _ATTACH_RETRY_INTERVAL: float = 1.0

    #: It only ever reports a failure (``passed=False``): a
    #: :class:`PersistentCondition` around it never fires
    #: (:func:`~autoware_carla_scenario.conditions.base.reports_only_failure`).
    REPORTS_ONLY_FAILURE: ClassVar[bool] = True

    # Declared for the static check (docs/typecheck.md).
    _min_impulse: float
    _min_relative_speed_kmh: float
    _target: Optional[str]
    _target_type: CollisionTargetType
    _sensor: Optional["carla.Actor"]
    _listening: bool
    _closed: bool
    _lock: threading.Lock
    _generation: int
    _collided: bool
    _other_type_id: Optional[str]
    _other_is_actor: bool
    _speeds: Optional[_Speeds]
    _impact: Optional[ImpactMeasurement]
    _ego: Optional["carla.Actor"]
    _neighbours: list["carla.Actor"]
    _neighbours_read_at: float
    _listed_ids: Optional[set[int]]
    _history: list[_Tick]
    _held_frame: int
    _held_until: int
    _pending: list[_Event]
    _last_attach_attempt: float
    _cached_result: Optional[ScenarioResult]

    def __init__(
        self,
        min_impulse: float = 0.0,
        target: Union[EntityRole, str, None] = None,
        target_type: CollisionTargetType = CollisionTargetType.ANY,
        *,
        label: str,
        min_relative_speed_kmh: float = 0.0,
    ) -> None:
        # A name as text ("PEDESTRIAN") matched no type (#3296).
        target_type = enum_setting("target_type", CollisionTargetType, target_type)
        if target is not None and target_type is not CollisionTargetType.ANY:
            raise ValueError(
                "give a collision condition a target entity or a target type, "
                "not both"
            )
        super().__init__(label=label)
        # A NaN slips past ``< 0`` and an infinity past every collision:
        # either way the condition never fires (#1501).
        if (
            isinstance(min_impulse, bool)
            or not is_finite(min_impulse)
            or min_impulse < 0.0
        ):
            raise ValueError("min_impulse must be non-negative and finite")
        self._min_impulse = float(min_impulse)
        if (
            isinstance(min_relative_speed_kmh, bool)
            or not is_finite(min_relative_speed_kmh)
            or min_relative_speed_kmh < 0.0
        ):
            raise ValueError("min_relative_speed_kmh must be non-negative and finite")
        self._min_relative_speed_kmh = float(min_relative_speed_kmh)
        self._target = str(target) if target is not None else None
        self._target_type = target_type
        self._sensor: Optional["carla.Actor"] = None
        # Whether the sensor's stream is subscribed: CARLA's own flag is
        # spelled differently across its releases (a property, a method).
        self._listening = False
        self._closed = False
        self._lock = threading.Lock()
        # Moved on by reset(), under _lock: a listener is bound to the
        # generation it was attached in, and an event it still delivers
        # after reset() is of an earlier run (#2323).
        self._generation = 0
        self._collided = False
        self._other_type_id: Optional[str] = None
        self._other_is_actor = True
        self._speeds = None
        self._impact = None
        # The ego the sensor is on, the actors near enough to it to be kept
        # (re-read every _ATTACH_RETRY_INTERVAL, and on the tick an actor
        # appears in the snapshot that was not in it at the last listing:
        # _listed_ids, None when the snapshot's actors cannot be read), the
        # ticks kept and the events the listener queued (_record_tick,
        # _measure_event).
        self._ego = None
        self._neighbours = []
        self._neighbours_read_at = -math.inf
        self._listed_ids = None
        self._history = []
        # The frame of the tick prepare() kept, the vehicles still held
        # (-1: none), and the frame from which no event is measured from it:
        # the tick loop's first, whose initial speeds it predates (-1: not
        # known yet).  Dropped once the loop's first tick is kept.
        self._held_frame = -1
        self._held_until = -1
        self._pending = []
        self._last_attach_attempt: float = -math.inf
        self._cached_result: Optional[ScenarioResult] = None

    def failure_category(self) -> Optional[FailureCategory]:
        """A collision: :attr:`~FailureCategory.COLLISION`."""
        return FailureCategory.COLLISION

    def get_details(self) -> dict[str, Any]:
        details: dict[str, Any] = {"min_impulse": self._min_impulse}
        if self._min_relative_speed_kmh > 0.0:
            details["min_relative_speed_kmh"] = self._min_relative_speed_kmh
        if self._target is not None:
            details["target"] = self._target
        if self._target_type is not CollisionTargetType.ANY:
            details["target_type"] = self._target_type.name
        if self._collided:
            details["other_actor_type"] = self._other_description()
            if self._cached_result is not None:
                details["collision_elapsed_seconds"] = (
                    self._cached_result.elapsed_seconds
                )
            speeds = self._speeds
            if speeds is not None:
                ego_speed, other_speed, relative, magnitude = speeds
                details["ego_speed_mps"] = ego_speed
                details["ego_speed_kmh"] = ego_speed * MPS_TO_KMH
                details["other_speed_mps"] = other_speed
                details["other_speed_kmh"] = other_speed * MPS_TO_KMH
                details["relative_speed_mps"] = relative
                details["relative_speed_kmh"] = relative * MPS_TO_KMH
                details["relative_speed_magnitude_mps"] = magnitude
                details["relative_speed_magnitude_kmh"] = magnitude * MPS_TO_KMH
                impact = self._impact
                if impact is None:
                    details["impact_face"] = None
                    details["impact_location_pct"] = None
                    details["impact_lateral_pct"] = None
                    details["impact_longitudinal_pct"] = None
                else:
                    details["impact_face"] = impact.face
                    details["impact_location_pct"] = impact.location_pct
                    details["impact_lateral_pct"] = impact.lateral_pct
                    details["impact_longitudinal_pct"] = impact.longitudinal_pct
        return details

    @staticmethod
    def _event_ego(event: "carla.CollisionEvent") -> Optional["carla.Actor"]:
        """The ego the collision *event* is of (its sensor's parent), ``None``
        when the event names none."""
        try:
            return event.actor
        except AttributeError:
            return None

    @staticmethod
    def _read_speeds(
        ego: "carla.Actor", other: Optional["carla.Actor"]
    ) -> Optional[_Speeds]:
        """The speeds of a collision of *ego* with *other* (``None``: map
        geometry, which stands still), :data:`_Speeds`; ``None`` when an actor
        cannot be read.

        The fallback for an event with no tick kept before it
        (:meth:`_measure_event`): read on the main thread, the transforms and
        velocities are those of the client's last snapshot, after the impact.
        """
        try:
            velocity = ego.get_velocity()
            heading = math.radians(float(ego.get_transform().rotation.yaw))
            vx, vy = float(velocity.x), float(velocity.y)
            other_vx, other_vy = 0.0, 0.0
            if other is not None:
                hit: "carla.Actor" = other
                other_velocity = hit.get_velocity()
                other_vx, other_vy = float(other_velocity.x), float(other_velocity.y)
        except Exception:
            return None
        forward_x, forward_y = math.cos(heading), math.sin(heading)
        relative = (vx - other_vx) * forward_x + (vy - other_vy) * forward_y
        return (
            math.hypot(vx, vy),
            math.hypot(other_vx, other_vy),
            relative,
            _relative_magnitude((vx, vy), (other_vx, other_vy)),
        )

    @staticmethod
    def _locate(
        ego: "carla.Actor", other: "carla.Actor"
    ) -> Optional[ImpactMeasurement]:
        """Where *other* hit *ego*, as they are now
        (:func:`~autoware_carla_scenario.impact.measure_impact`; the fallback
        of :meth:`_measure_event`), ``None`` when an actor cannot be read."""
        try:
            transform = ego.get_transform()
            velocity = ego.get_velocity()
            other_velocity = other.get_velocity()
            return measure_impact(
                ground_box(ego, transform),
                float(transform.rotation.yaw),
                (float(velocity.x), float(velocity.y)),
                ground_box(other, other.get_transform()),
                (float(other_velocity.x), float(other_velocity.y)),
            )
        except Exception:
            return None

    def _usable(self, tick: _Tick, frame: int) -> bool:
        """Whether an event on *frame* may be measured from *tick*: any tick
        but the one :meth:`prepare` kept, with every vehicle held still,
        which only an event before the tick loop's first tick -- on the
        brake-release ticks, before any initial speed -- may be (#3122)."""
        if tick.frame != self._held_frame:
            return True
        return frame < self._held_until

    def _tick_before(self, frame: Optional[int]) -> Optional[_Tick]:
        """The last tick kept before *frame* that an event on it may be
        measured from (:meth:`_usable`); ``None`` when none is, or the
        event's frame is unknown."""
        if frame is None:
            return None
        at: int = frame
        found: Optional[_Tick] = None
        for tick in self._history:
            if tick.frame < at and self._usable(tick, at):
                found = tick
        return found

    def _tick_apart(self, tick: _Tick, key: int, frame: int) -> _Tick:
        """*tick*, or -- where the ego's box and actor *key*'s overlap in it
        already -- the latest tick kept before it in which they do not: the
        sensor reports a contact up to a few ticks after the boxes meet (a
        car placed each tick), when the impact has already slowed the ego.
        *tick* itself when no earlier tick has them apart (or the actor)."""
        if key not in tick.others or not _overlapping(tick, key):
            return tick
        found = tick
        for earlier in self._history:
            if earlier.frame >= tick.frame or key not in earlier.others:
                continue
            if not self._usable(earlier, frame):
                continue
            if not _overlapping(earlier, key):
                found = earlier
        return found

    def _measure_event(
        self, event: _Event
    ) -> tuple[Optional[_Speeds], Optional[ImpactMeasurement]]:
        """The speeds and the impact of a collision the sensor reported
        (:data:`_Speeds`, ``None`` when they cannot be read; no impact with
        map geometry).

        From the last tick kept before the event's frame, the boxes swept on
        from it to their first touch -- back as far as the tick's length, as
        the boxes may meet before the meshes do, and on no further than the
        event (a tick when its time is not known,
        :func:`~autoware_carla_scenario.impact.contact_window_s`) -- and
        measured as they are in it when their motion does not bring them
        together by then.  Without such a
        tick, or with the other actor not in it, from the actors as they are
        now (:meth:`_read_speeds`, :meth:`_locate`).
        """
        on_event = event.ego
        if on_event is None:
            return _measured(None, None)
        ego: "carla.Actor" = on_event
        other = event.other
        tick = self._tick_before(event.frame)
        if tick is not None and other is not None and event.frame is not None:
            # The last tick before the boxes met, should the sensor have
            # reported the contact ticks after they did.
            at: int = event.frame
            tick = self._tick_apart(tick, int(other.id), at)
        if tick is not None:
            kept: _Tick = tick
            if other is None:
                body = kept.ego
                heading = math.radians(body.yaw_deg)
                vx, vy = body.velocity
                along = vx * math.cos(heading) + vy * math.sin(heading)
                speed = math.hypot(vx, vy)
                return _measured((speed, 0.0, along, speed), None)
            hit: "carla.Actor" = other
            key = int(hit.id)
            if key in kept.others:
                body = kept.ego
                neighbour = kept.others[key]
                earliest = 0.0
                span: Optional[float] = None
                if event.time_s is not None:
                    reported: float = event.time_s
                    gap: float = reported - kept.time_s
                    span = gap
                    earliest = -max(gap, 0.0)
                found = first_contact(
                    body.box,
                    body.yaw_deg,
                    body.velocity,
                    neighbour.box,
                    neighbour.velocity,
                    earliest_s=earliest,
                    latest_s=contact_window_s(span),
                )
                if found is None:
                    found = measure_impact(
                        body.box,
                        body.yaw_deg,
                        body.velocity,
                        neighbour.box,
                        neighbour.velocity,
                    )
                measured: ImpactMeasurement = found
                speeds: _Speeds = (
                    measured.ego_speed_mps,
                    measured.other_speed_mps,
                    measured.relative_speed_mps,
                    _relative_magnitude(body.velocity, neighbour.velocity),
                )
                return _measured(speeds, measured)
        impact: Optional[ImpactMeasurement] = None
        if other is not None:
            actor: "carla.Actor" = other
            impact = self._locate(ego, actor)
        return _measured(self._read_speeds(ego, other), impact)

    def _collidable(self, actor: "carla.Actor", ego_id: int) -> bool:
        """Whether *actor* is one this condition's collision may be with,
        whose state is kept each tick (:meth:`_record_tick`)."""
        if actor.id == ego_id:
            return False
        type_id = str(actor.type_id)
        if not any(type_id.startswith(p) for p in _COLLIDABLE_PREFIXES):
            return False
        return self._wanted(actor)

    def _record_tick(self, world: "carla.World", elapsed: float) -> None:
        """Keep this tick's state of the ego and of the actors near it it may
        collide with (:class:`_Tick`), the last :data:`_HISTORY_TICKS`.

        The velocities are CARLA's, checked against each actor's motion
        since the tick kept before
        (:func:`~autoware_carla_scenario.impact.moving_velocity`): a walker
        on its controller, or an actor placed each tick, reports 0 while it
        moves.

        On the main thread, so the states are those of one tick, read from
        the client's snapshot.  The actors to read are re-listed
        (``world.get_actors()``, which is expensive) every
        :attr:`_ATTACH_RETRY_INTERVAL`, and on the tick the snapshot first
        holds an actor it did not hold at the last listing
        (:func:`_snapshot_ids`): an actor spawned since is kept from the
        first tick it is in, so only a contact on that very tick -- the actor
        spawned the tick before -- has no tick kept with it.  An actor gone
        since re-lists nothing.  Where the snapshot's actors cannot be
        read, only the interval re-lists them, and an actor spawned since is
        not kept until then.  Nothing is kept when the world or the ego
        cannot be read.
        """
        on_sensor = self._ego
        if on_sensor is None:
            return
        ego: "carla.Actor" = on_sensor
        try:
            snapshot = world.get_snapshot()
            frame = int(snapshot.frame)
            time_s = float(snapshot.timestamp.elapsed_seconds)
            ego_body = _body(ego, ego.get_transform())
        except Exception:
            return
        if self._history and self._history[-1].frame == frame:
            return
        if self._held_frame >= 0:
            # The tick loop's first tick: the held tick prepare() kept is let
            # go, neither measured from nor checked against again (#3122).
            held = self._held_frame
            self._history = [t for t in self._history if t.frame != held]
            self._held_frame = -1
        ego_id = int(ego.id)
        present = _snapshot_ids(snapshot)
        listed = self._listed_ids
        relist = False
        if present is not None:
            now: set[int] = present
            if listed is None:
                # No listing to compare with (the last one could not read
                # the snapshot): list them now.
                relist = True
            else:
                before: set[int] = listed
                relist = not now.issubset(before)
                if not relist:
                    # The actors gone since are forgotten: one back is new.
                    self._listed_ids = now
        if relist or elapsed - self._neighbours_read_at >= self._ATTACH_RETRY_INTERVAL:
            self._neighbours_read_at = elapsed
            self._listed_ids = present
            try:
                self._neighbours = [
                    a for a in world.get_actors() if self._collidable(a, ego_id)
                ]
            except Exception:
                self._neighbours = []
        centre = box_centre(ego_body.box)
        others: dict[int, _Body] = {}
        for actor in self._neighbours:
            try:
                transform = actor.get_transform()
                location = transform.location
                if (
                    math.hypot(location.x - centre[0], location.y - centre[1])
                    > _NEIGHBOUR_RADIUS_M
                ):
                    continue
                others[int(actor.id)] = _body(actor, transform)
            except Exception:
                continue
        if self._history:
            # The velocities CARLA reports, checked against the motion since
            # the tick before (impact.moving_velocity).
            last = self._history[-1]
            span = time_s - last.time_s
            ego_body = _moved_body(ego_body, last.ego, span)
            for key in list(others.keys()):
                if key in last.others:
                    others[key] = _moved_body(others[key], last.others[key], span)
        self._history.append(_Tick(frame, time_s, ego_body, others))
        if len(self._history) > _HISTORY_TICKS:
            self._history = self._history[-_HISTORY_TICKS:]

    def _other_description(self) -> str:
        """What the latched collision was with, for the details and the message."""
        if not self._other_is_actor:
            return _NOT_AN_ACTOR
        return self._other_type_id or "unknown"

    def _wanted(self, other: "carla.Actor") -> bool:
        """Whether a collision with *other* is the one this condition is about.

        Filtering here rather than at the verdict is what makes a targeted
        condition usable: the first collision is latched, so a collision that
        is not the one named must not be recorded at all -- otherwise clipping
        a kerb on the way to the junction would consume the latch and the
        collision the scenario is about would never be seen.
        """
        if self._target is not None:
            # The ego under any of its role names (canonical_role_name).
            target: str = self._target
            return _role_name(other) == canonical_role_name(target)
        attributes = other.attributes
        base_type = attributes["base_type"] if "base_type" in attributes else ""
        return self._target_type.matches(other.type_id, base_type)

    def _on_collision(
        self, event: "carla.CollisionEvent", generation: Optional[int] = None
    ) -> None:
        """Callback invoked by CARLA when a collision event occurs.

        Called from CARLA's own thread: it filters the event (the impulse,
        the target) and queues it, with its frame, for :meth:`check` to
        measure on the main thread (:meth:`_latch`); it reads no actor.
        *generation* is the one the sensor's listener was attached in
        (:meth:`_try_attach_sensor`); ``None`` for the current one.  CARLA
        may still be inside the callback when ``sensor.stop()`` returns, so
        an event of a sensor :meth:`reset` let go is dropped here: the
        generation is checked under the lock :meth:`reset` moves it on under,
        so the next run does not start already collided (#2323).
        """
        impulse = event.normal_impulse
        magnitude = math.sqrt(impulse.x**2 + impulse.y**2 + impulse.z**2)
        if magnitude < self._min_impulse:
            return
        # None when the other side is not an actor (map geometry): only an
        # untargeted condition is about that collision (#277).
        other = event.other_actor
        type_id: Optional[str] = None
        if other is None:
            if self._target is not None:
                return
            if self._target_type is not CollisionTargetType.ANY:
                return
        else:
            actor: "carla.Actor" = other
            if not self._wanted(actor):
                return
            type_id = actor.type_id
        frame: Optional[int] = None
        time_s: Optional[float] = None
        try:
            frame = int(event.frame)
            time_s = float(event.timestamp)
        except Exception:
            pass
        queued = _Event(frame, time_s, self._event_ego(event), other, type_id)
        with self._lock:
            if generation is not None and generation != self._generation:
                return
            if not self._collided:
                self._pending.append(queued)

    def _latch(self, event: _Event) -> bool:
        """Measure a queued collision (:meth:`_measure_event`) and latch it,
        unless its relative velocity's magnitude is below
        *min_relative_speed_kmh*; whether it was latched."""
        speeds, impact = self._measure_event(event)
        if speeds is not None and self._min_relative_speed_kmh > 0.0:
            measured: _Speeds = speeds
            # An impact too slow to count, whatever face it hit: not latched.
            # The whole relative velocity, not its part along the ego's axis,
            # which reads 0 for a stopped ego hit on its side (#3077).
            if measured[3] * MPS_TO_KMH < self._min_relative_speed_kmh:
                return False
        with self._lock:
            if self._collided:
                return True
            self._collided = True
            self._other_is_actor = event.other is not None
            self._other_type_id = event.type_id
            self._speeds = speeds
            self._impact = impact
            self._pending = []
        return True

    def _on_sensor_data(
        self,
        data: "carla.CollisionEvent",
        generation: Optional[int] = None,
    ) -> None:
        """The sensor's listener: hands the collision event to :meth:`_on_collision`.

        typesafe_carla, like CARLA's Python API, calls it with the
        ``carla.CollisionEvent`` itself.  *generation* is the listener's
        (:meth:`_on_collision`).
        """
        self._on_collision(data, generation)

    def _try_attach_sensor(self, world: "carla.World", elapsed: float) -> None:
        """Search for the ego vehicle and attach a collision sensor to it.

        Rate-limited by ``_ATTACH_RETRY_INTERVAL`` to avoid calling the
        expensive ``world.get_actors()`` API on every tick during startup.
        Returns without doing anything if the ego is not yet available.
        """
        if elapsed - self._last_attach_attempt < self._ATTACH_RETRY_INTERVAL:
            return
        self._last_attach_attempt = elapsed

        actors = world.get_actors().filter("vehicle.*")
        ego_name = str(EGO_ROLE_NAME)
        # The first vehicle with the ego's role name, under any of its names
        # (canonical_role_name: ``ego`` for CARLA's native Autoware interface).
        found = [a for a in actors if _role_name(a) == ego_name]
        if not found:
            return
        ego = found[0]

        blueprint_library = world.get_blueprint_library()
        sensor_bp = blueprint_library.find("sensor.other.collision")
        sensor = world.spawn_actor(sensor_bp, carla.Transform(), attach_to=ego)
        with self._lock:
            generation = self._generation
        try:
            # typesafe_carla passes the measurement's own class (a
            # CollisionEvent), but types a listener Callable[[SensorData],
            # object] for every sensor.
            sensor.listen(
                lambda data: self._on_sensor_data(
                    cast("carla.CollisionEvent", data), generation
                )
            )
        except Exception:
            # Not kept half attached: a sensor that does not listen would
            # leave the condition deaf for the run, never attaching again.
            # The next attempt starts over (#3122); the error still goes up.
            try:
                sensor.destroy()
            except Exception:  # noqa: BLE001 - the listen error is the one raised
                pass
            raise
        self._sensor = sensor
        self._listening = True
        self._ego = ego

    def prepare(self, world: "carla.World") -> None:
        """Attach the collision sensor and keep the actors' current tick,
        before the vehicles are released (:meth:`BaseCondition.prepare`).

        What :meth:`check` does on its first call, done before the
        brake-release ticks and the tick loop's first, so a contact on any of
        them is heard (#3122).  The tick kept here, every vehicle held, only
        measures a contact on the brake-release ticks: one from the tick
        loop's first on predates no initial speed that way
        (:meth:`_usable`).  Nothing when
        the sensor is already attached, the condition is closed or the ego
        is not there yet; :meth:`check` then keeps looking for it as it would
        have, its rate limit and the neighbours' listing left as they were.
        """
        if self._sensor is not None or self._closed or self._collided:
            return
        try:
            self._try_attach_sensor(world, 0.0)
        finally:
            # The first check looks for the ego again, even when attaching
            # raised here, and lists the actors near it again (one a
            # pre-tick action spawns on the first tick): neither waits out
            # _ATTACH_RETRY_INTERVAL from here.
            self._last_attach_attempt = -math.inf
        if self._sensor is None:
            return
        self._record_tick(world, 0.0)
        self._neighbours_read_at = -math.inf
        if self._history:
            self._held_frame = self._history[-1].frame
            self._held_until = -1

    def check(self, world: "carla.World", elapsed: float) -> Optional[ScenarioResult]:
        """Return a failure result if the ego vehicle has collided.

        Args:
            world: The CARLA world instance.
            elapsed: Elapsed time in seconds since the scenario started.

        Returns:
            ScenarioResult with passed=False if a collision occurred, None otherwise.
        """
        # Fast path: return cached result after first collision without acquiring the lock.
        if self._cached_result is not None:
            return self._cached_result

        if self._sensor is None and not self._closed:
            self._try_attach_sensor(world, elapsed)
        if self._held_frame >= 0 and self._held_until < 0:
            # The first check after prepare(): this tick is the tick loop's
            # first, and an event on it or later is not measured from the
            # held tick, which predates the initial speeds (_usable).  An
            # unreadable frame lets no event be.
            try:
                self._held_until = int(world.get_snapshot().frame)
            except Exception:
                self._held_until = 0

        # The collisions the listener queued, measured here, on the main
        # thread, from the ticks kept before them.
        with self._lock:
            pending = self._pending
            self._pending = []
        for event in pending:
            if self._latch(event):
                break
        if not self._collided:
            self._record_tick(world, elapsed)

        with self._lock:
            if not self._collided:
                return None
            if self._other_is_actor:
                other = f"'{self._other_description()}'"
            else:
                other = "something that is not an actor (map geometry)"
            result = ScenarioResult(
                passed=False,
                message=f"Ego vehicle collided with {other} at {elapsed:.2f}s",
                elapsed_seconds=elapsed,
            )
            self._cached_result = result
        # Stop the listener -- no further callbacks are needed.  Outside the
        # lock: CARLA's stop() may wait for a callback in flight, which takes
        # the lock (_on_collision), and would wait for this thread (#2323).
        if self._sensor is not None and self._listening:
            self._sensor.stop()
            self._listening = False
        return result

    def close(self) -> None:
        """Stop the collision sensor and destroy it, through this handle.

        Only the handle that started a sensor listening can stop it: LibCarla
        keeps whether a sensor listens on the client's handle, not on the
        actor, and a handle of the same sensor taken from
        ``world.get_actors()`` destroys the actor without unsubscribing its
        stream.  The client then keeps that stream's socket, and its streaming
        threads keep reconnecting it to a stream the server no longer has --
        which slowed every later tick (#290), and races the socket's close
        against the client's own until one of them fails with ``close: Bad
        file descriptor`` and the process aborts (#371).  So the runner closes the
        condition at the end of the run, before anything else destroys the
        sensor or reloads the world.

        A sensor already gone (destroyed by someone else, its episode
        reloaded) is let go: LibCarla raises ``RuntimeError`` for it, and
        there is nothing left to release.  The condition attaches no sensor
        after this in the run, and closing it again does nothing; the
        collision it saw stays for the run's report.  :meth:`reset` opens it
        for the next run, which attaches a sensor of its own.
        """
        self._closed = True
        if self._sensor is None:
            return
        sensor: "carla.Actor" = self._sensor
        self._sensor = None
        if self._listening:
            self._listening = False
            try:
                sensor.stop()
            except RuntimeError:
                pass
        try:
            sensor.destroy()
        except RuntimeError:
            pass

    def reset(self) -> None:
        """Forget the collision seen and open the condition again, before a
        run (:meth:`BaseCondition.reset`): the run attaches a sensor of its
        own to its ego.  A sensor still held -- the condition was not closed
        -- is released first, as :meth:`close` does."""
        super().reset()
        self.close()
        with self._lock:
            # An event the old sensor still delivers is stale from here.
            self._generation += 1
            self._collided = False
            self._other_type_id = None
            self._other_is_actor = True
            self._speeds = None
            self._impact = None
            self._pending = []
        self._ego = None
        self._neighbours = []
        self._neighbours_read_at = -math.inf
        self._listed_ids = None
        self._history = []
        self._held_frame = -1
        self._held_until = -1
        self._cached_result = None
        self._last_attach_attempt = -math.inf
        self._closed = False
