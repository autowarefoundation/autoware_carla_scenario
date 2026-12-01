"""Collision-based scenario fail condition using CARLA sensor.other.collision."""

from __future__ import annotations

import enum
import math
import threading
from typing import Any, ClassVar, Optional, Union

import typesafe_carla.carla as carla

from ..constants import EGO_ROLE_NAME
from ..entity_role import EntityRole, _role_name, canonical_role_name
from .base import BaseCondition, ScenarioResult
from ..failure import FailureCategory
from ..impact import MPS_TO_KMH, ImpactMeasurement, measure_impact
from ..utils.polygon import ground_box

__all__ = ["CollisionCondition", "CollisionTargetType"]

#: What the details and the message name when the other side of the collision
#: is not an actor (``CollisionEvent.other_actor`` is ``None``).
_NOT_AN_ACTOR = "not an actor"

#: The speeds a collision event measures (:meth:`CollisionCondition._read_speeds`):
#: the ego's, the other's, and the ego's relative to it along its own axis
#: (m/s).
_Speeds = tuple[float, float, float]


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
        VEHICLE: Cars, vans, motorcycles.
        PEDESTRIAN: Walkers.
        STATIC: Street furniture, barriers, props: actors whose blueprint id
            starts ``static.``.  Map geometry (a wall, a kerb) is no actor,
            so it is not of this class, nor of any but ``ANY``.
    """

    ANY = ""
    VEHICLE = "vehicle."
    PEDESTRIAN = "walker."
    STATIC = "static."

    def matches(self, type_id: Optional[str]) -> bool:
        """Whether a CARLA blueprint id belongs to this class."""
        if self is CollisionTargetType.ANY:
            return True
        if type_id is None:
            return False
        return type_id.startswith(self.value)


class CollisionCondition(BaseCondition):
    """Fail condition that triggers when the ego vehicle collides with anything.

    Uses the CARLA ``sensor.other.collision`` sensor attached to the ego vehicle
    (identified by ``role_name == EGO_ROLE_NAME``).  The sensor is attached lazily on the
    first call to :meth:`check` so that it works even when the ego vehicle is
    spawned after the condition is registered.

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

    The collision it latches is measured as it happens, from the ego and the
    other actor the event names (:mod:`autoware_carla_scenario.impact`), and
    its details say what it found -- Euro NCAP's impact measurements:

    * ``ego_speed_mps`` and ``ego_speed_kmh``: the ego's speed (*Vimpact*);
    * ``other_speed_mps`` and ``other_speed_kmh``: the other actor's;
    * ``relative_speed_mps`` and ``relative_speed_kmh``: the ego's velocity
      along its own axis less the other's along it (*Vrel_impact*), negative
      when the other runs into the ego from behind faster than it goes;
    * ``impact_face``: the face of the ego hit, ``front``, ``rear``,
      ``left`` or ``right``;
    * ``impact_location_pct``: Euro NCAP's impact location, across the ego's
      width from its right edge (``0``) to its left (``100``) on the front or
      the rear, along its length from its rear (``0``) to its front
      (``100``) on a side; and ``impact_lateral_pct`` and
      ``impact_longitudinal_pct``, the point both ways.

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
        min_relative_speed_kmh: Ignore a collision whose relative speed
            (``relative_speed_kmh`` above, either way: its magnitude) is
            below this, in km/h: "fail on an impact faster than 10 km/h".
            Such a collision does not consume the latch, as one below
            *min_impulse* does not.  A collision that cannot be measured
            counts.  Defaults to ``0.0``: every collision counts.

    Raises:
        ValueError: If *min_impulse* is negative or not finite.
        ValueError: If *min_relative_speed_kmh* is negative or not finite.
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
        if target is not None and target_type is not CollisionTargetType.ANY:
            raise ValueError(
                "give a collision condition a target entity or a target type, "
                "not both"
            )
        super().__init__(label=label)
        # A NaN slips past ``< 0`` and an infinity past every collision:
        # either way the condition never fires (#1501).
        if not math.isfinite(min_impulse) or min_impulse < 0.0:
            raise ValueError("min_impulse must be non-negative and finite")
        self._min_impulse = float(min_impulse)
        if not math.isfinite(min_relative_speed_kmh) or min_relative_speed_kmh < 0.0:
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
                ego_speed, other_speed, relative = speeds
                details["ego_speed_mps"] = ego_speed
                details["ego_speed_kmh"] = ego_speed * MPS_TO_KMH
                details["other_speed_mps"] = other_speed
                details["other_speed_kmh"] = other_speed * MPS_TO_KMH
                details["relative_speed_mps"] = relative
                details["relative_speed_kmh"] = relative * MPS_TO_KMH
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

        CARLA calls the listener from its own thread; the transforms and
        velocities read here are those of the client's last snapshot, the
        frame of the collision or the one before it.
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
        return (math.hypot(vx, vy), math.hypot(other_vx, other_vy), relative)

    @staticmethod
    def _locate(
        ego: "carla.Actor", other: "carla.Actor"
    ) -> Optional[ImpactMeasurement]:
        """Where *other* hit *ego* (:func:`~autoware_carla_scenario.impact.measure_impact`),
        ``None`` when an actor cannot be read."""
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
        return self._target_type.matches(other.type_id)

    def _on_collision(
        self, event: "carla.CollisionEvent", generation: Optional[int] = None
    ) -> None:
        """Callback invoked by CARLA when a collision event occurs.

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
            # Annotated, so Codon unwraps its Optional (docs/typecheck.md).
            actor: "carla.Actor" = other
            if not self._wanted(actor):
                return
            type_id = actor.type_id
        speeds: Optional[_Speeds] = None
        impact: Optional[ImpactMeasurement] = None
        on_event = self._event_ego(event)
        if on_event is not None:
            # Annotated, so Codon unwraps its Optional (docs/typecheck.md).
            ego: "carla.Actor" = on_event
            speeds = self._read_speeds(ego, other)
            if other is not None:
                hit: "carla.Actor" = other
                impact = self._locate(ego, hit)
        if speeds is not None and self._min_relative_speed_kmh > 0.0:
            measured: _Speeds = speeds
            # An impact too slow to count, either way: not latched.
            if abs(measured[2]) * MPS_TO_KMH < self._min_relative_speed_kmh:
                return
        with self._lock:
            if generation is not None and generation != self._generation:
                return
            if not self._collided:
                self._collided = True
                self._other_is_actor = other is not None
                self._other_type_id = type_id
                self._speeds = speeds
                self._impact = impact

    def _on_sensor_data(
        self,
        data: Union["carla.CollisionEvent", "carla.SensorData"],
        generation: Optional[int] = None,
    ) -> None:
        """The sensor's listener: hands the collision event to :meth:`_on_collision`.

        CARLA's Python API, and typesafe_carla's CPython package, call it with
        the ``carla.CollisionEvent`` itself.  typesafe_carla's Codon library
        calls it with the ``carla.SensorData``, which ``as_collision()`` turns
        into the event; the static check sees that branch, and Python, whose
        ``CollisionEvent`` has no ``as_collision``, never takes it.
        *generation* is the listener's (:meth:`_on_collision`).
        """
        if hasattr(data, "as_collision"):
            self._on_collision(data.as_collision(), generation)
        else:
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
        self._sensor = sensor
        with self._lock:
            generation = self._generation
        sensor.listen(lambda data: self._on_sensor_data(data, generation))
        self._listening = True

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
        # Annotated, so Codon unwraps the Optional (docs/typecheck.md).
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
        self._cached_result = None
        self._last_attach_attempt = -math.inf
        self._closed = False
