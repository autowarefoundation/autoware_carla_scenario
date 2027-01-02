"""Base class for composition conditions."""

from __future__ import annotations

from abc import abstractmethod
from enum import Enum, auto
from typing import TYPE_CHECKING, Any, Optional, Union

from ...entity_role import EntityRole
from ...kinematics import Vector3
from ..base import BaseCondition, ScenarioResult
from ..entity_existence import EntityExistenceCondition

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

_NEAR_ZERO_THRESHOLD = 1e-12
"""Magnitude below which a forward vector is considered degenerate."""


class DistanceCoordinateSystem(Enum):
    """Which frame a distance between two entities is measured in.

    OpenSCENARIO carries this on ``RelativeDistanceCondition``,
    ``TimeHeadwayCondition`` and ``TimeToCollisionCondition`` alike, and the
    two values are genuinely different measurements rather than two spellings
    of one.

    Attributes:
        ENTITY: The straight-line separation in the world frame -- on a
            curve, the chord.  A directional measure projects it onto a
            direction belonging to the subject: a longitudinal or lateral
            distance along or across its heading, a headway along its
            direction of travel.  The default, so a document written before
            this existed keeps its meaning.
        LANE: The distance *along the road*, which is the gap a driver would
            describe.  Follows the chain of connected roads between the two, a
            junction's connecting roads included; where several chains reach
            the target the shortest answers -- see
            :mod:`autoware_carla_scenario.coordinate.lane_distance`.  A lateral
            distance of :class:`~.entity_distance.EntityDistanceCondition` is
            instead how far the target is across the subject's lane, on the
            Lanelet2 map, and only where every lanelet either may be on agrees
            (none where lanelets overlap and disagree).  Needs a loaded map.
            Measured from an entity that has been assigned a route -- a
            road user moved along a path -- both are measured along that
            route instead, where the target is abreast of it:
            OpenSCENARIO's helping route, ``assignedRoute``
            (:mod:`autoware_carla_scenario.coordinate.assigned_route`), which
            says which way through a junction the subject goes.
        ROUTE: Along and across the scenario's route: a longitudinal
            distance is the difference of the two route s (where each
            projects onto the route's reference line), a lateral one of
            their offsets from that line.  Both follow the route through a
            turn, where the subject's own axes still point down the road it
            is leaving.  Longitudinal and lateral distances of
            :class:`~.entity_distance.EntityDistanceCondition` only; needs the
            scenario's route.  OpenSCENARIO's ``trajectory`` coordinate
            system, the route standing for the trajectory.

    The two agree on a straight road and part company on a curve, where the
    entity frame reads short, and a projection shorter still.  For a
    leader 20 m ahead along the lane (an arc *L* on radius *R*), the chord
    (``2 * R * sin(L / (2 * R))``: a Euclidean distance, a TTC's range) is
    19.9 m at a 50 m radius, 19.5 m at 25 m and 18.6 m at 15 m; the projection
    onto the heading (``R * sin(L / R)``: a headway, a longitudinal distance)
    is 19.5 m, 17.9 m and 14.6 m.  Past a half turn (an arc of ``pi * R`` or
    more) the projection changes sign, and so does a TTC's closing speed,
    which is taken along the chord: a headway and a TTC both stop firing for a
    leader that is ahead along the lane.  A longitudinal distance takes the
    magnitude and does not.  Short of a half turn the closing speed falls by a
    factor of ``cos(L / (2 * R))``, faster than the range, so a TTC reads long.
    """

    ENTITY = auto()
    LANE = auto()
    ROUTE = auto()


def entity_axes(actor: "carla.Actor") -> Optional[tuple[Vector3, Vector3]]:
    """Return *actor*'s ``(forward, left)`` unit vectors in the ground plane.

    Both are flattened to z = 0: a condition that decomposes a velocity or an
    acceleration into longitudinal and lateral parts is asking about the road,
    and a pitched vehicle on a slope should not leak that pitch into either
    component.

    Left is derived from forward rather than read off the transform, so the two
    axes cannot disagree.  CARLA's world frame is left-handed, so rotating
    ``(fx, fy)`` by 90 degrees gives ``(fy, -fx)``.

    Returns:
        The pair, or ``None`` when the forward vector is degenerate -- which a
        caller must report as "cannot evaluate" rather than as a zero
        component, because the two mean different things to an assertion.
    """
    carla_forward: carla.Vector3D = actor.get_transform().get_forward_vector()
    forward = Vector3(carla_forward.x, carla_forward.y, 0.0)
    magnitude = forward.magnitude()
    if magnitude < _NEAR_ZERO_THRESHOLD:
        return None
    forward_unit = forward / magnitude
    return forward_unit, Vector3(forward_unit.y, -forward_unit.x, 0.0)


def actor_id(actor: "carla.Actor") -> Optional[int]:
    """*actor*'s id, or ``None`` for one with none to tell it by (a test
    double)."""
    found = getattr(actor, "id", None)
    if not isinstance(found, int) or isinstance(found, bool):
        return None
    return found


class CompositionCondition(BaseCondition):
    """Base class for conditions composed from other conditions.

    :meth:`check` evaluates guards and prerequisites in order:

    1. **Entity existence guard** — when *entity_name* is provided, the
       entity must be present in the scene.  If the entity is absent the
       condition returns ``None``.
    2. **Child condition** — when *child* is provided it must have fired
       (returned ``ScenarioResult(passed=True)``).  If the child has not yet
       fired the condition returns ``None``.  The child is checked on every
       tick, even while the entity is absent, so a stateful child keeps its
       state current.
    3. **Subclass logic** — :meth:`_check` is called only after both guards
       pass.

    Leaf composition conditions (e.g. :class:`SpeedCondition`) have no child:
    they pass their entity's name, so the entity guard applies to them too,
    and implement the rest of their logic in :meth:`_check`.  Conditions built
    on a child (:class:`StandstillCondition`, :class:`TemporaryStopCondition`)
    pass both.

    Args:
        child: An optional child condition that must be satisfied before
            :meth:`_check` is evaluated.  Typically an
            :class:`AndCondition` or :class:`OrCondition` combining
            multiple sub-conditions.
        entity_name: When provided, an :class:`EntityExistenceCondition`
            is constructed internally and used as a guard.  :meth:`check`
            returns ``None`` immediately if the entity is absent.
            Accepts both :class:`EntityRole` and plain ``str``.
    """

    # Declared for the static check (docs/typecheck.md).
    _child: Optional[BaseCondition]
    _entity_name: Optional[str]
    _entity_existence: Optional[EntityExistenceCondition]

    def __init__(
        self,
        child: BaseCondition | None = None,
        entity_name: Union[EntityRole, str] | None = None,
        *,
        label: str,
    ) -> None:
        super().__init__(label=label)
        self._child = child
        # Kept as its string, the one thing every use of it reads.
        self._entity_name = str(entity_name) if entity_name is not None else None
        self._entity_existence = (
            EntityExistenceCondition(
                entity_name, label=f"{label}_entity_exists", quiet=True
            )
            if entity_name is not None
            else None
        )

    def prepare(self, world: "carla.World") -> None:
        """Prepare the child and the entity guard (:meth:`BaseCondition.prepare`)."""
        if self._child is not None:
            self._child.prepare(world)
        if self._entity_existence is not None:
            guard: EntityExistenceCondition = self._entity_existence
            guard.prepare(world)

    def close(self) -> None:
        """Close the child and the entity guard (:meth:`BaseCondition.close`)."""
        if self._child is not None:
            child: BaseCondition = self._child
            child.close()
        if self._entity_existence is not None:
            guard: EntityExistenceCondition = self._entity_existence
            guard.close()

    def reset(self) -> None:
        """Reset the child and the entity guard (:meth:`BaseCondition.reset`)."""
        super().reset()
        if self._child is not None:
            child: BaseCondition = self._child
            child.reset()
        if self._entity_existence is not None:
            guard: EntityExistenceCondition = self._entity_existence
            guard.reset()

    def get_details(self) -> dict[str, Any]:
        details: dict[str, Any] = {}
        if self._entity_name is not None:
            details["entity_name"] = str(self._entity_name)
        if self._child is not None:
            details["child"] = self._child.to_summary_dict()
        return details

    def check(self, world: "carla.World", elapsed: float) -> Optional[ScenarioResult]:
        """Evaluate entity existence and the child, then delegate to :meth:`_check`.

        The child is checked on every tick, even while the entity is absent,
        so a stateful child (a :class:`PersistentCondition` timer) sees the
        ticks on which it does not hold.  Returns ``None`` when the entity is
        absent or the child exists but has not fired.
        """
        entity_absent = False
        if self._entity_existence is not None:
            existence_result = self._entity_existence.check(world, elapsed)
            # A result means the entity is absent.
            entity_absent = existence_result is not None

        child_fired = True
        if self._child is not None:
            result = self._child.check(world, elapsed)
            child_fired = result is not None and result.passed

        if entity_absent or not child_fired:
            return None

        return self._check(world, elapsed)

    @abstractmethod
    def _check(self, world: "carla.World", elapsed: float) -> Optional[ScenarioResult]:
        """Subclass-specific check logic, called after all guards pass."""
        ...
