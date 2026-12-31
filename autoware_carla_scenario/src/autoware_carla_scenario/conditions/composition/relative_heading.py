"""Relative-heading condition: how far an entity points away from a lane."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Optional, Union

from ...coordinate.poses import CarlaWorldPose, Lanelet2Pose
from ...coordinate.transform import to_carla_world, to_lanelet2
from ...entity_role import EntityRole
from ...kinematics.angle import normalize_angle_rad
from ..base import ScenarioResult, find_actor_by_role_name
from ..comparison import ComparisonRule, ScalarComparisonRule
from .base import CompositionCondition
from ...number_settings import is_finite

if TYPE_CHECKING:
    import typesafe_carla.carla as carla


class RelativeHeadingCondition(CompositionCondition):
    """The angle between an entity's heading and a lane's direction.

    The angle is in radians, from 0 (pointing along the lane) to pi (pointing
    against it), the same either side: whether the entity turns left or right
    of the lane is not told apart.  It is scenario_simulator_v2's
    ``RelativeHeadingCondition``, which a scenario reads to ask whether a
    vehicle has straightened up on a lane.

    The lane is either:

    * the lane the entity is on, with *lanelet_id* ``None``: the lanelet
      nearest to it, as :func:`~...coordinate.transform.to_lanelet2` reads
      the lanelet under a pose, at the point the entity projects to; or
    * the direction of lanelet *lanelet_id* at arc length *s*, wherever the
      entity is.

    An :class:`EntityExistenceCondition` guard ensures the entity is present
    before the angle is measured.

    Args:
        entity_name: The ``role_name`` attribute of the actor to track.
        value: The angle the rule compares against, in radians.
        rule: The comparison operator.
        lanelet_id: The lanelet whose direction is read, or ``None`` for the
            lane the entity is on.
        s: Where along *lanelet_id* its direction is read, in metres from its
            start.  Ignored without a lanelet.
        tolerance: Tolerance for an ``EQUAL_TO`` rule, in radians.
        label: Human-readable name for the condition.

    Raises:
        ValueError: If *value*, *s* or *tolerance* is not finite.
    """

    # Declared for the static check (docs/typecheck.md).
    _comparison: ScalarComparisonRule
    _lanelet_id: Optional[int]
    _s: float

    def __init__(
        self,
        entity_name: Union[EntityRole, str],
        value: float,
        rule: ComparisonRule,
        lanelet_id: Optional[int] = None,
        s: float = 0.0,
        tolerance: float = 1e-6,
        *,
        label: str,
    ) -> None:
        if not is_finite(s):
            raise ValueError("s must be finite")
        super().__init__(entity_name=entity_name, label=label)
        self._comparison = ScalarComparisonRule(
            field="heading", rule=rule, value=value, tolerance=tolerance
        )
        self._lanelet_id = None if lanelet_id is None else int(lanelet_id)
        self._s = float(s)
        #: The lane's yaw at (lanelet_id, s), read once: it does not move.
        self._lane_yaw: Optional[float] = None

    def get_details(self) -> dict[str, Any]:
        details = super().get_details()
        details.update(
            {
                "lanelet_id": self._lanelet_id,
                "s": self._s if self._lanelet_id is not None else None,
                "rule": self._comparison.to_dict(),
            }
        )
        return details

    def relative_heading(self, pose: CarlaWorldPose) -> float:
        """The angle, in radians in [0, pi], between *pose* and the lane."""
        if self._lanelet_id is None:
            return abs(normalize_angle_rad(to_lanelet2(pose).heading))
        if self._lane_yaw is None:
            self._lane_yaw = to_carla_world(
                Lanelet2Pose(lanelet_id=self._lanelet_id, s=self._s)
            ).yaw
        # CARLA yaws are in degrees; their difference is the same angle in
        # either handedness, and only its size is read.
        return abs(normalize_angle_rad(math.radians(pose.yaw - self._lane_yaw)))

    def _check(self, world: "carla.World", elapsed: float) -> Optional[ScenarioResult]:
        """Return a pass result while the angle satisfies the rule.

        Args:
            world: The CARLA world instance.
            elapsed: Elapsed time in seconds since the scenario started.

        Returns:
            :class:`ScenarioResult` with ``passed=True`` while the rule holds,
            ``None`` otherwise.
        """
        assert self._entity_name is not None
        entity = find_actor_by_role_name(world, self._entity_name)
        if entity is None:
            return None
        pose = CarlaWorldPose.from_carla_transform(entity.get_transform())
        angle = self.relative_heading(pose)
        if not self._comparison.satisfied(angle):
            return None
        lane = (
            "its lane"
            if self._lanelet_id is None
            else f"lanelet {self._lanelet_id} at s={self._s:.1f}"
        )
        return ScenarioResult(
            passed=True,
            message=(
                f"Entity '{self._entity_name}' heads {angle:.3f} rad off {lane}"
                f" ({self._comparison.rule.name} {self._comparison.value}) at"
                f" {elapsed:.2f}s"
            ),
            elapsed_seconds=elapsed,
        )
