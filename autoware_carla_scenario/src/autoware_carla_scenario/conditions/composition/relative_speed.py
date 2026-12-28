"""Relative speed condition for scenario evaluation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional, Union

from ...entity_role import EntityRole
from ...enum_settings import enum_setting
from ...kinematics import (
    AbsoluteVelocity,
    CoordinateFrame,
    RelativeVelocity,
    Vector3,
)
from ...kinematics.walker_motion import WalkerVelocities
from ..base import ScenarioResult, find_actor_by_role_name
from ..entity_existence import find_present_actor_by_role_name
from ..comparison import ComparisonRule, ScalarComparisonRule
from .base import CompositionCondition, entity_axes
from .speed import SpeedDirection

if TYPE_CHECKING:
    import typesafe_carla.carla as carla


class RelativeSpeedCondition(CompositionCondition):
    """Fires when one entity's speed *relative to another* satisfies a rule.

    The measured quantity is ``v_entity - v_reference``, so a negative
    longitudinal value means the subject is slower than the reference and the
    gap between them is opening or closing accordingly.  That sign is why this
    is not the absolute :class:`SpeedCondition` with arithmetic done by the
    author: "the NPC is 5 m/s slower than the ego" is one comparison, not two.

    Longitudinal and lateral components are taken in the **reference** entity's
    frame, which is what OpenSCENARIO's ``RelativeSpeedCondition`` means: the
    question is about the subject as seen from the reference.

    :attr:`SpeedDirection.MAGNITUDE` means something different here than it
    does on :class:`SpeedCondition`, and the difference is not cosmetic.  There
    it is the length of one velocity vector.  Here it is the **difference of
    the two scalar speeds**, ``|v_subject| - |v_reference|``, which is what
    OpenSCENARIO's relative speed is when no direction is named.  The obvious
    alternative -- the length of the velocity *difference* -- answers a
    different question: two cars each doing 10 m/s towards each other have a
    speed difference of 0 and a closing speed of 20, and a condition called
    "relative speed" that reported 20 would fire for a pair that are going
    exactly as fast as each other.

    Being a difference, it is signed: negative means the subject is the slower
    of the two, the same reading the directional components have.

    Args:
        entity_name: ``role_name`` of the subject entity.
        reference_entity_name: ``role_name`` of the entity the speed is
            measured relative to.
        value: Threshold relative speed (m/s).
        rule: Comparison operator.
        direction: Which component to evaluate.  Defaults to
            :attr:`SpeedDirection.MAGNITUDE`, the difference of the two scalar
            speeds; the other two are components of the velocity difference in
            the reference's frame.  All three are signed.
        tolerance: Tolerance for :attr:`ComparisonRule.EQUAL_TO`.
        label: Identifier reported with the result.
    """

    # Declared for the static check (docs/typecheck.md).
    _reference_entity_name: str
    _comparison: ScalarComparisonRule
    _direction: SpeedDirection
    _velocities: WalkerVelocities

    def __init__(
        self,
        entity_name: Union[EntityRole, str],
        reference_entity_name: Union[EntityRole, str],
        value: float,
        rule: ComparisonRule = ComparisonRule.LESS_THAN,
        direction: SpeedDirection = SpeedDirection.MAGNITUDE,
        tolerance: float = 1e-6,
        *,
        label: str,
    ) -> None:
        super().__init__(entity_name=entity_name, label=label)
        # Kept as its string, the one thing every use of it reads.
        self._reference_entity_name = str(reference_entity_name)
        self._comparison = ScalarComparisonRule(
            field="relative_speed", rule=rule, value=value, tolerance=tolerance
        )
        self._direction = enum_setting("direction", SpeedDirection, direction)
        # A walker's velocity, measured from where it stood when last checked
        # -- on the tick before: not across ticks the guards skipped (#4359).
        self._velocities = WalkerVelocities(consecutive=True)

    def close(self) -> None:
        """Forget the walkers measured (the run is over), then close the
        guards (:meth:`CompositionCondition.close`): a condition registered
        once is checked again next run."""
        self._velocities.clear()
        super().close()

    def reset(self) -> None:
        """Forget the walkers measured, then reset the guards
        (:meth:`CompositionCondition.reset`): a repeating action resets its
        *until* for each of its runs, and a walker last read before the
        action stood by would be measured across that wait."""
        self._velocities.clear()
        super().reset()

    def get_details(self) -> dict[str, Any]:
        details = super().get_details()
        details.update(
            {
                "reference_entity_name": str(self._reference_entity_name),
                "value": self._comparison.value,
                "rule": self._comparison.rule.name,
                "direction": self._direction.name,
            }
        )
        return details

    def _measure(self, world: "carla.World", elapsed: float = 0.0) -> Optional[float]:
        """Return the relative speed component, or ``None`` when unknowable.

        A walker's velocity is measured from where it stood when last checked
        (*elapsed* the scenario's time):
        :class:`~...kinematics.walker_motion.WalkerVelocities`.
        """
        assert self._entity_name is not None  # noqa: S101
        entity = find_actor_by_role_name(world, self._entity_name)
        reference = find_present_actor_by_role_name(world, self._reference_entity_name)
        if entity is None or reference is None:
            return None

        # Both read, so each walker is measured from this tick on.
        subject_read = self._velocities.velocity(entity, elapsed)
        reference_read = self._velocities.velocity(reference, elapsed)
        if subject_read is None or reference_read is None:
            return None  # a walker not measured yet
        subject: Vector3 = subject_read
        referenced: Vector3 = reference_read
        subject_velocity = AbsoluteVelocity(subject, CoordinateFrame.CARLA_WORLD)
        reference_velocity = AbsoluteVelocity(referenced, CoordinateFrame.CARLA_WORLD)

        if self._direction == SpeedDirection.MAGNITUDE:
            # The difference of the speeds, not the speed of the difference.
            return subject_velocity.speed() - reference_velocity.speed()

        relative = RelativeVelocity.between(subject_velocity, reference_velocity)

        axes = entity_axes(reference)
        if axes is None:
            return None
        forward_unit, left_unit = axes

        if self._direction == SpeedDirection.LONGITUDINAL:
            return relative.vector.dot(forward_unit)
        return relative.vector.dot(left_unit)

    def _check(self, world: "carla.World", elapsed: float) -> Optional[ScenarioResult]:
        """Return a pass result once the relative speed satisfies the rule."""
        component = self._measure(world, elapsed)
        if component is None:
            return None
        if not self._comparison.satisfied(component):
            return None

        return ScenarioResult(
            passed=True,
            message=(
                f"Entity '{self._entity_name}' speed relative to"
                f" '{self._reference_entity_name}'"
                f" {self._direction.name.lower()}"
                f" ({component:.2f} m/s)"
                f" {self._comparison.rule.text} {self._comparison.value:.2f} m/s"
            ),
            elapsed_seconds=elapsed,
        )
