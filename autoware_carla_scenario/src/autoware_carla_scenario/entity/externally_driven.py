"""The base of every ego that something other than the TrafficManager drives.

The ego entities split along one line: who drives.
:class:`~autoware_carla_scenario.entity.ego.EgoVehicle` itself is driven by the
run's traffic backend (the TrafficManager by default); every other ego is driven
by a stack of its own -- Autoware, an external driver policy, ROS 2 nodes, the
ECUs of a HILS bench -- and those share everything that follows from that,
which lives here:

* :attr:`use_autopilot` is ``False``, so the runner never puts the actor under
  the TrafficManager;
* a TrafficManager manoeuvre asked of it (a lane change, a desired speed, a
  turn) is refused and logged rather than delegated to a backend that is not
  driving it;
* it can ask to end the run (:meth:`_terminate`), with a reason.

The hierarchy::

    EgoVehicle                      driven by the traffic backend
    └── ExternallyDrivenEgo         driven by a stack of its own
        ├── CarlaDriverEntity       (an egodriver policy over gRPC)
        ├── Ros2EgoEntity           (ROS 2 nodes over DDS)
        ├── HilsEgoEntity           (ECUs under test, through the HILS bridge)
        └── BridgedEgoEntity        (a stack that reaches the AutowareBridge)
            └── AutowareEgoEntity   (Autoware through autoware_carla_interface)
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Any, List, Optional, Sequence

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

    from ..coordinate import CarlaWorldPose, GroundProjectionConfig, Lanelet2Pose
    from ..traffic.base import LaneChangeDirection, TurnDirection

from ..utils.vehicles import apply_control_after_ackermann, as_vehicle
from .ego import EgoVehicle

logger = logging.getLogger(__name__)

__all__ = ["ExternallyDrivenEgo", "tire_steering_angle"]


class ExternallyDrivenEgo(EgoVehicle):
    """Ego vehicle driven by a stack of its own rather than the TrafficManager.

    Subclasses set :attr:`stack_name` to name that stack in what they log, and
    call :meth:`_terminate` when it fails in a way the run cannot recover from.
    """

    #: Something else drives; TrafficManager must keep its hands off this actor.
    use_autopilot: bool = False

    #: The stack that drives this ego, as its messages name it: "the
    #: Autoware stack", "the driver policy stack".
    stack_name: str = "external"

    #: Whether the stack is told of the other road users by the framework
    #: (CARLA's ground truth) rather than perceiving them itself: what a
    #: :class:`~autoware_carla_scenario.actions.PerceptionFaultInjectionAction`
    #: alters, and refuses to act on when it is not.
    road_users_from_framework: bool = False

    _termination_requested: bool
    _termination_reason: Optional[str]
    #: Whether the last command applied to the vehicle was an Ackermann one,
    #: so that the next vehicle control must not be dropped as unchanged
    #: (:func:`~autoware_carla_scenario.utils.vehicles.apply_control_after_ackermann`).
    #: Kept across a retried scenario's attempts: the vehicle is the same.
    _after_ackermann: bool

    def __init__(self) -> None:
        super().__init__()
        self._termination_requested = False
        self._termination_reason = None
        self._after_ackermann = False

    # ------------------------------------------------------------------
    # Control
    # ------------------------------------------------------------------

    def _send_control(
        self, actor: "carla.Actor", control: "carla.VehicleControl"
    ) -> None:
        """Apply a vehicle control, which reaches CARLA after an Ackermann one."""
        if self._after_ackermann:
            apply_control_after_ackermann(actor, control)
            self._after_ackermann = False
        else:
            as_vehicle(actor).apply_control(control)

    def _send_ackermann_control(
        self, actor: "carla.Actor", control: "carla.VehicleAckermannControl"
    ) -> None:
        """Apply an Ackermann control (see :meth:`_send_control`)."""
        as_vehicle(actor).apply_ackermann_control(control)
        self._after_ackermann = True

    # ------------------------------------------------------------------
    # Termination
    # ------------------------------------------------------------------

    @property
    def termination_requested(self) -> bool:
        """Whether the stack driving this ego asked, or failed, to end the run."""
        return self._termination_requested

    @property
    def termination_reason(self) -> Optional[str]:
        """Why the run is to end, once :attr:`termination_requested`."""
        return self._termination_reason

    def _terminate(self, reason: str) -> None:
        """Ask the runner to end the scenario, for *reason*."""
        logger.warning("%s - requesting termination", reason)
        self._termination_reason = reason
        self._termination_requested = True

    def _reset_termination(self) -> None:
        """Forget a request from an earlier attempt of a retried scenario."""
        self._termination_requested = False
        self._termination_reason = None

    def route_to(
        self,
        world: "carla.World",
        goal: "Lanelet2Pose",
        *,
        initial_pose: "Optional[CarlaWorldPose]" = None,
        ground_projection: "Optional[GroundProjectionConfig]" = None,
        waypoints: "Sequence[Lanelet2Pose]" = (),
    ) -> None:
        """Take no route: the stack driving this ego goes where it goes.

        A no-op, as it is for an external control policy, which takes no
        destination; a stack that does plan one (see
        :class:`~autoware_carla_scenario.entity.bridged_ego.BridgedEgoEntity`)
        overrides this in turn.
        """

    # ------------------------------------------------------------------
    # Manoeuvres
    # ------------------------------------------------------------------

    def change_lane(
        self,
        world: "carla.World",
        direction: "LaneChangeDirection",
        start_after_m: float = 0.0,
        lane_change_length_m: float = 0.0,
    ) -> bool:
        """Refuse a TrafficManager manoeuvre: nothing here is driven by it.

        The stack driving this ego plans its own manoeuvres; one forced through
        the TrafficManager would do nothing, or be overwritten by the next
        control the stack applies.

        Returns:
            ``False``: refused (:meth:`TrafficBackend.change_lane`).
        """
        self._refuse(
            "a lane change was asked for", "forcing one there would do nothing"
        )
        return False

    def set_desired_speed(self, world: "carla.World", speed_kmh: float) -> None:
        """Refuse a TrafficManager speed: nothing here is driven by it.

        A desired speed set on the TrafficManager would be ignored -- the
        runner passes this ego in ``skip_actor_ids`` precisely so the
        TrafficManager does not touch it -- while the action reported progress
        and completion, which is worse than refusing.
        """
        self._refuse(
            "a speed was set",
            "the command would go to an actor it does not control",
        )

    def turn_at_junction(
        self, world: "carla.World", direction: "TurnDirection", **kwargs: Any
    ) -> None:
        """Refuse a TrafficManager route: nothing here is driven by it."""
        self._refuse("a turn was asked for", "setting a route there would do nothing")

    def follow_route(self, world: "carla.World", stops: List["Lanelet2Pose"]) -> None:
        """Refuse a TrafficManager route: nothing here is driven by it."""
        self._refuse("a route was set", "setting it there would do nothing")

    def resume_traffic(self, world: "carla.World") -> None:
        """Refuse to hand this ego to the traffic backend: its stack drives it.

        A backend told to drive it again would put it on the TrafficManager's
        autopilot, or have SUMO drive it, against the stack driving it.
        """
        self._refuse("traffic was to resume", "it would take the ego from its stack")

    def _refuse(self, request: str, consequence: str) -> None:
        """Log that *request* was refused, and why it would have done nothing."""
        logger.warning(
            "%s: %s, but this entity is not driven by the TrafficManager, so %s. "
            "That is left to the %s stack.",
            type(self).__name__,
            request,
            consequence,
            self.stack_name,
        )


def tire_steering_angle(actor: "carla.Actor") -> float:
    """The front tyres' angle, radians, positive to the left (Autoware's): what
    an externally driven ego reports of *actor*'s steering."""
    import typesafe_carla.carla as _carla  # noqa: PLC0415

    wheels = _carla.VehicleWheelLocation
    left = float(actor.get_wheel_steer_angle(wheels.FL_Wheel))
    right = float(actor.get_wheel_steer_angle(wheels.FR_Wheel))
    # CARLA reports degrees, positive to the right.
    return -math.radians(0.5 * (left + right))
