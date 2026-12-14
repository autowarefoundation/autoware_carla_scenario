"""The original, ROS-free trajectory path for direct CARLA pedal control."""

from __future__ import annotations

import dataclasses
import logging
import math
from typing import TYPE_CHECKING, List, Optional

from ..driver.control import (
    ControlConfig,
    TrajectoryFollower,
    steer_angle,
    steer_command,
)
from ..driver.geometry import Trajectory
from ..utils.powertrain import ChaosPowertrain
from .externally_driven import tire_steering_angle

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

    from ..driver.autoware_lateral import AutowareLateralChain, LateralChainConfig
    from ..driver.base import EgoObservation

logger = logging.getLogger(__name__)


class PedalTracking:
    """Own the pedal follower and optional lateral chain only for VehicleControl runs."""

    def __init__(
        self,
        control_config: ControlConfig | None,
        lateral_config: LateralChainConfig | None,
        dt_s: float,
    ) -> None:
        self._dt_s = dt_s
        self._steer = 0.0
        self._follower = TrajectoryFollower(control_config)
        #: Autoware's lateral chain, when ``driver.lateral.controller`` is ``mpc``.
        self._lateral: Optional["AutowareLateralChain"] = None
        #: Whether this run already logged a non-finite MPC angle it skipped.
        self._warned_steer = False
        if lateral_config is not None and lateral_config.enabled:
            # Imported here: the chain needs scipy, which a pure-pursuit run does not.
            from ..driver.autoware_lateral import AutowareLateralChain  # noqa: PLC0415

            self._lateral = AutowareLateralChain(lateral_config, self._follower.config)

    def reset(self, actor: carla.Actor) -> None:
        """Bind the current vehicle's powertrain and clear both controllers."""
        self._follower.powertrain = ChaosPowertrain.from_physics_control(
            actor.get_physics_control()
        )
        self._follower.reset()
        self._steer = 0.0
        if self._lateral is not None:
            self._lateral.reset()
        self._warned_steer = False

    def submit(self, plan: Trajectory, observation: EgoObservation) -> None:
        """Pass a newly arrived plan to the optional lateral chain."""
        if self._lateral is not None and len(plan):
            self._lateral.submit(
                plan,
                observation.timestamp_us,
                observation.pose,
                observation.speed_mps,
                self._steer,
                float(observation.linear_acceleration[0]),
            )

    def observe(self, actor: "carla.Actor") -> None:
        """The ego's tire angle, rad, positive left: CARLA's front wheels', else
        the angle the last command asked for."""
        if self._lateral is None:
            return
        try:
            angle = tire_steering_angle(actor)
        except Exception:  # noqa: BLE001 - a carried or fake actor has no wheels
            angle = float("nan")
        if math.isfinite(angle):
            self._steer = angle
            return
        steer = float(actor.get_control().steer)
        # CARLA steers positive right; the rig frame is positive left.
        self._steer = -steer_angle(steer, self._follower.config)

    def apply(
        self,
        actor: "carla.Actor",
        observation: EgoObservation,
        plan: Trajectory,
    ) -> None:
        """Track the plan and push the resulting control to CARLA.

        With Autoware's chain, the plan tracked is the trajectory it published
        (its speeds and accelerations too, with the TSO), and the steering is
        the MPC's, from the measured tire angle.  Until the chain has
        published its first plan, a moving ego tracks the policy's own (in the same
        local frame), so a spawn at speed is not braked; one at rest is held.
        """
        now_us = observation.timestamp_us
        velocities: Optional[List[float]] = None
        accelerations: Optional[List[float]] = None
        chain = self._lateral
        if chain is not None:
            published = chain.published(now_us)
            if published is None:
                moving = (
                    abs(observation.speed_mps)
                    > self._follower.config.stopped_state_entry_vel
                )
                if not moving:
                    plan = Trajectory.empty()
            else:
                plan = published.trajectory
                velocities = published.velocities
                accelerations = published.accelerations
        self._follower.follow_wheel_grip(actor)
        command = self._follower.step(
            plan,
            observation.pose,
            observation.speed_mps,
            self._dt_s,
            yaw_rate_rps=float(observation.angular_velocity[2]),
            now_us=now_us,
            gear=int(actor.get_control().gear),
            plan_velocities_mps=velocities,
            plan_accelerations_mps2=accelerations,
        )
        if chain is not None:
            angle = chain.step(
                now_us, observation.pose, observation.speed_mps, self._steer
            )
            if angle is not None and math.isfinite(angle):
                # Rig frame positive left; CARLA steers positive right.
                command = dataclasses.replace(
                    command, steer=-steer_command(angle, self._follower.config)
                )
            elif angle is not None and not self._warned_steer:
                self._warned_steer = True
                logger.warning(
                    "The MPC's steering angle at %d us is not finite; the ego "
                    "steers by pure pursuit instead (logged once a run)",
                    now_us,
                )
        actor.apply_control(command.to_carla_control())
