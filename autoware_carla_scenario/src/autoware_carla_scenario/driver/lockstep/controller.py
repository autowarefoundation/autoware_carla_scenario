"""Run the Autoware trajectory follower component on a T4Scene clock."""

from __future__ import annotations

import math
from numbers import Real
from pathlib import Path
from uuid import uuid4

import yaml
from autoware_adapi_v1_msgs.msg import OperationModeState
from autoware_control_msgs.msg import Control
from autoware_testing.planning import (
    ComponentConfig,
    PlannerAdapter,
    PlannerConfig,
    PlanningInput,
    TopicSpec,
)
from autoware_vehicle_msgs.msg import SteeringReport
from t4scene import ControlOutput, T4Scene
from t4scene.data.array_ops import to_numpy
from t4scene_ros import feedback, from_control
from t4scene_ros import stamp as ros_time

from .reference import Reference, reference_trajectory, world_pose


def _number(value: object, name: str, *, allow_zero: bool = False) -> float:
    """Reject missing, non-finite and out-of-range YAML values before starting ROS."""
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
    ):
        raise ValueError(f"{name} must be a finite number")
    if value < 0 or (not allow_zero and value == 0):
        constraint = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be {constraint}")
    return float(value)


def _configuration(paths, period_s, domain_id):
    """Use private component topics and keep the simulated clock off the global /clock."""
    namespace = f"/t4scene/run_{uuid4().hex}"
    root = namespace + "/controller"
    clock = namespace + "/clock"
    component = ComponentConfig(
        package="autoware_trajectory_follower_node",
        plugin="autoware::motion::control::trajectory_follower_node::Controller",
        name="controller",
        namespace=namespace,
        executor="control",
        parameter_files=paths,
        parameters={
            "ctrl_period": period_s,
            "enable_slope_compensation": False,
            "lateral_controller_mode": "mpc",
            "longitudinal_controller_mode": "pid",
        },
        remappings={"/clock": clock},
        use_intra_process_comms=False,
    )
    return PlannerConfig(
        components=[component],
        execution_order=["control"],
        domain_id=domain_id,
        clock_topic=clock,
        inputs={
            "odometry": root + "/input/current_odometry",
            "acceleration": root + "/input/current_accel",
            "trajectory": root + "/input/reference_trajectory",
        },
        extra_inputs={
            "steering": TopicSpec(root + "/input/current_steering", SteeringReport),
            "mode": TopicSpec(
                root + "/input/current_operation_mode",
                OperationModeState,
                transient_local=True,
            ),
        },
        extra_outputs={
            "command": TopicSpec(
                root + "/output/control_cmd", Control, transient_local=True
            )
        },
    )


class T4SceneController:
    """One component and one default rclcpp context per active rollout process."""

    def __init__(
        self,
        params_dir,
        controller_files,
        *,
        control_period_s=None,
        wheel_base_atol_m=0.05,
        domain_id=None,
    ):
        self._tolerance = _number(
            wheel_base_atol_m, "wheel_base_atol_m", allow_zero=True
        )
        if isinstance(controller_files, (str, bytes)):
            raise ValueError("controller_files must be a sequence of file names")
        paths = [Path(params_dir) / name for name in controller_files]
        if not paths:
            raise ValueError(
                "controller_files must name the Autoware controller parameters"
            )
        params = {}
        for path in paths:
            try:
                params.update(
                    yaml.safe_load(path.read_text())["/**"]["ros__parameters"]
                )
            except (KeyError, TypeError, ValueError, yaml.YAMLError) as exc:
                raise ValueError(f"Expected /** ROS parameters in {path}") from exc
        if control_period_s is None:
            period = _number(params.get("ctrl_period"), "ctrl_period")
        else:
            period = _number(control_period_s, "control_period_s")
        self.period_ns = round(period * 1e9)
        if self.period_ns < 1:
            raise ValueError("the control period must be at least 1 ns")
        self._wheel_base = _number(params.get("wheel_base"), "wheel_base")
        self._previous_ns = None
        self._reference = None
        self._adapter = PlannerAdapter(
            _configuration(paths, self.period_ns / 1e9, domain_id)
        )
        try:
            self._adapter.start()
        except BaseException:
            self.close()
            raise

    def close(self):
        """Unload the component before closing the ROS context."""
        if self._adapter is not None:
            self._adapter.close()
            self._adapter = None
            self._reference = None

    def _feedback(self, scene: T4Scene, now: int):
        """Check the control period and wheel base before converting current ego measurements."""
        if self._previous_ns is not None and now - self._previous_ns != self.period_ns:
            raise ValueError(
                f"T4SceneController expected a {self.period_ns} ns control tick, "
                f"got {now - self._previous_ns} ns"
            )
        ego = to_numpy(scene.current_frame.ego_status, detach=True, copy_arrays=False)
        if ego is None or ego.ego_shape is None or ego.ego_shape.wheel_base is None:
            raise ValueError("T4SceneController needs the simulated ego's wheel base")
        wheel_base = ego.ego_shape.wheel_base
        if (
            not math.isfinite(wheel_base)
            or abs(wheel_base - self._wheel_base) > self._tolerance
        ):
            raise ValueError(
                f"T4SceneController parameters have wheel base {self._wheel_base} m, "
                f"but the simulated ego has {wheel_base} m"
            )
        return feedback(ego, world_pose(scene), now)

    def control(self, scene: T4Scene, reference: Reference) -> ControlOutput:
        """Publish each plan once and accept only this timer tick's command."""
        if self._adapter is None:
            raise RuntimeError("T4SceneController is closed")
        now = int(scene.timestamps_ns[scene.current_index])
        plan = reference.plan
        horizon_ns = int(plan.poses.shape[1]) * int(plan.interval_ns)
        if not 0 <= now - int(plan.timestamp_ns) <= horizon_ns:
            raise ValueError("the control tick falls outside the reference trajectory")
        odom, steering, accel = self._feedback(scene, now)
        stamp = odom.header.stamp
        inputs = PlanningInput(
            stamp=stamp, odometry=odom, acceleration=accel, extra={"steering": steering}
        )
        if reference is not self._reference:
            inputs.trajectory = reference_trajectory(reference)
        if self._previous_ns is None:
            # Humble may fire the timer twice on a jump of several periods.
            # Drain overdue callbacks before the component sees any vehicle input.
            if now > self.period_ns:
                warmup = self._adapter.tick(
                    PlanningInput(stamp=ros_time(now - self.period_ns))
                )
                if warmup.updated("command"):
                    raise RuntimeError(
                        "Controller published before receiving its first input"
                    )
            inputs.extra["mode"] = OperationModeState(
                stamp=stamp,
                mode=OperationModeState.AUTONOMOUS,
                is_autoware_control_enabled=True,
            )
        result = self._adapter.tick(inputs)
        if not result.updated("command"):
            raise RuntimeError(f"Controller node published no command at {now} ns")
        command = result.get("command")
        # The pinned PID writes acceleration but omits its presence flag. Keep this
        # producer-specific policy out of the shared ROS conversion.
        output = from_control(command)
        if output.timestamp_ns != now:
            raise RuntimeError(f"Controller node returned a stale command at {now} ns")
        if output.acceleration_mps2 is None:
            output.acceleration_mps2 = command.longitudinal.acceleration
            output.validate()
        self._previous_ns, self._reference = now, reference
        return output
