"""Load a scenario-local trajectory follower without importing ROS in other modes."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from t4scene import ControlOutput, PlanningOutput
    from t4scene.protobuf import t4_scene_pb2

    from .base import DriverClientConfig


class LocalFollower(Protocol):
    """One scenario's local controller. The Scene is the live ACS protobuf."""

    period_ns: int

    def step(
        self, scene: t4_scene_pb2.T4Scene, plan: PlanningOutput | None, *, control: bool
    ) -> ControlOutput | None:
        """Ingest a fresh plan when available and emit ControlOutput when due."""
        ...

    def close(self) -> None:
        """Release all scenario state."""
        ...


def open_local_follower(
    config: DriverClientConfig, period_us: int
) -> LocalFollower | None:
    """Load the trusted factory without requiring ROS in a default ACS install."""
    if config.trajectory_controller is None:
        return None
    module, name = config.trajectory_controller.split(":")
    factory = getattr(import_module(module), name)
    controller: LocalFollower = factory(config.trajectory_controller_config)
    try:
        if controller.period_ns != period_us * 1_000:
            raise ValueError(
                f"trajectory_controller period {controller.period_ns} ns does not "
                f"match driver.policy_timestep_s={config.policy_timestep_s}"
            )
    except BaseException:
        controller.close()
        raise
    return controller
