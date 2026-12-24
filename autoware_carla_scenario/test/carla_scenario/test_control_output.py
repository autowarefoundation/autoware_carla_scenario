"""The T4Scene command decoder and CARLA decision transport."""

from __future__ import annotations

from concurrent import futures

import grpc
import pytest
from carla_driver_interface.driver import (
    BaseDriver,
    DriveContext,
    DriveResult,
    TurnIndicator,
)
from carla_driver_interface.protocol import (
    add_CarlaVehicleServiceServicer_to_server,
    add_EgodriverServiceServicer_to_server,
)
from carla_driver_interface.service import EgodriverServicer
from t4scene import ControlOutput
from t4scene.protobuf import control_output_pb2

from autoware_carla_scenario.driver import DriverClientConfig, EgoDriverGrpcClient
from autoware_carla_scenario.driver.control_output import (
    decode_control_output,
    server_ackermann_steer,
)
from autoware_carla_scenario.driver.geometry import Trajectory

_MESSAGE = control_output_pb2.ControlOutput(
    timestamp_ns=8_000_000_000, steering_tire_angle_rad=0.21, velocity_mps=-4.3
)


def test_a_positive_left_angle_is_negated_for_ue_carla_only() -> None:
    # UE CARLA's Ackermann steer is positive right, mini-carla's positive left.
    assert server_ackermann_steer(0.25, positive_left=False) == -0.25
    assert server_ackermann_steer(0.25, positive_left=True) == 0.25


def test_control_output_config_defaults_to_trajectory() -> None:
    assert DriverClientConfig().output_mode == "trajectory"
    assert (
        DriverClientConfig.from_mapping({"output_mode": "control"}).output_mode
        == "control"
    )
    with pytest.raises(ValueError, match="driver.output_mode"):
        DriverClientConfig.from_mapping({"output_mode": "pedals"})


def test_control_output_preserves_required_and_missing_optional_fields() -> None:
    assert decode_control_output(_MESSAGE.SerializeToString()) == ControlOutput(
        8_000_000_000, 0.21, -4.3
    )


def test_explicit_zero_control_targets_survive_the_sdk_round_trip() -> None:
    target = ControlOutput(0, 0.0, 0.0, acceleration_mps2=0.0)
    assert decode_control_output(target.to_proto().SerializeToString()) == target


@pytest.mark.parametrize(
    "name", ["timestamp_ns", "steering_tire_angle_rad", "velocity_mps"]
)
def test_control_output_refuses_missing_required_fields(name: str) -> None:
    message = control_output_pb2.ControlOutput()
    message.CopyFrom(_MESSAGE)
    message.ClearField(name)
    with pytest.raises(ValueError, match=f"{name} must be present"):
        decode_control_output(message.SerializeToString())


@pytest.mark.parametrize("value", [float("nan"), float("inf"), 1.0e100])
def test_control_output_refuses_values_unsafe_to_cast_to_carla(value: float) -> None:
    message = control_output_pb2.ControlOutput()
    message.CopyFrom(_MESSAGE)
    message.acceleration_mps2 = value
    with pytest.raises(ValueError, match="acceleration_mps2.*finite"):
        decode_control_output(message.SerializeToString())


def test_control_output_refuses_malformed_protobuf() -> None:
    with pytest.raises(ValueError, match="invalid T4Scene ControlOutput protobuf"):
        decode_control_output(b"\xff")


class _DecisionPolicy(BaseDriver):
    name = "control_test"

    def drive(self, ctx: DriveContext) -> DriveResult:
        assert ctx.time_now_us == 100_000
        return DriveResult(
            trajectory_in_rig=Trajectory.empty(),
            turn_indicator=TurnIndicator.ENABLE_LEFT,
            terminate_session=True,
            debug_scalars={"confidence": 0.5},
            planning_output=b"serialized plan",
            control_output=_MESSAGE.SerializeToString(),
        )


class _NativeOnlyDecisions(EgodriverServicer):
    def drive(self, request, context):  # type: ignore[no-untyped-def]
        pytest.fail("a native policy step must not call the legacy Drive endpoint")

    def get_vehicle_command(self, request, context):  # type: ignore[no-untyped-def]
        pytest.fail("a native policy step must not fetch a second command")


def test_carla_policy_step_fetches_one_reply_on_the_request_clock() -> None:
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=2))
    service = _NativeOnlyDecisions(_DecisionPolicy())
    add_EgodriverServiceServicer_to_server(service, server)
    add_CarlaVehicleServiceServicer_to_server(service, server)
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    client = EgoDriverGrpcClient(
        DriverClientConfig(
            address=f"127.0.0.1:{port}", output_mode="control", cameras=()
        )
    )
    try:
        client.start_session("control-session", "Town10HD_Opt")
        outcome = client.drive(100_000, 200_000)
        assert outcome.control_output == ControlOutput(8_000_000_000, 0.21, -4.3)
        assert outcome.planning_output == b"serialized plan"
        assert outcome.turn_indicator == TurnIndicator.ENABLE_LEFT
        assert outcome.terminate_session
        assert outcome.policy_name == "control_test"
        assert outcome.debug_scalars == {"confidence": 0.5}
    finally:
        client.close_session()
        server.stop(grace=None).wait()
