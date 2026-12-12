"""The T4Scene command decoder and CARLA decision transport."""

from __future__ import annotations

from concurrent import futures
from types import SimpleNamespace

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
    carla_driver_pb2,
)
from carla_driver_interface.service import EgodriverServicer

from autoware_carla_scenario.driver import DriverClientConfig, EgoDriverGrpcClient
from autoware_carla_scenario.driver.control_output import ControlOutput
from autoware_carla_scenario.driver.geometry import Trajectory
from autoware_carla_scenario.t4_scene._proto import control_output_pb2

_MESSAGE = control_output_pb2.ControlOutput(
    timestamp_ns=8_000_000_000, steering_tire_angle_rad=0.21, velocity_mps=-4.3
)


def test_control_output_config_defaults_to_trajectory() -> None:
    assert DriverClientConfig().output_mode == "trajectory"
    assert (
        DriverClientConfig.from_mapping({"output_mode": "control"}).output_mode
        == "control"
    )
    with pytest.raises(ValueError, match="driver.output_mode"):
        DriverClientConfig.from_mapping({"output_mode": "pedals"})


def test_control_output_preserves_required_and_missing_optional_fields() -> None:
    assert ControlOutput.from_bytes(_MESSAGE.SerializeToString()) == ControlOutput(
        8_000_000_000, 0.21, -4.3
    )


@pytest.mark.parametrize(
    "name", ["timestamp_ns", "steering_tire_angle_rad", "velocity_mps"]
)
def test_control_output_refuses_missing_required_fields(name: str) -> None:
    message = control_output_pb2.ControlOutput()
    message.CopyFrom(_MESSAGE)
    message.ClearField(name)
    with pytest.raises(ValueError, match=f"ControlOutput.{name} is missing"):
        ControlOutput.from_bytes(message.SerializeToString())


@pytest.mark.parametrize("value", [float("nan"), float("inf"), 1.0e100])
def test_control_output_refuses_values_unsafe_to_cast_to_carla(value: float) -> None:
    message = control_output_pb2.ControlOutput()
    message.CopyFrom(_MESSAGE)
    message.acceleration_mps2 = value
    with pytest.raises(ValueError, match="acceleration_mps2.*finite float32"):
        ControlOutput.from_bytes(message.SerializeToString())


def test_control_output_refuses_malformed_protobuf() -> None:
    with pytest.raises(ValueError, match="invalid T4Scene ControlOutput protobuf"):
        ControlOutput.from_bytes(b"\xff")


def test_an_older_cdi_can_still_connect_in_trajectory_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        carla_driver_pb2,
        "DESCRIPTOR",
        SimpleNamespace(
            services_by_name={
                "CarlaVehicleService": SimpleNamespace(methods_by_name={})
            }
        ),
    )
    EgoDriverGrpcClient(DriverClientConfig())
    with pytest.raises(ValueError, match="carla-driver-interface.*drive_carla"):
        EgoDriverGrpcClient(DriverClientConfig(output_mode="control"))


class _DecisionPolicy(BaseDriver):
    name = "control_test"

    def drive(self, ctx: DriveContext) -> DriveResult:
        assert ctx.time_now_us == 100_000
        result = DriveResult(
            trajectory_in_rig=Trajectory.empty(),
            turn_indicator=TurnIndicator.ENABLE_LEFT,
            terminate_session=True,
            debug_scalars={"confidence": 0.5},
        )
        # Only used when the installed CDI exposes the new RPC.
        setattr(result, "planning_output", b"serialized plan")
        setattr(result, "control_output", _MESSAGE.SerializeToString())
        return result


class _NativeOnlyDecisions(EgodriverServicer):
    def drive(self, request, context):  # type: ignore[no-untyped-def]
        pytest.fail("a native policy step must not call the legacy Drive endpoint")

    def get_vehicle_command(self, request, context):  # type: ignore[no-untyped-def]
        pytest.fail("a native policy step must not fetch a second command")


@pytest.mark.skipif(
    "drive_carla"
    not in carla_driver_pb2.DESCRIPTOR.services_by_name[
        "CarlaVehicleService"
    ].methods_by_name,
    reason="requires carla-driver-interface with drive_carla",
)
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
