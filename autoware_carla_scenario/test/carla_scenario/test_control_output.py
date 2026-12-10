"""The T4Scene command decoder and its synchronous egodriver transport."""

from __future__ import annotations

from concurrent import futures
from types import SimpleNamespace

import grpc
import pytest
from carla_driver_interface.driver import BaseDriver, DriveContext, DriveResult
from carla_driver_interface.protocol import (
    add_CarlaVehicleServiceServicer_to_server,
    add_EgodriverServiceServicer_to_server,
    carla_driver_pb2,
)
from carla_driver_interface.service import EgodriverServicer

from autoware_carla_scenario.driver import DriverClientConfig, EgoDriverGrpcClient
from autoware_carla_scenario.driver._proto import control_output_pb2
from autoware_carla_scenario.driver.control_output import ControlOutput
from autoware_carla_scenario.driver.geometry import Trajectory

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
        "VehicleCommand",
        SimpleNamespace(DESCRIPTOR=SimpleNamespace(fields_by_name={})),
    )
    EgoDriverGrpcClient(DriverClientConfig())
    with pytest.raises(ValueError, match="carla-driver-interface.*VehicleCommand"):
        EgoDriverGrpcClient(DriverClientConfig(output_mode="control"))


class _EmptyPolicy(BaseDriver):
    name = "control_test"

    def drive(self, ctx: DriveContext) -> DriveResult:
        return DriveResult(trajectory_in_rig=Trajectory.empty())


class _CommandService(EgodriverServicer):
    def __init__(self, command_time: int) -> None:
        super().__init__(_EmptyPolicy())
        self.command_time = command_time

    def get_vehicle_command(self, request, context):  # type: ignore[no-untyped-def]
        command = carla_driver_pb2.VehicleCommand(time_now_us=self.command_time)
        # The trajectory mode is also supported by installed CDI releases
        # before this field was introduced.
        setattr(command, "control_output", _MESSAGE.SerializeToString())
        return command


@pytest.mark.skipif(
    "control_output" not in carla_driver_pb2.VehicleCommand.DESCRIPTOR.fields_by_name,
    reason="requires carla-driver-interface with control_output",
)
@pytest.mark.parametrize("command_time", [100_000, 150_000])
def test_control_uses_the_current_rpc_clock_not_the_scene_clock(
    command_time: int,
) -> None:
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=2))
    service = _CommandService(command_time)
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
        if command_time == 100_000:
            outcome = client.drive(100_000, 200_000)
            assert outcome.control_output == ControlOutput(8_000_000_000, 0.21, -4.3)
        else:
            with pytest.raises(RuntimeError, match="stale VehicleCommand"):
                client.drive(100_000, 200_000)
    finally:
        client.close_session()
        server.stop(grace=None)
