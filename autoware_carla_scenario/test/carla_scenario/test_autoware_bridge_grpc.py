"""Round-trip tests for the gRPC-backed :class:`GrpcAutowareBridge` server.

The bridge hosts the ``AutowareBridge`` server in-process on a real loopback port;
each test plays the ``scenario_bridge`` node's client, pulling the mission and
pushing readiness over a real gRPC channel.  This exercises the generated stubs
and the server end to end without needing a live Autoware stack or CARLA.
"""

from __future__ import annotations

import logging
import math
import time
import threading
from contextlib import contextmanager
from typing import Any, Callable, Iterator, cast

import grpc
import pytest

from autoware_carla_scenario.autoware_bridge import (
    AutowareBridgeConfig,
    BridgePose,
    GrpcAutowareBridgeServer,
)
from autoware_carla_scenario.autoware_bridge._proto import (
    autoware_bridge_pb2 as pb2,
    autoware_bridge_pb2_grpc as pb2_grpc,
)
from autoware_carla_scenario.autoware_bridge.grpc_server import server_options
from autoware_carla_scenario.autoware_bridge.ros_bridge.client import (
    ScenarioBridgeClient,
)

_INITIAL = BridgePose.from_yaw(x=1.0, y=2.0, z=0.5, yaw=0.5)
_GOAL = BridgePose.from_yaw(x=10.0, y=20.0, z=3.0, yaw=1.5)

_RPC_TIMEOUT_S = 5.0


@pytest.fixture
def bridge() -> Iterator[GrpcAutowareBridgeServer]:
    """Yield a bridge bound to an ephemeral loopback port; closed afterwards."""
    server = GrpcAutowareBridgeServer(AutowareBridgeConfig(address="localhost:0"))
    try:
        yield server
    finally:
        server.close()


@contextmanager
def _client(
    bridge: GrpcAutowareBridgeServer,
) -> Iterator[pb2_grpc.AutowareBridgeStub]:
    """Yield a stub dialling *bridge* (the interface-node role); channel closed after."""
    channel = grpc.insecure_channel(
        f"localhost:{bridge.port}", options=server_options()
    )
    try:
        yield pb2_grpc.AutowareBridgeStub(channel)
    finally:
        channel.close()


# ---------------------------------------------------------------------------
# GetMission
# ---------------------------------------------------------------------------


def test_get_mission_unavailable_before_configure(
    bridge: GrpcAutowareBridgeServer,
) -> None:
    with _client(bridge) as stub:
        response = stub.GetMission(pb2.GetMissionRequest(), timeout=_RPC_TIMEOUT_S)
    assert response.available is False


def test_get_mission_returns_configured_mission(
    bridge: GrpcAutowareBridgeServer,
) -> None:
    bridge.configure(_INITIAL, _GOAL)

    with _client(bridge) as stub:
        response = stub.GetMission(pb2.GetMissionRequest(), timeout=_RPC_TIMEOUT_S)

    assert response.available is True
    assert response.initial_pose.position.x == pytest.approx(1.0)
    assert response.initial_pose.position.y == pytest.approx(2.0)
    assert response.initial_pose.position.z == pytest.approx(0.5)
    # wxyz quaternion for yaw=0.5 must survive the round trip.
    assert response.initial_pose.rotation.w == pytest.approx(math.cos(0.25))
    assert response.initial_pose.rotation.z == pytest.approx(math.sin(0.25))
    assert response.goal.position.x == pytest.approx(10.0)
    assert response.goal.position.z == pytest.approx(3.0)


# ---------------------------------------------------------------------------
# ReportReadiness
# ---------------------------------------------------------------------------


def test_not_ready_until_reported(bridge: GrpcAutowareBridgeServer) -> None:
    assert bridge.is_ready() is False


def test_report_readiness_latches(bridge: GrpcAutowareBridgeServer) -> None:
    with _client(bridge) as stub:
        assert bridge.is_ready() is False
        stub.ReportReadiness(
            pb2.ReportReadinessRequest(ready=True), timeout=_RPC_TIMEOUT_S
        )
    assert bridge.is_ready() is True


def test_report_readiness_false_keeps_not_ready(
    bridge: GrpcAutowareBridgeServer,
) -> None:
    with _client(bridge) as stub:
        stub.ReportReadiness(
            pb2.ReportReadinessRequest(ready=False), timeout=_RPC_TIMEOUT_S
        )
    assert bridge.is_ready() is False


def _restarted_bridge() -> GrpcAutowareBridgeServer:
    """A bridge on a port of its own, which its restart binds again."""
    probe = GrpcAutowareBridgeServer(AutowareBridgeConfig(address="localhost:0"))
    port = probe.port
    probe.close()
    return GrpcAutowareBridgeServer(
        AutowareBridgeConfig(address=f"localhost:{port}"), autostart=False
    )


def _past_the_restart(channel: grpc.Channel, call: Callable[[float], None]) -> None:
    """Make *call*, the first RPC on *channel* since the server restarted.

    *call* takes the RPC timeout to use: what is left of ``_RPC_TIMEOUT_S``,
    which bounds the whole of it, retries and waits included.

    The channel may still hold its connection to the server before the restart
    (gRPC has not yet read that server's GOAWAY), so the RPC can go out on the
    dead connection and fail ``UNAVAILABLE`` -- "Stream removed (sendmsg: Broken
    pipe)" (#4253).  Such an RPC never reached the restarted server, so it is
    made again once the channel has connected to it; any other outcome is the
    call's.
    """
    deadline = time.monotonic() + _RPC_TIMEOUT_S
    while True:
        try:
            call(max(0.0, deadline - time.monotonic()))
            return
        except grpc.RpcError as error:
            if (
                cast(grpc.Call, error).code() != grpc.StatusCode.UNAVAILABLE
                or time.monotonic() >= deadline
            ):
                raise
        time.sleep(0.05)  # not to hammer a server that refuses at once
        grpc.channel_ready_future(channel).result(
            timeout=max(0.0, deadline - time.monotonic())
        )


def test_a_report_for_the_previous_session_is_refused(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """#2715: a client that still holds session A's mission -- its GetMission
    failed while the server restarted -- reports for A; session B refuses it
    with FAILED_PRECONDITION, neither ready nor contacted, warns once, and
    takes B's (or an older client's) report."""
    bridge = _restarted_bridge()
    bridge.start()
    channel = grpc.insecure_channel(f"localhost:{bridge.port}")
    client = ScenarioBridgeClient(channel=channel)
    try:
        bridge.configure(_INITIAL, _GOAL)
        held = client.get_mission(timeout=_RPC_TIMEOUT_S)
        assert held is not None and held.session
        bridge.close()
        bridge.start()  # session B, which the client never polled
        bridge.configure(_INITIAL, _GOAL)

        def stale_report(timeout: float = _RPC_TIMEOUT_S) -> None:
            client.report_readiness(True, timeout=timeout, session=held.session)

        with caplog.at_level(logging.WARNING):
            for attempt in range(3):  # a node retries it every tick
                with pytest.raises(grpc.RpcError) as refused:
                    if attempt == 0:
                        _past_the_restart(channel, stale_report)
                    else:
                        stale_report()
                assert refused.value.code() == grpc.StatusCode.FAILED_PRECONDITION
        details = refused.value.details() or ""
        assert held.session in details and bridge._session_id in details  # noqa: SLF001
        assert bridge.is_ready() is False
        assert bridge.client_connected is False
        stale = [r for r in caplog.records if "stale report" in r.getMessage()]
        assert len(stale) == 1

        current = client.get_mission(timeout=_RPC_TIMEOUT_S)
        assert current is not None and current.session != held.session
        client.report_readiness(False, timeout=_RPC_TIMEOUT_S, session=current.session)
        assert bridge.client_connected is True
        assert bridge.is_ready() is False
        client.report_readiness(True, timeout=_RPC_TIMEOUT_S, session=current.session)
        assert bridge.is_ready() is True
    finally:
        client.close()
        channel.close()
        bridge.close()


def test_a_report_without_a_session_is_accepted(
    bridge: GrpcAutowareBridgeServer,
) -> None:
    """A client that predates ReportReadinessRequest.session_id sends none."""
    with _client(bridge) as stub:
        stub.ReportReadiness(
            pb2.ReportReadinessRequest(ready=True), timeout=_RPC_TIMEOUT_S
        )
    assert bridge.is_ready() is True
    assert bridge.client_connected is True


def test_readiness_latches_against_a_later_false(
    bridge: GrpcAutowareBridgeServer,
) -> None:
    # Once ready is reported, a later regressed ``ready=False`` must not clear it,
    # or the tick loop could miss the transition and time out.
    with _client(bridge) as stub:
        stub.ReportReadiness(
            pb2.ReportReadinessRequest(ready=True), timeout=_RPC_TIMEOUT_S
        )
        stub.ReportReadiness(
            pb2.ReportReadinessRequest(ready=False), timeout=_RPC_TIMEOUT_S
        )
    assert bridge.is_ready() is True


# ---------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------


def test_the_newest_turn_indicator_command_is_taken_once(
    bridge: GrpcAutowareBridgeServer,
) -> None:
    assert bridge.take_turn_indicators() is None
    with _client(bridge) as stub:
        for command in (2, 3):
            stub.ReportTurnIndicators(
                pb2.ReportTurnIndicatorsRequest(command=command),
                timeout=_RPC_TIMEOUT_S,
            )
    # Autoware's control publishes the command before the AD API is up: it
    # says nothing about whether the stack has reached the bridge (#2049).
    assert not bridge.client_connected
    assert bridge.seconds_since_mission_poll() is None
    assert bridge.take_turn_indicators() == 3
    assert bridge.take_turn_indicators() is None


def test_close_is_idempotent(bridge: GrpcAutowareBridgeServer) -> None:
    bridge.close()
    bridge.close()  # must not raise


def test_bind_failure_raises() -> None:
    # Bind an ephemeral port, then try to reuse that exact port for a second
    # server: the explicit (non-zero) request must fail loudly, naming the
    # server and the address (grpcio's own error names neither server).
    first = GrpcAutowareBridgeServer(AutowareBridgeConfig(address="localhost:0"))
    try:
        with pytest.raises(
            RuntimeError,
            match=rf"^Failed to bind the AutowareBridge server to "
            rf"'localhost:{first.port}' \(port already in use\?\): ",
        ):
            GrpcAutowareBridgeServer(
                AutowareBridgeConfig(address=f"localhost:{first.port}")
            )
    finally:
        first.close()


def test_a_failed_bind_stops_the_server_and_its_handler_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # #2321: neither the half-made server nor its executor is left behind
    # when the bind fails; close() only stops a bridge that started.
    first = GrpcAutowareBridgeServer(AutowareBridgeConfig(address="localhost:0"))
    second = GrpcAutowareBridgeServer(
        AutowareBridgeConfig(address=f"localhost:{first.port}"), autostart=False
    )
    made: list[Any] = []
    stopped: list[Any] = []
    new_server = second._new_server

    def recording_new_server() -> Any:
        server = new_server()
        stop = server.stop

        def recording_stop(grace: Any) -> Any:
            stopped.append(grace)
            return stop(grace)

        server.stop = recording_stop
        made.append((server, second._executor))
        return server

    monkeypatch.setattr(second, "_new_server", recording_new_server)
    try:
        with pytest.raises(RuntimeError, match="Failed to bind"):
            second.start()
        ((_server, executor),) = made
        assert stopped == [None]
        assert executor._shutdown
        assert second._server is None and second._executor is None
        assert second.port is None
        second.close()  # still harmless
    finally:
        first.close()


def test_autostart_false_binds_nothing_until_started() -> None:
    # A batch builds every scenario before it runs the first one, so two bridges
    # for the same address exist at once; only the one whose scenario is running
    # may hold it.
    first = GrpcAutowareBridgeServer(AutowareBridgeConfig(address="localhost:0"))
    address = f"localhost:{first.port}"
    deferred = GrpcAutowareBridgeServer(
        AutowareBridgeConfig(address=address), autostart=False
    )
    try:
        assert deferred.port is None
        first.close()
        deferred.start()
        assert deferred.port == int(address.rsplit(":", 1)[-1])
        deferred.start()  # idempotent
    finally:
        # Both, whatever failed: no server thread outlives the test (#2257).
        deferred.close()
        first.close()


def test_close_without_start_is_harmless() -> None:
    GrpcAutowareBridgeServer(
        AutowareBridgeConfig(address="localhost:0"), autostart=False
    ).close()


def test_implements_autoware_bridge_contract(
    bridge: GrpcAutowareBridgeServer,
) -> None:
    from autoware_carla_scenario.autoware_bridge import AutowareBridge

    assert isinstance(bridge, AutowareBridge)


# ---------------------------------------------------------------------------
# Whether, and where, the interface node reaches the bridge
# ---------------------------------------------------------------------------


def test_asking_for_the_mission_is_not_reaching_the_bridge(
    bridge: GrpcAutowareBridgeServer,
) -> None:
    """The node asks as soon as the AD API is up, long before an NDT stack
    can localize (#2051): the scenario must keep the boot phase."""
    bridge.configure(_INITIAL, _GOAL)
    with _client(bridge) as stub:
        stub.GetMission(pb2.GetMissionRequest(), timeout=_RPC_TIMEOUT_S)
    assert not bridge.client_connected
    assert bridge.seconds_since_mission_poll() is not None


def test_a_not_ready_report_reaches_the_bridge(
    bridge: GrpcAutowareBridgeServer, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(
        "INFO", logger="autoware_carla_scenario.autoware_bridge.grpc_server"
    )
    assert not bridge.client_connected
    with _client(bridge) as stub:
        for _ in range(2):
            stub.ReportReadiness(
                pb2.ReportReadinessRequest(ready=False), timeout=_RPC_TIMEOUT_S
            )
    assert bridge.client_connected
    assert not bridge.is_ready()
    reported = [r for r in caplog.records if "reported in" in r.getMessage()]
    assert len(reported) == 1


def test_a_ready_report_reaches_the_bridge(bridge: GrpcAutowareBridgeServer) -> None:
    """A client that reports only once ready (an older node) still gets there."""
    with _client(bridge) as stub:
        stub.ReportReadiness(
            pb2.ReportReadinessRequest(ready=True), timeout=_RPC_TIMEOUT_S
        )
    assert bridge.client_connected and bridge.is_ready()


def test_the_time_since_the_last_mission_poll_is_kept(
    bridge: GrpcAutowareBridgeServer,
) -> None:
    assert bridge.seconds_since_mission_poll() is None
    with _client(bridge) as stub:
        stub.GetMission(pb2.GetMissionRequest(), timeout=_RPC_TIMEOUT_S)
        first = bridge.seconds_since_mission_poll()
        assert first is not None and 0.0 <= first < _RPC_TIMEOUT_S
        time.sleep(0.05)
        quiet = bridge.seconds_since_mission_poll()
        assert quiet is not None and quiet >= first + 0.05
        stub.GetMission(pb2.GetMissionRequest(), timeout=_RPC_TIMEOUT_S)
    again = bridge.seconds_since_mission_poll()
    assert again is not None and again < quiet


def test_client_address_is_the_bound_port(bridge: GrpcAutowareBridgeServer) -> None:
    assert bridge.client_address == f"localhost:{bridge.port}"


def test_a_server_on_every_interface_is_dialed_on_localhost() -> None:
    server = GrpcAutowareBridgeServer(
        AutowareBridgeConfig(address="0.0.0.0:0"),  # noqa: S104 - test bind
        autostart=False,
    )
    try:
        assert server.client_address is None
        server.start()
        assert server.client_address == f"localhost:{server.port}"
    finally:
        server.close()


def test_a_closed_bridge_reports_no_address() -> None:
    """#2555: once closed, nothing listens on the port, so neither it nor the
    address to dial is reported; a restart reports the port it binds."""
    server = GrpcAutowareBridgeServer(
        AutowareBridgeConfig(address="0.0.0.0:0"),  # noqa: S104 - test bind
    )
    try:
        assert server.port is not None
        server.close()
        assert server.port is None
        assert server.client_address is None
        server.close()  # still idempotent
        assert server.port is None

        server.start()
        assert server.port is not None
        assert server.client_address == f"localhost:{server.port}"
        with _client(server) as stub:
            response = stub.GetMission(pb2.GetMissionRequest(), timeout=_RPC_TIMEOUT_S)
        assert not response.available
    finally:
        server.close()
    assert server.port is None


@pytest.mark.parametrize("address", [":50052", ":::50052", "::50052"])
def test_an_empty_or_bare_ipv6_host_never_reaches_the_server(address: str) -> None:
    """``client_address`` maps only ``0.0.0.0`` and ``[::]`` to localhost: an
    empty or unbracketed ``::`` host is refused by the config first."""
    with pytest.raises(ValueError, match="^address must be a host:port"):
        AutowareBridgeConfig(address=address)


def test_a_closed_bridge_starts_afresh() -> None:
    """A retried scenario reuses its bridge: the attempt before must not show."""
    server = GrpcAutowareBridgeServer(AutowareBridgeConfig(address="localhost:0"))
    try:
        server.configure(_INITIAL, _GOAL)
        with _client(server) as stub:
            stub.ReportReadiness(
                pb2.ReportReadinessRequest(ready=True), timeout=_RPC_TIMEOUT_S
            )
        assert server.is_ready()
        server.close()

        server.start()

        assert not server.is_ready()
        assert not server.client_connected
        assert server.seconds_since_mission_poll() is None
        with _client(server) as stub:
            response = stub.GetMission(pb2.GetMissionRequest(), timeout=_RPC_TIMEOUT_S)
        assert not response.available
    finally:
        server.close()


def test_each_start_is_a_session_of_its_own() -> None:
    """#2463: every response names the session; a restart draws a new one, so
    a client that outlives a session tells the next one's mission, whose
    version may repeat, from a re-route."""
    server = GrpcAutowareBridgeServer(AutowareBridgeConfig(address="localhost:0"))
    try:
        with _client(server) as stub:
            before = stub.GetMission(pb2.GetMissionRequest(), timeout=_RPC_TIMEOUT_S)
            server.configure(_INITIAL, _GOAL)
            first = stub.GetMission(pb2.GetMissionRequest(), timeout=_RPC_TIMEOUT_S)
            server.reroute(_GOAL)
            rerouted = stub.GetMission(pb2.GetMissionRequest(), timeout=_RPC_TIMEOUT_S)
        server.close()
        server.start()
        with _client(server) as stub:
            restarted = stub.GetMission(pb2.GetMissionRequest(), timeout=_RPC_TIMEOUT_S)
    finally:
        server.close()
    other = GrpcAutowareBridgeServer(AutowareBridgeConfig(address="localhost:0"))
    try:
        other.configure(_INITIAL, _GOAL)
        with _client(other) as stub:
            another = stub.GetMission(pb2.GetMissionRequest(), timeout=_RPC_TIMEOUT_S)
    finally:
        other.close()

    assert before.session_id  # in an unavailable answer too
    assert before.session_id == first.session_id == rerouted.session_id
    assert not restarted.available
    assert restarted.session_id not in ("", first.session_id)
    # Another server's first mission: the same version, another session.
    assert another.mission_version == first.mission_version
    assert another.session_id not in ("", first.session_id, restarted.session_id)


# ---------------------------------------------------------------------------
# Re-routing (#873)
# ---------------------------------------------------------------------------


def test_each_mission_handed_over_is_a_new_version(
    bridge: GrpcAutowareBridgeServer,
) -> None:
    waypoint = BridgePose.from_yaw(x=5.0, y=5.0, z=0.0, yaw=0.0)
    with _client(bridge) as stub:
        before = stub.GetMission(pb2.GetMissionRequest(), timeout=_RPC_TIMEOUT_S)
        bridge.configure(_INITIAL, _GOAL)
        first = stub.GetMission(pb2.GetMissionRequest(), timeout=_RPC_TIMEOUT_S)
        bridge.reroute(_INITIAL, [waypoint])  # back to where it started
        second = stub.GetMission(pb2.GetMissionRequest(), timeout=_RPC_TIMEOUT_S)

    assert before.mission_version == 0
    assert 0 < first.mission_version < second.mission_version
    assert second.goal.position.x == pytest.approx(_INITIAL.position.x)
    assert [p.position.x for p in second.waypoints] == [5.0]
    # The initial pose is configure()'s: localization is already running.
    assert second.initial_pose.position.x == pytest.approx(_INITIAL.position.x)
    assert second.initial_pose == first.initial_pose


def test_there_is_nothing_to_re_route_before_configure(
    bridge: GrpcAutowareBridgeServer,
) -> None:
    with pytest.raises(RuntimeError, match="before configure"):
        bridge.reroute(_GOAL)


def test_no_thread_of_the_server_outlives_close() -> None:
    """#2257: grpc.Server.stop() leaves its handler pool running; close() ends
    it, so a test worker carries no gRPC thread into the tests after it."""
    before = set(threading.enumerate())
    server = GrpcAutowareBridgeServer(AutowareBridgeConfig(address="localhost:0"))
    try:
        with _client(server) as stub:
            stub.GetMission(pb2.GetMissionRequest(), timeout=_RPC_TIMEOUT_S)
    finally:
        server.close()
    # gRPC's own serving thread sets the event stop() waits for and only then
    # returns, so it may still be finishing as close() returns: give each new
    # thread a bounded while to end.  The handler pool's workers, which only
    # an executor shutdown ends, would still be alive after it.
    deadline = time.monotonic() + 10.0
    new = [t for t in threading.enumerate() if t not in before]
    for thread in new:
        thread.join(timeout=max(0.0, deadline - time.monotonic()))
    assert [t.name for t in new if t.is_alive()] == []
