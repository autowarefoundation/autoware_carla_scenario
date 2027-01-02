"""``driver.transport``: tcp, unix and direct reach the same policy, alike.

A policy the run serves itself (``driver.policy``) is reached over a TCP port, a
Unix socket, or by calling its servicer directly; whichever it is, the policy must
see the same requests and the run the same answers and the same errors.
"""

from __future__ import annotations

import gc
import shutil
import stat
import weakref
import tempfile
from concurrent import futures
from pathlib import Path
from typing import Any, Dict, Iterator, List

import grpc
import numpy as np
import pytest
import yaml

from carla_driver_interface.driver import BaseDriver, DriveContext, DriveResult
from carla_driver_interface.protocol import (
    CarlaRendererData,
    egodriver_pb2_grpc,
    pack_lidar_sweep,
    pack_renderer_data,
)

from autoware_carla_scenario.driver import egodriver_client, hdmap_files
from autoware_carla_scenario.driver.base import (
    DRIVER_TRANSPORTS,
    DriverClientConfig,
    EgoObservation,
)
from autoware_carla_scenario.driver.egodriver_client import EgoDriverGrpcClient
from autoware_carla_scenario.driver.geometry import Pose, Trajectory

from .test_egodriver_client import _StubPolicy

_DEFAULT_YAML = (
    Path(egodriver_client.__file__).parents[1]
    / "examples"
    / "conf"
    / "driver"
    / "default.yaml"
)


class _Records(BaseDriver):
    """Deterministic, and keeps everything the servicer handed it."""

    name = "records"

    def __init__(self) -> None:
        self.seen: List[Any] = []

    def on_session_start(self, session) -> None:  # noqa: ANN001
        self.seen.append(("start", session.uuid, session.seed, sorted(session.cameras)))

    def on_route(self, session) -> None:  # noqa: ANN001
        self.seen.append(
            (
                "route",
                session.route_timestamp_us,
                session.route_waypoints_in_rig.tobytes(),
            )
        )

    def drive(self, ctx: DriveContext) -> DriveResult:
        renderer = ctx.renderer_data.SerializeToString() if ctx.renderer_data else b""
        poses = ctx.session.ego_trajectory
        self.seen.append(
            (
                "drive",
                ctx.time_now_us,
                ctx.time_query_us,
                renderer,
                list(poses.timestamps_us),
            )
        )
        plan = Trajectory.empty()
        for k in range(1, 6):
            plan.append(
                ctx.time_now_us + k * 100_000,
                Pose.from_xyz_yaw(0.8 * k, 0.05 * k, 0.0, 0.01 * k),
            )
        return DriveResult(trajectory_in_rig=plan, debug_scalars={"k": 1.0})


class _Refuses(_Records):
    name = "refuses"

    def on_session_start(self, session) -> None:  # noqa: ANN001
        raise ValueError("needs a camera called 'nope'")


@pytest.fixture
def policies(monkeypatch: pytest.MonkeyPatch) -> Iterator[Dict[str, BaseDriver]]:
    """``driver.policy`` names resolved to test policies, loaded afresh per test."""
    loaded: Dict[str, BaseDriver] = {}

    def load(spec: str, **settings: Any) -> BaseDriver:
        loaded[spec] = _Refuses() if spec.startswith("refuses") else _Records()
        loaded[spec].settings = settings  # type: ignore[attr-defined]
        return loaded[spec]

    monkeypatch.setattr(egodriver_client, "load_policy", load)
    egodriver_client._stop_serving()
    yield loaded
    egodriver_client._stop_serving()


def _observation(timestamp_us: int) -> EgoObservation:
    return EgoObservation(
        timestamp_us=timestamp_us,
        pose=Pose.from_xyz_yaw(10.0 + timestamp_us * 1e-5, 20.0, 0.0, 0.3),
        linear_velocity=np.array([5.0, 0.0, 0.0]),
        angular_velocity=np.array([0.0, 0.0, 0.1]),
        linear_acceleration=np.array([1.0, 0.0, 0.0]),
        speed_mps=5.0,
    )


def _renderer_data() -> bytes:
    points = np.random.default_rng(3).normal(size=(50_000, 4)).astype(np.float32)
    sweep = pack_lidar_sweep("lidar_top", 50_000, points, Pose.identity().to_proto())
    return pack_renderer_data(CarlaRendererData(map_id="Town10HD_Opt", lidar=[sweep]))


def _session(transport: str, spec: str) -> List[Any]:
    """Two policy steps through ``EgoDriverGrpcClient``; what the run got back."""
    config = DriverClientConfig(
        address="nowhere.invalid:1",
        policy=spec,
        transport=transport,
        cameras=(),
        timeout_s=10.0,
        # The renderer data names a map no set is written for.
        map_dir=False,
    )
    client = EgoDriverGrpcClient(config)
    answers: List[Any] = []
    try:
        client.start_session("session-1", "scene")
        for step in range(2):
            now = (step + 1) * 100_000
            route = np.array([[2.0 * k, 0.1 * k, 0.0] for k in range(10)]) + step
            client.submit_route(now, route)
            client.submit_egomotion_observation(
                [_observation(now - 50_000), _observation(now)]
            )
            outcome = client.drive(now, now + 100_000, _renderer_data())
            answers.append(
                (
                    outcome.trajectory.to_proto().SerializeToString(),
                    outcome.terminate_session,
                    outcome.policy_name,
                    outcome.debug_scalars,
                    outcome.turn_indicator,
                )
            )
    finally:
        client.close_session()
    return answers


# -- configuration -----------------------------------------------------------------


def test_tcp_is_the_default_everywhere() -> None:
    assert DRIVER_TRANSPORTS == ("tcp", "unix", "direct")
    assert DriverClientConfig().transport == "tcp"
    assert yaml.safe_load(_DEFAULT_YAML.read_text())["driver"]["transport"] == "tcp"
    assert (
        DriverClientConfig.from_mapping(
            {"transport": "direct", "policy": "p"}
        ).transport
        == "direct"
    )


def test_an_unknown_transport_is_refused() -> None:
    with pytest.raises(
        ValueError, match="driver.transport must be one of tcp, unix, direct, got 'udp'"
    ):
        DriverClientConfig(transport="udp")


def test_direct_is_only_for_a_policy_the_run_serves() -> None:
    with pytest.raises(
        ValueError, match="driver.transport=direct calls a policy this run serves"
    ):
        DriverClientConfig(transport="direct")


def test_unix_without_a_policy_dials_a_unix_address() -> None:
    with pytest.raises(ValueError, match="must name a Unix socket"):
        DriverClientConfig(transport="unix", address="localhost:50051")
    DriverClientConfig(transport="unix", address="unix:///run/policy.sock")
    DriverClientConfig(transport="unix", policy="route_follower")  # serves its own


def test_policy_settings_are_for_a_policy_the_run_serves() -> None:
    with pytest.raises(ValueError, match="driver.policy_settings builds the policy"):
        DriverClientConfig(policy_settings="settings.yaml")
    with pytest.raises(ValueError, match="driver.policy_settings must be a non-empty"):
        DriverClientConfig(policy="records", policy_settings="")


@pytest.mark.parametrize("transport", DRIVER_TRANSPORTS)
def test_a_policy_the_run_serves_is_built_with_its_settings(
    policies: Dict[str, BaseDriver], transport: str, tmp_path: Path
) -> None:
    settings = tmp_path / "settings.yaml"
    settings.write_text(
        "config:\n  cruise_speed_mps: 11.1\n  limits: {max_accel_mps2: 1.0}\n"
    )
    config = DriverClientConfig(
        policy="records",
        policy_settings=str(settings),
        transport=transport,
        cameras=(),
    )
    egodriver_client._open_channel(config)[0].close()
    assert policies["records"].settings == {  # type: ignore[attr-defined]
        "config": {"cruise_speed_mps": 11.1, "limits": {"max_accel_mps2": 1.0}}
    }


def test_no_policy_settings_builds_the_policy_with_none(
    policies: Dict[str, BaseDriver],
) -> None:
    egodriver_client._open_channel(
        DriverClientConfig(policy="records", transport="direct", cameras=())
    )[0].close()
    assert policies["records"].settings == {}  # type: ignore[attr-defined]


@pytest.mark.parametrize("text", ["", "- a list\n", "1: not a name\n"])
def test_policy_settings_hold_keyword_arguments(tmp_path: Path, text: str) -> None:
    settings = tmp_path / "settings.yaml"
    settings.write_text(text)
    if not text:
        assert egodriver_client.policy_settings(str(settings)) == {}
        return
    with pytest.raises(ValueError, match="must hold a mapping"):
        egodriver_client.policy_settings(str(settings))


# -- the same policy, however reached -------------------------------------------------


def test_every_transport_hands_the_policy_and_the_run_the_same(
    policies: Dict[str, BaseDriver],
) -> None:
    answers = {t: _session(t, f"records-{t}") for t in DRIVER_TRANSPORTS}
    seen = {t: policies[f"records-{t}"].seen for t in DRIVER_TRANSPORTS}  # type: ignore[attr-defined]
    for transport in DRIVER_TRANSPORTS:
        assert answers[transport] == answers["tcp"], transport
        assert seen[transport] == seen["tcp"], transport
    assert [entry[0] for entry in seen["tcp"]] == [
        "start",
        "route",
        "drive",
        "route",
        "drive",
    ]
    assert len(Trajectory.from_proto(_proto(answers["tcp"][0][0])).poses) == 6


def _proto(raw: bytes):  # noqa: ANN202
    from carla_driver_interface.protocol import common_pb2

    return common_pb2.Trajectory.FromString(raw)


def test_every_transport_reports_a_refused_session_alike(
    policies: Dict[str, BaseDriver],
) -> None:
    errors = {}
    for transport in DRIVER_TRANSPORTS:
        with pytest.raises(grpc.RpcError) as error:
            _session(transport, f"refuses-{transport}")
        errors[transport] = (error.value.code(), error.value.details())
    assert set(errors.values()) == {
        (grpc.StatusCode.FAILED_PRECONDITION, "refuses: needs a camera called 'nope'")
    }


@pytest.mark.parametrize("transport", DRIVER_TRANSPORTS)
def test_a_policy_the_run_serves_reads_the_runs_map_dir(
    policies: Dict[str, BaseDriver], transport: str, tmp_path: Path
) -> None:
    config = DriverClientConfig(
        policy="records", transport=transport, map_dir=str(tmp_path), cameras=()
    )
    egodriver_client._open_channel(config)[0].close()
    assert policies["records"].map_dir == str(tmp_path)
    # The next run's map_dir replaces the one this run lent.
    elsewhere = tmp_path / "elsewhere"
    egodriver_client._open_channel(
        DriverClientConfig(
            policy="records", transport=transport, map_dir=str(elsewhere), cameras=()
        )
    )[0].close()
    assert policies["records"].map_dir == str(elsewhere)


def test_a_policy_keeps_the_map_dir_it_names(
    policies: Dict[str, BaseDriver], tmp_path: Path
) -> None:
    # As the run asks for it: no settings.
    egodriver_client._policy("records", None).map_dir = "/its/own"
    egodriver_client._open_channel(
        DriverClientConfig(
            policy="records", transport="direct", map_dir=str(tmp_path), cameras=()
        )
    )[0].close()
    assert policies["records"].map_dir == "/its/own"


def test_a_false_map_dir_leaves_the_policy_without_one(
    policies: Dict[str, BaseDriver],
) -> None:
    egodriver_client._open_channel(
        DriverClientConfig(
            policy="records", transport="direct", cameras=(), map_dir=False
        )
    )[0].close()
    assert policies["records"].map_dir is None


@pytest.mark.parametrize("transport", ["tcp", "direct"])
def test_an_unset_map_dir_lends_the_policy_the_default_one(
    policies: Dict[str, BaseDriver],
    transport: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The map is passed by default (#3621): the policy reads the user cache's
    map sets, where the run writes them."""
    monkeypatch.setattr(hdmap_files, "default_map_dir", lambda: tmp_path / "maps")
    egodriver_client._open_channel(
        DriverClientConfig(policy="records", transport=transport, cameras=())
    )[0].close()
    assert policies["records"].map_dir == str(tmp_path / "maps")


def test_direct_keeps_one_policy_for_every_scenario(
    policies: Dict[str, BaseDriver],
) -> None:
    first = _session("direct", "records")
    second = _session("direct", "records")  # the next scenario: a fresh client
    assert first == second
    assert list(policies) == ["records"]  # loaded once
    starts = [entry for entry in policies["records"].seen if entry[0] == "start"]  # type: ignore[attr-defined]
    assert len(starts) == 2


def _settings_files(directory: Path, count: int) -> List[str]:
    """*count* settings files, one per document of a batch, each its own."""
    paths = []
    for index in range(count):
        path = directory / f"settings-{index}.yaml"
        path.write_text(f"config:\n  cruise_speed_mps: {10.0 + index}\n")
        paths.append(str(path))
    return paths


def _open(transport: str, settings: str, uuid: str) -> EgoDriverGrpcClient:
    """A client with a session open on the ``records`` policy built with *settings*."""
    client = EgoDriverGrpcClient(
        DriverClientConfig(
            policy="records",
            policy_settings=settings,
            transport=transport,
            cameras=(),
            timeout_s=10.0,
            map_dir=False,
        )
    )
    client.lend_session_timing(uuid, 0.1, 0.05)
    client.start_session(uuid, "scene")
    return client


def _case(transport: str, settings: str, uuid: str) -> None:
    """One case of a batch: a session opened on *settings*' policy, then closed."""
    _open(transport, settings, uuid).close_session()


def _reachable(served: Any) -> List[str]:
    """Where *served* (a ``_Served``) can still be dialled."""
    targets = []
    if served.port is not None:
        targets.append(f"localhost:{served.port}")
    if served.address is not None:
        targets.append(served.address)
    return targets


def _answers(target: str) -> bool:
    channel = grpc.insecure_channel(target)
    try:
        grpc.channel_ready_future(channel).result(timeout=1.0)
    except grpc.FutureTimeoutError:
        return False
    finally:
        channel.close()
    return True


@pytest.mark.parametrize("transport", DRIVER_TRANSPORTS)
def test_a_case_stops_the_policies_the_cases_before_it_used(
    policies: Dict[str, BaseDriver], transport: str, tmp_path: Path
) -> None:
    """A batch whose documents each name their own settings keeps only the
    policy the current case uses: the ones before are stopped and freed."""
    first, second, third = _settings_files(tmp_path, 3)
    _case(transport, first, "s1")
    before = egodriver_client._SERVED[("records", first)]
    targets = _reachable(before)
    gone = weakref.ref(before.policy)
    socket_dir = before._directory
    assert len(targets) == (0 if transport == "direct" else 1)
    assert all(_answers(target) for target in targets)
    del before

    _case(transport, second, "s2")
    _case(transport, third, "s3")
    assert list(egodriver_client._SERVED) == [("records", third)]
    assert not any(_answers(target) for target in targets)
    if socket_dir is not None:
        assert not Path(socket_dir).exists()
    gc.collect()
    assert gone() is None, gc.get_referrers(gone())


@pytest.mark.parametrize("transport", DRIVER_TRANSPORTS)
def test_consecutive_cases_on_the_same_settings_reuse_the_policy(
    policies: Dict[str, BaseDriver], transport: str, tmp_path: Path
) -> None:
    (settings,) = _settings_files(tmp_path, 1)
    _case(transport, settings, "s1")
    policy = egodriver_client._policy("records", settings)
    targets = _reachable(egodriver_client._SERVED[("records", settings)])
    _case(transport, settings, "s2")
    assert egodriver_client._policy("records", settings) is policy
    assert _reachable(egodriver_client._SERVED[("records", settings)]) == targets
    starts = [entry[1] for entry in policy.seen if entry[0] == "start"]  # type: ignore[attr-defined]
    assert starts == ["s1", "s2"]


@pytest.mark.parametrize("transport", DRIVER_TRANSPORTS)
def test_egos_on_different_settings_at_once_keep_both_policies(
    policies: Dict[str, BaseDriver], transport: str, tmp_path: Path
) -> None:
    """Sessions open at once keep every policy they use; once they close, a
    case on one of them stops the other."""
    one, other = _settings_files(tmp_path, 2)
    first = _open(transport, one, "a")
    second = _open(transport, other, "b")
    try:
        assert set(egodriver_client._SERVED) == {("records", one), ("records", other)}
        for step, client in enumerate((first, second)):
            now = (step + 1) * 100_000
            client.submit_egomotion_observation([_observation(now)])
            assert client.drive(now, now + 100_000).trajectory.poses
    finally:
        first.close_session()
        second.close_session()
    _case(transport, one, "c")
    assert list(egodriver_client._SERVED) == [("records", one)]


def test_a_session_that_fails_to_start_claims_nothing(
    policies: Dict[str, BaseDriver], tmp_path: Path
) -> None:
    refused, settings = _settings_files(tmp_path, 2)
    client = EgoDriverGrpcClient(
        DriverClientConfig(
            policy="refuses", policy_settings=refused, transport="direct", cameras=()
        )
    )
    with pytest.raises(grpc.RpcError):
        client.start_session("s1", "scene")
    _case("direct", settings, "s2")
    assert list(egodriver_client._SERVED) == [("records", settings)]


def test_the_runs_unix_socket_is_its_own(policies: Dict[str, BaseDriver]) -> None:
    address = egodriver_client._serve_on_unix_socket("records")
    path = Path(address.removeprefix("unix://"))
    assert path.is_socket()
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
    # $TMPDIR, or /tmp when $TMPDIR would make the path too long for a socket.
    assert path.parent.parent in (Path(tempfile.gettempdir()), Path("/tmp"))
    # A second run in this process (another scenario) reuses it.
    assert egodriver_client._serve_on_unix_socket("records") == address


@pytest.fixture
def short_tmpdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """*tmp_path* as ``$TMPDIR``, with the unix transport's socket path check out of the way.

    The socket path limit is lifted so a long *tmp_path* never falls back to a real
    ``/tmp`` directory.
    """
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(egodriver_client, "_MAX_SOCKET_PATH", 1 << 16)
    yield tmp_path


def test_a_policy_that_fails_to_load_leaves_no_socket_directory(
    policies: Dict[str, BaseDriver],
    short_tmpdir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def bad(spec: str) -> BaseDriver:
        raise ImportError("no such policy")

    monkeypatch.setattr(egodriver_client, "load_policy", bad)
    for _ in range(3):  # every case of a batch retries: nothing keeps the failure
        with pytest.raises(ImportError, match="no such policy"):
            egodriver_client._serve_on_unix_socket("foo:Bar")
    assert list(short_tmpdir.iterdir()) == []


@pytest.mark.parametrize("failing", ["build", "start"])
def test_a_server_that_fails_to_start_leaves_no_socket_directory(
    policies: Dict[str, BaseDriver],
    short_tmpdir: Path,
    monkeypatch: pytest.MonkeyPatch,
    failing: str,
) -> None:
    servers: list[_UnstartableServer] = []

    def build(policy: BaseDriver, **kwargs: Any) -> Any:
        assert Path(kwargs["host"].removeprefix("unix://")).parent.is_dir()
        if failing == "build":
            raise RuntimeError("cannot bind")
        servers.append(_UnstartableServer())
        return servers[-1], 0

    monkeypatch.setattr(egodriver_client, "build_server", build)
    for _ in range(3):
        with pytest.raises(RuntimeError, match="cannot bind"):
            egodriver_client._serve_on_unix_socket("records")
    assert list(short_tmpdir.iterdir()) == []
    assert list(policies) == ["records"]  # the policy itself loaded, once
    # #2321: each server that did not start was stopped, not left behind.
    assert [server.stopped for server in servers] == [[None]] * len(servers)


class _UnstartableServer:
    """A gRPC server whose start fails; records its stops."""

    def __init__(self) -> None:
        self.stopped: list[Any] = []

    def start(self) -> None:
        raise RuntimeError("cannot bind")

    def stop(self, grace: Any) -> None:
        self.stopped.append(grace)


def test_an_in_process_server_that_fails_to_start_is_stopped(
    policies: Dict[str, BaseDriver], monkeypatch: pytest.MonkeyPatch
) -> None:
    servers: list[_UnstartableServer] = []

    def build(policy: BaseDriver, **kwargs: Any) -> Any:
        servers.append(_UnstartableServer())
        return servers[-1], 12345

    monkeypatch.setattr(egodriver_client, "build_server", build)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="cannot bind"):
            egodriver_client._serve_in_process("records")
    assert [server.stopped for server in servers] == [[None], [None]]


def test_unix_dials_a_policy_in_another_process() -> None:
    """A policy serving on a Unix socket is dialled at driver.address; any release serves one."""
    stub = _StubPolicy()
    directory = tempfile.mkdtemp(prefix="acs-test-")
    address = f"unix://{directory}/policy.sock"
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=2))
    egodriver_pb2_grpc.add_EgodriverServiceServicer_to_server(stub, server)
    server.add_insecure_port(address)
    server.start()
    config = DriverClientConfig(
        address=address, transport="unix", cameras=(), timeout_s=10.0
    )
    client = EgoDriverGrpcClient(config)
    try:
        client.start_session("session-1", "scene")
        outcome = client.drive(0, 100_000)
    finally:
        client.close_session()
        # stop() unlinks the socket asynchronously: wait for it, then remove
        # whatever is left, so the directory is never "not empty".
        server.stop(grace=None).wait()
        shutil.rmtree(directory, ignore_errors=True)
    assert len(outcome.trajectory.poses) == 4
    assert [s.session_uuid for s in stub.sessions] == ["session-1"]
