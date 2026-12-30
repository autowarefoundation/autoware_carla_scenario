"""Autoware's localization estimate as a metric: from the bridge, recorded
with every frame, against the ground truth at the estimate's stamp
(docs/metrics.md, "Localization")."""

from __future__ import annotations

import math
from concurrent import futures
from types import SimpleNamespace
from typing import Any, Iterator

import grpc
import pytest

from autoware_carla_scenario import metrics
from autoware_carla_scenario.autoware_bridge import (
    AutowareBridgeConfig,
    BridgePose,
    GrpcAutowareBridgeServer,
)
from autoware_carla_scenario.autoware_bridge._proto import autoware_bridge_pb2 as pb2
from autoware_carla_scenario.autoware_bridge._proto import (
    autoware_bridge_pb2_grpc as pb2_grpc,
)
from autoware_carla_scenario.autoware_bridge.grpc_server import _pose_to_proto
from autoware_carla_scenario.autoware_bridge.ros_bridge.client import (
    LocalizationForwarder,
    ScenarioBridgeClient,
)
from autoware_carla_scenario.conditions import ComparisonRule, MetricCondition
from autoware_carla_scenario.constants import EGO_ROLE_NAME
from autoware_carla_scenario.ego_localization import (
    TRUTH_SLACK_S,
    LocalizationEstimate,
    clear_ego_localization,
    ego_localization,
    localization_reading,
    publish_ego_localization,
    truth_at,
)
from autoware_carla_scenario.metric_batch import evaluate_metrics
from autoware_carla_scenario.metric_frames import ActorFrame, Frame, FrameRecorder
from autoware_carla_scenario.metrics import (
    BUILT_IN_METRICS,
    LOCALIZATION_AGE_S,
    LOCALIZATION_ERROR_M,
    LOCALIZATION_LATERAL_ERROR_M,
    LOCALIZATION_LONGITUDINAL_ERROR_M,
    LOCALIZATION_METRICS,
    LOCALIZATION_YAW_ERROR_DEG,
    read_metric,
)

# ---------------------------------------------------------------------------
# The ground truth and the error
# ---------------------------------------------------------------------------


def test_the_truth_is_interpolated_at_the_stamp() -> None:
    track = [(1.0, 0.0, 0.0, 170.0), (2.0, 10.0, 4.0, -170.0)]

    x, y, yaw = truth_at(track, 1.25)  # type: ignore[misc]

    assert (x, y) == pytest.approx((2.5, 1.0))
    # The short way round through 180, not back through 0.
    assert yaw == pytest.approx(175.0)


def test_a_stamp_outside_the_track_has_no_truth() -> None:
    track = [(1.0, 0.0, 0.0, 0.0), (2.0, 10.0, 0.0, 0.0)]

    assert truth_at(track, 1.0 - TRUTH_SLACK_S / 2) == (0.0, 0.0, 0.0)
    assert truth_at(track, 2.0 + TRUTH_SLACK_S / 2) == (10.0, 0.0, 0.0)
    assert truth_at(track, 1.0 - 2 * TRUTH_SLACK_S) is None
    assert truth_at(track, 2.0 + 2 * TRUTH_SLACK_S) is None
    assert truth_at([], 1.0) is None


def test_the_error_is_measured_at_base_link_along_and_across_the_heading() -> None:
    # The ego's origin at (10, 0) heading +90 deg (CARLA +y); base_link 1.5 m
    # behind it is (10, -1.5).  The estimate is 0.3 m ahead and 0.4 m to the
    # side of that, and 2 deg off.
    estimate = LocalizationEstimate(5.0, 10.4, -1.2, 0.0, 92.0, -1.5)

    reading = localization_reading(estimate, (10.0, 0.0, 90.0), 5.1)

    assert reading.position_m == pytest.approx(0.5)
    assert reading.longitudinal_m == pytest.approx(0.3)
    assert reading.lateral_m == pytest.approx(0.4)
    assert reading.yaw_deg == pytest.approx(2.0)
    assert reading.age_s == pytest.approx(0.1)


def test_a_heading_error_is_not_a_position_error() -> None:
    """Compared at base_link, where the stack localizes: a turned estimate
    at the right place is off in heading only."""
    heading = math.radians(-179.0)
    estimate = LocalizationEstimate(
        0.0, -1.5 * math.cos(heading), -1.5 * math.sin(heading), 0.0, 179.0, -1.5
    )

    reading = localization_reading(estimate, (0.0, 0.0, -179.0), None)

    assert reading.position_m == pytest.approx(0.0, abs=1e-9)
    assert reading.yaw_deg == pytest.approx(2.0)
    assert reading.age_s is None


def test_without_a_truth_only_the_age_is_read() -> None:
    estimate = LocalizationEstimate(1.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    reading = localization_reading(estimate, None, 3.0)

    assert reading.position_m is None
    assert reading.yaw_deg is None
    assert reading.age_s == pytest.approx(2.0)


# ---------------------------------------------------------------------------
# The metrics, replayed from the recorded frames
# ---------------------------------------------------------------------------


def _ego(x: float, y: float = 0.0, yaw: float = 0.0) -> ActorFrame:
    return ActorFrame(
        id=1,
        type_id="vehicle.ego",
        role=str(EGO_ROLE_NAME),
        base_type="car",
        x=x,
        y=y,
        z=0.0,
        roll=0.0,
        pitch=0.0,
        yaw=yaw,
        vx=10.0,
        vy=0.0,
        vz=0.0,
        extent=(2.4, 1.0, 0.8),
    )


def _drive(estimates: dict[int, LocalizationEstimate], ticks: int = 6) -> list[Frame]:
    """The ego at 10 m/s along +x, a tick every 0.05 s of a world whose
    clock is 100 s ahead of the run's; *estimates* by tick."""
    return [
        Frame(
            i,
            0.05 * i,
            None,
            (_ego(0.5 * i),),
            100.0 + 0.05 * i,
            estimates.get(i),
        )
        for i in range(ticks)
    ]


def test_the_metrics_are_unread_off_a_live_world() -> None:
    for key in LOCALIZATION_METRICS:
        assert read_metric(key, SimpleNamespace()) is None  # type: ignore[arg-type]
        metric = BUILT_IN_METRICS[key]
        assert metric.aggregation == "max"
        assert not metric.boolean
    assert BUILT_IN_METRICS[LOCALIZATION_YAW_ERROR_DEG].unit == "deg"
    assert BUILT_IN_METRICS[LOCALIZATION_AGE_S].unit == "s"
    assert BUILT_IN_METRICS[LOCALIZATION_ERROR_M].unit == "m"


def test_a_late_estimate_is_compared_where_the_ego_was_at_its_stamp() -> None:
    """Latency is not error: an estimate one tick old, exact for its stamp,
    reads 0 m off and 0.05 s old, though the ego has moved 0.5 m since."""
    # base_link 1.5 m behind the origin, the ego heading +x.
    late = {
        i: LocalizationEstimate(
            100.0 + 0.05 * (i - 1), 0.5 * (i - 1) - 1.5, 0.0, 0.0, 0.0, -1.5
        )
        for i in range(1, 6)
    }

    series = evaluate_metrics(_drive(late), None, list(LOCALIZATION_METRICS))

    assert series[LOCALIZATION_ERROR_M].values[0] is None  # no estimate yet
    for key in (
        LOCALIZATION_ERROR_M,
        LOCALIZATION_LATERAL_ERROR_M,
        LOCALIZATION_LONGITUDINAL_ERROR_M,
        LOCALIZATION_YAW_ERROR_DEG,
    ):
        assert series[key].values[1:] == pytest.approx([0.0] * 5, abs=1e-9)
    assert series[LOCALIZATION_AGE_S].values[1:] == pytest.approx([0.05] * 5)
    assert series[LOCALIZATION_AGE_S].times == pytest.approx(
        [0.05 * i for i in range(6)]
    )


def test_an_estimate_off_the_ego_reads_its_error() -> None:
    off = {3: LocalizationEstimate(100.15, 1.5 - 1.5 + 0.6, 0.8, 0.0, -3.0, -1.5)}

    series = evaluate_metrics(_drive(off), None, list(LOCALIZATION_METRICS))

    assert series[LOCALIZATION_ERROR_M].values[3] == pytest.approx(1.0)
    assert series[LOCALIZATION_LONGITUDINAL_ERROR_M].values[3] == pytest.approx(0.6)
    assert series[LOCALIZATION_LATERAL_ERROR_M].values[3] == pytest.approx(0.8)
    assert series[LOCALIZATION_YAW_ERROR_DEG].values[3] == pytest.approx(3.0)
    assert series[LOCALIZATION_AGE_S].values[3] == pytest.approx(0.0, abs=1e-9)
    assert series[LOCALIZATION_ERROR_M].values[4] is None


def test_a_stalled_localization_grows_old_and_is_still_compared() -> None:
    stale = LocalizationEstimate(100.05, 0.5 - 1.5, 0.0, 0.0, 0.0, -1.5)
    frames = _drive({i: stale for i in range(1, 6)})

    series = evaluate_metrics(frames, None, [LOCALIZATION_ERROR_M, LOCALIZATION_AGE_S])

    assert series[LOCALIZATION_ERROR_M].values[1:] == pytest.approx([0.0] * 5, abs=1e-9)
    assert series[LOCALIZATION_AGE_S].values[1:] == pytest.approx(
        [0.0, 0.05, 0.10, 0.15, 0.20]
    )


def test_without_the_world_s_clock_nothing_is_compared() -> None:
    estimate = LocalizationEstimate(0.05, 0.0, 0.0, 0.0, 0.0, 0.0)
    frames = [Frame(i, 0.05 * i, None, (_ego(0.0),), None, estimate) for i in range(3)]

    series = evaluate_metrics(frames, None, list(LOCALIZATION_METRICS))

    for key in LOCALIZATION_METRICS:
        assert series[key].values == [None, None, None]


def _off_by(i: int, metres: float) -> LocalizationEstimate:
    """The estimate in tick *i* of :func:`_drive`, *metres* to the left of
    the ego's ``base_link`` (1.5 m behind its origin) at its stamp."""
    return LocalizationEstimate(100.0 + 0.05 * i, 0.5 * i - 1.5, metres, 0.0, 0.0, -1.5)


def _judged(key: str, value: float, series: Any) -> Any:
    condition = MetricCondition(
        key, ComparisonRule.GREATER_THAN, value, label=f"{key} > {value}"
    )
    metric = series[key]
    return condition.judge(metric.times, metric.values, metric.times[-1])


@pytest.mark.parametrize("field", ["x", "y", "yaw"])
@pytest.mark.parametrize("broken", [math.nan, math.inf])
def test_a_broken_estimate_fails_the_run_loudly(field: str, broken: float) -> None:
    """An estimate gone NaN (a diverged EKF) reads ``inf`` off, which fails
    any ``>`` rule, rather than nothing, which passes it as clear (#4486)."""
    estimates = {i: _off_by(i, 0.1) for i in range(20)}
    for i in range(20, 40):
        good = _off_by(i, 0.1)
        estimates[i] = LocalizationEstimate(
            good.stamp_s,
            broken if field == "x" else good.x,
            broken if field == "y" else good.y,
            good.z,
            broken if field == "yaw" else good.yaw,
            good.base_link_offset_m,
        )

    series = evaluate_metrics(_drive(estimates, 40), None, list(LOCALIZATION_METRICS))

    for key in (
        LOCALIZATION_ERROR_M,
        LOCALIZATION_LATERAL_ERROR_M,
        LOCALIZATION_LONGITUDINAL_ERROR_M,
        LOCALIZATION_YAW_ERROR_DEG,
    ):
        assert series[key].values[20:] == [math.inf] * 20
    assert series[LOCALIZATION_ERROR_M].values[:20] == pytest.approx([0.1] * 20)
    assert series[LOCALIZATION_AGE_S].values[20:] == pytest.approx([0.0] * 20, abs=1e-9)
    assert _judged(LOCALIZATION_ERROR_M, 1.0, series) is not None
    assert _judged(LOCALIZATION_YAW_ERROR_DEG, 5.0, series) is not None


def test_a_finite_estimate_reads_as_it_did() -> None:
    """The guard on a broken estimate leaves a finite one's reading as it
    was: off by 0.1 m across, 2 degrees, and clear of a 1 m rule."""
    estimate = LocalizationEstimate(100.0, -1.5, 0.1, 0.0, 2.0, -1.5)
    reading = localization_reading(estimate, (0.0, 0.0, 0.0), 100.05)
    assert reading.position_m == pytest.approx(0.1)
    assert reading.lateral_m == pytest.approx(0.1)
    assert reading.longitudinal_m == pytest.approx(0.0, abs=1e-12)
    assert reading.yaw_deg == pytest.approx(2.0)
    assert reading.age_s == pytest.approx(0.05)

    clean = {i: _off_by(i, 0.1) for i in range(40)}
    series = evaluate_metrics(_drive(clean, 40), None, list(LOCALIZATION_METRICS))
    assert series[LOCALIZATION_ERROR_M].values == pytest.approx([0.1] * 40)
    assert _judged(LOCALIZATION_ERROR_M, 1.0, series) is None
    assert _judged(LOCALIZATION_YAW_ERROR_DEG, 5.0, series) is None


def test_a_broken_estimate_without_a_truth_still_reads_nothing() -> None:
    """No ground truth at its stamp is no reading, broken estimate or not."""
    estimate = LocalizationEstimate(100.0, math.nan, 0.0, 0.0, 0.0, -1.5)
    reading = localization_reading(estimate, None, 100.0)
    assert reading.position_m is None
    assert reading.yaw_deg is None


def test_the_replay_leaves_no_reading_behind() -> None:
    estimate = LocalizationEstimate(100.0, -1.5, 0.0, 0.0, 0.0, -1.5)
    evaluate_metrics(_drive({0: estimate}), None, [LOCALIZATION_ERROR_M])

    for key in LOCALIZATION_METRICS:
        assert metrics._RUN.get(key) is None  # noqa: SLF001


# ---------------------------------------------------------------------------
# Recording
# ---------------------------------------------------------------------------


class _World:
    def get_actors(self) -> list[Any]:
        return []

    def get_snapshot(self) -> Any:
        return SimpleNamespace(frame=7, timestamp=SimpleNamespace(elapsed_seconds=42.5))


@pytest.fixture
def _no_estimate() -> Iterator[None]:
    clear_ego_localization()
    yield
    clear_ego_localization()


@pytest.mark.usefixtures("_no_estimate")
def test_a_frame_records_the_world_s_clock_and_the_published_estimate() -> None:
    recorder = FrameRecorder()
    recorder.record(_World(), 1.0, None)  # type: ignore[arg-type]
    estimate = LocalizationEstimate(42.45, 1.0, 2.0, 3.0, 4.0, -1.5)
    publish_ego_localization(estimate)
    assert ego_localization() is estimate
    recorder.record(_World(), 1.05, None)  # type: ignore[arg-type]

    first, second = recorder.frames
    assert (first.world_t, first.localization) == (42.5, None)
    assert (second.world_t, second.localization) == (42.5, estimate)


# ---------------------------------------------------------------------------
# Over the bridge
# ---------------------------------------------------------------------------


@pytest.fixture
def bridge() -> Iterator[GrpcAutowareBridgeServer]:
    server = GrpcAutowareBridgeServer(AutowareBridgeConfig(address="localhost:0"))
    try:
        yield server
    finally:
        server.close()


def _wire_pose(x: float, y: float, yaw: float) -> pb2.Pose:
    return _pose_to_proto(BridgePose.from_yaw(x=x, y=y, z=0.0, yaw=yaw))


def test_the_server_keeps_the_newest_estimate(
    bridge: GrpcAutowareBridgeServer,
) -> None:
    assert bridge.latest_localization() is None
    client = ScenarioBridgeClient(f"localhost:{bridge.port}")
    try:
        client.report_localization(3.0, _wire_pose(1.0, 2.0, 0.5), timeout=5.0)
        # Out of order, on the server's thread pool: the older is not kept.
        client.report_localization(2.0, _wire_pose(9.0, 9.0, 0.0), timeout=5.0)
    finally:
        client.close()

    report = bridge.latest_localization()
    assert report is not None
    assert report.stamp_s == 3.0
    assert (report.pose.position.x, report.pose.position.y) == (1.0, 2.0)
    assert report.pose.yaw() == pytest.approx(0.5)


def test_a_new_session_forgets_the_estimate(
    bridge: GrpcAutowareBridgeServer,
) -> None:
    bridge._record_localization(1.0, BridgePose.from_yaw(0.0, 0.0, 0.0, 0.0))  # noqa: SLF001
    bridge.close()
    bridge.start()

    assert bridge.latest_localization() is None


def test_a_stale_estimate_from_the_last_world_does_not_hold_off_the_run_s(
    bridge: GrpcAutowareBridgeServer,
) -> None:
    """A stamp far behind the one kept is a simulation that restarted, not a
    report taken out of order: kept, an estimate on the last world's clock
    arriving after the session began dropped every estimate of the run until
    its clock caught up (#3193)."""
    stale = BridgePose.from_yaw(100.0, 0.0, 0.0, 0.0)
    bridge._record_localization(300.0, stale)  # noqa: SLF001
    for i in range(1, 4):
        pose = BridgePose.from_yaw(5.0 + i, 0.0, 0.0, 0.0)
        bridge._record_localization(0.05 * i, pose)  # noqa: SLF001
        report = bridge.latest_localization()
        assert report is not None
        assert report.stamp_s == pytest.approx(0.05 * i)
        assert report.pose.position.x == 5.0 + i
    # Out of order by a few ticks is still the later one kept.
    bridge._record_localization(0.1, stale)  # noqa: SLF001
    report = bridge.latest_localization()
    assert report is not None and report.pose.position.x == 8.0


class _StubServer(pb2_grpc.AutowareBridgeServicer):
    def __init__(self) -> None:
        self.stamps: list[float] = []

    def ReportLocalization(self, request, context):  # noqa: N802, ANN001
        self.stamps.append(request.stamp_s)
        return pb2.ReportLocalizationResponse()


@pytest.fixture
def stub() -> Iterator[tuple[_StubServer, int]]:
    servicer = _StubServer()
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=2))
    pb2_grpc.add_AutowareBridgeServicer_to_server(servicer, server)
    port = server.add_insecure_port("localhost:0")
    server.start()
    try:
        yield servicer, port
    finally:
        server.stop(grace=None)


def test_the_forwarder_reports_an_estimate_a_period_of_stamps_apart(
    stub: tuple[_StubServer, int],
) -> None:
    servicer, port = stub
    client = ScenarioBridgeClient(f"localhost:{port}")
    forwarder = LocalizationForwarder(client, 5.0, period_s=0.05)
    pose = _wire_pose(0.0, 0.0, 0.0)
    try:
        # The EKF at 50 Hz; a report every 0.05 s, and at once on a restart.
        sent = [
            forwarder.observe(t, pose) for t in (1.0, 1.02, 1.04, 1.06, 1.08, 1.11, 0.0)
        ]
    finally:
        client.close()

    assert sent == [True, False, False, True, False, True, True]
    assert servicer.stamps == pytest.approx([1.0, 1.06, 1.11, 0.0])


def test_a_failed_estimate_report_is_not_taken_as_sent(
    stub: tuple[_StubServer, int],
) -> None:
    servicer, port = stub
    dead = ScenarioBridgeClient(channel=grpc.insecure_channel("localhost:1"))
    forwarder = LocalizationForwarder(dead, 0.2, period_s=1.0)
    with pytest.raises(grpc.RpcError):
        forwarder.observe(1.0, _wire_pose(0.0, 0.0, 0.0))
    live = ScenarioBridgeClient(f"localhost:{port}")
    forwarder._client = live  # noqa: SLF001
    try:
        assert forwarder.observe(1.1, _wire_pose(0.0, 0.0, 0.0)) is True
    finally:
        live.close()
    assert servicer.stamps == pytest.approx([1.1])


def _vec(x: float = 0.0, y: float = 0.0, z: float = 0.0) -> SimpleNamespace:
    return SimpleNamespace(x=x, y=y, z=z)


class _Car:
    def __init__(self, actor_id: int, role: str, x: float, yaw: float) -> None:
        self.id = actor_id
        self.type_id = "vehicle.car"
        self.attributes = {"role_name": role}
        self.bounding_box = SimpleNamespace(
            extent=_vec(2.4, 1.0, 0.8),
            location=_vec(),
            rotation=SimpleNamespace(yaw=0.0),
        )
        self._transform = SimpleNamespace(
            location=_vec(x, 2.0 * x, 0.0),
            rotation=SimpleNamespace(roll=0.0, pitch=0.0, yaw=yaw),
        )

    def get_transform(self) -> Any:
        return self._transform

    def get_velocity(self) -> Any:
        return _vec()

    def get_control(self) -> Any:
        return SimpleNamespace(steer=0.0)

    def get_light_state(self) -> int:
        return 0


class _CarWorld(_World):
    def get_actors(self) -> list[Any]:
        return [_Car(2, "npc", 50.0, 10.0), _Car(1, "ego", 3.0, 45.0)]


def test_the_ego_pose_is_read_off_a_recorded_frame_as_off_its_actors() -> None:
    recorder = FrameRecorder()
    recorder.record(_CarWorld(), 0.0, None)  # type: ignore[arg-type]
    (frame,) = recorder.frames

    assert frame.ego_pose() == (3.0, 6.0, 45.0)
    held = Frame(frame.frame, frame.t, None, frame.actors)
    assert held.ego_pose() == (3.0, 6.0, 45.0)
    assert Frame(0, 0.0, None, ()).ego_pose() is None
