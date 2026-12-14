"""Run the ROS message path with a controlled component publication schedule."""

import os
from contextlib import closing

import numpy as np
import pytest
from t4scene import ControlOutput, PlanningOutput, SceneMetadata, T4Frame, T4Scene
from t4scene.data.ego import EgoShape, EgoStatus, planar_pose_3d

planning = pytest.importorskip("autoware_testing.planning")
pytest.importorskip("t4scene_ros")
pytest.importorskip("autoware_adapi_v1_msgs.msg")
from autoware_carla_scenario.driver.lockstep.reference import Reference  # noqa: E402
from autoware_carla_scenario.driver.lockstep import trajectory_controller  # noqa: E402
from autoware_carla_scenario.driver.lockstep import controller as node  # noqa: E402


def _decision(stamp, *, wheel_base=2.85, steering=0.07, ego_x=2.0):
    ego = EgoStatus.from_planar(
        ego_pose=np.array([ego_x, 0.0, 0.0]),
        ego_velocity=np.array([2.0, 0.0]),
        ego_acceleration=np.array([0.25, 0.0]),
        ego_shape=EgoShape(
            length=4.5, width=1.8, wheel_base=wheel_base, base_link_to_front=3.9
        ),
        angular_velocity_3d=np.array([0.0, 0.0, 0.1]),
        tire_steering_angle=steering,
        tire_steering_timestamp_ns=stamp,
        acceleration_timestamp_ns=stamp,
        odometry_timestamp_ns=stamp,
    )
    frame = T4Frame(
        0,
        stamp,
        ego_status=ego,
        global_origin_3d=planar_pose_3d(np.array([10.0, 20.0, np.pi / 2])).filled(0.0),
    )
    poses = np.zeros((1, 50, 3))
    poses[0, :, 0] = np.arange(1, 51) * 0.2
    scene = T4Scene.from_frames(SceneMetadata("live"), [frame])
    return scene, Reference.from_scene(scene, PlanningOutput(stamp, 100_000_000, poses))


@pytest.fixture
def adapters(tmp_path, monkeypatch):
    instances = []

    class Adapter:
        def __init__(self, config):
            instances.append(self)
            self.config = config
            self.calls = []
            self.stale = False
            self.publish = True

        def start(self):
            self.active = True

        def close(self):
            self.active = False

        def tick(self, inputs):
            assert self.active
            self.calls.append(inputs)
            result = planning.PlanningOutput(stamp=inputs.stamp)
            if inputs.odometry is not None:
                command = node.Control()
                if not self.stale:
                    command.stamp = inputs.stamp
                command.longitudinal.acceleration = -0.25
                self.last_message = command
                result.extra["command"] = command
                if self.publish:
                    result.updated_fields = frozenset({"command"})
            return result

    monkeypatch.setattr(node, "PlannerAdapter", Adapter)
    (tmp_path / "test.yaml").write_text(
        "/**:\n  ros__parameters: {ctrl_period: 0.03, wheel_base: 2.85}\n"
    )
    return instances


@pytest.fixture
def controller(tmp_path, adapters):
    instance = node.LockstepFollower(tmp_path, ["test.yaml"])
    try:
        yield instance, adapters[0]
    finally:
        instance.close()


def test_local_follower_uses_the_plan_anchor_and_latest_feedback(adapters, tmp_path):
    config = tmp_path / "controller.yaml"
    config.write_text("params_dir: .\ncontroller_files: [test.yaml]\n")
    with closing(trajectory_controller(str(config))) as tracker:
        scene, ref = _decision(100_000_000)
        ref.plan.longitudinal_velocity_mps = np.full((1, 50), 1.75)
        ref.plan.acceleration_mps2 = np.full((1, 50), 0.2)
        ref.plan.front_wheel_angle_rad = np.full((1, 50), 0.01)
        plan = ref.plan
        assert tracker.period_ns == 30_000_000
        message = scene.to_proto()
        message.map.sha256 = "a" * 64
        assert tracker.step(message, plan, control=False) is None
        assert not adapters[0].calls
        feedback, _ = _decision(120_000_000, ego_x=2.04)
        command = tracker.step(feedback.to_proto(), None, control=True)
        assert isinstance(command, ControlOutput)
        output = command
        assert output.timestamp_ns == 120_000_000
        assert output.acceleration_mps2 == -0.25
        first = adapters[0].calls[-1]
        start = first.trajectory.points[0]
        assert start.pose.position.y == pytest.approx(22.0)
        assert start.longitudinal_velocity_mps == pytest.approx(1.75)
        assert start.acceleration_mps2 == pytest.approx(0.2)
        assert start.front_wheel_angle_rad == pytest.approx(0.01)
        assert first.odometry.pose.pose.position.y == pytest.approx(22.04)
        later, _ = _decision(150_000_000, ego_x=2.1)
        tracker.step(later.to_proto(), None, control=True)
        assert adapters[0].calls[-1].trajectory is None
    assert not adapters[0].active
    with closing(trajectory_controller(str(config))) as retry:
        assert retry.step(message, None, control=True) is None
        with pytest.raises(ValueError, match="reference timestamp"):
            retry.step(feedback.to_proto(), plan, control=True)
        assert not adapters[1].calls


def test_plan_arrival_hold_and_same_tick_replacement(controller):
    driver, adapter = controller
    _, ref = _decision(100_000_000)
    for ms in range(120, 301, 30):
        scene, fresh = _decision(ms * 1_000_000, ego_x=ms * 0.002)
        if ms == 210:
            _, ref = _decision(200_000_000)
        if ms == 300:
            ref = fresh
        output = driver.control(scene, ref)
        assert output.timestamp_ns == ms * 1_000_000
        assert output.acceleration_mps2 == -0.25
    warmup, *ticks = adapter.calls
    assert not adapter.last_message.longitudinal.is_defined_acceleration
    assert warmup.stamp.nanosec == 90_000_000
    assert warmup.odometry is warmup.trajectory is None
    assert not warmup.extra
    assert "mode" in ticks[0].extra
    assert all(set(t.extra) == {"steering"} for t in ticks[1:])
    assert [
        (t.stamp.nanosec, t.trajectory.header.stamp.nanosec)
        for t in ticks
        if t.trajectory
    ] == [
        (120_000_000, 100_000_000),
        (210_000_000, 200_000_000),
        (300_000_000, 300_000_000),
    ]
    first = ticks[0]
    assert first.odometry.pose.pose.position.y == pytest.approx(20.24)
    assert first.odometry.twist.twist.linear.x == pytest.approx(2.0)
    assert first.odometry.twist.twist.angular.z == pytest.approx(0.1)
    assert first.extra["steering"].steering_tire_angle == pytest.approx(0.07)
    assert first.acceleration.accel.accel.linear.x == pytest.approx(0.25)
    assert first.trajectory.points[0].pose.position.y == pytest.approx(22.0)
    assert first.trajectory.points[1].pose.position.y == pytest.approx(22.2)
    assert first.trajectory.points[0].time_from_start.nanosec == 0
    assert first.trajectory.points[0].longitudinal_velocity_mps == pytest.approx(2.0)
    driver.close()
    assert not adapter.active
    with pytest.raises(RuntimeError, match="closed"):
        driver.control(scene, ref)


def test_node_receives_optimized_motion_including_explicit_zero(controller):
    driver, adapter = controller
    scene, ref = _decision(30_000_000)
    plan = ref.plan
    plan.longitudinal_velocity_mps = np.linspace(0.0, 1.0, 50)[None]
    plan.acceleration_mps2 = np.linspace(0.5, -0.1, 50)[None]
    plan.front_wheel_angle_rad = np.full((1, 50), -0.2)
    driver.control(scene, ref)
    points = adapter.calls[0].trajectory.points
    for field in (
        "longitudinal_velocity_mps",
        "acceleration_mps2",
        "front_wheel_angle_rad",
    ):
        samples = getattr(plan, field)[0]
        np.testing.assert_allclose(
            [getattr(p, field) for p in points], np.r_[samples[0], samples]
        )


@pytest.mark.parametrize(
    "publish,error", [(False, "no command"), (True, "stale command")]
)
def test_missing_or_stale_output_is_an_error(controller, publish, error):
    driver, adapter = controller
    driver.control(*_decision(30_000_000))
    assert len(adapter.calls) == 1
    adapter.publish = publish
    adapter.stale = True
    with pytest.raises(RuntimeError, match=error):
        driver.control(*_decision(60_000_000))


def test_plan_at_clock_zero_keeps_the_same_offset_for_feedback_and_new_plans(
    controller,
):
    driver, adapter = controller
    _, first = _decision(0)
    _, later = _decision(100_000_000)
    for ms in (0, 30, 60, 90, 120):
        scene, _ = _decision(ms * 1_000_000)
        output = driver.control(scene, first if ms < 100 else later)
        assert output.timestamp_ns == ms * 1_000_000
        tick = adapter.calls[-1]
        assert tick.stamp.nanosec == (ms + 30) * 1_000_000
        assert (
            tick.odometry.header.stamp == tick.acceleration.header.stamp == tick.stamp
        )
        assert tick.extra["steering"].stamp == tick.stamp
    assert adapter.calls[0].extra["mode"].stamp == adapter.calls[0].stamp
    assert [
        tick.trajectory.header.stamp.nanosec
        for tick in adapter.calls
        if tick.trajectory
    ] == [30_000_000, 130_000_000]


def test_invalid_vehicle_feedback_or_control_period_fails_before_ticking(controller):
    driver, adapter = controller
    with pytest.raises(ValueError, match="wheel base"):
        driver.control(*_decision(0, wheel_base=3.1))
    with pytest.raises(ValueError, match="tire steering angle"):
        driver.control(*_decision(0, steering=None))
    driver.control(*_decision(0))
    with pytest.raises(ValueError, match="expected a 30000000 ns control tick"):
        driver.control(*_decision(100_000_000))
    assert len(adapter.calls) == 1


@pytest.mark.parametrize("reverse_speed", [False, True])
def test_node_rejects_reverse_motion(controller, reverse_speed):
    driver, adapter = controller
    scene, ref = _decision(0)
    if reverse_speed:
        ref.plan.longitudinal_velocity_mps = np.full((1, 50), -0.1)
    else:
        ref.plan.poses[..., 0] *= -1
    with pytest.raises(ValueError, match="only supports forward"):
        driver.control(scene, ref)
    assert not adapter.calls


def test_first_candidate_uses_supplied_speed_to_fill_missing_acceleration(controller):
    driver, adapter = controller
    scene, ref = _decision(0)
    plan = ref.plan
    plan.poses = np.concatenate([plan.poses, -plan.poses])
    plan.longitudinal_velocity_mps = np.stack([np.linspace(0, 1, 50), np.ones(50)])
    driver.control(scene, ref)
    points = adapter.calls[0].trajectory.points[1:]
    np.testing.assert_allclose(
        [p.longitudinal_velocity_mps for p in points], plan.longitudinal_velocity_mps[0]
    )
    np.testing.assert_allclose([p.acceleration_mps2 for p in points[:-1]], 10 / 49)
    np.testing.assert_array_equal([p.front_wheel_angle_rad for p in points], 0.0)


def test_private_clock_and_controller_settings(tmp_path, adapters):
    with closing(
        node.LockstepFollower(
            tmp_path, ["test.yaml"], control_period_s=0.05, domain_id=23
        )
    ) as driver:
        assert driver.period_ns == 50_000_000
        config = adapters[0].config
        assert config.domain_id == 23
        (component,) = config.components
        assert component.parameters["ctrl_period"] == 0.05
        assert component.parameters["lateral_controller_mode"] == "mpc"
        assert component.parameters["longitudinal_controller_mode"] == "pid"
        assert not component.use_intra_process_comms
        assert config.clock_topic == component.namespace + "/clock"
        assert component.remappings["/clock"] == config.clock_topic
    with closing(node.LockstepFollower(tmp_path, ["test.yaml"])):
        assert config.clock_topic != adapters[1].config.clock_topic


@pytest.mark.parametrize("offset_ns", [-1, 5_000_000_001])
def test_control_rejects_a_future_or_expired_plan(controller, offset_ns):
    driver, adapter = controller
    _, ref = _decision(100_000_000)
    scene, _ = _decision(100_000_000 + offset_ns)
    with pytest.raises(ValueError, match="outside the reference trajectory"):
        driver.control(scene, ref)
    assert not adapter.calls


def test_control_accepts_last_reference_point(controller):
    driver, _ = controller
    _, ref = _decision(100_000_000)
    scene, _ = _decision(5_100_000_000)
    assert driver.control(scene, ref).timestamp_ns == 5_100_000_000


@pytest.mark.parametrize(
    "overrides",
    [
        {"controller_files": []},
        {"controller_files": "test.yaml"},
        {"control_period_s": -0.1},
        {"control_period_s": True},
        {"control_period_s": float("nan")},
        {"wheel_base_atol_m": -0.1},
    ],
)
def test_invalid_parameters_do_not_start_a_component(tmp_path, adapters, overrides):
    options = {"controller_files": ["test.yaml"], **overrides}
    with pytest.raises(ValueError):
        node.LockstepFollower(tmp_path, **options)
    assert not adapters


def test_real_follower_can_start_at_zero() -> None:
    """Exercise the ROS timer with a planner that needs no warm-up history."""
    config = os.environ.get("ACS_LOCKSTEP_CONFIG")
    if not config:
        pytest.skip("Set ACS_LOCKSTEP_CONFIG to test the installed Autoware node")
    with closing(trajectory_controller(config)) as follower:
        for tick in range(4):
            now = tick * follower.period_ns
            scene, reference = _decision(
                now, wheel_base=follower._wheel_base, ego_x=now * 2e-9
            )
            output = follower.step(
                scene.to_proto(), reference.plan if tick == 0 else None, control=True
            )
            assert output is not None
            assert output.timestamp_ns == now
