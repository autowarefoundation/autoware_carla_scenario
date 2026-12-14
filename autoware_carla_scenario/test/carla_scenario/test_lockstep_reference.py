"""Check the map-frame reference consumed by the trajectory follower."""

import numpy as np
import pytest

pytest.importorskip("t4scene_ros")
pytest.importorskip("autoware_testing.planning")

from t4scene import PlanningOutput, SceneMetadata, T4Scene  # noqa: E402
from t4scene.data.ego import EgoSequence, planar_pose_3d  # noqa: E402

from autoware_carla_scenario.driver.lockstep.reference import (  # noqa: E402
    Reference,
    reference_trajectory,
    world_pose,
)


def test_motion_from_plan_grid() -> None:
    """Derive missing motion on the supplied grid and prepend the planning origin."""
    plan = PlanningOutput(
        14, 200_000_000, np.array([[[0.6, 0.8, 0.0], [1.0, 0.8, 0.0]]])
    )
    msg = reference_trajectory(Reference(plan, np.zeros(3)))
    assert [p.time_from_start.nanosec for p in msg.points] == [
        0,
        200_000_000,
        400_000_000,
    ]
    assert [p.longitudinal_velocity_mps for p in msg.points] == pytest.approx([5, 5, 2])
    assert [p.acceleration_mps2 for p in msg.points] == pytest.approx([-15, -15, 0])
    assert [p.front_wheel_angle_rad for p in msg.points] == [0, 0, 0]


def _scene() -> T4Scene:
    """Create a nonzero planning anchor in a rotated Scene."""
    return T4Scene(
        SceneMetadata("reference"),
        np.array([1_000_000_000, 1_100_000_000]),
        current_index=1,
        ego=EgoSequence.from_planar(
            poses=np.array([[0.0, 0.0, 0.0], [2.0, 1.0, -np.pi / 2]])
        ),
        global_origin_3d=planar_pose_3d(np.array([50.0, 10.0, np.pi / 2])),
    )


def test_reference_keeps_planning_pose_and_optimized_motion() -> None:
    """Track candidate zero in its original frame after the ego moves."""
    scene = _scene()
    plan = PlanningOutput(
        1_100_000_000,
        100_000_000,
        np.array(
            [[[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], [[-1.0, 0.0, 0.0], [-2.0, 0.0, 0.0]]]
        ),
        longitudinal_velocity_mps=np.array([[2.0, 2.5], [-1.0, -1.0]]),
        acceleration_mps2=np.array([[0.75, -0.25], [0.0, 0.0]]),
        front_wheel_angle_rad=np.array([[-0.125, 0.25], [0.0, 0.0]]),
    )
    reference = Reference.from_scene(scene, plan)
    scene.global_origin_3d = np.eye(4)
    np.testing.assert_allclose(world_pose(scene), [2.0, 1.0, -np.pi / 2])
    msg = reference_trajectory(reference)
    assert msg.header.frame_id == "map"
    assert (msg.header.stamp.sec, msg.header.stamp.nanosec) == (1, 100_000_000)
    assert [p.pose.position.x for p in msg.points] == pytest.approx([49, 50, 51])
    assert [p.pose.position.y for p in msg.points] == pytest.approx([12, 12, 12])
    assert [p.longitudinal_velocity_mps for p in msg.points] == [2.0, 2.0, 2.5]
    assert [p.acceleration_mps2 for p in msg.points] == [0.75, 0.75, -0.25]
    assert [p.front_wheel_angle_rad for p in msg.points] == [-0.125, -0.125, 0.25]


def test_partial_motion_uses_supplied_speed_for_acceleration() -> None:
    """A supplied speed takes precedence over distance even for stationary poses."""
    plan = PlanningOutput(
        0,
        100_000_000,
        np.zeros((1, 2, 3)),
        longitudinal_velocity_mps=np.array([[3.0, 3.5]]),
    )
    msg = reference_trajectory(Reference(plan, np.zeros(3)))
    assert [p.acceleration_mps2 for p in msg.points] == pytest.approx([5, 5, 0])


@pytest.mark.parametrize("negative_speed", [False, True])
def test_reverse_rejected(negative_speed: bool) -> None:
    """Check receiver-frame displacement independently of any supplied speed."""
    plan = PlanningOutput(
        0,
        100_000_000,
        np.array(
            [[[1.0, 0.0, np.pi / 2], [1.0, 1.0 if negative_speed else -1.0, 0.0]]]
        ),
        longitudinal_velocity_mps=np.array([[1.0, -1.0 if negative_speed else 1.0]]),
    )
    with pytest.raises(ValueError, match="forward"):
        reference_trajectory(Reference(plan, np.zeros(3)))


def test_reference_requires_matching_timestamp_and_known_pose() -> None:
    """A plan from another Scene anchor must not be placed at the live pose."""
    scene = _scene()
    with pytest.raises(ValueError, match="timestamp"):
        Reference.from_scene(
            scene, PlanningOutput(1_000_000_000, 100_000_000, np.zeros((1, 1, 3)))
        )
    scene.global_origin_3d = None
    with pytest.raises(ValueError, match="world origin"):
        world_pose(scene)
    scene.global_origin_3d = np.ma.array(np.eye(4))
    scene.global_origin_3d[1, 3] = np.ma.masked
    with pytest.raises(ValueError, match="known"):
        world_pose(scene)
