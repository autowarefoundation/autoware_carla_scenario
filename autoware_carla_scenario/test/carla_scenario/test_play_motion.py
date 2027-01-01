"""A SOMA motion played on a pedestrian's skeleton (PlayMotionAction).

The motion files are made here, the way ``soma.io.save_soma_npz`` writes
them, around a rig whose joint frames are laid out by hand: each joint's
local ``+X`` along its bone (``-X`` on the right side), as in SOMA's.  CARLA
is faked: a walker standing at attention, whose ``set_bones`` keeps what it
was given.
"""

from __future__ import annotations

import itertools
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator, Optional
from unittest.mock import MagicMock

import numpy as np
import pytest
import typesafe_carla.carla as carla

from autoware_carla_scenario import (
    ElapsedTimeCondition,
    PedestrianEntity,
    PedestrianEntityConfig,
    PlayMotionAction,
    SpawnTransform,
    WalkStraightAction,
)
from autoware_carla_scenario.action_state import ActionState
from autoware_carla_scenario.actions.play_motion import _Standing
from autoware_carla_scenario.actions.base import control_holder
from autoware_carla_scenario.control_domain import ControlConflictError, ControlDomain
from autoware_carla_scenario.pedestrian.skeleton import (
    CARLA_BONES,
    Matrix,
    Vector,
    WalkerRetarget,
    rotation_matrix,
    rotator,
    swing,
)
from autoware_carla_scenario.pedestrian.contract import MAX_MOTION_FPS
from autoware_carla_scenario.pedestrian.poser import motion_frame
from autoware_carla_scenario.pedestrian.soma import SOMA_JOINTS, load_soma_motion
from autoware_carla_scenario.entity.registry import register_entity, unregister_entity

FPS = 10.0
DT = 0.05


def _rz(deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _ry(deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _t_pose_orient(joint: str) -> np.ndarray:
    """A T-pose world orientation for *joint*: its bone along local ``+X``
    (``-X`` on the right), the hips facing along their local ``+Y``."""
    if joint == "Hips":
        # X up, Y forward, Z left.
        return np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    if "Leg" in joint or "Shin" in joint:
        return _rz(-90.0) if joint.startswith("Left") else _rz(90.0)
    if "Foot" in joint or "Toe" in joint:
        return _ry(-90.0) if joint.startswith("Left") else _ry(90.0)
    if joint.startswith(("Left", "Right")):
        return np.eye(3)  # an arm: left along +X, right along -X
    return _rz(90.0)  # the spine and the head: up


def _rotvec(matrix: np.ndarray) -> np.ndarray:
    angle = math.acos(max(-1.0, min(1.0, (np.trace(matrix) - 1.0) / 2.0)))
    if angle < 1e-9:
        return np.zeros(3)
    if math.pi - angle < 1e-6:
        # Half a turn: the axis is the column of R + I that is not zero.
        column = (matrix + np.eye(3))[:, int(np.argmax(np.diag(matrix)))]
        return column / np.linalg.norm(column) * math.pi
    axis = np.array(
        [
            matrix[2, 1] - matrix[1, 2],
            matrix[0, 2] - matrix[2, 0],
            matrix[1, 0] - matrix[0, 1],
        ]
    ) / (2.0 * math.sin(angle))
    return axis * angle


def _write_motion(
    path: Path,
    frames: list[dict[str, np.ndarray]],
    *,
    absolute: bool = False,
    rotvec: bool = True,
    extra: Optional[dict[str, Any]] = None,
) -> Path:
    """An ``.npz`` as ``save_soma_npz`` writes it (no Root), of *frames*: each
    a joint's rotation relative to the T-pose, by name (identity if absent)."""
    names = [name for name, _ in SOMA_JOINTS]
    orient = np.stack([np.eye(3)] + [_t_pose_orient(n) for n in names])  # Root first
    parents = dict(SOMA_JOINTS)
    poses = np.zeros((len(frames), len(names), 3, 3))
    for f, frame in enumerate(frames):
        for j, name in enumerate(names):
            relative = frame.get(name, np.eye(3))
            if absolute:
                # apply_joint_orient_local: orient_parent^T @ R @ orient.
                parent = parents[name]
                above = np.eye(3) if parent == "Root" else _t_pose_orient(parent)
                relative = above.T @ relative @ _t_pose_orient(name)
            poses[f, j] = relative
    stored: np.ndarray = poses
    if rotvec:
        stored = np.array([[_rotvec(m) for m in frame] for frame in poses])
    data: dict[str, Any] = {
        "poses": stored,
        "transl": np.zeros((len(frames), 3)),
        "joint_names": np.array(names),
        "identity_model_type": np.array("anny"),
        "identity_coeffs": np.zeros((1, 4)),
        "keep_root": np.bool_(False),
        "absolute_pose": np.bool_(absolute),
        "rotation_repr": np.array("rotvec" if rotvec else "matrix"),
        "unit": np.array("meters"),
    }
    if not absolute:
        data["joint_orient"] = orient
    data.update(extra or {})
    np.savez(path, **data)
    return path


#: The left arm raised straight up, a wave's top: the arm's rotation about the
#: forward axis carries the forearm and the hand with it.
RAISED: dict[str, np.ndarray] = {"LeftArm": _rz(90.0)}


def _close(a: Vector, b: Vector, tol: float = 1e-6) -> bool:
    return all(abs(x - y) <= tol for x, y in zip(a, b))


# ----------------------------------------------------------------------
# Reading a motion
# ----------------------------------------------------------------------


class TestLoad:
    def test_the_t_pose_points_the_bones_as_the_body_holds_them(
        self, tmp_path: Path
    ) -> None:
        motion = load_soma_motion(_write_motion(tmp_path / "m.npz", [{}]))
        frame = motion.frame(0)
        # (forward, right, up)
        assert _close(frame["LeftArm"], (0.0, -1.0, 0.0))
        assert _close(frame["RightArm"], (0.0, 1.0, 0.0))
        assert _close(frame["Spine1"], (0.0, 0.0, 1.0))
        assert _close(frame["LeftShin"], (0.0, 0.0, -1.0))
        assert _close(frame["RightFoot"], (1.0, 0.0, 0.0))

    def test_a_raised_arm_carries_its_forearm_and_hand(self, tmp_path: Path) -> None:
        motion = load_soma_motion(_write_motion(tmp_path / "m.npz", [{}, RAISED]))
        frame = motion.frame(1)
        for joint in ("LeftArm", "LeftForeArm", "LeftHand"):
            assert _close(frame[joint], (0.0, 0.0, 1.0)), joint
        assert _close(frame["RightArm"], (0.0, 1.0, 0.0))

    @pytest.mark.parametrize("rotvec", [True, False])
    def test_absolute_and_relative_poses_read_the_same(
        self, tmp_path: Path, rotvec: bool
    ) -> None:
        relative = load_soma_motion(_write_motion(tmp_path / "r.npz", [{}, RAISED]))
        absolute = load_soma_motion(
            _write_motion(
                tmp_path / "a.npz", [{}, RAISED], absolute=True, rotvec=rotvec
            )
        )
        np.testing.assert_allclose(absolute.directions, relative.directions, atol=1e-9)

    @pytest.mark.parametrize("malformed", [False, True])
    def test_an_absolute_pose_ignores_a_joint_orient(
        self, tmp_path: Path, malformed: bool
    ) -> None:
        names = [name for name, _ in SOMA_JOINTS]
        orient = (
            np.zeros((2, 3))
            if malformed
            else np.stack([np.eye(3)] + [_t_pose_orient(n) for n in names])
        )
        plain = load_soma_motion(
            _write_motion(tmp_path / "p.npz", [{}, RAISED], absolute=True)
        )
        carrying = load_soma_motion(
            _write_motion(
                tmp_path / "o.npz",
                [{}, RAISED],
                absolute=True,
                extra={"joint_orient": orient},
            )
        )
        np.testing.assert_allclose(carrying.directions, plain.directions, atol=1e-12)

    def test_the_motion_faces_the_way_its_first_frame_does(
        self, tmp_path: Path
    ) -> None:
        turned = {"Hips": _ry(90.0)}
        plain = load_soma_motion(_write_motion(tmp_path / "p.npz", [{}, RAISED]))
        facing = load_soma_motion(
            _write_motion(
                tmp_path / "t.npz", [turned, {**RAISED, **turned}], rotvec=False
            )
        )
        np.testing.assert_allclose(facing.directions, plain.directions, atol=1e-9)

    def test_the_frame_rate_is_the_file_s_unless_given(self, tmp_path: Path) -> None:
        plain = _write_motion(tmp_path / "p.npz", [{}])
        timed = _write_motion(tmp_path / "t.npz", [{}], extra={"fps": np.float32(24)})
        assert load_soma_motion(plain).fps == 30.0
        assert load_soma_motion(timed).fps == 24.0
        assert load_soma_motion(timed, fps=12.0).fps == 12.0

    def test_a_relative_pose_needs_the_t_pose(self, tmp_path: Path) -> None:
        path = _write_motion(tmp_path / "m.npz", [{}])
        with np.load(path) as data:
            kept = {k: data[k] for k in data.files if k != "joint_orient"}
        np.savez(path, **kept)
        with pytest.raises(ValueError, match="joint_orient"):
            load_soma_motion(path)

    def test_a_hand_motion_is_refused(self, tmp_path: Path) -> None:
        path = _write_motion(
            tmp_path / "m.npz", [{}], extra={"hand_type": np.array("left")}
        )
        with pytest.raises(ValueError, match="hand motion"):
            load_soma_motion(path)

    def test_a_missing_file_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_soma_motion(tmp_path / "absent.npz")


# ----------------------------------------------------------------------
# Rotations
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("pitch", "yaw", "roll"),
    [(0.0, 0.0, 0.0), (30.0, -120.0, 45.0), (-70.0, 170.0, -100.0), (10.0, 90.0, 0.0)],
)
def test_a_rotation_s_matrix_turns_back_into_it(
    pitch: float, yaw: float, roll: float
) -> None:
    back = rotator(rotation_matrix(carla.Rotation(pitch=pitch, yaw=yaw, roll=roll)))
    assert (back.pitch, back.yaw, back.roll) == pytest.approx(
        (pitch, yaw, roll), abs=1e-3
    )


def test_a_rotation_s_matrix_has_unreal_s_axes() -> None:
    m = rotation_matrix(carla.Rotation(yaw=90.0))
    assert _close((m[0][0], m[1][0], m[2][0]), (0.0, 1.0, 0.0))  # forward: +y
    assert _close((m[0][1], m[1][1], m[2][1]), (-1.0, 0.0, 0.0))  # right: -x
    pitched = rotation_matrix(carla.Rotation(pitch=90.0))
    assert _close((pitched[0][0], pitched[1][0], pitched[2][0]), (0.0, 0.0, 1.0))


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
        ((0.0, 0.0, -1.0), (0.0, 0.0, 1.0)),
        ((1.0, 0.0, 0.0), (1.0, 0.0, 0.0)),
        ((0.6, 0.0, 0.8), (0.0, -0.6, 0.8)),
    ],
)
def test_a_swing_takes_one_direction_onto_the_other(a: Vector, b: Vector) -> None:
    m = swing(a, b)
    turned = tuple(sum(m[i][k] * a[k] for k in range(3)) for i in range(3))
    assert _close(turned, b)  # type: ignore[arg-type]


# ----------------------------------------------------------------------
# A CARLA walker
# ----------------------------------------------------------------------

#: A walker at attention, facing +x (its right +y): where each bone is.
_AT_ATTENTION: dict[str, tuple[str, Vector]] = {
    "crl_root": ("", (0.0, 0.0, 0.0)),
    "crl_hips__C": ("crl_root", (0.0, 0.0, 1.0)),
    "crl_spine__C": ("crl_hips__C", (0.0, 0.0, 1.1)),
    "crl_spine01__C": ("crl_spine__C", (0.0, 0.0, 1.3)),
    "crl_neck__C": ("crl_spine01__C", (0.0, 0.0, 1.5)),
    "crl_Head__C": ("crl_neck__C", (0.0, 0.0, 1.6)),
    "crl_shoulder__L": ("crl_spine01__C", (0.0, -0.05, 1.45)),
    "crl_arm__L": ("crl_shoulder__L", (0.0, -0.2, 1.45)),
    "crl_foreArm__L": ("crl_arm__L", (0.0, -0.2, 1.15)),
    "crl_hand__L": ("crl_foreArm__L", (0.0, -0.2, 0.9)),
    "crl_handMiddle__L": ("crl_hand__L", (0.0, -0.2, 0.8)),
    "crl_shoulder__R": ("crl_spine01__C", (0.0, 0.05, 1.45)),
    "crl_arm__R": ("crl_shoulder__R", (0.0, 0.2, 1.45)),
    "crl_foreArm__R": ("crl_arm__R", (0.0, 0.2, 1.15)),
    "crl_hand__R": ("crl_foreArm__R", (0.0, 0.2, 0.9)),
    "crl_handMiddle__R": ("crl_hand__R", (0.0, 0.2, 0.8)),
    "crl_thigh__L": ("crl_hips__C", (0.0, -0.1, 0.95)),
    "crl_leg__L": ("crl_thigh__L", (0.0, -0.1, 0.5)),
    "crl_foot__L": ("crl_leg__L", (0.0, -0.1, 0.1)),
    "crl_toe__L": ("crl_foot__L", (0.15, -0.1, 0.0)),
    "crl_thigh__R": ("crl_hips__C", (0.0, 0.1, 0.95)),
    "crl_leg__R": ("crl_thigh__R", (0.0, 0.1, 0.5)),
    "crl_foot__R": ("crl_leg__R", (0.0, 0.1, 0.1)),
    "crl_toe__R": ("crl_foot__R", (0.15, 0.1, 0.0)),
}

#: The bones' world rotations: not the identity, so a bone's frame and its
#: direction are not the same thing.
_BONE_ROTATION = carla.Rotation(pitch=20.0, yaw=-35.0, roll=60.0)


def _bones() -> list[Any]:
    """``get_bones().bone_transforms`` of the walker at attention."""
    bones = []
    for name, (parent, at) in _AT_ATTENTION.items():
        offset = (
            at
            if not parent
            else tuple(a - b for a, b in zip(at, _AT_ATTENTION[parent][1]))
        )
        inverse = _transpose(rotation_matrix(_BONE_ROTATION))
        local = _apply(inverse, offset) if parent else offset  # type: ignore[arg-type]
        bones.append(
            SimpleNamespace(
                name=name,
                world=carla.Transform(carla.Location(*at), _BONE_ROTATION),
                relative=carla.Transform(
                    carla.Location(*local),
                    carla.Rotation() if parent else _BONE_ROTATION,
                ),
            )
        )
    return bones


def _transpose(m: Matrix) -> Matrix:
    return (
        (m[0][0], m[1][0], m[2][0]),
        (m[0][1], m[1][1], m[2][1]),
        (m[0][2], m[1][2], m[2][2]),
    )


def _apply(m: Matrix, v: Vector) -> Vector:
    return (
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    )


def _mul(a: Matrix, b: Matrix) -> Matrix:
    return tuple(  # type: ignore[return-value]
        tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3))
        for i in range(3)
    )


def _posed_positions(posed: dict[str, carla.Transform]) -> dict[str, Vector]:
    """Where each bone is once *posed* (relative transforms) is applied."""
    rest = {b.name: b for b in _bones()}
    world: dict[str, tuple[Matrix, Vector]] = {}
    for name, (parent, at) in _AT_ATTENTION.items():
        relative = posed.get(name, rest[name].relative)
        rotation = rotation_matrix(relative.rotation)
        if not parent:
            world[name] = (rotation, at)
            continue
        above, origin = world[parent]
        loc = relative.location
        step = _apply(above, (loc.x, loc.y, loc.z))
        world[name] = (
            _mul(above, rotation),
            (origin[0] + step[0], origin[1] + step[1], origin[2] + step[2]),
        )
    return {name: at for name, (_, at) in world.items()}


def _direction(positions: dict[str, Vector], bone: str, child: str) -> Vector:
    a, b = positions[bone], positions[child]
    d = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
    n = math.sqrt(sum(x * x for x in d))
    return (d[0] / n, d[1] / n, d[2] / n)


def _unit(v: Vector) -> Vector:
    n = math.sqrt(sum(x * x for x in v))
    return (v[0] / n, v[1] / n, v[2] / n)


#: Each followed joint's direction, in the body frame (forward, right, up):
#: standing at attention, as _AT_ATTENTION holds the walker ...
_STANDING: dict[str, Vector] = {
    "Spine1": (0.0, 0.0, 1.0),
    "Chest": (0.0, 0.0, 1.0),
    "Neck1": (0.0, 0.0, 1.0),
    "LeftShoulder": (0.0, -1.0, 0.0),
    "LeftArm": (0.0, 0.0, -1.0),
    "LeftForeArm": (0.0, 0.0, -1.0),
    "LeftHand": (0.0, 0.0, -1.0),
    "RightShoulder": (0.0, 1.0, 0.0),
    "RightArm": (0.0, 0.0, -1.0),
    "RightForeArm": (0.0, 0.0, -1.0),
    "RightHand": (0.0, 0.0, -1.0),
    "LeftLeg": (0.0, 0.0, -1.0),
    "LeftShin": (0.0, 0.0, -1.0),
    "LeftFoot": _unit((0.15, 0.0, -0.1)),
    "RightLeg": (0.0, 0.0, -1.0),
    "RightShin": (0.0, 0.0, -1.0),
    "RightFoot": _unit((0.15, 0.0, -0.1)),
}
#: ... and lying on its back, the head ahead, the arms by its sides, the toes up.
_LYING: dict[str, Vector] = {
    **{joint: (1.0, 0.0, 0.0) for joint in ("Spine1", "Chest", "Neck1")},
    "LeftShoulder": (0.0, -1.0, 0.0),
    "RightShoulder": (0.0, 1.0, 0.0),
    **{
        joint: (-1.0, 0.0, 0.0)
        for joint in (
            "LeftArm",
            "LeftForeArm",
            "LeftHand",
            "RightArm",
            "RightForeArm",
            "RightHand",
            "LeftLeg",
            "LeftShin",
            "RightLeg",
            "RightShin",
        )
    },
    "LeftFoot": (0.0, 0.0, 1.0),
    "RightFoot": (0.0, 0.0, 1.0),
}


class TestRetarget:
    def test_a_frame_points_each_driven_bone_where_the_motion_does(
        self, tmp_path: Path
    ) -> None:
        motion = load_soma_motion(_write_motion(tmp_path / "m.npz", [{}, RAISED]))
        retarget = WalkerRetarget(
            _bones(), carla.Rotation(yaw=90.0), upper_body_only=False
        )
        assert retarget.missing == ()
        positions = _posed_positions(dict(retarget.pose(motion.frame(1))))
        # Facing +y, its right is -x, so its left is +x.
        assert _close(_direction(positions, "crl_arm__L", "crl_foreArm__L"), (0, 0, 1))
        assert _close(
            _direction(positions, "crl_hand__L", "crl_handMiddle__L"), (0, 0, 1)
        )
        assert _close(_direction(positions, "crl_arm__R", "crl_foreArm__R"), (-1, 0, 0))
        assert _close(_direction(positions, "crl_leg__L", "crl_foot__L"), (0, 0, -1))
        assert _close(_direction(positions, "crl_foot__R", "crl_toe__R"), (0, 1, 0))
        # The hips stay where the walker holds them, lowered with the body:
        # the feet, flat, no longer reach down to where the toes pointed.
        assert -0.1 < retarget.lift < 0.0
        assert _close(positions["crl_hips__C"], (0.0, 0.0, 1.0 + retarget.lift))

    def test_upper_body_only_leaves_the_legs_to_the_animation(self) -> None:
        retarget = WalkerRetarget(_bones(), carla.Rotation())
        assert "crl_thigh__L" not in retarget.driven
        assert "crl_arm__L" in retarget.driven
        everything = WalkerRetarget(_bones(), carla.Rotation(), upper_body_only=False)
        assert set(everything.driven) == {bone.name for bone in CARLA_BONES}

    def test_a_standing_frame_keeps_the_walker_where_it_stands(self) -> None:
        retarget = WalkerRetarget(_bones(), carla.Rotation(), upper_body_only=False)
        retarget.pose(_STANDING)
        assert retarget.lift == pytest.approx(0.0, abs=1e-6)

    def test_lying_down_lowers_the_walker_onto_the_ground(self) -> None:
        retarget = WalkerRetarget(
            _bones(), carla.Rotation(yaw=40.0), upper_body_only=False
        )
        posed = dict(retarget.pose(_LYING))
        # The soles (toes less 3 cm of foot) stood 1.03 m below the hips;
        # lying, the backs of the thighs (5 cm below the hips, less 8 cm of
        # thigh) are the lowest, 13 cm below them.
        assert retarget.lift == pytest.approx(-0.90, abs=1e-6)
        # The hips carry the body down, straight down in the world.
        hips = _posed_positions(posed)["crl_hips__C"]
        assert hips == pytest.approx((0.0, 0.0, 1.0 - 0.90), abs=1e-6)
        retarget.pose(_STANDING)
        assert retarget.lift == pytest.approx(0.0, abs=1e-6)

    def test_lying_down_lowers_the_mesh_not_the_walker(self, scene: "_Scene") -> None:
        from autoware_carla_scenario.pedestrian.poser import WalkerPoser

        poser = WalkerPoser("walker1", "test")
        assert poser.begin(upper_body_only=False)
        assert poser.show(_LYING)
        hips = _posed_positions(scene.walker.poses[-1])["crl_hips__C"]
        assert hips[2] == pytest.approx(1.0 - 0.90)
        # The walker, its capsule and its physics stay where they were.
        assert scene.walker.z == 0.0
        assert not hasattr(scene.walker, "simulated")

    def test_with_the_legs_left_to_the_animation_the_feet_stay_down(self) -> None:
        retarget = WalkerRetarget(_bones(), carla.Rotation())
        retarget.pose({**_STANDING, "LeftArm": (0.0, 0.0, 1.0)})
        assert retarget.lift == pytest.approx(0.0, abs=1e-6)

    def test_a_bone_the_walker_lacks_is_left_out(self) -> None:
        bones = [b for b in _bones() if b.name != "crl_handMiddle__L"]
        retarget = WalkerRetarget(bones, carla.Rotation())
        assert retarget.missing == ("crl_hand__L",)
        assert "crl_hand__L" not in retarget.driven


# ----------------------------------------------------------------------
# The action
# ----------------------------------------------------------------------


_WALKER_IDS = itertools.count(1000)


class _Walker:
    """A walker that keeps the custom pose it is given."""

    def __init__(self) -> None:
        # Its own: WalkerVelocities remembers a walker's last place by id.
        self.id = next(_WALKER_IDS)
        self.type_id = "walker.pedestrian.0001"
        self.x = 0.0
        self.z = 0.0
        self.vx = 0.0
        self.blend: float = 0.0
        self.poses: list[dict[str, carla.Transform]] = []
        self.from_animation = 0

    def get_bones(self) -> Any:
        return SimpleNamespace(bone_transforms=_bones())

    def get_transform(self) -> carla.Transform:
        return carla.Transform(self.get_location(), carla.Rotation())

    def get_location(self) -> carla.Location:
        return carla.Location(x=self.x, z=self.z)

    def set_location(self, location: carla.Location) -> None:
        self.x, self.z = location.x, location.z

    def get_velocity(self) -> carla.Vector3D:
        return carla.Vector3D(self.vx, 0.0, 0.0)

    def get_pose_from_animation(self) -> None:
        self.from_animation += 1

    def set_bones(self, control: carla.WalkerBoneControlIn) -> None:
        self.poses.append({b.name: b.transform for b in control.bone_transforms})

    def blend_pose(self, blend: float) -> None:
        self.blend = blend


class _Scene:
    def __init__(self) -> None:
        self.walker = _Walker()
        self.entity = PedestrianEntity(
            PedestrianEntityConfig(
                role_name="walker1", spawn_location=SpawnTransform(carla.Transform())
            )
        )
        self.entity._walker = self.walker  # type: ignore[assignment]
        self.world = MagicMock()
        self.elapsed = 0.0
        self.world.get_snapshot.side_effect = lambda: SimpleNamespace(
            timestamp=SimpleNamespace(elapsed_seconds=self.elapsed)
        )

    def run(self, action: PlayMotionAction, seconds: float) -> None:
        for _ in range(round(seconds / DT)):
            action.tick(self.world, self.elapsed)
            self.elapsed += DT


def _start(
    action: PlayMotionAction, scene: _Scene, at: float = 0.0
) -> PlayMotionAction:
    """Tick *action* at *at* and a tick later: the first read of a standing
    pedestrian does not know its speed yet, the second measures it standing."""
    action.tick(scene.world, at)
    action.tick(scene.world, at + DT)
    return action


@pytest.fixture
def scene() -> Iterator[_Scene]:
    built = _Scene()
    register_entity("walker1", built.entity)
    yield built
    unregister_entity("walker1")


@pytest.fixture
def wave(tmp_path: Path) -> Path:
    """Down, raised, down, raised: four frames at :data:`FPS`."""
    return _write_motion(
        tmp_path / "wave.npz", [{}, RAISED, {}, RAISED], extra={"fps": FPS}
    )


class TestPlayMotionAction:
    def test_the_motion_plays_frame_by_frame_then_hands_back(
        self, scene: _Scene, wave: Path
    ) -> None:
        action = PlayMotionAction("walker1", wave)
        scene.run(action, DT)
        assert not action.playing  # its speed is not known on the first tick
        scene.run(action, DT)
        assert scene.walker.blend == 1.0
        assert scene.walker.from_animation == 1
        assert action.playing
        scene.run(action, 0.6)
        assert scene.walker.blend == 0.0
        assert action.state is ActionState.COMPLETE
        # 0.4 s of motion at 0.05 s a tick: eight ticks, two of each frame.
        shown = [
            _direction(_posed_positions(p), "crl_arm__L", "crl_foreArm__L")[2] > 0.5
            for p in scene.walker.poses
        ]
        assert shown == [False, False, True, True, False, False, True, True]

    def test_a_looping_motion_stops_after_its_duration(
        self, scene: _Scene, wave: Path
    ) -> None:
        action = PlayMotionAction("walker1", wave, loop=True, duration_s=1.0)
        scene.run(action, 1.0)  # stands from the second tick
        assert action.playing
        assert len(scene.walker.poses) == 19
        scene.run(action, 0.2)
        assert not action.playing
        assert scene.walker.blend == 0.0

    def test_a_duration_ends_on_its_tick_whatever_tick_it_starts_on(
        self, scene: _Scene, wave: Path
    ) -> None:
        # Started on tick 24, the summed clock reads 20 ticks later as
        # 0.9999999999999998 s after the start: still 1.0 s, 20 frames.
        action = PlayMotionAction(
            "walker1",
            wave,
            condition=ElapsedTimeCondition(24 * DT, label="later"),
            loop=True,
            duration_s=1.0,
        )
        scene.run(action, 64 * DT)
        assert not action.playing
        assert len(scene.walker.poses) == 20

    def test_a_pedestrian_that_is_not_there_plays_nothing(self, wave: Path) -> None:
        action = PlayMotionAction("nobody", wave)
        world = MagicMock()
        action.tick(world, 0.0)
        action.tick(world, DT)
        assert not action.playing
        assert action.state is ActionState.STANDBY

    @pytest.mark.parametrize("upper_body_only", [True, False])
    def test_a_motion_that_cannot_start_holds_its_trigger_tick_alone(
        self, scene: _Scene, wave: Path, upper_body_only: bool
    ) -> None:
        """A walker without the driven bones plays nothing: the motion holds
        the pedestrian for the tick it fired on alone, not into the next one,
        where another action commanding it conflicted (#2752)."""
        scene.walker.get_bones = lambda: SimpleNamespace(  # type: ignore[method-assign]
            bone_transforms=[]
        )
        action = _start(
            PlayMotionAction("walker1", wave, upper_body_only=upper_body_only), scene
        )
        assert action.state is not ActionState.STANDBY  # it fired, on the 2nd tick
        assert not action.playing
        domains = [ControlDomain.ANIMATION]
        if not upper_body_only:
            domains += [ControlDomain.LONGITUDINAL, ControlDomain.LATERAL]
        for domain in domains:
            assert control_holder("walker1", domain, DT) is not None
            assert control_holder("walker1", domain, 2 * DT) is None
        # The next tick, another motion and a walk command the pedestrian.
        scene.walker.apply_control = lambda control: None  # type: ignore[attr-defined]
        WalkStraightAction("walker1", speed_ms=1.0).tick(scene.world, 2 * DT)
        PlayMotionAction("walker1", wave).tick(scene.world, 2 * DT)
        # Its run ends as it did.
        action.tick(scene.world, 2 * DT)
        assert action.state is ActionState.END_TRANSITION

    def test_a_walking_pedestrian_waits_until_it_stands(
        self, scene: _Scene, wave: Path
    ) -> None:
        action = PlayMotionAction("walker1", wave)
        scene.walker.vx = 1.4
        for _ in range(4):
            scene.walker.x += 1.4 * DT  # walking at 1.4 m/s
            scene.run(action, DT)
        scene.walker.vx = 0.0
        assert action.state is ActionState.STANDBY
        assert not scene.walker.poses
        scene.run(action, 2 * DT)  # stands
        assert action.playing

    def test_a_pedestrian_parked_under_the_map_does_not_stand(
        self, scene: _Scene, wave: Path
    ) -> None:
        action = PlayMotionAction("walker1", wave)
        scene.walker.z = -500.0  # spawned hidden, not brought in yet
        scene.run(action, 4 * DT)
        assert action.state is ActionState.STANDBY
        assert not scene.walker.poses

    def test_a_pedestrian_brought_in_walking_does_not_stand(
        self, scene: _Scene, wave: Path
    ) -> None:
        # On CARLA's walker controller a walking walker reports velocity 0.
        action = PlayMotionAction("walker1", wave)
        scene.walker.z = -500.0
        scene.run(action, DT)
        scene.walker.z = 0.0
        scene.walker.x = 10.0  # brought in, walking at 1.4 m/s
        for _ in range(4):
            scene.run(action, DT)
            scene.walker.x += 1.4 * DT
        assert action.state is ActionState.STANDBY
        assert not scene.walker.poses

    def test_its_trigger_and_standing_must_both_hold(
        self, scene: _Scene, wave: Path
    ) -> None:
        action = PlayMotionAction(
            "walker1", wave, condition=ElapsedTimeCondition(0.2, label="later")
        )
        scene.run(action, 0.15)
        assert action.state is ActionState.STANDBY
        scene.run(action, 0.1)
        assert action.playing

    def test_the_upper_body_takes_the_animation_alone(
        self, scene: _Scene, wave: Path
    ) -> None:
        _start(PlayMotionAction("walker1", wave, loop=True), scene)
        assert control_holder("walker1", ControlDomain.ANIMATION, DT) is not None
        assert control_holder("walker1", ControlDomain.LONGITUDINAL, DT) is None
        # Another motion is refused; a walk is not.
        with pytest.raises(ControlConflictError):
            _start(PlayMotionAction("walker1", wave), scene, 2 * DT)

    def test_the_whole_body_takes_the_movement_too(
        self, scene: _Scene, wave: Path
    ) -> None:
        _start(
            PlayMotionAction("walker1", wave, loop=True, upper_body_only=False), scene
        )
        walk = WalkStraightAction("walker1", speed_ms=1.0)
        with pytest.raises(ControlConflictError):
            walk.tick(scene.world, 2 * DT)

    def test_an_overriding_motion_stops_the_one_playing(
        self, scene: _Scene, wave: Path
    ) -> None:
        first = _start(PlayMotionAction("walker1", wave, loop=True), scene)
        second = _start(PlayMotionAction("walker1", wave, overrides=True), scene, DT)
        assert first.state is ActionState.COMPLETE
        assert not first.playing
        assert second.playing
        assert scene.walker.blend == 1.0

    def test_an_overriding_walk_hands_the_walker_back(
        self, scene: _Scene, wave: Path
    ) -> None:
        scene.walker.apply_control = lambda control: None  # type: ignore[attr-defined]
        motion = _start(
            PlayMotionAction("walker1", wave, loop=True, upper_body_only=False), scene
        )
        assert scene.walker.blend == 1.0
        walk = WalkStraightAction("walker1", speed_ms=1.0, overrides=True)
        walk.tick(scene.world, 2 * DT)
        assert motion.state is ActionState.COMPLETE
        assert not motion.playing
        assert scene.walker.blend == 0.0

    def test_a_run_that_ends_mid_motion_hands_the_walker_back(
        self, scene: _Scene, wave: Path
    ) -> None:
        motion = PlayMotionAction("walker1", wave, loop=True)
        scene.run(motion, 0.2)
        assert motion.playing
        motion.close()
        assert not motion.playing
        assert scene.walker.blend == 0.0

    def test_a_bad_file_fails_when_the_scenario_is_built(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            PlayMotionAction("walker1", tmp_path / "absent.npz")

    def test_a_rate_or_duration_must_be_positive(self, wave: Path) -> None:
        with pytest.raises(ValueError, match="fps"):
            PlayMotionAction("walker1", wave, fps=0.0)
        with pytest.raises(ValueError, match="duration_s"):
            PlayMotionAction("walker1", wave, duration_s=-1.0)

    @pytest.mark.parametrize("fps", [math.nan, math.inf, -math.inf])
    def test_a_rate_must_be_finite(self, wave: Path, fps: float) -> None:
        # #1321: NaN passed `fps <= 0`, and either failed int() mid-run.
        with pytest.raises(ValueError, match="fps"):
            PlayMotionAction("walker1", wave, fps=fps)

    @pytest.mark.parametrize("duration_s", [math.nan, math.inf, -math.inf])
    def test_a_duration_must_be_finite(self, wave: Path, duration_s: float) -> None:
        # #1328: NaN passed `duration_s <= 0`, and a looping motion never ended.
        with pytest.raises(ValueError, match="duration_s must be finite"):
            PlayMotionAction("walker1", wave, loop=True, duration_s=duration_s)

    @pytest.mark.parametrize("fps", ["nan", "inf"])
    def test_a_file_s_rate_must_be_finite(self, tmp_path: Path, fps: str) -> None:
        bad = _write_motion(tmp_path / "bad.npz", [{}], extra={"fps": float(fps)})
        with pytest.raises(ValueError, match="fps"):
            PlayMotionAction("walker1", bad)

    def test_a_file_s_rate_at_the_bound_loads(self, tmp_path: Path) -> None:
        top = _write_motion(
            tmp_path / "top.npz", [{}], extra={"fps": np.float64(MAX_MOTION_FPS)}
        )
        assert load_soma_motion(top).fps == MAX_MOTION_FPS
        assert PlayMotionAction("walker1", top)._motion.fps == MAX_MOTION_FPS

    @pytest.mark.parametrize(
        "fps", [math.nextafter(MAX_MOTION_FPS, math.inf), 1e6, 1e308]
    )
    def test_a_rate_past_the_bound_is_refused(
        self, tmp_path: Path, wave: Path, fps: float
    ) -> None:
        # #4092: 1e308 fps overflowed the frame number 1.8 s in, mid-run.
        fast = _write_motion(tmp_path / "fast.npz", [{}], extra={"fps": fps})
        with pytest.raises(ValueError, match="fps"):
            load_soma_motion(fast)
        with pytest.raises(ValueError, match="fps"):
            PlayMotionAction("walker1", fast)
        with pytest.raises(ValueError, match="fps"):
            PlayMotionAction("walker1", wave, fps=fps)


class TestStanding:
    """The standing gate itself (``_Standing``)."""

    def test_the_first_read_does_not_know_the_speed(self, scene: _Scene) -> None:
        # The walker walks, but CARLA's controller reports it standing.
        standing = _Standing("walker1", "wave")
        assert standing.check(scene.world, 0.0) is None

    def test_a_walker_measured_standing_over_two_ticks_stands(
        self, scene: _Scene
    ) -> None:
        standing = _Standing("walker1", "wave")
        assert standing.check(scene.world, 0.0) is None
        result = standing.check(scene.world, DT)
        assert result is not None and result.passed

    def test_a_walker_under_the_map_does_not_stand(self, scene: _Scene) -> None:
        standing = _Standing("walker1", "wave")
        scene.walker.z = -500.0
        for tick in range(3):
            assert standing.check(scene.world, tick * DT) is None

    def test_a_walker_brought_in_walking_does_not_stand(self, scene: _Scene) -> None:
        standing = _Standing("walker1", "wave")
        scene.walker.z = -500.0
        assert standing.check(scene.world, 0.0) is None
        scene.walker.z = 0.0
        for tick in range(1, 5):
            scene.walker.x = 10.0 + 1.4 * DT * tick  # walking, reported 0
            assert standing.check(scene.world, tick * DT) is None

    def test_a_walker_hidden_and_brought_back_is_measured_afresh(
        self, scene: _Scene
    ) -> None:
        # Standing at x=0, hidden, then brought back to x=0 walking: the
        # place before it was hidden is no place to measure from.
        standing = _Standing("walker1", "wave")
        standing.check(scene.world, 0.0)
        assert standing.check(scene.world, DT) is not None
        scene.walker.z = -500.0
        assert standing.check(scene.world, 2 * DT) is None
        scene.walker.z = 0.0
        assert standing.check(scene.world, 3 * DT) is None
        scene.walker.x = 1.4 * DT
        assert standing.check(scene.world, 4 * DT) is None

    def test_a_walker_not_checked_for_a_while_is_measured_afresh(
        self, scene: _Scene
    ) -> None:
        """Not checked for 2 s -- a repeating motion's run, which checks no
        trigger -- the walker walked off and back, and walks on: its move
        over the gap (none) is not its speed now (#4600)."""
        standing = _Standing("walker1", "wave")
        standing.check(scene.world, 0.0)
        assert standing.check(scene.world, DT) is not None
        # Back where it stood, walking (reported 0): not known yet.
        assert standing.check(scene.world, 2.0) is None
        scene.walker.x = 1.4 * DT
        assert standing.check(scene.world, 2.0 + DT) is None


def test_the_motion_clock_turns_into_frames() -> None:
    # 10 ticks of 0.1 s read 0.9999999999999999 s: it is frame 30 of a
    # 30 fps motion, and the end of a 1 s one.
    clock = 0.0
    for _ in range(10):
        clock += 0.1
    assert clock < 1.0
    assert motion_frame(clock, 30.0, None) == 30
    assert motion_frame(clock, 30.0, 1.0) is None
    assert motion_frame(0.5, 30.0, 1.0) == 15
    assert motion_frame(0.0, 30.0, None) == 0


def test_a_frame_number_that_overflows_reads_as_the_end() -> None:
    # #4092: int() of an infinite frame number raised mid-run; Negotiate and
    # a motion file's load refuse such a rate, and the clock holds anyway.
    assert motion_frame(2.0, 1e308, None) is None
    assert motion_frame(math.inf, 30.0, None) is None
    # At the bound, a run of centuries still has a frame.
    assert motion_frame(1e10, MAX_MOTION_FPS, None) == 10**14
