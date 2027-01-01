"""A pedestrian's static posture, from the bundled joint-angle table (#3577).

The walker is the one :mod:`test_play_motion` fakes: standing at attention,
its ``set_bones`` keeping what it was given.
"""

from __future__ import annotations

import itertools
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import typesafe_carla.carla as carla
import yaml

from autoware_carla_scenario import (
    HoldPostureAction,
    PedestrianEntity,
    PedestrianEntityConfig,
    SpawnTransform,
    WalkStraightAction,
)
from autoware_carla_scenario.action_state import ActionState
from autoware_carla_scenario.actions.base import control_holder
from autoware_carla_scenario.authoring.compiler import compile_document
from autoware_carla_scenario.authoring.models import PostureChoice, ScenarioDocument
from autoware_carla_scenario.authoring.parameters import resolve_document
from autoware_carla_scenario.authoring.validator import validate_document
from autoware_carla_scenario.control_domain import ControlConflictError, ControlDomain
from autoware_carla_scenario.entity.registry import clear_entities
from autoware_carla_scenario.pedestrian.bones import CARLA_BONES
from autoware_carla_scenario.declarative import document_digest
from autoware_carla_scenario.pedestrian.posture import (
    POSTURE_TABLE,
    STANDING,
    Posture,
    bone_direction,
    get_posture,
    posture_names,
    postures,
    read_postures,
)
from autoware_carla_scenario.pedestrian.skeleton import WalkerRetarget

from .test_entity_field_parity import built_entities
from .test_play_motion import (
    DT,
    _bones,
    _close,
    _direction,
    _posed_positions,
    _Scene,
    _start,
    scene,
)
from .test_scenario_base import _make_ego_config, _SimpleScenario

__all__ = ["scene"]  # the fixture, used by name

# ----------------------------------------------------------------------
# The table
# ----------------------------------------------------------------------


def test_the_bundled_table_has_the_issue_s_postures() -> None:
    assert posture_names() == (
        STANDING,
        "lying_supine",
        "lying_prone",
        "lying_side",
        "sitting",
        "crouching",
    )
    assert STANDING not in postures()
    for posture in postures().values():
        assert posture.description
        assert posture.frame_count == 1


def test_every_bone_the_table_sets_is_one_a_walker_has() -> None:
    names = {bone.name for bone in CARLA_BONES}
    for posture in postures().values():
        assert {bone for bone, _, _ in posture.bones} <= names


@pytest.mark.parametrize(
    ("pitch", "yaw", "direction"),
    [
        (0.0, 0.0, (1.0, 0.0, 0.0)),
        (0.0, 90.0, (0.0, 1.0, 0.0)),
        (0.0, -90.0, (0.0, -1.0, 0.0)),
        (0.0, 180.0, (-1.0, 0.0, 0.0)),
        (90.0, 0.0, (0.0, 0.0, 1.0)),
        (-90.0, 45.0, (0.0, 0.0, -1.0)),
        (45.0, 0.0, (math.sqrt(0.5), 0.0, math.sqrt(0.5))),
    ],
)
def test_angles_are_a_direction_in_the_body_frame(
    pitch: float, yaw: float, direction: tuple[float, float, float]
) -> None:
    # (forward, right, up)
    assert _close(bone_direction(pitch, yaw), direction)


def test_a_posture_is_one_frame_by_the_soma_joints_the_bones_follow() -> None:
    frame = get_posture("lying_supine").frame(0)
    assert set(frame) == {"Spine1", "LeftLeg", "RightLeg", "LeftArm", "RightArm"}
    assert _close(frame["Spine1"], bone_direction(-15.0, 180.0))
    assert get_posture("lying_supine").frame(7) == frame


@pytest.mark.parametrize("name", [STANDING, "flying", ""])
def test_a_posture_the_table_does_not_have_is_refused(name: str) -> None:
    with pytest.raises(ValueError, match="standing"):
        get_posture(name)


def _table(tmp_path: Path, data: Any) -> Path:
    path = tmp_path / "postures.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_a_table_of_its_own_is_read(tmp_path: Path) -> None:
    table = read_postures(
        _table(
            tmp_path,
            {
                "version": 1,
                "postures": {
                    "kneeling": {"bones": {"crl_thigh__L": [-90, 0]}},
                },
            },
        )
    )
    assert list(table) == ["kneeling"]
    assert table["kneeling"].bones == (("crl_thigh__L", -90.0, 0.0),)


@pytest.mark.parametrize(
    ("data", "match"),
    [
        ({"version": 2, "postures": {}}, "version must be 1"),
        ({"version": True, "postures": {}}, "version must be 1"),
        ({"version": 1, "postures": {}}, "postures must map"),
        ({"version": 1, "postures": {"Lying": {}}}, "lower_snake_case"),
        (
            {"version": 1, "postures": {"standing": {"bones": {"crl_leg__L": [0, 0]}}}},
            "own animation",
        ),
        ({"version": 1, "postures": {"p": {"bones": {}}}}, "bones must map"),
        (
            {"version": 1, "postures": {"p": {"bones": {"crl_hips__C": [0, 0]}}}},
            "no bone a posture sets",
        ),
        (
            {"version": 1, "postures": {"p": {"bones": {"crl_leg__L": [0]}}}},
            r"\[pitch, yaw\]",
        ),
        (
            {"version": 1, "postures": {"p": {"bones": {"crl_leg__L": ["a", 0]}}}},
            r"\[pitch, yaw\]",
        ),
        (
            {"version": 1, "postures": {"p": {"bones": {"crl_leg__L": [True, 0]}}}},
            r"\[pitch, yaw\]",
        ),
        (
            {"version": 1, "postures": {"p": {"bones": {"crl_leg__L": [".nan", 0]}}}},
            r"\[pitch, yaw\]",
        ),
        (
            {"version": 1, "postures": {"p": {"bones": {"crl_leg__L": [91, 0]}}}},
            "pitch must be within",
        ),
        (
            {"version": 1, "postures": {"p": {"bones": {"crl_leg__L": [0, 181]}}}},
            "yaw must be within",
        ),
    ],
)
def test_a_malformed_table_is_refused(tmp_path: Path, data: Any, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        read_postures(_table(tmp_path, data))


def test_a_nan_angle_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "postures.yaml"
    path.write_text(
        "version: 1\npostures:\n  p:\n    bones:\n      crl_leg__L: [.nan, 0]\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="finite"):
        read_postures(path)


def test_the_bundled_table_is_the_packaged_file() -> None:
    assert POSTURE_TABLE.name == "postures.yaml"
    assert read_postures(POSTURE_TABLE).keys() == postures().keys()


# ----------------------------------------------------------------------
# Posing the walker
# ----------------------------------------------------------------------


def _posed(name: str, yaw: float = 0.0) -> tuple[WalkerRetarget, dict[str, Any]]:
    retarget = WalkerRetarget(_bones(), carla.Rotation(yaw=yaw), upper_body_only=False)
    posed = dict(retarget.pose(get_posture(name).frame(0)))
    return retarget, _posed_positions(posed)


def test_lying_on_its_back_lies_along_the_way_it_faced_face_up() -> None:
    retarget, at = _posed("lying_supine")
    # The back, pitched 15 degrees down from the upright pelvis, and the
    # head it carries.
    back = bone_direction(-15.0, 180.0)
    assert _close(_direction(at, "crl_spine__C", "crl_spine01__C"), back)
    assert _close(_direction(at, "crl_neck__C", "crl_Head__C"), back)
    assert _close(_direction(at, "crl_thigh__L", "crl_leg__L"), (1, 0, 0))
    assert _close(_direction(at, "crl_leg__R", "crl_foot__R"), (1, 0, 0))
    # The arms lie along the body towards the feet.
    assert _close(
        _direction(at, "crl_arm__L", "crl_foreArm__L"), bone_direction(-10.0, 0.0)
    )
    # The toes point up: it lies on its back.
    assert _direction(at, "crl_foot__L", "crl_toe__L")[2] > 0.5
    # Lowered onto the ground from where the soles (1.03 m below the hips)
    # stood.
    assert -0.95 < retarget.lift < -0.85


def test_lying_on_its_front_lies_face_down() -> None:
    retarget, at = _posed("lying_prone")
    assert _close(
        _direction(at, "crl_spine__C", "crl_spine01__C"), bone_direction(-15.0, 0.0)
    )
    assert _close(_direction(at, "crl_thigh__R", "crl_leg__R"), (-1, 0, 0))
    assert _close(_direction(at, "crl_foot__R", "crl_toe__R"), (-1, 0, 0))
    assert _close(
        _direction(at, "crl_arm__R", "crl_foreArm__R"), bone_direction(-10.0, 180.0)
    )
    assert -0.95 < retarget.lift < -0.85


def test_lying_on_its_side_lies_across_the_way_it_faced() -> None:
    # Facing +y, its right is -x.
    retarget, at = _posed("lying_side", yaw=90.0)
    down = math.radians(15.0)
    assert _close(
        _direction(at, "crl_spine__C", "crl_spine01__C"),
        (-math.cos(down), 0, -math.sin(down)),
    )
    # A recovery position: the left leg bent forward (+y) at the hip and the
    # knee, the right straight behind, the arms reaching ahead.
    half = math.sqrt(0.75)
    assert _close(_direction(at, "crl_thigh__L", "crl_leg__L"), (0.5, half, 0))
    assert _close(_direction(at, "crl_leg__L", "crl_foot__L"), (half, -0.5, 0))
    assert _close(_direction(at, "crl_thigh__R", "crl_leg__R"), (0.5, -half, 0))
    assert _close(_direction(at, "crl_leg__R", "crl_foot__R"), (0.5, -half, 0))
    assert _close(_direction(at, "crl_arm__L", "crl_foreArm__L"), (0, 1, 0))
    # On its right side: its right shoulder below its left.
    assert at["crl_arm__R"][2] < at["crl_arm__L"][2]
    assert -1.0 < retarget.lift < -0.8


def test_sitting_sits_on_the_ground_its_hands_above_it() -> None:
    retarget, at = _posed("sitting")
    assert _close(_direction(at, "crl_spine__C", "crl_spine01__C"), (0, 0, 1))
    assert _close(_direction(at, "crl_thigh__L", "crl_leg__L"), (1, 0, 0))
    # Lowered onto the backs of its thighs, not propped on its hands.
    assert retarget.lift == pytest.approx(-0.90, abs=1e-6)
    hips = at["crl_hips__C"][2]
    assert at["crl_hand__L"][2] > hips - 0.05


def test_crouching_squats_deep_its_hips_over_its_heels() -> None:
    retarget, at = _posed("crouching")
    assert _close(_direction(at, "crl_foot__L", "crl_toe__L"), (1, 0, 0))
    # The knees folded up: the thigh and the shin under 45 degrees apart.
    thigh = _direction(at, "crl_thigh__L", "crl_leg__L")
    shin = _direction(at, "crl_leg__L", "crl_foot__L")
    folded = math.degrees(math.acos(-sum(a * b for a, b in zip(thigh, shin))))
    assert folded < 45.0
    # Its hips under a third of their standing height (1.03 m over the soles)
    # above the ground, and within 20 cm of its ankles along the way it faces.
    hips, ankle = at["crl_hips__C"], at["crl_foot__L"]
    assert hips[2] - (-0.03) < 0.33
    assert abs(ankle[0] - hips[0]) < 0.2
    # Its ankles just off the ground where the soles stood (3 cm below the
    # toes' bone): the flesh of the shins (5 cm) rests on it.
    assert ankle[2] == pytest.approx(0.02, abs=1e-6)
    assert -0.85 < retarget.lift < -0.7


def _segments(at: dict[str, Any]) -> dict[str, tuple[str, Any, Any]]:
    """Each posed bone's segment, from its head to the child it points at:
    ``(parent, head, tip)`` by bone."""
    segments = {}
    for bone in CARLA_BONES:
        child = next((c for c in bone.children if c in at), None)
        if bone.name in at and child is not None:
            segments[bone.name] = (bone.parent, at[bone.name], at[child])
    return segments


def _segment_gap(p1: Any, q1: Any, p2: Any, q2: Any) -> float:
    """The closest two segments come (sampled finely enough for a test)."""
    steps = 40
    best = math.inf
    for i in range(steps + 1):
        a = [p + (q - p) * i / steps for p, q in zip(p1, q1)]
        for j in range(steps + 1):
            b = [p + (q - p) * j / steps for p, q in zip(p2, q2)]
            best = min(best, math.dist(a, b))
    return best


#: How close two bones that are not parent and child may come.  Their
#: bones, not their flesh: the faked walker's arms hang 5 cm of flesh from
#: its thighs' standing at attention, so a flesh gap would refuse the
#: animation's own pose.
_MIN_GAP_M = 0.05


def _overlaps(posture: Posture, yaw: float = 0.0) -> list[tuple[str, str, float]]:
    """The pairs of bones of *posture*, posed, closer than :data:`_MIN_GAP_M`:
    every two but a parent and its child, which meet at their joint -- two
    children of one bone (the thighs, the spine and a thigh) included."""
    retarget = WalkerRetarget(_bones(), carla.Rotation(yaw=yaw), upper_body_only=False)
    at = _posed_positions(dict(retarget.pose(posture.frame(0))))
    close = []
    for (a, (pa, ha, ta)), (b, (pb, hb, tb)) in itertools.combinations(
        _segments(at).items(), 2
    ):
        if pa == b or pb == a:
            continue
        gap = _segment_gap(ha, ta, hb, tb)
        if gap < _MIN_GAP_M:
            close.append((a, b, round(gap, 3)))
    return close


@pytest.mark.parametrize("name", list(postures()))
def test_no_two_limbs_of_a_posture_overlap(name: str) -> None:
    # #3577's review: lying_side once put both legs on one line through the
    # pelvis.
    assert not _overlaps(get_posture(name))


def _bad(tmp_path: Path, bones: dict[str, list[float]]) -> Posture:
    """A posture of a table of its own, read as the bundled one is."""
    table = _table(tmp_path, {"version": 1, "postures": {"bad": {"bones": bones}}})
    return read_postures(table)["bad"]


@pytest.mark.parametrize(
    ("bones", "pair"),
    [
        # lying_side's first legs: both along one line through the pelvis.
        (
            {
                "crl_spine__C": [0, 90],
                "crl_thigh__L": [0, -90],
                "crl_thigh__R": [0, -90],
            },
            ("crl_thigh__L", "crl_thigh__R"),
        ),
        # Lying on its back, the legs crossed.
        (
            {
                "crl_spine__C": [-15, 180],
                "crl_thigh__L": [0, 25],
                "crl_thigh__R": [0, -25],
            },
            ("crl_thigh__L", "crl_thigh__R"),
        ),
        # Sitting, the legs crossed.
        (
            {"crl_thigh__L": [0, 30], "crl_thigh__R": [0, -30]},
            ("crl_thigh__L", "crl_thigh__R"),
        ),
    ],
)
def test_the_overlap_check_catches_crossed_legs(
    tmp_path: Path, bones: dict[str, list[float]], pair: tuple[str, str]
) -> None:
    found = {(a, b) for a, b, _ in _overlaps(_bad(tmp_path, bones))}
    assert pair in found, found


#: The bones of the body's trunk: what rests on the ground lying down.
_TORSO = ("crl_spine__C", "crl_spine01__C")


def _flesh_above_ground(name: str, bones: tuple[str, ...]) -> float:
    """How far the lowest flesh of *bones* is above the ground, posed in
    posture *name*: the ground is where the soles stood (the toes' bone, at
    0, less 3 cm of foot)."""
    _, at = _posed(name)
    segments = _segments(at)
    radius = {bone.name: bone.radius for bone in CARLA_BONES}
    return min(
        min(segments[b][1][2], segments[b][2][2]) - radius[b] + 0.03 for b in bones
    )


@pytest.mark.parametrize("name", ["lying_supine", "lying_prone", "lying_side"])
def test_a_lying_body_rests_its_torso_on_the_ground(name: str) -> None:
    # #3577's review: lying_side once rested on its toe, its torso 19 cm up;
    # supine and prone on the backs of their thighs, the torso 11 cm up.
    assert 0.0 <= _flesh_above_ground(name, _TORSO) <= 0.05


def test_lying_on_its_side_rests_on_its_shoulder_and_hip() -> None:
    assert _flesh_above_ground("lying_side", ("crl_arm__R",)) <= 0.01
    assert _flesh_above_ground("lying_side", ("crl_thigh__R",)) <= 0.05
    # Not on its feet.
    assert _flesh_above_ground("lying_side", ("crl_foot__R", "crl_foot__L")) > 0.02


# ----------------------------------------------------------------------
# The action
# ----------------------------------------------------------------------


class TestHoldPostureAction:
    def test_it_holds_the_posture_once_the_pedestrian_stands(
        self, scene: _Scene
    ) -> None:
        action = HoldPostureAction("walker1", "lying_supine")
        assert action.posture == "lying_supine"
        scene.run(action, DT)
        assert scene.walker.blend == 0.0  # its speed is not known yet
        scene.run(action, DT)
        assert scene.walker.blend == 1.0
        scene.run(action, 10.0)
        assert action.playing
        assert action.state is not ActionState.COMPLETE
        # The same pose every tick.
        last = _posed_positions(scene.walker.poses[-1])
        first = _posed_positions(scene.walker.poses[0])
        assert last == pytest.approx(first)
        assert _close(
            _direction(last, "crl_spine__C", "crl_spine01__C"),
            bone_direction(-15.0, 180.0),
        )
        # Only the mesh is lowered: the walker stays where CARLA has it.
        assert scene.walker.z == 0.0

    def test_a_duration_hands_the_walker_back(self, scene: _Scene) -> None:
        action = HoldPostureAction("walker1", "sitting", duration_s=1.0)
        scene.run(action, 1.5)
        assert not action.playing
        assert action.state is ActionState.COMPLETE
        assert scene.walker.blend == 0.0

    def test_it_takes_the_pedestrian_on_the_first_tick(self, scene: _Scene) -> None:
        action = HoldPostureAction("walker1", "lying_supine")
        scene.run(action, DT)
        # Its speed is not known yet, so it does not show the posture ...
        assert action.waiting
        assert not action.playing
        assert scene.walker.blend == 0.0
        # ... but the pedestrian is its from now on.
        for domain in (ControlDomain.ANIMATION, ControlDomain.LONGITUDINAL):
            holder = control_holder("walker1", domain, DT)
            assert holder is not None and "HoldPostureAction" in holder
        scene.run(action, DT)
        assert not action.waiting
        assert action.playing

    def test_a_walk_after_it_on_the_first_tick_conflicts(self, scene: _Scene) -> None:
        HoldPostureAction("walker1", "lying_supine").tick(scene.world, 0.0)
        with pytest.raises(ControlConflictError):
            WalkStraightAction("walker1", speed_ms=1.0).tick(scene.world, 0.0)

    def test_a_walk_before_it_on_the_first_tick_conflicts(self, scene: _Scene) -> None:
        scene.walker.apply_control = lambda control: None  # type: ignore[attr-defined]
        WalkStraightAction("walker1", speed_ms=1.0).tick(scene.world, 0.0)
        with pytest.raises(ControlConflictError):
            HoldPostureAction("walker1", "lying_supine").tick(scene.world, 0.0)

    def test_an_overriding_walk_on_the_first_tick_keeps_it_up(
        self, scene: _Scene
    ) -> None:
        scene.walker.apply_control = lambda control: None  # type: ignore[attr-defined]
        posture = HoldPostureAction("walker1", "sitting")
        posture.tick(scene.world, 0.0)
        WalkStraightAction("walker1", speed_ms=1.0, overrides=True).tick(
            scene.world, 0.0
        )
        scene.run(posture, 1.0)
        assert posture.state is ActionState.COMPLETE
        assert not posture.waiting
        assert scene.walker.poses == []

    def test_a_walker_with_no_bones_to_pose_ends_it(self, scene: _Scene) -> None:
        scene.walker.get_bones = lambda: SimpleNamespace(bone_transforms=[])  # type: ignore[method-assign]
        action = HoldPostureAction("walker1", "crouching")
        scene.run(action, 0.2)
        assert not action.waiting
        assert action.state is ActionState.COMPLETE

    def test_it_takes_the_animation_and_the_movement(self, scene: _Scene) -> None:
        _start(HoldPostureAction("walker1", "crouching"), scene)
        assert control_holder("walker1", ControlDomain.ANIMATION, DT) is not None
        assert control_holder("walker1", ControlDomain.LONGITUDINAL, DT) is not None
        with pytest.raises(ControlConflictError):
            WalkStraightAction("walker1", speed_ms=1.0).tick(scene.world, 2 * DT)

    def test_an_overriding_walk_gets_it_up(self, scene: _Scene) -> None:
        scene.walker.apply_control = lambda control: None  # type: ignore[attr-defined]
        posture = _start(HoldPostureAction("walker1", "lying_prone"), scene)
        WalkStraightAction("walker1", speed_ms=1.0, overrides=True).tick(
            scene.world, 2 * DT
        )
        assert posture.state is ActionState.COMPLETE
        assert scene.walker.blend == 0.0

    @pytest.mark.parametrize("name", [STANDING, "flying"])
    def test_a_posture_the_table_lacks_fails_when_it_is_built(self, name: str) -> None:
        with pytest.raises(ValueError, match="posture"):
            HoldPostureAction("walker1", name)


# ----------------------------------------------------------------------
# The entity
# ----------------------------------------------------------------------


def _walker(posture: str = STANDING) -> PedestrianEntity:
    return PedestrianEntity(
        PedestrianEntityConfig(
            role_name="walker1",
            spawn_location=SpawnTransform(carla.Transform()),
            posture=posture,
        )
    )


class TestPedestrianEntity:
    @pytest.fixture(autouse=True)
    def _empty_registry(self) -> Any:
        clear_entities()
        yield
        clear_entities()

    def test_a_pedestrian_stands_by_default(self) -> None:
        scenario = _SimpleScenario(_make_ego_config())
        before = len(scenario.registered_actions())
        scenario.register_pedestrian(_walker())
        assert len(scenario.registered_actions()) == before

    def test_a_pedestrian_given_a_posture_is_held_in_it(self) -> None:
        scenario = _SimpleScenario(_make_ego_config())
        walker = _walker("lying_side")
        assert walker.posture == "lying_side"
        scenario.register_pedestrian(walker)
        held = [
            a for a in scenario.registered_actions() if isinstance(a, HoldPostureAction)
        ]
        assert [a.posture for a in held] == ["lying_side"]
        assert held[0].label == "posture:walker1"

    def test_a_posture_the_table_lacks_is_refused(self) -> None:
        with pytest.raises(ValueError, match="No posture"):
            _walker("flying")


# ----------------------------------------------------------------------
# The scenario document
# ----------------------------------------------------------------------

DOCUMENT = """
id: lying_pedestrian
title: A pedestrian lying in the ego lane
parameters:
  - {name: walker_posture, default: 0, min: 0, max: 1}
sweep:
  constraints:
    walker_posture: [{type: values, values: [0, 1]}]
entities:
  - {id: ego, kind: ego, driven_by: autopilot, spawn: {lanelet_id: 242}}
  - id: walker
    kind: pedestrian
    vehicle_type: "auto:child"
    posture: {by: "${walker_posture}", choices: [standing, lying_supine]}
    spawn: {lanelet_id: 244}
  - {id: car, kind: vehicle, spawn: {lanelet_id: 243}}
assertions:
  pass: [{type: elapsed_time, params: {duration_seconds: 5.0}}]
  fail: [{type: timeout, params: {timeout_seconds: 30}}]
"""


def _document() -> ScenarioDocument:
    return ScenarioDocument.model_validate(yaml.safe_load(DOCUMENT))


class TestDocument:
    def test_a_pedestrian_stands_unless_given_a_posture(self) -> None:
        document = _document()
        assert document.entities[2].posture == STANDING
        # Left out of a saved document, which is as it was before postures.
        saved = document.model_dump(mode="json", exclude_defaults=True)
        assert "posture" not in saved["entities"][2]

    def test_a_choice_is_read_and_round_trips(self) -> None:
        walker = _document().entities[1]
        assert walker.posture == PostureChoice(
            by="${walker_posture}", choices=["standing", "lying_supine"]
        )
        again = ScenarioDocument.model_validate(_document().model_dump(mode="json"))
        assert again.entities[1].posture == walker.posture

    def test_a_blank_choice_is_refused(self) -> None:
        with pytest.raises(ValueError, match="blank"):
            PostureChoice(by="${walker_posture}", choices=["standing", " "])

    def test_the_document_is_valid(self) -> None:
        assert not validate_document(_document()).errors

    @pytest.mark.parametrize(("value", "posture"), [(0, STANDING), (1, "lying_supine")])
    def test_each_case_holds_its_choice(self, value: int, posture: str) -> None:
        resolved = resolve_document(_document(), {"walker_posture": value})
        assert resolved.entities[1].concrete_posture == posture
        compiled = compile_document(_document(), params={"walker_posture": value})
        walker = next(e for e in compiled.npcs if e.id == "walker")
        assert walker.posture == posture

    def test_the_run_builds_the_pedestrian_in_its_posture(self) -> None:
        document = resolve_document(_document(), {"walker_posture": 1})
        built = built_entities(document)
        assert built["walker"].posture == "lying_supine"
        assert built["walker"].walker_type == "auto:child"

    def test_a_posture_still_chosen_has_no_concrete_one(self) -> None:
        with pytest.raises(ValueError, match="resolve the document"):
            _ = _document().entities[1].concrete_posture

    def test_a_posture_the_table_lacks_is_an_error_in_its_case(self) -> None:
        document = _document()
        posture = document.entities[1].posture
        assert isinstance(posture, PostureChoice)
        posture.choices[1] = "lying_face_down"
        errors = [
            e
            for e in validate_document(document).errors
            if e.path == "entities[1].posture"
        ]
        assert len(errors) == 1
        assert "walker_posture=1" in errors[0].message
        assert "lying_supine" in errors[0].message

    def test_an_index_out_of_the_choices_is_an_error(self) -> None:
        document = _document()
        posture = document.entities[1].posture
        assert isinstance(posture, PostureChoice)
        posture.by = "${walker_posture + 1}"
        errors = [
            e
            for e in validate_document(document).errors
            if e.path == "entities[1].posture.by"
        ]
        assert len(errors) == 1
        assert "no index" in errors[0].message

    @pytest.mark.parametrize("index", [0, 2])
    def test_only_a_pedestrian_holds_a_posture(self, index: int) -> None:
        document = _document()
        document.entities[index].posture = "sitting"
        assert any(
            e.path == f"entities[{index}].posture" and "Only a pedestrian" in e.message
            for e in validate_document(document).errors
        )

    @pytest.mark.parametrize("choices", [[STANDING, STANDING], [STANDING, "sitting"]])
    def test_the_ego_s_posture_is_not_chosen(self, choices: list[str]) -> None:
        document = _document()
        document.entities[0].posture = PostureChoice(
            by="${walker_posture}", choices=choices
        )
        errors = [e for e in validate_document(document).errors if "posture" in e.path]
        # Said once, as written, not again for the case that sits.
        assert [(e.path, "The ego holds no posture" in e.message) for e in errors] == [
            ("entities[0].posture", True)
        ]

    def test_an_ego_given_a_posture_is_an_ego_in_the_message(self) -> None:
        document = _document()
        document.entities[0].posture = "sitting"
        messages = [
            e.message
            for e in validate_document(document).errors
            if e.path == "entities[0].posture"
        ]
        assert messages and "an ego has no skeleton" in messages[0]

    def test_a_posture_is_stripped_as_a_choice_is(self) -> None:
        document = _document()
        document.entities[1].posture = " lying_prone "
        again = ScenarioDocument.model_validate(document.to_yaml_dict())
        assert again.entities[1].posture == "lying_prone"
        assert not validate_document(again).errors

    def test_a_chosen_kind_holds_a_posture_only_where_it_is_a_pedestrian(
        self,
    ) -> None:
        raw = yaml.safe_load(DOCUMENT)
        raw["entities"][2] = {
            "id": "thing",
            "kind": {
                "by": "${walker_posture}",
                "choices": [{"kind": "pedestrian"}, {"kind": "vehicle"}],
            },
            "posture": "sitting",
            "spawn": {"lanelet_id": 243},
        }
        errors = validate_document(ScenarioDocument.model_validate(raw)).errors
        assert any(
            e.path == "entities[2].posture"
            and "walker_posture=1" in e.message
            and "Only a pedestrian" in e.message
            for e in errors
        ), [(e.path, e.message) for e in errors]

    def test_standing_is_any_kind_s(self) -> None:
        document = _document()
        document.entities[2].posture = STANDING
        assert not validate_document(document).errors


#: A document from before postures: ``document_digest`` gave it
#: :data:`PRE_POSTURE_DIGEST` on e101df7d59 (origin/master before #3577), so
#: a gate baseline recorded then still names the same document.
PRE_POSTURE: dict[str, Any] = {
    "id": "pinned",
    "entities": [
        {"id": "ego", "kind": "ego"},
        {"id": "walker", "kind": "pedestrian", "vehicle_type": "auto:child"},
        {"id": "car", "kind": "vehicle"},
    ],
}
PRE_POSTURE_DIGEST = "68e132c1244bddc3d7383af9341304febe1d90fa655f1ee9b599d32506f8febc"


class TestSavedDocument:
    def test_a_standing_posture_is_not_written(self) -> None:
        dumped = ScenarioDocument.model_validate(PRE_POSTURE).to_yaml_dict()
        assert all("posture" not in entity for entity in dumped["entities"])

    def test_a_document_from_before_postures_digests_as_it_did(self) -> None:
        document = ScenarioDocument.model_validate(PRE_POSTURE)
        assert document_digest(document) == PRE_POSTURE_DIGEST

    def test_a_posture_is_written_and_read_back(self) -> None:
        document = ScenarioDocument.model_validate(PRE_POSTURE)
        document.entities[1].posture = "lying_prone"
        dumped = document.to_yaml_dict()
        assert dumped["entities"][1]["posture"] == "lying_prone"
        assert document_digest(document) != PRE_POSTURE_DIGEST
        again = ScenarioDocument.model_validate(dumped)
        assert again.entities[1].posture == "lying_prone"

    def test_a_chosen_posture_is_written(self) -> None:
        dumped = _document().to_yaml_dict()
        assert dumped["entities"][1]["posture"] == {
            "by": "${walker_posture}",
            "choices": ["standing", "lying_supine"],
        }


# ----------------------------------------------------------------------
# The documentation's examples
# ----------------------------------------------------------------------

DOCS = Path(__file__).resolve().parents[2] / "docs"


def _docs_block(page: str, marker: str) -> dict[str, Any]:
    """The YAML block of *page* that holds *marker*."""
    text = (DOCS / page).read_text(encoding="utf-8")
    blocks = [b.split("```", 1)[0] for b in text.split("```yaml\n")[1:]]
    found = [b for b in blocks if marker in b]
    assert len(found) == 1, f"{page}: {len(found)} blocks hold {marker!r}"
    return yaml.safe_load(found[0])


@pytest.mark.parametrize(
    ("page", "marker"),
    [
        ("pedestrian_motion.md", "posture: {by:"),
        ("logical_scenarios.md", "posture: {by:"),
    ],
)
def test_a_docs_example_validates_and_compiles(page: str, marker: str) -> None:
    block = _docs_block(page, marker)
    walker = next(e for e in block["entities"] if e["kind"] == "pedestrian")
    walker.setdefault("spawn", {"lanelet_id": 244})
    document = ScenarioDocument.model_validate(
        {
            "id": "docs_example",
            **block,
            "entities": [
                {"id": "ego", "kind": "ego", "spawn": {"lanelet_id": 242}},
                *block["entities"],
            ],
            "assertions": {
                "pass": [{"type": "elapsed_time", "params": {"duration_seconds": 5}}],
                "fail": [{"type": "timeout", "params": {"timeout_seconds": 30}}],
            },
        }
    )
    report = validate_document(document)
    assert not report.errors, [(e.path, e.message) for e in report.errors]
    postured = document.entities[1].posture
    assert isinstance(postured, PostureChoice)
    name = postured.by.strip("${}")
    seen = set()
    for value in (0, 1):
        compiled = compile_document(document, params={name: value})
        seen.add(next(e for e in compiled.npcs if e.kind == "pedestrian").posture)
    assert seen == {STANDING, "lying_supine"}


def test_the_docs_table_names_every_posture() -> None:
    text = (DOCS / "pedestrian_motion.md").read_text(encoding="utf-8")
    for name in posture_names():
        assert f"| `{name}` |" in text, name
