"""A pedestrian's static posture, from the bundled joint-angle table (#3577).

The walker is the one :mod:`test_play_motion` fakes: standing at attention,
its ``set_bones`` keeping what it was given.
"""

from __future__ import annotations

import math
from pathlib import Path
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
from autoware_carla_scenario.pedestrian.posture import (
    POSTURE_TABLE,
    STANDING,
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
    assert set(frame) == {"Spine1", "LeftLeg", "RightLeg"}
    assert _close(frame["Spine1"], (-1.0, 0.0, 0.0))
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
    assert _close(_direction(at, "crl_spine__C", "crl_spine01__C"), (-1, 0, 0))
    assert _close(_direction(at, "crl_neck__C", "crl_Head__C"), (-1, 0, 0))
    assert _close(_direction(at, "crl_thigh__L", "crl_leg__L"), (1, 0, 0))
    assert _close(_direction(at, "crl_leg__R", "crl_foot__R"), (1, 0, 0))
    # The arms, carried by the spine, lie along the body towards the feet.
    assert _close(_direction(at, "crl_arm__L", "crl_foreArm__L"), (1, 0, 0))
    # The toes point up: it lies on its back.
    assert _direction(at, "crl_foot__L", "crl_toe__L")[2] > 0.5
    # The backs of the thighs (5 cm below the hips, less 8 cm of thigh) rest
    # where the soles (1.03 m below the hips) stood.
    assert retarget.lift == pytest.approx(-0.90, abs=1e-6)


def test_lying_on_its_front_lies_face_down() -> None:
    retarget, at = _posed("lying_prone")
    assert _close(_direction(at, "crl_spine__C", "crl_spine01__C"), (1, 0, 0))
    assert _close(_direction(at, "crl_thigh__R", "crl_leg__R"), (-1, 0, 0))
    assert _close(_direction(at, "crl_foot__R", "crl_toe__R"), (-1, 0, 0))
    assert _close(_direction(at, "crl_arm__R", "crl_foreArm__R"), (-1, 0, 0))
    assert retarget.lift == pytest.approx(-0.90, abs=1e-6)


def test_lying_on_its_side_lies_across_the_way_it_faced() -> None:
    # Facing +y, its right is -x.
    retarget, at = _posed("lying_side", yaw=90.0)
    assert _close(_direction(at, "crl_spine__C", "crl_spine01__C"), (-1, 0, 0))
    assert _close(_direction(at, "crl_thigh__L", "crl_leg__L"), (1, 0, 0))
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


def test_crouching_squats_on_its_feet() -> None:
    retarget, at = _posed("crouching")
    assert _direction(at, "crl_leg__L", "crl_foot__L")[2] < -0.9
    assert _close(_direction(at, "crl_foot__L", "crl_toe__L"), (1, 0, 0))
    # Its hips half as high as they stood, its ankles just off the ground
    # where the soles stood (3 cm below the toes' bone): the flesh of the
    # shins (5 cm) rests on it.
    assert -0.6 < retarget.lift < -0.4
    assert at["crl_foot__L"][2] == pytest.approx(0.02, abs=1e-6)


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
        assert _close(_direction(last, "crl_spine__C", "crl_spine01__C"), (-1, 0, 0))
        # Only the mesh is lowered: the walker stays where CARLA has it.
        assert scene.walker.z == 0.0

    def test_a_duration_hands_the_walker_back(self, scene: _Scene) -> None:
        action = HoldPostureAction("walker1", "sitting", duration_s=1.0)
        scene.run(action, 1.5)
        assert not action.playing
        assert action.state is ActionState.COMPLETE
        assert scene.walker.blend == 0.0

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

    def test_standing_is_any_kind_s(self) -> None:
        document = _document()
        document.entities[2].posture = STANDING
        assert not validate_document(document).errors
