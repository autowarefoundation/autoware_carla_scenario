"""The Reverse card: a vehicle backed up along its lane or a path (#3607).

The vehicle is the trajectory tests' fake, with a light state; the lane is
the relative-lane tests' synthetic straight road (three 10 m lanelets along
CARLA +x, the Lanelet2 and CARLA frames aligned), so the path behind the
vehicle is laid through the lanelets that precede the one it is on.  No
CARLA server.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterator
from typing import Any

import pytest
import typesafe_carla.carla as carla

from autoware_carla_scenario import (
    FollowSpeedAction,
    ReverseAction,
    TrajectoryFollowingMode,
)
from autoware_carla_scenario.action_state import ActionState
from autoware_carla_scenario.actions.reverse import (
    backward_path,
    reverse_path,
)
from autoware_carla_scenario.authoring import registry
from autoware_carla_scenario.authoring.builders import instantiate_action
from autoware_carla_scenario.authoring.compiler import BuildContext, compile_document
from autoware_carla_scenario.authoring.models import ScenarioDocument, read_document
from autoware_carla_scenario.authoring.validator import validate_document
from autoware_carla_scenario.conditions import ElapsedTimeCondition
from autoware_carla_scenario.control_domain import ControlDomain
from autoware_carla_scenario.entity.registry import (
    register_entity,
    register_pedestrian_entity,
    unregister_entity,
)
from autoware_carla_scenario.trajectory.model import MapPose, ResolvedTrajectory

from .test_relative_lane_pose import loaded, road  # noqa: F401 -- fixtures
from .test_routing_trajectory_action import _DT, _Actor, _Entity, _run, _World

_REVERSE = int(carla.VehicleLightState.Reverse)
_LOW_BEAM = int(carla.VehicleLightState.LowBeam)


class _LitActor(_Actor):
    """The trajectory tests' vehicle, with a light state."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.lights = _LOW_BEAM

    def get_light_state(self) -> int:
        return self.lights

    def set_light_state(self, state: int) -> None:
        self.lights = int(state)


class _LitEntity(_Entity):
    """The trajectory tests' entity, of a vehicle with a light state."""

    actor: _LitActor


def _vehicle(x: float, y: float, yaw: float = 0.0) -> Iterator[_LitEntity]:
    registered = _LitEntity(_LitActor(x=x, y=y, yaw=yaw))
    register_entity("npc1", registered)
    yield registered
    unregister_entity("npc1")


@pytest.fixture
def on_lane(loaded: None) -> Iterator[_LitEntity]:  # noqa: F811 -- the fixture
    """A vehicle 25 m along the road, 0.3 m right of its lane's centre."""
    yield from _vehicle(25.0, 0.3)


@pytest.fixture
def off_road(loaded: None) -> Iterator[_LitEntity]:  # noqa: F811 -- the fixture
    """A vehicle at the origin facing +x, its path written out."""
    yield from _vehicle(0.0, 0.0)


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


class TestConstruction:
    @pytest.mark.parametrize("value", [0.0, -1.0, math.nan, math.inf, True])
    @pytest.mark.parametrize("name", ["distance", "speed"])
    def test_a_distance_or_speed_not_positive_is_refused(
        self, name: str, value: Any
    ) -> None:
        kwargs: dict[str, Any] = {"distance": 8.0, "speed": 1.5, name: value}
        with pytest.raises(ValueError, match=f"{name} must be finite and positive"):
            ReverseAction("npc1", **kwargs)

    def test_an_empty_path_is_refused(self) -> None:
        with pytest.raises(ValueError, match="at least one point"):
            ReverseAction("npc1", 8.0, 1.5, path=[])

    def test_it_is_placed_at_its_speed_and_holds_the_vehicle(self) -> None:
        action = ReverseAction("npc1", 8.0, 1.5)
        assert (action.distance, action.speed, action.path) == (8.0, 1.5, None)
        assert action._following_mode is TrajectoryFollowingMode.POSITION
        claims = action._control_claims()
        assert ("npc1", ControlDomain.LONGITUDINAL) in claims
        assert ("npc1", ControlDomain.LATERAL) in claims
        assert ("npc1", ControlDomain.LIGHTING) in claims
        # Of the lighting, the reverse lights alone: an indicator or the
        # headlights switched in the same tick do not conflict.
        assert action._control_bits(ControlDomain.LIGHTING) == _REVERSE

    def test_the_document_path_sources(self) -> None:
        assert reverse_path("lane", None) is None
        assert reverse_path("vertices", "1, 2\n3, 4, 0.5") == [
            MapPose(1.0, 2.0),
            MapPose(3.0, 4.0, 0.5),
        ]
        with pytest.raises(ValueError, match="at least one vertex"):
            reverse_path("vertices", "")
        with pytest.raises(ValueError, match="path_source"):
            reverse_path("goal", None)


# ---------------------------------------------------------------------------
# The path
# ---------------------------------------------------------------------------


class TestBackwardPath:
    def test_a_vertex_without_a_yaw_faces_away_from_the_way_it_goes(self) -> None:
        path = backward_path(
            ResolvedTrajectory(
                xs=[0.0, -4.0, -4.0],
                ys=[0.0, 0.0, 4.0],
                zs=[0.0] * 3,
                yaws=[0.0, None, None],
            ),
            100.0,
        )
        # Given at the start; at the corner half way between -x and +y
        # travel, faced the other way; at the end, away from +y.
        assert path.yaws[0] == 0.0
        assert path.yaws[1] == pytest.approx(-45.0)
        assert path.yaws[2] == pytest.approx(-90.0)
        # So it moves backwards: along the path, facing the other way.
        sample = path.at_distance(1.0, 2.0)
        assert (sample.vx, sample.vy) == (pytest.approx(-2.0), pytest.approx(0.0))

    def test_it_is_cut_at_the_distance(self) -> None:
        path = backward_path(
            ResolvedTrajectory(
                xs=[0.0, -10.0, -20.0], ys=[0.0] * 3, zs=[0.0] * 3, yaws=[0.0] * 3
            ),
            12.5,
        )
        assert path.length == pytest.approx(12.5)
        assert path.xs[-1] == pytest.approx(-12.5)


# ---------------------------------------------------------------------------
# Along the lane
# ---------------------------------------------------------------------------


class TestAlongTheLane:
    def test_it_backs_along_the_lane_in_reverse_gear_facing_forward(
        self, on_lane: _LitEntity
    ) -> None:
        actor = on_lane.actor
        action = ReverseAction("npc1", 8.0, 2.0)
        _run(action, actor, 2.0)
        assert action.state is ActionState.RUNNING
        # 2 s at 2 m/s: 4 m back, measured along the path.
        assert action._distance == pytest.approx(4.0)
        assert actor.x == pytest.approx(21.0, abs=1e-6)
        # Its offset from the lane's centre, and its heading, kept.
        assert actor.y == pytest.approx(0.3, abs=1e-6)
        assert actor.yaw == pytest.approx(0.0, abs=1e-6)
        assert actor.vx == pytest.approx(-2.0)
        # The reverse gear, no throttle, no brake; the reverse lights on,
        # the others as they were.
        assert actor.control.reverse is True
        assert actor.control.throttle == 0.0
        assert actor.control.brake == 0.0
        assert actor.lights == _LOW_BEAM | _REVERSE
        assert on_lane.released == 1

    def test_it_ends_when_the_distance_is_covered(self, on_lane: _LitEntity) -> None:
        actor = on_lane.actor
        action = ReverseAction("npc1", 8.0, 2.0)
        # Back from R2 into R1, the lanelet before it.
        _run(action, actor, 5.0)
        assert action.finished
        assert action.state is ActionState.COMPLETE
        assert (actor.x, actor.y) == (pytest.approx(17.0), pytest.approx(0.3))
        assert actor.yaw == pytest.approx(0.0, abs=1e-6)
        # Stood there on the brake, out of reverse, its reverse lights off.
        assert actor.speed == 0.0
        assert actor.control.brake == 1.0
        assert actor.control.reverse is False
        assert actor.lights == _LOW_BEAM

    def test_it_waits_for_its_trigger(self, on_lane: _LitEntity) -> None:
        actor = on_lane.actor
        action = ReverseAction("npc1", 4.0, 2.0, ElapsedTimeCondition(1.0, label="t1"))
        _run(action, actor, 1.0)
        assert action.state is ActionState.STANDBY
        assert actor.x == 25.0 and actor.lights == _LOW_BEAM
        _run(action, actor, 3.0, start=1.0)
        assert action.state is ActionState.COMPLETE
        assert actor.x == pytest.approx(21.0)

    def test_until_ends_it_sooner_with_the_lights_off(
        self, on_lane: _LitEntity
    ) -> None:
        actor = on_lane.actor
        action = ReverseAction(
            "npc1", 8.0, 2.0, until=ElapsedTimeCondition(1.0, label="t1")
        )
        _run(action, actor, 2.0)
        assert not action.finished
        assert action.state is ActionState.COMPLETE
        assert actor.x == pytest.approx(23.0, abs=0.11)
        assert actor.control.brake == 1.0
        assert actor.lights == _LOW_BEAM

    def test_a_vehicle_facing_against_its_lane_backs_the_way_the_lane_goes(
        self,
        loaded: None,  # noqa: F811 -- the fixture
    ) -> None:
        # On a one-way road the wrong way round: its own lane, at about pi.
        for entity in _vehicle(25.0, 0.0, yaw=180.0):
            actor = entity.actor
            action = ReverseAction("npc1", 4.0, 2.0)
            _run(action, actor, 1.0)
            assert actor.x == pytest.approx(27.0)
            assert abs(actor.yaw) == pytest.approx(180.0, abs=1e-4)
            # Moving +x while facing -x: backwards.
            assert actor.vx == pytest.approx(2.0)
            assert actor.control.reverse is True
            _run(action, actor, 2.0, start=1.0)
            assert action.state is ActionState.COMPLETE
            assert actor.x == pytest.approx(29.0)

    def test_an_angled_vehicle_keeps_its_angle_to_the_lane(
        self,
        loaded: None,  # noqa: F811 -- the fixture
    ) -> None:
        # CARLA yaw 10 degrees (clockwise): 10 degrees right of the lane.
        for entity in _vehicle(25.0, 0.0, yaw=10.0):
            actor = entity.actor
            _run(ReverseAction("npc1", 3.0, 2.0), actor, 1.0)
            assert actor.yaw == pytest.approx(10.0, abs=1e-3)
            assert actor.y == pytest.approx(0.0, abs=1e-6)

    def test_the_distance_is_measured_along_the_offset_path_round_a_bend(
        self,
        loaded: None,  # noqa: F811 -- the fixture
    ) -> None:
        # 4 m along the branch (45 degrees right of R1, whose end it starts
        # at), 1 m left of its centre: backing 8 m takes it round the bend
        # onto R1, on the inside, where the offset path is shorter than the
        # centreline.
        root = math.sqrt(0.5)
        x, y = 20.0 + 4.0 * root + root, 4.0 * root - root
        for entity in _vehicle(x, y, yaw=45.0):
            actor = entity.actor
            action = ReverseAction("npc1", 8.0, 2.0)
            _run(action, actor, 5.0)
            assert action.state is ActionState.COMPLETE
            assert action._resolved is not None
            assert action._resolved.length == pytest.approx(8.0)
            assert actor.yaw == pytest.approx(0.0, abs=1e-3)
            assert actor.y == pytest.approx(-1.0, abs=1e-3)

    def test_a_lane_that_ends_behind_short_of_the_distance_is_refused(
        self,
        loaded: None,  # noqa: F811 -- the fixture
    ) -> None:
        # 5 m along R0, which no lanelet precedes.
        for entity in _vehicle(5.0, 0.0):
            action = ReverseAction("npc1", 8.0, 2.0)
            with pytest.raises(
                ValueError,
                match=r"ends 5\.00 m back \(in lanelet 101\), 3\.00 m short of "
                r"distance_m=8",
            ):
                _run(action, entity.actor, 0.1)

    def test_reverse_lights_already_on_are_left_on(self, on_lane: _LitEntity) -> None:
        actor = on_lane.actor
        actor.lights = _LOW_BEAM | _REVERSE
        action = ReverseAction("npc1", 2.0, 2.0)
        _run(action, actor, 2.0)
        assert action.state is ActionState.COMPLETE
        assert actor.lights == _LOW_BEAM | _REVERSE

    def test_a_change_path_speed_card_retimes_it(self, on_lane: _LitEntity) -> None:
        actor = on_lane.actor
        action = ReverseAction("npc1", 8.0, 2.0)
        stop = FollowSpeedAction(
            "npc1", 0.0, 4.0, ElapsedTimeCondition(1.0, label="stop")
        )
        world = _World()
        elapsed = 0.0
        for _ in range(60):
            action.tick(world, elapsed)
            stop.tick(world, elapsed)
            actor.step(_DT, driven=False)
            elapsed += _DT
        # 2 m at 2 m/s, then 0.5 m braking at 4 m/s^2; held there.
        assert action.state is ActionState.RUNNING
        assert actor.x == pytest.approx(22.5, abs=0.11)
        assert actor.speed == pytest.approx(0.0, abs=1e-6)

    def test_a_pedestrian_is_refused(
        self,
        loaded: None,  # noqa: F811 -- the fixture
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        walker = _LitEntity(_LitActor(x=25.0, type_id="walker.pedestrian.0001"))
        register_pedestrian_entity("npc1", walker)  # type: ignore[arg-type]
        try:
            action = ReverseAction("npc1", 8.0, 2.0)
            with caplog.at_level(logging.WARNING):
                _run(action, walker.actor, 1.0)
        finally:
            unregister_entity("npc1")
        assert action.state is ActionState.COMPLETE
        assert walker.actor.teleports == 0 and walker.released == 0
        warned = [r for r in caplog.records if "not a vehicle" in r.getMessage()]
        assert len(warned) == 1


# ---------------------------------------------------------------------------
# Through written-out points
# ---------------------------------------------------------------------------


class TestThroughPoints:
    def test_it_backs_through_the_points_keeping_its_heading(
        self, off_road: _LitEntity
    ) -> None:
        actor = off_road.actor
        action = ReverseAction("npc1", 8.0, 2.0, path=[MapPose(-20.0, 0.0)])
        _run(action, actor, 2.0)
        assert actor.x == pytest.approx(-4.0)
        assert actor.yaw == pytest.approx(0.0, abs=1e-6)
        assert actor.control.reverse is True
        _run(action, actor, 3.0, start=2.0)
        assert action.state is ActionState.COMPLETE
        # Cut at the distance, short of the point.
        assert actor.x == pytest.approx(-8.0)

    def test_it_turns_to_a_given_yaw_at_the_last_point(
        self, off_road: _LitEntity
    ) -> None:
        actor = off_road.actor
        # Back out to the left (map +y, CARLA -y) to face 0.5 rad left there.
        action = ReverseAction(
            "npc1", 50.0, 2.0, path=[MapPose(-4.0, 0.0), MapPose(-8.0, 4.0, 0.5)]
        )
        _run(action, actor, 6.0)
        assert action.state is ActionState.COMPLETE
        assert (actor.x, actor.y) == (pytest.approx(-8.0), pytest.approx(-4.0))
        # CARLA's yaw is clockwise: 0.5 rad to the left is -28.6 degrees.
        assert actor.yaw == pytest.approx(-math.degrees(0.5))

    def test_a_first_point_ahead_of_it_warns(
        self, off_road: _LitEntity, caplog: pytest.LogCaptureFixture
    ) -> None:
        action = ReverseAction("npc1", 4.0, 2.0, path=[MapPose(10.0, 1.0)])
        with caplog.at_level(logging.WARNING):
            _run(action, off_road.actor, 0.5)
        warned = [r for r in caplog.records if "lies ahead of it" in r.getMessage()]
        assert len(warned) == 1

    def test_a_first_point_behind_it_does_not_warn(
        self, off_road: _LitEntity, caplog: pytest.LogCaptureFixture
    ) -> None:
        action = ReverseAction("npc1", 4.0, 2.0, path=[MapPose(-10.0, 3.0)])
        with caplog.at_level(logging.WARNING):
            _run(action, off_road.actor, 0.5)
        assert not any("lies ahead" in r.getMessage() for r in caplog.records)

    def test_a_path_short_of_the_distance_ends_at_its_end_with_a_warning(
        self, off_road: _LitEntity, caplog: pytest.LogCaptureFixture
    ) -> None:
        actor = off_road.actor
        action = ReverseAction("npc1", 10.0, 2.0, path=[MapPose(-5.0, 0.0)])
        with caplog.at_level(logging.WARNING):
            _run(action, actor, 4.0)
        assert action.state is ActionState.COMPLETE
        assert actor.x == pytest.approx(-5.0)
        assert any("short of" in r.getMessage() for r in caplog.records)

    def test_a_repeating_run_starts_from_where_the_vehicle_then_stands(
        self, off_road: _LitEntity
    ) -> None:
        actor = off_road.actor
        # The path is laid from where the vehicle stands as each run starts.
        action = ReverseAction("npc1", 2.0, 2.0, path=[MapPose(-20.0, 0.0)], once=False)
        xs: list[float] = []
        for tick in range(60):
            _run(action, actor, _DT, start=tick * _DT)
            xs.append(actor.x)
        # Run after run it backs on from where the last left it, never put
        # back to where the first started (CARLA locations are float32).
        assert all(later <= earlier + 1e-4 for earlier, later in zip(xs, xs[1:]))
        assert xs[-1] < -4.0


# ---------------------------------------------------------------------------
# The document
# ---------------------------------------------------------------------------


def _document(params: dict[str, Any], actor: str = "car") -> ScenarioDocument:
    return read_document(
        {
            "entities": [
                {"id": "ego", "kind": "ego", "spawn": {"lanelet_id": 242}},
                {"id": "car", "kind": "vehicle", "spawn": {"lanelet_id": 243}},
                {"id": "ped", "kind": "pedestrian", "spawn": {"lanelet_id": 243}},
            ],
            "actions": [
                {
                    "id": "car_backs_out",
                    "type": "reverse",
                    "actor": actor,
                    "params": params,
                    "trigger": {
                        "type": "entity_distance",
                        "params": {"source": "car", "target": "ego", "distance": 25.0},
                    },
                }
            ],
            "assertions": {
                "pass": [{"type": "elapsed_time", "params": {"duration_seconds": 5}}],
                "fail": [{"type": "timeout", "params": {"timeout_seconds": 30}}],
            },
        }
    )


def _errors(document: ScenarioDocument) -> list[str]:
    return [f"{i.path}: {i.message}" for i in validate_document(document).errors]


class TestDocument:
    def test_the_card_builds_the_action(self) -> None:
        document = _document({"distance_m": 8.0, "speed_ms": 1.5})
        assert _errors(document) == []
        action = instantiate_action(
            compile_document(document).actions[0], BuildContext(scenario=None)
        )
        assert isinstance(action, ReverseAction)
        assert (action.distance, action.speed, action.path) == (8.0, 1.5, None)
        assert action.label.endswith("car_backs_out")

    def test_a_path_of_vertices_builds(self) -> None:
        document = _document(
            {
                "distance_m": 6.0,
                "speed_ms": 1.0,
                "path_source": "vertices",
                "vertices": [[10.0, 20.0], [12.0, 24.0, 1.57]],
            }
        )
        assert _errors(document) == []
        action = instantiate_action(
            compile_document(document).actions[0], BuildContext(scenario=None)
        )
        assert isinstance(action, ReverseAction)
        assert action.path == [MapPose(10.0, 20.0), MapPose(12.0, 24.0, 1.57)]

    @pytest.mark.parametrize(
        "params, where",
        [
            ({"distance_m": 0.0, "speed_ms": 1.5}, "distance_m"),
            ({"distance_m": -2.0, "speed_ms": 1.5}, "distance_m"),
            ({"distance_m": 8.0, "speed_ms": 0.0}, "speed_ms"),
            (
                {"distance_m": 8.0, "speed_ms": 1.5, "path_source": "vertices"},
                "vertices",
            ),
        ],
    )
    def test_bad_input_is_a_document_error(
        self, params: dict[str, Any], where: str
    ) -> None:
        errors = _errors(_document(params))
        assert any(where in error for error in errors), errors

    def test_vertices_given_to_a_lane_path_are_warned_about(self) -> None:
        document = _document(
            {"distance_m": 8.0, "speed_ms": 1.5, "vertices": [[1.0, 2.0]]}
        )
        assert _errors(document) == []
        warnings = [
            f"{i.path}: {i.message}" for i in validate_document(document).warnings
        ]
        assert any("reads no vertices" in w for w in warnings), warnings

    def test_a_pedestrian_cannot_reverse(self) -> None:
        errors = _errors(_document({"distance_m": 8.0, "speed_ms": 1.5}, actor="ped"))
        assert any("actor" in error for error in errors), errors

    def test_the_editor_schema_has_the_card(self) -> None:
        from autoware_carla_scenario.authoring.editor_schema import (  # noqa: PLC0415
            editor_schema,
        )

        spec = registry.get_action_spec("reverse")
        assert spec is not None and spec.category == "Vehicle / Motion"
        cards = {card["type_id"]: card for card in editor_schema()["actions"]}
        fields = {field["name"]: field for field in cards["reverse"]["fields"]}
        assert fields["distance_m"]["exclusive_minimum"] == 0.0
        assert fields["speed_ms"]["exclusive_minimum"] == 0.0
        assert [o["value"] for o in fields["path_source"]["options"]] == [
            "lane",
            "vertices",
        ]


def test_the_tick_is_the_fake_worlds() -> None:
    # The distances above count ticks of the fake world's step.
    assert _DT == 0.05
