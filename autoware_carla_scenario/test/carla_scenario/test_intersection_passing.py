"""``IntersectionPassingScenario``'s judgement of a turn, with CARLA stubbed:
the indicator it must show near the junction, and how often it may steer back."""

from __future__ import annotations

import math
import unittest.mock
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator, Optional
from unittest.mock import MagicMock

import pytest

import typesafe_carla.carla as carla
from autoware_carla_scenario import EgoConfig, Lanelet2Pose, SpawnTransform
from autoware_carla_scenario.conditions.base import BaseCondition, ScenarioResult
from autoware_carla_scenario.examples import intersection_passing as module
from autoware_carla_scenario.examples.configs import IntersectionPassingConfig
from autoware_carla_scenario.examples.intersection_passing import (
    IntersectionPassingScenario,
)
from autoware_carla_scenario.utils.turn_indicator import TurnIndicatorState


class _Switch(BaseCondition):
    """Holds while :attr:`on`; records what it was built with."""

    def __init__(self, *args: Any, label: str, **kwargs: Any) -> None:
        super().__init__(label=label)
        self.args = args
        self.on = False

    def check(self, world: Any, elapsed: float) -> Optional[ScenarioResult]:
        if not self.on:
            return None
        return ScenarioResult(passed=True, message=self.label, elapsed_seconds=elapsed)


class _Turn:
    """A set-up scenario whose nearness to the junction and indicator are
    switched by hand."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        junction: bool = False,
        route: tuple[int, ...] = (411, 207),
        tags: Optional[dict[int, str]] = None,
        **config: Any,
    ) -> None:
        self.near: Optional[_Switch] = None
        self.inside: Optional[_Switch] = None
        self.signalling: Optional[_Switch] = None
        self.opposite: Optional[_Switch] = None
        self.out: Optional[_Switch] = None

        def near(*args: Any, **kwargs: Any) -> _Switch:
            self.near = _Switch(*args, **kwargs)
            return self.near

        def signalling(*args: Any, **kwargs: Any) -> _Switch:
            switch = _Switch(*args, **kwargs)
            if switch.label.startswith("ego_signals_opposite_of_"):
                self.opposite = switch
            else:
                self.signalling = switch
            return switch

        def inside(*args: Any, **kwargs: Any) -> _Switch:
            self.inside = _Switch(*args, **kwargs)
            return self.inside

        # The pass condition's roads are the real class's; out of the junction
        # is switched by hand.
        on_road = module.EntityLanePositionCondition.anywhere_on_road

        def anywhere_on_road(*args: Any, label: str, **kwargs: Any) -> Any:
            if label.startswith("ego_out_on_road_"):
                self.out = _Switch(*args, label=label)
                return self.out
            return on_road(*args, label=label, **kwargs)

        inside.anywhere_on_road = anywhere_on_road  # type: ignore[attr-defined]
        monkeypatch.setattr(module, "EntityPositionDistanceCondition", near)
        monkeypatch.setattr(module, "EntityLanePositionCondition", inside)
        monkeypatch.setattr(module, "TurnIndicatorCondition", signalling)

        def in_junction(i: int) -> bool:
            return junction and i == 411

        monkeypatch.setattr(module, "_is_junction_lanelet", in_junction)
        # The map's turn_direction tags: by default the junction lanelet's is
        # the configured turn, as on a route the sweep bound.
        if tags is None:
            turn = config.get("turn_direction")
            tags = {411: turn} if junction and turn is not None else {}
        monkeypatch.setattr(module, "_junction_turn", tags.get)
        # The run's movement by the framework's own rule, over these tags.
        tagged = tags
        features = SimpleNamespace(turn=lambda i: tagged.get(i) or "")
        monkeypatch.setattr(
            module,
            "_run_movement",
            lambda ids: module.junction_turn(features, list(ids)),  # type: ignore[arg-type]
        )
        monkeypatch.setattr(
            module,
            "route_road_ids",
            lambda ids: [f"road{i}" for i in ids if not in_junction(i)],
        )
        self.scenario = IntersectionPassingScenario(
            EgoConfig(
                spawn_location=SpawnTransform(carla.Transform(carla.Location())),
                vehicle_type="vehicle.mini.cooper",
            ),
            spawn_pose=Lanelet2Pose(lanelet_id=1, s=5.0),
            config=IntersectionPassingConfig(
                expected_route_lanelet_ids=list(route), **config
            ),
        )
        self.scenario.set_client(MagicMock(), 8000)
        with unittest.mock.patch.object(self.scenario, "_setup_ego_spawn"):
            self.scenario.setup()

    def failure(self, label: str) -> BaseCondition:
        return next(c for c in self.scenario._fail_conditions if c.label == label)

    def passes(self) -> list[str]:
        return [c.label for c in self.scenario._pass_conditions]

    def labels(self) -> list[str]:
        return [c.label for c in self.scenario._fail_conditions]


def _fired(condition: BaseCondition, t: float) -> bool:
    result = condition.check(MagicMock(), t)
    return result is not None and result.passed


def test_unset_a_turn_is_not_judged_by_its_indicator_or_steering(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    turn = _Turn(monkeypatch, turn_direction="left")

    assert turn.labels() == ["scenario_timeout"]
    assert turn.near is None and turn.signalling is None


def test_the_indicator_is_the_turn_s_and_measured_from_the_junction_mouth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    turn = _Turn(monkeypatch, turn_direction="right", turn_indicator_before_m=30.0)

    assert "no_right_indicator" in turn.labels()
    assert turn.signalling is not None and turn.near is not None
    assert turn.signalling.args[1] is TurnIndicatorState.RIGHT
    # The start of the route's first lanelet -- its stop line -- within 30 m.
    _, place, value, rule = turn.near.args
    assert (place.lanelet_id, place.s, value, rule.name) == (
        411,
        0.0,
        30.0,
        "LESS_THAN_OR_EQUAL",
    )


def test_a_route_from_the_approach_is_measured_from_its_junction_lanelet(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    turn = _Turn(
        monkeypatch,
        junction=True,
        route=(100, 411, 207),
        turn_direction="left",
        turn_indicator_before_m=30.0,
    )

    assert turn.near is not None and turn.inside is not None
    assert turn.near.args[1].lanelet_id == 411
    assert turn.inside.args[1].lanelet_id == 411


def test_far_from_the_junction_no_indicator_is_needed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    turn = _Turn(monkeypatch, turn_direction="left", turn_indicator_before_m=30.0)
    no_indicator = turn.failure("no_left_indicator")

    assert not any(_fired(no_indicator, t / 10) for t in range(50))


def test_near_the_junction_without_the_indicator_fails_after_the_grace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    turn = _Turn(monkeypatch, turn_direction="left", turn_indicator_before_m=30.0)
    no_indicator = turn.failure("no_left_indicator")
    assert turn.near is not None

    turn.near.on = True
    assert not _fired(no_indicator, 0.0)
    assert not _fired(no_indicator, 0.4)
    assert _fired(no_indicator, 0.5)


def test_signalling_near_the_junction_passes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    turn = _Turn(monkeypatch, turn_direction="left", turn_indicator_before_m=30.0)
    no_indicator = turn.failure("no_left_indicator")
    assert turn.near is not None and turn.signalling is not None

    turn.near.on = turn.signalling.on = True
    assert not any(_fired(no_indicator, t / 10) for t in range(50))


def test_a_blink_of_the_command_is_not_a_turn_without_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    turn = _Turn(monkeypatch, turn_direction="left", turn_indicator_before_m=30.0)
    no_indicator = turn.failure("no_left_indicator")
    assert turn.near is not None and turn.signalling is not None

    turn.near.on = turn.signalling.on = True
    assert not _fired(no_indicator, 0.0)
    turn.signalling.on = False
    assert not _fired(no_indicator, 0.1)
    assert not _fired(no_indicator, 0.3)
    turn.signalling.on = True
    assert not _fired(no_indicator, 0.4)
    turn.signalling.on = False
    assert not _fired(no_indicator, 0.5)
    assert not _fired(no_indicator, 0.8)


def test_the_indicator_is_judged_until_the_ego_is_in_the_junction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    turn = _Turn(monkeypatch, turn_direction="left", turn_indicator_before_m=30.0)
    no_indicator = turn.failure("no_left_indicator")
    assert turn.near is not None and turn.inside is not None
    assert turn.signalling is not None
    # On the route's first lanelet: the junction's mouth.
    assert turn.inside.args[1] == Lanelet2Pose(lanelet_id=411, s=0.0)

    turn.near.on = turn.signalling.on = True
    assert not _fired(no_indicator, 0.0)
    # Inside, the mouth falls behind and the distance grows: the approach is
    # latched from where it began, and so is the junction.
    turn.near.on = False
    turn.inside.on = True
    assert not _fired(no_indicator, 0.5)
    # A driver cancels the indicator as the turn straightens out.
    turn.inside.on = False
    turn.signalling.on = False
    assert not any(_fired(no_indicator, 1.0 + t / 10) for t in range(30))


def test_an_approach_faster_than_the_grace_fails_entering_the_junction_unsignalled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 5 m at 40 km/h is 0.45 s: in the junction before the 0.5 s grace is up.
    turn = _Turn(monkeypatch, turn_direction="right", turn_indicator_before_m=5.0)
    no_indicator = turn.failure("no_right_indicator")
    into_junction = turn.failure("no_right_indicator_into_junction")
    assert turn.near is not None and turn.inside is not None

    turn.near.on = True
    assert not _fired(no_indicator, 0.0) and not _fired(into_junction, 0.0)
    assert not _fired(no_indicator, 0.4) and not _fired(into_junction, 0.4)
    turn.near.on = False
    turn.inside.on = True
    assert not _fired(no_indicator, 0.5)
    assert _fired(into_junction, 0.5)


def test_signalling_on_the_approach_enters_the_junction_unfailed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    turn = _Turn(monkeypatch, turn_direction="right", turn_indicator_before_m=5.0)
    into_junction = turn.failure("no_right_indicator_into_junction")
    assert turn.near is not None and turn.inside is not None
    assert turn.signalling is not None

    # Signalled on the approach, and cancelled in the junction.
    turn.near.on = turn.signalling.on = True
    assert not _fired(into_junction, 0.0)
    turn.near.on = turn.signalling.on = False
    turn.inside.on = True
    assert not any(_fired(into_junction, 0.1 + t / 10) for t in range(20))


def test_a_signal_before_the_approach_does_not_count_for_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    turn = _Turn(monkeypatch, turn_direction="right", turn_indicator_before_m=5.0)
    into_junction = turn.failure("no_right_indicator_into_junction")
    assert turn.near is not None and turn.inside is not None
    assert turn.signalling is not None

    turn.signalling.on = True
    assert not _fired(into_junction, 0.0)
    turn.signalling.on = False
    turn.near.on = True
    assert not _fired(into_junction, 0.1)
    turn.inside.on = True
    assert _fired(into_junction, 0.2)


def test_steering_back_too_often_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    turn = _Turn(monkeypatch, turn_direction="right", max_steering_reversals=5)

    assert turn.failure("steering_reversals").get_details() == {
        "metric": "steering_reversals",
        "rule": "GREATER_THAN_OR_EQUAL",
        "value": 5.0,
        "unit": "count",
        "tolerance": 1e-6,
        "max_ng_seconds": 0.0,
    }


def test_the_indicator_and_the_steering_are_counted_apart(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    turn = _Turn(
        monkeypatch,
        turn_direction="left",
        max_steering_reversals=6,
        max_turn_indicator_changes=3,
    )

    assert {
        label: turn.failure(label).get_details()["value"]
        for label in ("steering_reversals", "turn_indicator_changes")
    } == {"steering_reversals": 6.0, "turn_indicator_changes": 3.0}
    assert turn.failure("turn_indicator_changes").get_details()["metric"] == (
        "turn_indicator_changes"
    )


def test_a_turn_is_passed_on_the_road_after_the_junction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _Turn(monkeypatch, turn_direction="left").passes() == [
        "ego_on_road_road411_sticky AND ego_on_road_road207_sticky"
    ]
    assert _Turn(monkeypatch, junction=True, turn_direction="left").passes() == [
        "ego_on_road_road207_sticky"
    ]


def test_a_turn_can_be_passed_on_its_last_lanelet_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The road is any of its lanes, the oncoming one too: the last lanelet is
    # the lane the turn comes out on.
    turn = _Turn(
        monkeypatch, junction=True, turn_direction="left", pass_on_last_lanelet=True
    )

    assert turn.passes() == ["ego_on_road_road207_sticky AND ego_on_lanelet_207_sticky"]
    assert turn.inside is not None
    assert turn.inside.args[1] == Lanelet2Pose(lanelet_id=207, s=0.0)


@pytest.fixture(scope="module")
def loaded_map() -> Iterator[None]:
    from autoware_carla_scenario.coordinate.map_manager import MapManager

    data = Path(__file__).resolve().parents[3] / "data"
    saved = MapManager._instance
    MapManager.reset()
    MapManager.get_instance().initialize(
        data / "nishishinjuku_carla.xodr", data / "nishishinjuku.osm"
    )
    yield
    MapManager._instance = saved


@pytest.mark.parametrize("route", [(411, 207), (460, 265)])
@pytest.mark.parametrize("short_m", [-0.5, 0.0, 0.05, 0.5, 1.5])
@pytest.mark.usefixtures("loaded_map")
def test_an_ego_that_stops_short_of_its_goal_passes(
    monkeypatch: pytest.MonkeyPatch, route: tuple[int, int], short_m: float
) -> None:
    """The goal is the start of the last lanelet, where the ego's centre is
    sent to stop: one that stops a little short of it has arrived (#4377)."""
    from autoware_carla_scenario.coordinate.transform import to_carla_world

    monkeypatch.setattr(module, "check_turn_matches_route", lambda *_, **__: None)
    scenario = IntersectionPassingScenario(
        EgoConfig(
            spawn_location=SpawnTransform(carla.Transform(carla.Location())),
            vehicle_type="vehicle.mini.cooper",
        ),
        spawn_pose=Lanelet2Pose(lanelet_id=1, s=5.0),
        config=IntersectionPassingConfig(
            expected_route_lanelet_ids=list(route), pass_on_last_lanelet=True
        ),
    )
    scenario.set_client(MagicMock(), 8000)
    with unittest.mock.patch.object(scenario, "_setup_ego_spawn"):
        scenario.setup()
    (passing,) = scenario._pass_conditions

    def stands(pose: Lanelet2Pose, back_m: float = 0.0) -> bool:
        at = to_carla_world(pose)
        yaw = math.radians(at.yaw)
        ego = MagicMock()
        ego.attributes = {"role_name": "Ego"}
        location = carla.Location(
            at.x - back_m * math.cos(yaw), at.y - back_m * math.sin(yaw), at.z
        )
        ego.get_location.return_value = location
        ego.get_transform.return_value = carla.Transform(
            location, carla.Rotation(yaw=at.yaw)
        )
        ego.bounding_box = carla.BoundingBox(
            carla.Location(0.0, 0.0, 0.7), carla.Vector3D(2.2, 0.9, 0.7)
        )
        world = MagicMock()
        world.get_actors.return_value = [ego]
        return passing.check(world, 1.0) is not None

    assert not stands(Lanelet2Pose(lanelet_id=route[0], s=1.0))
    assert scenario.goal_pose is not None
    assert stands(scenario.goal_pose, short_m)


#: Each lanelet's road: 208 continues 207's.
_ROADS = {100: "road100", 411: "road411", 207: "road207", 208: "road207"}


@pytest.mark.parametrize(
    "route, roads",
    [
        # A turn: through the junction's lanelet 411, whose road reads as another.
        ([411, 207], ["road207"]),
        # Two lanelets on one road are asserted once.
        ([100, 411, 207, 208], ["road100", "road207"]),
        # A junction alone is all there is to go by.
        ([411], ["road411"]),
    ],
)
def test_the_route_is_asserted_by_the_roads_outside_the_junction(
    monkeypatch: pytest.MonkeyPatch, route: list[int], roads: list[str]
) -> None:
    from autoware_carla_scenario.coordinate import transform

    layer = {
        i: SimpleNamespace(
            id=i, attributes={"turn_direction": "left"} if i == 411 else {}
        )
        for i in _ROADS
    }
    # One lane wide: no neighbour makes 411 a turn pocket (#3083).
    nothing = lambda lanelet: None  # noqa: E731
    graph = SimpleNamespace(
        left=nothing,
        right=nothing,
        adjacentLeft=nothing,
        adjacentRight=nothing,
        following=lambda lanelet: [],
        previous=lambda lanelet: [],
    )
    mm = SimpleNamespace(
        lanelet_map=SimpleNamespace(laneletLayer=layer), routing_graph=graph
    )
    monkeypatch.setattr(
        transform.MapManager, "get_instance", classmethod(lambda cls: mm)
    )
    monkeypatch.setattr(transform, "lanelet_length", lambda i: 20.0)
    monkeypatch.setattr(
        transform,
        "to_opendrive",
        lambda pose: SimpleNamespace(road_id=_ROADS[pose.lanelet_id]),
    )

    assert transform.route_road_ids(route) == roads


def test_unasked_the_other_side_s_indicator_is_not_judged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    turn = _Turn(monkeypatch, junction=True, turn_direction="left")

    assert turn.out is None and turn.opposite is None


def test_the_other_side_s_indicator_fails_until_out_of_the_junction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    turn = _Turn(
        monkeypatch,
        junction=True,
        turn_direction="right",
        turn_indicator_grace_seconds=0.5,
        opposite_turn_indicator_fails=True,
    )
    opposite = turn.failure("opposite_indicator_for_right")
    assert turn.opposite is not None and turn.out is not None
    assert turn.opposite.args[1] == TurnIndicatorState.LEFT

    # A blink of it, shorter than the grace, passes.
    turn.opposite.on = True
    assert not _fired(opposite, 0.0)
    turn.opposite.on = False
    assert not _fired(opposite, 0.3)
    # Held, it fails.
    turn.opposite.on = True
    assert not _fired(opposite, 1.0)
    assert _fired(opposite, 1.6)


def test_the_other_side_s_indicator_out_of_the_junction_is_the_next_turn_s(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    turn = _Turn(
        monkeypatch,
        junction=True,
        turn_direction="left",
        opposite_turn_indicator_fails=True,
    )
    opposite = turn.failure("opposite_indicator_for_left")
    assert turn.opposite is not None and turn.out is not None
    assert turn.opposite.args[1] == TurnIndicatorState.RIGHT

    turn.out.on = True
    assert not _fired(opposite, 0.0)
    turn.opposite.on = True
    assert not _fired(opposite, 1.0)
    assert not _fired(opposite, 2.0)


@pytest.mark.parametrize(
    "config, message",
    [
        (
            {"opposite_turn_indicator_fails": True},
            r"^scenario\.opposite_turn_indicator_fails needs scenario\.turn_direction "
            "left or right",
        ),
        (
            {"turn_direction": "left", "opposite_turn_indicator_fails": "false"},
            r"^scenario\.opposite_turn_indicator_fails must be true or false",
        ),
        (
            {"turn_indicator_before_m": 30.0},
            r"^scenario\.turn_indicator_before_m needs scenario\.turn_direction "
            "left or right",
        ),
        (
            {"turn_direction": "straight", "turn_indicator_before_m": 30.0},
            r"^scenario\.turn_indicator_before_m needs scenario\.turn_direction "
            "left or right",
        ),
        (
            {"turn_direction": "left", "turn_indicator_grace_seconds": 0.0},
            r"^scenario\.turn_indicator_grace_seconds must be finite and positive",
        ),
        (
            {"max_steering_reversals": 0},
            r"^scenario\.max_steering_reversals must be at least 1, not 0",
        ),
        (
            {"max_turn_indicator_changes": 0},
            r"^scenario\.max_turn_indicator_changes must be at least 1, not 0",
        ),
        (
            {
                "turn_direction": "left",
                "turn_indicator_before_m": 30.0,
                "max_turn_indicator_changes": 2,
            },
            r"^scenario\.max_turn_indicator_changes must be at least 3",
        ),
    ],
)
def test_a_check_that_cannot_hold_is_refused(
    config: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        IntersectionPassingConfig(**config)


# --- The route steers the ego, not a turn (#4617) ---


@pytest.mark.parametrize("direction", ["left", "right", "straight", None])
def test_no_turn_action_steers_the_ego(
    monkeypatch: pytest.MonkeyPatch, direction: Optional[str]
) -> None:
    """A TurnAction picks a junction lanelet for itself: on a junction with
    sibling forks of the same turn it may pick one the route does not assert."""
    from autoware_carla_scenario import TurnAction

    turn = _Turn(monkeypatch, turn_direction=direction)
    assert not any(
        isinstance(action, TurnAction) for action in turn.scenario.registered_actions()
    )


@pytest.mark.parametrize("direction", ["left", "right", "straight", None])
@pytest.mark.parametrize(
    ("route", "via", "goal"),
    [
        ((411, 207), [411], 207),
        # A sibling fork of the same junction: its own lanelet, not 411.
        ((412, 207), [412], 207),
        # A route that lists the approach and the spawn lanelet: read from the
        # lanelet after the spawn's.
        ((1, 411, 207), [411], 207),
        ((203, 1, 411, 207), [411], 207),
        # A longer route: every lanelet but the goal is a waypoint.
        ((411, 207, 208), [411, 207], 208),
    ],
)
def test_the_ego_is_routed_along_the_expected_lanelets(
    monkeypatch: pytest.MonkeyPatch,
    direction: Optional[str],
    route: tuple[int, ...],
    via: list[int],
    goal: int,
) -> None:
    turn = _Turn(monkeypatch, route=route, turn_direction=direction)
    scenario = turn.scenario
    assert [p.lanelet_id for p in scenario.waypoint_poses] == via
    assert scenario.goal_pose == Lanelet2Pose(lanelet_id=goal, s=0.0)


def test_the_ego_s_routing_action_carries_the_route(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """What the ego is handed -- an Autoware one plans it, one the
    TrafficManager drives follows it as its path -- goes through the junction
    lanelet the route asserts."""
    from autoware_carla_scenario import RoutingAction

    turn = _Turn(monkeypatch, route=(411, 207), turn_direction="left")
    turn.scenario.register_route_to_goal()
    (routing,) = [
        a for a in turn.scenario._init_actions if isinstance(a, RoutingAction)
    ]
    assert routing.goal == Lanelet2Pose(lanelet_id=207, s=0.0)
    assert [p.lanelet_id for p in routing.waypoints] == [411]


@pytest.mark.parametrize(
    "name", ["left_turn", "right_turn", "right_turn_sweep", "straight", "straight_3npc"]
)
def test_the_route_check_plans_the_shipped_route(name: str) -> None:
    """``scenario-odd route`` checks the route the run drives: the shipped
    config's junction lanelet is its waypoint, the lane out of it its goal."""
    from pathlib import Path

    import yaml
    from omegaconf import OmegaConf

    from autoware_carla_scenario.examples.run import build_planned_route

    path = (
        Path(module.__file__).parent
        / "conf"
        / "scenario"
        / "intersection_passing"
        / f"{name}.yaml"
    )
    shipped = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg = OmegaConf.create({"ego": shipped["ego"], "scenario": shipped["scenario"]})
    planned = build_planned_route(cfg)
    *via, goal = shipped["scenario"]["expected_route_lanelet_ids"]
    assert [p.lanelet_id for p in planned.via] == via
    assert planned.goal == Lanelet2Pose(lanelet_id=goal, s=0.0)


# --- The configured turn is the route's (#4617) ---


@pytest.mark.parametrize("direction", ["left", "right", "straight"])
def test_a_turn_the_route_s_junction_lanelet_is_tagged_with_is_accepted(
    monkeypatch: pytest.MonkeyPatch, direction: str
) -> None:
    turn = _Turn(
        monkeypatch,
        route=(1, 502, 193),
        tags={502: direction},
        turn_direction=direction,
    )
    assert [p.lanelet_id for p in turn.scenario.waypoint_poses] == [502]


@pytest.mark.parametrize(
    ("direction", "tag"),
    [
        ("left", "right"),
        ("right", "left"),
        ("straight", "left"),
        ("left", "straight"),
    ],
)
def test_a_turn_the_route_does_not_take_is_refused(
    monkeypatch: pytest.MonkeyPatch, direction: str, tag: str
) -> None:
    with pytest.raises(
        ValueError,
        match=rf"^scenario\.turn_direction is '{direction}', but the first "
        rf"junction of scenario\.expected_route_lanelet_ids \[502, 193\] -- "
        rf"lanelets 502 \('{tag}'\) -- makes the movement '{tag}'\. .* Set "
        rf"scenario\.turn_direction to '{tag}', or route",
    ):
        _Turn(
            monkeypatch,
            route=(502, 193),
            tags={502: tag},
            turn_direction=direction,
        )


def test_the_first_junction_lanelet_of_the_route_is_the_one_compared(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The junction the indicator checks measure from: a later junction of a
    longer route turns its own way."""
    turn = _Turn(
        monkeypatch,
        route=(502, 193, 411, 207),
        tags={502: "right", 411: "left"},
        turn_direction="right",
    )
    assert turn.scenario.goal_pose == Lanelet2Pose(lanelet_id=207, s=0.0)
    with pytest.raises(ValueError, match=r"lanelets 502 \('right'\) -- makes"):
        _Turn(
            monkeypatch,
            route=(502, 193, 411, 207),
            tags={502: "right", 411: "left"},
            turn_direction="left",
        )


@pytest.mark.parametrize("tag", ["left", "right", "straight"])
def test_no_turn_direction_names_no_movement_to_check(
    monkeypatch: pytest.MonkeyPatch, tag: str
) -> None:
    turn = _Turn(monkeypatch, route=(502, 193), tags={502: tag})
    assert turn.scenario.goal_pose == Lanelet2Pose(lanelet_id=193, s=0.0)


@pytest.mark.parametrize("direction", ["left", "right", "straight"])
def test_a_route_with_no_junction_lanelet_is_not_checked(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    direction: str,
) -> None:
    with caplog.at_level("INFO", logger=module.__name__):
        _Turn(monkeypatch, route=(462, 266), tags={}, turn_direction=direction)
    assert "has no junction lanelet" in caplog.text


@pytest.fixture
def fixture_map() -> Any:
    """The Nishi-Shinjuku fixture map in the MapManager (conftest restores it)."""
    from pathlib import Path

    from autoware_carla_scenario.coordinate import MapManager

    data = Path(__file__).resolve().parents[3] / "data"
    MapManager.reset()
    manager = MapManager.get_instance()
    manager.initialize(data / "nishishinjuku_carla.xodr", data / "nishishinjuku.osm")
    return manager


def test_the_map_s_tag_is_read_and_none_off_a_junction(fixture_map: Any) -> None:
    assert module._junction_turn(411) == "left"
    assert module._junction_turn(502) == "right"
    assert module._junction_turn(460) == "straight"
    # The lane out of the junction: no tag.
    assert module._junction_turn(207) is None


@pytest.mark.parametrize(
    "name", ["left_turn", "right_turn", "right_turn_sweep", "straight", "straight_3npc"]
)
def test_each_shipped_config_s_turn_is_its_route_s(fixture_map: Any, name: str) -> None:
    from pathlib import Path

    import yaml

    path = (
        Path(module.__file__).parent
        / "conf"
        / "scenario"
        / "intersection_passing"
        / f"{name}.yaml"
    )
    scenario = yaml.safe_load(path.read_text(encoding="utf-8"))["scenario"]
    module.check_turn_matches_route(
        scenario["turn_direction"],
        scenario["expected_route_lanelet_ids"],
        module._junction_turn,
        module._run_movement,
    )


# --- A junction drawn as a chain of tagged lanelets ---


def test_a_straight_lanelet_into_a_turn_is_that_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A short straight lanelet into the one that turns is one junction, and
    its movement is the turn."""
    turn = _Turn(
        monkeypatch,
        route=(1, 600, 502, 193),
        tags={600: "straight", 502: "right"},
        turn_direction="right",
    )
    assert [p.lanelet_id for p in turn.scenario.waypoint_poses] == [600, 502]


@pytest.mark.parametrize("direction", ["straight", "left"])
def test_a_direction_the_run_does_not_make_is_refused_naming_its_movement(
    monkeypatch: pytest.MonkeyPatch, direction: str
) -> None:
    """A straight lanelet into a right one is a right turn: ``straight`` would
    switch every indicator check off."""
    with pytest.raises(
        ValueError,
        match=r"lanelets 600 \('straight'\), 502 \('right'\) -- makes the "
        r"movement 'right'\. .* Set scenario\.turn_direction to 'right', or route",
    ):
        _Turn(
            monkeypatch,
            route=(600, 502, 193),
            tags={600: "straight", 502: "right"},
            turn_direction=direction,
        )


def test_an_all_straight_run_is_straight(monkeypatch: pytest.MonkeyPatch) -> None:
    turn = _Turn(
        monkeypatch,
        route=(600, 460, 265),
        tags={600: "straight", 460: "straight"},
        turn_direction="straight",
    )
    assert [p.lanelet_id for p in turn.scenario.waypoint_poses] == [600, 460]


@pytest.mark.parametrize("direction", ["left", "right", "straight"])
def test_a_run_that_turns_both_ways_is_refused(
    monkeypatch: pytest.MonkeyPatch, direction: str
) -> None:
    with pytest.raises(
        ValueError,
        match=r"lanelets 600 \('left'\), 502 \('right'\) -- turns both ways "
        r"\(movement 'mixed'\)",
    ):
        _Turn(
            monkeypatch,
            route=(600, 502, 193),
            tags={600: "left", 502: "right"},
            turn_direction=direction,
        )


def test_no_turn_direction_is_not_refused_on_a_mixed_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _Turn(monkeypatch, route=(600, 502, 193), tags={600: "left", 502: "right"})


#: The fixture map's junctions drawn as a chain of tagged lanelets -- a
#: ``straight`` lanelet and one that turns -- then the lanelet after, and the
#: movement the chain makes.  That third lanelet is tagged with the turn too
#: and is part of the chain.
_CHAINS = [
    ((3002028, 3002147, 3002088), "left"),
    ((3002029, 3002148, 3002087), "right"),
    ((3002030, 3002149, 3002086), "right"),
]


@pytest.mark.parametrize(("route", "turn"), _CHAINS, ids=[str(r) for r, _ in _CHAINS])
def test_the_fixture_map_s_chained_turns_are_accepted(
    fixture_map: Any, route: tuple[int, ...], turn: str
) -> None:
    tags = [module._junction_turn(i) for i in route[:2]]
    assert sorted(t for t in tags if t is not None) == sorted([turn, "straight"])
    module.check_turn_matches_route(
        turn, list(route), module._junction_turn, module._run_movement
    )


@pytest.mark.parametrize(("route", "turn"), _CHAINS, ids=[str(r) for r, _ in _CHAINS])
@pytest.mark.parametrize("wrong", ["straight", "opposite"])
def test_the_fixture_map_s_chained_turns_refuse_straight_and_the_other_side(
    fixture_map: Any, route: tuple[int, ...], turn: str, wrong: str
) -> None:
    other = (
        "straight" if wrong == "straight" else ("right" if turn == "left" else "left")
    )
    with pytest.raises(
        ValueError,
        match=rf"lanelets {route[0]} \('(straight|{turn})'\), .* makes the movement "
        rf"'{turn}'\. .* Set scenario\.turn_direction to '{turn}'",
    ):
        module.check_turn_matches_route(
            other, list(route), module._junction_turn, module._run_movement
        )


def test_a_turn_pocket_before_the_junction_is_not_its_movement(
    fixture_map: Any,
) -> None:
    """554, tagged ``left`` for the blinker, is a turn pocket beside an
    untagged lane, before the junction (#3083): the route's first junction is
    the ``straight`` 3001220 after it, where the indicator checks measure
    from, and its movement is that lanelet's."""
    route = [584, 554, 3001220, 579]
    assert module._junction_turn(554) is None
    assert module._junction_turn(3001220) == "straight"
    module.check_turn_matches_route(
        "straight", route, module._junction_turn, module._run_movement
    )
    with pytest.raises(ValueError, match=r"lanelets 3001220 \('straight'\) -- makes"):
        module.check_turn_matches_route(
            "left", route, module._junction_turn, module._run_movement
        )
    # The flare 3002122 and the pocket 3002118 after it are before the
    # junction too: the run is the junction lanelet 425.
    flared = [3002113, 3002122, 3002118, 425, 46]
    assert [module._junction_turn(i) for i in flared] == [
        None,
        None,
        None,
        "right",
        None,
    ]
    module.check_turn_matches_route(
        "right", flared, module._junction_turn, module._run_movement
    )
