"""Metrics (:mod:`autoware_carla_scenario.metrics`) and the condition on them.

AlpaSim's per-timestep metrics, read off a stand-in world: a straight road
along +x with driving lanes side by side, and boxes on it.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import pytest
import typesafe_carla.carla as carla

from autoware_carla_scenario import BaseScenario, EgoConfig
from autoware_carla_scenario.actions.base import BaseAction
from autoware_carla_scenario.authoring.registry import (
    METRIC_OPTIONS,
    get_condition_spec,
)
from autoware_carla_scenario.conditions import (
    AndCondition,
    ComparisonRule,
    MetricCondition,
    NotCondition,
    OrCondition,
    PersistentCondition,
    ScenarioResult,
    StickyCondition,
)
from autoware_carla_scenario.metric_batch import FrameRecorder, evaluate_metrics
from autoware_carla_scenario.constants import EGO_ROLE_NAME
from autoware_carla_scenario.entity._spawn import SpawnPointIndex
from autoware_carla_scenario import metrics
from autoware_carla_scenario.metrics import (
    COLLISION_ANY,
    COLLISION_AT_FAULT,
    COLLISION_FRONT,
    COLLISION_LATERAL,
    COLLISION_REAR,
    BUILT_IN_METRICS,
    IMPORTANCE_SAMPLING_WEIGHT,
    LATERAL_REVERSALS,
    LATERAL_WOBBLE_M,
    MIN_DISTANCE_TO_LANE_BOUNDARY_M,
    MIN_DISTANCE_TO_OBSTACLE_M,
    OFFROAD,
    OFFROAD_OR_COLLISION,
    OFFROAD_OR_COLLISION_AT_FAULT,
    STEERING_REVERSALS,
    TURN_INDICATOR_CHANGES,
    WRONG_LANE,
    is_metric,
    read_metric,
    reset_ego_motion,
    reset_ego_progress,
    track_ego_motion,
    track_ego_progress,
)
from autoware_carla_scenario.measures import BUILT_IN_MEASURES
from autoware_carla_scenario.odd import load_odd_binding, scenario_measure
from autoware_carla_scenario.utils.polygon import point_in_box

from ._fake_world import ActorsById

#: A car's half-extents: 4.6 m by 2 m.
_CAR = (2.3, 1.0)
_LANE_WIDTH = 3.5


def _v(x: float = 0.0, y: float = 0.0, z: float = 0.0) -> SimpleNamespace:
    return SimpleNamespace(x=x, y=y, z=z)


class _Box:
    def __init__(self, extent: tuple[float, float]) -> None:
        self.extent = _v(extent[0], extent[1], 0.8)
        self.location = _v(0.0, 0.0, 0.8)
        self.rotation = SimpleNamespace(yaw=0.0)


class _Actor:
    def __init__(
        self,
        actor_id: int,
        type_id: str,
        at: tuple[float, float],
        yaw: float = 0.0,
        extent: tuple[float, float] = _CAR,
        role: str = "",
    ) -> None:
        self.id = actor_id
        self.is_alive = True
        self.type_id = type_id
        self.attributes = {"role_name": role}
        self.bounding_box = _Box(extent)
        self._at = _v(at[0], at[1])
        self._yaw = yaw
        self.velocity = _v()
        self.steer = 0.0
        self.lights = 0

    def get_velocity(self) -> Any:
        return self.velocity

    def get_control(self) -> Any:
        return SimpleNamespace(steer=self.steer)

    def get_light_state(self) -> int:
        return self.lights

    def get_transform(self) -> Any:
        return SimpleNamespace(
            location=self._at,
            rotation=SimpleNamespace(roll=0.0, pitch=0.0, yaw=self._yaw),
        )


class _Lane:
    """A straight driving lane along x, centred on *y*, heading *yaw*."""

    def __init__(
        self, lane_id: int, y: float, yaw: float, junction: bool = False
    ) -> None:
        self.lane_id = lane_id
        self.y = y
        self.yaw = yaw
        self.junction = junction


class _Waypoint:
    def __init__(self, road: "_Road", lane: _Lane, x: float) -> None:
        self._road = road
        self._lane = lane
        self._x = x
        self.lane_id = lane.lane_id
        self.lane_width = _LANE_WIDTH
        self.lane_type = int(carla.LaneType.Driving)
        self.is_junction = lane.junction
        self.transform = SimpleNamespace(
            location=_v(x, lane.y), rotation=SimpleNamespace(yaw=lane.yaw)
        )

    def _beside(self, towards_plus_y: bool) -> Optional["_Waypoint"]:
        step = _LANE_WIDTH if towards_plus_y else -_LANE_WIDTH
        for lane in self._road.lanes:
            if abs(lane.y - (self._lane.y + step)) < 1e-6:
                return _Waypoint(self._road, lane, self._x)
        return None

    # CARLA's frame is left-handed: heading +x, right is +y.
    def get_right_lane(self) -> Optional["_Waypoint"]:
        return self._beside(self._lane.yaw == 0.0)

    def get_left_lane(self) -> Optional["_Waypoint"]:
        return self._beside(self._lane.yaw != 0.0)


class _Road:
    def __init__(self, lanes: list[_Lane]) -> None:
        self.lanes = lanes

    def get_waypoint(
        self, location: Any, project_to_road: bool = True, lane_type: int = 2
    ) -> Optional[_Waypoint]:
        for lane in self.lanes:
            if abs(location.y - lane.y) <= _LANE_WIDTH / 2:
                return _Waypoint(self, lane, location.x)
        if project_to_road and self.lanes:
            nearest = min(self.lanes, key=lambda lane: abs(location.y - lane.y))
            return _Waypoint(self, nearest, location.x)
        return None

    def generate_waypoints(self, distance: float) -> list[_Waypoint]:
        """Every lane's waypoints from x = -50 to 50, *distance* apart."""
        steps = int(100.0 / distance)
        return [
            _Waypoint(self, lane, -50.0 + i * distance)
            for lane in self.lanes
            for i in range(steps + 1)
        ]


#: Two lanes heading +x, at y = 0 (the ego's) and y = 3.5 (to its right), and
#: one heading -x to its left, at y = -3.5.
_TWO_WAY = _Road([_Lane(-1, 0.0, 0.0), _Lane(-2, 3.5, 0.0), _Lane(1, -3.5, 180.0)])
#: One lane heading +x, at y = 0.
_ONE_LANE = _Road([_Lane(-1, 0.0, 0.0)])

_FRAMES = iter(range(1, 1_000_000))


class _World(ActorsById):
    def __init__(self, actors: list[_Actor], road: Optional[_Road]) -> None:
        self._actors = actors
        self._road = road
        self.frame = next(_FRAMES)

    def get_snapshot(self) -> Any:
        return SimpleNamespace(frame=self.frame)

    def get_actors(self) -> list[_Actor]:
        return self._actors

    def get_map(self) -> _Road:
        if self._road is None:
            raise RuntimeError("no map")
        return self._road


def _world(
    *others: _Actor,
    at: tuple[float, float] = (0.0, 0.0),
    yaw: float = 0.0,
    road: Optional[_Road] = _TWO_WAY,
) -> _World:
    ego = _Actor(1, "vehicle.ego", at, yaw=yaw, role=str(EGO_ROLE_NAME))
    return _World([ego, *others], road)


def _car(actor_id: int, at: tuple[float, float], yaw: float = 0.0) -> _Actor:
    return _Actor(actor_id, "vehicle.npc", at, yaw=yaw)


def _read(key: str, world: _World) -> Optional[float]:
    return read_metric(key, world)  # type: ignore[arg-type]


def _collisions(world: _World) -> dict[str, Optional[float]]:
    return {
        key: _read(key, world)
        for key in (
            COLLISION_ANY,
            COLLISION_FRONT,
            COLLISION_REAR,
            COLLISION_LATERAL,
            COLLISION_AT_FAULT,
        )
    }


# ---------------------------------------------------------------------------
# Built in, under AlpaSim's names
# ---------------------------------------------------------------------------


def test_the_metrics_are_alpasim_s() -> None:
    assert set(BUILT_IN_METRICS) == {
        "collision_any",
        "collision_front",
        "collision_rear",
        "collision_lateral",
        "collision_at_fault",
        "offroad",
        "offroad_or_collision",
        "offroad_or_collision_at_fault",
        "wrong_lane",
        "min_distance_to_obstacle_m",
        "min_distance_to_lane_boundary_m",
        # Not AlpaSim's: NADE's weight, its last value the run's (#397).
        "importance_sampling_weight",
        # Not AlpaSim's: the ego's weaving, of the run so far.
        "lateral_reversals",
        "lateral_wobble_m",
        "steering_reversals",
        "turn_indicator_changes",
        # Not AlpaSim's: Euro NCAP's impact scores, of the first impact
        # (test_impact.py).
        "impact_speed_kmh",
        "relative_impact_speed_kmh",
        "speed_reduction_kmh",
        "impact_location_pct",
        "impact_face",
        # Not AlpaSim's: the ego's stack's localization estimate against the
        # ground truth (test_ego_localization.py).
        *metrics.LOCALIZATION_METRICS,
        # AlpaSim's ground-truth metrics, against the route a condition gives
        # (test_reference_route.py).
        *metrics.ROUTE_METRICS,
        # Not AlpaSim's: CriMe's and CommonRoad-Reach's, by the worker.
        *metrics.COMMONROAD_METRICS,
    }
    weight = BUILT_IN_METRICS["importance_sampling_weight"]
    assert (weight.unit, weight.aggregation) == ("ratio", "last")
    wobble = BUILT_IN_METRICS["lateral_wobble_m"]
    assert (wobble.unit, wobble.aggregation) == ("m", "max")
    for key in ("lateral_reversals", "steering_reversals", "turn_indicator_changes"):
        assert (BUILT_IN_METRICS[key].unit, BUILT_IN_METRICS[key].aggregation) == (
            "count",
            "last",
        )
    for key, metric in BUILT_IN_METRICS.items():
        assert metric.key == key
        if key in metrics.COMMONROAD_METRICS:
            continue  # test_commonroad_metrics.py
        if key.startswith("impact_") or key.endswith("_impact_speed_kmh"):
            continue  # test_impact.py
        if key == "speed_reduction_kmh":
            continue
        if key in metrics.LOCALIZATION_METRICS:
            continue  # test_ego_localization.py
        if key in metrics.ROUTE_METRICS:
            continue  # test_reference_route.py
        if metric.unit not in ("ratio", "count") and metric is not wobble:
            assert metric.aggregation == ("min" if metric.unit == "m" else "max")
    assert read_metric("no_such_metric", _world()) is None  # type: ignore[arg-type]


def test_the_importance_sampling_weight_is_the_one_the_runner_publishes() -> None:
    from autoware_carla_scenario.metrics import set_importance_sampling_weight

    assert read_metric("importance_sampling_weight", _world()) is None  # no run
    set_importance_sampling_weight(0.125)
    try:
        assert read_metric("importance_sampling_weight", _world()) == 0.125  # type: ignore[arg-type]
    finally:
        set_importance_sampling_weight(None)


def test_the_importance_sampling_weight_reads_without_an_ego() -> None:
    # Unlike every metric of the ego, which reads nothing in a frame without
    # one (the metrics module's docstring, docs/metrics.md; #2287).
    from autoware_carla_scenario.metric_frames import Frame

    frames = [Frame(1, 0.05, 0.25, ()), Frame(2, 0.10, 0.5, ())]
    series = evaluate_metrics(
        frames, _TWO_WAY, [IMPORTANCE_SAMPLING_WEIGHT, MIN_DISTANCE_TO_OBSTACLE_M]
    )
    assert series[IMPORTANCE_SAMPLING_WEIGHT].values == [0.25, 0.5]
    assert series[MIN_DISTANCE_TO_OBSTACLE_M].values == [None, None]


def test_a_metric_is_not_a_measure() -> None:
    assert not set(BUILT_IN_METRICS) & set(BUILT_IN_MEASURES)
    assert is_metric(OFFROAD)
    assert not is_metric("vehicle_ahead_gap_m")


def test_an_odd_cannot_map_onto_a_metric() -> None:
    with pytest.raises(ValueError, match="is a metric"):
        scenario_measure(COLLISION_AT_FAULT)


def test_a_binding_file_cannot_map_onto_a_metric(tmp_path: Path) -> None:
    (tmp_path / "taxonomy.yml").write_text(
        "TAXONOMY:\n  dynamic:\n    clearance: float length\n"
    )
    binding = tmp_path / "quality.yaml"
    binding.write_text(
        "openodd: [taxonomy.yml]\n"
        "probes:\n"
        "  clearance: {measure: min_distance_to_obstacle_m}\n"
    )

    with pytest.raises(ValueError, match="is a metric"):
        load_odd_binding(binding)


class _Scenario(BaseScenario):
    def setup(self) -> None:
        pass

    def is_done(self) -> bool:
        return True


def test_a_scenario_cannot_register_a_metric_as_a_measure() -> None:
    scenario = _Scenario(
        EgoConfig(vehicle_type="vehicle.x", spawn_location=SpawnPointIndex(0))
    )

    with pytest.raises(ValueError, match="metric"):
        scenario.register_measure(OFFROAD, lambda world: 0.0)


def test_nothing_is_read_without_an_ego() -> None:
    world = _World([_car(2, (10.0, 0.0))], _TWO_WAY)

    for key in BUILT_IN_METRICS:
        assert _read(key, world) is None


def test_the_map_metrics_are_not_read_without_a_map() -> None:
    world = _world(road=None)

    assert _read(OFFROAD, world) is None
    assert _read(WRONG_LANE, world) is None
    assert _read(MIN_DISTANCE_TO_LANE_BOUNDARY_M, world) is None
    assert _read(OFFROAD_OR_COLLISION, world) is None
    # The collisions need no map.
    assert _read(COLLISION_ANY, world) == 0.0


# ---------------------------------------------------------------------------
# Collisions
# ---------------------------------------------------------------------------


def test_no_collision_when_apart() -> None:
    assert set(_collisions(_world(_car(2, (10.0, 0.0)))).values()) == {0.0}


def test_running_into_a_vehicle_ahead_is_a_front_collision_at_fault() -> None:
    found = _collisions(_world(_car(2, (4.5, 0.0))))

    assert found == {
        COLLISION_ANY: 1.0,
        COLLISION_FRONT: 1.0,
        COLLISION_REAR: 0.0,
        COLLISION_LATERAL: 0.0,
        COLLISION_AT_FAULT: 1.0,
    }


def test_being_run_into_from_behind_is_not_at_fault() -> None:
    found = _collisions(_world(_car(2, (-4.5, 0.0))))

    assert found[COLLISION_REAR] == 1.0
    assert found[COLLISION_FRONT] == 0.0
    assert found[COLLISION_ANY] == 1.0
    assert found[COLLISION_AT_FAULT] == 0.0


def test_a_side_swipe_is_lateral() -> None:
    # Shorter than the ego, alongside: it meets neither the front nor the rear.
    alongside = _Actor(2, "vehicle.npc", (0.0, 1.9), extent=(1.5, 1.0))
    found = _collisions(_world(alongside))

    assert found[COLLISION_LATERAL] == 1.0
    assert found[COLLISION_FRONT] == 0.0
    assert found[COLLISION_REAR] == 0.0
    assert found[COLLISION_AT_FAULT] == 1.0


def test_a_pedestrian_counts() -> None:
    walker = _Actor(2, "walker.pedestrian.1", (2.5, 0.0), extent=(0.3, 0.3))

    assert _read(COLLISION_FRONT, _world(walker)) == 1.0


def test_a_road_user_wholly_inside_the_ego_s_box_collides() -> None:
    # A pedestrian well within the ego's footprint: no edge of either box
    # crosses the other's, so only the one-inside-the-other check finds it.
    walker = _Actor(2, "walker.pedestrian.1", (0.5, 0.2), extent=(0.3, 0.3))
    world = _world(walker)

    found = _collisions(world)
    assert found[COLLISION_LATERAL] == 1.0
    assert found[COLLISION_FRONT] == 0.0
    assert found[COLLISION_REAR] == 0.0
    assert found[COLLISION_ANY] == 1.0
    assert _read(MIN_DISTANCE_TO_OBSTACLE_M, world) == 0.0


def test_a_turned_box_is_turned() -> None:
    # Unturned, it would reach back to x = 1.1 and meet the ego; turned
    # across the lane it is 2 m long, from x = 2.4.
    ahead = _car(2, (3.4, 0.0), yaw=90.0)

    assert _read(COLLISION_ANY, _world(ahead)) == 0.0
    assert _read(MIN_DISTANCE_TO_OBSTACLE_M, _world(ahead)) == pytest.approx(0.1)


def test_a_road_user_parked_under_the_map_is_out_of_the_scene() -> None:
    """Hidden road users are parked 500 m under the map, the ego may drive
    right over one (#844): no collision, and no obstacle."""
    parked = _car(2, (3.0, 0.0))
    parked._at.z = -500.0
    walker = _Actor(3, "walker.pedestrian.0001", (0.0, 1.0), extent=(0.3, 0.3))
    walker._at.z = -499.0

    assert set(_collisions(_world(parked, walker)).values()) == {0.0}
    assert _read(MIN_DISTANCE_TO_OBSTACLE_M, _world(parked, walker)) is None
    # Above the line it is a road user again: 50 m below the ego, on another
    # level of road (#1580), its box 48.4 m under the ego's.
    parked._at.z = -50.0
    assert _read(COLLISION_ANY, _world(parked)) == 0.0
    assert _read(MIN_DISTANCE_TO_OBSTACLE_M, _world(parked)) == pytest.approx(48.4)


def test_props_are_not_road_users() -> None:
    prop = _Actor(2, "static.prop.barrel", (1.0, 0.0))

    assert _read(COLLISION_ANY, _world(prop)) == 0.0
    assert _read(MIN_DISTANCE_TO_OBSTACLE_M, _world(prop)) is None


_NON_FINITE_PLACES = [
    (math.nan, 0.0),
    (0.0, math.nan),
    (math.inf, 0.0),
    (0.0, -math.inf),
]


@pytest.mark.parametrize("at", _NON_FINITE_PLACES)
def test_a_road_user_that_cannot_be_placed_is_out_of_the_scene(
    at: tuple[float, float],
) -> None:
    """A road user whose x or y is NaN or infinite is nowhere: no phantom
    collision, and no distance (#3653)."""
    world = _world(_car(2, (30.0, 0.0)), _car(3, at))

    assert set(_collisions(world).values()) == {0.0}
    assert _read(OFFROAD_OR_COLLISION_AT_FAULT, world) == 0.0
    assert _read(MIN_DISTANCE_TO_OBSTACLE_M, world) == pytest.approx(25.4)
    assert _read(MIN_DISTANCE_TO_OBSTACLE_M, _world(_car(3, at))) is None


@pytest.mark.parametrize("last", [False, True])
def test_a_road_user_that_cannot_be_placed_leaves_the_nearest_as_it_is(
    last: bool,
) -> None:
    """Whichever order the road users come in, the nearest is the one 1 m
    away (#3653)."""
    lost = _car(4, (math.nan, 0.0))
    others = [_car(2, (30.0, 0.0)), _car(3, (5.6, 0.0))]
    others.insert(2 if last else 1, lost)

    assert _read(MIN_DISTANCE_TO_OBSTACLE_M, _world(*others)) == pytest.approx(1.0)


def test_a_replayed_road_user_that_cannot_be_placed_is_out_of_the_scene() -> None:
    """The issue's case, through :func:`evaluate_metrics` (#3653)."""
    from autoware_carla_scenario.metric_batch import ActorFrame, Frame

    def car(actor_id: int, role: str, x: float) -> ActorFrame:
        return ActorFrame(
            id=actor_id,
            type_id="vehicle.test",
            role=role,
            base_type="car",
            x=x,
            y=0.0,
            z=0.0,
            roll=0.0,
            pitch=0.0,
            yaw=0.0,
            vx=0.0,
            vy=0.0,
            vz=0.0,
            extent=(2.3, 1.0, 0.8),
            centre=(0.0, 0.0, 0.8),
        )

    frames = [
        Frame(
            frame=k,
            t=0.05 * k,
            weight=None,
            actors=(car(1, "Ego", 0.0), car(2, "npc", 30.0), car(3, "npc", math.nan)),
        )
        for k in range(2)
    ]
    series = evaluate_metrics(
        frames,
        None,
        [COLLISION_ANY, COLLISION_AT_FAULT, MIN_DISTANCE_TO_OBSTACLE_M],
    )

    assert series[COLLISION_ANY].values == [0.0, 0.0]
    assert series[COLLISION_AT_FAULT].values == [0.0, 0.0]
    assert series[MIN_DISTANCE_TO_OBSTACLE_M].values == pytest.approx([25.4] * 2)


def test_a_road_user_that_cannot_be_placed_is_warned_about_once(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(metrics, "_warned_unplaceable", set())
    with caplog.at_level(logging.DEBUG, logger=metrics.__name__):
        for _ in range(3):
            _read(COLLISION_ANY, _world(_car(4, (math.nan, 0.0))))
        _read(COLLISION_ANY, _world(_car(6, (0.0, math.inf))))
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 2
    assert "road user 4 " in warnings[0] and "road user 6 " in warnings[1]


def test_the_unplaceable_warnings_stay_bounded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    warned: set[int] = set()
    monkeypatch.setattr(metrics, "_warned_unplaceable", warned)
    for actor_id in range(metrics._WARNED_UNPLACEABLE_MAX + 10):
        metrics._log_unplaceable(actor_id)
    assert len(warned) <= metrics._WARNED_UNPLACEABLE_MAX


@pytest.mark.parametrize("last", [False, True])
def test_a_placed_road_user_whose_box_cannot_be_read_reads_as_touching(
    last: bool,
) -> None:
    """Placed, but turned NaN degrees: its box cannot be read, so it reads as
    touching the ego -- a loud failure, not a silent pass -- whichever order
    the road users come in."""
    turned = _car(3, (0.5, 0.0), yaw=math.nan)
    others = [_car(2, (30.0, 0.0))]
    others.insert(1 if last else 0, turned)
    world = _world(*others)

    assert _read(COLLISION_ANY, world) == 1.0
    assert _read(COLLISION_AT_FAULT, world) == 1.0
    assert _read(MIN_DISTANCE_TO_OBSTACLE_M, world) == 0.0


@pytest.mark.parametrize(
    ("at", "yaw"),
    [((math.nan, 0.0), 0.0), ((0.0, math.inf), 0.0), ((0.0, 0.0), math.nan)],
)
def test_an_ego_that_cannot_be_read_reads_as_touching(
    at: tuple[float, float], yaw: float
) -> None:
    """An ego whose position or heading is not finite fails loudly too: it
    reads as touching every road user, however far."""
    world = _world(_car(2, (30.0, 0.0)), at=at, yaw=yaw)

    assert _read(COLLISION_ANY, world) == 1.0
    assert _read(MIN_DISTANCE_TO_OBSTACLE_M, world) == 0.0


# ---------------------------------------------------------------------------
# Levels of road: a bridge over the ego, an underpass beneath it (#1580)
# ---------------------------------------------------------------------------


def _raised(actor: _Actor, z: float) -> _Actor:
    actor._at.z = z  # noqa: SLF001
    return actor


def test_a_road_user_on_a_bridge_over_the_ego_is_no_collision() -> None:
    """The issue's case, replayed from recorded frames: a car right over the
    ego, 8 m up.  Their boxes, 1.6 m tall, are 6.4 m apart in height."""
    from autoware_carla_scenario.metric_batch import ActorFrame, Frame

    def car(actor_id: int, role: str, z: float) -> ActorFrame:
        return ActorFrame(
            id=actor_id,
            type_id="vehicle.test",
            role=role,
            base_type="car",
            x=0.0,
            y=0.0,
            z=z,
            roll=0.0,
            pitch=0.0,
            yaw=0.0,
            vx=10.0,
            vy=0.0,
            vz=0.0,
            extent=(2.4, 1.0, 0.8),
            centre=(0.0, 0.0, 0.8),
        )

    frames = [
        Frame(
            frame=k,
            t=0.05 * k,
            weight=None,
            actors=(car(1, "Ego", 0.0), car(2, "npc", 8.0)),
        )
        for k in range(3)
    ]
    series = evaluate_metrics(
        frames,
        SimpleNamespace(),
        [COLLISION_ANY, COLLISION_AT_FAULT, MIN_DISTANCE_TO_OBSTACLE_M],
    )

    assert series[COLLISION_ANY].values == [0.0, 0.0, 0.0]
    assert series[COLLISION_AT_FAULT].values == [0.0, 0.0, 0.0]
    assert series[MIN_DISTANCE_TO_OBSTACLE_M].values == pytest.approx([6.4] * 3)


@pytest.mark.parametrize("z", [8.0, -8.0])
def test_another_level_is_as_far_as_the_height_between(z: float) -> None:
    # Overlapping the ego on the ground, over it or under it.
    world = _world(_raised(_car(2, (3.0, 0.0)), z))

    assert set(_collisions(world).values()) == {0.0}
    assert _read(OFFROAD_OR_COLLISION, world) == 0.0
    assert _read(MIN_DISTANCE_TO_OBSTACLE_M, world) == pytest.approx(6.4)


def test_the_height_between_adds_to_the_distance_on_the_ground() -> None:
    # 3 m apart on the ground, 4 m in height: 5 m.
    world = _world(_raised(_car(2, (4.6 + 3.0, 0.0)), 1.6 + 4.0))

    assert _read(MIN_DISTANCE_TO_OBSTACLE_M, world) == pytest.approx(5.0)


@pytest.mark.parametrize("z", [0.3, -0.3, 1.6 + 0.9, -1.6 - 0.9])
def test_a_road_user_up_or_down_a_slope_still_collides(z: float) -> None:
    # Within a metre of the ego's box in height: on its level of road.
    world = _world(_raised(_car(2, (4.5, 0.0)), z))

    assert _read(COLLISION_FRONT, world) == 1.0
    assert _read(COLLISION_AT_FAULT, world) == 1.0
    assert _read(MIN_DISTANCE_TO_OBSTACLE_M, world) == 0.0


def test_just_beyond_the_margin_is_another_level() -> None:
    world = _world(_raised(_car(2, (4.5, 0.0)), 1.6 + 1.1))

    assert _read(COLLISION_ANY, world) == 0.0
    assert _read(MIN_DISTANCE_TO_OBSTACLE_M, world) == pytest.approx(1.1)


def test_the_nearest_on_another_level_may_be_beyond_one_on_the_ego_s() -> None:
    # Right over the ego, 6.4 m up; 3 m away beside it on its level.
    world = _world(_raised(_car(2, (0.0, 0.0)), 8.0), _car(3, (0.0, 5.0)))

    assert _read(MIN_DISTANCE_TO_OBSTACLE_M, world) == pytest.approx(3.0)
    assert _read(COLLISION_ANY, world) == 0.0


class _HeightRecordingRoad(_Road):
    """A road that notes the height every point is asked at."""

    def __init__(self, lanes: list[_Lane]) -> None:
        super().__init__(lanes)
        self.asked_z: list[float] = []

    def get_waypoint(
        self, location: Any, project_to_road: bool = True, lane_type: int = 2
    ) -> Optional[_Waypoint]:
        self.asked_z.append(location.z)
        return super().get_waypoint(location, project_to_road, lane_type)


@pytest.mark.parametrize("key", [OFFROAD, WRONG_LANE, MIN_DISTANCE_TO_LANE_BOUNDARY_M])
def test_the_lanes_are_asked_for_at_the_ego_s_height(key: str) -> None:
    road = _HeightRecordingRoad(_TWO_WAY.lanes)
    world = _world(road=road)
    _raised(world._actors[0], 7.5)  # noqa: SLF001

    assert _read(key, world) is not None
    assert road.asked_z and set(road.asked_z) == {7.5}


def test_the_drift_is_read_at_the_ego_s_height() -> None:
    road = _HeightRecordingRoad(_TWO_WAY.lanes)
    reset_ego_motion()
    world = _world(road=road)
    ego = _raised(world._actors[0], 7.5)  # noqa: SLF001
    ego.velocity = _v(10.0, 1.0)
    for i in range(3):
        world.frame = next(_FRAMES)
        track_ego_motion(world, i * 0.1)  # type: ignore[arg-type]

    assert road.asked_z and set(road.asked_z) == {7.5}
    assert metrics._MOTION[0].lateral == pytest.approx(0.2)  # noqa: SLF001
    reset_ego_motion()


# ---------------------------------------------------------------------------
# Obstacles
# ---------------------------------------------------------------------------


def test_the_distance_is_box_to_box_to_the_nearest() -> None:
    world = _world(_car(2, (20.0, 0.0)), _car(3, (0.0, 5.0)))

    # Side to side: 5 m between centres less two half widths.
    assert _read(MIN_DISTANCE_TO_OBSTACLE_M, world) == pytest.approx(3.0)


def test_the_distance_to_a_corner() -> None:
    world = _world(_car(2, (2.3 + 2.3 + 3.0, 1.0 + 1.0 + 4.0)))

    assert _read(MIN_DISTANCE_TO_OBSTACLE_M, world) == pytest.approx(5.0)


def test_touching_is_no_distance() -> None:
    assert _read(MIN_DISTANCE_TO_OBSTACLE_M, _world(_car(2, (4.6, 0.0)))) == 0.0


def test_alone_there_is_no_distance() -> None:
    assert _read(MIN_DISTANCE_TO_OBSTACLE_M, _world()) is None


# ---------------------------------------------------------------------------
# The road
# ---------------------------------------------------------------------------


def test_on_the_lanes_is_on_the_road() -> None:
    world = _world()

    assert _read(OFFROAD, world) == 0.0
    assert _read(OFFROAD_OR_COLLISION, world) == 0.0


def test_straddling_two_lanes_is_on_the_road() -> None:
    assert _read(OFFROAD, _world(at=(0.0, 1.75))) == 0.0


def test_a_corner_off_the_lanes_is_off_the_road() -> None:
    # The right lane's edge is at y = 5.25; the ego's right side at 4.5 + 1.
    world = _world(at=(0.0, 4.5))

    assert _read(OFFROAD, world) == 1.0
    assert _read(OFFROAD_OR_COLLISION, world) == 1.0
    assert _read(OFFROAD_OR_COLLISION_AT_FAULT, world) == 1.0
    assert _read(MIN_DISTANCE_TO_LANE_BOUNDARY_M, world) == 0.0


def test_a_rear_collision_is_not_an_incident_at_fault() -> None:
    world = _world(_car(2, (-4.5, 0.0)))

    assert _read(OFFROAD_OR_COLLISION, world) == 1.0
    assert _read(OFFROAD_OR_COLLISION_AT_FAULT, world) == 0.0


def test_along_the_lane_is_the_right_way() -> None:
    assert _read(WRONG_LANE, _world(yaw=10.0)) == 0.0


def test_against_the_lane_is_the_wrong_way() -> None:
    assert _read(WRONG_LANE, _world(yaw=180.0)) == 1.0
    assert _read(WRONG_LANE, _world(yaw=-150.0)) == 1.0
    # In the oncoming lane, heading +x.
    assert _read(WRONG_LANE, _world(at=(0.0, -3.5))) == 1.0
    assert _read(WRONG_LANE, _world(at=(0.0, -3.5), yaw=180.0)) == 0.0


def test_no_lane_no_way() -> None:
    assert _read(WRONG_LANE, _world(at=(0.0, 20.0))) is None


def test_the_lane_boundary_is_the_edge_of_the_driving_lanes() -> None:
    # Lanes from y = -5.25 (the oncoming lane's left edge) to 5.25: the ego,
    # centred on y = 0 and 1 m to either side, is 4.25 m from both.
    assert _read(MIN_DISTANCE_TO_LANE_BOUNDARY_M, _world()) == pytest.approx(4.25)
    # 1 m to the right: 3.25 m from the right edge.
    assert _read(
        MIN_DISTANCE_TO_LANE_BOUNDARY_M, _world(at=(0.0, 1.0))
    ) == pytest.approx(3.25)


def test_on_one_lane_the_boundary_is_its_own() -> None:
    world = _world(at=(0.0, 0.25), road=_ONE_LANE)

    assert _read(MIN_DISTANCE_TO_LANE_BOUNDARY_M, world) == pytest.approx(0.5)


def test_a_turned_ego_reaches_further_across() -> None:
    world = _world(yaw=90.0, road=_ONE_LANE)

    # Across a 3.5 m lane, a 4.6 m car is off it.
    assert _read(OFFROAD, world) == 1.0
    assert _read(MIN_DISTANCE_TO_LANE_BOUNDARY_M, world) == 0.0


def test_lanes_beyond_the_search_radius_do_not_count() -> None:
    wide = _Road([_Lane(-1 - i, 3.5 * (i - 4), 0.0) for i in range(9)])

    # Nine lanes, the ego on the middle one.  To either side, the lanes
    # beside it start 1.75 and 5.25 m from its centre and count; the third,
    # 8.75 m away, does not: the area ends 8.75 m out, 7.75 m from its sides.
    assert _read(MIN_DISTANCE_TO_LANE_BOUNDARY_M, _world(road=wide)) == pytest.approx(
        7.75
    )


def test_a_frame_is_read_once() -> None:
    world = _world(_car(2, (10.0, 0.0)))
    first = _read(MIN_DISTANCE_TO_OBSTACLE_M, world)
    world._actors[1] = _car(2, (20.0, 0.0))

    assert _read(MIN_DISTANCE_TO_OBSTACLE_M, world) == first
    world.frame = next(_FRAMES)
    assert _read(MIN_DISTANCE_TO_OBSTACLE_M, world) == pytest.approx(20.0 - 4.6)


def test_headings_wrap() -> None:
    assert _read(WRONG_LANE, _world(yaw=350.0)) == 0.0
    assert _read(WRONG_LANE, _world(yaw=-179.0)) == 1.0


#: A junction's two connecting lanes over one another at y = 0, the one CARLA
#: finds first heading -x, the other +x.
_OVERLAPPING_CONNECTORS = _Road(
    [_Lane(1, 0.0, 180.0, junction=True), _Lane(-1, 0.0, 0.0, junction=True)]
)


def test_in_a_junction_any_lane_under_the_ego_its_way_is_the_right_way() -> None:
    """#1997: the connector found under the ego is another approach's."""
    assert _read(WRONG_LANE, _world(road=_OVERLAPPING_CONNECTORS)) == 0.0
    assert _read(WRONG_LANE, _world(road=_OVERLAPPING_CONNECTORS, yaw=180.0)) == 0.0
    assert _read(WRONG_LANE, _world(road=_OVERLAPPING_CONNECTORS, yaw=90.0)) == 0.0


def test_in_a_junction_against_every_lane_is_the_wrong_way() -> None:
    crossing = _Road([_Lane(1, 0.0, 180.0, junction=True)])

    assert _read(WRONG_LANE, _world(road=crossing)) == 1.0


def test_in_a_junction_a_lane_more_than_a_metre_across_does_not_count() -> None:
    """A junction lane heading the ego's way whose centre line is 1.5 m from
    the ego's centre is one beside its own: driving against its own lane, the
    ego is on the wrong way.  0.8 m across, it is on that lane."""
    beside = _Road(
        [_Lane(1, 0.0, 180.0, junction=True), _Lane(-1, 1.5, 0.0, junction=True)]
    )
    over = _Road(
        [_Lane(1, 0.0, 180.0, junction=True), _Lane(-1, 0.8, 0.0, junction=True)]
    )

    assert _read(WRONG_LANE, _world(road=beside)) == 1.0
    assert _read(WRONG_LANE, _world(road=over)) == 0.0


def test_off_a_junction_only_the_lane_found_counts() -> None:
    overlapping = _Road([_Lane(1, 0.0, 180.0), _Lane(-1, 0.0, 0.0)])

    assert _read(WRONG_LANE, _world(road=overlapping)) == 1.0


def test_just_past_a_lane_s_edge_is_on_it() -> None:
    """Where CARLA's point query finds no lane, the point is measured against
    the lane it projects to: within its half width and 0.1 m it is on it."""
    # The right lane's edge is at y = 5.25: the ego's right side, 0.05 m past
    # it, is not found by the point query, and is on the road.
    assert _read(OFFROAD, _world(at=(0.0, 4.3))) == 0.0
    # 0.15 m past it is off.
    assert _read(OFFROAD, _world(at=(0.0, 4.4))) == 1.0


# ---------------------------------------------------------------------------
# A road user whose box has no extent (#1997)
# ---------------------------------------------------------------------------


def test_a_road_user_of_no_extent_beside_the_ego_is_no_collision() -> None:
    # Its point 0.5 m beyond the ego's right side.
    point = _Actor(2, "vehicle.npc", (-1.0, 1.5), extent=(0.0, 0.0))
    world = _world(point)

    assert _collisions(world) == {
        COLLISION_ANY: 0.0,
        COLLISION_FRONT: 0.0,
        COLLISION_REAR: 0.0,
        COLLISION_LATERAL: 0.0,
        COLLISION_AT_FAULT: 0.0,
    }
    assert _read(MIN_DISTANCE_TO_OBSTACLE_M, world) == pytest.approx(0.5)


def test_a_road_user_of_no_extent_inside_the_ego_collides() -> None:
    world = _world(_Actor(2, "vehicle.npc", (0.5, 0.2), extent=(0.0, 0.0)))

    assert _read(COLLISION_ANY, world) == 1.0
    assert _read(MIN_DISTANCE_TO_OBSTACLE_M, world) == 0.0


def test_a_road_user_of_no_width_is_a_segment() -> None:
    # A segment from x = 4 to 8 on y = 0, in line with the ego's centre:
    # 1.7 m ahead of its front edge, at x = 2.3.
    segment = _Actor(2, "vehicle.npc", (6.0, 0.0), extent=(2.0, 0.0))
    world = _world(segment)

    assert _read(COLLISION_ANY, world) == 0.0
    assert _read(MIN_DISTANCE_TO_OBSTACLE_M, world) == pytest.approx(1.7)


def test_a_box_of_no_area_holds_only_the_points_on_it() -> None:
    point = [(1.0, 2.0)] * 4
    segment = [(0.0, 0.0), (4.0, 0.0), (4.0, 0.0), (0.0, 0.0)]

    assert point_in_box((1.0, 2.0), point)
    assert not point_in_box((1.0, 2.5), point)
    assert point_in_box((2.0, 0.0), segment)
    assert not point_in_box((6.0, 0.0), segment)
    assert not point_in_box((2.0, 1.0), segment)


# ---------------------------------------------------------------------------
# The fixture map's lanes (#1997), replayed from frames as a run's are
# ---------------------------------------------------------------------------

_XODR = Path(__file__).resolve().parents[3] / "data" / "nishishinjuku_carla.xodr"


@pytest.fixture(scope="module")
def fixture_map() -> Any:
    return carla.Map("nishishinjuku", _XODR.read_text())


def _ego_frame(k: int, x: float, y: float, z: float, yaw: float) -> Any:
    from autoware_carla_scenario.metric_batch import ActorFrame, Frame

    ego = ActorFrame(
        id=1,
        type_id="vehicle.test",
        role="Ego",
        base_type="car",
        x=x,
        y=y,
        z=z,
        roll=0.0,
        pitch=0.0,
        yaw=yaw,
        vx=0.0,
        vy=0.0,
        vz=0.0,
        extent=(2.4, 1.0, 0.75),
        centre=(0.0, 0.0, 0.75),
    )
    return Frame(frame=k, t=0.05 * k, weight=None, actors=(ego,))


def _across(waypoint: Any, offsets: list[float], yaw: float = 0.0) -> list[Any]:
    """The ego at each lateral offset (m, to the right) from *waypoint*,
    heading along its lane (turned by *yaw* degrees)."""
    t = waypoint.transform
    heading = math.radians(t.rotation.yaw)
    right = (-math.sin(heading), math.cos(heading))
    return [
        _ego_frame(
            k,
            t.location.x + d * right[0],
            t.location.y + d * right[1],
            t.location.z,
            t.rotation.yaw + yaw,
        )
        for k, d in enumerate(offsets)
    ]


def _waypoint_at(carla_map: Any, road_id: int, lane_id: int, s: float) -> Any:
    return next(
        w
        for w in carla_map.generate_waypoints(5.0)
        if w.road_id == road_id and w.lane_id == lane_id and abs(w.s - s) < 0.01
    )


def test_the_band_carla_s_point_query_misses_is_on_the_road(fixture_map: Any) -> None:
    """Road 101 lane 2 at s = 50: CARLA's point query finds no lane 1.45 to
    1.65 m right of its centre, next to the lane beside it."""
    waypoint = _waypoint_at(fixture_map, 101, 2, 50.0)
    frames = _across(waypoint, [0.0, 0.5, 1.0, 1.6, 2.2, 3.25])
    series = evaluate_metrics(
        frames, fixture_map, [OFFROAD, MIN_DISTANCE_TO_LANE_BOUNDARY_M, WRONG_LANE]
    )

    assert series[OFFROAD].values == [0.0] * 6
    assert series[WRONG_LANE].values == [0.0] * 6
    distances = series[MIN_DISTANCE_TO_LANE_BOUNDARY_M].values
    assert all(d is not None and d > 0.0 for d in distances)
    # Moving right, towards the road's right edge, the margin shrinks.
    assert distances == sorted(distances, reverse=True)  # type: ignore[type-var]


def test_beyond_the_road_s_outer_edge_is_still_off(fixture_map: Any) -> None:
    # Road 239's lane 1 at s = 15: no lane of any type is to its right.
    outer = _waypoint_at(fixture_map, 239, 1, 15.0)
    assert outer.get_right_lane() is None
    half = outer.lane_width / 2.0
    # The ego's right side 0.3 m, 1 m and 3 m past the outer lane's edge, and
    # the whole box beyond it.
    offsets = [half - 1.0 + 0.3, half - 1.0 + 1.0, half - 1.0 + 3.0, half + 1.5]
    series = evaluate_metrics(
        _across(outer, offsets),
        fixture_map,
        [OFFROAD, MIN_DISTANCE_TO_LANE_BOUNDARY_M, WRONG_LANE],
    )

    assert series[OFFROAD].values == [1.0] * 4
    assert series[MIN_DISTANCE_TO_LANE_BOUNDARY_M].values == [0.0] * 4
    assert series[WRONG_LANE].values[-1] is None


def test_a_lane_change_stays_on_the_road(fixture_map: Any) -> None:
    """Lane changes into the lane to the left, on straight stretches of road
    away from their ends, read on the road throughout."""
    driving = int(carla.LaneType.Driving)
    changes = 0
    for waypoint in fixture_map.generate_waypoints(10.0)[::7]:
        if waypoint.is_junction or int(waypoint.lane_type) != driving:
            continue
        left = waypoint.get_left_lane()
        if left is None or int(left.lane_type) != driving:
            continue
        if left.road_id != waypoint.road_id or left.lane_id * waypoint.lane_id < 0:
            continue
        # The box, 4.8 m long, stays on the road's lanes.
        around = waypoint.next(5.0) + waypoint.previous(5.0)
        if len(around) < 2 or any(w.road_id != waypoint.road_id for w in around):
            continue
        location = left.transform.location
        across = metrics._lateral(waypoint, (location.x, location.y))  # noqa: SLF001
        frames = _across(waypoint, [across * i / 30 for i in range(31)])
        series = evaluate_metrics(frames, fixture_map, [OFFROAD])
        assert series[OFFROAD].values == [0.0] * 31, (
            waypoint.road_id,
            waypoint.lane_id,
            waypoint.s,
        )
        changes += 1
    assert changes >= 50


def _along_lane(carla_map: Any, road_id: int, lane_id: int) -> list[Any]:
    start = next(
        w
        for w in carla_map.generate_waypoints(1000.0)
        if w.road_id == road_id and w.lane_id == lane_id
    )
    path = [start]
    while len(path) < 400:
        ahead = [
            w
            for w in path[-1].next(0.5)
            if w.road_id == road_id and w.lane_id == lane_id
        ]
        if not ahead:
            break
        path.append(ahead[0])
    return path


@pytest.mark.parametrize("road_id", [498, 635, 702, 716, 734])
def test_along_a_junction_s_connector_is_the_right_way(
    fixture_map: Any, road_id: int
) -> None:
    """Connectors that read against the lane where another approach's
    connector overlaps them, before #1997."""
    path = _along_lane(fixture_map, road_id, 1)
    frames = [
        _ego_frame(
            k,
            w.transform.location.x,
            w.transform.location.y,
            w.transform.location.z,
            w.transform.rotation.yaw,
        )
        for k, w in enumerate(path)
    ]
    series = evaluate_metrics(frames, fixture_map, [WRONG_LANE])

    assert 1.0 not in series[WRONG_LANE].values


@pytest.mark.parametrize("road_id", [635, 702, 716, 734])
def test_along_a_junction_s_connector_is_inside_its_lane(
    fixture_map: Any, road_id: int
) -> None:
    """Connectors where the lane under the ego's centre is another approach's,
    crossing it, which read the distance to the lane boundary ``0`` -- the
    off-road value -- on its centre line before #2804."""
    path = _along_lane(fixture_map, road_id, 1)
    frames = [
        _ego_frame(
            k,
            w.transform.location.x,
            w.transform.location.y,
            w.transform.location.z,
            w.transform.rotation.yaw,
        )
        for k, w in enumerate(path)
    ]
    series = evaluate_metrics(
        frames, fixture_map, [MIN_DISTANCE_TO_LANE_BOUNDARY_M, OFFROAD]
    )

    # Across the middle of the junction, where the connectors cross, the
    # ego's 2 m wide box is on the road, about half a metre inside its 3 m
    # lane.
    crossing = [
        (offroad, value)
        for w, offroad, value in zip(
            path,
            series[OFFROAD].values,
            series[MIN_DISTANCE_TO_LANE_BOUNDARY_M].values,
        )
        if 20.0 <= w.s <= 32.0
    ]
    assert len(crossing) > 20
    assert all(offroad == 0.0 for offroad, _ in crossing)
    assert all(value is not None and value > 0.3 for _, value in crossing), crossing


def test_across_a_junction_lane_has_no_lane_boundary(fixture_map: Any) -> None:
    """The ego across connector 635, where no lane under its centre runs
    within 45 degrees of its axis, follows no lane to be measured against."""
    waypoint = min(_along_lane(fixture_map, 635, 1), key=lambda w: abs(w.s - 9.0))
    location = waypoint.transform.location
    frames = [
        _ego_frame(
            0,
            location.x,
            location.y,
            location.z,
            waypoint.transform.rotation.yaw + 90.0,
        )
    ]
    series = evaluate_metrics(
        frames, fixture_map, [MIN_DISTANCE_TO_LANE_BOUNDARY_M, OFFROAD]
    )

    assert series[OFFROAD].values == [0.0]
    assert series[MIN_DISTANCE_TO_LANE_BOUNDARY_M].values == [None]


def test_turned_off_its_junction_lane_is_still_measured(fixture_map: Any) -> None:
    """The ego turned 40 degrees off connector 662 where it starts, over the
    end of road 292, whose lane turns about 60 degrees from its axis: its own
    lane runs within 45 degrees of it, and it is measured against that, not
    read as following no lane."""
    waypoint = min(_along_lane(fixture_map, 662, 1), key=lambda w: abs(w.s))
    # 0.2 m into its lane: on its centre, the box's front corner is on the
    # road's outer edge, where a centimetre puts it off the road.
    frames = _across(waypoint, [-0.2], yaw=40.0)
    series = evaluate_metrics(
        frames, fixture_map, [MIN_DISTANCE_TO_LANE_BOUNDARY_M, OFFROAD]
    )

    assert series[OFFROAD].values == [0.0]
    [value] = series[MIN_DISTANCE_TO_LANE_BOUNDARY_M].values
    assert value is not None
    assert value > 0.1


def test_against_a_road_s_lane_is_still_the_wrong_way(fixture_map: Any) -> None:
    waypoint = _waypoint_at(fixture_map, 101, 2, 50.0)
    series = evaluate_metrics(
        _across(waypoint, [0.0], yaw=180.0), fixture_map, [WRONG_LANE]
    )

    assert series[WRONG_LANE].values == [1.0]


# ---------------------------------------------------------------------------
# Weaving, of the run so far
# ---------------------------------------------------------------------------

#: The runner's tick: 20 Hz.
_DT = 0.05


def _drive(
    across: Any,
    seconds: float,
    *,
    road: _Road = _TWO_WAY,
    heading: float = 0.0,
    steer: Any = None,
    lights: Any = None,
) -> _World:
    """Drives the ego at 10 m/s along *heading* (degrees) for *seconds*,
    *across(t)* m/s to its right, steering *steer(t)*, every tick; the world of
    the last tick."""
    reset_ego_motion()
    world = _world(road=road)
    ego = world._actors[0]
    yaw = math.radians(heading)
    for i in range(round(seconds / _DT) + 1):
        t = i * _DT
        side = across(t)
        ego.velocity = _v(
            10.0 * math.cos(yaw) - side * math.sin(yaw),
            10.0 * math.sin(yaw) + side * math.cos(yaw),
        )
        ego.steer = 0.0 if steer is None else steer(t)
        ego.lights = 0 if lights is None else lights(t)
        world.frame = next(_FRAMES)
        track_ego_motion(world, t)  # type: ignore[arg-type]
    return world


def _weave(amplitude: float, hz: float) -> Any:
    """The sideways speed of a drift of *amplitude* m at *hz*."""
    w = 2.0 * math.pi * hz
    return lambda t: amplitude * w * math.cos(w * t)


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_a_weave_turns_back_twice_a_cycle(sign: float) -> None:
    # 0.3 m each way at 0.5 Hz for 10 s: five cycles, turning back at 0.5,
    # 1.5, ... 9.5 s -- whether it drifts right first or left first.
    world = _drive(_weave(sign * 0.3, 0.5), 10.0)

    assert _read(LATERAL_REVERSALS, world) == 10.0
    # About a sine's RMS, 0.3 / sqrt(2), over the last two cycles: the line
    # through them takes a little.
    assert _read(LATERAL_WOBBLE_M, world) == pytest.approx(0.3 / math.sqrt(2), rel=0.1)


def test_holding_the_lane_is_not_weaving() -> None:
    # 5 cm each way: under the reversal gap.
    world = _drive(_weave(0.05, 0.5), 10.0)

    assert _read(LATERAL_REVERSALS, world) == 0.0
    assert _read(LATERAL_WOBBLE_M, world) == pytest.approx(0.05 / math.sqrt(2), rel=0.1)


def test_a_lane_change_is_a_drift_not_a_reversal() -> None:
    # A lane's width to the right over 4 s, smoothly, then straight on.
    def across(t: float) -> float:
        s = min(t / 4.0, 1.0)
        return _LANE_WIDTH * 6.0 * s * (1.0 - s) / 4.0

    reset_ego_motion()
    lane_change = _drive(across, 6.0)
    assert _read(LATERAL_REVERSALS, lane_change) == 0.0
    # Mostly the course: a tenth of the lane's width at the most.
    worst = 0.0
    for seconds in (2.0, 3.0, 4.0, 5.0, 6.0):
        wobble = _read(LATERAL_WOBBLE_M, _drive(across, seconds))
        assert wobble is not None
        worst = max(worst, wobble)
    assert worst < 0.1 * _LANE_WIDTH


def test_a_junction_holds_the_drift() -> None:
    _drive(lambda t: 1.0, 1.0, road=_Road([_Lane(-1, 0.0, 0.0, junction=True)]))

    assert metrics._MOTION[0].lateral == 0.0  # noqa: SLF001
    reset_ego_motion()


def test_a_lane_the_other_way_is_crossed_the_ego_s_way() -> None:
    _drive(lambda t: 1.0, 1.0, road=_Road([_Lane(1, 0.0, 180.0)]))

    # To the ego's right, as on a lane its own way.
    assert metrics._MOTION[0].lateral == pytest.approx(1.0, abs=0.1)  # noqa: SLF001
    reset_ego_motion()


def test_following_a_bend_is_not_a_drift() -> None:
    # The lane heads 30 degrees, and so does the ego.
    bend = _Road([_Lane(-1, 0.0, 30.0)])
    world = _drive(lambda t: 0.0, 4.0, road=bend, heading=30.0)

    assert _read(LATERAL_WOBBLE_M, world) == pytest.approx(0.0, abs=1e-9)
    assert _read(LATERAL_REVERSALS, world) == 0.0


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_steering_back_and_forth_is_counted(sign: float) -> None:
    def sawing(t: float) -> float:
        return 0.05 if int(t) % 2 else -0.05

    world = _drive(lambda t: 0.0, 5.0, steer=lambda t: sign * sawing(t))
    # Turns at 1, 2, 3, 4 and 5 s, the first from where it began -- whether
    # it steers right first or left first.
    assert _read(STEERING_REVERSALS, world) == 4.0

    # A controller holding its course moves the steer by a few hundredths.
    jitter = _drive(lambda t: 0.0, 5.0, steer=lambda t: 0.02 * (-1) ** round(t / _DT))
    assert _read(STEERING_REVERSALS, jitter) == 0.0


_LEFT = int(carla.VehicleLightState.LeftBlinker)
_RIGHT = int(carla.VehicleLightState.RightBlinker)
_LOW_BEAM = int(carla.VehicleLightState.LowBeam)


def test_a_turn_signalled_and_cancelled_is_two_changes() -> None:
    def signal(t: float) -> int:
        return _LOW_BEAM | (_LEFT if 1.0 <= t < 4.0 else 0)

    world = _drive(lambda t: 0.0, 5.0, lights=signal)
    # The other lights are not the indicators.
    assert _read(TURN_INDICATOR_CHANGES, world) == 2.0


def test_a_flickering_indicator_is_counted_apart_from_the_steering() -> None:
    def flicker(t: float) -> int:
        return _LEFT if int(t * 4) % 2 else 0

    # Steady steering, an indicator on and off every quarter second, from 0.25 s
    # to 1.75 s.
    world = _drive(lambda t: 0.0, 1.9, lights=flicker, steer=lambda t: 0.1)
    assert _read(TURN_INDICATOR_CHANGES, world) == 7.0
    assert _read(STEERING_REVERSALS, world) == 0.0


def test_left_to_right_and_hazard_are_changes() -> None:
    def lights(t: float) -> int:
        return [_LEFT, _RIGHT, _LEFT | _RIGHT, 0][min(int(t), 3)]

    world = _drive(lambda t: 0.0, 3.5, lights=lights)
    assert _read(TURN_INDICATOR_CHANGES, world) == 3.0


def _drive_at(speed: Any, seconds: float) -> _World:
    """Drives the ego along +x at *speed(t)* m/s for *seconds*, every tick;
    the world of the last tick."""
    reset_ego_progress()
    world = _world()
    ego = world._actors[0]
    for i in range(round(seconds / _DT) + 1):
        t = i * _DT
        ego.velocity = _v(speed(t))
        world.frame = next(_FRAMES)
        track_ego_progress(world, t)  # type: ignore[arg-type]
    return world


def test_the_ego_s_progress_is_unknown_before_its_first_frame() -> None:
    reset_ego_progress()

    assert metrics.ego_progress() is None


def test_a_stalled_ego_has_moved_and_stood_still_since_it_stopped() -> None:
    # 10 m/s for a second, then standing until 6 s: still from 1.05 s.
    _drive_at(lambda t: 10.0 if t <= 1.0 + 1e-9 else 0.0, 6.0)

    progress = metrics.ego_progress()
    assert progress is not None
    assert progress[0] is True
    assert progress[1] == pytest.approx(6.0 - 1.05)
    reset_ego_progress()


def test_a_moving_ego_has_moved_and_never_stood_still() -> None:
    _drive_at(lambda t: 10.0, 3.0)

    assert metrics.ego_progress() == (True, 0.0)
    reset_ego_progress()


def test_a_run_out_of_time_with_the_ego_stalled_says_so() -> None:
    from autoware_carla_scenario.failure import STALLED, FailureCategory
    from autoware_carla_scenario.scenario_runner import _failure

    _drive_at(lambda t: 10.0 if t <= 1.0 + 1e-9 else 0.0, 6.0)
    try:
        failure = _failure("fail[0](late)", FailureCategory.PROGRESS, 6.0, "late", [])
    finally:
        reset_ego_progress()

    assert failure.detail == STALLED


def test_weaving_reads_nothing_until_the_ego_is_tracked() -> None:
    reset_ego_motion()
    world = _world()
    for key in (
        LATERAL_REVERSALS,
        LATERAL_WOBBLE_M,
        STEERING_REVERSALS,
        TURN_INDICATOR_CHANGES,
    ):
        assert _read(key, world) is None
    track_ego_motion(world, 0.0)  # type: ignore[arg-type]
    assert _read(LATERAL_REVERSALS, world) == 0.0
    # Three frames before there is a course to stray from.
    assert _read(LATERAL_WOBBLE_M, world) is None
    assert _read(LATERAL_REVERSALS, _world(road=_TWO_WAY)) is not None
    assert _read(LATERAL_REVERSALS, _World([], _TWO_WAY)) is None
    reset_ego_motion()


def _broken_at(across: Any, broken: float) -> Any:
    """*across*, but NaN at *broken* s: a frame whose velocity is not
    finite."""
    return lambda t: math.nan if abs(t - broken) < 1e-9 else across(t)


@pytest.mark.parametrize("seconds", [2.0, 5.0, 10.0])
def test_a_nan_velocity_frame_holds_the_drift_for_the_frame(seconds: float) -> None:
    """One NaN velocity frame, at 0.5 s, holds the drift for that frame, as
    off the lanes, rather than leave it NaN for the rest of the run, which
    read no wobble and stopped counting reversals (#4486)."""
    weave = _weave(0.3, 0.5)
    clean = _drive(weave, seconds)
    clean_wobble = _read(LATERAL_WOBBLE_M, clean)
    clean_reversals = _read(LATERAL_REVERSALS, clean)
    poisoned = _drive(_broken_at(weave, 0.5), seconds)

    assert math.isfinite(metrics._MOTION[0].lateral)  # noqa: SLF001
    assert clean_wobble is not None
    assert _read(LATERAL_WOBBLE_M, poisoned) == pytest.approx(clean_wobble, abs=0.02)
    assert _read(LATERAL_REVERSALS, poisoned) == clean_reversals
    assert clean_reversals == seconds  # two a cycle, at 0.5 Hz
    reset_ego_motion()


def test_a_broken_signal_turns_nothing_back() -> None:
    """A NaN or infinite value is passed over: it neither turns the count
    back nor sticks it at an extreme no finite value comes back from."""
    for broken in (math.nan, math.inf, -math.inf):
        reversals = metrics._Reversals(0.1)  # noqa: SLF001
        for value in (0.0, 0.2, broken, 0.0, 0.2, broken, 0.0):
            reversals.add(value)
        assert reversals.count == 3, broken


def test_a_tick_seen_twice_adds_nothing() -> None:
    world = _drive(_weave(0.3, 0.5), 2.0)
    before = _read(LATERAL_WOBBLE_M, world)
    world._actors[0].velocity = _v(10.0, 50.0)
    world.frame = next(_FRAMES)
    track_ego_motion(world, 2.0)  # type: ignore[arg-type]

    assert _read(LATERAL_WOBBLE_M, world) == before
    reset_ego_motion()


def test_the_runner_tracks_only_the_ego_s_progress_every_tick() -> None:
    import inspect

    from autoware_carla_scenario import scenario_runner

    source = inspect.getsource(scenario_runner)
    assert "track_ego_progress(world, elapsed)" in source
    assert source.count("reset_ego_progress()") == 2
    # The weaving and the weight are read off the recorded frames: the live
    # run neither tracks the ego's motion nor publishes its weight.
    assert "track_ego_motion" not in source
    assert "set_importance_sampling_weight" not in source


# ---------------------------------------------------------------------------
# Watching a metric
# ---------------------------------------------------------------------------


def _series(world_at: list[tuple[float, _World]], key: str) -> Any:
    """*key* over the frames of *world_at*, recorded and replayed on their
    map as the runner does once a run is over."""
    recorder = FrameRecorder()
    for t, world in world_at:
        recorder.record(world, t, None)  # type: ignore[arg-type]
    road = world_at[0][1]._road
    return evaluate_metrics(recorder.frames, road, [key])[key]


def test_an_event_condition_fails_the_run_at_its_first_frame() -> None:
    condition = MetricCondition(COLLISION_AT_FAULT, label="collision at fault")
    apart, hit = _car(2, (10.0, 0.0)), _car(2, (4.5, 0.0))
    series = _series(
        [
            (0.0, _world(apart)),
            (1.0, _world(apart)),
            (2.0, _world(hit)),
            (3.0, _world(apart)),
        ],
        COLLISION_AT_FAULT,
    )

    assert series.values == [0.0, 0.0, 1.0, 0.0]
    result = condition.judge(series.times, series.values)
    assert result is not None and result.passed
    assert result.elapsed_seconds == 2.0
    assert "collision_at_fault" in result.message
    details = condition.get_details()
    assert (details["ng_seconds"], details["first_ng_at"], details["worst"]) == (
        1.0,
        2.0,
        1.0,
    )


def test_a_distance_condition_compares_in_metres() -> None:
    condition = MetricCondition(
        MIN_DISTANCE_TO_OBSTACLE_M,
        ComparisonRule.LESS_THAN,
        1.0,
        label="closer than a metre",
    )
    series = _series(
        [(0.0, _world(_car(2, (5.7, 0.0)))), (0.5, _world(_car(2, (5.0, 0.0))))],
        MIN_DISTANCE_TO_OBSTACLE_M,
    )

    result = condition.judge(series.times, series.values)
    assert result is not None and "m less than" in result.message
    assert result.elapsed_seconds == 0.5
    assert condition.get_details() == {
        "metric": MIN_DISTANCE_TO_OBSTACLE_M,
        "rule": "LESS_THAN",
        "value": 1.0,
        "unit": "m",
        "tolerance": 1e-6,
        "max_ng_seconds": 0.0,
        "ng_seconds": 0.0,
        "first_ng_at": 0.5,
        "worst": pytest.approx(0.4),
    }


def test_a_condition_fails_once_its_metric_was_ng_long_enough() -> None:
    condition = MetricCondition(
        MIN_DISTANCE_TO_OBSTACLE_M,
        ComparisonRule.LESS_THAN,
        1.0,
        max_ng_seconds=0.25,
        label="near",
    )
    times = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    # NG for 0.2 s, clear, then NG again: 0.25 s are up 0.05 s into it.
    values: list[Optional[float]] = [0.5, 0.4, 2.0, 0.8, 0.3, 0.9, 2.0]
    result = condition.judge(times, values)
    assert result is not None
    assert result.elapsed_seconds == pytest.approx(0.35)
    assert condition.get_details()["ng_seconds"] == pytest.approx(0.5)
    assert condition.get_details()["worst"] == 0.3
    # Under the limit: it holds.
    assert condition.judge(times[:4], values[:4]) is None
    assert condition.get_details()["ng_seconds"] == pytest.approx(0.2)


@pytest.mark.parametrize("ticks", [2, 3, 6, 10, 14, 20])
@pytest.mark.parametrize("start", [0, 1, 7, 13, 50, 123, 250])
def test_ng_for_exactly_max_ng_seconds_on_a_summed_clock_holds(
    ticks: int, start: int
) -> None:
    # The runner's clock is a running sum of the 0.05 s tick, so NG for
    # exactly the limit adds up a hair over it (1.0000000000000002 s);
    # that is not "more than" the limit (#1236).
    times: list[float] = []
    t = 0.0
    for _ in range(400):
        times.append(t)
        t += 0.05
    limit = round(ticks * 0.05, 10)

    def judge(ng_ticks: int) -> Optional[ScenarioResult]:
        values: list[Optional[float]] = [5.0] * len(times)
        for k in range(start, start + ng_ticks):
            values[k] = 0.5
        return condition.judge(times, values)

    condition = MetricCondition(
        MIN_DISTANCE_TO_OBSTACLE_M,
        ComparisonRule.LESS_THAN,
        1.0,
        max_ng_seconds=limit,
        label="near",
    )
    assert judge(ticks) is None
    assert not condition._last_satisfied
    assert condition._last_message == ""
    assert condition.get_details()["ng_seconds"] == pytest.approx(limit)
    # One tick more is more than the limit: the run fails when the limit is
    # up, at the end of the last tick it was allowed.
    result = judge(ticks + 1)
    assert result is not None
    assert condition._last_satisfied
    assert result.elapsed_seconds == pytest.approx(times[start] + limit)
    assert result.elapsed_seconds == pytest.approx(times[start + ticks])
    assert condition.get_details()["ng_seconds"] == pytest.approx(limit + 0.05)
    assert condition.get_details()["ng_seconds"] > limit


def test_ng_after_ng_for_exactly_the_limit_fails_no_earlier_than_its_frame() -> None:
    # NG for exactly the limit sums to a hair over it (held, #1236); the
    # next NG frame fails the run at its own time, not a hair before it,
    # which would beat a live failure on that frame.
    times: list[float] = []
    t = 0.0
    for _ in range(200):
        times.append(t)
        t += 0.05
    values: list[Optional[float]] = [5.0] * len(times)
    for k in range(7, 27):
        values[k] = 0.5
    values[150] = 0.5
    condition = MetricCondition(
        MIN_DISTANCE_TO_OBSTACLE_M,
        ComparisonRule.LESS_THAN,
        1.0,
        max_ng_seconds=1.0,
        label="near",
    )
    result = condition.judge(times, values)
    assert result is not None
    assert result.elapsed_seconds == times[150]


def _coarse_ttr_series() -> tuple[list[float], list[Optional[float]], float]:
    # 2 s of 0.05 s ticks, with crime_ttr_s sampled at its own, coarser
    # period: NG from 1 s on (#1581).
    from autoware_carla_scenario.commonroad import commonroad_settings
    from autoware_carla_scenario.metric_batch import Frame, sampled

    frames: list[Frame] = []
    t = 0.0
    for k in range(40):
        frames.append(Frame(frame=k, t=t, weight=None, actors=()))
        t += 0.05
    picked = sampled(frames, commonroad_settings().period_for("crime_ttr_s"))
    times = [f.t for f in picked]
    values: list[Optional[float]] = [2.0 if at < 1.0 - 1e-9 else 0.5 for at in times]
    return times, values, frames[-1].t


def test_a_coarse_metric_counts_its_last_ng_sample_to_the_run_end() -> None:
    times, values, end = _coarse_ttr_series()
    assert times == pytest.approx([0.0, 0.5, 1.0, 1.5])
    condition = MetricCondition(
        "crime_ttr_s", ComparisonRule.LESS_THAN, 1.0, max_ng_seconds=0.6, label="ttr"
    )
    result = condition.judge(times, values, end=end)
    # NG from 1 s to the run's end at 1.95 s: 0.95 s, more than 0.6 s, which
    # are up 0.1 s into the last sample.
    assert result is not None
    assert result.elapsed_seconds == pytest.approx(1.6)
    assert condition.get_details()["ng_seconds"] == pytest.approx(0.95)
    # Positionally too.
    assert condition.judge(times, values, end) is not None
    # Without the run's end the last sample counts nothing, as before.
    assert condition.judge(times, values) is None
    assert condition.get_details()["ng_seconds"] == pytest.approx(0.5)
    # An end before the last sample counts nothing either.
    assert condition.judge(times, values, end=1.0) is None
    assert condition.get_details()["ng_seconds"] == pytest.approx(0.5)


def test_an_every_tick_metric_is_judged_the_same_with_the_run_end() -> None:
    condition = MetricCondition(
        MIN_DISTANCE_TO_OBSTACLE_M,
        ComparisonRule.LESS_THAN,
        1.0,
        max_ng_seconds=0.25,
        label="near",
    )
    times = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    values: list[Optional[float]] = [0.5, 0.4, 2.0, 0.8, 0.3, 0.9, 0.2]
    without = condition.judge(times, values)
    details = condition.get_details()
    with_end = condition.judge(times, values, end=times[-1])
    assert without is not None and with_end is not None
    assert with_end.elapsed_seconds == without.elapsed_seconds
    assert condition.get_details() == details


def test_the_runner_judges_to_the_last_recorded_frame() -> None:
    from autoware_carla_scenario.conditions import ScenarioResult

    ends: list[Optional[float]] = []

    class _Spy(MetricCondition):
        def judge(
            self,
            times: list[float],
            values: list[Optional[float]],
            end: Optional[float] = None,
        ) -> Optional[ScenarioResult]:
            ends.append(end)
            return super().judge(times, values, end)

    passed = ScenarioResult(passed=True, message="done", elapsed_seconds=3.0)
    _judged_run(
        _Spy(COLLISION_AT_FAULT, label="hit"),
        result=passed,
        worlds=_hit_at_two(),
        ended_by_condition=True,
    )
    assert ends == [3.0]


def test_nothing_read_is_not_ng() -> None:
    condition = MetricCondition(
        MIN_DISTANCE_TO_OBSTACLE_M, ComparisonRule.LESS_THAN, 1.0, label="near"
    )
    # Alone: no obstacle to be near.
    series = _series([(0.0, _world()), (0.1, _world())], MIN_DISTANCE_TO_OBSTACLE_M)
    assert series.values == [None, None]
    assert condition.judge(series.times, series.values) is None
    assert condition.check(_world(), 0.0) is None  # type: ignore[arg-type]


def test_the_replay_reads_what_the_world_read() -> None:
    worlds = [
        _world(_car(2, (10.0, 0.0))),
        _world(_car(2, (4.5, 0.0))),
        _world(_car(2, (5.0, 3.5)), at=(0.0, 1.5)),
        _world(_car(2, (8.0, -3.5), yaw=180.0), yaw=170.0),
        _world(_car(2, (20.0, 0.0)), at=(0.0, 9.0)),
    ]
    # Not the route metrics, which read a route (test_reference_route.py).
    keys = [
        k
        for k in BUILT_IN_METRICS
        if k not in metrics.COMMONROAD_METRICS and k not in metrics.ROUTE_METRICS
    ]
    recorder = FrameRecorder()
    for i, world in enumerate(worlds):
        recorder.record(world, float(i), None)  # type: ignore[arg-type]
    replayed = evaluate_metrics(recorder.frames, _TWO_WAY, keys)
    for i, world in enumerate(worlds):
        for key in (
            "collision_any",
            "collision_at_fault",
            "offroad",
            "wrong_lane",
            "min_distance_to_obstacle_m",
            "min_distance_to_lane_boundary_m",
        ):
            assert replayed[key].values[i] == _read(key, world), (i, key)


def test_a_metric_condition_composes_with_nothing() -> None:
    condition = MetricCondition(OFFROAD, label="off the road")
    with pytest.raises(ValueError, match="judged once the run is over"):
        PersistentCondition(condition, 1.0)
    with pytest.raises(ValueError, match="judged once the run is over"):
        NotCondition(condition)
    with pytest.raises(ValueError, match="judged once the run is over"):
        AndCondition([condition, MetricCondition(WRONG_LANE, label="wrong")])
    with pytest.raises(ValueError, match="judged once the run is over"):
        OrCondition([MetricCondition(WRONG_LANE, label="wrong"), condition])
    with pytest.raises(ValueError, match="judged once the run is over"):
        StickyCondition(condition)
    scenario = _Scenario(
        EgoConfig(vehicle_type="vehicle.x", spawn_location=SpawnPointIndex(0))
    )
    with pytest.raises(ValueError, match="register_fail_condition"):
        scenario.register_pass_condition(condition)
    scenario.register_fail_condition(condition)
    with pytest.raises(ValueError, match="max_ng_seconds"):
        MetricCondition(OFFROAD, max_ng_seconds=-1.0, label="x")


class _Fires(BaseAction):
    def execute(self, world: Any) -> None:
        del world


def test_an_action_refuses_a_metric_condition_as_its_trigger_or_until() -> None:
    # An action reads both every tick, where a MetricCondition reads nothing:
    # it would stay in STANDBY, or never end (#2287).
    condition = MetricCondition(COLLISION_ANY, label="any collision")
    with pytest.raises(
        ValueError,
        match=r"^_Fires 'on metric': condition: .*judged once the run is over",
    ):
        _Fires("on metric", condition=condition)
    with pytest.raises(
        ValueError,
        match=r"^_Fires 'until metric': until: .*judged once the run is over",
    ):
        _Fires("until metric", until=condition)


def test_an_unknown_metric_is_refused() -> None:
    with pytest.raises(ValueError, match="not a metric"):
        MetricCondition("vehicle_ahead_gap_m", label="x")


def test_the_editor_offers_every_metric() -> None:
    assert [(o.value, o.label) for o in METRIC_OPTIONS] == [
        (m.key, m.title) for m in BUILT_IN_METRICS.values()
    ]
    assert all(m.title for m in BUILT_IN_METRICS.values())
    spec = get_condition_spec("metric")
    assert spec is not None
    assert spec.target == "..conditions:MetricCondition"


# ---------------------------------------------------------------------------
# Judged once the run is over
# ---------------------------------------------------------------------------


def _judged_run(
    *conditions: Any,
    result: Any,
    worlds: list[tuple[float, _World]],
    trajectory: Any = None,
    ended_by_condition: bool,
) -> Any:
    """*result*, the run's own, judged on its MetricConditions over the frames
    of *worlds*; *ended_by_condition* when a pass or fail condition ended the
    run, as the runner tells the judgement."""
    from autoware_carla_scenario.scenario_runner import _judge_metrics

    scenario = _Scenario(
        EgoConfig(vehicle_type="vehicle.x", spawn_location=SpawnPointIndex(0))
    )
    for condition in conditions:
        scenario.register_fail_condition(condition)
    recorder = FrameRecorder()
    for t, world in worlds:
        recorder.record(world, t, None)  # type: ignore[arg-type]
    return _judge_metrics(
        scenario,
        recorder,
        worlds[-1][1],
        result,
        "test",
        trajectory,  # type: ignore[arg-type]
        ended_by_condition=ended_by_condition,
    )


def _hit_at_two() -> list[tuple[float, _World]]:
    apart, hit = _car(2, (10.0, 0.0)), _car(2, (4.5, 0.0))
    return [
        (0.0, _world(apart)),
        (1.0, _world(apart)),
        (2.0, _world(hit)),
        (3.0, _world(hit)),
    ]


def test_a_metric_condition_fails_a_run_that_passed() -> None:
    from autoware_carla_scenario.conditions import ScenarioResult
    from autoware_carla_scenario.failure import FailureCategory

    passed = ScenarioResult(passed=True, message="done", elapsed_seconds=3.0)
    result = _judged_run(
        MetricCondition(WRONG_LANE, label="wrong lane"),
        MetricCondition(COLLISION_AT_FAULT, max_ng_seconds=0.5, label="hit"),
        result=passed,
        worlds=_hit_at_two(),
        ended_by_condition=True,
    )

    assert not result.passed
    assert result.elapsed_seconds == 2.5
    assert result.failure.condition == "fail[1](hit)"
    assert result.failure.category is FailureCategory.COLLISION
    statuses = {s.label: s for s in result.condition_statuses}
    assert statuses["fail[1](hit)"].satisfied
    # NG at 2 s and 3 s: the last frame is the run's end, and counts no time.
    assert statuses["fail[1](hit)"].details["ng_seconds"] == 1.0
    assert statuses["fail[0](wrong lane)"].message == "not triggered"


def test_an_earlier_failure_stands() -> None:
    from autoware_carla_scenario.conditions import ScenarioResult
    from autoware_carla_scenario.failure import Failure, FailureCategory

    failed = ScenarioResult(
        passed=False,
        message="timed out",
        elapsed_seconds=1.5,
        failure=Failure("fail[1](timeout)", FailureCategory.PROGRESS, 1.5, "timed out"),
    )
    result = _judged_run(
        MetricCondition(COLLISION_AT_FAULT, label="hit"),
        result=failed,
        worlds=_hit_at_two(),
        ended_by_condition=True,
    )

    assert result is failed and failed.failure is not None
    assert failed.failure.condition == "fail[1](timeout)"
    # What the metric found is in the run's statuses, and among what else held.
    assert failed.failure.also_triggered == ["fail[0](hit)"]
    assert [s.label for s in result.condition_statuses] == ["fail[0](hit)"]


def _hit_on_the_last_tick(ticks: int = 4) -> list[tuple[float, _World]]:
    """Frames a tick apart, timed as the runner's clock sums them: the ego's
    box first touches another car's on the last one."""
    apart, hit = _car(2, (10.0, 0.0)), _car(2, (4.5, 0.0))
    worlds: list[tuple[float, _World]] = []
    t = 0.0
    for k in range(ticks):
        worlds.append((t, _world(hit if k == ticks - 1 else apart)))
        t += 0.05
    return worlds


def test_a_pass_wins_its_tick_over_a_metric_ng() -> None:
    """#2590: the ego reaches its goal on the tick its box first touches
    another car's.  A live CollisionCondition would leave the run passed
    (pass is checked first), and so does the metric."""
    from autoware_carla_scenario.conditions import ScenarioResult

    worlds = _hit_on_the_last_tick()
    end = worlds[-1][0]
    passed = ScenarioResult(passed=True, message="reached goal", elapsed_seconds=end)
    result = _judged_run(
        MetricCondition(COLLISION_ANY, label="hit"),
        result=passed,
        worlds=worlds,
        ended_by_condition=True,
    )

    assert result is passed and result.passed and result.failure is None
    assert result.elapsed_seconds == end
    # What the metric found is in the run's statuses all the same.
    (status,) = result.condition_statuses
    assert status.label == "fail[0](hit)" and status.satisfied
    assert status.details["first_ng_at"] == end


def test_a_metric_ng_on_the_last_tick_fails_a_run_is_done_ended() -> None:
    """#3440: no condition ended the run, its scenario's ``is_done()`` did.
    Every live fail condition was checked on the last tick and none held; a
    live CollisionCondition on it would have failed the run, and so does the
    metric."""
    from autoware_carla_scenario.conditions import ScenarioResult
    from autoware_carla_scenario.failure import FailureCategory

    worlds = _hit_on_the_last_tick()
    end = worlds[-1][0]
    # What the runner builds when is_done() ends the loop.
    done = ScenarioResult(
        passed=True, message="Scenario completed successfully", elapsed_seconds=end
    )
    result = _judged_run(
        MetricCondition(COLLISION_ANY, label="hit"),
        result=done,
        worlds=worlds,
        ended_by_condition=False,
    )

    assert not result.passed
    assert result.elapsed_seconds == end
    assert result.failure.condition == "fail[0](hit)"
    assert result.failure.category is FailureCategory.COLLISION
    assert result.failure.at == end
    assert result.message == (
        "collision_any greater than or equal 1.000 NG at 0.15s (worst 1.000)"
    )


def test_a_metric_ng_on_the_last_tick_beats_the_egos_termination() -> None:
    """#3440: the ego asked to stop on the tick its box first touched
    another car's.  Live fail conditions are checked before the ego's
    termination, so a live CollisionCondition would have failed the run on
    that tick, and so does the metric: the failure is the collision's, not
    the driver's."""
    from autoware_carla_scenario.failure import FailureCategory
    from autoware_carla_scenario.scenario_runner import _termination_result

    worlds = _hit_on_the_last_tick()
    end = worlds[-1][0]
    result = _judged_run(
        MetricCondition(COLLISION_ANY, label="hit"),
        result=_termination_result("policy gave up", end, []),
        worlds=worlds,
        ended_by_condition=False,
    )

    assert not result.passed
    assert result.failure.condition == "fail[0](hit)"
    assert result.failure.category is FailureCategory.COLLISION
    assert result.failure.at == end
    assert result.failure.also_triggered == []


def test_a_run_no_condition_ended_still_wins_over_a_metric_ng_after_it() -> None:
    """A run that ended before the metric went NG (its frames run past its
    end only here) keeps its outcome, whatever ended it."""
    from autoware_carla_scenario.conditions import ScenarioResult

    worlds = _hit_on_the_last_tick()
    before = worlds[-2][0]
    done = ScenarioResult(
        passed=True, message="Scenario completed successfully", elapsed_seconds=before
    )
    result = _judged_run(
        MetricCondition(COLLISION_ANY, label="hit"),
        result=done,
        worlds=worlds,
        ended_by_condition=False,
    )

    assert result is done and result.passed


def test_a_metric_ng_a_tick_before_the_pass_fails_the_run() -> None:
    from autoware_carla_scenario.conditions import ScenarioResult

    worlds = _hit_on_the_last_tick()
    # The run passed a tick after the touch: 0.05 s later, summed as the
    # runner's clock does.
    end = worlds[-1][0] + 0.05
    passed = ScenarioResult(passed=True, message="reached goal", elapsed_seconds=end)
    result = _judged_run(
        MetricCondition(COLLISION_ANY, label="hit"),
        result=passed,
        worlds=worlds,
        ended_by_condition=True,
    )

    assert not result.passed
    assert result.elapsed_seconds == worlds[-1][0]
    assert result.failure.condition == "fail[0](hit)"


def test_a_live_failure_wins_its_tick_over_a_metric_ng() -> None:
    from autoware_carla_scenario.conditions import ScenarioResult
    from autoware_carla_scenario.failure import Failure, FailureCategory

    worlds = _hit_on_the_last_tick()
    end = worlds[-1][0]
    failed = ScenarioResult(
        passed=False,
        message="live",
        elapsed_seconds=end,
        failure=Failure("fail[1](live)", FailureCategory.COLLISION, end, "live"),
    )
    result = _judged_run(
        MetricCondition(COLLISION_ANY, label="hit"),
        result=failed,
        worlds=worlds,
        ended_by_condition=True,
    )

    assert result is failed and failed.failure is not None
    assert failed.failure.condition == "fail[1](live)"
    assert failed.failure.also_triggered == ["fail[0](hit)"]


def test_the_other_conditions_that_held_are_in_registration_order() -> None:
    """#2590: a metric condition registered before the live ones is listed
    before them, as the Failure docstring says, not after."""
    from autoware_carla_scenario.conditions import ScenarioResult
    from autoware_carla_scenario.failure import Failure, FailureCategory

    apart, hit = _car(2, (10.0, 0.0)), _car(2, (4.5, 0.0))
    worlds = [
        (0.0, _world(apart)),
        (1.0, _world(hit)),
        (2.0, _world(hit)),
        (3.0, _world(hit)),
    ]
    # fail[0] the metric; the run failed by fail[3] at 0.5 s, fail[2] held.
    failed = ScenarioResult(
        passed=False,
        message="live",
        elapsed_seconds=0.5,
        failure=Failure(
            "fail[3](c)",
            FailureCategory.OTHER,
            0.5,
            "live",
            also_triggered=["fail[2](b)"],
        ),
    )
    result = _judged_run(
        MetricCondition(COLLISION_ANY, label="hit"),
        result=failed,
        worlds=worlds,
        ended_by_condition=True,
    )

    assert result.failure.condition == "fail[3](c)"
    assert result.failure.also_triggered == ["fail[0](hit)", "fail[2](b)"]


def test_a_metric_allowed_no_ng_time_says_when_it_went_ng() -> None:
    """#2590: with ``max_ng_seconds=0`` the last frame alone fails the run,
    though it counts no NG time: the message says when, not "for 0.00s in
    total (more than 0.00s)"."""
    condition = MetricCondition(COLLISION_ANY, label="hit")
    result = condition.judge([0.0, 1.0, 2.0, 3.0], [0.0, 0.0, 0.0, 1.0], 3.0)

    assert result is not None and result.elapsed_seconds == 3.0
    assert result.message == (
        "collision_any greater than or equal 1.000 NG at 3.00s (worst 1.000)"
    )
    assert condition.get_details()["ng_seconds"] == 0.0

    allowed = MetricCondition(COLLISION_ANY, max_ng_seconds=0.5, label="hit")
    result = allowed.judge([0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 1.0, 1.0], 3.0)
    assert result is not None
    assert result.message == (
        "collision_any greater than or equal 1.000 for 2.00s in total "
        "(more than 0.50s; first at 1.00s, worst 1.000)"
    )


def test_the_runner_records_frames_and_judges_after_the_loop() -> None:
    import inspect

    from autoware_carla_scenario.scenario_runner import ScenarioRunner

    # run_scenario() resets the world around _run_scenario(), which runs it.
    source = inspect.getsource(ScenarioRunner._run_scenario)
    assert "metric_recorder.record(" in source
    assert source.index("_judge_metrics(") < source.index("coverage.end(world")
    assert "if is_post_run(condition):" in source
    # Only the invalid, pass and fail conditions' breaks say a condition
    # ended the run, and the judgement is told (#3440).
    assert source.count("ended_by_condition = True") == 3
    assert "ended_by_condition=ended_by_condition" in source


class _Log:
    """What a run's trajectory log is told once the run is over."""

    def __init__(self) -> None:
        self.metrics: list[tuple[int, float, dict[str, Any]]] = []
        self.conditions: list[tuple[int, float, str, int, str, bool]] = []

    def record_metric(self, frame: int, t: float, values: dict[str, Any]) -> None:
        self.metrics.append((frame, t, values))

    def record_condition_at(
        self, frame: int, t: float, role: str, index: int, label: str, satisfied: bool
    ) -> None:
        self.conditions.append((frame, t, role, index, label, satisfied))


def test_the_collision_offroad_and_wrong_lane_metrics_are_yes_no() -> None:
    from autoware_carla_scenario.metrics import (
        BUILT_IN_METRICS,
        COLLISION_ANY,
        COLLISION_FRONT,
        COLLISION_LATERAL,
        COLLISION_REAR,
        OFFROAD,
        OFFROAD_OR_COLLISION,
        OFFROAD_OR_COLLISION_AT_FAULT,
        WRONG_LANE,
    )

    boolean = {key for key, metric in BUILT_IN_METRICS.items() if metric.boolean}
    assert boolean == {
        COLLISION_ANY,
        COLLISION_FRONT,
        COLLISION_REAR,
        COLLISION_LATERAL,
        COLLISION_AT_FAULT,
        OFFROAD,
        OFFROAD_OR_COLLISION,
        OFFROAD_OR_COLLISION_AT_FAULT,
        WRONG_LANE,
    }
    # Each one an event: no unit, folded with max.
    assert all(
        BUILT_IN_METRICS[key].unit == "" and BUILT_IN_METRICS[key].aggregation == "max"
        for key in boolean
    )


def test_the_metrics_and_their_ng_frames_go_into_the_log() -> None:
    from autoware_carla_scenario.conditions import ScenarioResult

    log = _Log()
    _judged_run(
        MetricCondition(COLLISION_AT_FAULT, label="hit"),
        MetricCondition(WRONG_LANE, label="wrong lane"),
        result=ScenarioResult(passed=True, message="done", elapsed_seconds=3.0),
        worlds=_hit_at_two(),
        trajectory=log,
        ended_by_condition=True,
    )

    # A record a frame, every metric judged in it, in frame order; a yes/no
    # metric (a collision, the wrong lane) as a boolean.
    assert [(t, values) for _, t, values in log.metrics] == [
        (0.0, {COLLISION_AT_FAULT: False, WRONG_LANE: False}),
        (1.0, {COLLISION_AT_FAULT: False, WRONG_LANE: False}),
        (2.0, {COLLISION_AT_FAULT: True, WRONG_LANE: False}),
        (3.0, {COLLISION_AT_FAULT: True, WRONG_LANE: False}),
    ]
    assert all(
        type(value) is bool  # not 1.0 or 0.0, which == True or False
        for _, _, values in log.metrics
        for value in values.values()
    )
    frames = [frame for frame, _, _ in log.metrics]
    assert frames == sorted(frames) and len(set(frames)) == 4
    # Each condition on its first frame and whenever it changed.
    assert [(t, role, i, label, ng) for _, t, role, i, label, ng in log.conditions] == [
        (0.0, "fail", 0, "hit", False),
        (2.0, "fail", 0, "hit", True),
        (0.0, "fail", 1, "wrong lane", False),
    ]


# ---------------------------------------------------------------------------
# The metrics audit (#2224)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("rule", "values", "worst"),
    [
        (ComparisonRule.GREATER_THAN, [0.5, math.inf, 2.0], math.inf),
        (ComparisonRule.LESS_THAN, [0.5, -math.inf, -2.0], -math.inf),
    ],
)
def test_a_worst_value_that_is_not_finite_is_written_as_null(
    rule: ComparisonRule, values: list[Optional[float]], worst: float
) -> None:
    """A CriMe BTN of inf (-inf for the required deceleration) is the most
    critical value, written as null: strict JSON has no Infinity."""
    import json

    from autoware_carla_scenario.conditions.base import ConditionStatus

    condition = MetricCondition(metrics.CRIME_BTN, rule, 1.0, label="btn")
    verdict = condition.judge([0.0, 0.1, 0.2], values, 0.3)
    assert verdict is not None
    assert "worst " + f"{worst:.3f}" in verdict.message
    details = condition.get_details()
    assert details["worst"] is None
    result = ScenarioResult(
        passed=False,
        message=verdict.message,
        elapsed_seconds=0.1,
        condition_statuses=[
            ConditionStatus("fail[0](btn)", True, verdict.message, details=details)
        ],
    )

    def refuse(constant: str) -> Any:
        raise ValueError(constant)

    parsed = json.loads(result.to_json(), parse_constant=refuse)
    assert parsed["condition_statuses"][0]["details"]["worst"] is None


def test_a_result_with_non_finite_values_is_written_as_strict_json() -> None:
    """Writing a run's result never raises on an inf or a NaN, at any depth:
    each is null, as strict JSON has none."""
    import json

    from autoware_carla_scenario.conditions.base import ConditionStatus
    from autoware_carla_scenario.failure import Failure, FailureCategory

    result = ScenarioResult(
        passed=False,
        message="",
        elapsed_seconds=0.1,
        condition_statuses=[
            ConditionStatus(
                "fail[0](x)",
                True,
                "",
                details={
                    "gap": math.nan,
                    "ttc": math.inf,
                    "nested": {
                        "low": -math.inf,
                        "series": [1.0, math.inf, (math.nan,)],
                    },
                    "ok": 2.5,
                    "count": 3,
                    "flag": True,
                },
            )
        ],
        failure=Failure("fail[0](x)", FailureCategory.SAFETY_MARGIN, math.nan, ""),
    )

    def refuse(constant: str) -> Any:
        raise ValueError(constant)

    parsed = json.loads(result.to_json(), parse_constant=refuse)
    details = parsed["condition_statuses"][0]["details"]
    assert details == {
        "gap": None,
        "ttc": None,
        "nested": {"low": None, "series": [1.0, None, [None]]},
        "ok": 2.5,
        "count": 3,
        "flag": True,
    }
    assert parsed["failure"]["at"] is None
    # The result itself is left as it is.
    assert math.isinf(result.condition_statuses[0].details["ttc"])
    # Asked for, the non-finite values are written as they are.
    assert "Infinity" in result.to_json(allow_nan=True)


class _BrokenRoad(_Road):
    """A map that raises when asked about a place at x >= *from_x*."""

    def __init__(self, lanes: list[_Lane], from_x: float) -> None:
        super().__init__(lanes)
        self.from_x = from_x

    def get_waypoint(
        self, location: Any, project_to_road: bool = True, lane_type: int = 2
    ) -> Optional[_Waypoint]:
        if location.x >= self.from_x:
            raise RuntimeError("map gone")
        return super().get_waypoint(location, project_to_road, lane_type)


def _frames_along(xs: list[float]) -> list[Any]:
    recorder = FrameRecorder()
    for i, x in enumerate(xs):
        recorder.record(_world(at=(x, 0.0)), i * 0.1, None)  # type: ignore[arg-type]
    return recorder.frames


def test_a_world_metric_that_raises_in_every_frame_fails_the_evaluation(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Rather than read nothing, and a fail condition on it pass the run."""
    from autoware_carla_scenario.metric_batch import MetricEvaluationError

    broken = _BrokenRoad(_TWO_WAY.lanes, from_x=-math.inf)
    with pytest.raises(MetricEvaluationError) as info:
        evaluate_metrics(_frames_along([0.0, 1.0, 2.0]), broken, [OFFROAD, WRONG_LANE])
    message = str(info.value)
    assert "offroad (failed: RuntimeError: map gone)" in message
    assert "wrong_lane (failed: RuntimeError: map gone)" in message
    assert "every frame evaluated (3)" in message
    # The first exception of each, logged with its traceback.
    logged = [r for r in caplog.records if "reads nothing" in r.getMessage()]
    assert len(logged) == 2
    assert all(r.exc_info is not None for r in logged)


def _frames_with_one_egoless(xs: list[float]) -> list[Any]:
    """Frames of the ego at each of *xs*, and, after the first, one in which
    the ego is missing (the runner logs "ego actor NOT FOUND" and records
    on)."""
    recorder = FrameRecorder()
    t = 0.0
    for i, x in enumerate(xs):
        recorder.record(_world(at=(x, 0.0)), t, None)  # type: ignore[arg-type]
        t += 0.1
        if i == 0:
            egoless = _World([_car(2, (30.0, 0.0))], _TWO_WAY)
            recorder.record(egoless, t, None)  # type: ignore[arg-type]
            t += 0.1
    return recorder.frames


def test_a_world_metric_that_raises_in_every_ego_frame_fails_despite_an_egoless_one() -> (
    None
):
    """#3825: a frame without an ego, in which the metric reads nothing
    without raising, is not one it was evaluated in."""
    from autoware_carla_scenario.metric_batch import MetricEvaluationError

    broken = _BrokenRoad(_TWO_WAY.lanes, from_x=-math.inf)
    frames = _frames_with_one_egoless([0.0, 1.0])
    assert [frame.ego_pose() is not None for frame in frames] == [True, False, True]
    with pytest.raises(MetricEvaluationError) as info:
        evaluate_metrics(frames, broken, [OFFROAD])
    message = str(info.value)
    assert "offroad (failed: RuntimeError: map gone)" in message
    assert "every frame evaluated (2)" in message


def test_a_world_metric_that_reads_in_the_ego_frames_passes_an_egoless_one() -> None:
    series = evaluate_metrics(_frames_with_one_egoless([0.0, 1.0]), _TWO_WAY, [OFFROAD])
    assert series[OFFROAD].values == [0.0, None, 0.0]


def test_a_world_metric_that_raises_in_some_frames_reads_nothing_there() -> None:
    broken = _BrokenRoad(_TWO_WAY.lanes, from_x=5.0)
    series = evaluate_metrics(_frames_along([0.0, 10.0, 1.0]), broken, [OFFROAD])
    assert series[OFFROAD].values == [0.0, None, 0.0]


def _old_replay(frames: list[Any], road: Any, keys: list[str]) -> dict[str, list[Any]]:
    """The replay as it was before #2224: on the module's shared motion."""
    from autoware_carla_scenario.metric_batch import ReplayWorld
    from autoware_carla_scenario.metric_frames import _not_nan
    from autoware_carla_scenario.metrics import set_importance_sampling_weight

    world = ReplayWorld(road)
    values: dict[str, list[Any]] = {key: [] for key in keys}
    reset_ego_motion()
    try:
        for frame in frames:
            world.show(frame)
            set_importance_sampling_weight(frame.weight)
            track_ego_motion(world, frame.t)  # type: ignore[arg-type]
            for key in keys:
                values[key].append(_not_nan(read_metric(key, world)))  # type: ignore[arg-type]
    finally:
        reset_ego_motion()
        set_importance_sampling_weight(None)
    return values


def test_the_replay_keeps_the_live_progress_and_reads_as_it_did() -> None:
    # A live run: the ego drove, then stalled.
    _drive_at(lambda t: 10.0 if t <= 1.0 + 1e-9 else 0.0, 6.0)
    live = metrics.ego_progress()
    assert live is not None
    # Its frames: a weave, steering and indicators, a weight.
    recorder = FrameRecorder()
    world = _world(_car(2, (12.0, 3.5)))
    ego = world._actors[0]
    across = _weave(0.4, 0.5)
    for i in range(round(4.0 / _DT) + 1):
        t = i * _DT
        ego.velocity = _v(10.0, across(t))
        ego.steer = 0.1 * math.sin(t * 3.0)
        ego.lights = _LEFT if 1.0 <= t < 2.0 else 0
        world.frame = next(_FRAMES)
        recorder.record(world, t, 0.5 + 0.1 * i)  # type: ignore[arg-type]
    # Not the route metrics, which read a route (test_reference_route.py).
    keys = [
        k
        for k in BUILT_IN_METRICS
        if k not in metrics.COMMONROAD_METRICS and k not in metrics.ROUTE_METRICS
    ]

    try:
        replayed = evaluate_metrics(recorder.frames, _TWO_WAY, keys)
        # The run's progress, for a failure out of time, is still the run's.
        assert metrics.ego_progress() == live
    finally:
        reset_ego_progress()
    expected = _old_replay(recorder.frames, _TWO_WAY, keys)
    for key in keys:
        assert replayed[key].values == expected[key], key
    assert any(v for v in replayed[LATERAL_REVERSALS].values)
    assert replayed["importance_sampling_weight"].values[-1] == pytest.approx(8.5)
    assert read_metric("importance_sampling_weight", world) is None  # type: ignore[arg-type]


def test_judging_the_metrics_keeps_the_progress_a_timeout_reads() -> None:
    from autoware_carla_scenario.failure import STALLED, FailureCategory
    from autoware_carla_scenario.scenario_runner import _failure

    _drive_at(lambda t: 10.0 if t <= 1.0 + 1e-9 else 0.0, 6.0)
    try:
        _judged_run(
            MetricCondition(COLLISION_AT_FAULT, label="hit"),
            result=ScenarioResult(passed=False, message="late", elapsed_seconds=6.0),
            worlds=_hit_at_two(),
            ended_by_condition=True,
        )
        failure = _failure("fail[0](late)", FailureCategory.PROGRESS, 6.0, "late", [])
    finally:
        reset_ego_progress()

    assert failure.detail == STALLED


@pytest.fixture
def another_map_held() -> Any:
    """MapManager holding a map of one lane, as a run's leaves it."""
    from autoware_carla_scenario.coordinate.map_manager import MapManager

    saved = MapManager._instance
    MapManager.reset()
    MapManager.get_instance()._carla_map = _ONE_LANE  # type: ignore[assignment]
    yield
    MapManager._instance = saved


def test_the_world_metrics_are_read_on_the_map_given(another_map_held: Any) -> None:
    # On the lane to the right of the ego's: on the road of two lanes, off
    # the road of one.
    recorder = FrameRecorder()
    recorder.record(_world(at=(0.0, 3.5)), 0.0, None)  # type: ignore[arg-type]
    keys = [OFFROAD, MIN_DISTANCE_TO_LANE_BOUNDARY_M]

    on_two = evaluate_metrics(recorder.frames, _TWO_WAY, keys)
    on_one = evaluate_metrics(recorder.frames, _ONE_LANE, keys)

    assert on_two[OFFROAD].values == [0.0]
    assert on_one[OFFROAD].values == [1.0]
    assert (
        on_two[MIN_DISTANCE_TO_LANE_BOUNDARY_M].values
        != on_one[MIN_DISTANCE_TO_LANE_BOUNDARY_M].values
    )


def test_a_replay_that_fails_leaves_the_module_as_it_found_it() -> None:
    """The ego's motion and the weight are put back, and the replay's world
    and map let go, however the replay ends."""
    from autoware_carla_scenario.metric_batch import MetricEvaluationError

    motion = metrics._MOTION[0]
    metrics.set_importance_sampling_weight(0.25)
    try:
        broken = _BrokenRoad(_TWO_WAY.lanes, from_x=-math.inf)
        with pytest.raises(MetricEvaluationError):
            evaluate_metrics(_frames_along([0.0, 1.0]), broken, [OFFROAD])
        assert metrics._MOTION[0] is motion
        assert metrics._RUN["weight"] == 0.25
        assert metrics._CACHE.world is None
        assert metrics._CACHE.carla_map is None
    finally:
        metrics.set_importance_sampling_weight(None)


# ---------------------------------------------------------------------------
# Not judged (#2436)
# ---------------------------------------------------------------------------


def test_a_metric_condition_not_judged_says_so_and_leaves_the_verdict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the heavy metrics off, a condition on one is not judged: the run's
    verdict stands, and its status says why rather than "judged after the
    run"."""
    import json

    from autoware_carla_scenario.commonroad import session as cr_session
    from autoware_carla_scenario.conditions import ScenarioResult

    settings = cr_session.CommonRoadSettings(heavy_metrics=False)
    monkeypatch.setattr(cr_session, "commonroad_settings", lambda: settings)
    ttr = MetricCondition(
        metrics.CRIME_TTR_S, ComparisonRule.LESS_THAN, 1.0, label="ttr"
    )
    passed = ScenarioResult(passed=True, message="done", elapsed_seconds=3.0)
    result = _judged_run(
        ttr, result=passed, worlds=_hit_at_two(), ended_by_condition=True
    )

    assert result is passed and result.passed
    (status,) = result.condition_statuses
    assert status.label == "fail[0](ttr)"
    assert not status.satisfied
    assert status.message == "not judged: heavy metrics off"
    assert status.details["judged"] is False
    assert status.details["reason"] == "heavy metrics off"
    assert "ng_seconds" not in status.details
    written = json.loads(result.to_json())["condition_statuses"][0]
    assert written["details"]["judged"] is False
    assert written["message"] == "not judged: heavy metrics off"


def test_a_skipped_condition_is_not_among_a_failures_other_conditions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autoware_carla_scenario.commonroad import session as cr_session
    from autoware_carla_scenario.conditions import ScenarioResult

    settings = cr_session.CommonRoadSettings(heavy_metrics=False)
    monkeypatch.setattr(cr_session, "commonroad_settings", lambda: settings)
    passed = ScenarioResult(passed=True, message="done", elapsed_seconds=3.0)
    result = _judged_run(
        MetricCondition(
            metrics.CRIME_TTR_S, ComparisonRule.LESS_THAN, 1.0, label="ttr"
        ),
        MetricCondition(COLLISION_AT_FAULT, label="hit"),
        result=passed,
        worlds=_hit_at_two(),
        ended_by_condition=True,
    )

    assert not result.passed
    assert result.failure.condition == "fail[1](hit)"
    assert result.failure.also_triggered == []
    statuses = {s.label: s for s in result.condition_statuses}
    assert statuses["fail[0](ttr)"].message == "not judged: heavy metrics off"
    assert statuses["fail[1](hit)"].satisfied


def test_no_recorded_frame_judges_no_metric_condition() -> None:
    """A run that recorded no frame does not hold its metric conditions with
    no NG time: they are not judged, and the run's verdict stands."""
    from autoware_carla_scenario.conditions import ScenarioResult
    from autoware_carla_scenario.scenario_runner import _judge_metrics

    scenario = _Scenario(
        EgoConfig(vehicle_type="vehicle.x", spawn_location=SpawnPointIndex(0))
    )
    scenario.register_fail_condition(MetricCondition(COLLISION_AT_FAULT, label="hit"))
    passed = ScenarioResult(passed=True, message="done", elapsed_seconds=0.0)
    log = _Log()
    result = _judge_metrics(
        scenario,
        FrameRecorder(),
        _world(),  # type: ignore[arg-type]
        passed,
        "test",
        log,
        ended_by_condition=False,
    )

    assert result is passed and result.passed
    (status,) = result.condition_statuses
    assert status.message == "not judged: no frame recorded"
    assert status.details["judged"] is False
    assert status.details["reason"] == "no frame recorded"
    assert "ng_seconds" not in status.details
    assert log.metrics == [] and log.conditions == []


def test_an_empty_series_judges_nothing() -> None:
    condition = MetricCondition(COLLISION_AT_FAULT, label="hit")
    assert condition.judge([], [], None) is None
    details = condition.get_details()
    assert details["judged"] is False
    assert details["reason"] == "no frame recorded"
    assert "ng_seconds" not in details
    # A later judgement, or a reset, forgets it.
    condition.judge([0.0], [0.0], 0.1)
    assert "judged" not in condition.get_details()
    condition.mark_not_judged("heavy metrics off")
    condition.reset()
    assert "judged" not in condition.get_details()


def test_the_worst_of_an_equal_to_rule_is_the_closest_to_its_threshold() -> None:
    condition = MetricCondition(
        MIN_DISTANCE_TO_OBSTACLE_M,
        ComparisonRule.EQUAL_TO,
        2.0,
        tolerance=0.5,
        label="at 2 m",
    )
    verdict = condition.judge([0.0, 0.1, 0.2, 0.3], [1.6, 2.4, 2.05, 1.8], 0.4)
    assert verdict is not None
    assert condition.get_details()["worst"] == 2.05


# ---------------------------------------------------------------------------
# Recorded, not judged (metrics.record)
# ---------------------------------------------------------------------------


def _recorded_run(
    *conditions: Any,
    record: list[str],
    result: Any,
    worlds: list[tuple[float, _World]],
    trajectory: Any,
) -> Any:
    """*result* judged as :func:`_judged_run` judges it, the scenario
    recording *record* (``metrics.record``) besides; the frames are recorded
    by the recorder the runner would pick for it."""
    from autoware_carla_scenario.scenario_runner import (
        _judge_metrics,
        _metric_recorder,
    )

    scenario = _Scenario(
        EgoConfig(vehicle_type="vehicle.x", spawn_location=SpawnPointIndex(0))
    )
    for condition in conditions:
        scenario.register_fail_condition(condition)
    scenario._recorded_metrics = list(record)
    recorder = _metric_recorder(scenario)
    assert recorder is not None
    for t, world in worlds:
        recorder.record(world, t, None)  # type: ignore[arg-type]
    return _judge_metrics(
        scenario,
        recorder,
        worlds[-1][1],
        result,
        "test",
        trajectory,
        ended_by_condition=True,
    )


def test_no_condition_and_nothing_recorded_records_no_frame() -> None:
    from autoware_carla_scenario.scenario_runner import _metric_recorder

    scenario = _Scenario(
        EgoConfig(vehicle_type="vehicle.x", spawn_location=SpawnPointIndex(0))
    )
    assert _metric_recorder(scenario) is None
    scenario._recorded_metrics = [OFFROAD]
    assert _metric_recorder(scenario) is not None


def test_recorded_metrics_go_into_the_log_without_judging_the_run() -> None:
    from autoware_carla_scenario.conditions import ScenarioResult

    log = _Log()
    passed = ScenarioResult(passed=True, message="done", elapsed_seconds=3.0)
    result = _recorded_run(
        record=[COLLISION_ANY, COLLISION_AT_FAULT, OFFROAD],
        result=passed,
        worlds=_hit_at_two(),
        trajectory=log,
    )

    # The ego hit the car at 2 s, and the run still passed: nothing judged it.
    assert result is passed and result.passed
    assert [(t, values) for _, t, values in log.metrics] == [
        (t, {COLLISION_ANY: hit, COLLISION_AT_FAULT: hit, OFFROAD: False})
        for t, hit in ((0.0, False), (1.0, False), (2.0, True), (3.0, True))
    ]
    assert log.conditions == []


def test_recorded_metrics_are_written_beside_the_judged_ones() -> None:
    from autoware_carla_scenario.conditions import ScenarioResult

    log = _Log()
    passed = ScenarioResult(passed=True, message="done", elapsed_seconds=3.0)
    result = _recorded_run(
        MetricCondition(COLLISION_AT_FAULT, label="hit"),
        # One the condition reads too, which is computed once.
        record=[OFFROAD, COLLISION_AT_FAULT],
        result=passed,
        worlds=_hit_at_two(),
        trajectory=log,
    )

    # The verdict is the condition's, as without recording.
    assert not result.passed
    assert result.failure.condition == "fail[0](hit)"
    assert [values for _, _, values in log.metrics] == [
        {COLLISION_AT_FAULT: hit, OFFROAD: False} for hit in (False, False, True, True)
    ]
    # Only the judged condition's NG frames.
    assert [(t, label, ng) for _, t, _, _, label, ng in log.conditions] == [
        (0.0, "hit", False),
        (2.0, "hit", True),
    ]


def test_a_recorded_metric_that_cannot_be_computed_is_left_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A heavy metric with the heavy metrics off, a route metric without a
    route, one that raises: each is left out, the others recorded, and the
    run's verdict stands."""
    import dataclasses

    from autoware_carla_scenario.commonroad import session as cr_session
    from autoware_carla_scenario.conditions import ScenarioResult
    from autoware_carla_scenario.metrics import BUILT_IN_METRICS

    settings = cr_session.CommonRoadSettings(heavy_metrics=False)
    monkeypatch.setattr(cr_session, "commonroad_settings", lambda: settings)

    def raising(world: Any) -> Optional[float]:
        raise RuntimeError("no lane")

    monkeypatch.setitem(
        BUILT_IN_METRICS,
        WRONG_LANE,
        dataclasses.replace(BUILT_IN_METRICS[WRONG_LANE], read=raising),
    )
    log = _Log()
    passed = ScenarioResult(passed=True, message="done", elapsed_seconds=3.0)
    result = _recorded_run(
        record=[metrics.CRIME_TTR_S, metrics.PROGRESS, WRONG_LANE, OFFROAD],
        result=passed,
        worlds=_hit_at_two(),
        trajectory=log,
    )

    assert result is passed and result.passed
    assert [values for _, _, values in log.metrics] == [{OFFROAD: False}] * 4


def test_nothing_is_recorded_without_a_frame() -> None:
    from autoware_carla_scenario.conditions import ScenarioResult
    from autoware_carla_scenario.scenario_runner import _judge_metrics

    scenario = _Scenario(
        EgoConfig(vehicle_type="vehicle.x", spawn_location=SpawnPointIndex(0))
    )
    scenario._recorded_metrics = [OFFROAD]
    passed = ScenarioResult(passed=True, message="done", elapsed_seconds=0.0)
    log = _Log()
    result = _judge_metrics(
        scenario,
        FrameRecorder(),
        _world(),  # type: ignore[arg-type]
        passed,
        "test",
        log,
        ended_by_condition=False,
    )
    assert result.passed
    assert log.metrics == []


@pytest.mark.parametrize("block", [None, {}, {"record": None}, {"record": []}])
def test_metrics_record_is_empty_by_default(block: Any) -> None:
    from omegaconf import OmegaConf

    from autoware_carla_scenario.examples.run import metrics_record

    assert metrics_record(OmegaConf.create({})) == []
    assert metrics_record(OmegaConf.create({"metrics": block})) == []


def test_metrics_record_names_the_metrics_each_once() -> None:
    from omegaconf import OmegaConf

    from autoware_carla_scenario.examples.run import (
        add_recorded_metrics,
        metrics_record,
    )

    cfg = OmegaConf.create(
        {"metrics": {"record": [OFFROAD, COLLISION_ANY, OFFROAD, COLLISION_AT_FAULT]}}
    )
    assert metrics_record(cfg) == [OFFROAD, COLLISION_ANY, COLLISION_AT_FAULT]
    scenario = _Scenario(
        EgoConfig(vehicle_type="vehicle.x", spawn_location=SpawnPointIndex(0))
    )
    assert scenario._recorded_metrics == []
    add_recorded_metrics(cfg, scenario)
    assert scenario._recorded_metrics == [OFFROAD, COLLISION_ANY, COLLISION_AT_FAULT]


@pytest.mark.parametrize(
    ("record", "match"),
    [
        (OFFROAD, r"^metrics\.record must be a list, not str 'offroad'"),
        ({"a": 1}, r"^metrics\.record must be a list"),
        (["vehicle_ahead_gap_m"], r"^metrics\.record: 'vehicle_ahead_gap_m' is not"),
        ([True], r"^metrics\.record"),
    ],
)
def test_metrics_record_refuses_what_is_no_list_of_metrics(
    record: Any, match: str
) -> None:
    from omegaconf import OmegaConf

    from autoware_carla_scenario.examples.run import metrics_record

    with pytest.raises(ValueError, match=match):
        metrics_record(OmegaConf.create({"metrics": {"record": record}}))


def test_a_best_effort_commonroad_metric_whose_workers_fail_is_left_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autoware_carla_scenario.commonroad import session as cr_session
    from autoware_carla_scenario.metric_batch import evaluate_metrics

    def failing(
        frames: Any, carla_map: Any, keys: list[str], *, best_effort: bool = False
    ) -> Any:
        raise cr_session.CommonRoadWorkerError("worker exited")

    monkeypatch.setattr(cr_session, "evaluate_commonroad", failing)
    recorder = FrameRecorder()
    for t, world in _hit_at_two():
        recorder.record(world, t, None)  # type: ignore[arg-type]
    road = _hit_at_two()[0][1].get_map()

    series = evaluate_metrics(
        recorder.frames,
        road,
        [OFFROAD, metrics.CRIME_TTC_S],
        best_effort=[metrics.CRIME_TTC_S],
    )
    assert list(series) == [OFFROAD]
    with pytest.raises(cr_session.CommonRoadWorkerError):
        evaluate_metrics(recorder.frames, road, [metrics.CRIME_TTC_S])
