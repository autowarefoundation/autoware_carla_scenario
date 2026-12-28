"""The route metrics: AlpaSim's ground-truth metrics, against a route the
scenario gives (docs/metrics.md, "Route")."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any, Iterator

import numpy as np
import pytest

from autoware_carla_scenario import metrics
from autoware_carla_scenario.conditions import ComparisonRule, MetricCondition
from autoware_carla_scenario.constants import EGO_ROLE_NAME
from autoware_carla_scenario.metric_batch import evaluate_metrics
from autoware_carla_scenario.metric_frames import ActorFrame, Frame
from autoware_carla_scenario.metrics import (
    BUILT_IN_METRICS,
    DIST_TO_GT_LOCATION,
    DIST_TO_GT_TRAJECTORY,
    GT_DIST_TRAVELED_M,
    PROGRESS,
    PROGRESS_REL,
    ROUTE_METRICS,
    TIMED_ROUTE_METRICS,
    read_metric,
)
from autoware_carla_scenario.reference_route import (
    MapRoute,
    ReferenceRoute,
    RouteReading,
    authored_reference_route,
    route_readings,
)
from autoware_carla_scenario.scenario_base import BaseScenario
from autoware_carla_scenario import EgoConfig, SpawnPointIndex

# ---------------------------------------------------------------------------
# The route
# ---------------------------------------------------------------------------


def test_a_route_holds_floats_and_its_length() -> None:
    route = ReferenceRoute([(0, 0), (3, 4), (3, 10)], times_s=[0, 1, 2])

    assert route.points == ((0.0, 0.0), (3.0, 4.0), (3.0, 10.0))
    assert route.times_s == (0.0, 1.0, 2.0)
    assert route.timed
    assert route.length_m == pytest.approx(11.0)
    assert not ReferenceRoute([(0, 0), (1, 0)]).timed
    # Equal routes are equal: a scenario's conditions share one.
    assert ReferenceRoute([(0, 0), (1, 0)]) == ReferenceRoute([(0.0, 0.0), (1, 0)])


@pytest.mark.parametrize(
    ("points", "times"),
    [
        ([(0.0, 0.0)], None),  # one point
        ([(0.0, 0.0), (0.0, 0.0)], None),  # no length
        ([(0.0, 0.0), (math.nan, 1.0)], None),
        ([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)], None),  # not (x, y)
        ([(0.0, 0.0), (1.0, 0.0)], [0.0]),  # a time short
        ([(0.0, 0.0), (1.0, 0.0)], [1.0, 1.0]),  # not increasing
        ([(0.0, 0.0), (1.0, 0.0)], [0.0, math.inf]),
    ],
)
def test_a_route_that_is_no_route_is_refused(
    points: list[tuple[float, ...]], times: list[float] | None
) -> None:
    with pytest.raises(ValueError, match="ReferenceRoute"):
        ReferenceRoute(points, times)


def test_where_the_route_has_the_ego_is_interpolated_and_held_at_its_ends() -> None:
    route = ReferenceRoute([(0, 0), (10, 0), (10, 10)], times_s=[1, 2, 4])

    assert route.position_at(1.5) == pytest.approx((5.0, 0.0))
    assert route.position_at(3.0) == pytest.approx((10.0, 5.0))
    assert route.position_at(0.0) == pytest.approx((0.0, 0.0))
    assert route.position_at(9.0) == pytest.approx((10.0, 10.0))
    with pytest.raises(ValueError, match="not timed"):
        ReferenceRoute([(0, 0), (1, 0)]).position_at(0.0)


# ---------------------------------------------------------------------------
# The readings
# ---------------------------------------------------------------------------


def _track(
    xs: list[float], y: float = 0.0, dt: float = 1.0
) -> list[tuple[float, float, float] | None]:
    return [(dt * i, x, y) for i, x in enumerate(xs)]


def test_an_ego_on_a_straight_route_reads_its_progress_and_offset() -> None:
    route = ReferenceRoute([(0, 0), (100, 0)])
    readings = route_readings(route, _track([0, 10, 20, 30, 40], y=2.0))

    # Measured from the ego's third frame on.
    assert [r.progress for r in readings[2:]] == pytest.approx([0.2, 0.3, 0.4])
    assert [r.dist_to_gt_trajectory for r in readings[2:]] == pytest.approx([2.0] * 3)
    assert all(r.gt_dist_traveled_m == pytest.approx(100.0) for r in readings)
    # An untimed route reads neither of the timed metrics.
    assert all(
        r.progress_rel is None and r.dist_to_gt_location is None for r in readings
    )


def test_the_first_two_frames_are_given_as_alpasim_gives_them() -> None:
    """GroundTruthScorer measures from its third step: the distances read 0
    before it, progress_rel 1, and progress rises evenly to the third's."""
    route = ReferenceRoute([(0, 0), (100, 0)], times_s=[0, 10])
    readings = route_readings(route, _track([50, 50, 40, 50], y=3.0))

    first, second = readings[0], readings[1]
    assert (first.progress, second.progress) == pytest.approx((0.0, 0.2))
    for reading in (first, second):
        assert reading.dist_to_gt_trajectory == 0.0
        assert reading.dist_to_gt_location == 0.0
        assert reading.progress_rel == 1.0
    assert readings[2].dist_to_gt_trajectory == pytest.approx(3.0)


def test_the_location_is_compared_at_the_frame_s_time() -> None:
    # The route has the ego at x = 10 t; the ego lags 5 m behind, 0 m off.
    route = ReferenceRoute([(0, 0), (100, 0)], times_s=[0, 10])
    readings = route_readings(route, _track([0, 5, 15, 25, 35]))

    assert [r.dist_to_gt_location for r in readings[2:]] == pytest.approx([5.0] * 3)
    assert [r.dist_to_gt_trajectory for r in readings[2:]] == pytest.approx([0.0] * 3)


def test_progress_rel_is_measured_along_the_route_so_far() -> None:
    # The route so far at t = 3 runs to x = 30; the ego at x = 15 is halfway.
    route = ReferenceRoute([(0, 0), (100, 0)], times_s=[0, 10])
    readings = route_readings(route, _track([0, 10, 20, 15]))

    assert readings[2].progress_rel == pytest.approx(1.0)
    assert readings[3].progress_rel == pytest.approx(0.5)
    # Ahead of the route so far, it is at its end.
    ahead = route_readings(route, _track([0, 10, 20, 90]))
    assert ahead[3].progress_rel == pytest.approx(1.0)


def test_progress_rel_reads_nothing_while_the_route_has_not_moved() -> None:
    route = ReferenceRoute([(0, 0), (100, 0)], times_s=[5, 15])
    readings = route_readings(route, _track([0, 0, 0, 0]))

    assert readings[2].progress_rel is None
    assert readings[2].dist_to_gt_location == pytest.approx(0.0)


def test_frames_without_an_ego_read_nothing_and_are_skipped() -> None:
    route = ReferenceRoute([(0, 0), (100, 0)])
    track: list[tuple[float, float, float] | None] = [
        None,
        (1.0, 0.0, 0.0),
        None,
        (3.0, 10.0, 0.0),
        (4.0, 20.0, 1.0),
    ]
    readings = route_readings(route, track)

    assert readings[0] == RouteReading(None, None, None, None, None)
    assert readings[2] == RouteReading(None, None, None, None, None)
    # The ego's third frame is the run's fifth.
    assert readings[4].progress == pytest.approx(0.2)
    assert readings[4].dist_to_gt_trajectory == pytest.approx(1.0)
    assert readings[3].dist_to_gt_trajectory == 0.0


def test_the_readings_match_alpasim_s_shapely_calls() -> None:
    """The projection is shapely's, as GroundTruthScorer calls it."""
    shapely = pytest.importorskip("shapely")
    geometry = shapely.geometry
    route = ReferenceRoute(
        [(0, 0), (20, 0), (30, 10), (30, 30), (10, 40)],
        times_s=[0, 2, 3.5, 5.5, 8],
    )
    xs = [0.0, 3.0, 8.0, 17.0, 26.0, 31.5, 29.0, 27.0, 18.0]
    ys = [0.5, 0.6, 1.0, -1.2, 5.0, 12.0, 22.0, 31.0, 38.0]
    track: list[tuple[float, float, float] | None] = [
        (0.9 * i, x, y) for i, (x, y) in enumerate(zip(xs, ys))
    ]
    readings = route_readings(route, track)

    full = geometry.LineString(route.points)
    expected_at = [route.position_at(0.9 * i) for i in range(len(xs))]
    for i in range(2, len(xs)):
        ego = geometry.Point(xs[i], ys[i])
        so_far = geometry.LineString(expected_at[: i + 1])
        reading = readings[i]
        assert reading.progress == pytest.approx(full.project(ego, normalized=True))
        assert reading.dist_to_gt_trajectory == pytest.approx(full.distance(ego))
        assert reading.dist_to_gt_location == pytest.approx(
            geometry.Point(expected_at[i]).distance(ego)
        )
        assert reading.progress_rel == pytest.approx(
            so_far.project(ego, normalized=True)
        )
        assert reading.gt_dist_traveled_m == pytest.approx(full.length)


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
        # The box's centre 1.4 m ahead of the actor's origin.
        centre=(1.4, 0.0, 0.8),
    )


def _drive(ticks: int = 6, y: float = 0.0) -> list[Frame]:
    """The ego at 10 m/s along +x, a tick every 0.05 s."""
    return [Frame(i, 0.05 * i, None, (_ego(0.5 * i, y),)) for i in range(ticks)]


def test_the_metrics_are_alpasim_s_and_unread_off_a_live_world() -> None:
    assert ROUTE_METRICS == (
        "progress",
        "progress_rel",
        "dist_to_gt_trajectory",
        "dist_to_gt_location",
        "gt_dist_traveled_m",
    )
    assert set(TIMED_ROUTE_METRICS) == {PROGRESS_REL, DIST_TO_GT_LOCATION}
    aggregation = {
        PROGRESS: ("ratio", "last"),
        PROGRESS_REL: ("ratio", "min"),
        DIST_TO_GT_TRAJECTORY: ("m", "max"),
        DIST_TO_GT_LOCATION: ("m", "max"),
        GT_DIST_TRAVELED_M: ("m", "last"),
    }
    for key in ROUTE_METRICS:
        metric = BUILT_IN_METRICS[key]
        assert (metric.unit, metric.aggregation) == aggregation[key]
        assert not metric.boolean
        assert read_metric(key, SimpleNamespace()) is None  # type: ignore[arg-type]


def test_the_ego_is_measured_at_the_centre_of_its_box() -> None:
    frame = Frame(0, 0.0, None, (_ego(10.0, 2.0, yaw=90.0),))

    assert frame.ego_centre() == pytest.approx((10.0, 3.4))
    assert Frame(0, 0.0, None, ()).ego_centre() is None


def test_the_replay_reads_the_route_metrics() -> None:
    # The route has the box's centre at x = 1.4 + 10 t, 0.5 m to its side.
    route = ReferenceRoute([(1.4, 0.5), (101.4, 0.5)], times_s=[0.0, 10.0])

    series = evaluate_metrics(_drive(), None, list(ROUTE_METRICS), route)

    assert series[DIST_TO_GT_TRAJECTORY].values[2:] == pytest.approx([0.5] * 4)
    assert series[DIST_TO_GT_LOCATION].values[2:] == pytest.approx([0.5] * 4)
    assert series[PROGRESS].values[2:] == pytest.approx([0.01, 0.015, 0.02, 0.025])
    assert series[GT_DIST_TRAVELED_M].values == pytest.approx([100.0] * 6)
    assert series[PROGRESS].times == pytest.approx([0.05 * i for i in range(6)])
    for key in ROUTE_METRICS:
        assert metrics._RUN.get(key) is None  # noqa: SLF001


def test_a_route_metric_needs_its_route() -> None:
    with pytest.raises(ValueError, match="need a reference route"):
        evaluate_metrics(_drive(), None, [PROGRESS])
    with pytest.raises(ValueError, match="need a timed reference route"):
        evaluate_metrics(
            _drive(), None, [DIST_TO_GT_LOCATION], ReferenceRoute([(0, 0), (1, 0)])
        )


# ---------------------------------------------------------------------------
# Judging a run on them
# ---------------------------------------------------------------------------


def test_a_condition_on_a_route_metric_is_given_its_route() -> None:
    route = ReferenceRoute([(0, 0), (10, 0)])
    timed = ReferenceRoute([(0, 0), (10, 0)], times_s=[0, 1])

    condition = MetricCondition(
        DIST_TO_GT_TRAJECTORY,
        ComparisonRule.GREATER_THAN,
        1.5,
        reference=route,
        label="left the route",
    )
    assert condition.reference is route
    assert MetricCondition(PROGRESS_REL, reference=timed, label="x").reference is timed
    with pytest.raises(ValueError, match="route metric"):
        MetricCondition(PROGRESS, label="no route")
    with pytest.raises(ValueError, match="timed route"):
        MetricCondition(DIST_TO_GT_LOCATION, reference=route, label="untimed")
    with pytest.raises(ValueError, match="not a route metric"):
        MetricCondition("offroad", reference=route, label="offroad")
    assert MetricCondition("offroad", label="offroad").reference is None


def test_a_condition_on_a_route_metric_fails_the_run_off_the_route() -> None:
    route = ReferenceRoute([(1.4, 0.0), (101.4, 0.0)])
    condition = MetricCondition(
        DIST_TO_GT_TRAJECTORY,
        ComparisonRule.GREATER_THAN,
        1.0,
        reference=route,
        label="left the route",
    )
    on = evaluate_metrics(_drive(y=0.5), None, [DIST_TO_GT_TRAJECTORY], route)
    off = evaluate_metrics(_drive(y=2.0), None, [DIST_TO_GT_TRAJECTORY], route)

    held = on[DIST_TO_GT_TRAJECTORY]
    assert condition.judge(held.times, held.values, 0.3) is None
    strayed = off[DIST_TO_GT_TRAJECTORY]
    verdict = condition.judge(strayed.times, strayed.values, 0.3)
    assert verdict is not None
    assert verdict.elapsed_seconds == pytest.approx(0.1)  # the third frame


class _Scenario(BaseScenario):
    def setup(self) -> None:
        pass

    def is_done(self) -> bool:
        return True


def test_a_scenario_judges_the_ego_against_one_route() -> None:
    scenario = _Scenario(EgoConfig(spawn_location=SpawnPointIndex(0)))
    route = ReferenceRoute([(0, 0), (10, 0)], times_s=[0, 1])
    assert scenario.reference_route() is None

    scenario.register_fail_condition(MetricCondition("offroad", label="offroad"))
    scenario.register_fail_condition(
        MetricCondition(PROGRESS, reference=route, label="progress")
    )
    # An equal route is the same route.
    scenario.register_fail_condition(
        MetricCondition(
            DIST_TO_GT_LOCATION,
            ComparisonRule.GREATER_THAN,
            2.0,
            reference=ReferenceRoute([(0, 0), (10, 0)], times_s=[0, 1]),
            label="late",
        )
    )
    assert scenario.reference_route() == route
    with pytest.raises(ValueError, match="one reference route"):
        scenario.register_fail_condition(
            MetricCondition(
                PROGRESS, reference=ReferenceRoute([(0, 0), (0, 10)]), label="other"
            )
        )


# ---------------------------------------------------------------------------
# A route in the map frame, as the scenario editor gives it
# ---------------------------------------------------------------------------


def _placed_on_a_fake_map(monkeypatch: pytest.MonkeyPatch) -> None:
    """The map frame is CARLA's moved by (100, 200); lanelet N runs along x
    from x = 1000 N, 10 m long, t to its left (+y)."""
    from autoware_carla_scenario.coordinate.poses import Lanelet2Pose
    from autoware_carla_scenario.trajectory import resolve as resolve_module
    from autoware_carla_scenario.trajectory.model import MapPose

    real = resolve_module.resolve_trajectory

    def place(position: Any) -> tuple[float, float, float | None, float | None]:
        if isinstance(position, MapPose):
            return (position.x - 100.0, position.y - 200.0, 0.0, None)
        assert isinstance(position, Lanelet2Pose)
        return (1000.0 * position.lanelet_id + position.s, position.t, 0.0, None)

    monkeypatch.setattr(
        resolve_module,
        "resolve_trajectory",
        lambda trajectory, *a, **k: real(trajectory, resolve=place),
    )
    monkeypatch.setattr(
        "autoware_carla_scenario.coordinate.transform.lanelet_length",
        lambda lanelet_id: 10.0,
    )


def test_a_route_of_map_points_is_placed_on_the_map(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _placed_on_a_fake_map(monkeypatch)
    route = MapRoute(points=((100.0, 200.0), (130.0, 240.0)))

    placed = route.resolve()

    assert not route.timed
    assert placed.points == ((0.0, 0.0), (30.0, 40.0))
    assert placed.times_s is None


def test_a_route_of_lanelets_runs_along_them_timed_by_its_speed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _placed_on_a_fake_map(monkeypatch)
    # 36 km/h is 10 m/s: a 10 m lanelet a second, from 2 s into the run.
    route = MapRoute(
        lanelet_ids=(1,), speed_kmh=36.0, start_s=2.0, lateral_offset_m=0.5
    )

    placed = route.resolve()

    assert route.timed
    assert placed.points[0] == pytest.approx((1000.0, 0.5))
    assert placed.points[-1] == pytest.approx((1010.0, 0.5))
    assert placed.times_s is not None
    assert placed.times_s[0] == pytest.approx(2.0)
    assert placed.times_s[-1] == pytest.approx(3.0)
    untimed = MapRoute(lanelet_ids=(1,))
    assert not untimed.timed
    assert untimed.resolve().times_s is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {},  # neither
        {"points": ((0.0, 0.0), (1.0, 0.0)), "lanelet_ids": (1,)},  # both
        {"points": ((0.0, 0.0),)},  # one point
        {"points": ((0.0, 0.0), (1.0, 0.0)), "speed_kmh": 10.0},  # points timed
        {"lanelet_ids": (1,), "speed_kmh": -1.0},
        {"lanelet_ids": (1,), "start_s": math.nan},
        # int() would read these as 242 and 1 (#3186).
        {"lanelet_ids": (242.7,)},
        {"lanelet_ids": (True,)},
        # Refused now, not after the run by ReferenceRoute (#3285).
        {"points": ((5.0, 5.0), (5.0, 5.0))},
        {"points": ((5.0, 5.0), (5.0, 5.0), (5.0, 5.0))},
        # Not True as 1, nor a string compared with a float (#3285).
        {"lanelet_ids": (1,), "speed_kmh": True},
        {"lanelet_ids": (1,), "start_s": True},
        {"lanelet_ids": (1,), "lateral_offset_m": True},
        {"lanelet_ids": (1,), "speed_kmh": "30"},
        {"lanelet_ids": ("242.5",)},
        {"lanelet_ids": ("x",)},
        {"lanelet_ids": (1,), "speed_kmh": 10**400},
    ],
)
def test_a_map_route_that_is_no_route_is_refused(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="MapRoute"):
        MapRoute(**kwargs)


@pytest.mark.parametrize(
    "points",
    [
        # float() alone read True as 1.0 and "1" as 1.0 (#3949).
        ((True, 0.0), (5.0, 0.0)),
        ((0.0, 0.0), (5.0, np.bool_(False))),
        (("1", "0"), ("5", "0")),
        ((0.0, math.nan), (5.0, 0.0)),
        ((0.0, 0.0), (math.inf, 0.0)),
    ],
)
def test_a_point_that_is_not_a_finite_number_is_refused_naming_it(
    points: tuple[tuple[Any, Any], ...],
) -> None:
    with pytest.raises(ValueError, match=r"MapRoute: point \d [xy]"):
        MapRoute(points=points)
    with pytest.raises(ValueError, match=r"ReferenceRoute: point \d [xy]"):
        ReferenceRoute(points)


@pytest.mark.parametrize("times", [[0.0, True], ["0", "1"], [0.0, math.nan]])
def test_a_time_that_is_not_a_finite_number_is_refused(times: list[Any]) -> None:
    with pytest.raises(ValueError, match=r"ReferenceRoute: time \d"):
        ReferenceRoute([(0.0, 0.0), (1.0, 0.0)], times)


def test_numpy_numbers_are_read_as_points_and_times() -> None:
    points = ((np.float64(0.5), np.int64(0)), (np.float32(5.0), np.int32(2)))
    expected = ((0.5, 0.0), (5.0, 2.0))
    route = MapRoute(points=points)  # type: ignore[arg-type]
    assert route.points == expected
    assert all(type(v) is float for point in route.points for v in point)
    timed = ReferenceRoute(points, [np.float64(0.0), np.int64(1)])  # type: ignore[arg-type,list-item]
    assert timed.points == expected
    assert timed.times_s == (0.0, 1.0)


def test_a_lanelet_id_string_is_read_as_the_whole_number_it_spells() -> None:
    # "242.0" as the docstring says, not int()'s own error (#3285).
    spelled = ("242.0", " 7 ", "+3")
    assert MapRoute(lanelet_ids=spelled).lanelet_ids == (242, 7, 3)  # type: ignore[arg-type]


def test_a_cards_numbers_are_read_as_a_field_spells_them() -> None:
    fields: dict[str, Any] = {
        "speed_kmh": "30",
        "start_s": "",
        "lateral_offset_m": None,
    }
    route = authored_reference_route("lanelets", lanelet_ids=[1], **fields)
    assert route is not None
    assert (route.speed_kmh, route.start_s, route.lateral_offset_m) == (30.0, 0.0, 0.0)
    # float(True) was 1 (#3285).
    with pytest.raises(ValueError, match="reference route: speed_kmh must be a number"):
        authored_reference_route("lanelets", lanelet_ids=[1], speed_kmh=True)
    with pytest.raises(ValueError, match="zero length"):
        authored_reference_route("vertices", "81234.5, 50123.0\n81234.5, 50123.0")


def test_a_condition_takes_a_map_route_and_its_timing() -> None:
    timed = MapRoute(lanelet_ids=(1, 2), speed_kmh=30.0)
    untimed = MapRoute(points=((0.0, 0.0), (1.0, 0.0)))

    condition = MetricCondition(DIST_TO_GT_LOCATION, reference=timed, label="late")
    assert condition.reference is timed
    assert MetricCondition(PROGRESS, reference=untimed, label="x").reference is untimed
    with pytest.raises(ValueError, match="timed route"):
        MetricCondition(PROGRESS_REL, reference=untimed, label="untimed")
    # Equal map routes are the same route to a scenario.
    scenario = _Scenario(EgoConfig(spawn_location=SpawnPointIndex(0)))
    scenario.register_fail_condition(condition)
    scenario.register_fail_condition(
        MetricCondition(
            PROGRESS,
            reference=MapRoute(lanelet_ids=(1, 2), speed_kmh=30.0),
            label="same",
        )
    )
    with pytest.raises(ValueError, match="one reference route"):
        scenario.register_fail_condition(
            MetricCondition(PROGRESS, reference=untimed, label="other")
        )


def test_the_editor_s_route_fields_build_a_map_route() -> None:
    assert authored_reference_route("none") is None
    assert authored_reference_route(
        "vertices", vertices="100, 200\n130, 240, 1.5"
    ) == MapRoute(points=((100.0, 200.0), (130.0, 240.0)))
    assert authored_reference_route(
        "lanelets", lanelet_ids=[3, 4], speed_kmh=20.0, start_s=1.0
    ) == MapRoute(lanelet_ids=(3, 4), speed_kmh=20.0, start_s=1.0)
    with pytest.raises(ValueError, match="unknown route source"):
        authored_reference_route("goal")


def _metric_document(*cards: dict[str, Any]) -> Any:
    from autoware_carla_scenario.authoring.models import ScenarioDocument

    return ScenarioDocument.model_validate(
        {
            "entities": [{"id": "ego", "kind": "ego", "spawn": {"lanelet_id": 242}}],
            "actions": [],
            "assertions": {
                "pass": [{"type": "elapsed_time", "params": {"duration_seconds": 5.0}}],
                "fail": [{"type": "metric", "params": params} for params in cards],
            },
        }
    )


def _route_errors(*cards: dict[str, Any]) -> list[str]:
    from autoware_carla_scenario.authoring.validator import validate_document

    report = validate_document(_metric_document(*cards))
    return [
        f"{issue.path}: {issue.message}"
        for issue in report.errors
        if "route" in issue.path
    ]


_LANELET_ROUTE: dict[str, Any] = {
    "route_source": "lanelets",
    "route_lanelet_ids": [242],
    "route_speed_kmh": 30.0,
}


def test_the_editor_offers_the_route_metrics_with_their_route() -> None:
    from autoware_carla_scenario.authoring import registry

    spec = registry.get_condition_spec("metric")
    assert spec is not None
    offered = {option.value for field in spec.fields for option in field.options}
    assert set(ROUTE_METRICS) <= offered
    names = {field.name for field in spec.fields}
    assert {
        "route_source",
        "route_vertices",
        "route_lanelet_ids",
        "route_speed_kmh",
        "route_start_s",
        "route_lateral_offset_m",
    } <= names


def test_the_validator_accepts_a_route_metric_with_its_route() -> None:
    assert _route_errors({"metric": DIST_TO_GT_LOCATION, **_LANELET_ROUTE}) == []
    assert (
        _route_errors(
            {
                "metric": DIST_TO_GT_TRAJECTORY,
                "route_source": "vertices",
                "route_vertices": "0, 0\n10, 0",
            }
        )
        == []
    )
    assert _route_errors({"metric": "offroad"}) == []


@pytest.mark.parametrize(
    ("card", "field", "words"),
    [
        ({"metric": PROGRESS}, "route_source", "give one"),
        ({"metric": "offroad", **_LANELET_ROUTE}, "route_source", "reads no route"),
        (
            {"metric": PROGRESS, "route_source": "vertices", "route_vertices": "0, 0"},
            "route_vertices",
            "at least two",
        ),
        (
            {
                "metric": PROGRESS,
                "route_source": "vertices",
                "route_vertices": "3, 4\n3, 4",
            },
            "route_vertices",
            "two points apart",
        ),
        (
            {"metric": PROGRESS, "route_source": "lanelets"},
            "route_lanelet_ids",
            "at least one lanelet",
        ),
        (
            {
                "metric": PROGRESS_REL,
                "route_source": "vertices",
                "route_vertices": "0, 0\n10, 0",
            },
            "route_source",
            "timed route",
        ),
        (
            {**_LANELET_ROUTE, "metric": DIST_TO_GT_LOCATION, "route_speed_kmh": 0},
            "route_speed_kmh",
            "above 0",
        ),
    ],
)
def test_the_validator_refuses_what_the_runtime_refuses(
    card: dict[str, Any], field: str, words: str
) -> None:
    errors = _route_errors(card)

    assert len(errors) == 1, errors
    assert f"assertions.fail[0].{field}" in errors[0]
    assert words in errors[0]


def test_the_validator_refuses_a_second_route() -> None:
    same = {"metric": PROGRESS, **_LANELET_ROUTE}
    assert _route_errors({"metric": DIST_TO_GT_LOCATION, **_LANELET_ROUTE}, same) == []

    errors = _route_errors(same, {**same, "route_lanelet_ids": [243]})
    assert len(errors) == 1, errors
    assert "assertions.fail[1].route_source" in errors[0]
    assert "one route" in errors[0]


def test_a_card_builds_its_condition_with_the_route() -> None:
    from autoware_carla_scenario.authoring.builders import instantiate_condition
    from autoware_carla_scenario.authoring.compiler import (
        BuildContext,
        compile_document,
    )

    document = _metric_document({"metric": DIST_TO_GT_LOCATION, **_LANELET_ROUTE})
    built = instantiate_condition(
        compile_document(document).fail_conditions[0], BuildContext(scenario=None)
    )

    assert isinstance(built, MetricCondition)
    assert built.reference == MapRoute(lanelet_ids=(242,), speed_kmh=30.0)


def test_a_whole_lanelet_id_given_as_a_float_is_read() -> None:
    assert MapRoute(lanelet_ids=(242.0,)).lanelet_ids == (242,)  # type: ignore[arg-type]


@pytest.fixture
def fixture_map() -> Iterator[None]:
    """The fixture map (nishishinjuku) loaded through ``MapManager``."""
    from pathlib import Path

    from autoware_carla_scenario.coordinate.map_manager import MapManager

    data = Path(__file__).resolve().parents[3] / "data"
    MapManager.reset()
    mm = MapManager.get_instance()
    mm.initialize(data / "nishishinjuku_carla.xodr", data / "nishishinjuku.osm")
    try:
        yield
    finally:
        # Release lanelet2 objects while the C++ runtime is still valid.
        mm._routing_graph = None
        mm._lanelet_map = None
        mm._road_network = None
        mm._geo_origin = None
        mm._mgrs_offset = None
        MapManager.reset()


@pytest.mark.usefixtures("fixture_map")
def test_a_route_lanelet_the_map_lacks_is_refused_as_unplaceable() -> None:
    """Not lanelet2's own RuntimeError, which the runner did not turn into
    its MetricEvaluationError (#3186)."""
    with pytest.raises(ValueError, match="lanelet 999999 is not on the map"):
        MapRoute(lanelet_ids=(242, 999999), speed_kmh=30.0).resolve()


@pytest.mark.usefixtures("fixture_map")
def test_a_route_lanelet_that_does_not_follow_is_refused_as_unplaceable() -> None:
    """#4363: 243 is the lane beside 242, not after it.  Chained, the route
    jumped from 242's end back to 243's start, 28 m, and ran up the lane
    beside; the runner turns the ValueError into its MetricEvaluationError."""
    with pytest.raises(
        ValueError,
        match=r"^lanelet 243 does not start where lanelet 242 ends "
        r"\(30\.2 m away, 29\.4 m behind its end\)$",
    ):
        MapRoute(lanelet_ids=(242, 243), speed_kmh=36.0).resolve()


@pytest.mark.usefixtures("fixture_map")
def test_a_route_lanelet_the_other_way_is_refused_as_unplaceable() -> None:
    """564 starts where 563 ends, but heads back the way it came."""
    with pytest.raises(
        ValueError, match=r"^lanelet 564 turns back from lanelet 563 \(180 degrees"
    ):
        MapRoute(lanelet_ids=(563, 564), speed_kmh=36.0).resolve()


@pytest.mark.parametrize(
    "lanelets",
    [
        # A crosswalk in two pieces: 607 starts 1.4 m on from 124154's end,
        # 0.6 m aside, and no routing graph links them.
        (124154, 607),
        # 581 follows the 0.56 m connector 543 after 306, left out.
        (306, 581),
        # 60 follows the 1 m connector 542 after 318, left out.
        (318, 60),
        # 456 starts 2.6 m beside where 256 ends: a step to the side, as a
        # lane change, is no jump.
        (256, 456),
    ],
    ids=["crosswalk", "connector-0.56m", "connector-1m", "sideways-2.6m"],
)
@pytest.mark.usefixtures("fixture_map")
def test_a_route_of_lanelets_that_start_where_the_last_ends_is_placed(
    lanelets: tuple[int, int],
) -> None:
    """#4363's check is geometric: lanelets a few metres short of touching
    still join, as master placed them, without a jump."""
    placed = MapRoute(lanelet_ids=lanelets, speed_kmh=5.0).resolve()

    steps = np.hypot(*np.diff(np.asarray(placed.points), axis=0).T)
    assert steps.max() < 3.5


@pytest.mark.usefixtures("fixture_map")
def test_a_route_of_consecutive_lanelets_runs_on_without_a_jump() -> None:
    """242 and on through the junction along 460, which follows it (the
    docs' example): no step between the route's points is a jump."""
    placed = MapRoute(lanelet_ids=(242, 460), speed_kmh=36.0).resolve()

    steps = np.hypot(*np.diff(np.asarray(placed.points), axis=0).T)
    assert steps.max() < 2.5
    assert placed.times_s is not None
    assert placed.times_s[-1] == pytest.approx(steps.sum() / 10.0, rel=0.05)
