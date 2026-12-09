"""The route metrics: AlpaSim's ground-truth metrics, against a route the
scenario gives (docs/metrics.md, "Route")."""

from __future__ import annotations

import math
from types import SimpleNamespace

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
    ReferenceRoute,
    RouteReading,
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
