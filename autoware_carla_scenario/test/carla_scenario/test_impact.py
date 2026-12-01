"""Impact measurements (:mod:`autoware_carla_scenario.impact`) and the impact
metrics read off a run's replayed frames.

The ego is a car 4.6 m by 2 m centred on the origin, heading +x unless a test
turns it; CARLA's frame is left-handed, so its right is +y.
"""

from __future__ import annotations

import math
from typing import Any, Optional

import pytest

from autoware_carla_scenario import ComparisonRule, MetricCondition
from autoware_carla_scenario.impact import measure_impact
from autoware_carla_scenario.metric_batch import FrameRecorder, evaluate_metrics
from autoware_carla_scenario.metrics import (
    BUILT_IN_METRICS,
    IMPACT_FACE,
    IMPACT_FACE_FRONT,
    IMPACT_FACE_LEFT,
    IMPACT_FACE_REAR,
    IMPACT_FACE_RIGHT,
    IMPACT_LOCATION_PCT,
    IMPACT_SPEED_KMH,
    RELATIVE_IMPACT_SPEED_KMH,
    SPEED_REDUCTION_KMH,
    _FAILURE_CATEGORIES,
    read_metric,
)
from autoware_carla_scenario.failure import FailureCategory
from autoware_carla_scenario.utils.polygon import oriented_box

from .test_metrics import _TWO_WAY, _Actor, _car, _v, _world

_KEYS = [
    IMPACT_SPEED_KMH,
    RELATIVE_IMPACT_SPEED_KMH,
    SPEED_REDUCTION_KMH,
    IMPACT_LOCATION_PCT,
    IMPACT_FACE,
]

#: The ego's box: 4.6 m by 2 m at the origin, heading +x.
_EGO = oriented_box(0.0, 0.0, 0.0, 2.3, 1.0)


def _box(
    x: float, y: float, yaw_deg: float = 0.0, half: tuple[float, float] = (2.3, 1.0)
) -> Any:
    return oriented_box(x, y, math.radians(yaw_deg), half[0], half[1])


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------


class TestLocation:
    def test_a_pedestrian_on_the_bumper_s_centre_is_at_50_percent(self) -> None:
        found = measure_impact(
            _EGO, 0.0, (10.0, 0.0), _box(2.4, 0.0, half=(0.2, 0.2)), (0.0, 0.0)
        )
        assert found.face == "front"
        assert found.location_pct == pytest.approx(50.0)
        assert found.longitudinal_pct == pytest.approx(100.0)

    def test_the_right_edge_is_0_and_the_left_100(self) -> None:
        # +y is the ego's right (CARLA's left-handed frame): Euro NCAP's
        # nearside, driving on the right.
        right = measure_impact(
            _EGO, 0.0, (10.0, 0.0), _box(2.4, 0.9, half=(0.2, 0.2)), (0.0, 0.0)
        )
        left = measure_impact(
            _EGO, 0.0, (10.0, 0.0), _box(2.4, -0.9, half=(0.2, 0.2)), (0.0, 0.0)
        )
        # The stretch of the bumper inside each box: 0.7..1.0 and -1.0..-0.7.
        assert right.location_pct == pytest.approx((1.0 - 0.85) / 2.0 * 100.0)
        assert left.location_pct == pytest.approx((1.0 + 0.85) / 2.0 * 100.0)
        assert right.contact_y_m == pytest.approx(0.85)

    def test_a_half_overlap_hit_is_the_middle_of_the_overlap(self) -> None:
        # A car ahead, offset 1 m to the right: it covers the bumper from the
        # centre to the right edge.
        found = measure_impact(_EGO, 0.0, (10.0, 0.0), _box(4.5, 1.0), (0.0, 0.0))
        assert found.face == "front"
        assert found.location_pct == pytest.approx(25.0)

    def test_boxes_apart_read_the_nearest_stretch(self) -> None:
        # Square behind a car 0.5 m ahead: the whole bumper is as near.
        found = measure_impact(_EGO, 0.0, (10.0, 0.0), _box(5.1, 0.0), (0.0, 0.0))
        assert found.face == "front"
        assert found.location_pct == pytest.approx(50.0)
        # Offset half a car: the middle of the stretch across from it.
        offset = measure_impact(_EGO, 0.0, (10.0, 0.0), _box(5.1, -1.0), (0.0, 0.0))
        assert offset.location_pct == pytest.approx(75.0)

    def test_a_turned_target_hits_where_its_corner_is(self) -> None:
        # A car turned 45 degrees whose rear corner reaches 5 cm into the
        # bumper, 0.5 m right of its centre.
        hx, hy = 2.3, 1.0
        turn = math.radians(45.0)
        # The corner (-hx, +hy) of the box, turned: its rearmost.
        corner_x = -hx * math.cos(turn) - hy * math.sin(turn)
        corner_y = -hx * math.sin(turn) + hy * math.cos(turn)
        target = oriented_box(2.3 - 0.05 - corner_x, 0.5 - corner_y, turn, hx, hy)
        found = measure_impact(_EGO, 0.0, (10.0, 0.0), target, (0.0, 0.0))
        assert found.face == "front"
        assert found.contact_y_m == pytest.approx(0.5, abs=1e-6)
        assert found.location_pct == pytest.approx(25.0, abs=1e-4)

    def test_the_ego_s_heading_turns_the_frame(self) -> None:
        # The ego heading +y (90 degrees): its front faces +y and, CARLA's
        # frame being left-handed, its right -x.
        ego = oriented_box(0.0, 0.0, math.radians(90.0), 2.3, 1.0)
        target = _box(-0.5, 2.4, half=(0.2, 0.2))
        found = measure_impact(ego, 90.0, (0.0, 10.0), target, (0.0, 0.0))
        assert found.face == "front"
        # Half a metre towards -x is half a metre to its right.
        assert found.contact_y_m == pytest.approx(0.5)
        assert found.location_pct == pytest.approx(25.0)
        assert found.relative_speed_mps == pytest.approx(10.0)

    def test_a_side_hit_is_along_the_length_from_the_rear(self) -> None:
        # A car crossing from the left hits the left side 1 m ahead of the
        # centre.
        found = measure_impact(
            _EGO, 0.0, (10.0, 0.0), _box(1.0, -2.9, 90.0), (0.0, 8.0)
        )
        assert found.face == "left"
        assert found.location_pct == pytest.approx((2.3 + 1.0) / 4.6 * 100.0)
        assert found.lateral_pct == pytest.approx(100.0)

    def test_a_hit_from_behind_is_on_the_rear(self) -> None:
        found = measure_impact(_EGO, 0.0, (5.0, 0.0), _box(-4.5, 0.0), (15.0, 0.0))
        assert found.face == "rear"
        assert found.location_pct == pytest.approx(50.0)
        assert found.longitudinal_pct == pytest.approx(0.0)


class TestFace:
    @pytest.mark.parametrize(
        ("at", "face"),
        [
            ((2.4, 0.0), "front"),
            ((-2.4, 0.0), "rear"),
            ((0.0, -1.1), "left"),
            ((0.0, 1.1), "right"),
            # A front corner: the front.
            ((2.4, 1.1), "front"),
            ((-2.4, -1.1), "rear"),
        ],
    )
    def test_the_face_met(self, at: tuple[float, float], face: str) -> None:
        target = _box(at[0], at[1], half=(0.2, 0.2))
        assert measure_impact(_EGO, 0.0, (0.0, 0.0), target, (0.0, 0.0)).face == face

    @pytest.mark.parametrize(
        ("at", "face"),
        [
            ((3.0, 0.0), "front"),
            ((-3.0, 0.0), "rear"),
            ((0.0, -2.0), "left"),
            ((0.0, 2.0), "right"),
        ],
    )
    def test_the_face_nearest_when_apart(
        self, at: tuple[float, float], face: str
    ) -> None:
        target = _box(at[0], at[1], half=(0.2, 0.2))
        assert measure_impact(_EGO, 0.0, (0.0, 0.0), target, (0.0, 0.0)).face == face

    def test_a_road_user_wholly_inside_the_box_is_on_its_side(self) -> None:
        target = _box(0.5, 0.3, half=(0.1, 0.1))
        assert measure_impact(_EGO, 0.0, (0.0, 0.0), target, (0.0, 0.0)).face == "right"


class TestRelativeSpeed:
    def test_a_lead_going_the_ego_s_way_is_slower_to_hit(self) -> None:
        found = measure_impact(
            _EGO, 0.0, (50 / 3.6, 0.0), _box(4.5, 0.0), (20 / 3.6, 0.0)
        )
        assert found.relative_speed_kmh == pytest.approx(30.0)
        assert found.ego_speed_kmh == pytest.approx(50.0)
        assert found.other_speed_kmh == pytest.approx(20.0)

    def test_one_coming_the_other_way_adds_its_speed(self) -> None:
        found = measure_impact(
            _EGO, 0.0, (50 / 3.6, 0.0), _box(4.5, 0.0, 180.0), (-20 / 3.6, 0.0)
        )
        assert found.relative_speed_kmh == pytest.approx(70.0)

    def test_a_crossing_road_user_adds_nothing_along_the_ego(self) -> None:
        found = measure_impact(
            _EGO, 0.0, (10.0, 0.0), _box(2.4, 0.0, half=(0.2, 0.2)), (0.0, 1.5)
        )
        assert found.relative_speed_mps == pytest.approx(10.0)
        assert found.other_speed_mps == pytest.approx(1.5)

    def test_being_run_into_from_behind_is_negative(self) -> None:
        found = measure_impact(_EGO, 0.0, (5.0, 0.0), _box(-4.5, 0.0), (15.0, 0.0))
        assert found.relative_speed_mps == pytest.approx(-10.0)

    def test_it_is_along_the_ego_s_axis_not_the_world_s(self) -> None:
        ego = oriented_box(0.0, 0.0, math.radians(30.0), 2.3, 1.0)
        yaw = math.radians(30.0)
        velocity = (10.0 * math.cos(yaw), 10.0 * math.sin(yaw))
        target = oriented_box(4.5 * math.cos(yaw), 4.5 * math.sin(yaw), yaw, 2.3, 1.0)
        found = measure_impact(ego, 30.0, velocity, target, (4.0, 0.0))
        assert found.relative_speed_mps == pytest.approx(10.0 - 4.0 * math.cos(yaw))


# ---------------------------------------------------------------------------
# The metrics, from a run's recorded frames
# ---------------------------------------------------------------------------


def _replay(worlds: list[Any]) -> dict[str, list[Optional[float]]]:
    recorder = FrameRecorder()
    for i, world in enumerate(worlds):
        recorder.record(world, i * 0.1, None)  # type: ignore[arg-type]
    series = evaluate_metrics(recorder.frames, _TWO_WAY, _KEYS)
    return {key: series[key].values for key in _KEYS}


def _approach(xs_speeds: list[tuple[float, float]], target: _Actor) -> list[Any]:
    """The ego at each ``(x, speed)`` along +x towards *target*."""
    worlds = []
    for x, speed in xs_speeds:
        world = _world(target, at=(x, 0.0))
        world._actors[0].velocity = _v(speed, 0.0)
        worlds.append(world)
    return worlds


def test_the_impact_metrics_are_built_in() -> None:
    for key in _KEYS:
        assert BUILT_IN_METRICS[key].aggregation == "last"
        assert not BUILT_IN_METRICS[key].boolean
    assert BUILT_IN_METRICS[IMPACT_SPEED_KMH].unit == "km/h"
    assert BUILT_IN_METRICS[IMPACT_LOCATION_PCT].unit == "%"
    assert _FAILURE_CATEGORIES[RELATIVE_IMPACT_SPEED_KMH] is FailureCategory.COLLISION
    assert IMPACT_LOCATION_PCT not in _FAILURE_CATEGORIES


def test_a_braking_ego_hitting_a_stationary_car() -> None:
    target = _car(2, (5.0, 1.0))  # half overlap, on the ego's right
    values = _replay(
        _approach(
            [(-10.0, 15.0), (-6.0, 12.0), (-2.0, 8.0), (0.5, 6.0), (0.8, 2.0)], target
        )
    )
    # Not yet: no impact, no reduction, no location.
    assert values[IMPACT_SPEED_KMH][:3] == [0.0, 0.0, 0.0]
    assert values[SPEED_REDUCTION_KMH][:3] == [None, None, None]
    assert values[IMPACT_LOCATION_PCT][:3] == [None, None, None]
    assert values[IMPACT_FACE][:3] == [None, None, None]
    # The ego's front at 2.8 meets the car's rear at 2.7: the impact at 6 m/s,
    # held to the end though the ego slows on.
    assert values[IMPACT_SPEED_KMH][3:] == pytest.approx([21.6, 21.6])
    assert values[RELATIVE_IMPACT_SPEED_KMH][3:] == pytest.approx([21.6, 21.6])
    assert values[SPEED_REDUCTION_KMH][3:] == pytest.approx([(15.0 - 6.0) * 3.6] * 2)
    assert values[IMPACT_LOCATION_PCT][3:] == pytest.approx([25.0, 25.0])
    assert values[IMPACT_FACE][3:] == [IMPACT_FACE_FRONT, IMPACT_FACE_FRONT]


def test_no_collision_reads_no_impact() -> None:
    target = _car(2, (20.0, 0.0))
    values = _replay(_approach([(-10.0, 15.0), (-5.0, 10.0), (0.0, 0.0)], target))
    assert values[IMPACT_SPEED_KMH] == [0.0, 0.0, 0.0]
    assert values[RELATIVE_IMPACT_SPEED_KMH] == [0.0, 0.0, 0.0]
    assert values[SPEED_REDUCTION_KMH] == [None, None, None]
    assert values[IMPACT_LOCATION_PCT] == [None, None, None]
    assert values[IMPACT_FACE] == [None, None, None]


def test_the_first_impact_is_kept() -> None:
    # Hit from behind, then shunted into the car ahead: the rear first.
    behind = _car(3, (-4.5, 0.0))
    behind.velocity = _v(10.0, 0.0)
    first = _world(behind, _car(2, (10.0, 0.0)))
    first._actors[0].velocity = _v(4.0, 0.0)
    second = _world(_car(2, (4.5, 0.0)), at=(0.0, 0.0))
    second._actors[0].velocity = _v(6.0, 0.0)
    values = _replay([first, second])
    assert values[IMPACT_FACE] == [IMPACT_FACE_REAR, IMPACT_FACE_REAR]
    assert values[RELATIVE_IMPACT_SPEED_KMH] == pytest.approx([-21.6, -21.6])
    assert values[SPEED_REDUCTION_KMH] == pytest.approx([0.0, 0.0])


@pytest.mark.parametrize(
    ("at", "face"),
    [((0.0, -2.0), IMPACT_FACE_LEFT), ((0.0, 2.0), IMPACT_FACE_RIGHT)],
)
def test_a_side_impact_reads_its_side(at: tuple[float, float], face: float) -> None:
    target = _car(2, at, yaw=90.0)
    values = _replay([_world(target)])
    assert values[IMPACT_FACE] == [face]
    assert values[IMPACT_LOCATION_PCT] == pytest.approx([50.0])


def test_a_pedestrian_counts() -> None:
    walker = _Actor(2, "walker.pedestrian.0001", (2.4, -0.5), extent=(0.2, 0.2))
    world = _world(walker)
    world._actors[0].velocity = _v(10.0, 0.0)
    values = _replay([world])
    assert values[IMPACT_FACE] == [IMPACT_FACE_FRONT]
    assert values[IMPACT_LOCATION_PCT] == pytest.approx([75.0])
    assert values[IMPACT_SPEED_KMH] == pytest.approx([36.0])


def test_live_the_impact_metrics_read_nothing() -> None:
    world = _world(_car(2, (4.5, 0.0)))
    for key in _KEYS:
        assert read_metric(key, world) is None  # type: ignore[arg-type]


def test_a_metric_condition_fails_on_a_fast_relative_impact() -> None:
    condition = MetricCondition(
        RELATIVE_IMPACT_SPEED_KMH,
        ComparisonRule.GREATER_THAN,
        10.0,
        label="impact over 10 km/h",
    )
    target = _car(2, (5.0, 0.0))
    recorder = FrameRecorder()
    for i, world in enumerate(_approach([(-10.0, 15.0), (0.5, 6.0)], target)):
        recorder.record(world, i * 0.1, None)  # type: ignore[arg-type]
    series = evaluate_metrics(recorder.frames, _TWO_WAY, [RELATIVE_IMPACT_SPEED_KMH])[
        RELATIVE_IMPACT_SPEED_KMH
    ]
    result = condition.judge(series.times, series.values)
    # Triggered (``passed`` is the trigger's, as for every metric condition):
    # NG from the frame of the impact.
    assert result is not None and result.passed
    assert result.elapsed_seconds == pytest.approx(0.1)
