"""Impact measurements (:mod:`autoware_carla_scenario.impact`) and the impact
metrics read off a run's replayed frames.

The ego is a car 4.6 m by 2 m centred on the origin, heading +x unless a test
turns it; CARLA's frame is left-handed, so its right is +y.
"""

from __future__ import annotations

import math
import random
from typing import Any, Optional

import pytest

from autoware_carla_scenario import ComparisonRule, MetricCondition
from autoware_carla_scenario import impact
from autoware_carla_scenario.constants import FIXED_DELTA_SECONDS
from autoware_carla_scenario.impact import (
    CONTACT_DEPTH_M,
    CONTACT_WINDOW_SLACK_S,
    MAX_POSE_SPAN_S,
    contact_window_s,
    first_contact,
    measure_impact,
    moving_velocity,
    pose_velocity,
    sweep_to_contact,
)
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
from autoware_carla_scenario.utils.polygon import box_distance, oriented_box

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

    @pytest.mark.parametrize(
        ("at", "face", "contact", "location"),
        [
            # 5 cm behind the bumper, 0.5 m right of the centre line.
            ((2.25, 0.5), "front", (2.3, 0.5), 25.0),
            ((-2.25, -0.5), "rear", (-2.3, -0.5), 75.0),
            # 10 cm inside the right side, 0.5 m ahead of the centre.
            ((0.5, 0.9), "right", (0.5, 1.0), (0.5 + 2.3) / 4.6 * 100.0),
            # Mid-length, nearer the right side than the left.
            ((0.5, 0.3), "right", (0.5, 1.0), (0.5 + 2.3) / 4.6 * 100.0),
        ],
    )
    @pytest.mark.parametrize("half", [0.0, 0.03])
    def test_a_road_user_wholly_inside_the_box_is_on_the_face_nearest(
        self,
        at: tuple[float, float],
        face: str,
        contact: tuple[float, float],
        location: float,
        half: float,
    ) -> None:
        # Met already, a point or a small box (#3746): not the side it is
        # towards, but the face nearest it.
        target = _box(at[0], at[1], half=(half, half))
        found = measure_impact(_EGO, 0.0, (0.0, 0.0), target, (0.0, 0.0))
        assert found.face == face
        assert (found.contact_x_m, found.contact_y_m) == pytest.approx(contact)
        assert found.location_pct == pytest.approx(location)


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
# First contact: measured from the frame before the impact
# ---------------------------------------------------------------------------

#: A Euro NCAP target car's half length and half width (a GVT, 4.4 m by 1.8
#: m), narrower than the ego.
_GVT = (2.2, 0.9)


def _gvt_ahead(cell_pct: float, gap: float, yaw_deg: float = 0.0) -> Any:
    """A target car ahead of the ego, square behind it but for *yaw_deg*,
    its rear *gap* m off the ego's bumper, its rear centre at Euro NCAP's
    impact location *cell_pct* of the ego's width (0 its right edge, +1 m
    in y; 100 its left)."""
    y = 1.0 - cell_pct / 100.0 * 2.0
    return _box(2.3 + gap + _GVT[0], y, yaw_deg, half=_GVT)


class TestSweep:
    def test_a_gap_closed_at_the_relative_speed(self) -> None:
        # 1 m between the bumper and the car's rear, closed at 10 m/s.
        swept = sweep_to_contact(_EGO, (10.0, 0.0), _gvt_ahead(50.0, 1.0), (0.0, 0.0))
        assert swept is not None
        assert swept[0] == pytest.approx(0.1)
        # They pass through each other after 1 + 4.6 + 4.4 m.
        assert swept[1] == pytest.approx(1.0)

    def test_only_the_relative_motion_counts(self) -> None:
        swept = sweep_to_contact(_EGO, (15.0, 0.0), _gvt_ahead(50.0, 1.0), (5.0, 0.0))
        assert swept is not None
        assert swept[0] == pytest.approx(0.1)

    def test_boxes_already_overlapping_entered_in_the_past(self) -> None:
        swept = sweep_to_contact(_EGO, (10.0, 0.0), _gvt_ahead(50.0, -0.2), (0.0, 0.0))
        assert swept is not None
        assert swept[0] == pytest.approx(-0.02)

    def test_boxes_moving_apart_met_only_in_the_past(self) -> None:
        swept = sweep_to_contact(_EGO, (-1.0, 0.0), _gvt_ahead(50.0, 1.0), (0.0, 0.0))
        assert swept is not None and swept[1] < 0.0
        assert (
            first_contact(_EGO, 0.0, (-1.0, 0.0), _gvt_ahead(50.0, 1.0), (0.0, 0.0))
            is None
        )

    def test_boxes_that_never_meet(self) -> None:
        # Abreast, and side by side at one speed.
        assert sweep_to_contact(_EGO, (10.0, 0.0), _box(10.0, 3.0), (0.0, 0.0)) is None
        assert sweep_to_contact(_EGO, (10.0, 0.0), _box(0.0, 3.0), (10.0, 0.0)) is None


class TestContactWindow:
    def test_the_window_is_the_span_to_the_impact_frame(self) -> None:
        assert contact_window_s(0.1) == pytest.approx(0.1 + CONTACT_WINDOW_SLACK_S)

    @pytest.mark.parametrize("span", [None, 0.0, -0.05])
    def test_an_unknown_span_is_one_tick(self, span: Optional[float]) -> None:
        assert contact_window_s(span) == pytest.approx(
            FIXED_DELTA_SECONDS + CONTACT_WINDOW_SLACK_S
        )

    def test_a_touch_further_on_than_the_window_is_not_found(self) -> None:
        # Behind on the left, 0.3 m apart across, drifting in at 0.1 m/s: the
        # boxes would meet only 3 s on.
        other = _box(-3.0, -2.3)
        far = first_contact(_EGO, 0.0, (0.0, 0.0), other, (2.0, 0.1))
        assert far is not None and far.contact_time_s == pytest.approx(3.0)
        within = contact_window_s(0.05)
        assert (
            first_contact(_EGO, 0.0, (0.0, 0.0), other, (2.0, 0.1), latest_s=within)
            is None
        )


class TestFirstContact:
    def test_the_speeds_are_the_frame_s_before_the_impact(self) -> None:
        found = first_contact(_EGO, 0.0, (5.5, 0.0), _gvt_ahead(50.0, 0.2), (0.0, 0.0))
        assert found is not None
        assert found.ego_speed_kmh == pytest.approx(19.8)
        assert found.relative_speed_kmh == pytest.approx(19.8)
        assert found.contact_time_s == pytest.approx(0.2 / 5.5)
        assert found.face == "front"
        assert found.location_pct == pytest.approx(50.0)

    def test_a_target_turned_a_fraction_reads_its_overlap_not_a_corner(self) -> None:
        # CCRs at 75 %, the target turned 0.3 degrees, 20 cm ahead in the
        # frame before: the nearest point is one corner of the overlap, but
        # the faces meet over the whole of it (-1.0..0.4 m across: 65 %).
        target = _gvt_ahead(75.0, 0.2, yaw_deg=0.3)
        apart = measure_impact(_EGO, 0.0, (5.5, 0.0), target, (0.0, 0.0))
        found = first_contact(_EGO, 0.0, (5.5, 0.0), target, (0.0, 0.0))
        assert found is not None
        assert abs(apart.location_pct - 65.0) > 10.0
        assert found.location_pct == pytest.approx(65.0, abs=1.5)

    def test_the_contact_is_a_crush_depth_past_first_touch(self) -> None:
        # A pedestrian crossing from the right: at first touch its box's
        # corner, at the crush depth the stretch it covers.
        walker = _box(2.3 + 0.3 + 0.25, 0.5, -90.0, half=(0.3, 0.25))
        found = first_contact(_EGO, 0.0, (11.0, 0.0), walker, (0.0, -1.4))
        assert found is not None
        assert found.face == "front"
        t = 0.3 / 11.0 + CONTACT_DEPTH_M / math.hypot(11.0, 1.4)
        # The walker's centre then, across the bumper.
        y = 0.5 - 1.4 * t
        assert found.location_pct == pytest.approx((1.0 - y) / 2.0 * 100.0, abs=0.5)

    def test_boxes_already_met_read_nothing_unless_allowed(self) -> None:
        target = _gvt_ahead(50.0, -0.05)
        assert first_contact(_EGO, 0.0, (5.5, 0.0), target, (0.0, 0.0)) is None
        found = first_contact(
            _EGO, 0.0, (5.5, 0.0), target, (0.0, 0.0), earliest_s=-0.05
        )
        assert found is not None
        assert found.contact_time_s == pytest.approx(-0.05 / 5.5)

    @pytest.mark.parametrize(
        ("other", "lateral"),
        [
            # A point 0.5 m to the right of the centre line (#3746).
            ([(4.0, 0.5)] * 4, 25.0),
            # A point near the front right corner: pushed in, it is nearer
            # the right side than the front.
            ([(4.0, 0.98)] * 4, 1.0),
            # A segment of no depth across the bumper's middle.
            ([(4.0, -0.3), (4.0, 0.3), (4.0, 0.3), (4.0, -0.3)], 50.0),
            # One wider than the ego, across its path.
            ([(4.0, -3.0), (4.0, 3.0), (4.0, 3.0), (4.0, -3.0)], 50.0),
            # One over the right half of the bumper and beyond: the middle
            # of the stretch it covers, as a box of real extent reads.
            ([(4.0, 0.5), (4.0, 1.5), (4.0, 1.5), (4.0, 0.5)], 12.5),
            # One along the ego's path.
            ([(4.0, 0.2), (6.0, 0.2), (6.0, 0.2), (4.0, 0.2)], 40.0),
        ],
    )
    def test_a_box_of_no_area_ahead_is_hit_on_the_front(
        self, other: list[tuple[float, float]], lateral: float
    ) -> None:
        # The ego 4 m by 2 m at 10 m/s into a standing road user whose box
        # reads no extent (#1997): pushed the crush depth in, it would be
        # inside the ego's box on no face (#3746).
        ego = _box(0.0, 0.0, half=(2.0, 1.0))
        found = first_contact(ego, 0.0, (10.0, 0.0), other, (0.0, 0.0))
        assert found is not None
        assert found.face == "front"
        assert found.contact_time_s == pytest.approx(0.2)
        assert found.contact_x_m == pytest.approx(2.0)
        assert found.lateral_pct == pytest.approx(lateral)
        assert found.location_pct == pytest.approx(lateral)
        assert found.longitudinal_pct == pytest.approx(100.0)

    @pytest.mark.parametrize("depth", [1e-9, 1e-3, 0.02, 0.049])
    def test_a_box_shallower_than_the_crush_is_hit_on_the_front(
        self, depth: float
    ) -> None:
        # A box 0.6 m wide, *depth* deep, its rear 0.5 m right of the centre
        # line: pushed the crush depth in, it would be wholly inside the
        # ego's box (#3746).  It is read as it passes through the bumper.
        ego = _box(0.0, 0.0, half=(2.0, 1.0))
        other = _box(4.0 + depth / 2.0, 0.5, half=(depth / 2.0, 0.3))
        found = first_contact(ego, 0.0, (10.0, 0.0), other, (0.0, 0.0))
        assert found is not None
        assert found.face == "front"
        assert found.location_pct == pytest.approx(25.0)
        assert found.contact_x_m == pytest.approx(2.0)

    @pytest.mark.parametrize(
        ("segment", "velocity"),
        [
            # Head-on, across the bumper right of the centre line.
            ([(4.0, 0.2), (4.0, 0.8)], (0.0, 0.0)),
            # Crossing from the right as the ego drives on.
            ([(4.0, 1.5), (4.0, 2.5)], (0.0, -5.0)),
            # Turned, its first touch the ego's front right corner.
            ([(4.5, -0.5), (3.0, 1.5)], (0.0, 0.0)),
        ],
    )
    def test_a_box_read_as_its_depth_goes_to_0_is_its_segment(
        self, segment: list[tuple[float, float]], velocity: tuple[float, float]
    ) -> None:
        ego = _box(0.0, 0.0, half=(2.0, 1.0))
        (ax, ay), (bx, by) = segment
        length = math.hypot(bx - ax, by - ay)
        # The segment's normal, away from the ego.
        nx, ny = (by - ay) / length, -(bx - ax) / length
        if nx < 0.0:
            nx, ny = -nx, -ny
        flat = first_contact(
            ego, 0.0, (10.0, 0.0), [(ax, ay), (bx, by), (bx, by), (ax, ay)], velocity
        )
        assert flat is not None
        for depth in (1e-9, 1e-6, 1e-4):
            box = [
                (ax, ay),
                (bx, by),
                (bx + depth * nx, by + depth * ny),
                (ax + depth * nx, ay + depth * ny),
            ]
            found = first_contact(ego, 0.0, (10.0, 0.0), box, velocity)
            assert found is not None
            assert found.face == flat.face
            assert found.location_pct == pytest.approx(flat.location_pct, abs=0.1)
            assert found.contact_time_s == pytest.approx(flat.contact_time_s)

    @pytest.mark.parametrize(
        "other",
        [
            # Tilted 1 um, 0.1 mm, 1 cm and 3 cm over its 3 m.
            *[
                [(-1.5, 1.5), (1.5, 1.5 + tilt)] * 2
                for tilt in (1e-6, 1e-4, 0.01, 0.03)
            ],
            # 1 nm, 2 cm, 4.9 cm, 5 cm and 10 cm deep.
            *[
                _box(0.0, 1.5 + depth / 2.0, half=(1.5, depth / 2.0))
                for depth in (1e-9, 0.02, 0.049, 0.05, 0.1)
            ],
        ],
    )
    def test_a_box_square_on_a_side_reads_its_middle_thin_or_slightly_tilted(
        self, other: list[tuple[float, float]]
    ) -> None:
        # A 3 m box flat to the right side, closing on it at 2 m/s: the
        # middle of the side it covers (50 %), as at no tilt and no depth,
        # while it is turned less than the crush across it.  Tilted, first
        # touch is one end and the crush passes the other's.
        ego = _box(0.0, 0.0, half=(2.0, 1.0))
        flat = [(-1.5, 1.5), (1.5, 1.5)] * 2
        expected = first_contact(ego, 0.0, (0.0, 0.0), flat, (0.0, -2.0))
        found = first_contact(ego, 0.0, (0.0, 0.0), other, (0.0, -2.0))
        assert expected is not None and found is not None
        assert expected.face == found.face == "right"
        assert expected.location_pct == pytest.approx(50.0)
        assert found.location_pct == pytest.approx(50.0, abs=0.5)

    def test_an_end_on_the_face_s_line_touches_the_face(self) -> None:
        # A segment 2.7 degrees off the ego's left side, 3.8 cm across it: it
        # first touches the side at x = 2.682 m and its other end reaches the
        # side's line, by rounding a hair either side of it, at 1.873 m.
        ego = [
            (-50.89935131576819, -27.86862998003665),
            (-49.4891210171373, -28.634714118411573),
            (-46.71000074911884, -23.518827482496384),
            (-48.12023104774973, -22.752743344121463),
        ]
        ends = [
            (-56.16443466266394, -22.111429132523682),
            (-55.80621738231539, -21.371972072933822),
        ]
        found = first_contact(
            ego,
            -118.51228505980166,
            (-5.394677317947577, 5.576982395637177),
            [ends[0], ends[1], ends[1], ends[0]],
            (0.0, 0.0),
        )
        assert found is not None
        assert found.face == "left"
        # The middle of the stretch of the side it swept, not a point of the
        # side it never reached.
        assert found.contact_y_m == pytest.approx(-0.8024, abs=1e-4)
        assert found.contact_x_m == pytest.approx((2.682 + 1.873) / 2.0, abs=2e-3)

    @pytest.mark.parametrize(
        ("speed", "off"), [(1e-3, 1e4), (1e-6, 100.0), (1e-9, 1e4)]
    )
    def test_a_contact_far_off_is_found_in_a_bounded_search(
        self, monkeypatch: pytest.MonkeyPatch, speed: float, off: float
    ) -> None:
        # A segment across the ego's front right corner, first touched by
        # it, so far off at so slow a closing speed that first touch is
        # 1.4e7 s or more away: past 8.4e6 s, halving the search's interval
        # runs out of floats before it is a nanosecond wide.  It must end
        # (a run past 200 tries fails here rather than hanging).
        calls = 0
        on_no_face = impact._on_no_face

        def counted(*args: Any) -> bool:
            nonlocal calls
            calls += 1
            if calls > 200:
                raise AssertionError("the search does not end")
            return on_no_face(*args)

        monkeypatch.setattr(impact, "_on_no_face", counted)
        ego = _box(0.0, 0.0, half=(2.0, 1.0))
        ends = [(2.02 + off, 1.0 + off), (2.0 + off, 1.02 + off)]
        velocity = (-speed / math.sqrt(2.0), -speed / math.sqrt(2.0))
        found = first_contact(
            ego, 0.0, (0.0, 0.0), [ends[0], ends[1], ends[1], ends[0]], velocity
        )
        near = first_contact(
            ego,
            0.0,
            (0.0, 0.0),
            [(2.02, 1.0), (2.0, 1.02), (2.0, 1.02), (2.02, 1.0)],
            (-1.0 / math.sqrt(2.0), -1.0 / math.sqrt(2.0)),
        )
        assert found is not None and near is not None
        assert calls > 0
        assert found.face == near.face == "front"
        assert found.location_pct == pytest.approx(near.location_pct, abs=1e-6)

    @pytest.mark.parametrize("seed", range(4))
    def test_the_contact_is_where_the_other_box_went(self, seed: int) -> None:
        # Random contacts with points, segments, thin and real boxes, many
        # of them near square to a face of the ego: the contact point is on
        # the ego's outline, and within 1 cm of where the other box went
        # from first touch to the crush depth.
        rng = random.Random(seed)
        checked = 0
        while checked < 300:
            yaw = rng.uniform(-math.pi, math.pi)
            half_width = rng.uniform(0.8, 1.1)
            ego = oriented_box(
                rng.uniform(-5, 5), rng.uniform(-5, 5), yaw, 2.3, half_width
            )
            half_x = rng.choice([0.0, rng.uniform(0.0, 0.03), rng.uniform(0.0, 2.0)])
            half_y = rng.choice([0.0, 1e-9, rng.uniform(0.0, 0.025)])
            if rng.random() < 0.2:
                half_y = rng.uniform(0.0, 2.0)
            turn = rng.choice(
                [
                    rng.uniform(-math.pi, math.pi),
                    yaw + rng.randrange(4) * math.pi / 2.0 + rng.gauss(0.0, 0.05),
                ]
            )
            other = oriented_box(
                rng.uniform(-8, 8), rng.uniform(-8, 8), turn, half_x, half_y
            )
            ego_v = (rng.uniform(-15, 15), rng.uniform(-15, 15))
            other_v = rng.choice([(0.0, 0.0), (rng.uniform(-8, 8), rng.uniform(-8, 8))])
            found = first_contact(ego, math.degrees(yaw), ego_v, other, other_v)
            if found is None or found.contact_time_s is None:
                continue
            checked += 1
            on_outline = (
                abs(abs(found.contact_x_m) - 2.3) <= 1e-6
                or abs(abs(found.contact_y_m) - half_width) <= 1e-6
            )
            assert on_outline, (seed, checked, found)
            # The contact in the world at first touch, and the other box
            # relative to the ego from then on.
            t0 = found.contact_time_s
            forward = (math.cos(yaw), math.sin(yaw))
            centre = (sum(p[0] for p in ego) / 4.0, sum(p[1] for p in ego) / 4.0)
            x, y = found.contact_x_m, found.contact_y_m
            point = (
                centre[0] + ego_v[0] * t0 + x * forward[0] - y * forward[1],
                centre[1] + ego_v[1] * t0 + x * forward[1] + y * forward[0],
            )
            relative = (other_v[0] - ego_v[0], other_v[1] - ego_v[1])
            push = CONTACT_DEPTH_M / math.hypot(*relative)
            gap = min(
                box_distance(
                    [point] * 4,
                    [
                        (
                            p[0] + other_v[0] * t0 + relative[0] * push * k / 50,
                            p[1] + other_v[1] * t0 + relative[1] * push * k / 50,
                        )
                        for p in other
                    ],
                )
                for k in range(51)
            )
            assert gap <= 0.01, (seed, checked, gap)

    def test_a_segment_crossing_a_face_is_read_where_it_crosses(self) -> None:
        # First touch is the ego's front right corner; the crush depth on,
        # the segment crosses the bumper 6.7 cm in from that corner.
        ego = _box(0.0, 0.0, half=(2.0, 1.0))
        segment = [(4.5, -0.5), (3.0, 1.5), (3.0, 1.5), (4.5, -0.5)]
        found = first_contact(ego, 0.0, (10.0, 0.0), segment, (0.0, 0.0))
        assert found is not None
        assert found.face == "front"
        y = 1.0 - CONTACT_DEPTH_M * 2.0 / 1.5
        assert found.contact_y_m == pytest.approx(y)
        assert found.location_pct == pytest.approx((1.0 - y) / 2.0 * 100.0)

    @pytest.mark.parametrize("yaw_deg", [30.0, -120.0, 179.0])
    def test_a_point_is_hit_on_the_front_whichever_way_the_ego_heads(
        self, yaw_deg: float
    ) -> None:
        yaw = math.radians(yaw_deg)
        forward, right = (math.cos(yaw), math.sin(yaw)), (-math.sin(yaw), math.cos(yaw))
        ego = _box(0.0, 0.0, yaw_deg, half=(2.0, 1.0))
        point = (4.0 * forward[0] + 0.5 * right[0], 4.0 * forward[1] + 0.5 * right[1])
        velocity = (10.0 * forward[0], 10.0 * forward[1])
        found = first_contact(ego, yaw_deg, velocity, [point] * 4, (0.0, 0.0))
        assert found is not None
        assert found.face == "front"
        assert found.location_pct == pytest.approx(25.0)

    @pytest.mark.parametrize(
        ("at", "velocity", "face", "location"),
        [
            # Crossing into the right side, 0.5 m ahead of the centre.
            ((0.5, 3.0), (0.0, -2.0), "right", 62.5),
            ((0.5, -3.0), (0.0, 2.0), "left", 62.5),
            # Running into the rear, 0.2 m right of the centre line.
            ((-4.0, 0.2), (5.0, 0.0), "rear", 40.0),
        ],
    )
    def test_a_point_is_hit_on_the_face_it_comes_through(
        self,
        at: tuple[float, float],
        velocity: tuple[float, float],
        face: str,
        location: float,
    ) -> None:
        ego = _box(0.0, 0.0, half=(2.0, 1.0))
        found = first_contact(ego, 0.0, (0.0, 0.0), [at] * 4, velocity)
        assert found is not None
        assert found.face == face
        assert found.location_pct == pytest.approx(location)

    def test_no_contact_along_the_motion_reads_nothing(self) -> None:
        assert first_contact(_EGO, 0.0, (5.5, 0.0), _box(10.0, 3.0), (0.0, 0.0)) is None
        assert (
            first_contact(
                _EGO, 0.0, (5.5, 0.0), _gvt_ahead(50.0, 1.0), (0.0, 0.0), latest_s=0.1
            )
            is None
        )


class TestMovingVelocity:
    def test_the_poses_velocity_is_their_difference_over_the_time(self) -> None:
        assert pose_velocity((1.0, 2.0), (1.5, 1.0), 0.5) == pytest.approx((1.0, -2.0))

    @pytest.mark.parametrize("span", [0.0, -0.05, MAX_POSE_SPAN_S + 0.01, math.nan])
    def test_poses_not_of_consecutive_ticks_say_nothing(self, span: float) -> None:
        assert pose_velocity((0.0, 0.0), (0.1, 0.0), span) is None

    def test_a_teleport_says_nothing(self) -> None:
        # 50 m in a tick: put where its run starts, not driven there.
        assert pose_velocity((0.0, 0.0), (50.0, 0.0), 0.05) is None
        assert moving_velocity((0.0, 0.0), (0.0, 0.0), (50.0, 0.0), 0.05) == (
            0.0,
            0.0,
        )

    def test_a_walker_reporting_0_while_it_walks_reads_its_walk(self) -> None:
        walked = moving_velocity((0.0, 0.0), (0.0, 0.0), (0.0694, 0.0), 0.05)
        assert walked == pytest.approx((1.388, 0.0))

    def test_a_vehicle_placed_each_tick_reads_its_motion(self) -> None:
        # 20 km/h, ``set_transform`` each tick: CARLA reports 0, or a stale
        # velocity the other way.
        for reported in [(0.0, 0.0), (-5.0, 0.0)]:
            moved = moving_velocity(reported, (10.0, 3.0), (10.0, 3.2778), 0.05)
            assert moved == pytest.approx((0.0, 5.556))

    def test_a_physics_actor_keeps_its_reported_velocity(self) -> None:
        # Braking at 1 g, ticked at 20 Hz: the poses average the tick before,
        # 0.25 m/s faster than the speed at the tick.
        assert moving_velocity((19.0, 0.0), (0.0, 0.0), (0.9625, 0.0), 0.05) == (
            19.0,
            0.0,
        )
        # Standing, and moving slower than the margin.
        assert moving_velocity((0.0, 0.0), (0.0, 0.0), (0.0, 0.0), 0.05) == (0.0, 0.0)
        assert moving_velocity((0.0, 0.0), (0.0, 0.0), (0.02, 0.0), 0.05) == (0.0, 0.0)

    def test_with_nothing_before_the_reported_velocity_stands(self) -> None:
        assert moving_velocity((0.0, 0.0), None, (5.0, 0.0), 0.05) == (0.0, 0.0)


# ---------------------------------------------------------------------------
# The metrics, from a run's recorded frames
# ---------------------------------------------------------------------------


def _replay(worlds: list[Any], dt: float = 0.1) -> dict[str, list[Optional[float]]]:
    recorder = FrameRecorder()
    for i, world in enumerate(worlds):
        recorder.record(world, i * dt, None)  # type: ignore[arg-type]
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
            # Each frame on from the last as far as its speeds take it in the
            # 0.1 s between them (the impact metrics check the speeds against
            # the motion, impact.moving_velocity).
            [(-2.35, 15.0), (-1.0, 12.0), (0.0, 8.0), (0.7, 6.0), (1.1, 2.0)],
            target,
        )
    )
    # Not yet: no impact, no reduction, no location.
    assert values[IMPACT_SPEED_KMH][:3] == [0.0, 0.0, 0.0]
    assert values[SPEED_REDUCTION_KMH][:3] == [None, None, None]
    assert values[IMPACT_LOCATION_PCT][:3] == [None, None, None]
    assert values[IMPACT_FACE][:3] == [None, None, None]
    # The ego's front at 3.0 meets the car's rear at 2.7: the impact, measured
    # from the frame before (8 m/s, the ego's front at 2.3), held to the end
    # though the ego slows on.
    assert values[IMPACT_SPEED_KMH][3:] == pytest.approx([28.8, 28.8])
    assert values[RELATIVE_IMPACT_SPEED_KMH][3:] == pytest.approx([28.8, 28.8])
    assert values[SPEED_REDUCTION_KMH][3:] == pytest.approx([(15.0 - 8.0) * 3.6] * 2)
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


@pytest.mark.parametrize(
    ("right_x", "face"), [(0.5, IMPACT_FACE_RIGHT), (-2.0, IMPACT_FACE_LEFT)]
)
def test_of_two_side_impacts_at_once_the_nearer_is_taken(
    right_x: float, face: float
) -> None:
    # A pedestrian against each side in the first frame of contact, the one
    # on the left 1.88 m from the ego's centre: a side ranks as a side, left
    # or right, and the nearer of the two is the impact (docs/metrics.md).
    left = _Actor(2, "walker.pedestrian.0001", (-1.5, -1.15), extent=(0.2, 0.2))
    right = _Actor(3, "walker.pedestrian.0002", (right_x, 1.15), extent=(0.2, 0.2))
    values = _replay([_world(left, right)])
    assert values[IMPACT_FACE] == [face]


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


def _ticks(
    ego: list[tuple[float, float]],
    target: _Actor,
    target_at: list[tuple[tuple[float, float], tuple[float, float]]],
) -> list[Any]:
    """One world a tick: the ego at ``(x, speed)`` along +x, *target* at
    ``((x, y), (vx, vy))``."""
    worlds = []
    for (x, speed), (at, velocity) in zip(ego, target_at):
        placed = _Actor(
            target.id,
            target.type_id,
            at,
            yaw=target._yaw,
            extent=(target.bounding_box.extent.x, target.bounding_box.extent.y),
        )
        placed.velocity = _v(*velocity)
        world = _world(placed, at=(x, 0.0))
        world._actors[0].velocity = _v(speed, 0.0)
        worlds.append(world)
    return worlds


def _ccrs(cell: float) -> dict[str, list[Optional[float]]]:
    """CCRs at 19.8 km/h into a target car standing at Euro NCAP's impact
    location *cell*, ticked at 20 Hz, the ego's bumper 5 cm short of it on
    the last tick before the impact.  On the tick the boxes meet CARLA has
    applied the impact: the ego is down to 7.5 km/h, the target pushed on at
    9 km/h (as recorded in a CARLA run)."""
    v = 19.8 / 3.6
    dt = 0.05
    rear = 2.3 + 3 * v * dt + 0.05
    y = 1.0 - cell / 100.0 * 2.0
    centre = rear + _GVT[0]
    target = _Actor(2, "vehicle.npc", (centre, y), extent=_GVT)
    ego = [
        (0.0, v),
        (v * dt, v),
        (2 * v * dt, v),
        (3 * v * dt, v),
        (3 * v * dt + 0.12, 7.5 / 3.6),
    ]
    standing = ((centre, y), (0.0, 0.0))
    pushed = ((centre + 0.02, y), (9.0 / 3.6, 0.0))
    return _replay(_ticks(ego, target, [standing] * 4 + [pushed]), dt=dt)


def test_the_impact_is_measured_before_the_physics_applied_it() -> None:
    # Read on the tick the boxes meet, the impact was 7.5 km/h and -1.6 km/h
    # relative: the speeds after CARLA exchanged the momentum.
    values = _ccrs(50.0)
    assert values[IMPACT_SPEED_KMH][:4] == [0.0] * 4
    assert values[IMPACT_SPEED_KMH][4] == pytest.approx(19.8)
    assert values[RELATIVE_IMPACT_SPEED_KMH][4] == pytest.approx(19.8)
    assert values[SPEED_REDUCTION_KMH][4] == pytest.approx(0.0)
    assert values[IMPACT_FACE][4] == IMPACT_FACE_FRONT
    assert values[IMPACT_LOCATION_PCT][4] == pytest.approx(50.0)


@pytest.mark.parametrize(
    ("cell", "overlap"),
    [(-25.0, 10.0), (0.0, 22.5), (50.0, 50.0), (75.0, 65.0), (125.0, 90.0)],
)
def test_the_location_is_the_overlap_at_first_touch(
    cell: float, overlap: float
) -> None:
    # The middle of the stretch of the bumper the target car covers (Euro
    # NCAP's cell is its rear centre), where they first touch.
    values = _ccrs(cell)
    assert values[IMPACT_LOCATION_PCT][4] == pytest.approx(overlap)
    # Nothing before the impact.
    assert values[IMPACT_LOCATION_PCT][:4] == [None] * 4


def test_a_pushed_pedestrian_is_located_where_it_was_hit() -> None:
    # 40 km/h into a pedestrian crossing from the ego's right at 5 km/h, at
    # 75 % on first touch.  On the tick the boxes meet the walker has been
    # thrown on ahead and further left.
    v, walk, dt = 40 / 3.6, 5 / 3.6, 0.05
    half = (0.3, 0.25)  # along its heading (-y), across it
    # The walker's centre at first touch: 0.5 m to the ego's left.
    t_touch = 3 * dt + 0.1 / v
    y_touch = -0.5
    y0 = y_touch + walk * t_touch
    x = 2.3 + 3 * v * dt + 0.1 + half[1]
    walker = _Actor(2, "walker.pedestrian.0001", (x, y0), yaw=-90.0, extent=half)
    at = [((x, y0 - walk * i * dt), (0.0, -walk)) for i in range(4)]
    thrown = ((x + 0.2, y0 - walk * 4 * dt - 0.2), (8.0, -2.0))
    ego = [(i * v * dt, v) for i in range(4)] + [(4 * v * dt - 0.05, 30 / 3.6)]
    values = _replay(_ticks(ego, walker, at + [thrown]), dt=dt)
    assert values[IMPACT_SPEED_KMH][4] == pytest.approx(40.0)
    assert values[RELATIVE_IMPACT_SPEED_KMH][4] == pytest.approx(40.0)
    # 75 % at first touch; the crush depth moves it 0.6 cm.
    assert values[IMPACT_LOCATION_PCT][4] == pytest.approx(75.0, abs=0.5)


def test_a_pedestrian_of_no_extent_is_hit_on_the_front() -> None:
    # 36 km/h into a standing pedestrian whose box reads no extent (#1997),
    # 0.5 m to the ego's left: the front at 75 %, not its left side (#3746).
    v, dt = 10.0, 0.05
    x = 2.3 + 3 * v * dt + 0.1
    walker = _Actor(2, "walker.pedestrian.0001", (x, -0.5), extent=(0.0, 0.0))
    ego = [(i * v * dt, v) for i in range(5)]
    values = _replay(_ticks(ego, walker, [((x, -0.5), (0.0, 0.0))] * 5), dt=dt)
    assert values[IMPACT_FACE][4] == IMPACT_FACE_FRONT
    assert values[IMPACT_LOCATION_PCT][4] == pytest.approx(75.0)
    assert values[IMPACT_SPEED_KMH][4] == pytest.approx(36.0)


def test_an_impact_with_no_frame_before_is_measured_as_seen() -> None:
    # The first frame already meets the car: nothing to measure from but it.
    target = _car(2, (4.5, 1.0))
    world = _world(target)
    world._actors[0].velocity = _v(6.0, 0.0)
    values = _replay([world])
    assert values[IMPACT_SPEED_KMH] == pytest.approx([21.6])
    assert values[IMPACT_LOCATION_PCT] == pytest.approx([25.0])


def test_a_road_user_that_swerved_in_is_located_where_it_hit() -> None:
    # The ego standing; a car behind it on its left, 0.3 m apart across and
    # drifting in at 0.1 m/s as it passes at 2 m/s, swerves into its rear
    # left quarter by the next frame.  Its old straight line meets the ego
    # only 3 s on, at the front: not the impact (#3436).  The speeds are
    # still the frame before's, the location the impact frame's.
    car = _Actor(2, "vehicle.npc", (0.0, 0.0))
    values = _replay(
        _ticks(
            [(0.0, 0.0), (0.0, 0.0)],
            car,
            [((-3.0, -2.3), (2.0, 0.1)), ((-2.9, -1.95), (2.0, 0.1))],
        ),
        dt=0.05,
    )
    seen = measure_impact(_EGO, 0.0, (0.0, 0.0), _box(-2.9, -1.95), (2.0, 0.1))
    # Rear, not left: the car overlaps the rear-left corner, and a corner
    # goes to the front or the rear before a side (_overlap_contact).
    assert seen.face == "rear"
    assert values[IMPACT_FACE] == [None, IMPACT_FACE_REAR]
    assert values[IMPACT_LOCATION_PCT] == [None, pytest.approx(seen.location_pct)]
    assert values[RELATIVE_IMPACT_SPEED_KMH][1] == pytest.approx(-7.2)


def test_a_contact_within_the_frame_is_still_swept_to() -> None:
    # 36 km/h into a standing car at half overlap, 0.3 m short of it in the
    # frame before: first touch 0.03 s on, within the 0.05 s to the impact
    # frame, where CARLA has thrown the car on to the right (10 % as seen).
    car = _Actor(2, "vehicle.npc", (0.0, 0.0))
    x = 2.3 + 0.3 + 2.3
    values = _replay(
        _ticks(
            [(0.0, 10.0), (0.5, 6.0)],
            car,
            [((x, 1.0), (0.0, 0.0)), ((x + 0.05, 1.6), (5.0, 1.0))],
        ),
        dt=0.05,
    )
    assert values[IMPACT_FACE] == [None, IMPACT_FACE_FRONT]
    assert values[IMPACT_SPEED_KMH][1] == pytest.approx(36.0)
    assert values[IMPACT_LOCATION_PCT][1] == pytest.approx(25.0)


def _closing(
    other: _Actor, ego_kmh: float, other_kmh: float, reported_kmh: float
) -> dict[str, list[Optional[float]]]:
    """The ego at *ego_kmh* along +x closing on *other* ahead, going its way
    at *other_kmh* and reporting *reported_kmh* along +x on every tick before
    the impact, ticked at 20 Hz: the ego's bumper 5 cm short of it on tick 3,
    the boxes meeting on tick 4 (the ego slowed, *other* thrown on)."""
    v, u, reported, dt = ego_kmh / 3.6, other_kmh / 3.6, reported_kmh / 3.6, 0.05
    half = float(other.bounding_box.extent.x)
    y = float(other._at.y)
    x0 = 2.3 + half + 3 * (v - u) * dt + 0.05
    ego = [(k * v * dt, v) for k in range(4)] + [(4 * v * dt, 0.8 * v)]
    at = [((x0 + k * u * dt, y), (reported, 0.0)) for k in range(4)]
    thrown = ((x0 + 3 * u * dt + 0.3, y), (8.0, 0.0))
    return _replay(_ticks(ego, other, at + [thrown]), dt=dt)


def test_a_teleported_vehicle_reporting_0_is_hit_at_its_motion_s_speed() -> None:
    # A target car put on its trajectory each tick (``position`` mode), which
    # CARLA reports standing: 50 km/h into it at 20 km/h is 30 km/h.
    car = _Actor(2, "vehicle.npc", (0.0, 0.0), extent=_GVT)
    values = _closing(car, 50.0, 20.0, 0.0)
    assert values[IMPACT_SPEED_KMH][4] == pytest.approx(50.0)
    assert values[RELATIVE_IMPACT_SPEED_KMH][4] == pytest.approx(30.0)
    assert values[IMPACT_LOCATION_PCT][4] == pytest.approx(50.0)


def test_a_walker_reporting_0_is_hit_at_its_walk_s_speed() -> None:
    # Euro NCAP CPLA: 70 km/h into a pedestrian walking away at 5 km/h at
    # 25 %, on CARLA's walker controller, which reports 0.
    walker = _Actor(2, "walker.pedestrian.0001", (0.0, 0.5), extent=(0.25, 0.25))
    values = _closing(walker, 70.0, 5.0, 0.0)
    assert values[IMPACT_SPEED_KMH][4] == pytest.approx(70.0)
    assert values[RELATIVE_IMPACT_SPEED_KMH][4] == pytest.approx(65.0)
    assert values[IMPACT_LOCATION_PCT][4] == pytest.approx(25.0)


@pytest.mark.parametrize("reported_kmh", [20.0, 19.0])
def test_a_physics_vehicle_is_hit_at_what_carla_reports(reported_kmh: float) -> None:
    # Its velocity at the tick, a little under what the poses average over
    # the tick before when it brakes: kept.
    car = _Actor(2, "vehicle.npc", (0.0, 0.0), extent=_GVT)
    values = _closing(car, 50.0, 20.0, reported_kmh)
    assert values[RELATIVE_IMPACT_SPEED_KMH][4] == pytest.approx(50.0 - reported_kmh)
