"""The grade of an ego's route where it is (``ego_route.grade_along_rad``)."""

from __future__ import annotations

import math

import pytest

from autoware_carla_scenario.ego_route import grade_along_rad


def test_a_ramps_grade_is_read_where_the_vehicle_is() -> None:
    """Flat, then rising 1 m in 20 m: each segment's grade at its middle,
    interpolated along the line in between, so it changes with no step."""
    line = [(0.0, 0.0, 0.0), (20.0, 0.0, 0.0), (40.0, 0.0, 1.0), (60.0, 0.0, 2.0)]
    rising = math.atan2(1.0, 20.0)
    assert grade_along_rad(line, (5.0, 0.3, 0.0)) == pytest.approx(0.0)
    assert grade_along_rad(line, (20.0, 0.0, 0.0)) == pytest.approx(rising / 2)
    assert grade_along_rad(line, (50.0, -0.2, 1.5)) == pytest.approx(rising)


def test_a_route_passing_under_itself_is_read_where_the_vehicle_is() -> None:
    """Nearest in three dimensions: under a bridge the route crosses later, the
    grade is the road's below it, not the bridge's."""
    line = [
        (0.0, 0.0, 0.0),
        (40.0, 0.0, 0.0),
        (40.0, 40.0, 4.0),
        (20.0, 40.0, 6.0),
        (20.0, -20.0, 8.0),
    ]
    assert grade_along_rad(line, (20.0, 0.0, 0.0)) == pytest.approx(0.0)
    assert grade_along_rad(line, (20.0, 0.0, 7.3)) == pytest.approx(
        math.atan2(2.0, 60.0)
    )


def test_no_line_has_no_grade() -> None:
    assert grade_along_rad([], (0.0, 0.0, 0.0)) is None
    assert grade_along_rad([(1.0, 1.0, 0.0)], (0.0, 0.0, 0.0)) is None
    assert grade_along_rad([(1.0, 1.0, 0.0), (1.0, 1.0, 3.0)], (0.0, 0.0, 0.0)) is None
