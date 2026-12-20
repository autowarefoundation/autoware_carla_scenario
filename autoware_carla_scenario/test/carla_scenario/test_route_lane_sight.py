"""A lane's sight distance (route/sight.py ``lane_sight``), on an occlusion
that needs no point cloud map: the last step at which a car is seen (#3806).
"""

from __future__ import annotations

from typing import Any

import pytest

from autoware_carla_scenario.route import sight


class _SeenUpTo:
    """An occlusion that shows every point of the lane along x up to *edge*."""

    def __init__(self, edge: float) -> None:
        self.edge = edge

    def ground_at(self, x: float, y: float) -> float:
        return 0.0

    def visible(self, eye: Any, targets: Any) -> list[bool]:
        return [t[0] <= self.edge for t in targets]

    def __len__(self) -> int:
        return 1


class TestLaneSight:
    """A lane's sight distance is the last step a car is seen at (#3806)."""

    def _lane(self, length: float = 150.0) -> Any:
        return sight._Polyline([(0.0, 0.0, 0.0), (length, 0.0, 0.0)])

    def _sight(self, edge: float, length: float = 150.0) -> float:
        return sight.lane_sight(_SeenUpTo(edge), (0.0, 0.0, 1.2), self._lane(length))

    def test_the_last_step_seen_not_the_first_hidden(self) -> None:
        # The car's back point (1.5 m behind its middle) is seen up to 20 m
        # along: the car is seen at 21 m and hidden at 22 m.
        assert self._sight(20.0) == pytest.approx(21.0)

    def test_a_lane_cut_at_the_last_step_reads_shorter_than_one_seen_through(
        self,
    ) -> None:
        # Seen at 99 m, hidden at 100 m.
        cut = self._sight(sight.SIGHT_MAX_M - 1.6)
        assert cut == pytest.approx(sight.SIGHT_MAX_M - sight.SIGHT_STEP_M)
        assert self._sight(1e9) == pytest.approx(sight.SIGHT_MAX_M)

    def test_a_short_lane_seen_through_measures_its_length(self) -> None:
        assert self._sight(1e9, length=42.5) == pytest.approx(42.5)

    def test_a_car_hidden_at_the_junction_is_seen_for_0_m(self) -> None:
        assert self._sight(-10.0) == 0.0
