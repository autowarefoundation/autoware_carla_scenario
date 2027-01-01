"""Keeping a lane offset: the lane_offset action, a lane change's
target_lane_offset_m and a teleport's lane_offset_m."""

from __future__ import annotations

import logging
import math
from typing import Any

import pytest

from autoware_carla_scenario.actions import (
    LaneChangeAction,
    LaneChangeDirection,
    LaneOffsetAction,
    TeleportAction,
)
from autoware_carla_scenario.coordinate import Lanelet2Pose

_WORLD: Any = object()


class _Vehicle:
    """Records, in order, the lane changes and lane offsets it is asked for."""

    def __init__(self) -> None:
        self.told: list[Any] = []
        self.actor = None

    def change_lane(self, world, direction, start_after_m=0.0, length_m=0.0):  # noqa: ANN001, ANN201
        self.told.append(("lane change", direction))
        return True

    def set_lane_offset(self, world, offset_m, *, ending_lane_change=False):  # noqa: ANN001, ANN201
        self.told.append(("offset", offset_m, ending_lane_change))


@pytest.fixture
def vehicle(monkeypatch: pytest.MonkeyPatch) -> _Vehicle:
    from autoware_carla_scenario.entity import registry
    from autoware_carla_scenario.actions import lane_change

    monkeypatch.setattr(registry, "_VEHICLES", {})
    monkeypatch.setattr(registry, "_PEDESTRIANS", {})
    monkeypatch.setattr(lane_change, "entity_actor_gone", lambda entity: False)
    entity = _Vehicle()
    registry.register_entity("npc1", entity)
    return entity


class TestLaneOffsetAction:
    def test_it_gives_the_vehicle_the_offset_to_keep(self, vehicle: _Vehicle) -> None:
        LaneOffsetAction("npc1", offset_m=-1.5).execute(_WORLD)
        assert vehicle.told == [("offset", -1.5, False)]

    def test_a_vehicle_that_keeps_none_is_warned_of(
        self, vehicle: _Vehicle, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING):
            LaneOffsetAction("nobody", offset_m=1.0).execute(_WORLD)
        assert any("not found" in r.getMessage() for r in caplog.records)

    @pytest.mark.parametrize("bad", [True, math.nan, math.inf, "1.0"])
    def test_an_offset_must_be_a_finite_number(self, bad: Any) -> None:
        with pytest.raises(ValueError, match="offset_m must be"):
            LaneOffsetAction("npc1", offset_m=bad)


class TestLaneChangeTargetOffset:
    def test_the_offset_is_asked_with_the_lane_change(self, vehicle: _Vehicle) -> None:
        action = LaneChangeAction(
            "npc1", LaneChangeDirection.LEFT, target_lane_offset_m=0.0
        )
        action.execute(_WORLD)
        assert vehicle.told == [
            ("lane change", LaneChangeDirection.LEFT),
            ("offset", 0.0, True),
        ]

    def test_without_one_the_offset_kept_is_left(self, vehicle: _Vehicle) -> None:
        LaneChangeAction("npc1", LaneChangeDirection.RIGHT).execute(_WORLD)
        assert vehicle.told == [("lane change", LaneChangeDirection.RIGHT)]

    @pytest.mark.parametrize("bad", [True, math.nan, math.inf])
    def test_it_must_be_a_finite_number(self, bad: Any) -> None:
        with pytest.raises(ValueError, match="target_lane_offset_m must be"):
            LaneChangeAction("npc1", LaneChangeDirection.LEFT, target_lane_offset_m=bad)


class TestTeleportLaneOffset:
    def test_the_vehicle_keeps_the_offset_it_was_put_at(
        self, vehicle: _Vehicle
    ) -> None:
        action = TeleportAction("npc1", Lanelet2Pose(1, 5.0, t=2.0), lane_offset_m=2.0)
        action._keep_lane_offset(_WORLD)  # noqa: SLF001
        assert vehicle.told == [("offset", 2.0, False)]

    def test_without_one_the_offset_kept_is_left(self, vehicle: _Vehicle) -> None:
        TeleportAction("npc1", Lanelet2Pose(1, 5.0))._keep_lane_offset(_WORLD)  # noqa: SLF001
        assert vehicle.told == []

    @pytest.mark.parametrize("bad", [True, math.nan, "2"])
    def test_it_must_be_a_finite_number(self, bad: Any) -> None:
        with pytest.raises(ValueError, match="lane_offset_m must be"):
            TeleportAction("npc1", Lanelet2Pose(1, 5.0), lane_offset_m=bad)
