"""Unit tests for TrafficSignalAction (no CARLA required)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, List
from unittest.mock import patch

import pytest
import typesafe_carla.carla as carla

from autoware_carla_scenario.actions.traffic_signal import (
    TrafficLightTarget,
    TrafficSignalAction,
)
from autoware_carla_scenario.conditions.always_true import AlwaysTrueCondition
from autoware_carla_scenario.conditions.elapsed_time import ElapsedTimeCondition

from .test_traffic_signal_stop_line import _ROAD, _on


# ---------------------------------------------------------------------------
# Lightweight stubs for CARLA types
# ---------------------------------------------------------------------------


@dataclass
class _FakeLocation:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0


@dataclass
class _FakeTransform:
    location: _FakeLocation = field(default_factory=_FakeLocation)


class _FakeTrafficLight:
    """Minimal traffic light stub."""

    _ids = iter(range(1, 1_000_000))

    def __init__(self, opendrive_id: str = "") -> None:
        self.id = next(_FakeTrafficLight._ids)
        self._state: object = None
        self._frozen: bool = False
        self._opendrive_id = opendrive_id
        self.type_id = "traffic.traffic_light"

    def get_opendrive_id(self) -> str:
        return self._opendrive_id

    def set_state(self, state: object) -> None:
        self._state = state

    def freeze(self, frozen: bool) -> None:
        self._frozen = frozen

    def get_transform(self) -> _FakeTransform:
        return _FakeTransform()


class _FakeActorList:
    """Stub for CARLA ActorList with filter support."""

    def __init__(self, actors: List[_FakeTrafficLight]) -> None:
        self._actors = actors

    def filter(self, pattern: str) -> List[_FakeTrafficLight]:
        base = pattern.rstrip("*")
        return [a for a in self._actors if a.type_id.startswith(base)]

    def __iter__(self):
        return iter(self._actors)

    def __len__(self):
        return len(self._actors)


class _FakeWorld:
    """Minimal CARLA world stub."""

    def __init__(self, actors: List[_FakeTrafficLight]) -> None:
        self._actors = actors

    def get_actors(self) -> _FakeActorList:
        return _FakeActorList(self._actors)


# ---------------------------------------------------------------------------
# TrafficSignalAction — execute with TrafficLightTarget.ALL
# ---------------------------------------------------------------------------


class TestTrafficSignalActionAll:
    def test_sets_all_traffic_lights(self) -> None:
        tl1 = _FakeTrafficLight()
        tl2 = _FakeTrafficLight()
        world = _FakeWorld([tl1, tl2])
        state = carla.TrafficLightState.Green

        action = TrafficSignalAction(
            state=state,
            lanelet2_traffic_light_ids=TrafficLightTarget.ALL,
            label="set_all_green",
        )
        action.execute(world)

        assert tl1._state is state
        assert tl2._state is state

    def test_freezes_all_by_default(self) -> None:
        tl1 = _FakeTrafficLight()
        tl2 = _FakeTrafficLight()
        world = _FakeWorld([tl1, tl2])

        action = TrafficSignalAction(
            state=carla.TrafficLightState.Green,
            lanelet2_traffic_light_ids=TrafficLightTarget.ALL,
            label="freeze_test",
        )
        action.execute(world)

        assert tl1._frozen is True
        assert tl2._frozen is True

    def test_freeze_false(self) -> None:
        tl1 = _FakeTrafficLight()
        tl2 = _FakeTrafficLight()
        world = _FakeWorld([tl1, tl2])

        action = TrafficSignalAction(
            state=carla.TrafficLightState.Green,
            lanelet2_traffic_light_ids=TrafficLightTarget.ALL,
            freeze=False,
            label="no_freeze_test",
        )
        action.execute(world)

        assert tl1._frozen is False
        assert tl2._frozen is False


# ---------------------------------------------------------------------------
# TrafficSignalAction — execute with None (NOP)
# ---------------------------------------------------------------------------


class TestTrafficSignalActionNone:
    def test_nop_does_nothing(self) -> None:
        tl = _FakeTrafficLight()
        world = _FakeWorld([tl])

        action = TrafficSignalAction(
            state=carla.TrafficLightState.Green,
            lanelet2_traffic_light_ids=None,
            label="nop_test",
        )
        action.execute(world)

        assert tl._state is None
        assert tl._frozen is False


# ---------------------------------------------------------------------------
# TrafficSignalAction — execute with specific Lanelet2 IDs
# ---------------------------------------------------------------------------

# The action resolves its lights through the coordinate module's resolver,
# which the condition and the signal controllers share (#901).
_PATCH_CONTROLLER_ID = (
    "autoware_carla_scenario.coordinate.traffic_light"
    ".lanelet2_traffic_light_id_to_opendrive_controller_id"
)
_PATCH_SIGNAL_IDS = (
    "autoware_carla_scenario.coordinate.traffic_light.get_signal_ids_for_controller"
)


class TestTrafficSignalActionByLanelet2Ids:
    def test_sets_matching_signals_only(self) -> None:
        tl1 = _FakeTrafficLight(opendrive_id="sig_1")
        tl2 = _FakeTrafficLight(opendrive_id="sig_other")
        world = _FakeWorld([tl1, tl2])
        state = carla.TrafficLightState.Red

        with (
            patch(_PATCH_CONTROLLER_ID, return_value=100),
            patch(_PATCH_SIGNAL_IDS, return_value=["sig_1"]),
        ):
            action = TrafficSignalAction(
                state=state,
                lanelet2_traffic_light_ids=[242],
                label="specific_ids_test",
            )
            action.execute(world)

        assert tl1._state is state
        assert tl1._frozen is True
        assert tl2._state is None
        assert tl2._frozen is False

    def test_sets_all_matching_signals_for_multiple_ids(self) -> None:
        tl1 = _FakeTrafficLight(opendrive_id="sig_1")
        tl2 = _FakeTrafficLight(opendrive_id="sig_2")
        tl3 = _FakeTrafficLight(opendrive_id="sig_other")
        world = _FakeWorld([tl1, tl2, tl3])
        state = carla.TrafficLightState.Green

        def fake_controller_id(ll2_id: int):
            return {242: 100, 460: 200}.get(ll2_id)

        def fake_signal_ids(controller_id: int):
            return {100: ["sig_1"], 200: ["sig_2"]}.get(controller_id, [])

        with (
            patch(_PATCH_CONTROLLER_ID, side_effect=fake_controller_id),
            patch(_PATCH_SIGNAL_IDS, side_effect=fake_signal_ids),
        ):
            action = TrafficSignalAction(
                state=state,
                lanelet2_traffic_light_ids=[242, 460],
                label="multi_ids_test",
            )
            action.execute(world)

        assert tl1._state is state
        assert tl2._state is state
        assert tl3._state is None

    def test_unknown_lanelet2_id_warns(self) -> None:
        tl = _FakeTrafficLight(opendrive_id="sig_1")
        world = _FakeWorld([tl])

        with (
            patch(_PATCH_CONTROLLER_ID, return_value=None),
            patch(_PATCH_SIGNAL_IDS, return_value=[]),
        ):
            action = TrafficSignalAction(
                state=carla.TrafficLightState.Green,
                lanelet2_traffic_light_ids=[999],
                label="unknown_id_test",
            )
            action.execute(world)

        # NOP — nothing should be set
        assert tl._state is None
        assert tl._frozen is False

    def test_freeze_false_for_specific_ids(self) -> None:
        tl = _FakeTrafficLight(opendrive_id="sig_1")
        world = _FakeWorld([tl])
        state = carla.TrafficLightState.Yellow

        with (
            patch(_PATCH_CONTROLLER_ID, return_value=100),
            patch(_PATCH_SIGNAL_IDS, return_value=["sig_1"]),
        ):
            action = TrafficSignalAction(
                state=state,
                lanelet2_traffic_light_ids=[242],
                freeze=False,
                label="no_freeze_specific_test",
            )
            action.execute(world)

        assert tl._state is state
        assert tl._frozen is False


# ---------------------------------------------------------------------------
# TrafficSignalAction — tick + once behaviour
# ---------------------------------------------------------------------------


class TestTrafficSignalActionTick:
    def test_tick_with_elapsed_time(self) -> None:
        """Verify action fires only after elapsed time passes the condition threshold."""
        tl = _FakeTrafficLight()
        world = _FakeWorld([tl])
        state = carla.TrafficLightState.Green

        action = TrafficSignalAction(
            state=state,
            lanelet2_traffic_light_ids=TrafficLightTarget.ALL,
            condition=ElapsedTimeCondition(3.0, label="delay"),
            label="tick_test",
        )

        # Before threshold: should not fire
        action.tick(world, elapsed=2.0)
        assert tl._state is None

        # After threshold: should fire
        action.tick(world, elapsed=3.5)
        assert tl._state is state

    def test_once_prevents_re_execution(self) -> None:
        """Verify once=True prevents the action from firing again."""
        tl = _FakeTrafficLight()
        world = _FakeWorld([tl])
        state1 = carla.TrafficLightState.Green

        action = TrafficSignalAction(
            state=state1,
            lanelet2_traffic_light_ids=TrafficLightTarget.ALL,
            condition=AlwaysTrueCondition(),
            once=True,
            label="once_test",
        )

        action.tick(world, elapsed=0.0)
        assert tl._state is state1
        assert action.done is True

        # Reset the traffic light state to verify no second execution
        tl._state = None
        action.tick(world, elapsed=1.0)
        assert tl._state is None

    def test_once_false_allows_re_execution(self) -> None:
        """Verify once=False allows repeated execution."""
        tl = _FakeTrafficLight()
        world = _FakeWorld([tl])
        state = carla.TrafficLightState.Red

        action = TrafficSignalAction(
            state=state,
            lanelet2_traffic_light_ids=TrafficLightTarget.ALL,
            condition=AlwaysTrueCondition(),
            once=False,
            label="repeat_test",
        )

        action.tick(world, elapsed=0.0)
        assert tl._state is state

        tl._state = None
        action.tick(world, elapsed=1.0)
        assert tl._state is state


# ---------------------------------------------------------------------------
# TrafficSignalAction -- a Lanelet2 light no controller is named after
# ---------------------------------------------------------------------------


@dataclass
class _FakeVector:
    x: float = 0.0
    y: float = 0.0


@dataclass
class _FakeWaypointTransform:
    location: _FakeLocation
    forward: _FakeVector

    def get_forward_vector(self) -> _FakeVector:
        return self.forward


@dataclass
class _FakeWaypoint:
    transform: _FakeWaypointTransform


class _FakeStopLight(_FakeTrafficLight):
    """A light whose lane stops at (x, y), heading (fx, fy)."""

    def __init__(self, x: float, y: float, fx: float, fy: float) -> None:
        super().__init__(opendrive_id="")
        self._stop = _FakeWaypoint(
            _FakeWaypointTransform(_FakeLocation(x, y), _FakeVector(fx, fy))
        )

    def get_stop_waypoints(self) -> list:
        return [self._stop]


class TestTrafficSignalActionByLanes:
    def test_the_light_whose_lane_stops_on_its_lanelets_is_set(self) -> None:
        # Light 77's junction starts at y = 0 on a northbound road, x 0..7.
        own = _FakeStopLight(3.5, 0.5, 0.0, 1.0)
        # The road beside: its lane stops by the line's end, running along it.
        beside = _FakeStopLight(8.0, 1.0, -1.0, 0.0)
        # The opposite approach's, across the junction.
        opposite = _FakeStopLight(-3.5, 20.0, 0.0, -1.0)
        world = _FakeWorld([own, beside, opposite])
        state = carla.TrafficLightState.Red
        with (
            patch(_PATCH_CONTROLLER_ID, return_value=None),
            _on(_ROAD),
        ):
            TrafficSignalAction(
                state=state, lanelet2_traffic_light_ids=[77], label="lanes"
            ).execute(world)
        assert own._state is state and own._frozen
        assert beside._state is None and opposite._state is None

    def test_no_map_sets_nothing(self) -> None:
        light = _FakeStopLight(3.5, 0.5, 0.0, 1.0)
        with (
            patch(_PATCH_CONTROLLER_ID, return_value=None),
            _on(None),
        ):
            TrafficSignalAction(
                state=carla.TrafficLightState.Green,
                lanelet2_traffic_light_ids=[77],
                label="none",
            ).execute(_FakeWorld([light]))
        assert light._state is None


class TestTrafficSignalActionIdsAreChecked:
    """``lanelet2_traffic_light_ids`` is checked as the action is built (#2273)."""

    @pytest.mark.parametrize(
        "ids",
        [123, "123", [True], [242, False], [1.5], [242.0], ["242"], [None]],
        ids=repr,
    )
    def test_what_is_not_a_sequence_of_ids_is_refused(self, ids: Any) -> None:
        with pytest.raises(ValueError, match="lanelet2_traffic_light_ids") as raised:
            TrafficSignalAction(
                state=carla.TrafficLightState.Green,
                lanelet2_traffic_light_ids=ids,
                label="x",
            )
        assert repr(ids) in str(raised.value)
        assert str(raised.value).startswith("x: ")

    def test_any_sequence_of_whole_numbers_is_taken_as_a_list(self) -> None:
        import numpy as np

        given: list[Any] = [
            [242, 460],
            (242, 460),
            range(242, 244),
            [np.int64(242)],
            [],
        ]
        for ids in given:
            action = TrafficSignalAction(
                state=carla.TrafficLightState.Green,
                lanelet2_traffic_light_ids=ids,
                label="x",
            )
            assert action._lanelet2_ids == [int(i) for i in ids]
            assert all(type(i) is int for i in action._lanelet2_ids or [])

    def test_a_generator_is_read_once_and_kept(self) -> None:
        action = TrafficSignalAction(
            state=carla.TrafficLightState.Green,
            lanelet2_traffic_light_ids=(i for i in (242, 460)),  # type: ignore[arg-type]
            label="x",
        )
        assert action._lanelet2_ids == [242, 460]


class TestTrafficSignalActionRouteJunction:
    @pytest.mark.parametrize(
        "junction", [0.5, 1.9, True, False, math.nan, math.inf, "2"]
    )
    def test_a_junction_that_is_not_a_whole_number_is_refused(
        self, junction: Any
    ) -> None:
        # int() would take junction 0.5 as 0 and True as 1 (#1474).
        with pytest.raises(ValueError, match="route_junction"):
            TrafficSignalAction(
                state=carla.TrafficLightState.Green,
                lanelet2_traffic_light_ids=TrafficLightTarget.ROUTE,
                label="x",
                route_junction=junction,
            )

    @pytest.mark.parametrize(
        "junction", [10**400, -(10**400), 10**5000], ids=["huge", "-huge", "unshowable"]
    )
    def test_a_junction_too_large_for_a_float_is_refused(self, junction: int) -> None:
        # float() raised a bare OverflowError (#4572); infinity is refused.
        with pytest.raises(
            ValueError, match="traffic_signal: route_junction must be a whole number"
        ):
            TrafficSignalAction(
                state=carla.TrafficLightState.Green,
                lanelet2_traffic_light_ids=TrafficLightTarget.ROUTE,
                label="traffic_signal",
                route_junction=junction,
            )

    def test_a_negative_junction_is_refused(self) -> None:
        with pytest.raises(ValueError, match="route_junction counts from 0"):
            TrafficSignalAction(
                state=carla.TrafficLightState.Green,
                lanelet2_traffic_light_ids=TrafficLightTarget.ROUTE,
                label="x",
                route_junction=-1,
            )

    def test_a_whole_float_junction_is_read_as_an_int(self) -> None:
        whole: Any = 2.0
        action = TrafficSignalAction(
            state=carla.TrafficLightState.Green,
            lanelet2_traffic_light_ids=TrafficLightTarget.ROUTE,
            label="x",
            route_junction=whole,
        )
        assert action._route_junction == 2
        assert type(action._route_junction) is int


def test_the_log_names_the_state_on_every_python(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """``%s`` of the IntEnum is "0" from Python 3.11 on, not its name (#1904)."""
    import logging

    import typesafe_carla.carla as carla

    world = _FakeWorld([_FakeTrafficLight()])
    action = TrafficSignalAction(
        state=carla.TrafficLightState.Red,
        lanelet2_traffic_light_ids=TrafficLightTarget.ALL,
        label="red",
    )
    with caplog.at_level(logging.INFO):
        action.execute(world)
    assert "set 1 traffic lights to Red " in caplog.text


class TestTrafficSignalActionStateIsChecked:
    """A state given by name is read as the action is built (#3791).

    It was stored as is and raised in ``set_state`` once the action fired.
    """

    @pytest.mark.parametrize("given", ["Red", "RED", "red", 0], ids=repr)
    def test_a_name_or_value_sets_the_member(self, given: Any) -> None:
        light = _FakeTrafficLight()
        action = TrafficSignalAction(given, TrafficLightTarget.ALL, label="red")
        action.execute(_FakeWorld([light]))
        assert light._state is carla.TrafficLightState.Red

    @pytest.mark.parametrize("given", ["Blue", "", 7, -1, True, None, 0.0], ids=repr)
    def test_what_is_no_state_is_refused_naming_the_parameter(self, given: Any) -> None:
        with pytest.raises(ValueError, match="^state must be one of"):
            TrafficSignalAction(given, [242], label="x")
