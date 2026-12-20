"""Unit tests for TrafficSignalCondition (no CARLA required)."""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from typing import Any, List
from unittest.mock import MagicMock, patch

import pytest
import typesafe_carla.carla as carla

from autoware_carla_scenario.conditions.traffic_signal import (
    TrafficSignalCondition,
)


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
    """Minimal traffic light stub with get_state() support."""

    _ids = iter(range(1, 1_000_000))

    def __init__(
        self,
        opendrive_id: str = "",
        state: object = None,
    ) -> None:
        self.id = next(_FakeTrafficLight._ids)
        self._state = state
        self._opendrive_id = opendrive_id
        self.type_id = "traffic.traffic_light"

    def get_opendrive_id(self) -> str:
        return self._opendrive_id

    def get_state(self) -> object:
        return self._state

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
# Patch targets
# ---------------------------------------------------------------------------

# The condition resolves its lights through the coordinate module's resolver,
# which the action and the signal controllers share (#901).
_PATCH_CONTROLLER_ID = (
    "autoware_carla_scenario.coordinate.traffic_light"
    ".lanelet2_traffic_light_id_to_opendrive_controller_id"
)
_PATCH_SIGNAL_IDS = (
    "autoware_carla_scenario.coordinate.traffic_light.get_signal_ids_for_controller"
)


# ---------------------------------------------------------------------------
# Tests: state match / mismatch
# ---------------------------------------------------------------------------


class TestTrafficSignalConditionStateMatch:
    """Tests for basic state matching."""

    def test_state_match_returns_passed(self) -> None:
        expected = carla.TrafficLightState.Green
        tl = _FakeTrafficLight(opendrive_id="sig_1", state=expected)
        world = _FakeWorld([tl])

        with (
            patch(_PATCH_CONTROLLER_ID, return_value=100),
            patch(_PATCH_SIGNAL_IDS, return_value=["sig_1"]),
        ):
            cond = TrafficSignalCondition(
                lanelet2_regulatory_element_id=242,
                expected_state=expected,
                label="green_check",
            )
            result = cond.check(world, elapsed=1.0)

        assert result is not None
        assert result.passed is True

    def test_state_mismatch_returns_none(self) -> None:
        """A light in another state has not fired (#662).

        Any non-``None`` result fires a pass condition or an action trigger,
        so a ``passed=False`` here would pass the run, or start the action,
        while the light is red.
        """
        expected = carla.TrafficLightState.Green
        actual = carla.TrafficLightState.Red
        tl = _FakeTrafficLight(opendrive_id="sig_1", state=actual)
        world = _FakeWorld([tl])

        with (
            patch(_PATCH_CONTROLLER_ID, return_value=100),
            patch(_PATCH_SIGNAL_IDS, return_value=["sig_1"]),
        ):
            cond = TrafficSignalCondition(
                lanelet2_regulatory_element_id=242,
                expected_state=expected,
                label="mismatch_check",
            )
            result = cond.check(world, elapsed=1.0)

        assert result is None

    def test_fires_once_the_light_turns_to_the_expected_state(self) -> None:
        green = int(carla.TrafficLightState.Green)
        red = int(carla.TrafficLightState.Red)
        tl = _FakeTrafficLight(opendrive_id="sig_1", state=red)
        world = _FakeWorld([tl])

        with (
            patch(_PATCH_CONTROLLER_ID, return_value=100),
            patch(_PATCH_SIGNAL_IDS, return_value=["sig_1"]),
        ):
            cond = TrafficSignalCondition(
                lanelet2_regulatory_element_id=242,
                expected_state=green,
                label="wait_for_green",
            )
            assert cond.check(world, elapsed=0.05) is None
            tl._state = green
            result = cond.check(world, elapsed=0.10)

        assert result is not None
        assert result.passed is True

    def test_does_not_trigger_an_action_while_red(self) -> None:
        """As an action trigger, a red light holds the action back (#662)."""
        from autoware_carla_scenario.actions.base import BaseAction

        class _Recording(BaseAction):
            def __init__(self, condition: TrafficSignalCondition) -> None:
                super().__init__(label="start_npc", condition=condition)
                self.executions = 0

            def execute(self, world: object) -> None:
                self.executions += 1

        green = int(carla.TrafficLightState.Green)
        red = int(carla.TrafficLightState.Red)
        world = _FakeWorld([_FakeTrafficLight(opendrive_id="sig_1", state=red)])

        with (
            patch(_PATCH_CONTROLLER_ID, return_value=100),
            patch(_PATCH_SIGNAL_IDS, return_value=["sig_1"]),
        ):
            action = _Recording(
                TrafficSignalCondition(
                    lanelet2_regulatory_element_id=242,
                    expected_state=green,
                    label="wait_for_green",
                )
            )
            action.tick(world, elapsed=0.05)

        assert action.executions == 0


# ---------------------------------------------------------------------------
# Tests: no matching actors
# ---------------------------------------------------------------------------


class TestTrafficSignalConditionNoActors:
    """Tests for missing actor scenarios."""

    def test_no_matching_actors_returns_none(self) -> None:
        expected = carla.TrafficLightState.Green
        tl = _FakeTrafficLight(opendrive_id="sig_other", state=expected)
        world = _FakeWorld([tl])

        with (
            patch(_PATCH_CONTROLLER_ID, return_value=100),
            patch(_PATCH_SIGNAL_IDS, return_value=["sig_1"]),
        ):
            cond = TrafficSignalCondition(
                lanelet2_regulatory_element_id=242,
                expected_state=expected,
                label="no_actors_check",
            )
            result = cond.check(world, elapsed=1.0)

        assert result is None

    def test_no_matching_actors_warns_once(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A condition that cannot fire says why, once rather than every tick."""
        expected = carla.TrafficLightState.Green
        world = _FakeWorld([_FakeTrafficLight(opendrive_id="other", state=expected)])

        with (
            patch(_PATCH_CONTROLLER_ID, return_value=100),
            patch(_PATCH_SIGNAL_IDS, return_value=["sig_1"]),
            caplog.at_level(logging.WARNING),
        ):
            cond = TrafficSignalCondition(
                lanelet2_regulatory_element_id=242,
                expected_state=expected,
                label="no_actors_warn",
            )
            cond.check(world, elapsed=1.0)
            cond.check(world, elapsed=2.0)

        warnings = [r for r in caplog.records if "no_actors_warn" in r.getMessage()]
        assert len(warnings) == 1
        assert "242" in warnings[0].getMessage()


# ---------------------------------------------------------------------------
# Tests: controller ID resolution failure
# ---------------------------------------------------------------------------


class TestTrafficSignalConditionResolutionFailure:
    """Tests for signal ID resolution failures."""

    def test_controller_not_found_returns_none(self) -> None:
        """Resolution failure returns None (retry on next tick)."""
        expected = carla.TrafficLightState.Green
        world = _FakeWorld([])

        with (
            patch(_PATCH_CONTROLLER_ID, return_value=None),
        ):
            cond = TrafficSignalCondition(
                lanelet2_regulatory_element_id=999,
                expected_state=expected,
                label="resolution_fail",
            )
            result = cond.check(world, elapsed=1.0)

        assert result is None

    def test_empty_signal_ids_returns_none(self) -> None:
        """Controller found but no signal IDs returns None."""
        expected = carla.TrafficLightState.Green
        world = _FakeWorld([])

        with (
            patch(_PATCH_CONTROLLER_ID, return_value=100),
            patch(_PATCH_SIGNAL_IDS, return_value=[]),
        ):
            cond = TrafficSignalCondition(
                lanelet2_regulatory_element_id=242,
                expected_state=expected,
                label="empty_signals",
            )
            result = cond.check(world, elapsed=1.0)

        assert result is None


# ---------------------------------------------------------------------------
# Tests: multiple actors
# ---------------------------------------------------------------------------


class TestTrafficSignalConditionMultipleActors:
    """Tests for multiple traffic light actor scenarios."""

    def test_all_actors_match_returns_passed(self) -> None:
        expected = carla.TrafficLightState.Green
        tl1 = _FakeTrafficLight(opendrive_id="sig_1", state=expected)
        tl2 = _FakeTrafficLight(opendrive_id="sig_2", state=expected)
        world = _FakeWorld([tl1, tl2])

        with (
            patch(_PATCH_CONTROLLER_ID, return_value=100),
            patch(_PATCH_SIGNAL_IDS, return_value=["sig_1", "sig_2"]),
        ):
            cond = TrafficSignalCondition(
                lanelet2_regulatory_element_id=242,
                expected_state=expected,
                label="all_match",
            )
            result = cond.check(world, elapsed=1.0)

        assert result is not None
        assert result.passed is True

    def test_partial_mismatch_returns_none(self) -> None:
        expected = int(carla.TrafficLightState.Green)
        actual_wrong = int(carla.TrafficLightState.Red)
        tl1 = _FakeTrafficLight(opendrive_id="sig_1", state=expected)
        tl2 = _FakeTrafficLight(opendrive_id="sig_2", state=actual_wrong)
        world = _FakeWorld([tl1, tl2])

        with (
            patch(_PATCH_CONTROLLER_ID, return_value=100),
            patch(_PATCH_SIGNAL_IDS, return_value=["sig_1", "sig_2"]),
        ):
            cond = TrafficSignalCondition(
                lanelet2_regulatory_element_id=242,
                expected_state=expected,
                label="partial_mismatch",
            )
            result = cond.check(world, elapsed=1.0)

        assert result is None
        assert cond.get_details()["last_mismatch"] == "sig_2=Red"


# ---------------------------------------------------------------------------
# Tests: signal ID caching
# ---------------------------------------------------------------------------


class TestTrafficSignalConditionCaching:
    """Tests for signal ID resolution caching behaviour."""

    def test_signal_ids_are_cached_after_first_resolution(self) -> None:
        expected = carla.TrafficLightState.Green
        tl = _FakeTrafficLight(opendrive_id="sig_1", state=expected)
        world = _FakeWorld([tl])

        mock_ctrl = MagicMock(return_value=100)
        mock_sig = MagicMock(return_value=["sig_1"])

        with (
            patch(_PATCH_CONTROLLER_ID, mock_ctrl),
            patch(_PATCH_SIGNAL_IDS, mock_sig),
        ):
            cond = TrafficSignalCondition(
                lanelet2_regulatory_element_id=242,
                expected_state=expected,
                label="cache_test",
            )
            # First call resolves
            cond.check(world, elapsed=1.0)
            # Second call should use cache
            cond.check(world, elapsed=2.0)

        mock_ctrl.assert_called_once_with(242)
        mock_sig.assert_called_once_with(100)

    def test_failed_resolution_is_not_cached(self) -> None:
        """Resolution failure should not be cached — allow retry."""
        expected = carla.TrafficLightState.Green
        tl = _FakeTrafficLight(opendrive_id="sig_1", state=expected)
        world = _FakeWorld([tl])

        mock_ctrl = MagicMock(side_effect=[None, 100])
        mock_sig = MagicMock(return_value=["sig_1"])

        with (
            patch(_PATCH_CONTROLLER_ID, mock_ctrl),
            patch(_PATCH_SIGNAL_IDS, mock_sig),
        ):
            cond = TrafficSignalCondition(
                lanelet2_regulatory_element_id=242,
                expected_state=expected,
                label="retry_test",
            )
            # First call fails resolution
            result1 = cond.check(world, elapsed=1.0)
            assert result1 is None

            # Second call succeeds
            result2 = cond.check(world, elapsed=2.0)
            assert result2 is not None
            assert result2.passed is True

        assert mock_ctrl.call_count == 2


# ---------------------------------------------------------------------------
# Tests: get_details()
# ---------------------------------------------------------------------------


class TestTrafficSignalConditionGetDetails:
    """Tests for structured detail reporting."""

    def test_get_details_before_resolution(self) -> None:
        cond = TrafficSignalCondition(
            lanelet2_regulatory_element_id=242,
            expected_state=carla.TrafficLightState.Green,
            label="details_test",
        )
        details = cond.get_details()

        assert details["lanelet2_regulatory_element_id"] == 242
        assert details["expected_state"] == "Green"
        assert details["cached_signal_ids"] is None

    def test_get_details_after_resolution(self) -> None:
        expected = carla.TrafficLightState.Green
        tl = _FakeTrafficLight(opendrive_id="sig_1", state=expected)
        world = _FakeWorld([tl])

        with (
            patch(_PATCH_CONTROLLER_ID, return_value=100),
            patch(_PATCH_SIGNAL_IDS, return_value=["sig_1"]),
        ):
            cond = TrafficSignalCondition(
                lanelet2_regulatory_element_id=242,
                expected_state=expected,
                label="details_resolved",
            )
            cond.check(world, elapsed=1.0)

        details = cond.get_details()
        assert details["cached_signal_ids"] == ["sig_1"]


# ---------------------------------------------------------------------------
# Tests: empty label raises ValueError
# ---------------------------------------------------------------------------


class TestTrafficSignalConditionValidation:
    """Tests for constructor validation."""

    def test_empty_label_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="label must not be empty"):
            TrafficSignalCondition(
                lanelet2_regulatory_element_id=242,
                expected_state=carla.TrafficLightState.Green,
                label="",
            )


class TestTrafficSignalConditionParametersAreChecked:
    """A state given by name, and the id, are read as the condition is built (#3791).

    A name never equalled the state a light shows, so the condition never
    fired; a string or a boolean id resolved to no light.
    """

    @pytest.mark.parametrize(
        "given",
        [carla.TrafficLightState.Green, "Green", "GREEN", "green", 2],
        ids=repr,
    )
    def test_a_name_or_value_fires_on_the_light_showing_it(self, given: Any) -> None:
        light = _FakeTrafficLight(
            opendrive_id="sig_1", state=int(carla.TrafficLightState.Green)
        )
        with (
            patch(_PATCH_CONTROLLER_ID, return_value=100),
            patch(_PATCH_SIGNAL_IDS, return_value=["sig_1"]),
        ):
            cond = TrafficSignalCondition(242, given, label="g")
            result = cond.check(_FakeWorld([light]), elapsed=1.0)
        assert cond._expected_state is carla.TrafficLightState.Green
        assert result is not None and result.passed is True
        assert cond.get_details()["expected_state"] == "Green"

    @pytest.mark.parametrize("given", ["Blue", "", 7, -1, True, None, 2.0], ids=repr)
    def test_what_is_no_state_is_refused_naming_the_parameter(self, given: Any) -> None:
        with pytest.raises(ValueError, match="^expected_state must be one of"):
            TrafficSignalCondition(242, given, label="g")

    @pytest.mark.parametrize("given", [True, "242", 242.0, 1.5, None], ids=repr)
    def test_an_id_that_is_not_a_whole_number_is_refused(self, given: Any) -> None:
        with pytest.raises(
            ValueError, match="^g: lanelet2_regulatory_element_id"
        ) as raised:
            TrafficSignalCondition(given, carla.TrafficLightState.Green, label="g")
        assert repr(given) in str(raised.value)

    def test_a_numpy_integer_id_is_read_as_an_int(self) -> None:
        import numpy as np

        given: Any = np.int64(242)
        cond = TrafficSignalCondition(given, carla.TrafficLightState.Green, label="g")
        assert cond._lanelet2_id == 242
        assert type(cond._lanelet2_id) is int
