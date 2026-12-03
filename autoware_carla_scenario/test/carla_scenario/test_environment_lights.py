"""The environment action's street and building lights.

Euro NCAP runs some of its night tests "without street lights": the sun below
the horizon and the level's street lights off.  CARLA's day/night cycle lights
them as the sun sets, so switching them means turning the cycle off first.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest
import typesafe_carla.carla as carla

from autoware_carla_scenario import EnvironmentAction
from autoware_carla_scenario.actions.environment import LIGHT_SWITCHES
from autoware_carla_scenario.authoring import registry
from autoware_carla_scenario.authoring.builders import instantiate_action
from autoware_carla_scenario.authoring.compiler import BuildContext, compile_document
from autoware_carla_scenario.authoring.models import ScenarioDocument
from autoware_carla_scenario.authoring.validator import validate_document


def _world() -> MagicMock:
    world = MagicMock()
    world.get_weather.return_value = carla.WeatherParameters(sun_altitude_angle=70.0)
    manager = world.get_lightmanager.return_value
    # The lights of each group, by the group's value.
    manager.get_all_lights.side_effect = lambda group: [f"light{group}"] * group
    return world


def _manager(world: MagicMock) -> MagicMock:
    return world.get_lightmanager.return_value


_STREET = int(carla.LightGroup.Street)
_BUILDING = int(carla.LightGroup.Building)


class TestTheAction:
    def test_unchanged_by_default_touches_no_light(self) -> None:
        world = _world()
        EnvironmentAction(sun_altitude_angle=-30.0).execute(world)
        world.get_lightmanager.assert_not_called()
        assert not EnvironmentAction(sun_altitude_angle=-30.0).sets_lights

    def test_night_without_street_lights(self) -> None:
        world = _world()
        action = EnvironmentAction(sun_altitude_angle=-30.0, street_lights="off")
        assert action.sets_lights
        action.execute(world)
        manager = _manager(world)
        # The cycle off first, or the weather would light them again.
        manager.set_day_night_cycle.assert_called_once_with(False)
        manager.get_all_lights.assert_called_once_with(_STREET)
        manager.turn_off.assert_called_once_with([f"light{_STREET}"] * _STREET)
        manager.turn_on.assert_not_called()
        assert world.set_weather.call_args[0][0].sun_altitude_angle == -30.0
        names = [c[0] for c in world.mock_calls if c[0] in ("set_weather",)]
        assert names == ["set_weather"]

    def test_the_lights_are_switched_before_the_weather(self) -> None:
        world = _world()
        calls: list[str] = []
        _manager(world).set_day_night_cycle.side_effect = lambda _: calls.append(
            "cycle"
        )
        world.set_weather.side_effect = lambda _: calls.append("weather")
        EnvironmentAction(sun_altitude_angle=-30.0, street_lights="off").execute(world)
        assert calls == ["cycle", "weather"]

    def test_building_lights_on_street_lights_kept(self) -> None:
        world = _world()
        EnvironmentAction(building_lights="on").execute(world)
        manager = _manager(world)
        manager.get_all_lights.assert_called_once_with(_BUILDING)
        manager.turn_on.assert_called_once()
        manager.turn_off.assert_not_called()

    def test_both_groups(self) -> None:
        world = _world()
        EnvironmentAction(street_lights="on", building_lights="off").execute(world)
        manager = _manager(world)
        assert [c.args for c in manager.get_all_lights.call_args_list] == [
            (_STREET,),
            (_BUILDING,),
        ]
        manager.turn_on.assert_called_once_with([f"light{_STREET}"] * _STREET)
        manager.turn_off.assert_called_once_with([f"light{_BUILDING}"] * _BUILDING)

    def test_an_action_switching_lights_alone_is_not_empty(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level("WARNING"):
            EnvironmentAction(street_lights="off", label="dark").execute(_world())
        assert "sets nothing" not in caplog.text

    def test_an_unreadable_episode_still_switches_the_lights(self) -> None:
        """The note for the soft reset reads the episode id; a failing read
        leaves the note out, not the switch (#2849)."""
        from autoware_carla_scenario import world_reset
        from autoware_carla_scenario.actions.environment import (
            _apply_light_switches,
        )

        def unreadable(_: object) -> int:
            raise RuntimeError("no episode")

        world = _world()
        type(world).id = property(unreadable)
        _apply_light_switches(world, "off", "unchanged")
        _manager(world).turn_off.assert_called_once()
        assert not world_reset._LIGHTS_SWITCHED

    @pytest.mark.parametrize("name", ["street_lights", "building_lights"])
    def test_an_unknown_switch_is_refused(self, name: str) -> None:
        with pytest.raises(ValueError, match=name):
            kwargs: dict[str, Any] = {name: "dim"}
            EnvironmentAction(**kwargs)


def test_the_editor_offers_every_switch() -> None:
    assert [o.value for o in registry._LIGHT_SWITCHES] == list(LIGHT_SWITCHES)
    spec = registry.get_action_spec("environment")
    assert spec is not None
    fields = {f.name: f for f in spec.fields}
    for name in ("street_lights", "building_lights"):
        assert fields[name].default == "unchanged"
        assert fields[name].kind == "select"


def _document(**params: Any) -> ScenarioDocument:
    spec = registry.get_action_spec("environment")
    assert spec is not None
    values = registry.default_params(spec.fields)
    values.update(params)
    return ScenarioDocument.model_validate(
        {
            "entities": [{"id": "ego", "kind": "ego", "spawn": {"lanelet_id": 242}}],
            "actions": [{"id": "night", "type": "environment", "params": values}],
            "assertions": {
                "pass": [{"type": "elapsed_time", "params": {"duration_seconds": 5.0}}],
                "fail": [{"type": "timeout", "params": {"timeout_seconds": 30.0}}],
            },
        }
    )


def _build(document: ScenarioDocument) -> EnvironmentAction:
    action = instantiate_action(
        compile_document(document).actions[0], BuildContext(scenario=None)
    )
    assert isinstance(action, EnvironmentAction)
    return action


class TestTheCard:
    def test_a_document_without_the_fields_keeps_the_lights(self) -> None:
        """A document written before the fields loads and builds as before."""
        document = ScenarioDocument.model_validate(
            {
                **_document().model_dump(mode="json"),
                "actions": [
                    {
                        "id": "night",
                        "type": "environment",
                        "params": {"sun_altitude_angle": -30.0},
                    }
                ],
            }
        )
        assert not _build(document).sets_lights

    def test_night_without_street_lights_builds(self) -> None:
        document = _document(sun_altitude_angle=-30.0, street_lights="off")
        assert not validate_document(document).errors
        action = _build(document)
        world = _world()
        action.execute(world)
        _manager(world).turn_off.assert_called_once()

    def test_an_unknown_switch_is_a_document_error(self) -> None:
        errors = validate_document(_document(street_lights="dim")).errors
        assert any("street_lights" in i.path for i in errors)


class TestTheRunConfig:
    """``environment.street_lights`` of a run's config (``examples/run.py``)."""

    @staticmethod
    def _add(text: str) -> list[EnvironmentAction]:
        from types import SimpleNamespace

        from omegaconf import OmegaConf

        from autoware_carla_scenario.examples.run import add_environment

        registered: list[EnvironmentAction] = []
        scenario = SimpleNamespace(register_init=registered.append)
        add_environment(OmegaConf.create(text), scenario)  # type: ignore[arg-type]
        return registered

    def test_an_unquoted_off_is_the_switch(self) -> None:
        """Hydra's YAML reads a plain ``off`` as False."""
        (action,) = self._add(
            "environment: {sun_altitude_angle: -30, street_lights: off}"
        )
        world = _world()
        action.execute(world)
        _manager(world).turn_off.assert_called_once()
        assert world.set_weather.call_args[0][0].sun_altitude_angle == -30.0

    def test_a_quoted_switch_and_the_time_of_day(self) -> None:
        (action,) = self._add(
            "environment: {time_of_day: night, building_lights: 'on'}"
        )
        assert action.sets_lights
        assert action.settings["sun_altitude_angle"] < 0.0

    def test_an_unknown_switch_names_the_key(self) -> None:
        with pytest.raises(ValueError, match=r"^environment\.street_lights must be"):
            self._add("environment: {street_lights: dim}")
