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
        assert [c.args for c in manager.get_all_lights.call_args_list] == [
            (_STREET,),
            (_BUILDING,),
        ]
        manager.turn_off.assert_called_once_with([f"light{_STREET}"] * _STREET)
        # The building lights follow the sun, which has set (#3407).
        manager.turn_on.assert_called_once_with([f"light{_BUILDING}"] * _BUILDING)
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

    def test_building_lights_on_street_lights_follow_the_sun(self) -> None:
        world = _world()
        EnvironmentAction(building_lights="on").execute(world)
        manager = _manager(world)
        assert [c.args for c in manager.get_all_lights.call_args_list] == [
            (_BUILDING,),
            (_STREET,),
        ]
        manager.turn_on.assert_called_once_with([f"light{_BUILDING}"] * _BUILDING)
        # The world's sun is up: the street lights are off, as the cycle has them.
        manager.turn_off.assert_called_once_with([f"light{_STREET}"] * _STREET)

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


class _CycleLights:
    """A level's light manager with CARLA's day/night cycle: while the cycle
    is on, a weather change lights both groups when the sun is below the
    horizon and puts them out otherwise; while it is off, the lights keep
    their state."""

    def __init__(self, on: bool) -> None:
        self.cycle = True
        self.on = {_STREET: on, _BUILDING: on}
        self.calls: list[str] = []

    def set_day_night_cycle(self, active: bool) -> None:
        self.calls.append(f"cycle {active}")
        self.cycle = active

    def get_all_lights(self, group: int) -> list[int]:
        return [group]

    def turn_on(self, lights: list[int]) -> None:
        self.calls.append(f"on {lights}")
        for group in lights:
            self.on[group] = True

    def turn_off(self, lights: list[int]) -> None:
        self.calls.append(f"off {lights}")
        for group in lights:
            self.on[group] = False


class _CycleWorld:
    """A world of its own episode, its weather and its :class:`_CycleLights`."""

    _next_id = 3407_000

    def __init__(self, sun_altitude_angle: float) -> None:
        _CycleWorld._next_id += 1
        self.id = _CycleWorld._next_id
        self.weather = carla.WeatherParameters(sun_altitude_angle=sun_altitude_angle)
        self.lights = _CycleLights(sun_altitude_angle < 0.0)

    def get_lightmanager(self) -> _CycleLights:
        return self.lights

    def get_weather(self) -> carla.WeatherParameters:
        return carla.WeatherParameters(
            sun_altitude_angle=self.weather.sun_altitude_angle
        )

    def set_weather(self, weather: carla.WeatherParameters) -> None:
        self.weather = weather
        if self.lights.cycle:
            night = weather.sun_altitude_angle < 0.0
            self.lights.on = {_STREET: night, _BUILDING: night}

    def state(self) -> tuple[bool, bool]:
        """Whether the street and the building lights are on."""
        return self.lights.on[_STREET], self.lights.on[_BUILDING]


def _run(world: _CycleWorld, **kwargs: Any) -> None:
    EnvironmentAction(**kwargs).execute(world)  # type: ignore[arg-type]


class TestAnUnchangedGroupFollowsTheSun:
    """Once a switch turned the day/night cycle off, a group left
    ``unchanged`` is lit with the sun as the cycle would light it (#3407)."""

    def test_night_without_street_lights_from_a_day_world(self) -> None:
        """The documented example: the buildings are lit at night."""
        world = _CycleWorld(70.0)
        _run(world, sun_altitude_angle=-30.0, street_lights="off")
        assert world.state() == (False, True)
        assert not world.lights.cycle

    def test_later_actions_move_the_unchanged_group_with_the_sun(self) -> None:
        world = _CycleWorld(70.0)
        _run(world, sun_altitude_angle=-30.0, street_lights="off")
        # Back to day: nothing is switched, yet the cycle is off.
        _run(world, sun_altitude_angle=45.0)
        assert world.state() == (False, False)
        # Night again: the buildings follow, the street lights keep their switch.
        _run(world, sun_altitude_angle=-10.0)
        assert world.state() == (False, True)
        assert not world.lights.cycle

    def test_a_later_action_without_a_sun_keeps_both(self) -> None:
        """Clouds alone: the unchanged group stays as the current sun has it,
        the switched one keeps its switch."""
        world = _CycleWorld(70.0)
        _run(world, sun_altitude_angle=-30.0, street_lights="off")
        _run(world, cloudiness=60.0)
        assert world.state() == (False, True)
        assert world.weather.cloudiness == 60.0
        assert world.weather.sun_altitude_angle == -30.0

    def test_a_switch_by_day_then_the_night(self) -> None:
        world = _CycleWorld(70.0)
        _run(world, building_lights="off")
        assert world.state() == (False, False)
        _run(world, sun_altitude_angle=-30.0)
        assert world.state() == (True, False)

    def test_a_switch_alone_reads_the_current_sun(self) -> None:
        world = _CycleWorld(-30.0)
        _run(world, street_lights="off")
        assert world.state() == (False, True)

    def test_nothing_switched_leaves_the_lights_to_the_cycle(self) -> None:
        world = _CycleWorld(70.0)
        _run(world, sun_altitude_angle=-30.0)
        _run(world, sun_altitude_angle=45.0)
        assert world.lights.calls == []
        assert world.lights.cycle
        assert world.state() == (False, False)

    def test_both_groups_switched_keep_their_switches(self) -> None:
        world = _CycleWorld(70.0)
        _run(world, street_lights="on", building_lights="off")
        assert world.state() == (True, False)
        for sun in (-30.0, 45.0, -5.0):
            _run(world, sun_altitude_angle=sun)
            assert world.state() == (True, False)
        assert world.lights.calls == [
            "cycle False",
            f"on [{_STREET}]",
            f"off [{_BUILDING}]",
        ]

    def test_another_episode_starts_with_the_cycle(self) -> None:
        """The switches are the episode's: a new world's are its own."""
        _run(_CycleWorld(70.0), street_lights="off")
        world = _CycleWorld(70.0)
        _run(world, sun_altitude_angle=-30.0)
        assert world.lights.calls == []
        assert world.state() == (True, True)
