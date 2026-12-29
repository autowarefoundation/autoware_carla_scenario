"""VehicleLightsAction: a vehicle's beams, position and fog lights in CARLA.

The beams share CARLA's light state with the turn indicators and the siren
lights, so what matters most is that each keeps the others' bits: an
indicator turned on does not put the beams out, nor the beams the indicator.
"""

from __future__ import annotations

from typing import Any, Optional
from unittest.mock import MagicMock

import pytest
import typesafe_carla.carla as carla

from autoware_carla_scenario import (
    TurnIndicatorAction,
    TurnIndicatorState,
    VehicleLightsAction,
)
from autoware_carla_scenario.action_state import ActionState
from autoware_carla_scenario.authoring import registry
from autoware_carla_scenario.authoring.builders import instantiate_action
from autoware_carla_scenario.authoring.compiler import BuildContext, compile_document
from autoware_carla_scenario.authoring.models import ScenarioDocument
from autoware_carla_scenario.authoring.validator import validate_document
from autoware_carla_scenario.control_domain import ControlConflictError, ControlDomain
from autoware_carla_scenario.utils.turn_indicator import (
    AUTOWARE_DISABLE,
    AUTOWARE_ENABLE_LEFT,
    show_autoware_command,
)
from autoware_carla_scenario.utils.vehicles import (
    LIGHT_SETTINGS,
    set_siren_lights,
    with_light,
    with_vehicle_lights,
)

_POSITION = int(carla.VehicleLightState.Position)
_LOW = int(carla.VehicleLightState.LowBeam)
_HIGH = int(carla.VehicleLightState.HighBeam)
_FOG = int(carla.VehicleLightState.Fog)
_BRAKE = int(carla.VehicleLightState.Brake)
_LEFT = int(carla.VehicleLightState.LeftBlinker)
_RIGHT = int(carla.VehicleLightState.RightBlinker)
_SIREN = int(carla.VehicleLightState.Special1)


def _world(
    light_state: Optional[int] = 0, type_id: str = "vehicle.tesla.model3"
) -> MagicMock:
    """A world holding the ego with *light_state*, or no ego when ``None``."""
    world = MagicMock()
    if light_state is None:
        world.get_actors.return_value = []
        return world
    actor = MagicMock()
    actor.attributes = {"role_name": "ego"}
    actor.type_id = type_id
    # Kept as CARLA keeps it: what was set is what is read back.
    state = [light_state]
    actor.get_light_state.side_effect = lambda: state[0]
    actor.set_light_state.side_effect = lambda value: state.__setitem__(0, value)
    world.get_actors.return_value = [actor]
    return world


def _lights(world: MagicMock) -> int:
    (actor,) = world.get_actors.return_value
    return int(actor.get_light_state())


class TestTheBits:
    @pytest.mark.parametrize(
        ("setting", "expected"),
        [("on", _LOW | _LEFT), ("off", _LEFT & ~_LOW), ("unchanged", _LEFT)],
    )
    def test_one_light(self, setting: str, expected: int) -> None:
        assert with_light(_LEFT, _LOW, setting) == expected

    def test_an_unknown_setting_is_refused(self) -> None:
        with pytest.raises(ValueError, match="dim"):
            with_light(0, _LOW, "dim")

    def test_every_light(self) -> None:
        start = _HIGH | _FOG | _BRAKE | _RIGHT | _SIREN
        lit = with_vehicle_lights(
            start, low_beam="on", high_beam="off", position="on", fog="off"
        )
        assert lit == _LOW | _POSITION | _BRAKE | _RIGHT | _SIREN

    def test_unchanged_keeps_every_bit(self) -> None:
        start = _HIGH | _FOG | _LEFT
        assert with_vehicle_lights(start) == start


class TestTheAction:
    def test_switches_the_beams(self) -> None:
        world = _world(_BRAKE)
        VehicleLightsAction("ego", low_beam="on", fog="on").tick(world, 0.0)
        assert _lights(world) == _BRAKE | _LOW | _FOG

    def test_the_indicator_keeps_the_beams_and_the_beams_the_indicator(
        self,
    ) -> None:
        world = _world(0)
        VehicleLightsAction("ego", low_beam="on", high_beam="on").tick(world, 0.0)
        TurnIndicatorAction("ego", TurnIndicatorState.HAZARD).tick(world, 0.1)
        assert _lights(world) == _LOW | _HIGH | _LEFT | _RIGHT
        VehicleLightsAction("ego", high_beam="off").tick(world, 0.2)
        assert _lights(world) == _LOW | _LEFT | _RIGHT
        TurnIndicatorAction("ego", TurnIndicatorState.OFF).tick(world, 0.3)
        assert _lights(world) == _LOW

    def test_an_autoware_ego_s_commands_keep_the_beams(self) -> None:
        """An Autoware or ROS 2 ego sets its indicators on every command."""
        world = _world(0)
        VehicleLightsAction("ego", low_beam="on").tick(world, 0.0)
        (actor,) = world.get_actors.return_value
        for command in (AUTOWARE_ENABLE_LEFT, AUTOWARE_DISABLE, AUTOWARE_ENABLE_LEFT):
            show_autoware_command(actor, command)
            assert _lights(world) & _LOW
        set_siren_lights(actor, True)
        assert _lights(world) == _LOW | _LEFT | _SIREN

    def test_lights_and_an_indicator_in_one_tick_both_apply(self) -> None:
        """Each writes its own bits of the light state (#4441)."""
        world = _world(0)
        VehicleLightsAction("ego", low_beam="on").tick(world, 0.0)
        TurnIndicatorAction("ego", TurnIndicatorState.LEFT).tick(world, 0.0)
        assert _lights(world) == _LOW | _LEFT
        TurnIndicatorAction("ego", TurnIndicatorState.OFF).tick(world, 0.1)
        VehicleLightsAction("ego", high_beam="on").tick(world, 0.1)
        assert _lights(world) == _LOW | _HIGH

    def test_two_indicators_in_one_tick_conflict(self) -> None:
        world = _world(0)
        TurnIndicatorAction("ego", TurnIndicatorState.LEFT).tick(world, 0.0)
        with pytest.raises(ControlConflictError, match="blinkers.*'Ego'"):
            TurnIndicatorAction("ego", TurnIndicatorState.OFF, label="blinkers").tick(
                world, 0.0
            )
        assert _lights(world) == _LEFT

    def test_the_same_light_twice_in_one_tick_conflicts(self) -> None:
        world = _world(0)
        VehicleLightsAction("ego", low_beam="on", fog="on").tick(world, 0.0)
        VehicleLightsAction("ego", high_beam="on").tick(world, 0.0)
        with pytest.raises(ControlConflictError):
            VehicleLightsAction("ego", fog="off").tick(world, 0.0)
        assert _lights(world) == _LOW | _HIGH | _FOG

    def test_an_override_of_two_lights_stops_both_holders(self) -> None:
        world = _world(0)
        low = VehicleLightsAction("ego", low_beam="on", label="low")
        high = VehicleLightsAction("ego", high_beam="on", label="high")
        low.tick(world, 0.0)
        high.tick(world, 0.0)
        VehicleLightsAction(
            "ego", low_beam="off", high_beam="off", label="both", overrides=True
        ).tick(world, 0.0)
        assert low.state is ActionState.COMPLETE
        assert high.state is ActionState.COMPLETE
        assert _lights(world) == 0

    def test_takes_the_lighting_domain(self) -> None:
        action = VehicleLightsAction("npc1", low_beam="on")
        assert action._control_claims() == [("npc1", ControlDomain.LIGHTING)]

    def test_settings_name_what_it_switches(self) -> None:
        action = VehicleLightsAction("ego", low_beam="on", fog="off")
        assert action.settings == {"low_beam": "on", "fog": "off"}

    def test_a_walker_is_left_alone(self, caplog: pytest.LogCaptureFixture) -> None:
        world = _world(0, type_id="walker.pedestrian.0001")
        with caplog.at_level("WARNING"):
            VehicleLightsAction("ego", low_beam="on").tick(world, 0.0)
        world.get_actors.return_value[0].set_light_state.assert_not_called()
        assert "not a vehicle" in caplog.text

    def test_a_repeating_action_says_a_walker_once_a_run(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Not a vehicle on every firing is said once a run, as not found is
        (#3470); the next run says it again."""
        world = _world(0, type_id="walker.pedestrian.0001")
        action = VehicleLightsAction("ego", low_beam="on", once=False)
        with caplog.at_level("WARNING"):
            for tick in range(5):
                action.tick(world, tick * 0.1)
        assert caplog.text.count("not a vehicle") == 1
        caplog.clear()
        action.reset()
        with caplog.at_level("WARNING"):
            for tick in range(3):
                action.tick(world, tick * 0.1)
        assert caplog.text.count("not a vehicle") == 1

    def test_a_walker_is_said_after_a_missing_entity(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Missing first, then a walker: each is said, once (#3470)."""
        action = VehicleLightsAction("ego", low_beam="on", once=False)
        walker = _world(0, type_id="walker.pedestrian.0001")
        with caplog.at_level("WARNING"):
            for tick, world in enumerate([_world(None)] * 2 + [walker] * 2):
                action.tick(world, tick * 0.1)
        assert caplog.text.count("not found") == 1
        assert caplog.text.count("not a vehicle") == 1

    def test_a_missing_vehicle_is_said(self, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level("WARNING"):
            VehicleLightsAction("ego", low_beam="on").tick(_world(None), 0.0)
        assert "not found" in caplog.text

    @pytest.mark.parametrize("name", ["low_beam", "high_beam", "position", "fog"])
    def test_an_unknown_setting_names_the_light(self, name: str) -> None:
        kwargs: dict[str, Any] = {name: "dim"}
        with pytest.raises(ValueError, match=name):
            VehicleLightsAction("ego", **kwargs)


def _document(actor: str, **params: Any) -> ScenarioDocument:
    spec = registry.get_action_spec("vehicle_lights")
    assert spec is not None
    values = registry.default_params(spec.fields)
    values.update(params)
    return ScenarioDocument.model_validate(
        {
            "entities": [
                {"id": "ego", "kind": "ego", "spawn": {"lanelet_id": 242}},
                {"id": "car", "kind": "vehicle", "spawn": {"lanelet_id": 243}},
                {"id": "moto", "kind": "motorcycle", "spawn": {"lanelet_id": 244}},
                {"id": "ped", "kind": "pedestrian", "spawn": {"lanelet_id": 243}},
            ],
            "actions": [
                {
                    "id": "lights",
                    "type": "vehicle_lights",
                    "actor": actor,
                    "params": values,
                }
            ],
            "assertions": {
                "pass": [{"type": "elapsed_time", "params": {"duration_seconds": 5.0}}],
                "fail": [{"type": "timeout", "params": {"timeout_seconds": 30.0}}],
            },
        }
    )


class TestTheCard:
    def test_the_editor_offers_every_setting(self) -> None:
        assert [o.value for o in registry._VEHICLE_LIGHT_SETTINGS] == list(
            LIGHT_SETTINGS
        )
        spec = registry.get_action_spec("vehicle_lights")
        assert spec is not None
        assert spec.title == "Vehicle Lights"
        assert [f.name for f in spec.fields] == [
            "low_beam",
            "high_beam",
            "position",
            "fog",
        ]
        assert all(f.default == "unchanged" for f in spec.fields)

    @pytest.mark.parametrize("actor", ["ego", "car", "moto"])
    def test_any_vehicle_may_switch_its_lights(self, actor: str) -> None:
        document = _document(actor, low_beam="on")
        assert not validate_document(document).errors
        action = instantiate_action(
            compile_document(document).actions[0], BuildContext(scenario=None)
        )
        assert isinstance(action, VehicleLightsAction)
        assert action.settings == {"low_beam": "on"}

    def test_a_pedestrian_may_not(self) -> None:
        errors = validate_document(_document("ped", low_beam="on")).errors
        assert any("cannot be performed by a pedestrian" in i.message for i in errors)

    def test_an_unknown_setting_is_a_document_error(self) -> None:
        errors = validate_document(_document("ego", fog="dim")).errors
        assert any("fog" in i.path for i in errors)
