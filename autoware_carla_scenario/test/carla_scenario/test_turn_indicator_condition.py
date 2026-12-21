"""TurnIndicatorCondition and TurnIndicatorAction: a vehicle's blinker bits in CARLA."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Optional
from unittest.mock import MagicMock

import pytest

from autoware_carla_scenario import (
    RequestedIndicator,
    TurnIndicatorAction,
    TurnIndicatorCondition,
    TurnIndicatorState,
)
from autoware_carla_scenario.utils.turn_indicator import (
    autoware_report,
    from_autoware_command,
    on_map,
    requested_indicator,
    turn_indicator_state,
    with_turn_indicators,
)

# CARLA's VehicleLightState bits.
_POSITION, _LOW_BEAM, _RIGHT_BLINKER, _LEFT_BLINKER = 0x1, 0x2, 0x10, 0x20


def _world(light_state: Optional[int], type_id: str = "vehicle.tesla.model3"):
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


@pytest.mark.parametrize(
    ("light_state", "expected"),
    [
        (0, TurnIndicatorState.OFF),
        (_POSITION | _LOW_BEAM, TurnIndicatorState.OFF),
        (_LOW_BEAM | _LEFT_BLINKER, TurnIndicatorState.LEFT),
        (_RIGHT_BLINKER, TurnIndicatorState.RIGHT),
        (_LEFT_BLINKER | _RIGHT_BLINKER, TurnIndicatorState.HAZARD),
    ],
)
def test_the_blinker_bits_name_the_state(
    light_state: int, expected: TurnIndicatorState
) -> None:
    assert turn_indicator_state(light_state) is expected


def test_passes_while_the_vehicle_shows_the_state() -> None:
    condition = TurnIndicatorCondition("ego", TurnIndicatorState.LEFT, label="left")
    result = condition.check(_world(_LOW_BEAM | _LEFT_BLINKER), elapsed=2.0)
    assert result is not None and result.passed
    assert "left" in result.message
    assert condition.check(_world(_RIGHT_BLINKER), elapsed=2.1) is None


def test_off_means_neither_indicator() -> None:
    condition = TurnIndicatorCondition("ego", TurnIndicatorState.OFF, label="off")
    assert condition.check(_world(_LOW_BEAM), elapsed=0.0) is not None
    assert condition.check(_world(_LEFT_BLINKER), elapsed=0.0) is None


def test_a_missing_entity_or_a_walker_never_passes() -> None:
    condition = TurnIndicatorCondition("ego", TurnIndicatorState.OFF, label="off")
    assert condition.check(_world(None), elapsed=0.0) is None
    walker = _world(0, type_id="walker.pedestrian.0001")
    assert condition.check(walker, elapsed=0.0) is None


def test_details_name_the_state() -> None:
    condition = TurnIndicatorCondition("ego", TurnIndicatorState.RIGHT, label="r")
    details = condition.get_details()
    assert details["state"] == "RIGHT"
    assert details["entity_name"] == "ego"


@pytest.mark.parametrize(
    ("state", "expected"),
    [
        (TurnIndicatorState.OFF, _LOW_BEAM),
        (TurnIndicatorState.LEFT, _LOW_BEAM | _LEFT_BLINKER),
        (TurnIndicatorState.RIGHT, _LOW_BEAM | _RIGHT_BLINKER),
        (TurnIndicatorState.HAZARD, _LOW_BEAM | _LEFT_BLINKER | _RIGHT_BLINKER),
    ],
)
def test_setting_the_indicators_keeps_the_other_lights(
    state: TurnIndicatorState, expected: int
) -> None:
    assert with_turn_indicators(_LOW_BEAM | _RIGHT_BLINKER, state) == expected


def test_the_action_lights_another_vehicle_s_indicators() -> None:
    world = _world(_LOW_BEAM, type_id="vehicle.audi.tt")
    world.get_actors.return_value[0].attributes = {"role_name": "npc1"}
    action = TurnIndicatorAction("npc1", TurnIndicatorState.RIGHT)
    action.execute(world)

    (npc,) = world.get_actors.return_value
    npc.set_light_state.assert_called_once_with(_LOW_BEAM | _RIGHT_BLINKER)
    shows_right = TurnIndicatorCondition(
        "npc1", TurnIndicatorState.RIGHT, label="npc1_right"
    )
    assert shows_right.check(world, elapsed=0.0) is not None


def test_the_action_skips_a_missing_entity_or_a_walker() -> None:
    action = TurnIndicatorAction("ego", TurnIndicatorState.LEFT)
    action.execute(_world(None))  # nothing to set, nothing raised
    walker = _world(0, type_id="walker.pedestrian.0001")
    action.execute(walker)
    walker.get_actors.return_value[0].set_light_state.assert_not_called()


def test_a_repeating_action_says_a_walker_once_a_run(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Not a vehicle on every firing is said once a run, as not found is
    (#3470); the next run says it again, and a missing entity before it does
    not silence it."""
    action = TurnIndicatorAction("ego", TurnIndicatorState.LEFT, once=False)
    walker = _world(0, type_id="walker.pedestrian.0001")
    with caplog.at_level("WARNING"):
        for tick, world in enumerate([_world(None)] * 2 + [walker] * 3):
            action.tick(world, tick * 0.1)
    assert caplog.text.count("not found") == 1
    assert caplog.text.count("not a vehicle") == 1
    caplog.clear()
    action.reset()
    with caplog.at_level("WARNING"):
        for tick in range(3):
            action.tick(walker, tick * 0.1)
    assert caplog.text.count("not a vehicle") == 1


def test_two_names_of_the_ego_in_one_tick_conflict() -> None:
    """The ego under two of its names is one entity's lights (#2273)."""
    from autoware_carla_scenario.control_domain import ControlConflictError

    world = _world(0)
    world.get_actors.return_value[0].attributes = {"role_name": "Ego"}
    left = TurnIndicatorAction("Ego", TurnIndicatorState.LEFT, label="left")
    right = TurnIndicatorAction("hero", TurnIndicatorState.RIGHT, label="right")
    left.tick(world, 0.0)
    with pytest.raises(ControlConflictError):
        right.tick(world, 0.0)
    (ego,) = world.get_actors.return_value
    ego.set_light_state.assert_called_once_with(_LEFT_BLINKER)
    # Released as the tick passes and on close: the next tick is free.
    left.close()
    later = TurnIndicatorAction("ego", TurnIndicatorState.RIGHT, label="later")
    later.tick(world, 0.05)
    assert ego.set_light_state.call_args.args == (_RIGHT_BLINKER,)


def test_the_editor_offers_every_state() -> None:
    """The authoring select lists exactly what may be asked for: every
    state shown, and the two named by the traffic."""
    from autoware_carla_scenario.authoring.registry import _TURN_INDICATOR_STATES

    asked = [m.name for m in RequestedIndicator]
    assert [o.value for o in _TURN_INDICATOR_STATES] == asked
    assert asked == [m.name for m in TurnIndicatorState] + ["KERB", "OFFSIDE"]


def test_autoware_s_command_values_name_the_states() -> None:
    assert from_autoware_command(0) is None  # NO_COMMAND
    assert [from_autoware_command(v) for v in (1, 2, 3)] == [
        TurnIndicatorState.OFF,
        TurnIndicatorState.LEFT,
        TurnIndicatorState.RIGHT,
    ]
    with pytest.raises(ValueError, match="TurnIndicatorsCommand"):
        from_autoware_command(4)


def test_the_report_has_no_hazard() -> None:
    assert [autoware_report(s) for s in TurnIndicatorState] == [1, 2, 3, 1]


# -- indicators named by the traffic ------------------------------------------

#: The map's traffic side (where opposite traffic keeps to) and the blinker
#: towards the kerb there: right-hand traffic keeps opposite traffic on the
#: left, so the kerb is on the right.
_KERB_BLINKER = {"left": _RIGHT_BLINKER, "right": _LEFT_BLINKER}
_OFFSIDE_BLINKER = {"left": _LEFT_BLINKER, "right": _RIGHT_BLINKER}


@pytest.mark.parametrize(
    ("traffic_side", "kerb", "offside"),
    [
        ("left", TurnIndicatorState.RIGHT, TurnIndicatorState.LEFT),
        ("right", TurnIndicatorState.LEFT, TurnIndicatorState.RIGHT),
    ],
)
def test_kerb_and_offside_are_read_by_the_traffic_side(
    traffic_side: str, kerb: TurnIndicatorState, offside: TurnIndicatorState
) -> None:
    assert on_map(RequestedIndicator.KERB, lambda: traffic_side) is kerb
    assert on_map(RequestedIndicator.OFFSIDE, lambda: traffic_side) is offside


def test_a_state_by_direction_does_not_ask_the_traffic_side() -> None:
    def unasked() -> str:
        raise AssertionError("the traffic side is asked for")

    for state in TurnIndicatorState:
        assert on_map(RequestedIndicator[state.name], unasked) is state


def test_every_shown_state_can_be_asked_for() -> None:
    """A state added to TurnIndicatorState and not to RequestedIndicator
    could be shown and never asked for; every other member is named by the
    traffic."""
    shown = {state.name for state in TurnIndicatorState}
    asked = {member.name for member in RequestedIndicator}
    assert shown <= asked
    assert asked - shown == {"KERB", "OFFSIDE"}
    for state in TurnIndicatorState:
        assert requested_indicator(state) is RequestedIndicator[state.name]


def test_a_map_that_does_not_tell_its_traffic_side_refuses_kerb() -> None:
    with pytest.raises(ValueError, match="KERB names a side by the traffic"):
        on_map(RequestedIndicator.KERB, lambda: None)


@pytest.mark.parametrize("traffic", ["right_hand", "left_hand"])
def test_the_loaded_map_tells_its_traffic_side(
    traffic: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autoware_carla_scenario.coordinate.map_manager import MapManager
    from autoware_carla_scenario.route import active

    from . import _route_maps as rm

    lanelet_map = rm.crossroads()
    if traffic == "left_hand":
        lanelet_map = rm.mirrored(lanelet_map)
    # A manager of its own: the map's features are its, and go with it.
    monkeypatch.setattr(MapManager, "_instance", None)
    manager = MapManager.get_instance()
    manager._lanelet_map = lanelet_map
    manager._routing_graph = rm.routing_graph(lanelet_map)
    assert active.map_traffic_side() == ("left" if traffic == "right_hand" else "right")
    assert active.map_features() is manager.features


@pytest.mark.parametrize("traffic_side", ["left", "right"])
def test_the_condition_reads_kerb_on_the_map(
    traffic_side: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autoware_carla_scenario.conditions.composition import turn_indicator

    monkeypatch.setattr(turn_indicator, "map_traffic_side", lambda: traffic_side)
    kerb = TurnIndicatorCondition("ego", RequestedIndicator.KERB, label="kerb")
    assert kerb.check(_world(_KERB_BLINKER[traffic_side]), elapsed=0.0) is not None
    assert kerb.check(_world(_OFFSIDE_BLINKER[traffic_side]), elapsed=0.0) is None
    assert kerb.get_details()["state"] == "KERB"


def test_the_condition_does_not_read_the_map_for_a_shown_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autoware_carla_scenario.conditions.composition import turn_indicator

    def unasked() -> str:
        raise AssertionError("the traffic side is asked for")

    monkeypatch.setattr(turn_indicator, "map_traffic_side", unasked)
    left = TurnIndicatorCondition("ego", RequestedIndicator.LEFT, label="left")
    assert left.check(_world(_LEFT_BLINKER), elapsed=0.0) is not None


@pytest.mark.parametrize("traffic_side", ["left", "right"])
def test_the_action_lights_the_offside_indicator_on_the_map(
    traffic_side: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autoware_carla_scenario.actions import turn_indicator

    monkeypatch.setattr(turn_indicator, "map_traffic_side", lambda: traffic_side)
    world = _world(_LOW_BEAM)
    TurnIndicatorAction("ego", RequestedIndicator.OFFSIDE).execute(world)
    (ego,) = world.get_actors.return_value
    ego.set_light_state.assert_called_once_with(
        _LOW_BEAM | _OFFSIDE_BLINKER[traffic_side]
    )


def test_a_shown_state_is_asked_for_as_itself() -> None:
    hazard = TurnIndicatorCondition("ego", TurnIndicatorState.HAZARD, label="h")
    assert hazard._state is RequestedIndicator.HAZARD


@pytest.mark.parametrize("state", ["KERB", "OFFSIDE", "LEFT"])
def test_a_document_s_state_builds_the_asked_indicator(state: str) -> None:
    from autoware_carla_scenario.authoring import _builders_generated as built

    compiled = SimpleNamespace(
        params={"entity": "ego", "state": state},
        label="t",
        actor_role="ego",
        node=SimpleNamespace(once=True, overrides=False),
    )
    condition = built.build_turn_indicator_condition(compiled, [], None)  # type: ignore[arg-type]
    action = built.build_turn_indicator_action(compiled, None, None, None)  # type: ignore[arg-type]
    assert condition._state is action._state is RequestedIndicator[state]  # type: ignore[attr-defined]
