"""SUMO's turn signals on the CARLA vehicles it drives (#4356)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from autoware_carla_scenario.traffic import TurnDirection
from autoware_carla_scenario.traffic.sumo.backend import _turn_signal
from autoware_carla_scenario.utils.turn_indicator import (
    TurnIndicatorState,
    turn_indicators_of,
    with_turn_indicators,
)

from .test_traffic_sumo import (  # noqa: F401 - the fixtures
    _HAS_SUMO,
    _prepared,
    crossroads,
    left_hand_crossroads,
)

LEFT, RIGHT = TurnIndicatorState.LEFT, TurnIndicatorState.RIGHT
OFF, HAZARD = TurnIndicatorState.OFF, TurnIndicatorState.HAZARD
#: A light of CARLA's that is no indicator.
_BEAM = 2

needs_sumo = pytest.mark.skipif(not _HAS_SUMO, reason="needs the `sumo` extra")


@pytest.mark.parametrize(
    ("signals", "state"),
    [(0, OFF), (1, RIGHT), (2, LEFT), (3, HAZARD), (4, HAZARD), (8, OFF), (9, RIGHT)],
)
def test_sumo_s_signal_bits(signals: int, state: TurnIndicatorState) -> None:
    assert _turn_signal(signals) == state


def _turning(
    network: Path, tmp_path: Path, direction: TurnDirection, **options: Any
) -> Any:
    """A backend whose NPC is to turn *direction* at the crossroads."""
    backend, world, npc, _ego = _prepared(network, tmp_path, **options)
    npc.lights = _BEAM
    entity = next(iter(backend._driven.values()))
    backend.tick(world, 0.0)
    backend.turn_at_junction(entity, world, direction)
    return backend, world, npc, entity


def _until_lit(backend: Any, world: Any, npc: Any, first: int = 1) -> int:
    for i in range(first, first + 400):
        backend.tick(world, i * 0.05)
        if turn_indicators_of(npc) != OFF:
            return i
    raise AssertionError("no turn signal in 20 s")


@needs_sumo
@pytest.mark.parametrize("control", ["teleport", "physics"])
@pytest.mark.parametrize(
    ("direction", "state"), [(TurnDirection.LEFT, LEFT), (TurnDirection.RIGHT, RIGHT)]
)
def test_a_turning_vehicle_signals_and_stops_signalling(
    crossroads: Path,  # noqa: F811
    tmp_path: Path,
    direction: TurnDirection,
    state: TurnIndicatorState,
    control: str,
) -> None:
    at = (-80.0, 1.75 if direction is TurnDirection.LEFT else 5.25)
    backend, world, npc, _ = _turning(
        crossroads, tmp_path, direction, npc_at=at, vehicle_control=control
    )
    try:
        # SUMO signals from some seconds before the junction: from the start,
        # here, or soon after.
        seen = [OFF]
        for i in range(1, 500):
            backend.tick(world, i * 0.05)
            if not backend._driven:
                break
            shown = turn_indicators_of(npc)
            if seen[-1] != shown:
                seen.append(shown)
            assert npc.lights & _BEAM  # its other lights are left alone
            if seen == [OFF, state, OFF]:
                break
        assert seen == [OFF, state, OFF]
    finally:
        backend.close()


@needs_sumo
@pytest.mark.parametrize(
    ("direction", "state"), [(TurnDirection.LEFT, LEFT), (TurnDirection.RIGHT, RIGHT)]
)
def test_the_sides_are_the_same_where_traffic_keeps_left(
    left_hand_crossroads: Path,  # noqa: F811
    tmp_path: Path,
    direction: TurnDirection,
    state: TurnIndicatorState,
) -> None:
    at = (-80.0, -5.25 if direction is TurnDirection.LEFT else -1.75)
    backend, world, npc, _ = _turning(
        left_hand_crossroads, tmp_path, direction, npc_at=at, ego_at=(-110.0, -1.75)
    )
    try:
        _until_lit(backend, world, npc)
        assert turn_indicators_of(npc) == state
    finally:
        backend.close()


@needs_sumo
def test_a_scenario_s_indicators_are_not_sumo_s_to_switch(
    crossroads: Path,  # noqa: F811
    tmp_path: Path,
) -> None:
    backend, world, npc, entity = _turning(crossroads, tmp_path, TurnDirection.RIGHT)
    try:
        i = _until_lit(backend, world, npc)
        # As TurnIndicatorAction does: the backend is told, then it is set.
        backend.take_lights(entity, with_turn_indicators(0, HAZARD))
        assert turn_indicators_of(npc) == RIGHT
        npc.lights = with_turn_indicators(npc.lights, LEFT)
        for k in range(i + 1, i + 200):
            backend.tick(world, k * 0.05)
            assert turn_indicators_of(npc) == LEFT
    finally:
        backend.close()


@needs_sumo
def test_taking_the_beams_puts_sumo_s_signal_out(
    crossroads: Path,  # noqa: F811
    tmp_path: Path,
) -> None:
    backend, world, npc, entity = _turning(crossroads, tmp_path, TurnDirection.RIGHT)
    try:
        _until_lit(backend, world, npc)
        backend.take_lights(entity, _BEAM)
        assert npc.lights == _BEAM
    finally:
        backend.close()


@needs_sumo
def test_a_released_vehicle_stops_signalling_until_resumed(
    crossroads: Path,  # noqa: F811
    tmp_path: Path,
) -> None:
    backend, world, npc, entity = _turning(crossroads, tmp_path, TurnDirection.RIGHT)
    try:
        i = _until_lit(backend, world, npc)
        backend.release(entity, world)
        assert turn_indicators_of(npc) == OFF
        backend.tick(world, (i + 1) * 0.05)
        assert turn_indicators_of(npc) == OFF
        backend.resume(entity, world)
        _until_lit(backend, world, npc, i + 2)
        assert turn_indicators_of(npc) == RIGHT
    finally:
        backend.close()


@needs_sumo
def test_a_bicycle_shows_no_signal(crossroads: Path, tmp_path: Path) -> None:  # noqa: F811
    backend, world, npc, _ = _turning(crossroads, tmp_path, TurnDirection.RIGHT)
    npc.attributes["base_type"] = "bicycle"
    signalled = False
    (sumo_id,) = backend._driven
    try:
        for i in range(1, 300):
            backend.tick(world, i * 0.05)
            if sumo_id not in backend._traci.vehicle.getIDList():
                break
            signalled |= backend._traci.vehicle.getSignals(sumo_id) & 3 != 0
            assert npc.lights == _BEAM
        assert signalled
    finally:
        backend.close()
