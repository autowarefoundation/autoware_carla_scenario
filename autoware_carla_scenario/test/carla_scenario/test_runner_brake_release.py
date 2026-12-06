"""The held brakes come off before the initial speeds are given: a
vehicle's inputs follow its control at Chaos's rates (a full brake falls at
10/s), so a brake let go of on the tick a speed is given bled 0.9 km/h off a
10 km/h start."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from autoware_carla_scenario.constants import FIXED_DELTA_SECONDS
from autoware_carla_scenario.scenario_runner import (
    BRAKE_RELEASE_S,
    _brake_release_ticks,
)


def _world(dt: float) -> SimpleNamespace:
    settings = SimpleNamespace(fixed_delta_seconds=dt, synchronous_mode=True)
    snapshot = SimpleNamespace(timestamp=SimpleNamespace(delta_seconds=dt))
    return SimpleNamespace(get_settings=lambda: settings, get_snapshot=lambda: snapshot)


@pytest.mark.parametrize(("dt", "ticks"), [(0.05, 2), (0.1, 1), (0.02, 5), (0.2, 1)])
def test_the_brakes_get_whole_ticks_enough_to_come_off(dt: float, ticks: int) -> None:
    assert _brake_release_ticks(_world(dt)) == ticks
    assert ticks * dt >= BRAKE_RELEASE_S - 1e-9


def test_a_world_whose_tick_cannot_be_read_ticks_the_default() -> None:
    expected = _brake_release_ticks(_world(FIXED_DELTA_SECONDS))
    assert _brake_release_ticks(SimpleNamespace()) == expected
