"""How far a walker drops before it counts as fallen: more than a quarter of
its height (half its box's half-height, ``extent.z``), and at least 0.2 m,
below the lowest it stood over its last looks -- as the module docstring and
docs/trajectory_log.md say (#2847).  A falling person's centre drops about
0.7 m of a 0.9 m half-height, so half the height would miss real falls."""

from __future__ import annotations

from types import SimpleNamespace as NS
from typing import Any

import pytest

from autoware_carla_scenario.npc_collisions import NpcCollisionMonitor

WALKER_ID = 5
#: A 1.8 m walker's box half-height.
HALF = 0.9
STAND_Z = 1.0


def _world(z: float) -> Any:
    transform = NS(
        location=NS(x=0.0, y=0.0, z=z), rotation=NS(pitch=0.0, roll=0.0, yaw=0.0)
    )
    seen = NS(get_transform=lambda: transform)
    snapshot = NS(frame=1, find=lambda actor_id: seen)
    return NS(get_snapshot=lambda: snapshot)


def _drop(by: float, half: float = HALF) -> list[Any]:
    monitor = NpcCollisionMonitor()
    monitor._walkers = {WALKER_ID: (float("nan"),) * 3 + (half,)}  # type: ignore[assignment]
    monitor._names = {WALKER_ID: "w"}
    for look in range(10):
        assert monitor._look_for_falls(_world(STAND_Z), 0.25 * look) == []
    return monitor._look_for_falls(_world(STAND_Z - by), 3.0)


@pytest.mark.parametrize(("by", "fallen"), [(0.4, False), (0.5, True)])
def test_a_drop_past_a_quarter_of_its_height_is_a_fall(by: float, fallen: bool) -> None:
    # A quarter of 1.8 m is 0.45 m.
    assert bool(_drop(by)) is fallen


@pytest.mark.parametrize(("by", "fallen"), [(0.15, False), (0.25, True)])
def test_a_short_walker_falls_no_less_than_0_2_m(by: float, fallen: bool) -> None:
    assert bool(_drop(by, half=0.3)) is fallen
