"""How far a walker drops before it counts as fallen: more than a quarter of
its height (half its box's half-height, ``extent.z``), and at least 0.2 m,
below the lowest it stood over its last looks -- as the module docstring and
docs/trajectory_log.md say (#2847).  A falling person's centre drops about
0.7 m of a 0.9 m half-height, so half the height would miss real falls."""

from __future__ import annotations

from types import SimpleNamespace as NS
from typing import Any

import pytest

from autoware_carla_scenario.collision_events import CollisionEventMonitor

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
    monitor = CollisionEventMonitor()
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


# -- An unreadable pose is no reading (#3656) ---------------------------------

NAN = float("nan")


class _Actors(list):  # type: ignore[type-arg]
    def filter(self, pattern: str) -> list[Any]:
        return []


def _posed(walker: Any, z: float, pitch: float = 0.0, roll: float = 0.0) -> None:
    walker.pose = NS(
        location=NS(x=0.0, y=0.0, z=z), rotation=NS(pitch=pitch, roll=roll, yaw=0.0)
    )


def _ticking_world() -> tuple[Any, Any, list[int]]:
    """A world with one walker no entity stands for, whose pose the test
    sets; the ids of the walkers destroyed."""
    destroyed: list[int] = []
    walker = NS(
        id=WALKER_ID,
        type_id="walker.pedestrian.0001",
        attributes={},
        bounding_box=NS(extent=NS(z=HALF)),
        destroy=lambda: destroyed.append(WALKER_ID),
    )
    _posed(walker, STAND_Z)
    seen = NS(get_transform=lambda: walker.pose)
    snapshot = NS(frame=1, find=lambda actor_id: seen)
    world = NS(
        get_snapshot=lambda: snapshot,
        get_actors=lambda: _Actors([walker]),
        get_actor=lambda actor_id: walker,
    )
    return world, walker, destroyed


@pytest.mark.parametrize(
    "bad",
    [
        {"z": NAN},
        {"z": STAND_Z, "pitch": NAN},
        {"z": STAND_Z, "roll": NAN},
    ],
    ids=["z", "pitch", "roll"],
)
def test_one_nan_in_a_walkers_pose_is_no_fall(bad: dict[str, float]) -> None:
    world, walker, destroyed = _ticking_world()
    monitor = CollisionEventMonitor()
    falls: list[Any] = []
    despawned: list[Any] = []
    for tick in range(400):  # 0.05 s ticks: 20 s
        elapsed = 0.05 * tick
        if tick == 60:  # 3.00 s, a fall check
            _posed(walker, **bad)
        elif tick == 61:
            _posed(walker, STAND_Z)
        _, fallen, gone = monitor.tick(world, elapsed)
        falls += fallen
        despawned += gone
    assert not monitor._broken
    assert falls == []
    assert despawned == []
    assert destroyed == []
    assert monitor._heights[WALKER_ID] == [STAND_Z] * 4
    # Still looked at: it tips over later and is seen fallen.
    _posed(walker, STAND_Z, pitch=80.0)
    _, fallen, _ = monitor.tick(world, 0.05 * 400)
    assert [fall.id for fall in fallen] == [WALKER_ID]
