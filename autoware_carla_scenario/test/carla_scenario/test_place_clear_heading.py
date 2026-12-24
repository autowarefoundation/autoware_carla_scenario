"""A place without a yaw of its own on no lane -- a roadside or crosswalk
route pose -- is checked clear facing the way a spawn there faces (#4134).

``PlaceClearCondition`` took the heading of such a place from the lane it is
on only, and a roadside or crosswalk place is on none: its rectangle faced
CARLA East.  On a road running North the 4.6 m by 2 m kerb footprint was
checked turned 90 deg, reaching into the traffic lane (passing traffic held
the spawn back) and missing a car parked just ahead (the spawn overlapped
it).  It now faces the place as ``SpawnAction`` does
(:func:`~autoware_carla_scenario.trajectory.resolve.heading_without_yaw`):
along the route, or across the crosswalk.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Optional

import pytest

from autoware_carla_scenario import SpawnAction
from autoware_carla_scenario.conditions import PlaceClearCondition
from autoware_carla_scenario.conditions import place_clear as place_module
from autoware_carla_scenario.coordinate.map_manager import MapManager
from autoware_carla_scenario.trajectory import resolve as resolve_module
from autoware_carla_scenario.trajectory.model import (
    RouteCrosswalkPose,
    RouteRoadsidePose,
)

from .test_spawn_road_height import ROAD_Z, _Map
from .test_spawn_road_height import _World as _EastFacingWorld

#: The place, at the kerb of a route running North: CARLA yaw -90 deg along
#: it, so "ahead" is -y.
PLACE_X, PLACE_Y = 10.0, 20.0
NORTH = -90.0
#: A parked car's footprint (as the condition's docstring names it).
LENGTH, WIDTH = 4.6, 2.0
#: Half the length of the fake world's cars (4.4 m by 1.8 m).
CAR_HALF_LENGTH = 2.2

_ROADSIDE = RouteRoadsidePose(ds=10.0, side="kerb", anchor="junction:0:entry")
_CROSSWALK = RouteCrosswalkPose(junction=0, leg="entry", side="right", along=2.0)


class _World(_EastFacingWorld):
    """:class:`test_spawn_road_height._World` with its road users facing
    *yaw*: cars parked or driving along the route, not across it."""

    def __init__(
        self, actors: dict[int, tuple[str, str, float, float, float]], yaw: float
    ) -> None:
        super().__init__(_Map(ROAD_Z), actors)
        self.yaw = yaw

    def get_snapshot(self) -> Any:
        yaw = self.yaw

        def seen(actor_id: int, x: float, y: float, z: float) -> Any:
            return SimpleNamespace(
                id=actor_id,
                get_transform=lambda: SimpleNamespace(
                    location=SimpleNamespace(x=x, y=y, z=z),
                    rotation=SimpleNamespace(yaw=yaw),
                ),
                get_velocity=lambda: SimpleNamespace(x=0.0, y=0.0, z=0.0),
            )

        class _Snapshot(list):  # type: ignore[type-arg]
            frame = self.frame

        return _Snapshot(seen(i, x, y, z) for i, (_, _, x, y, z) in self.actors.items())


@pytest.fixture(autouse=True)
def _no_offsets(monkeypatch: pytest.MonkeyPatch) -> None:
    """No CARLA map is held: the world's is read."""
    manager = SimpleNamespace(mgrs_offset=(0.0, 0.0), z_offset=0.0, carla_map=None)
    monkeypatch.setattr(MapManager, "get_instance", lambda: manager)


@pytest.fixture
def north_running_route(monkeypatch: pytest.MonkeyPatch) -> None:
    """The place resolves with no yaw of its own; along the route (or
    across the crosswalk), as ``resolve_along_lane`` faces it, it is -90."""

    def resolve(position: Any, reference: Optional[Any] = None) -> Any:
        return (PLACE_X, PLACE_Y, None, None)

    def along(position: Any, reference: Optional[Any] = None) -> Any:
        return (PLACE_X, PLACE_Y, None, NORTH)

    from autoware_carla_scenario.actions import spawn as spawn_module

    for module in (resolve_module, spawn_module):
        monkeypatch.setattr(module, "resolve_position", resolve)
        monkeypatch.setattr(module, "resolve_along_lane", along)


@pytest.fixture
def looked(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """The yaw of every rectangle the condition looks at, looked at for real."""
    yaws: list[float] = []
    occupant = place_module._occupant

    def look(world: Any, x: float, y: float, yaw: float, *rest: Any) -> int:
        yaws.append(yaw)
        return occupant(world, x, y, yaw, *rest)

    monkeypatch.setattr(place_module, "_occupant", look)
    return yaws


def _clear(position: Any, world: _World) -> bool:
    result = PlaceClearCondition(position, LENGTH, WIDTH, label="kerb").check(
        world,  # type: ignore[arg-type]
        0.0,
    )
    return result is not None and result.passed


def _spawn_yaw(position: Any) -> float:
    world = _World({}, NORTH)
    spawn = SpawnAction("npc1", position=position)
    place = spawn._place(world, -1, LENGTH / 2.0, WIDTH / 2.0)  # type: ignore[arg-type]
    assert place is not None
    return place[3]


@pytest.mark.usefixtures("north_running_route")
def test_a_roadside_place_without_a_yaw_faces_along_the_route(
    looked: list[float],
) -> None:
    """The rectangle faces along the route, as the spawn there does."""
    assert _clear(_ROADSIDE, _World({}, NORTH))
    assert looked == [pytest.approx(NORTH)]
    assert _spawn_yaw(_ROADSIDE) == pytest.approx(looked[0])


@pytest.mark.usefixtures("north_running_route")
def test_a_crosswalk_place_without_a_yaw_faces_across_it(
    looked: list[float],
) -> None:
    """A crosswalk place is on no lane either: across the crosswalk."""
    assert _clear(_CROSSWALK, _World({}, NORTH))
    assert looked == [pytest.approx(NORTH)]
    assert _spawn_yaw(_CROSSWALK) == pytest.approx(looked[0])


@pytest.mark.usefixtures("north_running_route")
def test_a_car_parked_just_ahead_along_the_kerb_takes_the_place(
    looked: list[float],
) -> None:
    """A car parked ahead at the kerb, its tail 1.5 m ahead of the place's
    centre -- inside the 2.3 m the footprint reaches along the kerb.  Turned
    East the footprint reached only 1 m ahead, missed it, and the spawn
    overlapped it."""
    tail_ahead = 1.5
    parked = PLACE_Y - (tail_ahead + CAR_HALF_LENGTH)
    world = _World({7: ("vehicle.parked", "car", PLACE_X, parked, ROAD_Z)}, NORTH)
    assert not _clear(_ROADSIDE, world)
    assert looked == [pytest.approx(NORTH)]


@pytest.mark.usefixtures("north_running_route")
def test_a_car_passing_in_the_traffic_lane_leaves_it_clear(
    looked: list[float],
) -> None:
    """A car driving by in the traffic lane beside the kerb, 3 m across from
    the place's centre.  Turned East the footprint reached 2.3 m across, into
    that lane, and passing traffic held the spawn back."""
    world = _World(
        {8: ("vehicle.passing", "car", PLACE_X + 3.0, PLACE_Y, ROAD_Z)}, NORTH
    )
    assert _clear(_ROADSIDE, world)
    assert looked == [pytest.approx(NORTH)]
