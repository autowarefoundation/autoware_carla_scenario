"""A spawn place with no height of its own is on the road surface under it
(#3441): a ``MapPose`` without ``z``, a crosswalk or roadside route pose.

It was put at CARLA z = 0: on a road at z = -10 a vehicle was put 10 m above
it, and the clearance check, run at z = 0, took a car standing on the place
for one on another level, so the place read as clear.  The road is read the
way a trajectory's vertex without a height is
(:func:`~autoware_carla_scenario.trajectory.resolve.road_height`), near the
height of the entity the place is written against, or near 0.
"""

from __future__ import annotations

import itertools
import logging
from types import SimpleNamespace
from typing import Any, Optional
from unittest.mock import MagicMock

import pytest
import typesafe_carla.carla as carla

from autoware_carla_scenario import SpawnAction
from autoware_carla_scenario.actions import spawn as spawn_module
from autoware_carla_scenario.coordinate.map_manager import MapManager
from autoware_carla_scenario.trajectory import resolve as resolve_module
from autoware_carla_scenario.trajectory.model import (
    MapPose,
    RouteCrosswalkPose,
    RouteRoadsidePose,
)

_EPISODES = itertools.count(344100)

#: The road's height, well below 0.
ROAD_Z = -10.0
#: Two roads stacked over the same point, for the hint: the lower and the upper.
LOWER_Z, UPPER_Z = -8.0, -1.0


class _Map:
    """A CARLA map with one road at *decks*' heights, projected onto the one
    nearest the queried location in 3D, as CARLA does; none with no decks."""

    def __init__(self, *decks: float) -> None:
        self.decks = decks
        self.queried: list[float] = []

    def get_waypoint(self, location: Any, project_to_road: bool = True) -> Any:
        self.queried.append(float(location.z))
        if not self.decks:
            return None
        deck = min(self.decks, key=lambda z: abs(z - float(location.z)))
        return SimpleNamespace(
            transform=SimpleNamespace(
                location=SimpleNamespace(x=location.x, y=location.y, z=deck)
            )
        )


class _World:
    """Road users ``id: (type id, role, x, y, z)`` facing +x, a 4.4 m by
    1.8 m box standing on the road at their origin, on the map *carla_map*."""

    def __init__(
        self,
        carla_map: _Map,
        actors: dict[int, tuple[str, str, float, float, float]],
    ) -> None:
        self.map = carla_map
        self.actors = actors
        self.id = next(_EPISODES)  # a fresh episode: nothing cached
        self.frame = 1

    def get_map(self) -> _Map:
        return self.map

    def get_snapshot(self) -> Any:
        def seen(actor_id: int, x: float, y: float, z: float) -> Any:
            return SimpleNamespace(
                id=actor_id,
                get_transform=lambda: SimpleNamespace(
                    location=SimpleNamespace(x=x, y=y, z=z),
                    rotation=SimpleNamespace(yaw=0.0),
                ),
                get_velocity=lambda: SimpleNamespace(x=0.0, y=0.0, z=0.0),
            )

        class _Snapshot(list):  # type: ignore[type-arg]
            frame = self.frame

        return _Snapshot(seen(i, x, y, z) for i, (_, _, x, y, z) in self.actors.items())

    def get_actor(self, actor_id: int) -> Any:
        if actor_id not in self.actors:
            return None
        return SimpleNamespace(
            id=actor_id,
            type_id=self.actors[actor_id][0],
            bounding_box=SimpleNamespace(
                extent=SimpleNamespace(x=2.2, y=0.9, z=0.8),
                location=SimpleNamespace(x=0.0, y=0.0, z=0.8),
            ),
        )

    def get_actors(self) -> list[Any]:
        found = []
        for actor_id, (_, role, x, y, z) in self.actors.items():
            actor = MagicMock()
            actor.id = actor_id
            actor.attributes = {"role_name": role}
            actor.get_location.return_value = carla.Location(x, y, z)
            actor.get_transform.return_value = carla.Transform(
                carla.Location(x, y, z), carla.Rotation(yaw=0.0)
            )
            found.append(actor)
        return found


@pytest.fixture(autouse=True)
def _no_offsets(monkeypatch: pytest.MonkeyPatch) -> None:
    """The map's frame is CARLA's with y flipped, and no CARLA map is held:
    the world's is read."""
    manager = SimpleNamespace(mgrs_offset=(0.0, 0.0), z_offset=0.0, carla_map=None)
    monkeypatch.setattr(MapManager, "get_instance", lambda: manager)


def _place(
    world: _World, position: Any, shift_max: float = 4.0
) -> Optional[tuple[float, float, float, float]]:
    spawn = SpawnAction("npc1", position=position, shift_max=shift_max)
    return spawn._place(world, -1, 2.4, 1.0)  # type: ignore[arg-type]


def _resolving(monkeypatch: pytest.MonkeyPatch, name: str, fake: Any) -> None:
    """*fake* for the resolver *name*, both where the spawn places with it and
    where the heading of a place without a yaw is looked up
    (``heading_without_yaw``)."""
    monkeypatch.setattr(spawn_module, name, fake)
    monkeypatch.setattr(resolve_module, name, fake)


def test_a_map_pose_without_a_height_is_on_the_road_under_it(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The issue's repro: a car stands on the place, on a road at z = -10."""
    world = _World(_Map(ROAD_Z), {1: ("vehicle.parked", "car", 10.0, 20.0, ROAD_Z)})
    with caplog.at_level(logging.WARNING, logger=spawn_module.__name__):
        place = _place(world, MapPose(10.0, -20.0, yaw=0.0))
    assert place is not None
    assert place[:3] == pytest.approx((10.0, 20.0, ROAD_Z))
    # Read at the road's height, the car standing on the place is found.
    assert "on actor 1 standing there" in caplog.text


def test_it_is_as_a_place_with_that_height_written() -> None:
    world = _World(_Map(ROAD_Z), {1: ("vehicle.parked", "car", 10.0, 20.0, ROAD_Z)})
    without = _place(world, MapPose(10.0, -20.0, yaw=0.0))
    world.frame += 1
    given = _place(world, MapPose(10.0, -20.0, yaw=0.0, z=ROAD_Z))
    assert without == pytest.approx(given)


def test_with_no_road_under_it_it_is_at_0() -> None:
    world = _World(_Map(), {})
    place = _place(world, MapPose(10.0, -20.0, yaw=0.0))
    assert place == pytest.approx((10.0, 20.0, 0.0, 0.0))


def test_a_height_of_its_own_is_kept() -> None:
    world = _World(_Map(ROAD_Z), {})
    place = _place(world, MapPose(10.0, -20.0, yaw=0.0, z=3.0))
    assert place == pytest.approx((10.0, 20.0, 3.0, 0.0))
    assert world.map.queried == []


def test_one_written_against_the_ego_reads_the_road_near_the_ego(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Where roads are stacked, a roadside place counted from the ego is on
    the road the ego is on, not the deck nearest 0."""
    world = _World(
        _Map(LOWER_Z, UPPER_Z), {1: ("vehicle.ego", "Ego", 0.0, 20.0, LOWER_Z)}
    )
    monkeypatch.setattr(
        spawn_module,
        "resolve_along_lane",
        lambda position, reference: (10.0, 20.0, None, 0.0),
    )
    place = _place(world, RouteRoadsidePose(ds=10.0))
    assert place is not None
    assert place[2] == pytest.approx(LOWER_Z)
    assert world.map.queried == [pytest.approx(LOWER_Z)]


def test_a_crosswalk_of_the_route_reads_the_road_near_the_ego(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A crosswalk of the ego's route, on stacked decks: on the road the ego
    is on, not the deck nearest 0."""
    world = _World(
        _Map(LOWER_Z, UPPER_Z), {1: ("vehicle.ego", "Ego", 0.0, 20.0, LOWER_Z)}
    )
    monkeypatch.setattr(
        spawn_module,
        "resolve_position",
        lambda position, reference: (10.0, 20.0, None, 0.0),
    )
    place = _place(
        world, RouteCrosswalkPose(junction=0, leg="entry", side="right", along=2.0)
    )
    assert place is not None
    assert place[2] == pytest.approx(LOWER_Z)
    assert world.map.queried == [pytest.approx(LOWER_Z)]


def test_one_counted_from_an_anchor_reads_the_road_near_the_ego(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A route pose counted from a named point of the route lies on the
    ego's route too: read near the ego, on the deck the ego is on."""
    world = _World(
        _Map(LOWER_Z, UPPER_Z), {1: ("vehicle.ego", "Ego", 0.0, 20.0, LOWER_Z)}
    )
    monkeypatch.setattr(
        spawn_module,
        "resolve_position",
        lambda position, reference: (10.0, 20.0, None, 0.0),
    )
    place = _place(world, RouteRoadsidePose(ds=10.0, anchor="junction:0:entry"))
    assert place is not None
    assert place[2] == pytest.approx(LOWER_Z)
    assert world.map.queried == [pytest.approx(LOWER_Z)]


def test_a_roadside_place_without_a_yaw_faces_along_the_route(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A roadside place is on no lane to take a heading from: it faces along
    the route, as a place written against an entity does, not East (a
    vehicle parked at the kerb of a road running North stood across it)."""
    world = _World(_Map(ROAD_Z), {1: ("vehicle.ego", "Ego", 0.0, 20.0, ROAD_Z)})
    # The route runs North: CARLA yaw -90 deg along it; no yaw of its own.
    _resolving(
        monkeypatch,
        "resolve_position",
        lambda position, reference: (10.0, 20.0, None, None),
    )
    _resolving(
        monkeypatch,
        "resolve_along_lane",
        lambda position, reference: (10.0, 20.0, None, -90.0),
    )
    place = _place(world, RouteRoadsidePose(ds=10.0, anchor="junction:0:entry"))
    assert place is not None
    assert place[3] == pytest.approx(-90.0)


def test_a_roadside_place_with_a_yaw_keeps_it(monkeypatch: pytest.MonkeyPatch) -> None:
    world = _World(_Map(ROAD_Z), {1: ("vehicle.ego", "Ego", 0.0, 20.0, ROAD_Z)})
    monkeypatch.setattr(
        spawn_module,
        "resolve_position",
        lambda position, reference: (10.0, 20.0, None, 45.0),
    )
    place = _place(
        world, RouteRoadsidePose(ds=10.0, anchor="junction:0:entry", yaw=0.5)
    )
    assert place is not None
    assert place[3] == pytest.approx(45.0)


def test_a_crosswalk_place_without_a_yaw_faces_across_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A crosswalk place is on no lane either: it faces across the crosswalk,
    as the pose says, not East (#3512)."""
    world = _World(_Map(ROAD_Z), {1: ("vehicle.ego", "Ego", 0.0, 20.0, ROAD_Z)})
    _resolving(
        monkeypatch,
        "resolve_position",
        lambda position, reference: (10.0, 20.0, None, None),
    )
    _resolving(
        monkeypatch,
        "resolve_along_lane",
        lambda position, reference: (10.0, 20.0, None, -90.0),
    )
    place = _place(
        world, RouteCrosswalkPose(junction=0, leg="entry", side="right", along=2.0)
    )
    assert place is not None
    assert place[3] == pytest.approx(-90.0)
