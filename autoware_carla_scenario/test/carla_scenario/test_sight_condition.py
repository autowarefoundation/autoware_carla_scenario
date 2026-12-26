"""Blind spots behind other road users' bounding boxes and the map's static
background (``entity_sight`` and ``place_sight``)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Optional
from unittest.mock import MagicMock

import pytest
import typesafe_carla.carla as carla

from autoware_carla_scenario import (
    CarlaWorldPose,
    EntitySightCondition,
    PlaceSightCondition,
    SightLayer,
    SightState,
)
from autoware_carla_scenario.authoring.models import ScenarioDocument
from autoware_carla_scenario.authoring.validator import validate_document
from autoware_carla_scenario.conditions.composition import sight
from autoware_carla_scenario.route.sight import StaticBackground
from autoware_carla_scenario.utils.body_axes import body_axes
from autoware_carla_scenario.utils.sight_box import SightBox

from ._fake_world import FakeActorList

CAR = (4.6, 2.0, 1.5)
TRUCK = (8.0, 2.5, 3.5)
ADULT = (0.5, 0.5, 1.8)
CHILD = (0.4, 0.4, 1.1)


def _actor(
    actor_id: int,
    role: str,
    size: tuple[float, float, float],
    x: float,
    y: float = 0.0,
    *,
    z: float = 0.0,
    yaw: float = 0.0,
    pitch: float = 0.0,
    kind: str = "vehicle.any",
    ahead: float = 0.0,
) -> Any:
    """An actor standing on the ground at height *z*, its box *ahead* m
    forward of its origin."""
    transform = carla.Transform(
        carla.Location(x, y, z), carla.Rotation(yaw=yaw, pitch=pitch)
    )
    length, width, height = size
    actor = MagicMock()
    actor.id = actor_id
    actor.type_id = kind
    actor.attributes = {"role_name": role}
    actor.get_transform.return_value = transform
    actor.get_location.return_value = transform.location
    actor.bounding_box = carla.BoundingBox(
        carla.Location(ahead, 0.0, height / 2.0),
        carla.Vector3D(length / 2.0, width / 2.0, height / 2.0),
    )
    return actor


def _world(*actors: Any) -> Any:
    world = MagicMock()
    world.get_actors.return_value = FakeActorList(actors)
    return world


def _ego() -> Any:
    return _actor(1, "Ego", CAR, 0.0)


def _ped(size: tuple[float, float, float] = ADULT, x: float = 20.0) -> Any:
    return _actor(2, "ped", size, x, kind="walker.any")


def _hidden(world: Any, **kwargs: Any) -> bool:
    """Whether 'ped' is hidden from the ego; exactly one state holds."""
    kwargs.setdefault("layer", SightLayer.DYNAMIC)
    hidden = EntitySightCondition("Ego", "ped", label="h", **kwargs)
    visible = EntitySightCondition(
        "Ego", "ped", state=SightState.VISIBLE, label="v", **kwargs
    )
    holds = hidden.check(world, 1.0) is not None
    assert (visible.check(world, 1.0) is not None) is not holds
    return holds


def test_nothing_between_is_visible() -> None:
    assert not _hidden(_world(_ego(), _ped()))


def test_a_truck_between_hides_and_is_named() -> None:
    world = _world(_ego(), _ped(), _actor(3, "truck", TRUCK, 12.0))
    condition = EntitySightCondition("Ego", "ped", layer=SightLayer.DYNAMIC, label="h")
    result = condition.check(world, 1.0)
    assert result is not None and result.passed
    assert "truck" in result.message
    assert condition.get_details()["hidden_by"] == ["truck"]


def test_the_blind_spot_moves_with_the_truck() -> None:
    held = [
        _hidden(_world(_ego(), _ped(), _actor(3, "truck", TRUCK, 12.0, y)))
        for y in (-8.0, 0.0, 8.0)
    ]
    assert held == [False, True, False]


def test_a_low_car_hides_a_child_and_not_an_adult() -> None:
    car = _actor(3, "car", CAR, 16.0)
    assert _hidden(_world(_ego(), _ped(CHILD), car))
    assert not _hidden(_world(_ego(), _ped(ADULT), car))


def test_a_higher_eye_sees_over_a_low_car() -> None:
    world = _world(_ego(), _ped(CHILD), _actor(3, "car", CAR, 12.0))
    assert _hidden(world)
    assert not _hidden(world, eye_height=5.0)


def test_half_hidden_is_visible_and_two_hide_together() -> None:
    # Each covers one side of the car behind them.
    target = _actor(2, "ped", CAR, 30.0)
    left = _actor(3, "left", TRUCK, 14.0, -1.2)
    right = _actor(4, "right", TRUCK, 14.0, 1.2)
    assert not _hidden(_world(_ego(), target, left))
    assert not _hidden(_world(_ego(), target, right))
    assert _hidden(_world(_ego(), target, left, right))


def test_the_box_is_turned_and_offset_as_carla_has_it() -> None:
    # Across the line of sight, 6 m to the side: only its box offset, turned
    # with it to +y, brings it in between.
    ped = _ped()
    offset = _actor(3, "truck", TRUCK, 12.0, -6.0, yaw=90.0, ahead=6.0)
    centred = _actor(3, "truck", TRUCK, 12.0, -6.0, yaw=90.0)
    assert _hidden(_world(_ego(), ped, offset))
    assert not _hidden(_world(_ego(), ped, centred))


def test_a_pitched_box_is_pitched() -> None:
    box = SightBox.of_actor(_actor(3, "t", (10.0, 2.0, 1.0), 0.0, pitch=45.0))
    # Its nose is up: over the origin's front, not over its back.
    assert box.cuts((3.0, -5.0, 3.5), (3.0, 5.0, 3.5))
    assert not box.cuts((-3.0, -5.0, 3.5), (-3.0, 5.0, 3.5))


def test_the_axes_are_unreals_whatever_the_client() -> None:
    # Read off the angles: the ue5-dev client's own vectors turn the pitch
    # the other way.  A quarter turn about each axis.
    def axes(
        pitch: float = 0.0, yaw: float = 0.0, roll: float = 0.0
    ) -> list[tuple[float, ...]]:
        return [
            tuple(round(v, 6) + 0.0 for v in axis)
            for axis in body_axes(pitch, yaw, roll)
        ]

    assert axes(pitch=90.0) == [(0, 0, 1), (0, 1, 0), (-1, 0, 0)]
    assert axes(yaw=90.0) == [(0, 1, 0), (-1, 0, 0), (0, 0, 1)]
    assert axes(roll=90.0) == [(1, 0, 0), (0, 0, -1), (0, 1, 0)]


def test_a_line_along_a_side_is_not_cut() -> None:
    box = SightBox.standing(0.0, 0.0, 0.0, 0.0, 4.0, 2.0, 2.0)
    assert not box.cuts((-9.0, 1.0, 1.0), (9.0, 1.0, 1.0))
    assert box.cuts((-9.0, 0.9, 1.0), (9.0, 0.9, 1.0))
    # It ends before the box, or starts after it.
    assert not box.cuts((-9.0, 0.0, 1.0), (-2.0, 0.0, 1.0))
    assert not box.cuts((3.0, 0.0, 1.0), (9.0, 0.0, 1.0))


def test_a_long_offset_box_far_from_its_origin_still_hides() -> None:
    # Its origin is 30 m off the sight line, its box on it: not ruled out.
    far = _actor(3, "truck", TRUCK, 12.0, -30.0, yaw=90.0, ahead=30.0)
    assert _hidden(_world(_ego(), _ped(), far))


def test_props_hide_and_what_is_parked_under_the_map_does_not() -> None:
    board = _actor(3, "", (0.3, 4.0, 3.0), 12.0, kind="static.prop.board")
    assert _hidden(_world(_ego(), _ped(), board))
    sensor = _actor(3, "", (0.3, 4.0, 3.0), 12.0, kind="sensor.any")
    assert not _hidden(_world(_ego(), _ped(), sensor))
    parked = _actor(3, "truck", TRUCK, 12.0, z=-500.0)
    assert not _hidden(_world(_ego(), _ped(), parked))


@pytest.mark.parametrize("state", list(SightState))
def test_an_absent_or_parked_entity_is_neither(state: SightState) -> None:
    condition = EntitySightCondition(
        "Ego", "ped", state, layer=SightLayer.DYNAMIC, label="c"
    )
    parked = _actor(2, "ped", ADULT, 20.0, z=-500.0, kind="walker.any")
    assert condition.check(_world(_ego()), 0.0) is None
    assert condition.check(_world(_ego(), parked), 0.0) is None
    assert condition.check(_world(_ped()), 0.0) is None


class _Wall:
    """A background hiding what lies beyond *x* on the side y > 0 of the
    map frame (CARLA's y < 0)."""

    def __init__(self, x: float) -> None:
        self.x = x
        self.asked = 0

    def ground_at(self, x: float, y: float) -> Optional[float]:
        return 0.0

    def visible(self, eye: Any, targets: Sequence[Any]) -> list[bool]:
        self.asked += 1
        return [not (t[0] > self.x and t[1] > 0.0) for t in targets]

    def __len__(self) -> int:
        return 1


def test_the_static_background_hides_too(monkeypatch: pytest.MonkeyPatch) -> None:
    wall = _Wall(15.0)
    monkeypatch.setattr(sight, "static_background", lambda: StaticBackground(wall))

    def ped(y: float) -> Any:
        return _actor(2, "ped", ADULT, 20.0, y, kind="walker.any")

    condition = EntitySightCondition("Ego", "ped", label="h")
    assert condition.check(_world(_ego(), ped(-3.0)), 0.0) is not None
    assert condition.get_details()["hidden_by"] == ["the static background"]
    # CARLA's y > 0 is the map's y < 0: the open side.
    assert condition.check(_world(_ego(), ped(3.0)), 0.0) is None
    assert not _hidden(_world(_ego(), ped(-3.0)))
    # Half behind the wall, half behind a truck: hidden by both.
    truck = _actor(3, "truck", TRUCK, 12.0, 1.2)
    assert not _hidden(_world(_ego(), _ped(), truck))
    assert _hidden(_world(_ego(), _ped(), truck), layer=SightLayer.ALL)
    # What road users hide already is not asked of the background.
    asked = wall.asked
    truck = _actor(3, "truck", TRUCK, 12.0)
    assert condition.check(_world(_ego(), _ped(), truck), 0.0) is not None
    assert wall.asked == asked


def test_each_layer_hides_on_its_own(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        sight, "static_background", lambda: StaticBackground(_Wall(15.0))
    )
    behind_wall = _actor(2, "ped", ADULT, 20.0, -3.0, kind="walker.any")
    truck = _actor(3, "truck", TRUCK, 12.0)
    open_road = _world(_ego(), behind_wall)
    in_traffic = _world(
        _ego(), _actor(2, "ped", ADULT, 20.0, 0.5, kind="walker.any"), truck
    )
    held = {
        layer: (_hidden(open_road, layer=layer), _hidden(in_traffic, layer=layer))
        for layer in SightLayer
    }
    assert held == {
        SightLayer.ALL: (True, True),
        SightLayer.DYNAMIC: (False, True),
        SightLayer.STATIC: (True, False),
    }


def test_a_map_without_a_background(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sight, "static_background", lambda: None)
    world = _world(_ego(), _ped(), _actor(3, "truck", TRUCK, 12.0))
    assert _hidden(world, layer=SightLayer.ALL)
    with pytest.raises(ValueError, match="layer STATIC needs the point cloud map"):
        _hidden(world, layer=SightLayer.STATIC)


def test_a_place_is_hidden_before_anyone_stands_there() -> None:
    condition = PlaceSightCondition(
        "Ego", CarlaWorldPose(20.0, 0.0, 0.0, 0.0), layer=SightLayer.DYNAMIC, label="p"
    )
    assert condition.check(_world(_ego()), 0.0) is None
    truck = _actor(3, "truck", TRUCK, 12.0)
    result = condition.check(_world(_ego(), truck), 0.0)
    assert result is not None and "truck" in result.message
    car = _actor(3, "car", CAR, 16.0)
    assert condition.check(_world(_ego(), car), 0.0) is None
    low = PlaceSightCondition(
        "Ego",
        CarlaWorldPose(20.0, 0.0, 0.0, 0.0),
        height=1.0,
        layer=SightLayer.DYNAMIC,
        label="p",
    )
    assert low.check(_world(_ego(), car), 0.0) is not None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"state": "GONE"},
        {"eye_height": -1.0},
        {"eye_height": float("nan")},
        {"layer": "WALLS"},
        {"length": 0.0},
        {"height": 0.0},
        {"height": True},
    ],
)
def test_bad_arguments_are_refused(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match=next(iter(kwargs))):
        PlaceSightCondition(
            "Ego", CarlaWorldPose(0.0, 0.0, 0.0, 0.0), label="p", **kwargs
        )


def test_a_place_card_needs_a_place() -> None:
    def problems(params: dict[str, Any]) -> list[str]:
        document = ScenarioDocument.model_validate(
            {
                "entities": [
                    {"id": "ego", "kind": "ego", "spawn": {"lanelet_id": 243}}
                ],
                "assertions": {
                    "pass": [
                        {
                            "type": "place_sight",
                            "params": {"observer": "ego", **params},
                        }
                    ]
                },
            }
        )
        return [i.path for i in validate_document(document).errors]

    assert any(path.endswith(".lanelet_id") for path in problems({}))
    assert not any("pass" in path for path in problems({"lanelet_id": 243}))
