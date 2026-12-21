"""SpawnAction with a prop: one added to the world and taken away by name
(#447; PropAction until 1.0).

The Lanelet2 position is placed on the synthetic crossroads of
:mod:`._route_maps`, standing in the MapManager with no offset (CARLA's frame
is the map's with y flipped): W_IN1 runs east from x = -110 at y = -1.75.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any, Optional

import numpy as np
import pytest

from autoware_carla_scenario import DespawnAction, SpawnAction
from autoware_carla_scenario.actions import spawn as prop_module
from autoware_carla_scenario.actions.base import check_required_blueprints
from autoware_carla_scenario.coordinate.poses import CarlaWorldPose, Lanelet2Pose
from autoware_carla_scenario.trajectory.model import RelativeLanePose

from . import _route_maps as rm
from .test_adversity_feasible_condition import crossroads as crossroads  # noqa: F401


class _Prop:
    def __init__(self, blueprint: str, transform: Any) -> None:
        self.blueprint, self.transform = blueprint, transform
        self.destroyed = False

    def destroy(self) -> None:
        self.destroyed = True


class _World:
    id = 1

    def __init__(self, ground: Optional[float] = 0.5) -> None:
        self.ground = ground
        self.spawned: list[_Prop] = []

    def get_blueprint_library(self) -> Any:
        def find(name: str) -> list[str]:
            # A prop CARLA does not have: static.prop.no_such.
            known = name.startswith("static.prop.") and "no_such" not in name
            return [name] if known else []

        return SimpleNamespace(filter=find)

    def get_map(self) -> Any:
        if self.ground is None:
            return SimpleNamespace(get_waypoint=lambda *a, **k: None)
        ground = SimpleNamespace(
            transform=SimpleNamespace(location=SimpleNamespace(z=self.ground))
        )
        return SimpleNamespace(get_waypoint=lambda *a, **k: ground)

    def get_actors(self) -> list[Any]:
        return []

    def try_spawn_actor(self, blueprint: str, transform: Any) -> Optional[_Prop]:
        prop = _Prop(blueprint, transform)
        self.spawned.append(prop)
        return prop


@pytest.fixture(autouse=True)
def _no_props_standing() -> Iterator[None]:
    prop_module._STANDING.clear()
    yield
    prop_module._STANDING.clear()


def _add(name: str, position: Any, **kwargs: Any) -> SpawnAction:
    return SpawnAction(name=name, position=position, **kwargs)


def test_a_prop_is_added_on_the_road_and_removed_by_name() -> None:
    world = _World()
    added = _add(
        "box", CarlaWorldPose(10.0, -3.0, 9.0, yaw=90.0), blueprint="static.prop.box01"
    )
    added.tick(world, 0.0)  # type: ignore[arg-type]
    (box,) = world.spawned
    assert box.blueprint == "static.prop.box01"
    location = box.transform.location
    # On the road surface (0.5), a little above it; the pose's own z unused.
    assert (location.x, location.y, location.z) == pytest.approx((10.0, -3.0, 0.55))
    assert box.transform.rotation.yaw == pytest.approx(90.0)
    assert prop_module.standing_props() == ["box"]
    removed = DespawnAction(name="box")
    removed.tick(world, 0.1)  # type: ignore[arg-type]
    assert box.destroyed and prop_module.standing_props() == []
    # Removing it again finds nothing.
    assert not prop_module.remove_prop("box")


def test_off_the_ground_it_stands_at_its_own_height() -> None:
    world = _World()
    _add("sign", CarlaWorldPose(1.0, 2.0, 3.0, 0.0), on_ground=False).apply(world)  # type: ignore[arg-type]
    assert world.spawned[0].transform.location.z == pytest.approx(3.0)


def test_a_lanelet2_position_is_placed_on_its_lane(crossroads: Any) -> None:  # noqa: F811
    world = _World()
    assert _add("cone", Lanelet2Pose(rm.W_IN1, 20.0, 0.0)).apply(world)  # type: ignore[arg-type]
    location = world.spawned[0].transform.location
    assert (location.x, location.y) == pytest.approx((-90.0, 1.75), abs=0.05)


def test_a_name_added_again_is_replaced() -> None:
    world = _World()
    _add("cone", CarlaWorldPose(0.0, 0.0, 0.0)).apply(world)  # type: ignore[arg-type]
    _add("cone", CarlaWorldPose(5.0, 0.0, 0.0)).apply(world)  # type: ignore[arg-type]
    old, new = world.spawned
    assert old.destroyed and not new.destroyed
    assert prop_module.standing_props() == ["cone"]


def test_the_runner_clears_every_prop_away() -> None:
    world = _World()
    for name in ("a", "b"):
        _add(name, CarlaWorldPose(0.0, 0.0, 0.0)).apply(world)  # type: ignore[arg-type]
    prop_module.clear_props()
    assert all(p.destroyed for p in world.spawned)
    assert prop_module.standing_props() == []


def test_clearing_props_forgets_the_entry_speeds() -> None:
    # #1599: written on every spawn, by an actor id a later world may reuse.
    prop_module._ENTERED[42] = (7, 10.0)
    prop_module._BROUGHT_IN[(1, "npc1")] = (0, CarlaWorldPose(1.0, 2.0, 0.0))
    try:
        prop_module.clear_props()
        assert prop_module._ENTERED == {}
        assert prop_module._BROUGHT_IN == {}
    finally:
        prop_module._ENTERED.clear()
        prop_module._BROUGHT_IN.clear()


def test_many_props_share_the_library_and_the_ground() -> None:
    world = _World(ground=None)
    library = world.get_blueprint_library()
    for i in range(3):
        _add(f"c{i}", CarlaWorldPose(float(i), 0.0, 0.0)).apply(
            world,  # type: ignore[arg-type]
            library,
            ground=lambda x, y, z: 2.0,
        )
    assert [p.transform.location.z for p in world.spawned] == pytest.approx([2.05] * 3)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("name", ["shift_max", "speed", "length", "width"])
def test_a_non_finite_size_or_speed_is_refused(name: str, value: float) -> None:
    # #1328: NaN passed `< 0.0` and reached the placement and the speed.
    kwargs: dict[str, Any] = {name: value}
    with pytest.raises(ValueError, match=f"{name} must be finite"):
        SpawnAction(name="cone", position=CarlaWorldPose(0.0, 0.0, 0.0), **kwargs)


def test_what_cannot_be_added() -> None:
    world = _World()
    with pytest.raises(ValueError):
        SpawnAction(name="cone")
    with pytest.raises(ValueError):
        SpawnAction("npc1", name="cone", position=CarlaWorldPose(0.0, 0.0, 0.0))
    assert not _add(
        "x", CarlaWorldPose(0.0, 0.0, 0.0, 0.0), blueprint="static.prop.no_such"
    ).apply(world)  # type: ignore[arg-type]
    # Relative to an entity that is not in the world: nowhere to stand.
    assert not _add("y", RelativeLanePose(ds=5.0, entity_ref="npc1")).apply(world)  # type: ignore[arg-type]
    assert world.spawned == [] and prop_module.standing_props() == []


@pytest.mark.parametrize("entity", ["", "   ", "\t\n"])
def test_a_blank_entity_name_is_none(entity: str) -> None:
    # It would bring in nothing, said only when it fires (#3797).
    where = CarlaWorldPose(0.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="one of the two"):
        SpawnAction(entity)
    with pytest.raises(ValueError, match="one of the two"):
        SpawnAction(entity, name="  ", position=where)
    with pytest.raises(ValueError, match="a prop entity is put in by its role"):
        SpawnAction(entity, actor_prop="static.prop.trafficcone01", name="cone")
    # With a prop name, as a blank prop name beside an entity is none: the prop.
    with pytest.raises(ValueError, match="adding prop 'cone' needs a position"):
        SpawnAction(entity, name="cone")
    added = SpawnAction(entity, name="cone", position=where)
    assert added.entity_name == ""


def test_a_prop_the_server_does_not_have_is_refused_at_setup() -> None:
    world = _World()
    missing = _add(
        "x",
        CarlaWorldPose(0.0, 0.0, 0.0, 0.0),
        blueprint="static.prop.no_such",
        label="the_cone",
    )
    assert missing.required_blueprints() == {
        "the_cone": frozenset({"static.prop.no_such"})
    }
    with pytest.raises(ValueError, match="cannot be run on this server") as raised:
        check_required_blueprints([missing], world)  # type: ignore[arg-type]
    assert "the_cone" in str(raised.value)
    assert "'static.prop.no_such'" in str(raised.value)
    # A prop the server has, and an entity's spawn, pass.
    check_required_blueprints(
        [_add("y", CarlaWorldPose(0.0, 0.0, 0.0, 0.0)), SpawnAction("npc1")],
        world,  # type: ignore[arg-type]
    )
    assert SpawnAction("npc1").required_blueprints() == {}


def test_no_action_needing_a_blueprint_reads_no_library() -> None:
    world = SimpleNamespace()  # no get_blueprint_library
    check_required_blueprints([SpawnAction("npc1")], world)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "blueprint",
    [
        "vehicle.tesla.model3",
        "walker.*",
        "*",
        "static.prop.*",
        "static.prop.cone?",
        "",
        None,
    ],
)
def test_a_prop_is_one_prop_blueprint(blueprint: Any) -> None:
    # As a glob, "*" took the first blueprint listed, and a vehicle or a
    # walker stood as a prop no condition could name (#3298).
    with pytest.raises(
        ValueError, match="a prop's blueprint must be one CARLA prop id"
    ):
        SpawnAction(
            name="p", blueprint=blueprint, position=CarlaWorldPose(0.0, 0.0, 0.0, 0.0)
        )


def test_an_entity_spawn_does_not_read_the_prop_blueprint() -> None:
    SpawnAction("npc1", blueprint="vehicle.tesla.model3")


@pytest.mark.parametrize(
    "lanes", ["1234", b"12", 7, [True], [2.7], ["7"], [0], [-3], [None]]
)
def test_lanes_are_lanelet_ids(lanes: Any) -> None:
    # A string was read one character a lanelet, True as lanelet 1 and 2.7
    # as 2 (#3298).
    with pytest.raises(ValueError, match="lanes"):
        SpawnAction("npc1", lanes=lanes)


def test_lanes_take_whole_numbers() -> None:
    assert SpawnAction("npc1", lanes=[12, 13.0, np.int64(14)])._lanes == [12, 13, 14]  # type: ignore[list-item]
    assert SpawnAction("npc1", lanes=(5,))._lanes == [5]
    assert SpawnAction("npc1", lanes=None)._lanes == []


@pytest.mark.parametrize(
    ("blueprint", "refused"),
    [
        ("static.prop.trafficcone01", False),
        ("", False),  # blank: the default cone
        ("${prop}", False),  # Hydra resolves it
        ("vehicle.tesla.model3", True),
        ("static.prop.*", True),
    ],
)
def test_the_validator_reads_a_props_blueprint(blueprint: str, refused: bool) -> None:
    from autoware_carla_scenario.authoring.models import ActionNode
    from autoware_carla_scenario.authoring.starter import new_document
    from autoware_carla_scenario.authoring.validator import validate_document

    document = new_document()
    document.actions.append(
        ActionNode(
            id="cone_up",
            type="spawn",
            params={"name": "cone", "lanelet_id": 34500, "blueprint": blueprint},
        )
    )
    found = [
        issue.message
        for issue in validate_document(document).issues
        if issue.path.endswith(".blueprint") and "CARLA prop blueprint" in issue.message
    ]
    assert bool(found) is refused, found
