"""A Spawn or Teleport card's ``relative_to`` (#4525): a place against where
another entity is when the action runs, in its frame (``dx``, ``dy``,
``dyaw``) or along its lane (``d_lane``, ``ds``, ``offset``).

Resolved on the Nishishinjuku fixture map: the reference stands 20 m along
lanelet 183 (84 m long, nearly straight, lanelet 182 to its left and 184 to
its right), facing along it.  The world the actions run against is a fake
that holds the reference's actor.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import pytest
import typesafe_carla.carla as carla

from autoware_carla_scenario import entity_role
from autoware_carla_scenario.actions import DespawnAction, SpawnAction, TeleportAction
from autoware_carla_scenario.actions import spawn as spawn_module
from autoware_carla_scenario.authoring.builders import instantiate_action
from autoware_carla_scenario.authoring.compiler import BuildContext, compile_document
from autoware_carla_scenario.authoring.models import (
    ActionNode,
    Assertions,
    ConditionNode,
    Entity,
    ScenarioDocument,
    SpawnSpec,
    SValue,
    read_document,
)
from autoware_carla_scenario.authoring.persistence import dump_document_yaml, load_yaml
from autoware_carla_scenario.authoring.validator import validate_document
from autoware_carla_scenario.coordinate.map_manager import MapManager
from autoware_carla_scenario.coordinate.poses import CarlaWorldPose, Lanelet2Pose
from autoware_carla_scenario.coordinate.transform import to_carla_world, to_lanelet2
from autoware_carla_scenario.trajectory.authoring import authored_relative_to
from autoware_carla_scenario.trajectory.model import RelativeLanePose
from autoware_carla_scenario.trajectory.relative_to import (
    RelativeObjectPose,
    resolve_relative_to,
)

_DATA = Path(__file__).resolve().parents[3] / "data"

#: The reference's lanelet, and the ones to its left and right.
_LANE, _LEFT, _RIGHT = 183, 182, 184
#: How far along it the reference stands (m).
_AT_S = 20.0


@pytest.fixture(scope="module")
def loaded_map() -> Iterator[MapManager]:
    saved = MapManager._instance
    MapManager.reset()
    manager = MapManager.get_instance()
    manager.initialize(_DATA / "nishishinjuku_carla.xodr", _DATA / "nishishinjuku.osm")
    yield manager
    MapManager._instance = saved


@pytest.fixture
def run_map(loaded_map: MapManager) -> Iterator[MapManager]:
    saved = MapManager._instance
    MapManager._instance = loaded_map
    yield loaded_map
    MapManager._instance = saved


@pytest.fixture(autouse=True)
def _nothing_remembered() -> Iterator[None]:
    spawn_module._BROUGHT_IN.clear()
    entity_role._ACTOR_IDS.clear()
    yield
    spawn_module._BROUGHT_IN.clear()
    entity_role._ACTOR_IDS.clear()


def _reference(run_map: MapManager) -> CarlaWorldPose:
    """Where the reference stands, in CARLA's frame."""
    return to_carla_world(Lanelet2Pose(_LANE, _AT_S))


def _on_lane(x: float, y: float, z: Optional[float], yaw: float) -> Lanelet2Pose:
    return to_lanelet2(CarlaWorldPose(x, y, 0.0 if z is None else z, yaw=yaw))


# ---------------------------------------------------------------------------
# Resolution on the map
# ---------------------------------------------------------------------------


class TestAlongItsLane:
    def _placed(self, run_map: MapManager, pose: RelativeLanePose) -> Lanelet2Pose:
        reference = _reference(run_map)
        return _on_lane(*resolve_relative_to(pose, lambda entity: reference))

    def test_ds_is_on_along_its_lane(self, run_map: MapManager) -> None:
        placed = self._placed(run_map, RelativeLanePose(ds=30.0, entity_ref="npc1"))
        assert placed.lanelet_id == _LANE
        assert placed.s == pytest.approx(_AT_S + 30.0, abs=0.01)
        assert placed.t == pytest.approx(0.0, abs=0.01)
        assert placed.heading == pytest.approx(0.0, abs=0.01)

    def test_d_lane_counts_lanes_across_left_positive(
        self, run_map: MapManager
    ) -> None:
        left = self._placed(
            run_map, RelativeLanePose(ds=10.0, d_lane=1, entity_ref="npc1")
        )
        right = self._placed(
            run_map, RelativeLanePose(ds=10.0, d_lane=-1, entity_ref="npc1")
        )
        assert (left.lanelet_id, right.lanelet_id) == (_LEFT, _RIGHT)
        assert left.s == pytest.approx(_AT_S + 10.0, abs=0.1)

    def test_offset_and_dyaw_are_from_the_target_lane(
        self, run_map: MapManager
    ) -> None:
        placed = self._placed(
            run_map,
            RelativeLanePose(ds=10.0, offset=1.0, yaw=0.2, entity_ref="npc1"),
        )
        assert placed.lanelet_id == _LANE
        assert placed.t == pytest.approx(1.0, abs=0.01)
        assert placed.heading == pytest.approx(0.2, abs=0.01)

    @pytest.mark.parametrize(
        ("pose", "said"),
        [
            (RelativeLanePose(d_lane=5, entity_ref="npc1"), "no lane to its left"),
            (RelativeLanePose(ds=-1.0e5, entity_ref="npc1"), "no lanelet precedes"),
        ],
    )
    def test_a_place_off_the_map_is_refused(
        self, run_map: MapManager, pose: RelativeLanePose, said: str
    ) -> None:
        reference = _reference(run_map)
        with pytest.raises(ValueError, match=said):
            resolve_relative_to(pose, lambda entity: reference)


class TestInItsFrame:
    def _placed(self, run_map: MapManager, pose: RelativeObjectPose) -> Lanelet2Pose:
        reference = _reference(run_map)
        return _on_lane(*resolve_relative_to(pose, lambda entity: reference))

    def test_dx_is_ahead_along_its_heading(self, run_map: MapManager) -> None:
        placed = self._placed(run_map, RelativeObjectPose(dx=10.0, entity_ref="npc1"))
        assert placed.lanelet_id == _LANE
        assert placed.s == pytest.approx(_AT_S + 10.0, abs=0.05)
        assert placed.t == pytest.approx(0.0, abs=0.05)
        assert placed.heading == pytest.approx(0.0, abs=0.01)

    def test_dy_is_to_its_left(self, run_map: MapManager) -> None:
        # CARLA's frame is left-handed: the left is the map's, not CARLA's +y.
        placed = self._placed(
            run_map, RelativeObjectPose(dx=-5.0, dy=1.5, entity_ref="npc1")
        )
        assert placed.s == pytest.approx(_AT_S - 5.0, abs=0.05)
        assert placed.t == pytest.approx(1.5, abs=0.05)

    def test_dyaw_turns_it_counter_clockwise_from_its_heading(
        self, run_map: MapManager
    ) -> None:
        placed = self._placed(
            run_map, RelativeObjectPose(dx=10.0, yaw=math.pi / 2, entity_ref="npc1")
        )
        assert placed.heading == pytest.approx(math.pi / 2, abs=0.01)

    def test_its_height_is_the_reference_s(self, run_map: MapManager) -> None:
        reference = _reference(run_map)
        _x, _y, z, _yaw = resolve_relative_to(
            RelativeObjectPose(dx=3.0, entity_ref="npc1"), lambda entity: reference
        )
        assert z == pytest.approx(reference.z)


# ---------------------------------------------------------------------------
# The actions, against a world that holds the reference
# ---------------------------------------------------------------------------


class _World:
    id = 4525

    def __init__(self, *actors: Any) -> None:
        self.actors = list(actors)

    def get_snapshot(self) -> Any:
        return SimpleNamespace(frame=3, timestamp=SimpleNamespace(delta_seconds=0.05))

    def get_actors(self) -> list[Any]:
        return self.actors

    def get_actor(self, actor_id: int) -> Any:
        return next((a for a in self.actors if a.id == actor_id), None)


def _actor(role: str, pose: CarlaWorldPose, actor_id: int = 7) -> Any:
    transform = carla.Transform(
        carla.Location(pose.x, pose.y, pose.z), carla.Rotation(yaw=pose.yaw)
    )
    return SimpleNamespace(
        id=actor_id,
        is_alive=True,
        attributes={"role_name": role},
        get_location=lambda: transform.location,
        get_transform=lambda: transform,
    )


@pytest.fixture
def on_the_road(monkeypatch: pytest.MonkeyPatch) -> None:
    """The road surface is at the height asked near; every place is clear."""
    import autoware_carla_scenario.trajectory.resolve as resolve

    monkeypatch.setattr(resolve, "road_height", lambda world: lambda x, y, z: z)
    monkeypatch.setattr(spawn_module, "road_height_near", lambda w, x, y, hint: hint)
    monkeypatch.setattr(spawn_module, "_taken", lambda *a, **k: -1)
    monkeypatch.setattr(spawn_module, "_hold", lambda *a, **k: None)


class TestTeleport:
    def _teleport(
        self, monkeypatch: pytest.MonkeyPatch, world: _World, position: Any
    ) -> list[tuple[float, ...]]:
        import autoware_carla_scenario.actions._trajectory_run as run

        moved = SimpleNamespace(get_velocity=lambda: SimpleNamespace(x=0.0, y=0.0))
        monkeypatch.setattr(
            run, "_entity_actor", lambda name: moved if name == "npc2" else None
        )
        put: list[tuple[float, ...]] = []

        def record(world: Any, actor: Any, *rest: float) -> float:
            put.append(rest)
            return 0.0

        monkeypatch.setattr(spawn_module, "_put", record)
        TeleportAction("npc2", position).execute(world)  # type: ignore[arg-type]
        return put

    @pytest.mark.parametrize(
        "position",
        [
            RelativeLanePose(ds=30.0, entity_ref="npc1"),
            RelativeObjectPose(dx=30.0, entity_ref="npc1"),
        ],
    )
    def test_it_is_put_where_the_reference_is_as_it_fires(
        self,
        run_map: MapManager,
        on_the_road: None,
        monkeypatch: pytest.MonkeyPatch,
        position: Any,
    ) -> None:
        # The reference has moved on from where it spawned: 20 m along.
        world = _World(_actor("npc1", _reference(run_map)))
        ((x, y, z, yaw, _speed),) = self._teleport(monkeypatch, world, position)
        placed = _on_lane(x, y, z, yaw)
        assert placed.lanelet_id == _LANE
        assert placed.s == pytest.approx(_AT_S + 30.0, abs=0.2)

    def test_against_an_entity_not_in_the_scene_nothing_is_moved(
        self,
        run_map: MapManager,
        on_the_road: None,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        with caplog.at_level(logging.WARNING):
            put = self._teleport(
                monkeypatch, _World(), RelativeObjectPose(dx=5.0, entity_ref="npc1")
            )
        assert put == []
        assert "no place to teleport to: 'npc1' is not in the scene" in caplog.text

    def test_a_lane_place_off_the_map_moves_nothing(
        self,
        run_map: MapManager,
        on_the_road: None,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        world = _World(_actor("npc1", _reference(run_map)))
        with caplog.at_level(logging.WARNING):
            put = self._teleport(
                monkeypatch, world, RelativeLanePose(d_lane=4, entity_ref="npc1")
            )
        assert put == []
        assert "no place to teleport to: d_lane=+4" in caplog.text

    @pytest.mark.parametrize(
        "position",
        [
            RelativeObjectPose(dx=5.0, entity_ref="npc2"),
            RelativeLanePose(ds=5.0, entity_ref="npc2"),
            RelativeLanePose(ds=5.0),
        ],
    )
    def test_it_is_placed_against_another_entity(self, position: Any) -> None:
        with pytest.raises(ValueError, match="relative to"):
            TeleportAction("npc2", position)


class TestOnTheSameTick:
    """A reference teleported earlier on the same tick is read where it was
    put: a synchronous world shows the move only from the next tick on."""

    def test_a_teleport_reads_one_teleported_before_it(
        self, run_map: MapManager, on_the_road: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import autoware_carla_scenario.actions._trajectory_run as run

        npc1 = _actor("npc1", to_carla_world(Lanelet2Pose(_LANE, 10.0)), actor_id=1)
        npc2 = _actor("npc2", to_carla_world(Lanelet2Pose(_LANE, 70.0)), actor_id=2)
        world = _World(npc1, npc2)
        actors = {"npc1": npc1, "npc2": npc2}
        for actor in actors.values():
            actor.get_velocity = lambda: SimpleNamespace(x=0.0, y=0.0)
        monkeypatch.setattr(run, "_entity_actor", actors.get)
        put: dict[str, tuple[float, ...]] = {}

        def record(
            world: Any, actor: Any, x: float, y: float, z: float, *r: Any
        ) -> float:
            # The transform is left as it was: the tick has not run.
            put[actor.attributes["role_name"]] = (x, y, z, r[0])
            return z

        monkeypatch.setattr(spawn_module, "_put", record)
        carla_world: Any = world
        TeleportAction("npc1", Lanelet2Pose(_LANE, 50.0)).execute(carla_world)
        relative = RelativeObjectPose(dx=5.0, entity_ref="npc1")
        TeleportAction("npc2", relative).execute(carla_world)
        placed = _on_lane(*put["npc2"])
        assert placed.s == pytest.approx(55.0, abs=0.1)

    @staticmethod
    def _two(monkeypatch: pytest.MonkeyPatch) -> tuple[_World, dict[str, Any]]:
        """npc1 10 m and npc2 70 m along the lane, in a world whose transforms
        stay as they are until a tick (which never comes); ``_put`` records
        where each is put."""
        import autoware_carla_scenario.actions._trajectory_run as run

        npc1 = _actor("npc1", to_carla_world(Lanelet2Pose(_LANE, 10.0)), actor_id=1)
        npc2 = _actor("npc2", to_carla_world(Lanelet2Pose(_LANE, 70.0)), actor_id=2)
        actors = {"npc1": npc1, "npc2": npc2}
        for actor in actors.values():
            actor.get_velocity = lambda: SimpleNamespace(x=0.0, y=0.0)
        monkeypatch.setattr(
            run,
            "_entity_actor",
            lambda name: actors.get(entity_role.resolve_selected(name)),
        )
        put: dict[str, Any] = {}

        def record(
            world: Any, actor: Any, x: float, y: float, z: float, *r: Any
        ) -> float:
            put[actor.attributes["role_name"]] = (x, y, z, r[0])
            return z

        monkeypatch.setattr(spawn_module, "_put", record)
        return _World(npc1, npc2), put

    def test_a_spawn_reads_one_teleported_before_it(
        self, run_map: MapManager, on_the_road: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        world, _put = self._two(monkeypatch)
        TeleportAction("npc1", Lanelet2Pose(_LANE, 50.0)).execute(world)  # type: ignore[arg-type]
        spawn = SpawnAction(
            "npc3", position=RelativeObjectPose(dx=5.0, entity_ref="npc1")
        )
        place = spawn._place(world, -1, 2.4, 1.0)  # type: ignore[arg-type]
        assert place is not None
        assert _on_lane(*place).s == pytest.approx(55.0, abs=0.1)

    @pytest.mark.parametrize(
        ("moved", "against"),
        [("selector:s", "npc1"), ("npc1", "selector:s"), ("selector:s", "selector:s")],
    )
    def test_a_selector_meets_the_entity_it_picked(
        self,
        run_map: MapManager,
        on_the_road: None,
        monkeypatch: pytest.MonkeyPatch,
        moved: str,
        against: str,
    ) -> None:
        """Recorded and read by the entity the selector picked this tick,
        whichever of the two names it."""
        world, put = self._two(monkeypatch)
        monkeypatch.setitem(entity_role._SELECTED, "selector:s", "npc1")
        carla_world: Any = world
        TeleportAction(moved, Lanelet2Pose(_LANE, 50.0)).execute(carla_world)
        relative = RelativeObjectPose(dx=5.0, entity_ref=against)
        TeleportAction("npc2", relative).execute(carla_world)
        assert _on_lane(*put["npc2"]).s == pytest.approx(55.0, abs=0.1)

    def test_a_spawn_reads_a_prop_entity_spawned_before_it(
        self, run_map: MapManager, on_the_road: None
    ) -> None:
        spawned: list[Any] = []

        class _Props(_World):
            def try_spawn_actor(self, blueprint: Any, transform: Any) -> Any:
                spawned.append(transform)
                return SimpleNamespace(id=9, destroy=lambda: None)

        world = _Props()
        blueprint = SimpleNamespace(
            has_attribute=lambda name: True, set_attribute=lambda *a: None
        )
        cone = SpawnAction(
            "npc1",
            position=Lanelet2Pose(_LANE, 50.0),
            actor_prop="static.prop.constructioncone",
        )
        try:
            assert cone.apply(world, ground=lambda x, y, z: z, prop=blueprint)  # type: ignore[arg-type]
            after = SpawnAction(
                "npc2", position=RelativeObjectPose(dx=-5.0, entity_ref="npc1")
            )
            place = after._place(world, -1, 2.4, 1.0)  # type: ignore[arg-type]
        finally:
            spawn_module._STANDING.clear()
        assert place is not None
        assert _on_lane(*place).s == pytest.approx(45.0, abs=0.1)
        # Recorded as it was put: on the road surface, lifted.
        (transform,) = spawned
        assert place[2] == pytest.approx(transform.location.z)

    @staticmethod
    def _cone_world(refuse: list[bool]) -> tuple[Any, Any, SpawnAction]:
        """A world that spawns a prop unless ``refuse[0]``, a blueprint, and
        a SpawnAction putting the cone entity npc1 50 m along the lane."""

        class _Props(_World):
            def try_spawn_actor(self, blueprint: Any, transform: Any) -> Any:
                if refuse[0]:
                    return None
                return SimpleNamespace(id=9, destroy=lambda: None)

        blueprint = SimpleNamespace(
            has_attribute=lambda name: True, set_attribute=lambda *a: None
        )
        cone = SpawnAction(
            "npc1",
            position=Lanelet2Pose(_LANE, 50.0),
            actor_prop="static.prop.constructioncone",
        )
        return _Props(), blueprint, cone

    @staticmethod
    def _behind_npc1(world: Any) -> Any:
        after = SpawnAction(
            "npc2", position=RelativeObjectPose(dx=-5.0, entity_ref="npc1")
        )
        return after._place(world, -1, 2.4, 1.0)

    def test_a_prop_entity_despawned_on_the_tick_is_not_read(
        self, run_map: MapManager, on_the_road: None
    ) -> None:
        world, blueprint, cone = self._cone_world([False])
        try:
            assert cone.apply(world, ground=lambda x, y, z: z, prop=blueprint)
            assert self._behind_npc1(world) is not None
            DespawnAction("npc1", actor_prop="static.prop.constructioncone").execute(
                world
            )
            assert self._behind_npc1(world) is None
        finally:
            spawn_module._STANDING.clear()
            spawn_module._BROUGHT_IN.clear()

    def test_a_prop_entity_re_spawn_carla_refuses_is_not_read(
        self, run_map: MapManager, on_the_road: None
    ) -> None:
        refuse = [False]
        world, blueprint, cone = self._cone_world(refuse)
        try:
            assert cone.apply(world, ground=lambda x, y, z: z, prop=blueprint)
            refuse[0] = True
            # The standing one is taken away for the new one, which CARLA
            # refuses: none stands.
            assert not cone.apply(world, ground=lambda x, y, z: z, prop=blueprint)
            assert "npc1" not in spawn_module._STANDING
            assert self._behind_npc1(world) is None
        finally:
            spawn_module._STANDING.clear()
            spawn_module._BROUGHT_IN.clear()

    def test_a_selector_that_picks_the_entity_itself_places_nothing(
        self,
        run_map: MapManager,
        on_the_road: None,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        import autoware_carla_scenario.actions._trajectory_run as run

        npc2 = _actor("npc2", _reference(run_map), actor_id=2)
        monkeypatch.setattr(run, "_entity_actor", lambda name: npc2)
        monkeypatch.setattr(spawn_module, "_put", lambda *a: pytest.fail("moved"))
        monkeypatch.setitem(entity_role._SELECTED, "selector:ahead", "npc2")
        with caplog.at_level(logging.WARNING):
            TeleportAction(
                "npc2", RelativeObjectPose(dx=5.0, entity_ref="selector:ahead")
            ).execute(_World(npc2))  # type: ignore[arg-type]
            spawn = SpawnAction(
                "npc2", position=RelativeLanePose(ds=5.0, entity_ref="selector:ahead")
            )
            assert spawn._place(_World(npc2), -1, 2.4, 1.0) is None  # type: ignore[arg-type]
        assert "no place to teleport to: its reference picked 'npc2'" in caplog.text
        assert "no place to spawn at: its reference picked 'npc2'" in caplog.text


class TestSpawn:
    def test_a_place_in_its_frame_is_read_as_it_fires(
        self, run_map: MapManager, on_the_road: None
    ) -> None:
        reference = _reference(run_map)
        world = _World(_actor("npc1", reference))
        action = SpawnAction(
            "npc2", position=RelativeObjectPose(dx=-12.0, dy=0.5, entity_ref="npc1")
        )
        place = action._place(world, -1, 2.4, 1.0)  # type: ignore[arg-type]
        assert place is not None
        placed = _on_lane(*place)
        assert placed.lanelet_id == _LANE
        assert placed.s == pytest.approx(_AT_S - 12.0, abs=0.05)
        assert placed.t == pytest.approx(0.5, abs=0.05)

    def test_against_an_entity_not_in_the_scene_it_has_no_place(
        self, run_map: MapManager, on_the_road: None, caplog: pytest.LogCaptureFixture
    ) -> None:
        action = SpawnAction("npc2", position=RelativeObjectPose(entity_ref="npc1"))
        with caplog.at_level(logging.WARNING):
            assert action._place(_World(), -1, 2.4, 1.0) is None  # type: ignore[arg-type]
        assert "no place to spawn at: 'npc1' is not in the scene" in caplog.text
        assert action._has_own_place()

    def test_it_is_not_placed_against_itself(self) -> None:
        with pytest.raises(ValueError, match="relative to itself"):
            SpawnAction("npc2", position=RelativeLanePose(ds=5.0, entity_ref="npc2"))


# ---------------------------------------------------------------------------
# The cards
# ---------------------------------------------------------------------------


def _document(*cards: ActionNode) -> ScenarioDocument:
    return ScenarioDocument(
        id="relative_to",
        timeout_seconds=30.0,
        entities=[
            Entity(id="ego", kind="ego", spawn=SpawnSpec(lanelet_id=_LANE)),
            Entity(
                id="lead",
                kind="vehicle",
                spawn=SpawnSpec(lanelet_id=_LANE, s=SValue(value=40.0)),
            ),
            Entity(
                id="late",
                kind="vehicle",
                spawn=SpawnSpec(lanelet_id=_LANE, s=SValue(value=10.0), hidden=True),
            ),
        ],
        actions=list(cards),
        assertions=Assertions.model_validate(
            {
                "pass": [
                    ConditionNode(
                        type="elapsed_time", params={"duration_seconds": 25.0}
                    )
                ],
                "fail": [
                    ConditionNode(type="timeout", params={"timeout_seconds": 30.0})
                ],
            }
        ),
    )


_BLOCK = ActionNode(
    id="block",
    type="teleport",
    actor="lead",
    trigger=ConditionNode(type="elapsed_time", params={"duration_seconds": 20.0}),
    params={"relative_to": {"entity": "ego", "ds": 30.0, "d_lane": 0}},
)
_ENTER = ActionNode(
    id="enter",
    type="spawn",
    actor="late",
    trigger=ConditionNode(type="elapsed_time", params={"duration_seconds": 5.0}),
    params={"relative_to": {"entity": "lead", "dx": -15.0, "dy": 0.0, "dyaw": 0.1}},
)


def _errors(document: ScenarioDocument) -> list[str]:
    return [f"{i.path}: {i.message}" for i in validate_document(document).errors]


class TestCards:
    def test_a_card_relative_to_another_entity_is_valid(self) -> None:
        assert _errors(_document(_BLOCK, _ENTER)) == []

    def test_the_cards_build_their_relative_places(self) -> None:
        compiled = compile_document(_document(_BLOCK, _ENTER))
        roles = compiled.roles
        built = {
            card.node.id: instantiate_action(card, BuildContext(scenario=None))
            for card in compiled.actions
        }
        teleport = built["block"]
        assert isinstance(teleport, TeleportAction)
        assert teleport._position == RelativeLanePose(ds=30.0, entity_ref=roles["ego"])
        spawn = built["enter"]
        assert isinstance(spawn, SpawnAction)
        assert spawn._relative_object == RelativeObjectPose(
            dx=-15.0, yaw=0.1, entity_ref=roles["lead"]
        )

    def test_a_document_with_one_reads_back_as_it_was_written(self) -> None:
        document = _document(_BLOCK, _ENTER)
        again = read_document(load_yaml(dump_document_yaml(document)))
        assert again.to_yaml_dict() == document.to_yaml_dict()
        assert again.action("block").params["relative_to"] == {  # type: ignore[union-attr]
            "entity": "ego",
            "ds": 30.0,
            "d_lane": 0,
        }

    @pytest.mark.parametrize(
        ("relative_to", "said"),
        [
            ({"entity": "lead", "ds": 5.0}, "relative to itself"),
            ({"entity": "nobody", "ds": 5.0}, "unknown entity 'nobody'"),
            ({"ds": 5.0}, "Entity is required"),
            ({"entity": "ego", "dx": 5.0, "ds": 5.0}, "not both"),
            ({"entity": "ego", "d_lane": 0.5}, "whole number"),
        ],
    )
    def test_a_bad_one_is_refused(self, relative_to: dict[str, Any], said: str) -> None:
        card = _BLOCK.model_copy(
            deep=True, update={"params": {"relative_to": relative_to}}
        )
        assert any(said in error for error in _errors(_document(card)))

    def test_it_takes_the_place_of_the_card_s_lanelet(self) -> None:
        card = _ENTER.model_copy(deep=True)
        card.params["lanelet_id"] = _LANE
        assert any(
            "also gives a lanelet" in error for error in _errors(_document(card))
        )

    @pytest.mark.parametrize("key", ["s", "t", "heading"])
    @pytest.mark.parametrize("value", [2.0, "${parameters.gap}"])
    def test_it_takes_the_place_of_the_card_s_s_t_and_heading(
        self, key: str, value: Any
    ) -> None:
        card = _BLOCK.model_copy(deep=True)
        card.params[key] = value
        assert any(f"also gives {key}:" in error for error in _errors(_document(card)))

    def test_the_form_is_the_keys_given(self) -> None:
        assert authored_relative_to(None) is None
        assert authored_relative_to({"entity": "npc1"}) == RelativeObjectPose(
            entity_ref="npc1"
        )
        assert authored_relative_to(
            {"entity": "npc1", "offset": -1.0, "dyaw": None}
        ) == RelativeLanePose(offset=-1.0, entity_ref="npc1")
