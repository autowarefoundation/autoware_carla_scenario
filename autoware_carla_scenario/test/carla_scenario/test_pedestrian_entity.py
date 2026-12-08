"""Pedestrians: the kind, the blueprint that follows it, and what they may do.

Three things are being kept honest here.  A pedestrian is not a vehicle with a
different model, so the blueprint has to follow the kind and the validator has
to say so when it does not.  Nothing drives a walker, so the actions a vehicle
performs must be refused on one.  And a walker moves because an action tells it
to, which is the last test group.
"""

from __future__ import annotations

from typing import Iterator
from unittest.mock import MagicMock

import typesafe_carla.carla as carla
import pytest

from autoware_carla_scenario.carla_release import walker_speed_scale
from autoware_carla_scenario import (
    PedestrianEntity,
    PedestrianEntityConfig,
    SpawnTransform,
    WalkStraightAction,
)
from autoware_carla_scenario.authoring.models import (
    ActionNode,
    Entity,
    ScenarioDocument,
)
from autoware_carla_scenario.authoring.validator import validate_document
from autoware_carla_scenario.entity.registry import (
    register_entity,
    unregister_entity,
)


def _errors(document: ScenarioDocument) -> list[str]:
    return [issue.message for issue in validate_document(document).errors]


def _document(*, actor_kind: str = "pedestrian", action: str = "walk_straight"):
    return ScenarioDocument(
        id="crossing",
        entities=[
            Entity(id="ego", kind="ego"),
            Entity(id="other", kind=actor_kind),  # type: ignore[arg-type]
        ],
        actions=[ActionNode(id="a1", type=action, actor="other")],
    )


class TestKindAndBlueprint:
    def test_a_pedestrian_gets_a_walker_blueprint(self) -> None:
        assert Entity(id="w").kind == "vehicle"
        assert Entity(id="w", kind="pedestrian").vehicle_type.startswith("walker.")

    def test_switching_kind_moves_the_blueprint_with_it(self) -> None:
        """Otherwise the card would keep a car's blueprint and fail to spawn."""
        entity = Entity(id="w")
        entity.kind = "pedestrian"
        assert entity.vehicle_type.startswith("walker.")

    def test_a_chosen_blueprint_is_never_overwritten(self) -> None:
        entity = Entity(
            id="w", kind="pedestrian", vehicle_type="walker.pedestrian.0042"
        )
        assert entity.vehicle_type == "walker.pedestrian.0042"

    def test_an_explicit_wrong_blueprint_is_kept_and_reported(self) -> None:
        """Supplied is supplied, even when it is another kind's default.

        Rewriting it would hide the mistake from the validator and change an
        authored value on a load-and-save round trip.
        """
        entity = Entity(id="w", kind="pedestrian", vehicle_type="vehicle.mini.cooper")
        assert entity.vehicle_type == "vehicle.mini.cooper"

        document = ScenarioDocument(
            id="crossing", entities=[Entity(id="ego", kind="ego"), entity]
        )
        assert any("blueprint" in message for message in _errors(document))

    def test_the_wrong_family_is_a_document_error(self) -> None:
        document = ScenarioDocument(
            id="crossing",
            entities=[
                Entity(id="ego", kind="ego"),
                Entity(
                    id="w", kind="pedestrian", vehicle_type="walker.pedestrian.0001"
                ),
            ],
        )
        document.entities[1].vehicle_type = "vehicle.tesla.model3"
        assert any("blueprint" in message for message in _errors(document))


class TestWhatAPedestrianMayDo:
    @pytest.mark.parametrize("action", ["lane_change", "turn"])
    def test_a_vehicle_action_is_refused_on_a_pedestrian(self, action: str) -> None:
        messages = _errors(_document(action=action))
        assert any("cannot be performed by a pedestrian" in m for m in messages)

    def test_walking_is_refused_on_a_vehicle(self) -> None:
        messages = _errors(_document(actor_kind="vehicle"))
        assert any("cannot be performed by a vehicle" in m for m in messages)

    def test_walking_is_accepted_on_a_pedestrian(self) -> None:
        messages = _errors(_document())
        assert not any("cannot be performed" in m for m in messages)

    def test_a_pedestrian_may_not_have_a_goal(self) -> None:
        """Already the rule for every non-ego entity; asserted for the new kind."""
        from autoware_carla_scenario.authoring.models import GoalSpec

        document = _document()
        document.entities[1].goal = GoalSpec(lanelet_id=5)
        assert any("goal" in m.lower() for m in _errors(document))


class TestSpawning:
    @pytest.mark.parametrize(
        "walker_type", ["vehicle.tesla.model3", "static.prop.trafficcone01", ""]
    )
    def test_a_walker_type_that_is_no_walker_is_refused(self, walker_type: str) -> None:
        """``scenario.walker_type=vehicle.tesla.model3`` was spawned as the
        pedestrian -- a car its walk then sent a WalkerControl -- while the
        document validator refuses a vehicle blueprint for a pedestrian."""
        with pytest.raises(ValueError, match="walker_type"):
            PedestrianEntityConfig(
                role_name="walker1",
                spawn_location=SpawnTransform(
                    carla.Transform(carla.Location(x=1.0, y=2.0, z=0.0))
                ),
                walker_type=walker_type,
            )

    @pytest.mark.parametrize(
        "walker_type",
        ["walker.pedestrian.0015", "auto", "auto:child", "auto:adult"],
    )
    def test_a_walker_or_an_auto_walker_type_is_taken(self, walker_type: str) -> None:
        config = PedestrianEntityConfig(
            role_name="walker1",
            spawn_location=SpawnTransform(
                carla.Transform(carla.Location(x=1.0, y=2.0, z=0.0))
            ),
            walker_type=walker_type,
        )
        assert config.walker_type == walker_type

    def test_the_walker_is_lifted_clear_of_the_ground(self) -> None:
        """A walker flush with the surface is refused as colliding with it."""
        world = MagicMock()
        blueprint = MagicMock()
        blueprint.has_attribute.return_value = True
        world.get_blueprint_library.return_value.find.return_value = blueprint

        entity = PedestrianEntity(
            PedestrianEntityConfig(
                role_name="walker1",
                spawn_location=SpawnTransform(
                    carla.Transform(carla.Location(x=1.0, y=2.0, z=0.0))
                ),
            )
        )
        entity.spawn(world)

        placed = world.try_spawn_actor.call_args[0][1]
        assert placed.location.z > 0.0

    def test_a_second_spawn_destroys_the_first_walker(self) -> None:
        """Spawned again, the walker it held is destroyed first: destroy()
        removes only the walker it holds (#2927, as #2761 for vehicles)."""
        world = MagicMock()
        blueprint = MagicMock()
        blueprint.has_attribute.return_value = True
        world.get_blueprint_library.return_value.find.return_value = blueprint
        first, second = MagicMock(name="first"), MagicMock(name="second")
        world.try_spawn_actor.side_effect = [first, second]

        entity = PedestrianEntity(
            PedestrianEntityConfig(
                role_name="walker1",
                spawn_location=SpawnTransform(
                    carla.Transform(carla.Location(x=1.0, y=2.0, z=0.0))
                ),
            )
        )
        entity.spawn(world)
        first.destroy.assert_not_called()
        # Destroyed before the new one is spawned: it may stand on the point.
        order = MagicMock()
        order.attach_mock(first.destroy, "destroy_first")
        order.attach_mock(world.try_spawn_actor, "spawn")
        entity.spawn(world)
        first.destroy.assert_called_once()
        assert [c[0] for c in order.mock_calls][:2] == ["destroy_first", "spawn"]
        assert entity.actor is second
        entity.destroy()
        second.destroy.assert_called_once()

    def test_a_destroy_that_raises_still_forgets_the_walker(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The server gone, the walker's destroy() raises: the handle is
        forgotten all the same (its walker AI released first), so the next
        spawn() spawns rather than raising again (#3119)."""
        from autoware_carla_scenario.entity import pedestrian_entity

        order = MagicMock()
        monkeypatch.setattr(
            pedestrian_entity, "_release_walker_ai", order.release_walker_ai
        )
        dead = MagicMock(name="dead")
        dead.destroy.side_effect = RuntimeError("rpc: timeout (server gone)")
        order.attach_mock(dead.destroy, "destroy")
        entity = PedestrianEntity(
            PedestrianEntityConfig(
                role_name="walker1",
                spawn_location=SpawnTransform(
                    carla.Transform(carla.Location(x=1.0, y=2.0, z=0.0))
                ),
            )
        )
        entity._walker = dead
        with pytest.raises(RuntimeError, match="server gone"):
            entity.destroy()
        assert entity.actor is None
        assert [c[0] for c in order.mock_calls] == ["release_walker_ai", "destroy"]

        world = MagicMock()
        world.get_blueprint_library.return_value.find.return_value = MagicMock()
        fresh = MagicMock(name="fresh")
        world.try_spawn_actor.return_value = fresh
        assert entity.spawn(world) is fresh
        world.try_spawn_actor.assert_called_once()
        dead.destroy.assert_called_once()

    def test_a_spawn_refused_in_the_kerb_is_tried_higher(self) -> None:
        """A walker at the roadside starts inside the kerb unless it is lifted clear."""
        world = MagicMock()
        world.get_blueprint_library.return_value.find.return_value = MagicMock()
        world.try_spawn_actor.side_effect = [None, MagicMock()]

        entity = PedestrianEntity(
            PedestrianEntityConfig(
                role_name="walker1",
                spawn_location=SpawnTransform(
                    carla.Transform(carla.Location(x=1.0, y=2.0, z=0.0))
                ),
            )
        )
        entity.spawn(world)

        first, second = (
            c[0][1].location.z for c in world.try_spawn_actor.call_args_list
        )
        assert second > first > 0.0

    def test_a_refused_spawn_point_raises(self) -> None:
        world = MagicMock()
        world.get_blueprint_library.return_value.find.return_value = MagicMock()
        world.try_spawn_actor.return_value = None

        entity = PedestrianEntity(
            PedestrianEntityConfig(
                role_name="walker1",
                spawn_location=SpawnTransform(carla.Transform()),
            )
        )
        with pytest.raises(RuntimeError, match="could not spawn"):
            entity.spawn(world)

    def test_a_blueprint_that_cannot_carry_a_role_name_is_refused(self) -> None:
        """A walker with no role_name is live in the world and invisible to it.

        Every entity-based condition finds its actor by role name, so such a
        pedestrian would be read as absent by all of them and never evaluated.
        """
        world = MagicMock()
        blueprint = MagicMock()
        blueprint.has_attribute.return_value = False
        world.get_blueprint_library.return_value.find.return_value = blueprint

        entity = PedestrianEntity(
            PedestrianEntityConfig(
                role_name="walker1",
                spawn_location=SpawnTransform(carla.Transform()),
            )
        )
        with pytest.raises(ValueError, match="role_name"):
            entity.spawn(world)
        world.try_spawn_actor.assert_not_called()

    def test_an_unavailable_blueprint_raises(self) -> None:
        world = MagicMock()
        world.get_blueprint_library.return_value.find.side_effect = IndexError
        entity = PedestrianEntity(
            PedestrianEntityConfig(
                role_name="walker1",
                spawn_location=SpawnTransform(carla.Transform()),
                walker_type="walker.pedestrian.9999",
            )
        )
        with pytest.raises(ValueError, match="not available"):
            entity.spawn(world)


class TestWalking:
    @pytest.fixture
    def walker(self) -> Iterator[PedestrianEntity]:
        entity = PedestrianEntity(
            PedestrianEntityConfig(
                role_name="walker1",
                spawn_location=SpawnTransform(carla.Transform()),
            )
        )
        actor = MagicMock()
        transform = MagicMock()
        transform.get_forward_vector.return_value = carla.Vector3D(1.0, 0.0, 0.0)
        actor.get_transform.return_value = transform
        entity._walker = actor
        register_entity("walker1", entity)
        yield entity
        unregister_entity("walker1")

    def test_the_action_sends_the_walker_forward(
        self, walker: PedestrianEntity
    ) -> None:
        WalkStraightAction(entity_name="walker1", speed_ms=1.4).execute(MagicMock())

        actor = walker.actor
        assert actor is not None
        control = actor.apply_control.call_args[0][0]
        from autoware_carla_scenario.entity.pedestrian_entity import (
            walker_speed_command,
        )

        # The command that moves it at 1.4 m/s on CARLA UE5.
        assert control.speed == pytest.approx(walker_speed_command(1.4))
        assert control.speed == pytest.approx(1.4 * walker_speed_scale())
        assert control.direction.x == pytest.approx(1.0)

    def test_zero_speed_stops_the_walker(self, walker: PedestrianEntity) -> None:
        WalkStraightAction(entity_name="walker1", speed_ms=0.0).execute(MagicMock())
        actor = walker.actor
        assert actor is not None
        assert actor.apply_control.call_args[0][0].speed == pytest.approx(0.0)

    def test_a_backend_that_walks_it_takes_the_walk(
        self, walker: PedestrianEntity
    ) -> None:
        backend = MagicMock()
        backend.walk_straight.return_value = True
        walker.set_traffic_backend(backend)
        WalkStraightAction(entity_name="walker1", speed_ms=1.4).execute(MagicMock())

        backend.walk_straight.assert_called_once_with(walker, 1.4, yaw_deg=None)
        actor = walker.actor
        assert actor is not None
        actor.apply_control.assert_not_called()

    def test_a_backend_that_walks_no_pedestrians_leaves_the_walk_to_it(
        self, walker: PedestrianEntity
    ) -> None:
        from autoware_carla_scenario.traffic import NullTrafficBackend

        walker.set_traffic_backend(NullTrafficBackend())
        WalkStraightAction(entity_name="walker1", speed_ms=1.4).execute(MagicMock())

        actor = walker.actor
        assert actor is not None
        assert actor.apply_control.call_args[0][0].speed == pytest.approx(
            1.4 * walker_speed_scale()
        )

    def test_releasing_it_takes_it_back_from_its_backend(
        self, walker: PedestrianEntity
    ) -> None:
        backend = MagicMock()
        walker.set_traffic_backend(backend)
        world = MagicMock()
        walker.release_from_traffic(world)

        backend.release_pedestrian.assert_called_once_with(walker, world)

    def test_a_negative_speed_is_refused_at_construction(self) -> None:
        with pytest.raises(
            ValueError, match="speed_ms must be finite and not negative"
        ):
            WalkStraightAction(entity_name="walker1", speed_ms=-1.0)

    def test_commanding_a_vehicle_is_a_no_op_rather_than_a_crash(self) -> None:
        """The validator is the guard; the runtime still must not fall over."""
        register_entity("npc1", MagicMock(spec=[]))
        try:
            WalkStraightAction(entity_name="npc1").execute(MagicMock())
        finally:
            unregister_entity("npc1")

    def test_an_unspawned_pedestrian_does_not_crash(self) -> None:
        entity = PedestrianEntity(
            PedestrianEntityConfig(
                role_name="walker2",
                spawn_location=SpawnTransform(carla.Transform()),
            )
        )
        entity.walk_straight(1.4)


class TestWalkingSpeed:
    """CARLA 0.10 scales a walker's commanded speed down about twentyfold; 1.0 does not."""

    def test_carla_010_is_given_the_speed_that_moves_it_at_that(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from autoware_carla_scenario.entity.pedestrian_entity import (
            walker_control_speed,
            walker_speed_command,
        )

        monkeypatch.setenv("TYPESAFE_CARLA_CARLA_REF", "ue5-dev")
        # 2 m/s needs a command of about 41 on 0.10.0, which walks none faster.
        assert walker_speed_command(2.0) == pytest.approx(41.0)
        assert walker_speed_command(0.0) == 0.0
        assert walker_control_speed(3.0) == pytest.approx(41.0)

    def test_carla_10_is_given_the_speed_itself(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from autoware_carla_scenario.entity.pedestrian_entity import (
            walker_control_speed,
            walker_speed_command,
        )

        monkeypatch.setenv("TYPESAFE_CARLA_CARLA_REF", "1.0")
        # Measured on CARLA 1.0: a command of 2 walks at 2.0 m/s.
        assert walker_speed_command(2.0) == pytest.approx(2.0)
        assert walker_control_speed(3.0) == pytest.approx(3.0)
        assert walker_control_speed(40.0) == pytest.approx(10.0)


class TestWalkStraightHeldSpeed:
    """A speed the server cannot walk is held at its walker maximum (#2487)."""

    @pytest.fixture
    def walker(self) -> PedestrianEntity:
        entity = PedestrianEntity(
            PedestrianEntityConfig(
                role_name="walker1",
                spawn_location=SpawnTransform(carla.Transform()),
            )
        )
        actor = MagicMock()
        transform = MagicMock()
        transform.get_forward_vector.return_value = carla.Vector3D(1.0, 0.0, 0.0)
        actor.get_transform.return_value = transform
        entity._walker = actor
        return entity

    def test_carla_010_holds_3_mps_at_2_and_warns(
        self,
        walker: PedestrianEntity,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        import logging

        from autoware_carla_scenario.entity.pedestrian_entity import (
            walker_speed_command,
        )

        monkeypatch.setenv("TYPESAFE_CARLA_CARLA_REF", "ue5-dev")
        with caplog.at_level(logging.WARNING):
            walker.walk_straight(3.0)
        actor = walker.actor
        assert actor is not None
        assert actor.apply_control.call_args[0][0].speed == pytest.approx(
            walker_speed_command(2.0)
        )
        held = [r.getMessage() for r in caplog.records if "held at" in r.getMessage()]
        assert len(held) == 1
        assert "3.00" in held[0] and "2.00" in held[0]

    def test_a_backend_is_given_the_held_speed(
        self, walker: PedestrianEntity, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TYPESAFE_CARLA_CARLA_REF", "ue5-dev")
        backend = MagicMock()
        backend.walk_straight.return_value = True
        walker.set_traffic_backend(backend)
        walker.walk_straight(3.0, yaw_deg=90.0)
        backend.walk_straight.assert_called_once_with(walker, 2.0, yaw_deg=90.0)

    def test_carla_10_walks_3_mps_as_asked(
        self, walker: PedestrianEntity, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TYPESAFE_CARLA_CARLA_REF", "1.0")
        walker.walk_straight(3.0)
        actor = walker.actor
        assert actor is not None
        assert actor.apply_control.call_args[0][0].speed == pytest.approx(3.0)

    def test_walker_held_speed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from autoware_carla_scenario.entity.pedestrian_entity import (
            walker_held_speed,
        )

        monkeypatch.setenv("TYPESAFE_CARLA_CARLA_REF", "ue5-dev")
        assert walker_held_speed(2.82) == pytest.approx(2.0)
        assert walker_held_speed(1.4) == pytest.approx(1.4)
        assert walker_held_speed(-1.0) == 0.0
        monkeypatch.setenv("TYPESAFE_CARLA_CARLA_REF", "1.0")
        assert walker_held_speed(2.82) == pytest.approx(2.82)
        assert walker_held_speed(12.0) == pytest.approx(10.0)


def test_a_revived_walker_keeps_its_perception_fault() -> None:
    """The fault follows the walker CARLA's crowd made us replace (#2737)."""
    import typesafe_carla.carla as carla_module

    from autoware_carla_scenario.entity._spawn import SpawnTransform
    from autoware_carla_scenario.entity.pedestrian_entity import (
        PedestrianEntity,
        PedestrianEntityConfig,
    )
    from autoware_carla_scenario.perception_fault import (
        PerceptionFault,
        perception_fault,
        reset_perception_faults,
        set_perception_fault,
    )

    class _Blueprint:
        def set_attribute(self, *args: object) -> None:
            pass

        def has_attribute(self, name: str) -> bool:
            return True

    class _Library:
        def find(self, name: str) -> _Blueprint:
            return _Blueprint()

    class _Walker:
        def __init__(self, actor_id: int, world: "_World") -> None:
            self.id = actor_id
            self.world = world

        def get_world(self) -> "_World":
            return self.world

        def get_transform(self) -> carla_module.Transform:
            return carla_module.Transform(
                carla_module.Location(x=1.0, y=2.0, z=0.0), carla_module.Rotation()
            )

        def destroy(self) -> None:
            pass

    class _World:
        def get_blueprint_library(self) -> _Library:
            return _Library()

        def try_spawn_actor(self, blueprint: object, transform: object) -> _Walker:
            return _Walker(2, self)

    reset_perception_faults()
    try:
        entity = PedestrianEntity(
            PedestrianEntityConfig("ped", SpawnTransform(carla_module.Transform()))
        )
        old = _Walker(1, _World())
        entity._walker = old  # type: ignore[assignment]
        set_perception_fault(1, PerceptionFault(visible=False))

        revived = entity._revive(old)  # type: ignore[arg-type]

        assert revived is not None and revived.id == 2
        assert perception_fault(1) is None
        assert perception_fault(2) == PerceptionFault(visible=False)
    finally:
        reset_perception_faults()


def test_fit_excluded_spells_the_emergency_words_as_globs() -> None:
    """The two lists stay in step (#2737)."""
    from autoware_carla_scenario.entity.fit import FIT_EXCLUDED
    from autoware_carla_scenario.utils.vehicles import EMERGENCY_BLUEPRINT_WORDS

    assert set(FIT_EXCLUDED) == {f"*{word}*" for word in EMERGENCY_BLUEPRINT_WORDS}
