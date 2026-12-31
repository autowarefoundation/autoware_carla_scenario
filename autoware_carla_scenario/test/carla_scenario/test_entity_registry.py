"""The entity registry: every lookup by role, and the typed lookups by kind."""

from __future__ import annotations

import logging
from typing import Iterator
from unittest.mock import MagicMock

import pytest
import typesafe_carla.carla as carla

from autoware_carla_scenario import (
    BaseAction,
    DespawnAction,
    EntityRole,
    LaneChangeAction,
    LaneChangeDirection,
    PedestrianEntity,
    PedestrianEntityConfig,
    SetSpeedAction,
    SpawnTransform,
    TurnAction,
    TurnDirection,
    VehicleEntity,
    VehicleEntityConfig,
    WalkStraightAction,
)
from autoware_carla_scenario.action_state import ActionState
from autoware_carla_scenario.actions.base import (
    control_holder,
    reset_control_slots,
)
from autoware_carla_scenario.conditions.base import BaseCondition
from autoware_carla_scenario.control_domain import ControlDomain
from autoware_carla_scenario.entity.registry import (
    clear_entities,
    find_entity_by_role_name,
    find_pedestrian_entity,
    find_vehicle_entity,
    register_entity,
    register_pedestrian_entity,
    register_vehicle_entity,
    unregister_entity,
)
from autoware_carla_scenario.traffic.driven import BackendDriven


@pytest.fixture(autouse=True)
def _empty_registry() -> Iterator[None]:
    clear_entities()
    yield
    clear_entities()


def _vehicle() -> VehicleEntity:
    return VehicleEntity(
        VehicleEntityConfig(
            role_name="npc1", spawn_location=SpawnTransform(carla.Transform())
        )
    )


def _pedestrian() -> PedestrianEntity:
    return PedestrianEntity(
        PedestrianEntityConfig(
            role_name="walker1", spawn_location=SpawnTransform(carla.Transform())
        )
    )


def test_a_vehicle_is_found_as_a_vehicle_only() -> None:
    vehicle = _vehicle()
    register_entity(EntityRole("npc1"), vehicle)

    assert find_entity_by_role_name("npc1") is vehicle
    assert find_vehicle_entity("npc1") is vehicle
    assert find_pedestrian_entity("npc1") is None


def test_a_pedestrian_is_found_as_a_pedestrian_only() -> None:
    walker = _pedestrian()
    register_entity("walker1", walker)

    assert find_entity_by_role_name(EntityRole("walker1")) is walker
    assert find_pedestrian_entity("walker1") is walker
    assert find_vehicle_entity("walker1") is None


def test_an_entity_of_neither_kind_is_found_by_every_lookup() -> None:
    double = MagicMock()
    register_entity("npc1", double)

    assert find_entity_by_role_name("npc1") is double
    assert find_vehicle_entity("npc1") is double
    assert find_pedestrian_entity("npc1") is double


def test_re_registering_a_role_replaces_it_across_kinds() -> None:
    register_entity("npc1", MagicMock())
    vehicle = _vehicle()
    register_entity("npc1", vehicle)

    assert find_entity_by_role_name("npc1") is vehicle
    assert find_pedestrian_entity("npc1") is None


def test_unregistering_forgets_every_kind() -> None:
    register_entity("npc1", MagicMock())
    unregister_entity("npc1")
    unregister_entity("npc1")  # forgetting an unknown role is fine

    assert find_entity_by_role_name("npc1") is None
    assert find_vehicle_entity("npc1") is None
    assert find_pedestrian_entity("npc1") is None


def test_register_vehicle_entity_finds_it_as_a_vehicle_only() -> None:
    vehicle = _vehicle()
    register_vehicle_entity(EntityRole("npc1"), vehicle)

    assert find_entity_by_role_name("npc1") is vehicle
    assert find_vehicle_entity("npc1") is vehicle
    assert find_pedestrian_entity("npc1") is None


def test_register_pedestrian_entity_finds_it_as_a_pedestrian_only() -> None:
    walker = _pedestrian()
    register_pedestrian_entity(EntityRole("walker1"), walker)

    assert find_entity_by_role_name("walker1") is walker
    assert find_pedestrian_entity("walker1") is walker
    assert find_vehicle_entity("walker1") is None


def test_the_typed_registrations_replace_a_role_across_kinds() -> None:
    register_entity("x", MagicMock())
    walker = _pedestrian()
    register_pedestrian_entity("x", walker)
    assert find_vehicle_entity("x") is None
    assert find_pedestrian_entity("x") is walker

    vehicle = _vehicle()
    register_vehicle_entity("x", vehicle)
    assert find_vehicle_entity("x") is vehicle
    assert find_pedestrian_entity("x") is None

    register_pedestrian_entity("x", walker)
    assert find_vehicle_entity("x") is None
    assert find_entity_by_role_name("x") is walker


def test_the_typed_registrations_are_forgotten_and_cleared() -> None:
    register_vehicle_entity("npc1", _vehicle())
    register_pedestrian_entity("walker1", _pedestrian())
    unregister_entity("npc1")
    assert find_entity_by_role_name("npc1") is None
    assert find_entity_by_role_name("walker1") is not None

    clear_entities()
    assert find_entity_by_role_name("walker1") is None


def test_walking_a_vehicle_says_it_is_not_a_pedestrian(
    caplog: pytest.LogCaptureFixture,
) -> None:
    register_entity("npc1", _vehicle())

    with caplog.at_level(logging.WARNING):
        WalkStraightAction(entity_name="npc1").execute(MagicMock())

    assert "is not a pedestrian" in caplog.text


@pytest.mark.parametrize(
    ("action", "method"),
    [
        (LaneChangeAction("walker1", LaneChangeDirection.LEFT), "change_lane"),
        (TurnAction("walker1", TurnDirection.LEFT), "turn_at_junction"),
        (SetSpeedAction("walker1", 30.0), "set_desired_speed"),
        (SetSpeedAction("walker1", 30.0, rate_kmh_s=5.0), "set_desired_speed"),
    ],
    ids=["lane_change", "turn", "set_speed", "set_speed_rate"],
)
def test_a_vehicle_action_on_a_pedestrian_raises_as_before(
    action: BaseAction, method: str
) -> None:
    # The vehicle lookup does not find a pedestrian, but these actions used
    # to call the method on whatever entity had the role, which raised.
    register_entity("walker1", _pedestrian())

    with pytest.raises(AttributeError, match=f"'PedestrianEntity'.*'{method}'"):
        action.execute(MagicMock())


def test_the_emergency_and_traffic_parameter_actions_on_a_pedestrian_raise() -> None:
    """As the other vehicle actions do, rather than saying "not found" (#2273)."""
    from autoware_carla_scenario import EmergencyAction, TrafficParametersAction
    from autoware_carla_scenario.traffic import (
        NullTrafficBackend,
        Spread,
        VehicleParameters,
    )

    register_entity("walker1", _pedestrian())
    with pytest.raises(AttributeError, match="'PedestrianEntity'.*'set_emergency'"):
        EmergencyAction("walker1").execute(MagicMock())
    parameters = TrafficParametersAction(
        VehicleParameters(speed_factor=Spread(0.5)), entity_name="walker1"
    )
    # Given straight to the action: NullTrafficBackend changes nothing, and
    # the pedestrian check comes before any change is asked for.
    parameters._backend = NullTrafficBackend()
    with pytest.raises(
        AttributeError, match="'PedestrianEntity'.*'override_vehicle_parameters'"
    ):
        parameters.execute(MagicMock())


def test_the_emergency_action_on_an_unknown_role_still_says_not_found(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from autoware_carla_scenario import EmergencyAction

    with caplog.at_level(logging.WARNING):
        EmergencyAction("npc9").execute(MagicMock())
    assert "entity 'npc9' not found" in caplog.text


def test_a_vehicle_action_on_an_unknown_role_says_not_found(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING):
        LaneChangeAction("npc9", LaneChangeDirection.LEFT).execute(MagicMock())

    assert "not found" in caplog.text


def test_clearing_forgets_every_kind() -> None:
    register_entity("npc1", MagicMock())
    register_entity("npc2", _vehicle())
    register_entity("walker1", _pedestrian())
    clear_entities()

    for role in ("npc1", "npc2", "walker1"):
        assert find_entity_by_role_name(role) is None
        assert find_vehicle_entity(role) is None
        assert find_pedestrian_entity(role) is None


# ---------------------------------------------------------------------------
# The ego by any of its names (#2271)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["Ego", "ego", "EGO", "hero", "Hero"])
def test_the_ego_is_found_by_any_name_the_actor_lookups_take(name: str) -> None:
    ego = MagicMock()
    register_entity("Ego", ego)
    assert find_vehicle_entity(name) is ego
    assert find_entity_by_role_name(name) is ego
    assert find_pedestrian_entity(name) is ego


def test_registering_under_an_alias_keeps_the_ego_under_its_canonical_name() -> None:
    ego = MagicMock()
    register_entity("hero", ego)
    assert find_entity_by_role_name("Ego") is ego
    unregister_entity("ego")
    assert find_entity_by_role_name("Ego") is None


def test_a_vehicle_registered_as_the_ego_is_found_as_ego() -> None:
    ego = _vehicle()
    register_vehicle_entity(EntityRole.ego(), ego)
    assert find_vehicle_entity("ego") is ego


def test_other_names_still_match_exactly() -> None:
    vehicle = _vehicle()
    register_vehicle_entity("npc1", vehicle)
    assert find_vehicle_entity("npc1") is vehicle
    assert find_vehicle_entity("NPC1") is None


@pytest.mark.parametrize(
    "name", ["Ego", "ego", "EGO", "hero", "HERO", EntityRole.ego()]
)
def test_the_ego_cannot_be_despawned_by_any_of_its_names(
    name: str | EntityRole,
) -> None:
    with pytest.raises(ValueError, match="the ego cannot be despawned"):
        DespawnAction(name)


@pytest.mark.parametrize(
    "name", ["Ego", "ego", "EGO", "hero", "HERO", EntityRole.ego()]
)
def test_the_ego_cannot_be_spawned_by_any_of_its_names(
    name: str | EntityRole,
) -> None:
    from autoware_carla_scenario.actions.spawn import SpawnAction

    with pytest.raises(ValueError, match="the ego is in the scene from the start"):
        SpawnAction(name)


def test_an_npc_can_still_be_spawned() -> None:
    from autoware_carla_scenario.actions.spawn import SpawnAction

    assert SpawnAction("npc1").entity_name == "npc1"


def test_an_npc_can_still_be_despawned() -> None:
    assert DespawnAction("npc1").entity_name == "npc1"


@pytest.mark.parametrize("name", ["", "   ", "\t\n"])
def test_a_blank_entity_name_is_refused(name: str) -> None:
    # It would despawn nothing, said only when it fires (#3797).
    with pytest.raises(ValueError, match="one of the two"):
        DespawnAction(name)
    with pytest.raises(ValueError, match="one of the two"):
        DespawnAction(name, name="  ")
    with pytest.raises(ValueError, match="a prop entity is taken away by its role"):
        DespawnAction(name, name="box", actor_prop="static.prop.box01")


def test_a_blank_entity_name_with_a_prop_name_takes_the_prop_away() -> None:
    # A blank entity name is none, as a blank prop name is.
    action = DespawnAction("  ", name="box")
    assert action.entity_name == ""
    assert action._name == "box"


# ---------------------------------------------------------------------------
# A despawned entity's control is given back (#3317)
# ---------------------------------------------------------------------------


class _DespawnActor:
    id = 7
    #: In the world until the despawn takes it out (its entity's actor then
    #: becomes None).
    is_alive = True

    def get_velocity(self) -> carla.Vector3D:
        return carla.Vector3D(10.0, 0.0, 0.0)


class _Despawnable(BackendDriven):
    """A vehicle the actions command and a despawn takes out."""

    def __init__(self) -> None:
        self.actor: _DespawnActor | None = _DespawnActor()
        self.speeds: list[float] = []
        self.turns = 0

    def change_lane(self, world: object, *args: object, **kwargs: object) -> bool:
        return True

    def lane_change_finished(self, world: object) -> bool:
        return False

    def cancel_lane_change(self, world: object) -> None:
        pass

    def turn_at_junction(self, world: object, *args: object, **kwargs: object) -> None:
        self.turns += 1

    def set_desired_speed(self, world: object, kmh: float) -> None:
        self.speeds.append(kmh)

    def release_from_traffic(self, world: object) -> None:
        pass

    def destroy(self) -> None:
        self.actor = None


class _NoWorld:
    id = 1

    def get_actors(self) -> list[object]:
        return []


class _Never(BaseCondition):
    def check(self, world: object, elapsed: float) -> None:  # type: ignore[override]
        return None


class _HoldsTwo(BaseAction):
    """A run holding the lateral domain of two entities until it is stopped."""

    def __init__(self) -> None:
        super().__init__(label="two", until=_Never("never"))
        self.stopped = 0

    def _control_claims(self) -> list[tuple[str, ControlDomain]]:
        return [("npc", ControlDomain.LATERAL), ("npc2", ControlDomain.LATERAL)]

    def execute(self, world: carla.World) -> None:
        pass

    def _stopped(self, world: carla.World) -> None:
        self.stopped += 1


@pytest.fixture
def _despawn_slots(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    import autoware_carla_scenario.actions.set_speed as set_speed
    import autoware_carla_scenario.actions.spawn as spawn

    monkeypatch.setattr(spawn, "forget_brought_in", lambda world, name: None)
    monkeypatch.setattr(set_speed, "tick_seconds", lambda world: 0.05)
    reset_control_slots()
    yield
    reset_control_slots()


@pytest.mark.usefixtures("_despawn_slots")
def test_a_despawn_ends_the_lane_change_on_its_entity_and_frees_it() -> None:
    """The lane change never settles on a vehicle gone: the despawn stops it,
    as an override would, and a turn on the entity spawned again under its
    name takes the lateral domain unopposed (#3317)."""
    world = _NoWorld()
    register_entity("npc", _Despawnable())
    lane_change = LaneChangeAction("npc", LaneChangeDirection.LEFT)
    lane_change.tick(world, 0.0)  # type: ignore[arg-type]
    lane_change.tick(world, 0.05)  # type: ignore[arg-type]
    assert lane_change.state is ActionState.RUNNING

    DespawnAction("npc").tick(world, 0.1)  # type: ignore[arg-type]
    for tick in range(3, 10):
        lane_change.tick(world, 0.05 * tick)  # type: ignore[arg-type]

    assert lane_change.state is ActionState.COMPLETE
    assert control_holder("npc", ControlDomain.LATERAL, 0.5) is None
    again = _Despawnable()
    register_entity("npc", again)
    TurnAction("npc", TurnDirection.LEFT).tick(world, 0.5)  # type: ignore[arg-type]
    assert again.turns == 1


@pytest.mark.usefixtures("_despawn_slots")
def test_a_despawn_ends_a_speed_ramp_which_leaves_the_respawned_entity_alone() -> None:
    """A rate-limited speed change reissues every tick: stopped with its
    vehicle gone, it never commands the one spawned again under its name
    (#3317)."""
    world = _NoWorld()
    register_entity("npc", _Despawnable())
    ramp = SetSpeedAction("npc", target_speed_kmh=0.0, rate_kmh_s=5.0)
    ramp.tick(world, 0.0)  # type: ignore[arg-type]
    ramp.tick(world, 0.05)  # type: ignore[arg-type]
    assert ramp.state is ActionState.RUNNING

    DespawnAction("npc").tick(world, 0.1)  # type: ignore[arg-type]
    assert ramp.state is ActionState.COMPLETE
    assert control_holder("npc", ControlDomain.LONGITUDINAL, 0.1) is None

    again = _Despawnable()
    register_entity("npc", again)
    ramp.tick(world, 0.15)  # type: ignore[arg-type]
    assert again.speeds == []
    SetSpeedAction("npc", target_speed_kmh=30.0).tick(world, 0.2)  # type: ignore[arg-type]
    assert again.speeds == [30.0]


@pytest.mark.usefixtures("_despawn_slots")
def test_a_run_holding_two_entities_is_stopped_and_frees_both() -> None:
    """As an override does: the run holding the despawned entity is stopped,
    its hook run, and gives back what it held of the other entity too
    (#3317)."""
    world = _NoWorld()
    register_entity("npc", _Despawnable())
    two = _HoldsTwo()
    two.tick(world, 0.0)  # type: ignore[arg-type]
    assert control_holder("npc2", ControlDomain.LATERAL, 0.05) is not None

    DespawnAction("npc").tick(world, 0.1)  # type: ignore[arg-type]

    assert two.state is ActionState.COMPLETE
    assert two.stopped == 1
    assert control_holder("npc", ControlDomain.LATERAL, 0.1) is None
    assert control_holder("npc2", ControlDomain.LATERAL, 0.1) is None


@pytest.mark.usefixtures("_despawn_slots")
def test_a_despawn_leaves_a_run_that_held_its_entity_for_a_tick_alone() -> None:
    """An instantaneous repeating action held the domain for its trigger's
    tick: nothing to stop, and it is not taken out of standby (#3317)."""
    world = _NoWorld()
    register_entity("npc", _Despawnable())
    turn = TurnAction("npc", TurnDirection.LEFT, once=False)
    turn.tick(world, 0.1)  # type: ignore[arg-type]
    state = turn.state

    DespawnAction("npc").tick(world, 0.1)  # type: ignore[arg-type]

    assert turn.state is state
    assert control_holder("npc", ControlDomain.LATERAL, 0.1) is None


@pytest.mark.usefixtures("_despawn_slots")
def test_a_despawn_with_no_run_holding_its_entity_stops_nothing() -> None:
    """After the run (its holds given back), a despawn is as before."""
    from autoware_carla_scenario.actions.base import stop_control_of

    register_entity("npc", _Despawnable())
    assert stop_control_of(_NoWorld(), "npc", "teardown") == []  # type: ignore[arg-type]
    DespawnAction("npc").tick(_NoWorld(), 0.0)  # type: ignore[arg-type]
    assert find_entity_by_role_name("npc") is None
