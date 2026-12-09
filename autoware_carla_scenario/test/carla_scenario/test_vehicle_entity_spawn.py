"""A vehicle's spawn: a transform it is placed at is finite, a spawn called
again does not leave the first actor in the world (#2761), and a destroy that
raises does not keep the next spawn from spawning (#3119).

A NaN or infinite location used to go to ``try_spawn_actor`` as it was, and
a NaN yaw made every retry's offset NaN.  A second ``spawn()`` overwrote the
handle, so ``destroy()`` removed only the second actor and the first stayed
until the next run's leftover sweep.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any, List

import pytest
import typesafe_carla.carla as carla

from autoware_carla_scenario.entity import (
    EgoVehicle,
    SpawnTransform,
    VehicleEntity,
    VehicleEntityConfig,
)
from autoware_carla_scenario.entity import ego as ego_module
from autoware_carla_scenario.entity import vehicle_entity
from autoware_carla_scenario.entity.ego import EgoConfig


def _transform(
    x: float = 0.0, z: float = 0.3, yaw: float = 0.0, pitch: float = 0.0
) -> carla.Transform:
    return carla.Transform(
        carla.Location(x=x, y=0.0, z=z), carla.Rotation(pitch=pitch, yaw=yaw)
    )


class TestTheTransformIsFinite:
    def test_a_finite_transform_is_kept(self) -> None:
        transform = _transform(x=1.5, yaw=90.0)
        assert SpawnTransform(transform).value is transform

    @pytest.mark.parametrize(
        ("kwargs", "name"),
        [
            ({"x": math.nan}, "location.x"),
            ({"z": math.inf}, "location.z"),
            ({"yaw": math.nan}, "rotation.yaw"),
            ({"pitch": -math.inf}, "rotation.pitch"),
        ],
    )
    def test_a_non_finite_one_is_refused(self, kwargs: dict, name: str) -> None:
        with pytest.raises(ValueError, match=rf"^SpawnTransform {name} must be finite"):
            SpawnTransform(_transform(**kwargs))

    @pytest.mark.parametrize("value", [None, "abc"])
    def test_a_coordinate_that_is_no_number_is_refused(self, value: object) -> None:
        """A ValueError naming it, not float()'s TypeError naming nothing."""
        location = SimpleNamespace(x=value, y=0.0, z=0.0)
        rotation = SimpleNamespace(pitch=0.0, yaw=0.0, roll=0.0)
        with pytest.raises(
            ValueError, match=r"^SpawnTransform location\.x must be a number, got "
        ):
            SpawnTransform(SimpleNamespace(location=location, rotation=rotation))  # type: ignore[arg-type]


class _Actor:
    def __init__(self) -> None:
        self.destroyed = False

    def destroy(self) -> bool:
        self.destroyed = True
        return True


@pytest.fixture
def spawned(monkeypatch: pytest.MonkeyPatch) -> List[_Actor]:
    """Every actor spawned, by either entity."""
    actors: List[_Actor] = []

    def _spawn(*_args: Any, **_kwargs: Any) -> _Actor:
        actors.append(_Actor())
        return actors[-1]

    monkeypatch.setattr(vehicle_entity, "spawn_vehicle_actor", _spawn)
    monkeypatch.setattr(ego_module, "spawn_vehicle_actor", _spawn)
    return actors


class TestASpawnCalledAgain:
    def test_an_npc_destroys_the_actor_it_held(self, spawned: List[_Actor]) -> None:
        npc = VehicleEntity(
            VehicleEntityConfig(
                role_name="npc1", spawn_location=SpawnTransform(_transform())
            )
        )
        first = npc.spawn(None)  # type: ignore[arg-type]
        second = npc.spawn(None)  # type: ignore[arg-type]
        assert first is spawned[0] and second is spawned[1]
        assert spawned[0].destroyed and not spawned[1].destroyed
        assert npc.actor is second
        npc.destroy()
        assert all(actor.destroyed for actor in spawned)

    def test_the_ego_destroys_the_actor_it_held(self, spawned: List[_Actor]) -> None:
        ego = EgoVehicle()
        config = EgoConfig(SpawnTransform(_transform()))
        ego.spawn(None, config)  # type: ignore[arg-type]
        second = ego.spawn(None, config)  # type: ignore[arg-type]
        assert spawned[0].destroyed and not spawned[1].destroyed
        assert ego.actor is second
        ego.destroy()
        assert all(actor.destroyed for actor in spawned)

    def test_an_ego_attached_to_an_actor_only_lets_go_of_it(
        self, spawned: List[_Actor]
    ) -> None:
        class _Attached(EgoVehicle):
            attaches_to_existing_actor = True

        ego = _Attached()
        config = EgoConfig(SpawnTransform(_transform()))
        ego.spawn(None, config)  # type: ignore[arg-type]
        second = ego.spawn(None, config)  # type: ignore[arg-type]
        assert not spawned[0].destroyed
        assert ego.actor is second


class _DeadActor:
    """An actor whose server is gone: its destroy() RPC raises."""

    def __init__(self) -> None:
        self.destroy_calls = 0

    def destroy(self) -> bool:
        self.destroy_calls += 1
        raise RuntimeError("rpc: timeout (server gone)")


class TestADestroyThatRaises:
    """The handle is forgotten even when the actor's destroy() raises, so the
    next attempt's spawn() spawns rather than raising again (#3119)."""

    def test_an_npc_forgets_its_actor_and_spawns_again(
        self, spawned: List[_Actor]
    ) -> None:
        npc = VehicleEntity(
            VehicleEntityConfig(
                role_name="npc1", spawn_location=SpawnTransform(_transform())
            )
        )
        dead = _DeadActor()
        npc._vehicle = dead  # type: ignore[assignment]
        with pytest.raises(RuntimeError, match="server gone"):
            npc.destroy()
        assert npc.actor is None
        actor = npc.spawn(None)  # type: ignore[arg-type]
        assert spawned == [actor]
        assert dead.destroy_calls == 1

    def test_an_npc_forgets_its_lane_change_first(
        self, spawned: List[_Actor], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        npc = VehicleEntity(
            VehicleEntityConfig(
                role_name="npc1", spawn_location=SpawnTransform(_transform())
            )
        )
        forgotten: List[bool] = []
        monkeypatch.setattr(npc, "forget_lane_change", lambda: forgotten.append(True))
        npc._vehicle = _DeadActor()  # type: ignore[assignment]
        npc._left_as = 41
        with pytest.raises(RuntimeError):
            npc.destroy()
        assert forgotten == [True]
        assert npc._left_as is None

    def test_the_ego_forgets_its_actor_and_spawns_again(
        self, spawned: List[_Actor]
    ) -> None:
        ego = EgoVehicle()
        dead = _DeadActor()
        ego._vehicle = dead  # type: ignore[assignment]
        with pytest.raises(RuntimeError, match="server gone"):
            ego.destroy()
        assert ego.actor is None
        actor = ego.spawn(None, EgoConfig(SpawnTransform(_transform())))  # type: ignore[arg-type]
        assert spawned == [actor]
        assert dead.destroy_calls == 1

    def test_an_ego_attached_to_an_actor_never_destroys_it(
        self, spawned: List[_Actor]
    ) -> None:
        class _Attached(EgoVehicle):
            attaches_to_existing_actor = True

        ego = _Attached()
        dead = _DeadActor()
        ego._vehicle = dead  # type: ignore[assignment]
        ego.destroy()
        assert ego.actor is None
        assert dead.destroy_calls == 0
        ego.spawn(None, EgoConfig(SpawnTransform(_transform())))  # type: ignore[arg-type]
        assert len(spawned) == 1
        assert dead.destroy_calls == 0
