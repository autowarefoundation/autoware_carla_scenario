"""Unit tests for :class:`AutowareEgoEntity`.

The CARLA world/actor are faked with lightweight stand-ins so no live CARLA
server is required.  These tests verify the attach-instead-of-spawn behaviour,
the no-destroy lifecycle, and the readiness wait driven through the
:class:`~autoware_carla_scenario.entity.ego.EgoVehicle` lifecycle hooks
(``on_scenario_start`` / ``on_tick`` / ``on_scenario_end``).
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import List
from unittest import mock

import typesafe_carla.carla as carla
import pytest

from autoware_carla_scenario.autoware_bridge import (
    AutowareBridgeConfig,
    BridgePose,
    FakeAutowareBridge,
)
from autoware_carla_scenario.constants import EGO_ROLE_NAME
from autoware_carla_scenario.ego_base_link import ego_base_link
from autoware_carla_scenario.entity import AutowareEgoEntity

#: Where the fake ego actually stands, and the same pose in the map frame.
_CARLA_SPAWN = carla.Transform(
    carla.Location(x=1.0, y=-2.0, z=0.5), carla.Rotation(yaw=-28.6479)
)


@pytest.fixture(autouse=True)
def _map_frame_without_a_map(monkeypatch: pytest.MonkeyPatch) -> None:
    """Convert CARLA poses to the map frame without loading a map.

    The real :func:`to_map_frame` needs the projector offsets a loaded map
    carries; what these tests are about is which pose the entity picks, so the
    conversion is stood in for by the y-flip it reduces to on a map whose
    offsets are zero.
    """

    def _flip_y(pose):
        return BridgePose.from_yaw(
            x=pose.x, y=-pose.y, z=pose.z, yaw=math.radians(-pose.yaw)
        )

    monkeypatch.setattr(
        "autoware_carla_scenario.entity.bridged_ego.to_map_frame", _flip_y
    )


_INITIAL = BridgePose.from_yaw(x=1.0, y=2.0, z=0.5, yaw=0.5)
_GOAL = BridgePose.from_yaw(x=10.0, y=20.0, z=3.0, yaw=1.5)


# ---------------------------------------------------------------------------
# Fake CARLA world / actor
# ---------------------------------------------------------------------------


class _FakeActor:
    def __init__(
        self, actor_id: int, role_name: str, transform: "carla.Transform | None" = None
    ) -> None:
        self.id = actor_id
        self.attributes = {"role_name": role_name}
        self.destroyed = False
        self._transform = transform if transform is not None else _CARLA_SPAWN
        self.controls: List["carla.VehicleControl"] = []
        self.type_id = "vehicle.lincoln.mkz"
        self.light_state = 0
        self.lights_set: List[int] = []

    def apply_control(self, control: "carla.VehicleControl") -> None:
        self.controls.append(control)

    def get_light_state(self) -> int:
        return self.light_state

    def set_light_state(self, state: int) -> None:
        self.light_state = int(state)
        self.lights_set.append(int(state))

    def get_transform(self) -> "carla.Transform":
        return self._transform

    def destroy(self) -> None:
        self.destroyed = True


class _FakeActorList:
    def __init__(self, actors: List[_FakeActor]) -> None:
        self._actors = actors

    def __iter__(self):
        return iter(self._actors)

    def filter(self, _pattern: str) -> List[_FakeActor]:
        """Every fake actor here is a vehicle, so the pattern does not narrow."""
        return list(self._actors)


class _FakeSettings:
    def __init__(self, synchronous_mode: bool) -> None:
        self.synchronous_mode = synchronous_mode


class _FakeWorld:
    def __init__(
        self,
        actors: List[_FakeActor],
        synchronous_mode: bool = False,
        reveal_after_ticks: int | None = None,
        revealed: "_FakeActor | None" = None,
    ) -> None:
        self._actors = actors
        self._settings = _FakeSettings(synchronous_mode)
        self._reveal_after_ticks = reveal_after_ticks
        self._revealed = revealed
        self.ticks = 0

    def get_settings(self) -> _FakeSettings:
        return self._settings

    def tick(self) -> None:
        """Step the world, revealing the ego once enough ticks have passed.

        Stands in for the interface node, which spawns the ego only after it has
        seen the world advance.
        """
        self.ticks += 1
        if (
            self._reveal_after_ticks is not None
            and self._revealed is not None
            and self.ticks >= self._reveal_after_ticks
            and self._revealed not in self._actors
        ):
            self._actors.append(self._revealed)

    def get_actors(self) -> _FakeActorList:
        return _FakeActorList(self._actors)


def _make_entity(bridge=None, **config_kwargs) -> AutowareEgoEntity:
    bridge = bridge if bridge is not None else FakeAutowareBridge()
    config = AutowareBridgeConfig(**config_kwargs) if config_kwargs else None
    return AutowareEgoEntity(
        config, bridge=bridge, initial_pose=_INITIAL, goal_pose=_GOAL
    )


def _place(entity: AutowareEgoEntity, world) -> "_FakeActor":
    """Give *entity* the world's ego, as :meth:`spawn` would.

    The spawn itself needs a CARLA blueprint library; these tests only need the
    entity to have its actor, so the placement is stubbed and the ego already
    standing in the fake world is the one returned.
    """
    actor = next(
        a for a in world.get_actors() if a.attributes["role_name"] == str(EGO_ROLE_NAME)
    )
    with mock.patch(
        "autoware_carla_scenario.entity.ego.spawn_vehicle_actor",
        return_value=actor,
    ):
        return entity.spawn(world, _spawn_config())


def _assert_pose_close(actual, expected) -> None:
    """Compare two poses component-wise; the derived one is exact only to float."""
    assert actual is not None
    for got, want in (
        (actual.position.x, expected.position.x),
        (actual.position.y, expected.position.y),
        (actual.position.z, expected.position.z),
        (actual.rotation.w, expected.rotation.w),
        (actual.rotation.x, expected.rotation.x),
        (actual.rotation.y, expected.rotation.y),
        (actual.rotation.z, expected.rotation.z),
    ):
        assert got == pytest.approx(want, abs=1e-6)


def _drive_to_ready(entity: AutowareEgoEntity, world: _FakeWorld, max_ticks=50) -> None:
    entity.on_scenario_start(world)
    for _ in range(max_ticks):
        entity.on_tick(world, 0.0)
        if entity.is_initialized or entity.termination_requested:
            break


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


def test_use_autopilot_is_false() -> None:
    # The runner relies on this to skip TrafficManager autopilot on the ego.
    assert AutowareEgoEntity.use_autopilot is False


def test_constructor_requires_bridge() -> None:
    # bridge is a required keyword argument until the live gRPC transport lands.
    with pytest.raises(TypeError):
        AutowareEgoEntity(initial_pose=_INITIAL, goal_pose=_GOAL)  # type: ignore[call-arg]


# ---------------------------------------------------------------------------
# Spawn behaviour
# ---------------------------------------------------------------------------


def test_spawn_places_the_ego_where_the_scenario_said(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The scenario resolved the spawn pose; the ego goes there, not elsewhere."""
    spawned = _FakeActor(42, str(EGO_ROLE_NAME))
    seen: dict = {}

    def _fake_spawn(world, vehicle_type, role_name, spawn_location, **kwargs):
        seen.update(role_name=role_name, spawn_location=spawn_location)
        return spawned

    monkeypatch.setattr(
        "autoware_carla_scenario.entity.ego.spawn_vehicle_actor",
        _fake_spawn,
    )
    entity = _make_entity()
    config = _spawn_config()

    actor = entity.spawn(_FakeWorld([]), config)  # type: ignore[arg-type]

    assert actor is spawned
    assert entity.actor is spawned
    assert seen["role_name"] == str(EGO_ROLE_NAME)
    assert seen["spawn_location"] is config.spawn_location


def test_destroy_destroys_the_ego_it_spawned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The actor is the scenario's, so it does not outlive the run."""
    spawned = _FakeActor(42, str(EGO_ROLE_NAME))
    monkeypatch.setattr(
        "autoware_carla_scenario.entity.ego.spawn_vehicle_actor",
        lambda *a, **k: spawned,
    )
    entity = _make_entity()
    entity.spawn(_FakeWorld([]), _spawn_config())  # type: ignore[arg-type]

    entity.destroy()

    assert spawned.destroyed is True
    assert entity.actor is None


def test_the_runner_cleans_up_an_ego_this_entity_spawned() -> None:
    assert AutowareEgoEntity.attaches_to_existing_actor is False


def _spawn_config():
    from autoware_carla_scenario.entity._spawn import SpawnPointIndex
    from autoware_carla_scenario.scenario_base import EgoConfig

    return EgoConfig(
        vehicle_type="vehicle.fuso.mitsubishi", spawn_location=SpawnPointIndex(0)
    )


def test_lifecycle_configures_and_reaches_ready() -> None:
    bridge = FakeAutowareBridge(ready_after=2)
    ego_actor = _FakeActor(42, str(EGO_ROLE_NAME))
    world = _FakeWorld([ego_actor])
    entity = _make_entity(bridge=bridge)
    _place(entity, world)

    assert not entity.is_initialized
    _drive_to_ready(entity, world)

    assert entity.is_initialized
    assert not entity.termination_requested
    # Autoware was handed the mission once, then readiness was polled.
    _assert_pose_close(bridge.configured_initial_pose, _INITIAL)
    assert bridge.configured_goal == _GOAL
    assert bridge.calls.count("configure") == 1


def test_a_bridge_with_the_two_argument_configure_still_works() -> None:
    """A mission without waypoints is configured the way it was before them.

    ``AutowareBridge`` is exported; an implementation written against
    ``configure(initial_pose, goal)`` must keep working for every run that
    names no waypoints.
    """

    class _LegacyBridge(FakeAutowareBridge):
        def configure(self, initial_pose, goal):  # type: ignore[override]
            super().configure(initial_pose, goal)

    bridge = _LegacyBridge()
    world = _FakeWorld([_FakeActor(42, str(EGO_ROLE_NAME))])
    entity = _make_entity(bridge=bridge)
    _place(entity, world)

    entity.on_scenario_start(world)

    assert bridge.configured_goal == _GOAL


def test_on_scenario_start_before_spawn_raises() -> None:
    entity = _make_entity()
    world = _FakeWorld([])

    with pytest.raises(RuntimeError, match="before spawn"):
        entity.on_scenario_start(world)


def test_on_scenario_start_requires_poses() -> None:
    ego_actor = _FakeActor(42, str(EGO_ROLE_NAME))
    world = _FakeWorld([ego_actor])
    entity = AutowareEgoEntity(bridge=FakeAutowareBridge())  # no poses
    _place(entity, world)

    # The message has to name the way out: the poses come from the scenario's
    # setup(), which is the only place they exist.
    with pytest.raises(ValueError, match="set_mission"):
        entity.on_scenario_start(world)


def test_on_tick_before_start_is_noop() -> None:
    entity = _make_entity()
    world = _FakeWorld([])
    # Not configured yet -> must not raise or poll.
    entity.on_tick(world, 0.0)
    assert not entity.is_initialized


def test_not_ready_in_time_requests_termination() -> None:
    # Autoware never reports ready within the tick budget.
    bridge = FakeAutowareBridge(ready_after=10_000)
    ego_actor = _FakeActor(42, str(EGO_ROLE_NAME))
    world = _FakeWorld([ego_actor])
    entity = _make_entity(bridge=bridge, ready_timeout_ticks=3)
    _place(entity, world)

    entity.on_scenario_start(world)
    for _ in range(50):
        entity.on_tick(world, 0.0)
        if entity.termination_requested:
            break

    assert entity.termination_requested
    assert not entity.is_initialized


def test_on_scenario_end_closes_bridge() -> None:
    bridge = FakeAutowareBridge()
    world = _FakeWorld([_FakeActor(42, str(EGO_ROLE_NAME))])
    entity = _make_entity(bridge=bridge)

    entity.on_scenario_end(world)

    assert bridge.closed is True


class TestInitialPoseIsCheckedAgainstTheEgo:
    """Where the ego is is a different question from where it should be."""

    def test_the_attached_actor_supplies_a_pose_no_one_set(self) -> None:
        # A scenario knows its goal in setup(); the ego it will attach to does
        # not exist yet, and its pose is chosen by whoever spawns it.
        bridge = FakeAutowareBridge()
        entity = AutowareEgoEntity(bridge=bridge, goal_pose=_GOAL)
        world = _FakeWorld([_FakeActor(1, str(EGO_ROLE_NAME))])
        _place(entity, world)

        entity.on_scenario_start(world)

        _assert_pose_close(bridge.configured_initial_pose, _INITIAL)
        assert bridge.configured_goal is _GOAL

    def test_the_scenario_pose_wins_when_it_has_one(self) -> None:
        # It is a spawn snapped onto the road surface -- what base_link means --
        # while the actor's transform is measured from the actor's own origin.
        bridge = FakeAutowareBridge()
        entity = _make_entity(bridge=bridge)
        world = _FakeWorld([_FakeActor(1, str(EGO_ROLE_NAME))])
        _place(entity, world)

        entity.on_scenario_start(world)

        assert bridge.configured_initial_pose is _INITIAL

    def test_a_matching_expectation_is_quiet(self, caplog) -> None:
        entity = _make_entity()
        world = _FakeWorld([_FakeActor(1, str(EGO_ROLE_NAME))])
        _place(entity, world)

        with caplog.at_level("WARNING"):
            entity.on_scenario_start(world)

        assert "where the scenario expected it" not in caplog.text

    @pytest.mark.parametrize("role", [str(EGO_ROLE_NAME), "ego", "hero"])
    def test_the_attach_log_names_the_role_the_ego_has(self, caplog, role) -> None:
        # #2044: an ego spawned for CARLA's native Autoware interface is
        # ``ego``, and the log says so rather than the framework's ``Ego``.
        entity = _make_entity()
        actor = _FakeActor(1, role)
        with mock.patch(
            "autoware_carla_scenario.entity.ego.spawn_vehicle_actor",
            return_value=actor,
        ):
            entity.spawn(_FakeWorld([actor]), _spawn_config())

        with caplog.at_level("INFO"):
            entity.on_scenario_start(_FakeWorld([actor]))

        assert f"attach to the ego: id=1 role_name={role}" in caplog.text

    def test_an_ego_somewhere_else_is_reported(self, caplog) -> None:
        # The interface node's spawn_point and the scenario's spawn are set on
        # opposite sides of the run; when they disagree, that is said out loud
        # instead of becoming a localization error nobody can place.
        bridge = FakeAutowareBridge()
        entity = _make_entity(bridge=bridge)
        entity.attaches_to_existing_actor = True
        elsewhere = carla.Transform(carla.Location(x=50.0, y=-2.0, z=0.5))
        world = _FakeWorld([_FakeActor(1, str(EGO_ROLE_NAME), elsewhere)])
        _place(entity, world)

        with caplog.at_level("WARNING"):
            entity.on_scenario_start(world)

        assert "49.00 m from where the scenario expected it" in caplog.text
        # The actor is not the framework's: the scenario's pose is kept.
        assert bridge.configured_initial_pose is _INITIAL

    @staticmethod
    def _shifted(dy: float, z: float = 2.0) -> "carla.Transform":
        """The fake ego's spawn moved *dy* across its lane (CARLA y), as a
        spawn retry moves it, and standing at another height."""
        return carla.Transform(
            carla.Location(x=1.0, y=-2.0 - dy, z=z), carla.Rotation(yaw=-28.6479)
        )

    @pytest.mark.parametrize("dy", [0.1, 0.5, 1.0])
    def test_a_spawn_retry_s_shift_is_localized_where_the_ego_stands(
        self, caplog, dy
    ) -> None:
        # #2469: a retry shifts the ego across its lane by up to
        # t_step * max_count (1.0 m with the defaults); Autoware was handed the
        # planned pose regardless, and NDT started off the real actor.  1.0 m
        # itself, which the warning's ``>`` let through, is reported too.
        bridge = FakeAutowareBridge()
        entity = _make_entity(bridge=bridge)
        world = _FakeWorld([_FakeActor(1, str(EGO_ROLE_NAME), self._shifted(dy))])
        _place(entity, world)

        with caplog.at_level("INFO"):
            entity.on_scenario_start(world)

        # The actor's position and heading, at the scenario's (road) height.
        _assert_pose_close(
            bridge.configured_initial_pose,
            BridgePose.from_yaw(x=1.0, y=2.0 + dy, z=0.5, yaw=0.5),
        )
        assert f"spawned {dy:.2f} m from where the scenario expected it" in (
            caplog.text
        )
        assert not [
            r
            for r in caplog.records
            if r.levelname == "WARNING" and "scenario expected it" in r.getMessage()
        ]

    def test_a_spawn_far_from_the_plan_is_localized_there_and_warned_about(
        self, caplog
    ) -> None:
        bridge = FakeAutowareBridge()
        entity = _make_entity(bridge=bridge)
        world = _FakeWorld([_FakeActor(1, str(EGO_ROLE_NAME), self._shifted(3.0))])
        _place(entity, world)

        with caplog.at_level("WARNING"):
            entity.on_scenario_start(world)

        assert "3.00 m from where the scenario expected it" in caplog.text
        _assert_pose_close(
            bridge.configured_initial_pose,
            BridgePose.from_yaw(x=1.0, y=5.0, z=0.5, yaw=0.5),
        )

    def test_an_attached_ego_keeps_the_scenario_pose(self, caplog) -> None:
        bridge = FakeAutowareBridge()
        entity = _make_entity(bridge=bridge)
        entity.attaches_to_existing_actor = True
        world = _FakeWorld([_FakeActor(1, str(EGO_ROLE_NAME), self._shifted(0.5))])
        _place(entity, world)

        with caplog.at_level("INFO"):
            entity.on_scenario_start(world)

        assert bridge.configured_initial_pose is _INITIAL
        assert "where the scenario expected it" not in caplog.text

    def test_a_height_difference_alone_is_not_a_disagreement(self, caplog) -> None:
        # The two heights are measured from different places: the scenario's
        # from the road surface, the actor's from its own origin.
        entity = _make_entity()
        higher = carla.Transform(carla.Location(x=1.0, y=-2.0, z=2.0))
        world = _FakeWorld([_FakeActor(1, str(EGO_ROLE_NAME), higher)])
        _place(entity, world)

        with caplog.at_level("WARNING"):
            entity.on_scenario_start(world)

        assert "where the scenario expected it" not in caplog.text


class TestTheMissionIsHandedOverAtBaseLink:
    """Autoware's poses are base_link's -- the rear axle -- not the actor's centre."""

    @staticmethod
    def _behind(pose: BridgePose, distance: float) -> tuple[float, float]:
        yaw = 2.0 * math.atan2(pose.rotation.z, pose.rotation.w)
        return (
            pose.position.x - distance * math.cos(yaw),
            pose.position.y - distance * math.sin(yaw),
        )

    def test_the_initial_pose_and_goal_move_back_to_the_rear_axle(self) -> None:
        # Handed over at the centre, localization started half a wheelbase ahead
        # of the car; NDT settled metres off, and the ego steered off the road.
        bridge = FakeAutowareBridge()
        entity = _make_entity(bridge=bridge, base_link_offset_m=-1.425)
        world = _FakeWorld([_FakeActor(1, str(EGO_ROLE_NAME))])
        _place(entity, world)

        entity.on_scenario_start(world)

        for got, given in (
            (bridge.configured_initial_pose, _INITIAL),
            (bridge.configured_goal, _GOAL),
        ):
            assert got is not None
            assert (got.position.x, got.position.y) == pytest.approx(
                self._behind(given, 1.425)
            )
            assert got.position.z == pytest.approx(given.position.z)
            assert got.rotation == given.rotation

    def test_waypoints_move_with_the_goal(self) -> None:
        bridge = FakeAutowareBridge()
        entity = _make_entity(bridge=bridge, base_link_offset_m=-1.0)
        waypoint = BridgePose.from_yaw(x=5.0, y=5.0, z=0.0, yaw=math.pi / 2)
        entity.set_mission(_INITIAL, _GOAL, [waypoint])
        world = _FakeWorld([_FakeActor(1, str(EGO_ROLE_NAME))])
        _place(entity, world)

        entity.on_scenario_start(world)

        (got,) = bridge.configured_waypoints
        assert (got.position.x, got.position.y) == pytest.approx((5.0, 4.0))

    def test_the_offset_is_derived_from_the_vehicle_by_default(self) -> None:
        bridge = FakeAutowareBridge()
        entity = _make_entity(bridge=bridge)
        world = _FakeWorld([_FakeActor(1, str(EGO_ROLE_NAME))])
        _place(entity, world)

        with mock.patch(
            "autoware_carla_scenario.driver.observation.rear_axle_offset",
            return_value=-2.0,
        ) as derive:
            entity.on_scenario_start(world)

        derive.assert_called_once_with(entity.actor, None)
        # The run's records put the ego's base_link where the stack has it (#739).
        assert ego_base_link() == -2.0
        goal = bridge.configured_goal
        assert goal is not None
        assert (goal.position.x, goal.position.y) == pytest.approx(
            self._behind(_GOAL, 2.0)
        )


class TestRouteTo:
    """Delivering a destination to Autoware is the entity's job, not the action's.

    The action says where and when; how a goal becomes something this stack can
    act on -- snapped onto the road it will drive, and expressed in Autoware's
    own ``map`` frame -- is knowledge about the stack, so it lives here.
    """

    def test_a_lanelet_goal_arrives_snapped_and_in_the_map_frame(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from autoware_carla_scenario.coordinate import CarlaWorldPose, Lanelet2Pose

        snapped = CarlaWorldPose(x=40.0, y=50.0, z=1.0, yaw=-90.0)
        monkeypatch.setattr(
            "autoware_carla_scenario.coordinate.to_opendrive",
            lambda pose: pose,
        )
        monkeypatch.setattr(
            "autoware_carla_scenario.coordinate.snap_to_carla_road",
            lambda pose, world, ground_projection: snapped,
        )

        bridge = FakeAutowareBridge()
        entity = _make_entity(bridge=bridge)
        world = _FakeWorld([_FakeActor(1, str(EGO_ROLE_NAME))])
        _place(entity, world)

        entity.route_to(
            world,
            Lanelet2Pose(lanelet_id=123, s=4.0),
            initial_pose=CarlaWorldPose(x=1.0, y=2.0, z=0.5, yaw=0.0),
        )
        entity.on_scenario_start(world)

        # The y-flip is the visible half of the frame change (the autouse
        # fixture zeroes the projector offsets, so only handedness is left).
        goal = bridge.configured_goal
        assert goal is not None
        assert goal.position.x == pytest.approx(40.0)
        assert goal.position.y == pytest.approx(-50.0)

    def test_an_entity_that_plans_nothing_ignores_a_goal(self) -> None:
        """The base no-op is what makes a routing card safe to draw anywhere."""
        from autoware_carla_scenario.coordinate import Lanelet2Pose
        from autoware_carla_scenario.entity import EgoVehicle

        # Must not raise, and must not need a map: there is nothing to convert.
        EgoVehicle().route_to(object(), Lanelet2Pose(lanelet_id=1, s=0.0))  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# A fresh Autoware per scenario (launcher)
# ---------------------------------------------------------------------------


class _FakeLauncher:
    """Records what the entity asks of it; the stack exits when told to."""

    def __init__(self) -> None:
        self.calls: List[tuple] = []
        self.exit_code: "int | None" = None
        self._episodes = 0

    def prepare(self, log_dir=None) -> None:
        self.calls.append(("prepare",))

    def start(self, *, name: str, bridge_address: str):
        from autoware_carla_scenario.autoware_stack import AutowareEpisode

        self.calls.append(("start", name, bridge_address))
        episode = AutowareEpisode(self._episodes, name, bridge_address)
        self._episodes += 1
        return episode

    def poll(self):
        return self.exit_code

    def stop(self) -> None:
        self.calls.append(("stop",))

    def close(self) -> None:
        self.calls.append(("close",))


def _launched_entity(bridge, launcher, **config_kwargs) -> AutowareEgoEntity:
    config_kwargs.setdefault("boot_tick_period_s", 0.0)
    return AutowareEgoEntity(
        AutowareBridgeConfig(**config_kwargs),
        bridge=bridge,
        initial_pose=_INITIAL,
        goal_pose=_GOAL,
        launcher=launcher,
        episode_name="left_turn",
    )


class TestLaunchedStack:
    def test_the_stack_starts_once_the_mission_is_served(self) -> None:
        bridge = FakeAutowareBridge()
        launcher = _FakeLauncher()
        entity = _launched_entity(bridge, launcher, address="localhost:6000")
        world = _FakeWorld([_FakeActor(42, str(EGO_ROLE_NAME))])
        _place(entity, world)

        entity.on_scenario_start(world)

        assert bridge.calls[0] == "configure"
        assert launcher.calls == [("start", "left_turn", "localhost:6000")]

    def test_the_stack_is_stopped_before_the_bridge_closes(self) -> None:
        order: List[str] = []

        class _Bridge(FakeAutowareBridge):
            def close(self) -> None:
                order.append("bridge.close")

        class _Launcher(_FakeLauncher):
            def stop(self) -> None:
                order.append("launcher.stop")

        entity = _launched_entity(_Bridge(), _Launcher())
        world = _FakeWorld([_FakeActor(42, str(EGO_ROLE_NAME))])
        _place(entity, world)
        entity.on_scenario_start(world)

        entity.on_scenario_end(world)

        assert order == ["launcher.stop", "bridge.close"]

    def test_booting_is_not_counted_against_the_ready_ticks(self) -> None:
        bridge = FakeAutowareBridge(connected=False)
        entity = _launched_entity(bridge, _FakeLauncher(), ready_timeout_ticks=3)
        world = _FakeWorld([_FakeActor(42, str(EGO_ROLE_NAME))])
        _place(entity, world)
        entity.on_scenario_start(world)

        for _ in range(10):
            entity.on_tick(world, 0.0)
        assert not entity.termination_requested
        assert "is_ready" not in bridge.calls

        bridge.connected = True
        _drive_to_ready(entity, world)
        assert entity.is_initialized

    def test_a_stack_that_never_reaches_the_bridge_ends_the_run(self) -> None:
        bridge = FakeAutowareBridge(connected=False)
        entity = _launched_entity(bridge, _FakeLauncher(), boot_timeout_s=60.0)
        world = _FakeWorld([_FakeActor(42, str(EGO_ROLE_NAME))])
        _place(entity, world)
        entity.on_scenario_start(world)

        # An hour later, wall clock, the stack has still not dialled in.
        with mock.patch("time.monotonic", return_value=time.monotonic() + 3600.0):
            entity.on_tick(world, 0.0)

        assert entity.termination_requested
        assert entity.termination_reason is not None
        assert "did not reach the bridge" in entity.termination_reason

    def test_a_stack_that_took_the_mission_but_never_localized_says_so(
        self,
    ) -> None:
        """#2051: past the AD API, short of localizing -- an NDT map that never
        loads, say -- is told apart from a stack that never got anywhere."""
        bridge = FakeAutowareBridge(connected=False, mission_poll_age_s=0.5)
        entity = _launched_entity(bridge, _FakeLauncher(), boot_timeout_s=60.0)
        world = _FakeWorld([_FakeActor(42, str(EGO_ROLE_NAME))])
        _place(entity, world)
        entity.on_scenario_start(world)
        for _ in range(10):
            entity.on_tick(world, 0.0)
        assert not entity.termination_requested
        assert "is_ready" not in bridge.calls

        with mock.patch("time.monotonic", return_value=time.monotonic() + 3600.0):
            entity.on_tick(world, 0.0)

        reason = entity.termination_reason
        assert reason is not None
        assert "took the mission but did not report in" in reason

    def test_a_stack_that_exits_mid_run_ends_it(self) -> None:
        launcher = _FakeLauncher()
        entity = _launched_entity(FakeAutowareBridge(), launcher)
        world = _FakeWorld([_FakeActor(42, str(EGO_ROLE_NAME))])
        _place(entity, world)
        _drive_to_ready(entity, world)
        assert entity.is_initialized

        launcher.exit_code = 137
        entity.on_tick(world, 0.0)

        assert entity.termination_requested
        assert entity.termination_reason == "The Autoware stack exited with code 137"

    def test_a_retry_starts_from_nothing(self) -> None:
        """The queue retries a scenario with the same entity: readiness resets."""
        launcher = _FakeLauncher()
        bridge = FakeAutowareBridge()
        entity = _launched_entity(bridge, launcher)
        world = _FakeWorld([_FakeActor(42, str(EGO_ROLE_NAME))])
        _place(entity, world)
        _drive_to_ready(entity, world)
        launcher.exit_code = 1
        entity.on_tick(world, 0.0)
        assert entity.termination_requested
        entity.on_scenario_end(world)

        launcher.exit_code = None
        bridge.connected = False
        entity.on_scenario_start(world)

        assert not entity.is_initialized
        assert not entity.termination_requested
        assert entity.termination_reason is None
        assert [c[0] for c in launcher.calls].count("start") == 2

    def test_no_launcher_leaves_autoware_alone(self) -> None:
        bridge = FakeAutowareBridge(connected=False)
        entity = _make_entity(bridge=bridge)
        world = _FakeWorld([_FakeActor(42, str(EGO_ROLE_NAME))])
        _place(entity, world)

        _drive_to_ready(entity, world)

        # Without a launcher there is no boot phase to wait out.
        assert entity.is_initialized
        assert entity.launcher is None


# ---------------------------------------------------------------------------
# #2051: a liveness timeout the node's polls would trip is refused
# ---------------------------------------------------------------------------


class TestLivenessAgainstTheNodesParameters:
    @staticmethod
    def _command_launcher(**bridge_parameters):
        from autoware_carla_scenario.autoware_stack import CommandAutowareLauncher

        return CommandAutowareLauncher(
            ["true"], bridge_parameters={"use_sim_time": True, **bridge_parameters}
        )

    def test_a_route_watch_slower_than_the_timeout_is_refused(self) -> None:
        launcher = self._command_launcher(route_watch_period_s=60)
        with pytest.raises(ValueError) as raised:
            _launched_entity(FakeAutowareBridge(), launcher)
        message = str(raised.value)
        assert message.startswith("liveness_timeout_s (30 s) would end a healthy run")
        assert "route_watch_period_s (60 s)" in message
        assert "mission_poll_timeout_s (1 s)" in message  # the node's default
        assert "at least twice their sum, 122 s" in message

    def test_the_margin_takes_one_lost_poll(self) -> None:
        # 2 * (14 + 1) = 30: just enough.
        _launched_entity(
            FakeAutowareBridge(), self._command_launcher(route_watch_period_s=14)
        )
        # 2 * (14 + 2) = 32: a poll that times out and one lost would trip it.
        with pytest.raises(ValueError, match="mission_poll_timeout_s .2 s."):
            _launched_entity(
                FakeAutowareBridge(),
                self._command_launcher(
                    route_watch_period_s=14, mission_poll_timeout_s=2.0
                ),
            )

    def test_the_defaults_are_consistent(self) -> None:
        from autoware_carla_scenario.autoware_stack import (
            CommandAutowareLauncher,
            DockerAutowareConfig,
            DockerAutowareLauncher,
        )

        _launched_entity(FakeAutowareBridge(), CommandAutowareLauncher(["true"]))
        _launched_entity(
            FakeAutowareBridge(),
            DockerAutowareLauncher(
                DockerAutowareConfig(workspace=Path("/nonexistent"), launch=["x"])
            ),
        )

    def test_the_docker_launchers_parameters_are_checked(self) -> None:
        from autoware_carla_scenario.autoware_stack import (
            DockerAutowareConfig,
            DockerAutowareLauncher,
        )

        launcher = DockerAutowareLauncher(
            DockerAutowareConfig(
                workspace=Path("/nonexistent"),
                launch=["x"],
                bridge_parameters={"route_watch_period_s": 20.0},
            )
        )
        with pytest.raises(ValueError, match="route_watch_period_s .20 s."):
            _launched_entity(FakeAutowareBridge(), launcher)
        # A larger timeout takes it.
        _launched_entity(FakeAutowareBridge(), launcher, liveness_timeout_s=42.0)

    @pytest.mark.parametrize(
        ("liveness_timeout_s", "bridge_parameters"),
        [
            (0.0, {"route_watch_period_s": 60}),  # the check is off
            (30.0, {"route_watch_period_s": 0}),  # the node stops polling
            (30.0, {"route_watch_period_s": -1.0}),
        ],
    )
    def test_what_is_not_watched_is_not_checked(
        self, liveness_timeout_s: float, bridge_parameters: dict
    ) -> None:
        _launched_entity(
            FakeAutowareBridge(),
            self._command_launcher(**bridge_parameters),
            liveness_timeout_s=liveness_timeout_s,
        )

    def test_a_launcher_without_parameters_is_not_checked(self) -> None:
        """Its node is started elsewhere, out of the framework's sight."""
        _launched_entity(FakeAutowareBridge(), _FakeLauncher(), liveness_timeout_s=1.0)

    def test_the_handshake_itself_checks(self) -> None:
        from autoware_carla_scenario.entity.bridged_ego import BridgeHandshake

        with pytest.raises(ValueError, match="liveness_timeout_s"):
            BridgeHandshake(
                AutowareBridgeConfig(liveness_timeout_s=3.0),
                FakeAutowareBridge(),
                "bridged",
                launcher=self._command_launcher(),
            )


# ---------------------------------------------------------------------------
# #2049: a ready stack that stops asking for the mission ends the run
# ---------------------------------------------------------------------------


def _ready_entity(bridge: FakeAutowareBridge, **config_kwargs):
    entity = _make_entity(bridge=bridge, **config_kwargs)
    world = _FakeWorld([_FakeActor(42, str(EGO_ROLE_NAME))])
    _place(entity, world)
    _drive_to_ready(entity, world)
    assert entity.is_initialized
    return entity, world


class TestLiveness:
    def test_a_stack_that_goes_quiet_ends_the_run(self) -> None:
        bridge = FakeAutowareBridge()
        entity, world = _ready_entity(bridge, liveness_timeout_s=30.0)

        bridge.mission_poll_age_s = 0.0  # asked after it turned ready
        entity.on_tick(world, 0.0)
        bridge.mission_poll_age_s = 29.0
        entity.on_tick(world, 0.0)
        assert not entity.termination_requested

        bridge.mission_poll_age_s = 31.0
        entity.on_tick(world, 0.0)

        assert entity.termination_requested
        reason = entity.termination_reason
        assert reason is not None
        assert reason.startswith("The Autoware stack stopped answering the bridge")
        assert "31.0 s" in reason and "liveness_timeout_s=30.0" in reason

    def test_a_stack_that_stops_asking_once_ready_is_not_watched(self) -> None:
        """route_watch_period_s <= 0: the node's last poll was before it was ready."""
        bridge = FakeAutowareBridge()
        entity, world = _ready_entity(bridge, liveness_timeout_s=30.0)
        bridge.mission_poll_age_s = 3600.0

        with mock.patch("time.monotonic", return_value=time.monotonic() + 600.0):
            entity.on_tick(world, 0.0)

        assert not entity.termination_requested

    def test_a_liveness_timeout_of_0_turns_it_off(self) -> None:
        bridge = FakeAutowareBridge()
        entity, world = _ready_entity(bridge, liveness_timeout_s=0.0)
        bridge.mission_poll_age_s = 0.0
        entity.on_tick(world, 0.0)
        bridge.mission_poll_age_s = 3600.0
        entity.on_tick(world, 0.0)

        assert not entity.termination_requested

    def test_a_bridge_that_cannot_tell_is_not_watched(self) -> None:
        entity, world = _ready_entity(FakeAutowareBridge())
        for _ in range(100):
            entity.on_tick(world, 0.0)
        assert not entity.termination_requested

    def test_over_the_real_bridge(self) -> None:
        import grpc

        from autoware_carla_scenario.autoware_bridge import GrpcAutowareBridgeServer
        from autoware_carla_scenario.autoware_bridge._proto import (
            autoware_bridge_pb2 as pb2,
            autoware_bridge_pb2_grpc as pb2_grpc,
        )

        config = AutowareBridgeConfig(address="localhost:0", liveness_timeout_s=30.0)
        bridge = GrpcAutowareBridgeServer(config, autostart=False)
        entity = AutowareEgoEntity(
            config, bridge=bridge, initial_pose=_INITIAL, goal_pose=_GOAL
        )
        world = _FakeWorld([_FakeActor(42, str(EGO_ROLE_NAME))])
        _place(entity, world)
        try:
            entity.on_scenario_start(world)
            assert bridge.client_address is not None
            channel = grpc.insecure_channel(bridge.client_address)
            try:
                stub = pb2_grpc.AutowareBridgeStub(channel)
                stub.GetMission(pb2.GetMissionRequest(), timeout=5.0)
                stub.ReportReadiness(
                    pb2.ReportReadinessRequest(ready=True), timeout=5.0
                )
                entity.on_tick(world, 0.0)
                assert entity.is_initialized

                # The poll before readiness does not count: not watched yet.
                with mock.patch("time.monotonic", return_value=time.monotonic() + 60.0):
                    entity.on_tick(world, 0.0)
                assert not entity.termination_requested

                stub.GetMission(pb2.GetMissionRequest(), timeout=5.0)
                entity.on_tick(world, 0.0)
                assert not entity.termination_requested
            finally:
                channel.close()

            with mock.patch("time.monotonic", return_value=time.monotonic() + 31.0):
                entity.on_tick(world, 0.0)

            assert entity.termination_requested
            assert entity.termination_reason is not None
            assert "stopped answering the bridge" in entity.termination_reason
        finally:
            entity.on_scenario_end(world)


_FAKE_AUTOWARE = """
import os, sys, time
import grpc
from autoware_carla_scenario.autoware_bridge._proto import (
    autoware_bridge_pb2 as pb2, autoware_bridge_pb2_grpc as pb2_grpc,
)

stub = pb2_grpc.AutowareBridgeStub(
    grpc.insecure_channel(os.environ["AUTOWARE_BRIDGE_ADDRESS"])
)
while True:
    try:
        mission = stub.GetMission(pb2.GetMissionRequest(), timeout=1.0)
    except grpc.RpcError:
        time.sleep(0.05)
        continue
    if mission.available:
        break
    time.sleep(0.05)
print("goal", mission.goal.position.x, flush=True)
stub.ReportReadiness(pb2.ReportReadinessRequest(ready=True), timeout=5.0)
while True:
    time.sleep(1.0)
"""


def test_scenarios_run_back_to_back_each_with_a_fresh_stack(tmp_path) -> None:
    """Two scenarios in a row, a new stack each, over the real gRPC bridge.

    The stack is a process that does what ``scenario_bridge`` does -- dial the
    bridge, pull the mission, report ready -- and runs until it is stopped,
    which is what a scenario's end has to do to it before the next one starts.
    """
    import sys

    from autoware_carla_scenario.autoware_bridge import GrpcAutowareBridgeServer
    from autoware_carla_scenario.autoware_stack import CommandAutowareLauncher

    launcher = CommandAutowareLauncher(
        [sys.executable, "-c", _FAKE_AUTOWARE], stop_timeout_s=2.0
    )
    launcher.prepare(log_dir=tmp_path)

    for _ in range(2):
        config = AutowareBridgeConfig(
            address="localhost:0", boot_timeout_s=60.0, boot_tick_period_s=0.01
        )
        bridge = GrpcAutowareBridgeServer(config, autostart=False)
        entity = AutowareEgoEntity(
            config,
            bridge=bridge,
            initial_pose=_INITIAL,
            goal_pose=_GOAL,
            launcher=launcher,
            episode_name="left_turn",
        )
        world = _FakeWorld([_FakeActor(42, str(EGO_ROLE_NAME))])
        _place(entity, world)
        try:
            entity.on_scenario_start(world)
            for _ in range(6000):
                entity.on_tick(world, 0.0)
                if entity.is_initialized or entity.termination_requested:
                    break
                if bridge.client_connected:
                    time.sleep(0.01)
            assert entity.is_initialized, entity.termination_reason
            assert launcher.poll() is None
        finally:
            entity.on_scenario_end(world)
        assert launcher.poll() is None  # stopped, and forgotten

    logs = sorted(p.name for p in tmp_path.glob("autoware-*.log"))
    assert logs == ["autoware-000-left_turn.log", "autoware-001-left_turn.log"]
    for log in tmp_path.glob("autoware-*.log"):
        assert "goal 10.0" in log.read_text()


# ---------------------------------------------------------------------------
# Turn indicators
# ---------------------------------------------------------------------------


def test_autoware_s_turn_indicators_light_the_ego() -> None:
    """The interface node drives; the framework lights what Autoware commands."""
    bridge = FakeAutowareBridge()
    ego_actor = _FakeActor(42, str(EGO_ROLE_NAME))
    ego_actor.light_state = int(carla.VehicleLightState.LowBeam)
    world = _FakeWorld([ego_actor])
    entity = _make_entity(bridge=bridge)
    _place(entity, world)
    _drive_to_ready(entity, world)

    bridge.report_turn_indicators(3)  # ENABLE_RIGHT
    entity.on_tick(world, 0.0)
    entity.on_tick(world, 0.0)  # nothing new reported: nothing set
    bridge.report_turn_indicators(9)  # no such command: ignored
    entity.on_tick(world, 0.0)
    bridge.report_turn_indicators(1)  # DISABLE
    entity.on_tick(world, 0.0)

    low_beam = int(carla.VehicleLightState.LowBeam)
    assert ego_actor.lights_set == [
        low_beam | int(carla.VehicleLightState.RightBlinker),
        low_beam,
    ]


def test_a_repeated_command_leaves_what_a_scenario_set() -> None:
    """The node resends DISABLE every second; the scenario's hazard lights stay (#2862)."""
    bridge = FakeAutowareBridge()
    ego_actor = _FakeActor(42, str(EGO_ROLE_NAME))
    world = _FakeWorld([ego_actor])
    entity = _make_entity(bridge=bridge)
    _place(entity, world)
    _drive_to_ready(entity, world)

    bridge.report_turn_indicators(1)  # DISABLE: already off, nothing to set
    entity.on_tick(world, 0.0)
    hazard = int(carla.VehicleLightState.LeftBlinker) | int(
        carla.VehicleLightState.RightBlinker
    )
    ego_actor.set_light_state(hazard)  # a TurnIndicatorAction
    bridge.report_turn_indicators(1)  # the resend: no change, not applied
    entity.on_tick(world, 0.0)

    assert ego_actor.lights_set == [hazard]
    assert ego_actor.light_state == hazard


def test_a_scenario_started_over_applies_the_command_in_force() -> None:
    """The command the last attempt applied is applied again in the next (#2862)."""
    bridge = FakeAutowareBridge()
    ego_actor = _FakeActor(42, str(EGO_ROLE_NAME))
    world = _FakeWorld([ego_actor])
    entity = _make_entity(bridge=bridge)
    _place(entity, world)
    _drive_to_ready(entity, world)
    bridge.report_turn_indicators(2)  # ENABLE_LEFT
    entity.on_tick(world, 0.0)
    entity.on_scenario_end(world)

    ego_actor.set_light_state(0)  # the next attempt starts with them off
    _drive_to_ready(entity, world)
    bridge.report_turn_indicators(2)  # the node's resend of the command in force
    entity.on_tick(world, 0.0)

    left = int(carla.VehicleLightState.LeftBlinker)
    assert ego_actor.lights_set == [left, 0, left]


def test_a_command_is_kept_until_there_is_an_ego_to_show_it() -> None:
    bridge = FakeAutowareBridge()
    entity = _make_entity(bridge=bridge)
    bridge.report_turn_indicators(2)
    entity.on_tick(_FakeWorld([]), 0.0)  # no ego yet
    assert bridge.turn_indicators == 2  # not taken


# ---------------------------------------------------------------------------
# Re-routing part-way through the run (#873)
# ---------------------------------------------------------------------------


class TestReRouting:
    """A route set once the stack has its mission reaches the stack."""

    _OFFSET = -1.5

    @staticmethod
    def _snap_in_place(monkeypatch: pytest.MonkeyPatch) -> None:
        """Snap a Lanelet2 pose to a CARLA pose named after it, no map needed."""
        from autoware_carla_scenario.coordinate import CarlaWorldPose

        def _snap(pose, world, ground_projection):
            return CarlaWorldPose(
                x=float(pose.lanelet_id), y=-float(pose.s), z=0.0, yaw=0.0
            )

        monkeypatch.setattr(
            "autoware_carla_scenario.coordinate.snap_to_carla_road", _snap
        )

    def _started(self, bridge) -> tuple[AutowareEgoEntity, _FakeWorld]:
        world = _FakeWorld([_FakeActor(42, str(EGO_ROLE_NAME))])
        entity = _make_entity(bridge=bridge, base_link_offset_m=self._OFFSET)
        _place(entity, world)
        _drive_to_ready(entity, world)
        assert entity.is_initialized
        return entity, world

    def test_a_mid_run_route_to_reaches_the_bridge_as_a_new_mission_version(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import grpc

        from autoware_carla_scenario.autoware_bridge import GrpcAutowareBridgeServer
        from autoware_carla_scenario.autoware_bridge._proto import (
            autoware_bridge_pb2 as pb2,
            autoware_bridge_pb2_grpc as pb2_grpc,
        )
        from autoware_carla_scenario.coordinate import Lanelet2Pose

        self._snap_in_place(monkeypatch)
        bridge = GrpcAutowareBridgeServer(
            AutowareBridgeConfig(address="localhost:0"), autostart=False
        )
        # The server is not ready until a client reports it; stand in for that.
        monkeypatch.setattr(bridge, "is_ready", lambda: True)
        entity, world = self._started(bridge)
        channel = grpc.insecure_channel(f"localhost:{bridge.port}")
        try:
            stub = pb2_grpc.AutowareBridgeStub(channel)
            first = stub.GetMission(pb2.GetMissionRequest(), timeout=5.0)

            entity.route_to(
                world,  # type: ignore[arg-type]
                Lanelet2Pose(lanelet_id=40, s=2.0),
                waypoints=[Lanelet2Pose(lanelet_id=30, s=1.0)],
            )
            second = stub.GetMission(pb2.GetMissionRequest(), timeout=5.0)
        finally:
            channel.close()
            entity.on_scenario_end(world)

        assert second.mission_version > first.mission_version > 0
        # The y-flip of the fixture, then base_link: _OFFSET along +X (yaw 0).
        assert (second.goal.position.x, second.goal.position.y) == pytest.approx(
            (40.0 + self._OFFSET, 2.0)
        )
        assert [(p.position.x, p.position.y) for p in second.waypoints] == [
            pytest.approx((30.0 + self._OFFSET, 1.0))
        ]
        # Localization is already running: the initial pose is the one handed over.
        assert second.initial_pose == first.initial_pose

    def test_the_stack_is_re_routed_not_configured_again(self) -> None:
        bridge = FakeAutowareBridge()
        entity, _ = self._started(bridge)
        new_goal = BridgePose.from_yaw(x=50.0, y=5.0, z=0.0, yaw=0.0)
        via = BridgePose.from_yaw(x=30.0, y=5.0, z=0.0, yaw=0.0)

        entity.set_mission(None, new_goal, [via])

        assert bridge.calls.count("configure") == 1
        assert bridge.calls.count("reroute") == 1
        assert bridge.mission_version == 2
        _assert_pose_close(bridge.configured_goal, new_goal.moved_forward(self._OFFSET))
        assert len(bridge.configured_waypoints) == 1
        _assert_pose_close(
            bridge.configured_waypoints[0], via.moved_forward(self._OFFSET)
        )
        _assert_pose_close(
            bridge.configured_initial_pose, _INITIAL.moved_forward(self._OFFSET)
        )
        assert entity.is_initialized  # still driving: nothing to wait for again

    def test_a_bridge_that_cannot_re_route_says_so(self) -> None:
        from autoware_carla_scenario.autoware_bridge import AutowareBridge

        class _OldBridge(FakeAutowareBridge):
            # Written before re-routing existed: the interface's default.
            reroute = AutowareBridge.reroute

        entity, _ = self._started(_OldBridge())

        with pytest.raises(NotImplementedError, match="_OldBridge cannot re-route"):
            entity.set_mission(None, _GOAL)

    def test_a_retry_hands_over_the_mission_from_before_the_re_route(self) -> None:
        """#2275: the queue retries with the same entity; a mid-run re-route
        was the attempt before's, not the retry's starting mission."""
        bridge = FakeAutowareBridge()
        entity, world = self._started(bridge)
        rerouted = BridgePose.from_yaw(x=99.0, y=0.0, z=0.0, yaw=0.0)
        entity.set_mission(None, rerouted, [rerouted])
        _assert_pose_close(bridge.configured_goal, rerouted.moved_forward(self._OFFSET))
        entity.on_scenario_end(world)

        entity.on_scenario_start(world)

        assert bridge.calls.count("configure") == 2
        _assert_pose_close(bridge.configured_goal, _GOAL.moved_forward(self._OFFSET))
        assert not bridge.configured_waypoints

    def test_a_mission_set_after_the_run_ended_is_the_next_runs(self) -> None:
        bridge = FakeAutowareBridge()
        entity, world = self._started(bridge)
        entity.on_scenario_end(world)

        entity.set_mission(None, _GOAL)

        assert "reroute" not in bridge.calls


def test_the_stack_s_localization_is_published_in_carla_s_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The map-frame estimate the stack reports is published every tick in
    CARLA's frame, with the base_link offset, for the metric frames."""
    from types import SimpleNamespace

    from autoware_carla_scenario.ego_localization import ego_localization

    monkeypatch.setattr(
        "autoware_carla_scenario.entity.bridged_ego.MapManager.get_instance",
        lambda: SimpleNamespace(mgrs_offset=(100.0, 200.0), z_offset=5.0),
    )
    bridge = FakeAutowareBridge()
    entity, world = _ready_entity(bridge, base_link_offset_m=-1.4)
    entity.on_tick(world, 0.0)
    assert ego_localization() is None  # nothing reported yet

    # Map (110, 197), heading +30 deg (to the left, right-handed).
    bridge.report_localization(
        12.5, BridgePose.from_yaw(x=110.0, y=197.0, z=6.0, yaw=math.radians(30.0))
    )
    entity.on_tick(world, 0.05)
    estimate = ego_localization()
    assert estimate is not None
    assert estimate.stamp_s == 12.5
    assert (estimate.x, estimate.y, estimate.z) == pytest.approx((10.0, 3.0, 1.0))
    assert estimate.yaw == pytest.approx(-30.0)  # CARLA's is left-handed
    assert estimate.base_link_offset_m == pytest.approx(-1.4)

    entity.on_scenario_end(world)
    assert ego_localization() is None
