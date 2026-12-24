"""The pedestrian adversities: crossing on red and stopping mid-crossing (#399).

On the synthetic crossroads of :mod:`._route_maps`: the crosswalk across the W
leg runs north from (-15, -7) to (-15, 7), 14 m, over the W road's lanes.
Here it carries a traffic light, :data:`CROSSWALK_LIGHT`.
"""

from __future__ import annotations

import logging
import math
import random
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import lanelet2.core
import pytest
from lanelet2.core import AttributeMap, LineString3d, Point3d

from autoware_carla_scenario.adversity import (
    AdversityKind,
    AdversityLocation,
    AgentFootprint,
    CommandKind,
    adversity_command,
)
from autoware_carla_scenario.adversity import snapshot
from autoware_carla_scenario.adversity.observation import (
    AgentSnapshot,
    Scene,
    SignalState,
)
from autoware_carla_scenario.adversity.triggers import (
    TriggerThresholds,
    running_red_light,
    stop_crossing,
)
from autoware_carla_scenario.coordinate.map_manager import MapManager
from autoware_carla_scenario.route.geometry import MapFeatures

from . import _route_maps as rm

PERSON = AgentFootprint(0.5, 0.5, is_vehicle=False)
CAR = AgentFootprint(5.0, 2.0)
CROSSWALK_LIGHT = 961
RED = {CROSSWALK_LIGHT: SignalState.RED}


def _lit_crossroads() -> Any:
    """The crossroads, its W crosswalk carrying :data:`CROSSWALK_LIGHT`."""
    lanelet_map = rm.crossroads()
    light = LineString3d(
        9_000_001,
        [Point3d(9_000_002, -17.0, -8.0, 3.0), Point3d(9_000_003, -17.0, -7.5, 3.0)],
        AttributeMap({"type": "traffic_light"}),
    )
    signal = lanelet2.core.TrafficLight(
        CROSSWALK_LIGHT,
        AttributeMap({"type": "regulatory_element", "subtype": "traffic_light"}),
        [light],
    )
    lanelet_map.laneletLayer[rm.CROSSWALK_W].addRegulatoryElement(signal)
    return lanelet_map


@pytest.fixture(scope="module")
def features() -> MapFeatures:
    lanelet_map = _lit_crossroads()
    return MapFeatures(lanelet_map, rm.routing_graph(lanelet_map))


def _person(x: float, y: float, yaw: float = 0.0, speed: float = 0.0) -> AgentSnapshot:
    return AgentSnapshot("p", x, y, yaw, speed, 0.0, PERSON)


def _scene(
    features: MapFeatures,
    *agents: AgentSnapshot,
    signals: dict[int, SignalState] | None = None,
) -> Scene:
    return Scene(features, list(agents), signals or {})


# -- the observation --------------------------------------------------------------


def test_a_pedestrian_sees_the_crosswalk_near_it(features: MapFeatures) -> None:
    seen = _scene(features, _person(-15.0, -9.0)).pedestrian("p")
    near = seen.nearest_crosswalk
    assert seen.crosswalk is None
    assert near is not None and int(near.lanelet.id) == rm.CROSSWALK_W
    assert near.distance == pytest.approx(2.0)
    on = _scene(features, _person(-15.0, 0.0)).pedestrian("p")
    assert on.crosswalk is not None and int(on.crosswalk.id) == rm.CROSSWALK_W
    assert on.nearest_crosswalk is not None and on.nearest_crosswalk.distance == 0.0


# -- RUNNING_RED_LIGHT ------------------------------------------------------------


def test_a_waiting_pedestrian_crosses_on_red(features: MapFeatures) -> None:
    seen = _scene(features, _person(-15.0, -9.0), signals=RED).pedestrian("p")
    assert seen.nearest_crosswalk is not None
    assert seen.nearest_crosswalk.signal is SignalState.RED
    command = running_red_light(seen, features)
    assert command is not None and command.kind is CommandKind.TRAJECTORY
    # From the end it waits at to the far end: north, 14 m at 2.8 m/s.
    assert command.duration == pytest.approx(5.0)
    end = command.path[-1]
    assert (end.x, end.y) == pytest.approx((-15.0, 5.0))
    assert end.yaw == pytest.approx(math.pi / 2) and end.speed == 2.8


def test_from_the_other_end_it_crosses_the_other_way(features: MapFeatures) -> None:
    seen = _scene(features, _person(-15.0, 9.0), signals=RED).pedestrian("p")
    command = running_red_light(seen, features)
    assert command is not None
    assert command.path[-1].yaw == pytest.approx(-math.pi / 2)


@pytest.mark.parametrize(
    ("person", "signals"),
    [
        (_person(-15.0, -9.0), {CROSSWALK_LIGHT: SignalState.GREEN}),
        (_person(-15.0, -9.0), {}),  # its light unknown
        (_person(-15.0, -9.0, speed=1.0), RED),  # walking, not waiting
        (_person(-15.0, -11.0), RED),  # 4 m off the crosswalk
    ],
)
def test_no_crossing_on_red(
    features: MapFeatures, person: AgentSnapshot, signals: dict[int, SignalState]
) -> None:
    seen = _scene(features, person, signals=signals).pedestrian("p")
    assert running_red_light(seen, features) is None


def test_a_crosswalk_without_a_light_has_no_red_to_run(features: MapFeatures) -> None:
    # The E leg's crosswalk (x = 15) carries no light.
    seen = _scene(features, _person(15.0, -9.0), signals=RED).pedestrian("p")
    assert running_red_light(seen, features) is None


# -- STOP_CROSSING ----------------------------------------------------------------


def test_a_pedestrian_stops_on_the_crosswalk_then_hurries_across(
    features: MapFeatures,
) -> None:
    seen = _scene(features, _person(-15.0, -5.0, math.pi / 2, 1.0)).pedestrian("p")
    command = stop_crossing(seen, features, random.Random(3))
    assert command is not None and command.kind is CommandKind.TRAJECTORY
    wait = max(random.Random(3).gauss(2.0, 0.5), 0.0)
    path = command.path
    standing = [p for p in path if p.t <= wait + 1e-9]
    assert all(p.speed == 0.0 and (p.x, p.y) == (-15.0, -5.0) for p in standing)
    assert command.duration == pytest.approx(wait + 14.0 / 2.8)
    end = path[-1]
    assert (end.x, end.y) == pytest.approx((-15.0, 9.0)) and end.speed == 2.8
    assert [p.t for p in path] == sorted({p.t for p in path})  # no time twice


def test_no_stop_crossing_off_a_crosswalk(features: MapFeatures) -> None:
    seen = _scene(features, _person(-40.0, -12.0)).pedestrian("p")
    assert stop_crossing(seen, features, random.Random(0)) is None


def test_the_wait_is_never_negative(features: MapFeatures) -> None:
    seen = _scene(features, _person(-15.0, 0.0)).pedestrian("p")
    never = TriggerThresholds(stop_crossing_wait=(-5.0, 0.0))
    command = stop_crossing(seen, features, random.Random(0), never)
    assert command is not None and command.path[0].speed == 2.8


# -- who carries them out ---------------------------------------------------------


@pytest.mark.parametrize(
    ("kind", "x", "y"),
    [
        (AdversityKind.JAYWALKING, -40.0, -12.0),
        (AdversityKind.RUNNING_RED_LIGHT, -15.0, -9.0),
        (AdversityKind.STOP_CROSSING, -15.0, -1.75),
    ],
)
def test_a_vehicle_carries_out_no_pedestrian_adversity(
    features: MapFeatures, kind: AdversityKind, x: float, y: float
) -> None:
    # Where a pedestrian standing still would carry it out, a car does not.
    walker = AgentSnapshot("p", x, y, 0.0, 0.0, 0.0, PERSON)
    car = AgentSnapshot("car", x, y, 0.0, 0.0, 0.0, CAR)
    for agent, fires in ((walker, True), (car, False)):
        scene = _scene(features, agent, signals=RED)
        command = adversity_command(
            kind, scene, agent.name, AdversityLocation.ANY, random.Random(0)
        )
        assert (command is not None) is fires


def test_a_scene_looks_around_a_pedestrian_once(features: MapFeatures) -> None:
    scene = _scene(features, _person(-15.0, -9.0))
    assert scene.pedestrian("p") is scene.pedestrian("p")


def test_the_dispatcher_asks_the_pedestrian_triggers(features: MapFeatures) -> None:
    scene = _scene(features, _person(-15.0, -9.0), signals=RED)
    command = adversity_command(
        AdversityKind.RUNNING_RED_LIGHT,
        scene,
        "p",
        AdversityLocation.ANY,
        random.Random(0),
    )
    assert command == running_red_light(scene.pedestrian("p"), features)


# -- RUNNING_RED_LIGHT on what a world reports (#923) -----------------------------


@pytest.fixture
def plain_map() -> Iterator[None]:
    saved = MapManager._instance
    MapManager.reset()
    manager = MapManager.get_instance()
    manager._mgrs_offset = (0.0, 0.0)
    manager._z_offset = 0.0
    yield
    MapManager._instance = saved


class _AiWalked:
    """A walker at map (*x*, *y*), by default (-15, -9) at the red crosswalk, moved east as
    :meth:`tick` says while CARLA reports its velocity 0, as a walker on
    ``controller.ai.walker`` does; its world on a 0.1 s tick, one frame a
    tick.  With *car*, a car beside it that CARLA reports at 5 m/s."""

    def __init__(self, car: bool = False, x: float = -15.0, y: float = -9.0) -> None:
        self.elapsed = 0.0
        self.frame = 0
        self.x = x
        self.y = y
        self.walker = self._actor(11, "walker.pedestrian.0001", "p", 0.0)
        self.car = self._actor(12, "vehicle.audi.tt", "car", 5.0) if car else None
        self.world = SimpleNamespace(
            get_snapshot=lambda: SimpleNamespace(
                frame=self.frame,
                timestamp=SimpleNamespace(elapsed_seconds=self.elapsed),
            ),
            get_actors=lambda: SimpleNamespace(filter=self._filter),
        )

    def _actor(self, actor_id: int, type_id: str, role: str, vx: float) -> Any:
        walker = type_id.startswith("walker.")

        def transform() -> SimpleNamespace:
            # CARLA's y is the map's flipped.
            x = self.x if walker else -40.0
            return SimpleNamespace(
                location=SimpleNamespace(x=x, y=-self.y if walker else 1.75, z=0.9),
                rotation=SimpleNamespace(yaw=0.0, pitch=0.0, roll=0.0),
                get_forward_vector=lambda: SimpleNamespace(x=1.0, y=0.0, z=0.0),
            )

        size = (0.25, 0.25, 0.9) if walker else (2.5, 1.0, 0.75)
        return SimpleNamespace(
            id=actor_id,
            type_id=type_id,
            attributes={"role_name": role},
            bounding_box=SimpleNamespace(
                extent=SimpleNamespace(x=size[0], y=size[1], z=size[2]),
                location=SimpleNamespace(x=0.0, y=0.0, z=0.0),
            ),
            get_transform=transform,
            get_location=lambda: transform().location,
            get_velocity=lambda: SimpleNamespace(x=vx, y=0.0, z=0.0),
            get_acceleration=lambda: SimpleNamespace(x=0.0, y=0.0, z=0.0),
            get_speed_limit=lambda: 40.0,
        )

    def _filter(self, pattern: str) -> list[Any]:
        if pattern == "walker.*":
            return [self.walker]
        if pattern == "vehicle.*" and self.car is not None:
            return [self.car]
        return []

    def tick(self, step_m: float, ticks: int = 1) -> None:
        """*ticks* ticks of the world, the walker moved *step_m* each; no
        scene built."""
        for _ in range(ticks):
            self.elapsed += 0.1
            self.frame += 1
            self.x += step_m

    def agents(self) -> dict[str, AgentSnapshot]:
        """The scene's agents now, by name."""
        return {agent.name: agent for agent in snapshot.snapshot_world(self.world)}


def _ai_walked(step_m: float) -> list[AgentSnapshot]:
    """:class:`_AiWalked` moved *step_m* each tick; its snapshot on the
    third tick, a scene built every tick."""
    walked = _AiWalked()
    agents = snapshot.snapshot_world(walked.world)
    for _ in range(2):
        walked.tick(step_m)
        agents = snapshot.snapshot_world(walked.world)
    return agents


@pytest.mark.usefixtures("plain_map")
def test_an_ai_walked_pedestrian_at_a_red_crosswalk_is_not_waiting(
    features: MapFeatures,
) -> None:
    agents = _ai_walked(0.14)  # 1.4 m/s
    assert agents[0].speed == pytest.approx(1.4)
    seen = Scene(features, agents, RED).pedestrian("p")
    assert seen.nearest_crosswalk is not None
    assert running_red_light(seen, features) is None


@pytest.mark.usefixtures("plain_map")
def test_a_pedestrian_standing_at_a_red_crosswalk_crosses(
    features: MapFeatures,
) -> None:
    agents = _ai_walked(0.0)
    assert agents[0].speed == 0.0
    seen = Scene(features, agents, RED).pedestrian("p")
    command = running_red_light(seen, features)
    assert command is not None and command.kind is CommandKind.TRAJECTORY


# -- a walker's speed not known yet (#4128) ---------------------------------------


def _runs_red(features: MapFeatures, agents: dict[str, AgentSnapshot]) -> bool:
    """Whether walker ``p`` of *agents* crosses on red now, as NADE and an
    adversarial action's condition ask."""
    scene = Scene(features, list(agents.values()), RED)
    command = adversity_command(
        AdversityKind.RUNNING_RED_LIGHT,
        scene,
        "p",
        AdversityLocation.ANY,
        random.Random(0),
    )
    return command is not None


@pytest.mark.usefixtures("plain_map")
def test_a_walker_read_first_while_it_walks_is_not_taken_as_waiting(
    features: MapFeatures,
) -> None:
    # The issue's repro A: the first scene is built while it walks.
    walked = _AiWalked()
    walked.tick(0.14, ticks=10)  # 1.4 m/s, no scene built yet
    agents = walked.agents()
    assert not _runs_red(features, agents)
    assert agents["p"].speed_known is False and agents["p"].speed == 0.0
    # Measured from the next tick: walking, so still no crossing on red.
    walked.tick(0.14)
    agents = walked.agents()
    assert agents["p"].speed_known and agents["p"].speed == pytest.approx(1.4)
    assert not _runs_red(features, agents)


@pytest.mark.usefixtures("plain_map")
def test_a_walker_read_after_a_gap_is_measured_afresh(features: MapFeatures) -> None:
    # The issue's repro B: 5.5 s with no scene built (NADE's cooldown), the
    # walker standing 5.0 s, then walking 0.5 s at 1.4 m/s -- 0.127 m/s on
    # average over the gap, which reads as waiting.
    walked = _AiWalked()
    walked.agents()
    walked.tick(0.0)
    assert walked.agents()["p"].speed == 0.0  # measured standing
    walked.tick(0.0, ticks=50)
    walked.tick(0.14, ticks=5)
    agents = walked.agents()
    assert not _runs_red(features, agents)
    assert agents["p"].speed_known is False
    walked.tick(0.14)
    agents = walked.agents()
    assert agents["p"].speed_known and agents["p"].speed == pytest.approx(1.4)
    assert not _runs_red(features, agents)


@pytest.mark.usefixtures("plain_map")
def test_a_walker_that_stopped_during_a_gap_waits_from_the_tick_after(
    features: MapFeatures,
) -> None:
    walked = _AiWalked()
    walked.agents()
    walked.tick(0.14)
    assert walked.agents()["p"].speed == pytest.approx(1.4)
    walked.tick(0.14, ticks=5)
    walked.tick(0.0, ticks=50)  # stopped at the crosswalk, no scene built
    assert not _runs_red(features, walked.agents())  # not known yet
    walked.tick(0.0)
    agents = walked.agents()
    assert agents["p"].speed_known and agents["p"].speed == 0.0
    assert _runs_red(features, agents)


@pytest.mark.usefixtures("plain_map")
def test_a_fresh_one_tick_measurement_is_unchanged() -> None:
    # A scene every tick reads what WalkerVelocities measures, to the bit.
    from autoware_carla_scenario.kinematics.walker_motion import WalkerVelocities

    walked = _AiWalked(car=True)
    reference = WalkerVelocities()

    def expected() -> float:
        location = walked.walker.get_transform().location
        velocity = reference.walker(walked.walker, walked.elapsed, location)
        return math.hypot(velocity.x, velocity.y)

    walked.agents()
    expected()
    read: list[AgentSnapshot] = []
    for step in (0.14, 0.07, 0.0, 0.21):
        walked.tick(step)
        agents = walked.agents()
        assert agents["p"].speed == expected()
        # A vehicle reads what CARLA reports.
        assert agents["car"].speed == 5.0
        read += [agents["p"], agents["car"]]
    walked.tick(0.14, ticks=30)
    car = walked.agents()["car"]
    assert car.speed == 5.0  # after a gap too
    assert all(agent.speed_known for agent in [*read, car])


@pytest.mark.parametrize(
    ("kind", "x", "y"),
    [
        (AdversityKind.JAYWALKING, -40.0, -12.0),
        (AdversityKind.RUNNING_RED_LIGHT, -15.0, -9.0),
    ],
)
def test_the_triggers_reading_its_speed_skip_a_walker_not_known_yet(
    features: MapFeatures, kind: AdversityKind, x: float, y: float
) -> None:
    for known in (True, False):
        walker = AgentSnapshot("p", x, y, 0.0, 0.0, 0.0, PERSON, speed_known=known)
        scene = _scene(features, walker, signals=RED)
        command = adversity_command(
            kind, scene, "p", AdversityLocation.ANY, random.Random(0)
        )
        assert (command is not None) is known


def test_stop_crossing_reads_no_speed(features: MapFeatures) -> None:
    walker = AgentSnapshot("p", -15.0, -1.75, 0.0, 0.0, 0.0, PERSON, speed_known=False)
    scene = _scene(features, walker)
    command = adversity_command(
        AdversityKind.STOP_CROSSING,
        scene,
        "p",
        AdversityLocation.ANY,
        random.Random(0),
    )
    assert command is not None


# -- an adversarial action given its own condition (#4128) ------------------------


class _Driven:
    """Stands in for AdversarialExecution: records its path, done on its
    third tick."""

    made: list["_Driven"] = []

    def __init__(self, entity_name: str, path: list[Any], *args: Any) -> None:
        self.path = path
        self.ticks: list[float] = []
        _Driven.made.append(self)

    @property
    def done(self) -> bool:
        return len(self.ticks) >= 3

    def tick(self, world: Any, elapsed: float) -> None:
        self.ticks.append(elapsed)

    def close(self) -> None:
        pass

    def hand_back(self, world: Any) -> None:
        pass


@pytest.fixture
def red_world(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The lit crossroads loaded, its crosswalk's light red, and the path
    driven by :class:`_Driven`."""
    import typesafe_carla.carla as carla

    from autoware_carla_scenario.actions import _adversarial_execution as executions

    saved = MapManager._instance
    MapManager.reset()
    manager = MapManager.get_instance()
    lanelet_map = _lit_crossroads()
    manager._lanelet_map = lanelet_map
    manager._routing_graph = rm.routing_graph(lanelet_map)
    manager._mgrs_offset = (0.0, 0.0)
    manager._z_offset = 0.0
    light = SimpleNamespace(get_state=lambda: carla.TrafficLightState.Red)
    monkeypatch.setattr(
        snapshot,
        "find_traffic_lights_for_lanelet2_id",
        lambda world, i: [light] if i == CROSSWALK_LIGHT else [],
    )
    monkeypatch.setattr(executions, "AdversarialExecution", _Driven)
    _Driven.made.clear()
    yield
    MapManager._instance = saved


def _conditioned(
    kind: AdversityKind,
    once: bool,
    walked: _AiWalked,
    step_m: float,
    ticks: int = 12,
    before: Any = None,
    after: Any = None,
) -> list[_Driven]:
    """The runs of *kind*'s action on walker ``p`` fired by an
    ``ElapsedTimeCondition(0.3)``, over *ticks* ticks of *walked* moving it
    *step_m* each; *before* and *after* other actions ticked before and
    after it each tick."""
    from autoware_carla_scenario.actions.adversarial import (
        JaywalkAction,
        PedestrianRunRedLightAction,
    )
    from autoware_carla_scenario.conditions import ElapsedTimeCondition

    condition = ElapsedTimeCondition(0.3, label="at_0.3")
    label = f"{kind.value}_{once}"
    action: Any
    if kind is AdversityKind.JAYWALKING:
        action = JaywalkAction(
            "p", AdversityLocation.ANY, condition, label=label, once=once, seed=3
        )
    else:
        action = PedestrianRunRedLightAction(
            "p", AdversityLocation.ANY, condition, label=label, once=once
        )
    try:
        for _ in range(ticks):
            walked.tick(step_m)
            for each in (before, action, after):
                if each is not None:
                    each.tick(walked.world, walked.elapsed)
    finally:
        action.close()
        for other in (before, after):
            if other is not None:
                other.close()
    return list(_Driven.made)


@pytest.mark.usefixtures("red_world")
@pytest.mark.parametrize("once", [True, False])
def test_a_conditioned_action_crosses_a_waiting_walker_on_red(once: bool) -> None:
    # Its scene is built only on the tick its condition fires, so the walker
    # is read first there: asked again a tick later, it is measured standing.
    runs = _conditioned(AdversityKind.RUNNING_RED_LIGHT, once, _AiWalked(), 0.0)
    assert runs
    assert runs[0].ticks[0] == pytest.approx(0.4)  # one tick after the condition
    assert runs[0].path[-1].speed == 2.8
    if once:
        assert len(runs) == 1


@pytest.mark.usefixtures("red_world")
@pytest.mark.parametrize("once", [True, False])
def test_a_conditioned_action_does_not_cross_a_walker_walking_by(once: bool) -> None:
    # Walked by its AI controller at 1.4 m/s, CARLA reporting 0: no waiting.
    assert _conditioned(AdversityKind.RUNNING_RED_LIGHT, once, _AiWalked(), 0.14) == []


@pytest.mark.usefixtures("red_world")
@pytest.mark.parametrize("once", [True, False])
def test_a_conditioned_jaywalker_walks_at_its_measured_speed(once: bool) -> None:
    standing = _conditioned(
        AdversityKind.JAYWALKING, once, _AiWalked(x=-40.0, y=-12.0), 0.0
    )
    assert standing
    _Driven.made.clear()
    walking = _conditioned(
        AdversityKind.JAYWALKING, once, _AiWalked(x=-40.0, y=-12.0), 0.2
    )
    assert walking
    # The same draw on its base speed: 1.4 m/s standing, 2.0 m/s measured.
    ratio = walking[0].path[-1].speed / standing[0].path[-1].speed
    assert ratio == pytest.approx(2.0 / 1.4)


def _mover(at: float) -> Any:
    """An action that commands walker ``p``'s movement for the tick it fires
    on, at *at*."""
    from autoware_carla_scenario.actions.base import BaseAction
    from autoware_carla_scenario.conditions import ElapsedTimeCondition
    from autoware_carla_scenario.control_domain import ControlDomain, movement_of

    class _Mover(BaseAction):
        fired: list[float] = []

        def _control_claims(self) -> list[tuple[str, ControlDomain]]:
            return movement_of("p")

        def execute(self, world: Any) -> None:
            self.fired.append(1.0)

    return _Mover(label="mover", condition=ElapsedTimeCondition(at, label="m"))


@pytest.mark.usefixtures("red_world")
@pytest.mark.parametrize("order", ["before", "after"])
def test_a_trigger_failing_whatever_the_speed_holds_the_walker_its_tick_alone(
    order: str, caplog: pytest.LogCaptureFixture
) -> None:
    # No crosswalk near: RUNNING_RED_LIGHT fails whatever the walker's speed,
    # so the run ends on the condition's tick, as on master, and another
    # action may move the walker on the next one.
    mover = _mover(0.4)
    with caplog.at_level(logging.WARNING):
        runs = _conditioned(
            AdversityKind.RUNNING_RED_LIGHT,
            True,
            _AiWalked(x=-40.0, y=-12.0),
            0.0,
            ticks=6,
            **{order: mover},
        )
    assert runs == [] and mover.fired
    assert "cannot running red light now; nothing done" in caplog.text


@pytest.mark.usefixtures("red_world")
@pytest.mark.parametrize("order", ["before", "after"])
def test_a_run_asking_again_holds_the_walker_the_condition_s_tick_alone(
    order: str, caplog: pytest.LogCaptureFixture
) -> None:
    # Walking up to the red crosswalk, read cold on the condition's tick: the
    # run asks again on the next tick, holding the walker for the condition's
    # tick alone, so another action may move it on the next one.
    mover = _mover(0.4)
    with caplog.at_level(logging.WARNING):
        runs = _conditioned(
            AdversityKind.RUNNING_RED_LIGHT,
            True,
            _AiWalked(),
            0.14,
            ticks=6,
            **{order: mover},
        )
    assert runs == [] and mover.fired
    assert "cannot running red light now; nothing done" in caplog.text


@pytest.mark.usefixtures("red_world")
def test_a_walker_taken_meanwhile_is_left_alone(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Waiting at the red crosswalk, but another action moves it on the tick
    # the run asks again: that run does nothing.
    mover = _mover(0.4)
    with caplog.at_level(logging.WARNING):
        runs = _conditioned(
            AdversityKind.RUNNING_RED_LIGHT,
            True,
            _AiWalked(),
            0.0,
            ticks=6,
            before=mover,
        )
    assert runs == [] and mover.fired
    assert "(its movement taken by another action); nothing done" in caplog.text


@pytest.mark.usefixtures("red_world")
def test_a_repeating_action_s_later_runs_fire_on_time() -> None:
    # Each run ends reading the scene, so the next, a tick later, is measured:
    # only the first waits a tick (master: 0.3, 0.6, 0.9).
    runs = _conditioned(AdversityKind.RUNNING_RED_LIGHT, False, _AiWalked(), 0.0)
    starts = [run.ticks[0] for run in runs[:3]]
    assert starts == pytest.approx([0.4, 0.7, 1.0])


@pytest.mark.usefixtures("red_world")
def test_a_run_closed_while_asking_again_warns_it_did_nothing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # The scenario ends on the condition's tick: nothing was done.
    with caplog.at_level(logging.WARNING):
        runs = _conditioned(
            AdversityKind.RUNNING_RED_LIGHT, True, _AiWalked(), 0.0, ticks=3
        )
    assert runs == []
    assert "cannot running red light now" in caplog.text
