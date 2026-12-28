"""A walker's speed, from where it stands, wherever it is read (#900).

CARLA's walker controller places its walker, so ``get_velocity()`` reads 0
for one walking on it.  Each walker below does that: it reads 0 and moves
0.07 m every 0.05 s, 1.4 m/s.  Every vehicle keeps what CARLA reports.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any, Iterator, Optional

import pytest

from autoware_carla_scenario.conditions.comparison import ComparisonRule
from autoware_carla_scenario.conditions.composition import speed as speed_module
from autoware_carla_scenario.conditions.composition.relative_speed import (
    RelativeSpeedCondition,
)
from autoware_carla_scenario.conditions.composition.time_headway import (
    TimeHeadwayCondition,
)
from autoware_carla_scenario.conditions.composition.time_to_collision import (
    TimeToCollisionCondition,
)
from autoware_carla_scenario.constants import EGO_ROLE_NAME
from autoware_carla_scenario.measures import (
    CROSSING_PEDESTRIAN_GAP_M,
    CROSSING_PEDESTRIAN_SPEED_MS,
    read_measure,
    set_measured_scenario,
)

from ._fake_world import ActorsById, FakeActorList

#: How far a walker on its controller moves a tick, and the tick.
_STEP_M = 0.07
_TICK_S = 0.05
_WALKING_MS = _STEP_M / _TICK_S  # 1.4


def _velocities() -> Any:
    """A fresh :class:`WalkerVelocities` (imported here, so the condition and
    measure tests below also run, and fail, where the module is missing)."""
    from autoware_carla_scenario.kinematics.walker_motion import WalkerVelocities

    return WalkerVelocities()


def _walker(actor_id: int, where: SimpleNamespace) -> SimpleNamespace:
    return SimpleNamespace(
        id=actor_id,
        type_id="walker.pedestrian.0001",
        get_location=lambda: where,
        get_velocity=lambda: SimpleNamespace(x=0.0, y=0.0, z=0.0),
    )


class _Actor:
    """An actor that is where it is and reports the velocity it is given."""

    def __init__(
        self,
        actor_id: int,
        type_id: str,
        at: tuple[float, float],
        velocity: tuple[float, float] = (0.0, 0.0),
        role: str = "",
        yaw: float = 0.0,
    ) -> None:
        self.id = actor_id
        self.is_alive = True
        self.type_id = type_id
        self.attributes = {"role_name": role}
        self.at = SimpleNamespace(x=at[0], y=at[1], z=0.0)
        self.v = SimpleNamespace(x=velocity[0], y=velocity[1], z=0.0)
        self.yaw = yaw

    def get_location(self) -> SimpleNamespace:
        return self.at

    def get_velocity(self) -> SimpleNamespace:
        return self.v

    def get_transform(self) -> Any:
        return SimpleNamespace(location=self.at, rotation=SimpleNamespace(yaw=self.yaw))


class _World(ActorsById):
    """A world with a clock: its frame and simulated time step together."""

    def __init__(self, actors: list[_Actor]) -> None:
        self.actors = actors
        self.frame = 1
        self.elapsed = 10.0

    def tick(self) -> None:
        self.frame += 1
        self.elapsed += _TICK_S

    def get_snapshot(self) -> Any:
        return SimpleNamespace(
            frame=self.frame,
            timestamp=SimpleNamespace(elapsed_seconds=self.elapsed),
        )

    def get_actors(self) -> FakeActorList:
        return FakeActorList(self.actors)


# ---------------------------------------------------------------------------
# The velocity itself
# ---------------------------------------------------------------------------


def test_a_walker_on_its_controller_is_measured_by_where_it_stands() -> None:
    """CARLA's walker controller places its walker: get_velocity() reads 0."""
    where = SimpleNamespace(x=0.0, y=0.0, z=0.0)
    walker = _walker(9101, where)
    velocities = _velocities()
    assert velocities.walker(walker, 1.0).magnitude() == 0.0
    where.x = 0.6
    assert velocities.walker(walker, 1.5).magnitude() == pytest.approx(1.2)
    # Asked again the same tick: the same.
    assert velocities.walker(walker, 1.5).magnitude() == pytest.approx(1.2)
    assert velocities.walker(walker, 2.0).magnitude() == 0.0  # stood
    # The clock gone back (a new run): what CARLA says.
    where.x = 50.0
    assert velocities.walker(walker, 0.1).magnitude() == 0.0
    # No clock: what CARLA says.
    where.x = 60.0
    assert velocities.walker(walker, None).magnitude() == 0.0


def test_each_reader_measures_on_its_own_and_forgets() -> None:
    """One reader asking does not change what another measures, and a run's
    end (clear) or a walker gone (forget) starts it over."""
    where = SimpleNamespace(x=0.0, y=0.0, z=0.0)
    walker = _walker(9103, where)
    one, other = _velocities(), _velocities()
    one.walker(walker, 1.0)
    other.walker(walker, 1.0)
    where.x = 0.5
    assert one.walker(walker, 1.5).x == pytest.approx(1.0)
    where.x = 1.5
    # The other last asked at 1.0, at 0: 1.5 m over a second.
    assert other.walker(walker, 2.0).x == pytest.approx(1.5)
    one.clear()
    assert one.walker(walker, 3.0).x == 0.0
    other.forget(9103)
    assert other.walker(walker, 3.0).x == 0.0


def test_a_vehicle_reads_what_carla_reports() -> None:
    velocities = _velocities()
    car = _Actor(5, "vehicle.tesla.model3", (0.0, 0.0), (5.0, 0.0))
    assert velocities.velocity(car, 1.0).x == 5.0  # type: ignore[arg-type]
    car.at.x = 100.0  # placed far away: still what CARLA says
    assert velocities.velocity(car, 2.0).x == 5.0  # type: ignore[arg-type]


def test_simulated_seconds_reads_the_snapshot() -> None:
    from autoware_carla_scenario.kinematics.walker_motion import simulated_seconds

    world = _World([])
    assert simulated_seconds(world) == pytest.approx(10.0)  # type: ignore[arg-type]
    assert simulated_seconds(SimpleNamespace()) is None  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# The conditions
# ---------------------------------------------------------------------------


def test_a_walkers_standstill_reads_its_steps() -> None:
    where = SimpleNamespace(x=0.0, y=0.0, z=0.0)
    walker = _walker(9102, where)
    condition = speed_module.SpeedCondition(
        entity_name="w", value=0.1, rule=ComparisonRule.LESS_THAN_OR_EQUAL, label="s"
    )
    # Read first, it has nothing to measure from: not known, not standing.
    assert condition._extract_speed_component(walker, None, 1.0) is None  # type: ignore[arg-type]
    where.y = 1.0
    moving = condition._extract_speed_component(walker, None, 2.0)  # type: ignore[arg-type]
    assert moving == pytest.approx(1.0)
    stood = condition._extract_speed_component(walker, None, 3.0)  # type: ignore[arg-type]
    assert stood == 0.0


def test_a_walker_first_read_walking_on_its_controller_does_not_stand() -> None:
    """A condition gated until its walker is already walking (on CARLA's
    controller, reading 0) is not satisfied by a standstill on its first
    check: it waits for a measured speed."""
    walker = _Actor(9104, "walker.pedestrian.0001", (0.0, 0.0), role="w")
    world = _World([walker])
    condition = speed_module.SpeedCondition(
        entity_name="w", value=0.1, rule=ComparisonRule.LESS_THAN_OR_EQUAL, label="s"
    )
    assert condition._check(world, world.elapsed) is None  # type: ignore[arg-type]
    _step(world, walker)
    assert condition._check(world, world.elapsed) is None  # type: ignore[arg-type]
    world.tick()  # it stops
    assert condition._check(world, world.elapsed) is not None  # type: ignore[arg-type]


def test_a_walker_walked_by_its_control_reads_carlas_velocity_at_first() -> None:
    """A walker on a WalkerControl reports its velocity: read first, that,
    and measured after -- the two agree."""
    walker = _Actor(9105, "walker.pedestrian.0001", (0.0, 0.0), (1.4, 0.0))
    velocities = _velocities()
    first = velocities.velocity(walker, 1.0)  # type: ignore[arg-type]
    assert first is not None and first.x == pytest.approx(1.4)
    walker.at.x = _STEP_M
    later = velocities.velocity(walker, 1.0 + _TICK_S)  # type: ignore[arg-type]
    assert later is not None and later.x == pytest.approx(1.4)


def test_a_teleported_walker_is_not_a_sprint() -> None:
    """A walker put where its walk starts, or brought in from under the map,
    reads what CARLA reports for that read, not a jump over a tick."""
    where = SimpleNamespace(x=0.0, y=0.0, z=0.0)
    walker = _walker(9106, where)
    velocities = _velocities()
    velocities.walker(walker, 1.0)
    where.x = 30.0  # put 30 m on in a tick
    assert velocities.walker(walker, 1.05).magnitude() == 0.0
    assert velocities.velocity(walker, 1.05) is None  # type: ignore[arg-type]
    where.x += _STEP_M  # and walks on from there
    assert velocities.walker(walker, 1.1).x == pytest.approx(_WALKING_MS)
    # Parked under the map, then brought in where it was parked, a while on.
    where.z = -500.0
    velocities.walker(walker, 2.0)
    where.z = 0.0
    assert velocities.walker(walker, 100.0).magnitude() == 0.0


def _crossing() -> tuple[_World, _Actor, _Actor]:
    """An ego at 10 m/s along +x, and a walker 20 m ahead walking across."""
    ego = _Actor(1, "vehicle.ego", (0.0, 0.0), (10.0, 0.0), role=str(EGO_ROLE_NAME))
    walker = _Actor(2, "walker.pedestrian.0001", (20.0, -3.0), role="walker")
    return _World([ego, walker]), ego, walker


def _step(world: _World, walker: _Actor, dx: float = 0.0, dy: float = _STEP_M) -> None:
    world.tick()
    walker.at.x += dx
    walker.at.y += dy


def test_relative_speed_reads_a_walkers_steps() -> None:
    world, _ego, walker = _crossing()
    condition = RelativeSpeedCondition(
        "walker", EGO_ROLE_NAME, value=-9.0, rule=ComparisonRule.GREATER_THAN, label="r"
    )
    assert condition._check(world, world.elapsed) is None  # type: ignore[arg-type]
    _step(world, walker)
    assert condition._check(world, world.elapsed) is not None  # type: ignore[arg-type]
    relative = condition._measure(world, world.elapsed)  # type: ignore[arg-type]
    assert relative == pytest.approx(_WALKING_MS - 10.0)  # not -10.0


def test_time_to_collision_reads_a_walkers_steps() -> None:
    """A walker walking towards a parked car: a finite TTC, not none."""
    car = _Actor(3, "vehicle.parked", (0.0, 5.0), role="car")
    walker = _Actor(2, "walker.pedestrian.0001", (0.0, -5.0), role="walker")
    world = _World([car, walker])
    condition = TimeToCollisionCondition(
        "walker", "car", value=10.0, rule=ComparisonRule.LESS_THAN, label="t"
    )
    assert condition._check(world, world.elapsed) is None  # type: ignore[arg-type]
    _step(world, walker)
    assert condition._check(world, world.elapsed) is not None  # type: ignore[arg-type]
    ttc = condition._measure(world, world.elapsed)  # type: ignore[arg-type]
    assert ttc == pytest.approx((10.0 - _STEP_M) / _WALKING_MS)


def test_time_to_collision_keeps_a_vehicles_reported_velocity() -> None:
    """A vehicle's velocity is what CARLA reports, wherever it is put."""
    car = _Actor(3, "vehicle.car", (0.0, 0.0), (5.0, 0.0), role="car")
    place = _Actor(4, "vehicle.parked", (50.0, 0.0), role="parked")
    world = _World([car, place])
    condition = TimeToCollisionCondition(
        "car", "parked", value=10.0, rule=ComparisonRule.LESS_THAN, label="t"
    )
    assert condition._check(world, world.elapsed) is None  # type: ignore[arg-type]
    world.tick()
    car.at.x = 1.0  # teleported 1 m in a tick: still 5 m/s, 9.8 s
    assert condition._check(world, world.elapsed) is not None  # type: ignore[arg-type]
    car.at.x = 0.0
    assert condition._check(world, world.elapsed) is None  # type: ignore[arg-type]


def test_time_headway_reads_a_walkers_steps() -> None:
    car = _Actor(3, "vehicle.parked", (14.0, 0.0), role="car")
    walker = _Actor(2, "walker.pedestrian.0001", (0.0, 0.0), role="walker")
    world = _World([car, walker])
    condition = TimeHeadwayCondition(
        "walker", "car", value=20.0, rule=ComparisonRule.LESS_THAN, label="h"
    )
    assert condition._check(world, world.elapsed) is None  # type: ignore[arg-type]
    _step(world, walker, dx=_STEP_M, dy=0.0)
    assert condition._check(world, world.elapsed) is not None  # type: ignore[arg-type]
    headway = condition._measure(world, world.elapsed)  # type: ignore[arg-type]
    assert headway == pytest.approx((14.0 - _STEP_M) / _WALKING_MS)


def test_a_condition_registered_once_measures_each_run_afresh() -> None:
    """A condition registered once is checked again next run, after the
    runner closes it: what it measured last run is forgotten."""
    world, _ego, walker = _crossing()
    condition = RelativeSpeedCondition(
        "walker", EGO_ROLE_NAME, value=-9.0, rule=ComparisonRule.GREATER_THAN, label="r"
    )
    condition._check(world, 1.0)  # type: ignore[arg-type]
    condition.close()  # the run is over
    # Next run, the same walker id, first checked later than the last read.
    walker.at.y += 5.0
    assert condition._measure(world, 30.0) is None  # type: ignore[arg-type]


def _walker_readers() -> list[Any]:
    """One of each condition that measures a walker's velocity."""
    from autoware_carla_scenario.conditions.composition.acceleration import (
        AccelerationCondition,
        AccelerationDirection,
    )

    return [
        speed_module.SpeedCondition(
            "walker", 0.5, ComparisonRule.LESS_THAN, label="speed"
        ),
        AccelerationCondition(
            "walker",
            0.0,
            ComparisonRule.GREATER_THAN_OR_EQUAL,
            direction=AccelerationDirection.MAGNITUDE,
            label="accel",
        ),
        RelativeSpeedCondition(
            "walker", EGO_ROLE_NAME, 0.0, ComparisonRule.LESS_THAN, label="rel"
        ),
        TimeHeadwayCondition(
            "walker", EGO_ROLE_NAME, 100.0, ComparisonRule.LESS_THAN, label="hw"
        ),
        TimeToCollisionCondition(
            "walker", EGO_ROLE_NAME, 100.0, ComparisonRule.LESS_THAN, label="ttc"
        ),
    ]


@pytest.mark.parametrize("index", range(5))
def test_a_reset_forgets_the_walkers_measured(index: int) -> None:
    """reset() forgets the walkers as close() does: a repeating action resets
    its *until* for each run without closing it, and a walker last read
    before the wait would be measured across it."""
    world, _ego, walker = _crossing()
    condition = _walker_readers()[index]
    condition.check(world, world.elapsed)
    _step(world, walker)
    condition.check(world, world.elapsed)
    condition.reset()
    assert condition._velocities._placed == {}
    if hasattr(condition, "_walker_reads"):
        assert condition._walker_reads == {}


def test_a_repeating_actions_until_does_not_average_over_its_standby() -> None:
    """``until`` = the walker stops (< 0.5 m/s), on an action that repeats
    whenever it walks (> 1 m/s).  Its second run starts after the walker
    stood 9 s: the walker is walking, and the run goes on; measured from
    where the first run last read it, the walker would read 0.02 m/s and the
    run would end on its first tick."""
    from autoware_carla_scenario.action_state import ActionState
    from autoware_carla_scenario.actions.base import BaseAction

    class _Hold(BaseAction):
        def execute(self, world: Any) -> None:
            return None

    walker = _Actor(9107, "walker.pedestrian.0001", (0.0, 0.0), role="ped")
    world = _World([walker])
    action = _Hold(
        "hold",
        condition=speed_module.SpeedCondition(
            "ped", 1.0, ComparisonRule.GREATER_THAN, label="walks"
        ),
        once=False,
        until=speed_module.SpeedCondition(
            "ped", 0.5, ComparisonRule.LESS_THAN, label="stops"
        ),
    )
    action.reset()

    def tick(walking: bool) -> ActionState:
        _step(world, walker, dx=_STEP_M if walking else 0.0, dy=0.0)
        action.tick(world, world.elapsed)  # type: ignore[arg-type]
        return action.state

    states = [tick(True) for _ in range(10)]
    assert ActionState.RUNNING in states
    states = [tick(False) for _ in range(180)]  # stops, then stands 9 s
    assert states[-1] is ActionState.STANDBY
    states = [tick(True) for _ in range(10)]  # walks again
    assert ActionState.START_TRANSITION in states
    assert ActionState.END_TRANSITION not in states
    assert states[-1] is ActionState.RUNNING


# ---------------------------------------------------------------------------
# The crossing-pedestrian measures
# ---------------------------------------------------------------------------


@pytest.fixture
def _no_scenario() -> Iterator[None]:
    set_measured_scenario(None)
    yield
    set_measured_scenario(None)


@pytest.mark.usefixtures("_no_scenario")
def test_the_crossing_pedestrian_measures_read_a_walkers_steps() -> None:
    world, _ego, walker = _crossing()
    # The first frame has nothing to measure from: standing, as CARLA says.
    assert read_measure(CROSSING_PEDESTRIAN_SPEED_MS, world) is None  # type: ignore[arg-type]
    _step(world, walker)
    speed = read_measure(CROSSING_PEDESTRIAN_SPEED_MS, world)  # type: ignore[arg-type]
    assert speed == pytest.approx(_WALKING_MS)
    assert read_measure(CROSSING_PEDESTRIAN_GAP_M, world) == pytest.approx(20.0)  # type: ignore[arg-type]
    # Asked again the same frame: the same.
    assert read_measure(CROSSING_PEDESTRIAN_SPEED_MS, world) == pytest.approx(  # type: ignore[arg-type]
        _WALKING_MS
    )


@pytest.mark.usefixtures("_no_scenario")
def test_a_new_run_measures_its_walkers_afresh() -> None:
    world, _ego, walker = _crossing()
    read_measure(CROSSING_PEDESTRIAN_SPEED_MS, world)  # type: ignore[arg-type]
    set_measured_scenario(None)  # a run ended
    # Far from where the old run saw it, a moment later: not a sprint.
    _step(world, walker, dy=1.0)
    assert read_measure(CROSSING_PEDESTRIAN_SPEED_MS, world) is None  # type: ignore[arg-type]


@pytest.mark.usefixtures("_no_scenario")
def test_a_walker_behind_a_nearer_one_reads_the_gap_it_set_off_at() -> None:
    """Two walkers set off together, 10 m and 30 m ahead of an ego at
    10 m/s: once the ego has passed the near one, the far one reads the gap
    it set off at, not the gap the ego had closed it to by then (#2749)."""
    ego = _Actor(1, "vehicle.ego", (0.0, 0.0), (10.0, 0.0), role=str(EGO_ROLE_NAME))
    near = _Actor(2, "walker.pedestrian.0001", (10.0, -3.0), role="near")
    far = _Actor(3, "walker.pedestrian.0002", (30.0, -3.0), role="far")
    world = _World([ego, near, far])
    ego_step = 10.0 * _TICK_S
    set_off: Optional[float] = None
    gap: Optional[float] = None
    for _ in range(30):  # 1.5 s: the ego passes the near walker at 1 s
        gap = read_measure(CROSSING_PEDESTRIAN_GAP_M, world)  # type: ignore[arg-type]
        if set_off is None and gap is not None:
            set_off = far.at.x - ego.at.x  # the first frame both are moving
            assert gap == pytest.approx(near.at.x - ego.at.x)  # the near one
        _step(world, near)
        far.at.y += _STEP_M
        ego.at.x += ego_step
    assert set_off == pytest.approx(30.0 - ego_step)
    assert far.at.x - ego.at.x < 20.0  # the ego has closed in since
    assert gap == pytest.approx(set_off)


# ---------------------------------------------------------------------------
# A walker on its controller watching for a threat off the kerb
# ---------------------------------------------------------------------------


def test_a_turn_back_threat_is_read_at_the_walkers_steps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autoware_carla_scenario.actions import _road_threat
    from autoware_carla_scenario.entity import _walker_ai

    asked: list[tuple[float, float]] = []

    def road_threat(
        world: Any, location: Any, wx: float, wy: float, *rest: Any
    ) -> Optional[str]:
        asked.append((wx, wy))
        return None

    monkeypatch.setattr(_road_threat, "road_threat", road_threat)
    world = _World([])
    walker = SimpleNamespace(
        id=9201,
        get_world=lambda: world,
        get_velocity=lambda: SimpleNamespace(x=0.0, y=0.0, z=0.0),
    )
    at = SimpleNamespace(x=0.0, y=0.0, z=0.0)
    try:
        _walker_ai._threat(walker, at, (6.0, 3.0, 1.0), standing=False)  # type: ignore[arg-type]
        world.tick()
        at = SimpleNamespace(x=0.0, y=_STEP_M, z=0.0)
        _walker_ai._threat(walker, at, (6.0, 3.0, 1.0), standing=False)  # type: ignore[arg-type]
    finally:
        _walker_ai.release(9201)
    assert asked[0] == (0.0, 0.0)
    assert asked[1][0] == pytest.approx(0.0)
    assert asked[1][1] == pytest.approx(_WALKING_MS)
    assert math.isclose(math.hypot(*asked[1]), _WALKING_MS)


# ---------------------------------------------------------------------------
# A walker the conditions did not read for a while (#4359)
# ---------------------------------------------------------------------------


class _Facing(_Actor):
    """An actor facing +x, whose transform gives its forward vector."""

    def get_transform(self) -> Any:
        return SimpleNamespace(
            location=self.at,
            rotation=SimpleNamespace(yaw=0.0),
            get_forward_vector=lambda: SimpleNamespace(x=1.0, y=0.0, z=0.0),
        )


def _hide_and_return(condition: Any) -> list[Any]:
    """*condition* checked every tick (dt 0.05 s, from t = 0) on a walker
    that walks along +x at 1.4 m/s for 1 s, is hidden at z = -500 for 5 s
    -- absent, so the condition does not read it -- then comes back 20 m on
    at t = 6.05 and stands.  What the checks from t = 6.05 on returned."""
    walker = _Facing(9301, "walker.pedestrian.0001", (0.0, 0.0), role="ped")
    world: Any = _World([walker])
    for i in range(21):  # t = 0 .. 1.0, walking
        if i:
            _step(world, walker, dx=_STEP_M, dy=0.0)
        condition.check(world, i * _TICK_S)
    walker.at.z = -500.0
    for i in range(21, 121):  # t = 1.05 .. 6.0, hidden
        world.tick()
        condition.check(world, i * _TICK_S)
    walker.at.z = 0.0
    walker.at.x += 20.0
    back: list[Any] = []
    for i in range(121, 141):  # t = 6.05 .. 7.0, standing
        world.tick()
        back.append(condition.check(world, i * _TICK_S))
    return back


def test_a_walker_back_from_under_the_map_is_not_a_sprint() -> None:
    """Measured across the 5 s it was hidden, it would read 3.96 m/s."""
    fast = speed_module.SpeedCondition(
        "ped", 3.0, ComparisonRule.GREATER_THAN, label="fast"
    )
    assert _hide_and_return(fast) == [None] * 20


def test_a_walker_back_from_under_the_map_does_not_brake_hard() -> None:
    """Differentiated from a speed averaged over the gap, it would read
    -79 m/s^2 on its second tick back."""
    from autoware_carla_scenario.conditions.composition.acceleration import (
        AccelerationCondition,
        AccelerationDirection,
    )

    braking = AccelerationCondition(
        "ped",
        -10.0,
        ComparisonRule.LESS_THAN,
        direction=AccelerationDirection.LONGITUDINAL,
        label="brake",
    )
    assert _hide_and_return(braking) == [None] * 20


def test_a_walker_back_from_under_the_map_reads_its_speed_again() -> None:
    """Not known on its first tick back, it stands from the second."""
    stands = speed_module.SpeedCondition(
        "ped", 0.1, ComparisonRule.LESS_THAN, label="stands"
    )
    back = _hide_and_return(stands)
    assert back[0] is None
    assert back[1] is not None and back[1].passed


def test_time_to_collision_does_not_average_over_a_hidden_target() -> None:
    """The walker walks towards the car for 3 s and stands; the car is
    hidden from 1 s to 6 s, so the condition reads neither meanwhile.
    Measured across that gap, the walker would close at 0.57 m/s: TTC 19 s."""
    car = _Actor(3, "vehicle.parked", (15.0, 0.0), role="car")
    walker = _Actor(2, "walker.pedestrian.0001", (0.0, 0.0), role="ped")
    world: Any = _World([car, walker])
    condition = TimeToCollisionCondition(
        "ped", "car", value=30.0, rule=ComparisonRule.LESS_THAN, label="ttc"
    )
    fired: dict[int, Any] = {}
    for i in range(141):  # t = 0 .. 7.0
        if i:
            _step(world, walker, dx=_STEP_M if i <= 60 else 0.0, dy=0.0)
        car.at.z = -500.0 if 20 <= i < 120 else 0.0
        fired[i] = condition.check(world, i * _TICK_S)
    assert fired[5] is not None  # walking towards it: 14 m away at 1.4 m/s
    assert fired[120] is None  # t = 6.00, the car back: the walker not known
    assert all(fired[i] is None for i in range(120, 141))  # it stands


def test_a_consecutive_reader_measures_consecutive_ticks_as_before() -> None:
    """On consecutive ticks a consecutive reader reads what any reader does,
    teleports and walkers under the map included."""
    from autoware_carla_scenario.kinematics.walker_motion import WalkerVelocities

    where = SimpleNamespace(x=0.0, y=0.0, z=0.0)
    walker: Any = _walker(9302, where)
    plain, consecutive = WalkerVelocities(), WalkerVelocities(consecutive=True)
    moves = [_STEP_M] * 5 + [30.0] + [_STEP_M] * 3 + [0.0] * 3
    t = 1.0
    for i, dx in enumerate(moves):
        where.x += dx
        where.z = -500.0 if i == 10 else 0.0
        for reader_velocity in (
            (plain.velocity(walker, t), consecutive.velocity(walker, t)),
            (plain.walker(walker, t), consecutive.walker(walker, t)),
        ):
            a, b = reader_velocity
            assert (a is None) == (b is None)
            if a is not None and b is not None:
                assert (a.x, a.y, a.z) == (b.x, b.y, b.z)
        t += _TICK_S


def test_a_consecutive_reader_starts_over_after_a_gap() -> None:
    """Read more than a tick and a half after the last read, a walker has
    nothing to measure from; a plain reader averages over the gap."""
    from autoware_carla_scenario.kinematics.walker_motion import WalkerVelocities

    where = SimpleNamespace(x=0.0, y=0.0, z=0.0)
    walker: Any = _walker(9303, where)
    plain, consecutive = WalkerVelocities(), WalkerVelocities(consecutive=True)
    for t in (1.0, 1.05):
        plain.walker(walker, t)
        consecutive.walker(walker, t)
        where.x += _STEP_M
    assert consecutive.spans_gap(_TICK_S) is False
    assert consecutive.spans_gap(2 * _TICK_S) is True
    assert plain.spans_gap(2 * _TICK_S) is False
    where.x += 2.0
    assert plain.walker(walker, 3.0).x > 0.0  # its average over the gap
    assert consecutive.velocity(walker, 3.0) is None  # not known yet
    where.x += _STEP_M
    later = consecutive.velocity(walker, 3.05)
    assert later is not None and later.x == pytest.approx(_WALKING_MS)
    # Its tick is forgotten with its walkers.
    consecutive.clear()
    assert consecutive.spans_gap(10.0) is False
