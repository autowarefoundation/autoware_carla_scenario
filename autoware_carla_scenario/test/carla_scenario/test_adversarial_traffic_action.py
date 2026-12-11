"""AdversarialTrafficAction, NADE as an action, on a fake CARLA world (#395).

The world and its actors are the fakes of
:mod:`.test_adversity_feasible_condition` (the synthetic crossroads, CARLA's
frame its own with y flipped).  Entities are looked up through a stand-in
registry, and a sampled adversity is driven by a stand-in execution that
finishes after three ticks.
"""

from __future__ import annotations

import logging
import math
from types import SimpleNamespace
from typing import Any

import pytest

from autoware_carla_scenario.action_state import ActionState
from autoware_carla_scenario.actions import _adversarial_execution as executions
from autoware_carla_scenario.actions import adversarial_traffic
from autoware_carla_scenario.actions.adversarial_traffic import AdversarialTrafficAction
from autoware_carla_scenario.actions.base import control_holder
from autoware_carla_scenario.adversity import (
    AdversarialCommand,
    AdversityKind,
    AdversityLocation,
)
from autoware_carla_scenario.adversity.nade import (
    NadeAdversity,
    NadeChoice,
    NadeSettings,
)
from autoware_carla_scenario.control_domain import (
    MOVEMENT,
    ControlConflictError,
    ControlDomain,
)
from autoware_carla_scenario.entity import registry
from autoware_carla_scenario.seed import run_seed
from autoware_carla_scenario.trajectory.model import MapPose
from autoware_carla_scenario.utils.turn_indicator import TurnIndicatorState

from .test_adversity_feasible_condition import INNER, _actor, _world
from .test_adversity_feasible_condition import crossroads as crossroads  # noqa: F401
from .test_control_domain import _Command, _Switch

EGO = "Ego"
BRAKE = NadeAdversity(AdversityKind.BRAKE_CHECK, AdversityLocation.ANY, 0.01)
ALWAYS = NadeSettings(fixed_is_probability=1.0)

#: The execution the stand-in replaces, for the tests that drive the real one.
REAL_EXECUTION = executions.AdversarialExecution
NADE = "AdversarialTrafficAction 'adversarial_traffic'"
LON = ControlDomain.LONGITUDINAL
LAT = ControlDomain.LATERAL

#: Every stand-in execution made in the test, in order.
made: list["_Execution"] = []


class _Execution:
    """Stands in for AdversarialExecution: done on its third tick."""

    def __init__(
        self,
        name: str,
        path: Any,
        mode: Any,
        label: str,
        actor: Any = None,
        backend: Any = None,
        box_ahead: float = 0.0,
        box_left: float = 0.0,
        kind: str = "",
        responding_to: str = "",
    ) -> None:
        self.name, self.path, self.label = name, path, label
        self.kind, self.responding_to = kind, responding_to
        self.entity_name = name
        self.actor, self.backend = actor, backend
        self.box_ahead, self.box_left = box_ahead, box_left
        self.ticks = 0
        self.closed = False
        made.append(self)

    @property
    def done(self) -> bool:
        return self.ticks >= 3

    def tick(self, world: Any, elapsed: float) -> None:
        self.ticks += 1

    def hold_movement(self, world: Any, at: float, holder: str) -> None:
        self.holder = holder

    def close(self) -> None:
        self.closed = True


@pytest.fixture(autouse=True)
def stand_ins(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    made.clear()
    # No entity is registered here: the real execution then finds none to
    # move, whatever an earlier test left in the registry (#1592).
    monkeypatch.setattr(registry, "_VEHICLES", {})
    monkeypatch.setattr(registry, "_PEDESTRIANS", {})
    ego_lights = {"state": TurnIndicatorState.OFF}
    monkeypatch.setattr(executions, "AdversarialExecution", _Execution)
    monkeypatch.setattr(
        adversarial_traffic, "drivable", lambda name: name in ("npc1", "npc2")
    )
    monkeypatch.setattr(
        adversarial_traffic,
        "find_actor_by_role_name",
        lambda world, name: SimpleNamespace(type_id="vehicle.ego"),
    )
    monkeypatch.setattr(
        adversarial_traffic, "turn_indicators_of", lambda actor: ego_lights["state"]
    )
    return ego_lights


@pytest.mark.parametrize(
    ("state", "side"),
    [
        (TurnIndicatorState.LEFT, "left"),
        (TurnIndicatorState.RIGHT, "right"),
        (TurnIndicatorState.OFF, ""),
    ],
)
def test_the_ego_s_indicator_side_is_read_for_nade(
    stand_ins: dict[str, Any],
    state: TurnIndicatorState,
    side: str,
) -> None:
    # The side NADE is told the ego signals: left for left, right for right,
    # none with the indicators off (#1925). The stand-in ego is a vehicle.
    stand_ins["state"] = state
    assert adversarial_traffic._indicator(_world()) == side


def _leading(frame: int, *, npc: str = "npc1", box_x: float = 0.0) -> Any:
    # npc1 15 m ahead of the ego, both at 10 m/s: it may brake-check the ego.
    return _world(
        _actor(1, EGO, -55.0, INNER, 10.0),
        _actor(2, npc, -40.0, INNER, 10.0, box_x=box_x),
        frame=frame,
    )


def _run(action: Any, count: int, start: int = 1, **kw: Any) -> list[ActionState]:
    states = []
    for i in range(count):
        action.tick(_leading(start + i, **kw), 0.1 * (start + i))
        states.append(action.state)
    return states


def test_a_challenging_adversity_is_sampled_and_driven() -> None:
    action = AdversarialTrafficAction([BRAKE], settings=ALWAYS)
    states = _run(action, 4)
    # Started at once, and runs for the rest of the run.
    assert states[0] is ActionState.START_TRANSITION
    assert states[1:] == [ActionState.RUNNING] * 3
    (run,) = made
    assert run.name == "npc1" and run.label == "adversarial_traffic:npc1"
    assert run.path[0].t == 0.0 and run.path[-1].speed < 10.0
    assert action.weight == pytest.approx(0.01)
    assert [c.name for c in action.choices] == ["npc1"]
    # What it carries out, for AdversityActiveCondition: the adversity itself.
    assert (run.kind, run.responding_to) == ("brake_check", "")


def test_the_log_line_shows_the_p_the_weight_takes(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """An unavoidable adversity's p is cut by unavoidable_factor; the log
    line shows that p, as the weight and the AdversityEvent have it, not the
    list's (#2200)."""
    action = AdversarialTrafficAction([BRAKE], settings=ALWAYS)
    cut = BRAKE.probability * 3e-4

    def step(*args: Any, **kwargs: Any) -> NadeChoice:
        return NadeChoice(
            "npc1",
            BRAKE,
            AdversarialCommand.accelerate(-9.0, 2.0),
            1.0,
            cut,
            [],
            "",
            False,
        )

    monkeypatch.setattr(action._sampler, "step", step)
    with caplog.at_level(logging.INFO):
        _run(action, 1)
    assert action.take_adversity_events()[0].probability == pytest.approx(cut)
    (line,) = [
        record.getMessage()
        for record in caplog.records
        if "carries out" in record.getMessage()
    ]
    assert f"p={cut:.3g}" in line
    assert f"p={BRAKE.probability:.3g}" not in line


def test_one_adversity_at_a_time_and_none_in_the_cooldown() -> None:
    settings = NadeSettings(fixed_is_probability=1.0, cooldown=1.0)
    action = AdversarialTrafficAction([BRAKE], settings=settings)
    _run(action, 5)  # t = 0.1 .. 0.5: sampled at 0.1, driven to 0.3
    assert len(made) == 1
    _run(action, 12, start=6)  # past 1.1 s: the next
    assert len(made) == 2
    assert action.weight == pytest.approx(0.01**2)


def test_an_execution_done_is_closed_as_it_is_dropped() -> None:
    action = AdversarialTrafficAction([BRAKE], settings=ALWAYS)
    _run(action, 2)
    (run,) = made
    assert not run.closed
    _run(action, 1, start=3)  # its third tick: done, and dropped
    assert action._executions == []
    assert run.closed


def test_reset_closes_the_executions_under_way() -> None:
    action = AdversarialTrafficAction([BRAKE], settings=ALWAYS)
    _run(action, 1)
    (run,) = made
    action.reset()
    assert run.closed
    assert action._executions == []


@pytest.mark.parametrize("value", [2.5, math.nan, math.inf, True, -1, "2"])
def test_a_seed_must_be_a_whole_number_not_negative(value: Any) -> None:
    # #1495: int() read 2.5 as 2 and True as 1, and a negative seed passed.
    with pytest.raises(ValueError, match="seed"):
        AdversarialTrafficAction([BRAKE], seed=value)


def test_a_whole_float_seed_is_read_as_an_int_and_none_is_the_runs() -> None:
    two: Any = 2.0
    action = AdversarialTrafficAction([BRAKE], seed=two)
    assert action._seed == 2 and type(action._seed) is int  # noqa: SLF001
    assert AdversarialTrafficAction([BRAKE])._seed == run_seed()  # noqa: SLF001


def test_only_a_registered_entity_is_driven() -> None:
    action = AdversarialTrafficAction([BRAKE], settings=ALWAYS)
    _run(action, 3, npc="background_7")
    assert made == [] and action.weight == 1.0


class _Backend:
    """Offers one background vehicle, as a traffic backend does (#417)."""

    def __init__(self, actors: dict[str, Any]) -> None:
        self.actors = actors

    def background_actors(self, world: Any) -> dict[str, Any]:
        return dict(self.actors)


def test_a_background_vehicle_is_driven_by_its_actor_without_an_entity() -> None:
    from autoware_carla_scenario.entity.registry import find_vehicle_entity

    actor = SimpleNamespace(id=7)
    backend = _Backend({"background_7": actor})
    action = AdversarialTrafficAction([BRAKE], settings=ALWAYS)
    action.set_traffic_backend(backend)  # type: ignore[arg-type]
    _run(action, 1, npc="background_7")
    (run,) = made
    assert run.name == "background_7"
    assert run.actor is actor and run.backend is backend
    assert find_vehicle_entity("background_7") is None  # no entity made


def test_a_background_vehicle_s_origin_is_put_on_the_path() -> None:
    # Its box's centre 1.3 m ahead of its origin at x = -40 (#889).
    actor = SimpleNamespace(id=7)
    backend = _Backend({"background_7": actor})
    action = AdversarialTrafficAction([BRAKE], settings=ALWAYS)
    action.set_traffic_backend(backend)  # type: ignore[arg-type]
    _run(action, 1, npc="background_7", box_x=1.3)
    (run,) = made
    assert run.path[0].x == pytest.approx(-38.7)
    assert (run.box_ahead, run.box_left) == pytest.approx((1.3, 0.0))
    trajectory = executions.path_trajectory(
        run.label, run.path, run.box_ahead, run.box_left
    )
    first = trajectory.vertices[0].position
    assert isinstance(first, MapPose)
    assert (first.x, first.y) == pytest.approx((-40.0, INNER))


def test_background_vehicles_can_be_left_alone() -> None:
    action = AdversarialTrafficAction([BRAKE], settings=ALWAYS, drive_background=False)
    action.set_traffic_backend(_Backend({"background_7": SimpleNamespace(id=7)}))  # type: ignore[arg-type]
    _run(action, 3, npc="background_7")
    assert made == []


class TestControlDomains:
    """What NADE drives, it holds the movement of (#1295)."""

    @pytest.fixture
    def real_executions(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # The real execution, whose follow action finds no entity in the
        # fake world and so keeps running without moving anything.
        monkeypatch.setattr(executions, "AdversarialExecution", REAL_EXECUTION)

    @pytest.mark.parametrize("domains", [MOVEMENT, (LAT,)])
    def test_an_entity_another_action_holds_is_not_driven(
        self, domains: tuple[ControlDomain, ...]
    ) -> None:
        _Command("route", domains, entity="npc1", until=_Switch()).tick(None, 0.0)
        action = AdversarialTrafficAction([BRAKE], settings=ALWAYS)
        _run(action, 3)
        assert made == [] and action.weight == 1.0

    @pytest.mark.usefixtures("real_executions")
    def test_it_holds_the_movement_of_the_entity_it_drives(self) -> None:
        action = AdversarialTrafficAction([BRAKE], settings=ALWAYS)
        _run(action, 1)
        assert [c.name for c in action.choices] == ["npc1"]
        for domain in MOVEMENT:
            assert control_holder("npc1", domain, 5.0) == NADE
        assert control_holder("npc2", LON, 5.0) is None

    @pytest.mark.usefixtures("real_executions")
    def test_an_action_on_an_entity_it_drives_conflicts(self) -> None:
        action = AdversarialTrafficAction([BRAKE], settings=ALWAYS)
        _run(action, 1)
        speed = _Command("speed", (LON,), entity="npc1")
        with pytest.raises(ControlConflictError) as raised:
            speed.tick(None, 0.15)
        assert raised.value.entity == "npc1"
        assert raised.value.holder == NADE
        assert speed.executed == 0

    @pytest.mark.usefixtures("real_executions")
    def test_an_overriding_action_takes_the_entity_back_from_it(self) -> None:
        action = AdversarialTrafficAction([BRAKE], settings=ALWAYS)
        _run(action, 1)
        (run,) = action._executions
        taking = _Command(
            "brake", (LON,), entity="npc1", until=_Switch(), overrides=True
        )
        taking.tick(None, 0.15)
        assert taking.executed == 1
        # Handed back at once, before the overriding action commands it.
        assert run.done
        assert control_holder("npc1", LON, 0.15) == "_Command 'brake'"
        assert control_holder("npc1", LAT, 0.15) is None
        # NADE keeps running, and does not take the entity again.
        _run(action, 3, start=2)
        assert action.state is ActionState.RUNNING
        assert action._executions == []
        assert len(action.choices) == 1

    @pytest.mark.usefixtures("real_executions")
    def test_an_overridden_execution_is_closed_as_it_is_dropped(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        action = AdversarialTrafficAction([BRAKE], settings=ALWAYS)
        _run(action, 1)
        (run,) = action._executions
        closed: list[str] = []
        follow_close = run._follow.close

        def close_follow() -> None:
            closed.append("follow")
            follow_close()

        monkeypatch.setattr(run._follow, "close", close_follow)
        _Command("brake", (LON,), entity="npc1", until=_Switch(), overrides=True).tick(
            None, 0.15
        )
        assert closed == []
        _run(action, 1, start=2)
        assert action._executions == []
        assert closed == ["follow"]

    @pytest.mark.usefixtures("real_executions")
    def test_the_override_is_logged_as_the_road_user_taken_from_it(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        action = AdversarialTrafficAction([BRAKE], settings=ALWAYS)
        _run(action, 1)
        taking = _Command(
            "brake", (LON,), entity="npc1", until=_Switch(), overrides=True
        )
        with caplog.at_level(logging.INFO):
            taking.tick(None, 0.15)
        messages = [record.getMessage() for record in caplog.records]
        assert f"'npc1' taken from {NADE} by _Command 'brake'" in messages
        assert not any("overridden by" in message for message in messages)
        # Its hold is stopped, not NADE.
        assert action.state is not ActionState.COMPLETE

    @pytest.mark.usefixtures("real_executions")
    def test_reset_alone_gives_the_movement_back(self) -> None:
        action = AdversarialTrafficAction([BRAKE], settings=ALWAYS)
        _run(action, 1)
        assert control_holder("npc1", LON, 5.0) == NADE
        action.reset()  # without the runner forgetting the holds
        for domain in MOVEMENT:
            assert control_holder("npc1", domain, 5.0) is None

    @pytest.mark.usefixtures("real_executions")
    def test_the_movement_is_given_back_when_the_execution_ends(self) -> None:
        action = AdversarialTrafficAction([BRAKE], settings=ALWAYS)
        _run(action, 1)
        (run,) = action._executions
        assert control_holder("npc1", LON, 5.0) == NADE
        run.hand_back(None)
        for domain in MOVEMENT:
            assert control_holder("npc1", domain, 5.0) is None

    @pytest.mark.usefixtures("real_executions")
    def test_closing_it_gives_the_movement_back(self) -> None:
        action = AdversarialTrafficAction([BRAKE], settings=ALWAYS)
        _run(action, 1)
        assert control_holder("npc1", LAT, 5.0) == NADE
        action.close()
        for domain in MOVEMENT:
            assert control_holder("npc1", domain, 5.0) is None

    @pytest.mark.usefixtures("real_executions")
    def test_a_despawn_of_the_road_user_it_drives_frees_it_and_nade_runs_on(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """The road user leaves while NADE drives it: its execution is done,
        its movement given back, and NADE runs on, as for an override
        (#3317)."""
        from autoware_carla_scenario.actions import spawn
        from autoware_carla_scenario.actions.despawn import despawn_entity
        from autoware_carla_scenario.traffic.driven import BackendDriven

        class _Leaving(BackendDriven):
            actor = None

            def release_from_traffic(self, world: Any) -> None:
                pass

            def destroy(self) -> None:
                pass

        monkeypatch.setattr(spawn, "forget_brought_in", lambda world, name: None)
        action = AdversarialTrafficAction([BRAKE], settings=ALWAYS)
        _run(action, 1)
        (run,) = action._executions
        registry.register_entity("npc1", _Leaving())
        with caplog.at_level(logging.INFO):
            assert despawn_entity(None, "npc1", "despawn") == -1  # type: ignore[arg-type]
        assert run.done
        for domain in MOVEMENT:
            assert control_holder("npc1", domain, 0.15) is None
        messages = [record.getMessage() for record in caplog.records]
        assert not any("overridden by" in message for message in messages)
        assert any("'npc1' despawned while" in message for message in messages)
        _run(action, 3, start=2)
        assert action.state is ActionState.RUNNING
        assert action._executions == []
