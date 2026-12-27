"""The junction cycle: phases, the amber between them, and who waits on whom.

CARLA's lights are faked, because what is under test is not that ``set_state``
reaches a simulator.  It is the cycle -- that a phase holds for its declared
duration and then hands over, that a jump restarts the duration without
stopping the cycle, and that a controller offset from another one starts when
that one says so.  Those are the parts a scenario's timing actually rests on.
"""

from __future__ import annotations

from typing import Any, Iterator, cast
from unittest.mock import MagicMock, patch

import typesafe_carla.carla as carla
import pytest

from autoware_carla_scenario import (
    ElapsedTimeCondition,
    TickTiming,
    TrafficSignalControllerAction,
    TrafficSignalControllerCondition,
)
from autoware_carla_scenario.authoring._builders_generated import (
    build_traffic_signal_controller_action,
    build_traffic_signal_controller_condition,
)
from autoware_carla_scenario.authoring.compiler import compile_document
from autoware_carla_scenario.authoring.models import (
    SIGNAL_STATE_NAMES,
    ScenarioDocument,
    SignalControllerRef,
    SignalGroupRef,
    SignalPhaseRef,
    SignalStateRef,
)
from autoware_carla_scenario.authoring.starter import new_document
from autoware_carla_scenario.authoring.validator import validate_document
from autoware_carla_scenario.signals import (
    STATE_NAMES,
    Phase,
    PhaseState,
    SignalController,
    build_controllers,
    clear_signal_controllers,
    find_signal_controller,
    register_signal_controller,
)

_GREEN = carla.TrafficLightState.Green
_YELLOW = carla.TrafficLightState.Yellow
_RED = carla.TrafficLightState.Red

_NORTH = 1001
"""Lanelet2 regulatory element id of the north approach."""

_EAST = 1002
"""...and of the east approach, which conflicts with it."""


def _light(actor_id: int) -> MagicMock:
    light = MagicMock()
    light.id = actor_id
    light.get_state.return_value = _RED
    return light


class _World:
    """Just enough CARLA world to hold a clock the test advances."""

    def __init__(self) -> None:
        self.now = 0.0

    def get_snapshot(self) -> MagicMock:
        snapshot = MagicMock()
        snapshot.timestamp.elapsed_seconds = self.now
        return snapshot


@pytest.fixture
def junction() -> Iterator[dict[int, MagicMock]]:
    """Two conflicting approaches, each resolving to one light."""
    lights = {_NORTH: _light(1), _EAST: _light(2)}

    def _find(world: object, lanelet2_id: int) -> list[MagicMock]:
        found = lights.get(lanelet2_id)
        return [found] if found is not None else []

    with patch(
        "autoware_carla_scenario.signals.controller"
        ".find_traffic_lights_for_lanelet2_id",
        _find,
    ):
        yield lights


@pytest.fixture(autouse=True)
def _clean_registry() -> Iterator[None]:
    clear_signal_controllers()
    yield
    clear_signal_controllers()


def _cycle(name: str = "crossing") -> SignalController:
    """North green 5s, north amber 2s, all red 1s, east green 5s."""
    return SignalController(
        name=name,
        phases=(
            Phase(
                "ns_green",
                5.0,
                (PhaseState(_NORTH, "green"), PhaseState(_EAST, "red")),
            ),
            Phase(
                "ns_amber",
                2.0,
                (PhaseState(_NORTH, "yellow"), PhaseState(_EAST, "red")),
            ),
            Phase(
                "all_red",
                1.0,
                (PhaseState(_NORTH, "red"), PhaseState(_EAST, "red")),
            ),
            Phase(
                "ew_green",
                5.0,
                (PhaseState(_NORTH, "red"), PhaseState(_EAST, "green")),
            ),
        ),
    )


def _run_to(controller: SignalController, world: _World, when: float) -> None:
    """Tick the controller at 0.5 s up to and including *when*."""
    while world.now <= when + 1e-9:
        controller.tick(world)
        world.now = round(world.now + 0.5, 6)


class TestTheCycle:
    def test_the_first_phase_shows_on_the_first_tick(
        self, junction: dict[int, MagicMock]
    ) -> None:
        controller, world = _cycle(), _World()
        controller.tick(world)

        assert controller.current_phase is not None
        assert controller.current_phase.name == "ns_green"
        junction[_NORTH].set_state.assert_called_with(_GREEN)
        junction[_EAST].set_state.assert_called_with(_RED)

    def test_a_phase_holds_for_its_declared_duration(
        self, junction: dict[int, MagicMock]
    ) -> None:
        controller, world = _cycle(), _World()

        _run_to(controller, world, 4.5)
        assert controller.current_phase is not None
        assert controller.current_phase.name == "ns_green"

    def test_amber_comes_between_the_two_greens(
        self, junction: dict[int, MagicMock]
    ) -> None:
        """The interval the old single-signal design could not express at all.

        It is where an ego decides whether to stop or to go, so a cycle that
        jumped green straight to red would leave the decision untestable.
        """
        controller, world = _cycle(), _World()

        _run_to(controller, world, 5.0)
        assert controller.current_phase is not None
        assert controller.current_phase.name == "ns_amber"
        junction[_NORTH].set_state.assert_called_with(_YELLOW)
        # The conflicting approach stays red *through* the amber: an amber is
        # not a moment when nobody has the junction.
        junction[_EAST].set_state.assert_called_with(_RED)

    def test_the_cycle_returns_to_its_first_phase(
        self, junction: dict[int, MagicMock]
    ) -> None:
        controller, world = _cycle(), _World()

        # 5 + 2 + 1 + 5 = 13 seconds of cycle.
        _run_to(controller, world, 13.0)
        assert controller.current_phase is not None
        assert controller.current_phase.name == "ns_green"

    def test_every_phase_is_reached_in_order(
        self, junction: dict[int, MagicMock]
    ) -> None:
        controller, world = _cycle(), _World()
        seen: list[str] = []

        while world.now <= 13.0:
            controller.tick(world)
            phase = controller.current_phase
            assert phase is not None
            if not seen or seen[-1] != phase.name:
                seen.append(phase.name)
            world.now = round(world.now + 0.5, 6)

        assert seen == ["ns_green", "ns_amber", "all_red", "ew_green", "ns_green"]

    def test_a_phase_sets_every_signal_it_names_not_only_the_changed_one(
        self, junction: dict[int, MagicMock]
    ) -> None:
        """What makes it a phase rather than a set of edits.

        Both lights are written on every change, so no earlier phase can leave
        one behind in a state the author never wrote.
        """
        controller, world = _cycle(), _World()

        _run_to(controller, world, 5.0)  # into the amber
        assert junction[_NORTH].set_state.call_count == 2
        assert junction[_EAST].set_state.call_count == 2

    def test_the_junction_is_frozen_so_carla_does_not_also_drive_it(
        self, junction: dict[int, MagicMock]
    ) -> None:
        controller, world = _cycle(), _World()
        controller.tick(world)

        for light in junction.values():
            light.freeze.assert_called_with(True)

    def test_a_zero_length_phase_is_passed_straight_through(
        self, junction: dict[int, MagicMock]
    ) -> None:
        """An all-red clearance a scenario wants declared but not waited on."""
        controller = SignalController(
            name="c",
            phases=(
                Phase("clear", 0.0, (PhaseState(_NORTH, "red"),)),
                Phase("go", 5.0, (PhaseState(_NORTH, "green"),)),
            ),
        )
        world = _World()

        controller.tick(world)
        controller.tick(world)

        assert controller.current_phase is not None
        assert controller.current_phase.name == "go"

    def test_a_zero_length_first_phase_is_shown_on_the_first_tick(
        self, junction: dict[int, MagicMock]
    ) -> None:
        """The first tick enters the cycle and passes the 0 s phase at once:
        it is not current, but it was shown on that tick."""
        controller = SignalController(
            name="c",
            phases=(
                Phase("flash", 0.0, (PhaseState(_NORTH, "red"),)),
                Phase("go", 5.0, (PhaseState(_NORTH, "green"),)),
            ),
        )
        world = _World()

        controller.tick(world)

        assert controller.current_phase is not None
        assert controller.current_phase.name == "go"
        assert controller.showed("flash")


class TestJumpingToAPhase:
    def test_the_named_phase_shows_at_once(
        self, junction: dict[int, MagicMock]
    ) -> None:
        controller, world = _cycle(), _World()
        controller.tick(world)

        assert controller.change_phase_to("ew_green", world) is True
        assert controller.current_phase is not None
        assert controller.current_phase.name == "ew_green"
        junction[_EAST].set_state.assert_called_with(_GREEN)

    def test_the_jumped_to_phase_gets_its_whole_duration(
        self, junction: dict[int, MagicMock]
    ) -> None:
        """Jumping restarts the clock rather than inheriting what was left."""
        controller, world = _cycle(), _World()
        _run_to(controller, world, 4.0)  # 1 s left of ns_green

        controller.change_phase_to("ns_green", world)
        _run_to(controller, world, 8.0)

        assert controller.current_phase is not None
        assert controller.current_phase.name == "ns_green"

    def test_the_cycle_carries_on_from_there(
        self, junction: dict[int, MagicMock]
    ) -> None:
        """A junction forced green does not thereby stay green.

        Holding it is a second decision; this one only says where to start.
        """
        controller, world = _cycle(), _World()
        controller.tick(world)
        controller.change_phase_to("ns_green", world)

        _run_to(controller, world, 6.0)
        assert controller.current_phase is not None
        assert controller.current_phase.name == "ns_amber"

    def test_an_unknown_phase_is_refused_and_changes_nothing(
        self, junction: dict[int, MagicMock], caplog: pytest.LogCaptureFixture
    ) -> None:
        controller, world = _cycle(), _World()
        controller.tick(world)

        with caplog.at_level("WARNING"):
            assert controller.change_phase_to("nonesuch", world) is False

        assert controller.current_phase is not None
        assert controller.current_phase.name == "ns_green"
        assert "no phase named 'nonesuch'" in caplog.text


class TestOffsetControllers:
    """A green wave: the corridor's junctions declared as offsets, not timed."""

    def test_a_referencing_controller_waits_out_its_delay(
        self, junction: dict[int, MagicMock]
    ) -> None:
        first = _cycle("first")
        second = SignalController(
            name="second",
            phases=(Phase("go", 5.0, (PhaseState(_EAST, "green"),)),),
            delay_seconds=3.0,
            reference=first,
        )
        world = _World()

        first.tick(world)
        second.tick(world)
        assert second.current_phase is None

        world.now = 2.5
        second.tick(world)
        assert second.current_phase is None

        world.now = 3.0
        second.tick(world)
        assert second.current_phase is not None

    def test_the_delay_is_measured_from_the_reference_not_from_the_run(
        self, junction: dict[int, MagicMock]
    ) -> None:
        """Which is the whole point: the corridor keeps its shape.

        A first junction that itself started late carries the offset along, so
        the wave does not collapse onto the run's start.
        """
        first = _cycle("first")
        second = SignalController(
            name="second",
            phases=(Phase("go", 5.0, (PhaseState(_EAST, "green"),)),),
            delay_seconds=3.0,
            reference=first,
        )
        world = _World()

        world.now = 100.0
        first.tick(world)
        second.tick(world)
        assert second.current_phase is None

        world.now = 103.0
        second.tick(world)
        assert second.current_phase is not None
        assert second.started_at == 103.0

    def test_a_controller_with_no_reference_starts_with_the_run(
        self, junction: dict[int, MagicMock]
    ) -> None:
        controller, world = _cycle(), _World()
        world.now = 42.0
        controller.tick(world)

        assert controller.started_at == 42.0


_TICK = 0.05
"""CARLA's usual fixed_delta_seconds."""


def _summed_clock(ticks: int) -> list[float]:
    """The clock as CARLA keeps it: a running sum of the tick, float error and all."""
    times, now = [], 0.0
    for _ in range(ticks):
        times.append(now)
        now += _TICK
    return times


class TestTheSummedClock:
    """Durations that are whole numbers of ticks end on the tick they should.

    ``elapsed_seconds`` is a running sum of 0.05, so ``now - started`` lands a
    hair below 1.0 often enough that a strict comparison held phases a tick
    long and let the cycle drift (#808).
    """

    def test_whole_tick_phases_hold_exactly_their_duration(
        self, junction: dict[int, MagicMock]
    ) -> None:
        controller = SignalController(
            name="c",
            phases=(
                Phase("a", 1.0, (PhaseState(_NORTH, "green"),)),
                Phase("b", 1.0, (PhaseState(_NORTH, "red"),)),
            ),
        )
        world = _World()
        changes: list[float] = []
        last: str | None = None
        for now in _summed_clock(int(20.0 / _TICK) + 1):
            world.now = now
            controller.tick(world)
            phase = controller.current_phase
            assert phase is not None
            if phase.name != last:
                changes.append(now)
                last = phase.name

        lengths = [round(b - a, 6) for a, b in zip(changes, changes[1:])]
        assert lengths == [1.0] * 20

    def test_a_whole_tick_delay_starts_on_its_tick(
        self, junction: dict[int, MagicMock]
    ) -> None:
        first = _cycle("first")
        second = SignalController(
            name="second",
            phases=(Phase("go", 5.0, (PhaseState(_EAST, "green"),)),),
            delay_seconds=0.3,
            reference=first,
        )
        world = _World()
        times = _summed_clock(20)
        # Start the reference on a tick whose sum carries float error, so
        # now - started comes out just below 0.3 six ticks later.
        start = 2
        assert times[start + 6] - times[start] < 0.3
        shown_at: float | None = None
        for now in times[start:]:
            world.now = now
            first.tick(world)
            second.tick(world)
            if second.current_phase is not None:
                shown_at = now
                break

        assert shown_at == times[start + 6]
        # Anchored to the schedule, not to the tick that noticed it (#935):
        # the summed clock's float error must not carry into the cycle.
        assert first.started_at == times[start]
        assert second.started_at == times[start] + 0.3


def _phase_starts(
    controllers: list[SignalController], seconds: float
) -> dict[str, list[tuple[float, str]]]:
    """Tick *controllers* on the summed 0.05 s clock; log each phase change."""
    world = _World()
    log: dict[str, list[tuple[float, str]]] = {c.name: [] for c in controllers}
    for now in _summed_clock(int(round(seconds / _TICK)) + 1):
        world.now = now
        for controller in controllers:
            controller.tick(world)
            phase = controller.current_phase
            if phase is None:  # a referencing controller still waiting
                continue
            entries = log[controller.name]
            if not entries or entries[-1][1] != phase.name:
                entries.append((now, phase.name))
    return log


class TestTheDeclaredSchedule:
    """Phase boundaries fall on the declared schedule, not on the tick (#935).

    Each boundary used to be re-anchored to the tick that noticed it, and only
    one phase could pass per tick, so a 0 s phase was shown for a tick, an
    off-grid duration was rounded up every phase, and offsets drifted.
    """

    def test_a_zero_second_phase_is_never_shown(
        self, junction: dict[int, MagicMock]
    ) -> None:
        controller = SignalController(
            name="j",
            phases=(
                Phase("green", 5.0, (PhaseState(_NORTH, "green"),)),
                Phase("all_red", 0.0, (PhaseState(_NORTH, "red"),)),
                Phase("red", 5.0, (PhaseState(_NORTH, "red"),)),
            ),
        )
        log = _phase_starts([controller], 40.0)["j"]

        assert "all_red" not in [name for _, name in log]
        greens = [now for now, name in log if name == "green"]
        assert greens == pytest.approx([0.0, 10.0, 20.0, 30.0, 40.0], abs=1e-6)

    def test_a_referenced_controller_keeps_its_offset(
        self, junction: dict[int, MagicMock]
    ) -> None:
        first = SignalController(
            name="A",
            phases=(
                Phase("g", 5.0, (PhaseState(_NORTH, "green"),)),
                Phase("clear", 0.0, (PhaseState(_NORTH, "red"),)),
                Phase("r", 5.0, (PhaseState(_NORTH, "red"),)),
            ),
        )
        second = SignalController(
            name="B",
            phases=(
                Phase("g", 5.0, (PhaseState(_EAST, "green"),)),
                Phase("r", 5.0, (PhaseState(_EAST, "red"),)),
            ),
            delay_seconds=2.0,
            reference=first,
        )
        log = _phase_starts([first, second], 410.0)
        a_greens = [now for now, name in log["A"] if name == "g"]
        b_greens = [now for now, name in log["B"] if name == "g"]

        assert len(a_greens) > 40 and len(b_greens) > 40
        for cycle in (0, 1, 12, 40):
            assert b_greens[cycle] - a_greens[cycle] == pytest.approx(2.0, abs=1e-6)
            assert a_greens[cycle] == pytest.approx(10.0 * cycle, abs=1e-6)

    def test_an_off_grid_duration_does_not_drift(
        self, junction: dict[int, MagicMock]
    ) -> None:
        controller = SignalController(
            name="c",
            phases=(
                Phase("g", 2.02, (PhaseState(_NORTH, "green"),)),
                Phase("r", 2.02, (PhaseState(_NORTH, "red"),)),
            ),
        )
        log = _phase_starts([controller], 120.0)["c"]
        greens = [now for now, name in log if name == "g"]

        # Each boundary shows on the first tick at or after its scheduled
        # time, so the error stays under one tick instead of accumulating.
        for cycle, shown in enumerate(greens):
            scheduled = cycle * 4.04
            assert scheduled - 1e-6 <= shown < scheduled + _TICK - 1e-6

    def test_a_jump_is_anchored_at_the_tick_it_happens(
        self, junction: dict[int, MagicMock]
    ) -> None:
        controller, world = _cycle(), _World()
        world.now = 0.0
        controller.tick(world)
        world.now = 1.23
        controller.tick(world)

        assert controller.change_phase_to("ew_green", world) is True
        world.now = 1.23 + 4.9
        controller.tick(world)
        assert controller.current_phase is not None
        assert controller.current_phase.name == "ew_green"
        world.now = 1.23 + 5.0
        controller.tick(world)
        assert controller.current_phase is not None
        assert controller.current_phase.name == "ns_green"

    def test_passed_over_phases_do_not_touch_the_lights(
        self, junction: dict[int, MagicMock]
    ) -> None:
        """Only the phase a tick ends in is applied."""
        controller = SignalController(
            name="c",
            phases=(
                Phase("clear", 0.0, (PhaseState(_NORTH, "yellow"),)),
                Phase("go", 5.0, (PhaseState(_NORTH, "green"),)),
            ),
        )
        controller.tick(_World())

        junction[_NORTH].set_state.assert_called_once_with(_GREEN)

    def test_an_all_zero_cycle_does_not_hang(
        self, junction: dict[int, MagicMock]
    ) -> None:
        """No schedule to keep, so it moves one phase per tick instead."""
        controller = SignalController(
            name="c",
            phases=(
                Phase("a", 0.0, (PhaseState(_NORTH, "green"),)),
                Phase("b", 0.0, (PhaseState(_NORTH, "red"),)),
            ),
        )
        world = _World()
        seen: list[str] = []
        for now in _summed_clock(4):
            world.now = now
            controller.tick(world)
            phase = controller.current_phase
            assert phase is not None
            seen.append(phase.name)

        assert seen == ["a", "b", "a", "b"]

    def test_a_long_gap_between_ticks_lands_on_the_schedule(
        self, junction: dict[int, MagicMock]
    ) -> None:
        controller, world = _cycle(), _World()
        controller.tick(world)
        # 1000 cycles of 13 s, then 7.5 s in: past ns_green and ns_amber
        # into all_red, two phases on from where the tick began.
        world.now = 13000.0 + 7.5
        controller.tick(world)

        assert controller.current_phase is not None
        assert controller.current_phase.name == "all_red"

    def test_a_long_gap_passes_every_phase_of_the_skipped_cycles(
        self, junction: dict[int, MagicMock]
    ) -> None:
        """A whole cycle skipped entered and left every phase (#2259)."""
        controller = SignalController(
            name="c",
            phases=(
                Phase("A", 10.0, (PhaseState(_NORTH, "green"),)),
                Phase("B", 0.0, (PhaseState(_NORTH, "yellow"),)),
                Phase("C", 10.0, (PhaseState(_NORTH, "red"),)),
            ),
        )
        world = _World()
        controller.tick(world)
        # One whole 20 s cycle, then 5 s back into A.
        world.now = 25.0
        controller.tick(world)

        assert controller.current_phase is not None
        assert controller.current_phase.name == "A"
        assert controller.showed("B")
        assert controller.showed("C")
        # Counted for that tick only.
        world.now = 26.0
        controller.tick(world)
        assert not controller.showed("B")
        assert not controller.showed("C")

    def test_a_cycle_shorter_than_a_tick_passes_its_flash_every_tick(
        self, junction: dict[int, MagicMock]
    ) -> None:
        """Every tick of 50 ms skips a whole 40 ms cycle, flash and all (#2259)."""
        controller = SignalController(
            name="c",
            phases=(
                Phase("A", 0.02, (PhaseState(_NORTH, "green"),)),
                Phase("flash", 0.0, (PhaseState(_NORTH, "yellow"),)),
                Phase("C", 0.02, (PhaseState(_NORTH, "red"),)),
            ),
        )
        world = _World()
        showed: list[bool] = []
        for now in _summed_clock(200):
            world.now = now
            controller.tick(world)
            showed.append(controller.showed("flash"))

        # The first tick only enters the cycle; every later one is 50 ms on.
        assert all(showed[1:])


class TestRefusedAtConstruction:
    """A non-finite duration or delay is refused when the controller is built (#934).

    NaN fails every comparison: a NaN duration would hold its phase for ever,
    and a NaN delay would never let the controller start.
    """

    @pytest.mark.parametrize("duration", [float("nan"), float("inf"), -1.0])
    def test_a_phase_duration(self, duration: float) -> None:
        with pytest.raises(ValueError, match="duration_seconds"):
            Phase("green", duration, (PhaseState(_NORTH, "green"),))

    @pytest.mark.parametrize("delay", [float("nan"), float("inf"), -1.0])
    def test_a_start_delay(self, delay: float) -> None:
        with pytest.raises(ValueError, match="delay_seconds"):
            SignalController(
                name="late",
                phases=(Phase("green", 5.0, (PhaseState(_NORTH, "green"),)),),
                delay_seconds=delay,
                reference=_cycle(),
            )

    def test_no_phases(self) -> None:
        # Its first tick would index into nothing (#2259).
        with pytest.raises(ValueError, match="no phases"):
            SignalController("x", ())

    def test_a_delay_without_a_reference_is_allowed(self) -> None:
        # build_controllers attaches the reference after construction.
        controller = SignalController(
            name="late",
            phases=(Phase("green", 5.0, (PhaseState(_NORTH, "green"),)),),
            delay_seconds=2.0,
        )
        assert controller.reference is None

    def test_a_zero_duration_passes_straight_through(self) -> None:
        assert Phase("all_red", 0.0, ()).duration_seconds == 0.0


class TestBuildingFromTheDocument:
    def test_the_declared_cycle_is_built_in_order(self) -> None:
        declared = [
            SignalControllerRef(
                name="crossing",
                phases=[
                    SignalPhaseRef(
                        name="ns_green",
                        duration_seconds=5.0,
                        states=[
                            SignalStateRef(
                                lanelet2_regulatory_element_id=_NORTH, state="green"
                            )
                        ],
                    ),
                    SignalPhaseRef(
                        name="ns_amber",
                        duration_seconds=2.0,
                        states=[
                            SignalStateRef(
                                lanelet2_regulatory_element_id=_NORTH, state="yellow"
                            )
                        ],
                    ),
                ],
            )
        ]

        (built,) = build_controllers(declared)

        assert built.name == "crossing"
        assert [p.name for p in built.phases] == ["ns_green", "ns_amber"]
        assert built.phases[1].duration_seconds == 2.0
        assert built.phases[0].states[0].state == "green"

    def test_a_reference_is_resolved_to_the_controller_it_names(self) -> None:
        declared = [
            SignalControllerRef(
                name="first",
                phases=[SignalPhaseRef(name="go", duration_seconds=5.0, states=[])],
            ),
            SignalControllerRef(
                name="second",
                phases=[SignalPhaseRef(name="go", duration_seconds=5.0, states=[])],
                delay_seconds=3.0,
                reference="first",
            ),
        ]

        first, second = build_controllers(declared)

        assert second.reference is first

    def test_a_reference_comes_before_the_controllers_offset_from_it(
        self, junction: dict[int, MagicMock]
    ) -> None:
        """Declared after the one offset from it, and still ticked first (#2699).

        The caller ticks the controllers in the order returned: a controller
        ticked before its reference has started would enter its cycle a tick
        late, its first phase unseen by a condition for that tick.
        """

        def spec(name: str, reference: "str | None" = None) -> SignalControllerRef:
            return SignalControllerRef(
                name=name,
                phases=[SignalPhaseRef(name="go", duration_seconds=5.0, states=[])],
                reference=reference,
            )

        declared = [
            spec("third", "second"),
            spec("free"),
            spec("second", "first"),
            spec("first"),
            spec("also_second", "first"),
        ]

        built = build_controllers(declared)

        assert [c.name for c in built] == [
            "first",
            "second",
            "third",
            "free",
            "also_second",
        ]
        world = _World()
        world.now = 10.0
        for controller in built:
            controller.tick(world)
        assert all(c.current_phase is not None for c in built)

    def test_a_loop_of_references_still_builds_every_controller(self) -> None:
        """The authoring checks reject a loop; building it must not hang."""
        declared = [
            SignalControllerRef(
                name=name,
                phases=[SignalPhaseRef(name="go", duration_seconds=5.0, states=[])],
                reference=reference,
            )
            for name, reference in (("a", "b"), ("b", "a"), ("c", None))
        ]

        built = build_controllers(declared)

        assert sorted(c.name for c in built) == ["a", "b", "c"]

    def test_an_unresolvable_reference_drops_the_offset_rather_than_the_run(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """The validator rejects this; reaching here means something bypassed it.

        A run that loses one junction's offset is better than one that will not
        start at all.
        """
        declared = [
            SignalControllerRef(
                name="only",
                phases=[SignalPhaseRef(name="go", duration_seconds=5.0, states=[])],
                delay_seconds=3.0,
                reference="nonesuch",
            )
        ]

        with caplog.at_level("WARNING"):
            (built,) = build_controllers(declared)

        assert built.reference is None
        assert "which no controller on this map declares" in caplog.text

    def test_the_document_and_the_runtime_agree_on_the_state_names(self) -> None:
        """Two lists, kept apart on purpose, pinned to each other here.

        The authoring package must not import CARLA and the runtime must not
        import the authoring package, so the words exist twice; this is what
        stops them drifting.
        """
        assert set(SIGNAL_STATE_NAMES) == set(STATE_NAMES)

    def test_the_older_cards_spelling_of_a_colour_still_works(self) -> None:
        """``Green`` is how the single-signal card spells it.

        A document that mixes the two spellings should not mean two different
        things, so the phase table takes either.
        """
        declared = [
            SignalControllerRef(
                name="c",
                phases=[
                    SignalPhaseRef(
                        name="go",
                        duration_seconds=5.0,
                        states=[
                            SignalStateRef(
                                lanelet2_regulatory_element_id=_NORTH, state="Green"
                            )
                        ],
                    )
                ],
            )
        ]

        (built,) = build_controllers(declared)

        assert built.phases[0].states[0].state == "green"


class TestUnresolvedSignals:
    def test_a_signal_the_map_does_not_have_is_warned_about(
        self, junction: dict[int, MagicMock], caplog: pytest.LogCaptureFixture
    ) -> None:
        """A phase naming a signal this map has not got is wrong every cycle."""
        controller = SignalController(
            name="c",
            phases=(Phase("go", 5.0, (PhaseState(9999, "green"),)),),
        )
        world = _World()

        with caplog.at_level("WARNING"):
            controller.tick(world)

        assert "does not resolve" in caplog.text
        assert "9999" in caplog.text

    def test_an_unknown_state_leaves_that_signal_alone(
        self, junction: dict[int, MagicMock], caplog: pytest.LogCaptureFixture
    ) -> None:
        controller = SignalController(
            name="c",
            phases=(
                Phase(
                    "go",
                    5.0,
                    (PhaseState(_NORTH, "chartreuse"), PhaseState(_EAST, "red")),
                ),
            ),
        )
        world = _World()

        with caplog.at_level("WARNING"):
            controller.tick(world)

        junction[_NORTH].set_state.assert_not_called()
        junction[_EAST].set_state.assert_called_once_with(_RED)
        assert "unknown state" in caplog.text


class TestAction:
    def test_it_shows_the_named_phase(self, junction: dict[int, MagicMock]) -> None:
        controller = _cycle()
        register_signal_controller(controller)
        world = _World()
        controller.tick(world)

        TrafficSignalControllerAction(controller="crossing", phase="ew_green").execute(
            world
        )

        assert controller.current_phase is not None
        assert controller.current_phase.name == "ew_green"

    def test_an_unknown_controller_is_warned_about_and_touches_nothing(
        self, junction: dict[int, MagicMock], caplog: pytest.LogCaptureFixture
    ) -> None:
        register_signal_controller(_cycle())

        with caplog.at_level("WARNING"):
            TrafficSignalControllerAction(
                controller="nonesuch", phase="ns_green"
            ).execute(_World())

        for light in junction.values():
            light.set_state.assert_not_called()
        assert "no controller named 'nonesuch'" in caplog.text

    def test_an_unknown_controller_is_warned_about_once_a_run(
        self, junction: dict[int, MagicMock], caplog: pytest.LogCaptureFixture
    ) -> None:
        """A repeating action looks the controller up on every tick: the log
        says it is missing once a run, not every tick (#2430, #4061)."""
        register_signal_controller(_cycle())
        action = TrafficSignalControllerAction(
            controller="nonesuch", phase="ns_green", once=False
        )

        def warnings() -> int:
            return sum("no controller named" in r.getMessage() for r in caplog.records)

        with caplog.at_level("WARNING"):
            for _ in range(3):
                action.execute(_World())
            assert warnings() == 1
            action.reset()
            action.execute(_World())
        assert warnings() == 2


class TestCondition:
    def test_it_holds_while_the_named_phase_is_showing(
        self, junction: dict[int, MagicMock]
    ) -> None:
        controller = _cycle()
        register_signal_controller(controller)
        world = _World()
        controller.tick(world)

        condition = TrafficSignalControllerCondition(
            controller="crossing", phase="ns_green", label="ns"
        )
        result = condition.check(world, 1.0)

        assert result is not None
        assert result.passed

    def test_another_phase_is_not_it(self, junction: dict[int, MagicMock]) -> None:
        controller = _cycle()
        register_signal_controller(controller)
        world = _World()
        controller.tick(world)

        condition = TrafficSignalControllerCondition(
            controller="crossing", phase="ew_green", label="ew"
        )
        assert condition.check(world, 1.0) is None

    def test_the_amber_is_a_phase_that_can_be_waited_for(
        self, junction: dict[int, MagicMock]
    ) -> None:
        """The reason the pair exists: an interval with a name.

        A single-signal check sees a colour; this sees the junction's own
        account of what it is doing, which is what "the ego faced an amber"
        actually means.
        """
        controller = _cycle()
        register_signal_controller(controller)
        world = _World()
        condition = TrafficSignalControllerCondition(
            controller="crossing", phase="ns_amber", label="amber"
        )

        _run_to(controller, world, 4.5)
        assert condition.check(world, 4.5) is None

        _run_to(controller, world, 5.0)
        assert condition.check(world, 5.0) is not None

    def test_a_passed_through_phase_fires_on_the_tick_it_passed(
        self, junction: dict[int, MagicMock]
    ) -> None:
        """A 0 s phase is never current, but waiting for it is not forever (#935)."""
        controller = SignalController(
            name="crossing",
            phases=(
                Phase("go", 5.0, (PhaseState(_NORTH, "green"),)),
                Phase("clear", 0.0, (PhaseState(_NORTH, "red"),)),
                Phase("stop", 5.0, (PhaseState(_NORTH, "red"),)),
            ),
        )
        register_signal_controller(controller)
        world = _World()
        clear = TrafficSignalControllerCondition(
            controller="crossing", phase="clear", label="clear"
        )
        go = TrafficSignalControllerCondition(
            controller="crossing", phase="go", label="go"
        )

        _run_to(controller, world, 4.5)
        assert clear.check(world, 4.5) is None

        _run_to(controller, world, 5.0)
        assert controller.current_phase is not None
        assert controller.current_phase.name == "stop"
        assert clear.check(world, 5.0) is not None
        # The phase the tick began in was shown already; it is not counted
        # again for the tick that ended it.
        assert go.check(world, 5.0) is None

        _run_to(controller, world, 5.5)
        assert clear.check(world, 5.5) is None

    def test_details_name_the_controller_and_the_phase(self) -> None:
        condition = TrafficSignalControllerCondition(
            controller="crossing", phase="ns_green", label="ns"
        )
        assert condition.get_details() == {
            "controller": "crossing",
            "phase": "ns_green",
        }


class TestWhyItDidNotFire:
    """A condition that never fires has to say which of the reasons it is.

    All of them return ``None`` -- an action treats any non-``None`` result as
    its trigger firing, so a failing result here would start the action this
    condition exists to hold back -- so the logs are the only thing that tells
    a mistyped name apart from a phase that simply has not come round.
    """

    def test_an_unknown_controller_is_reported_once_not_every_tick(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        condition = TrafficSignalControllerCondition(
            controller="nowhere", phase="go", label="nowhere"
        )
        world = _World()

        with caplog.at_level("WARNING"):
            for _ in range(5):
                assert condition.check(world, 1.0) is None

        assert caplog.text.count("no controller named 'nowhere'") == 1

    def test_a_cycle_that_has_not_started_is_silent(
        self, junction: dict[int, MagicMock], caplog: pytest.LogCaptureFixture
    ) -> None:
        """It is about to change by itself, which is not a fault to report."""
        first = _cycle("first")
        second = SignalController(
            name="second",
            phases=(Phase("go", 5.0, ()),),
            delay_seconds=3.0,
            reference=first,
        )
        register_signal_controller(second)
        world = _World()
        second.tick(world)

        condition = TrafficSignalControllerCondition(
            controller="second", phase="go", label="second"
        )

        with caplog.at_level("DEBUG"):
            assert condition.check(world, 1.0) is None

        assert caplog.text == ""

    def test_the_wrong_phase_names_the_one_that_is_showing(
        self, junction: dict[int, MagicMock], caplog: pytest.LogCaptureFixture
    ) -> None:
        """Debug rather than warning: on most ticks some other phase is up.

        That is an answer, not a fault.
        """
        controller = _cycle()
        register_signal_controller(controller)
        world = _World()
        controller.tick(world)

        condition = TrafficSignalControllerCondition(
            controller="crossing", phase="ew_green", label="ew"
        )

        with caplog.at_level("DEBUG"):
            assert condition.check(world, 1.0) is None

        assert "is in phase 'ns_green', not 'ew_green'" in caplog.text


class TestSignalGroupsAreResolvedAtBuild:
    """A phase names movements; the running controller deals in signals.

    Which signals a movement covers is the map's statement, so it is resolved
    once at build time rather than carried into the cycle.  What is under test
    here is that seam: a group becomes one state per member, a bare id still
    works beside it, and every way of naming nothing is survivable.
    """

    _NORTH_LANES = [_NORTH, 1003]

    @staticmethod
    def _groups() -> list[SignalGroupRef]:
        return [
            SignalGroupRef(
                name="ns",
                lanelet2_regulatory_element_ids=list(
                    TestSignalGroupsAreResolvedAtBuild._NORTH_LANES
                ),
                conflicts_with=["ew"],
            ),
            SignalGroupRef(name="ew", lanelet2_regulatory_element_ids=[_EAST]),
        ]

    @staticmethod
    def _declared(*states: SignalStateRef) -> list[SignalControllerRef]:
        return [
            SignalControllerRef(
                name="crossing",
                phases=[
                    SignalPhaseRef(
                        name="ns_green",
                        duration_seconds=5.0,
                        states=list(states),
                    )
                ],
            )
        ]

    def test_a_group_becomes_one_state_per_signal_it_covers(self) -> None:
        """Two lanes of one approach, written once."""
        (built,) = build_controllers(
            self._declared(SignalStateRef(group="ns", state="green")),
            self._groups(),
        )

        states = built.phases[0].states
        assert [s.lanelet2_regulatory_element_id for s in states] == self._NORTH_LANES
        assert {s.state for s in states} == {"green"}

    def test_the_group_it_came_from_is_kept_for_diagnostics(self) -> None:
        """So a warning can name the movement rather than send a reader to the map."""
        (built,) = build_controllers(
            self._declared(SignalStateRef(group="ns", state="green")),
            self._groups(),
        )

        assert {s.group for s in built.phases[0].states} == {"ns"}

    def test_a_bare_regulatory_element_still_works_beside_a_group(self) -> None:
        """The escape hatch: one light out of a movement, named directly."""
        (built,) = build_controllers(
            self._declared(
                SignalStateRef(group="ew", state="red"),
                SignalStateRef(lanelet2_regulatory_element_id=7, state="off"),
            ),
            self._groups(),
        )

        states = built.phases[0].states
        assert [
            (s.lanelet2_regulatory_element_id, s.state, s.group) for s in states
        ] == [(_EAST, "red", "ew"), (7, "off", None)]

    def test_a_document_with_no_groups_is_unchanged(self) -> None:
        """Everything written before groups existed keeps working untouched."""
        (built,) = build_controllers(
            self._declared(
                SignalStateRef(lanelet2_regulatory_element_id=_NORTH, state="green")
            )
        )

        assert built.phases[0].states == (PhaseState(_NORTH, "green"),)

    def test_a_group_state_is_lower_cased_like_a_bare_one(self) -> None:
        (built,) = build_controllers(
            self._declared(SignalStateRef(group="ns", state="Green")),
            self._groups(),
        )

        assert {s.state for s in built.phases[0].states} == {"green"}

    def test_an_undeclared_group_drops_the_movement_rather_than_the_run(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """The validator rejects it; reaching here means something bypassed it."""
        with caplog.at_level("WARNING"):
            (built,) = build_controllers(
                self._declared(
                    SignalStateRef(group="nowhere", state="green"),
                    SignalStateRef(group="ew", state="red"),
                ),
                self._groups(),
            )

        assert [s.lanelet2_regulatory_element_id for s in built.phases[0].states] == [
            _EAST
        ]
        assert "which this map does not declare" in caplog.text

    def test_a_state_naming_nothing_is_skipped_with_a_warning(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level("WARNING"):
            (built,) = build_controllers(
                self._declared(SignalStateRef(state="red")), self._groups()
            )

        assert built.phases[0].states == ()
        assert "naming neither a signal group nor a regulatory element" in caplog.text

    def test_a_state_naming_both_drives_the_group_and_says_so(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """The group is the movement the author was describing."""
        with caplog.at_level("WARNING"):
            (built,) = build_controllers(
                self._declared(
                    SignalStateRef(
                        group="ew", lanelet2_regulatory_element_id=7, state="green"
                    )
                ),
                self._groups(),
            )

        assert [s.lanelet2_regulatory_element_id for s in built.phases[0].states] == [
            _EAST
        ]
        assert "driving the group and ignoring the element" in caplog.text

    def test_a_group_that_drives_nothing_is_warned_about(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level("WARNING"):
            (built,) = build_controllers(
                self._declared(SignalStateRef(group="empty", state="green")),
                [SignalGroupRef(name="empty", lanelet2_regulatory_element_ids=[])],
            )

        assert built.phases[0].states == ()
        assert "which drives no signal" in caplog.text

    def test_a_duplicate_group_name_takes_the_last_declaration(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Not the union: driving both would be a movement nobody declared."""
        with caplog.at_level("WARNING"):
            (built,) = build_controllers(
                self._declared(SignalStateRef(group="ns", state="green")),
                [
                    SignalGroupRef(name="ns", lanelet2_regulatory_element_ids=[_NORTH]),
                    SignalGroupRef(name="ns", lanelet2_regulatory_element_ids=[1003]),
                ],
            )

        assert [s.lanelet2_regulatory_element_id for s in built.phases[0].states] == [
            1003
        ]
        assert "declared more than once" in caplog.text

    def test_an_unresolved_group_signal_is_named_by_its_movement(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A warning that says which movement is actionable; a bare id is a lookup."""
        controller = SignalController(
            name="crossing",
            phases=(Phase("ns_green", 5.0, (PhaseState(4242, "green", "ns"),)),),
        )

        def _none(world: object, lanelet2_id: int) -> list[MagicMock]:
            return []

        with patch(
            "autoware_carla_scenario.signals.controller"
            ".find_traffic_lights_for_lanelet2_id",
            _none,
        ):
            with caplog.at_level("WARNING"):
                controller.tick(_World())

        assert "4242 (group 'ns')" in caplog.text


class TestPaddedNamesResolve:
    """A name the validator accepted is a name the runtime finds (issue #1457).

    The validator compares signal names stripped and the runtime compares them
    exactly, so a hand-written ``"ns "`` or ``"go "`` used to validate clean and
    then drive no light.  Each test runs the whole way: the document read from
    its raw form, validated, compiled, built, registered and looked up.
    """

    @staticmethod
    def _document(
        *, group: str, controller: str, phase: str, card: tuple[str, str]
    ) -> ScenarioDocument:
        raw = new_document().model_dump(mode="json")
        raw["map"]["signal_groups"] = [
            {
                "name": group,
                "lanelet2_regulatory_element_ids": [_NORTH],
                "conflicts_with": ["ew"],
            },
            {"name": "ew", "lanelet2_regulatory_element_ids": [_EAST]},
        ]
        raw["map"]["traffic_signal_controllers"] = [
            {
                "name": controller,
                "phases": [
                    {
                        "name": "stop",
                        "duration_seconds": 5.0,
                        "states": [
                            {"group": "ns", "state": "red"},
                            {"group": "ew", "state": "red"},
                        ],
                    },
                    {
                        "name": phase,
                        "duration_seconds": 5.0,
                        "states": [
                            {"group": "ns", "state": "green"},
                            {"group": "ew", "state": "red"},
                        ],
                    },
                ],
            }
        ]
        params = {"controller": card[0], "signal_phase": card[1]}
        raw["actions"].append({"type": "traffic_signal_controller", "params": params})
        raw["assertions"]["pass_conditions"] = [
            {"type": "traffic_signal_controller", "params": params}
        ]
        document = ScenarioDocument.model_validate(raw)
        report = validate_document(document)
        assert report.ok, [f"{i.path}: {i.message}" for i in report.errors]
        return document

    @staticmethod
    def _register(document: ScenarioDocument) -> SignalController:
        (controller,) = build_controllers(
            document.map.traffic_signal_controllers, document.map.signal_groups
        )
        register_signal_controller(controller)
        return controller

    def test_a_padded_group_name_still_drives_its_lights(
        self, junction: dict[int, MagicMock], caplog: pytest.LogCaptureFixture
    ) -> None:
        """A group ``"ns "`` named ``ns`` by a phase is that group."""
        document = self._document(
            group="ns ", controller="crossing", phase="go", card=("crossing", "go")
        )

        with caplog.at_level("WARNING"):
            controller = self._register(document)
        assert "does not declare" not in caplog.text
        assert [
            (s.lanelet2_regulatory_element_id, s.group)
            for s in controller.phases[1].states
        ] == [(_NORTH, "ns"), (_EAST, "ew")]

        world = _World()
        controller.tick(world)
        assert controller.change_phase_to("go", world)
        junction[_NORTH].set_state.assert_called_with(_GREEN)

    def test_a_padded_controller_and_phase_in_a_card_are_found(
        self, junction: dict[int, MagicMock]
    ) -> None:
        """``controller: "crossing "``, ``signal_phase: "go "`` find the phase."""
        document = self._document(
            group="ns",
            controller=" crossing ",
            phase="go ",
            card=("crossing ", "go "),
        )
        controller = self._register(document)
        assert find_signal_controller("crossing") is controller

        compiled = compile_document(document)
        action = build_traffic_signal_controller_action(
            compiled.actions[-1], None, None, cast(Any, None)
        )
        condition = build_traffic_signal_controller_condition(
            compiled.pass_conditions[0], [], cast(Any, None)
        )

        world = _World()
        controller.tick(world)
        assert condition.check(world, 1.0) is None
        action.execute(world)
        assert controller.current_phase is not None
        assert controller.current_phase.name == "go"
        result = condition.check(world, 1.0)
        assert result is not None
        assert result.passed


class TestPhase0InTheInitPhase:
    """A controller shows its phase 0 from the init phase (#2450).

    So the wait for the ego and a policy's run-up see the junction the run
    starts from, frozen, rather than CARLA's own cycle frozen and thawed on
    arrival.  Only the lights: the cycle still starts on the run's first tick,
    on the documented schedule, and that tick does not set them again.
    """

    @staticmethod
    def _forget(junction: dict[int, MagicMock]) -> None:
        for light in junction.values():
            light.reset_mock()

    def test_prime_shows_phase_0_frozen_before_the_cycle_starts(
        self, junction: dict[int, MagicMock]
    ) -> None:
        controller, world = _cycle(), _World()

        controller.prime(world)

        junction[_NORTH].set_state.assert_called_once_with(_GREEN)
        junction[_EAST].set_state.assert_called_once_with(_RED)
        junction[_NORTH].freeze.assert_called_with(True)
        junction[_EAST].freeze.assert_called_with(True)
        # The schedule has not started: that is the first tick's.
        assert controller.current_phase is None
        assert controller.started_at is None

    def test_the_first_tick_starts_the_cycle_without_setting_the_lights_again(
        self, junction: dict[int, MagicMock]
    ) -> None:
        """Whatever changed a light since -- an init or untriggered
        ``traffic_signal`` card -- stands until the next phase change."""
        controller, world = _cycle(), _World()
        controller.prime(world)
        self._forget(junction)

        world.now = 30.0  # the wait for the ego, the run-up
        controller.tick(world)

        assert controller.current_phase is not None
        assert controller.current_phase.name == "ns_green"
        junction[_NORTH].set_state.assert_not_called()
        junction[_EAST].set_state.assert_not_called()

        world.now = 34.5
        controller.tick(world)
        junction[_NORTH].set_state.assert_not_called()

        world.now = 35.0
        controller.tick(world)
        junction[_NORTH].set_state.assert_called_once_with(_YELLOW)

    def test_the_schedule_starts_on_the_first_tick_not_at_the_prime(
        self, junction: dict[int, MagicMock]
    ) -> None:
        """Phase 0 lasts its declared duration from the run's start, however
        long the init phase and the warm-up took."""
        primed, plain = _cycle("primed"), _cycle("plain")
        world = _World()
        primed.prime(world)

        world.now = 100.0
        starts_primed: list[tuple[float, str]] = []
        starts_plain: list[tuple[float, str]] = []
        while world.now <= 130.0 + 1e-9:
            for controller, starts in ((primed, starts_primed), (plain, starts_plain)):
                controller.tick(world)
                phase = controller.current_phase
                assert phase is not None
                if not starts or starts[-1][1] != phase.name:
                    starts.append((world.now, phase.name))
            world.now = round(world.now + 0.5, 6)

        assert primed.started_at == 100.0
        assert starts_primed == starts_plain
        assert starts_primed[:3] == [
            (100.0, "ns_green"),
            (105.0, "ns_amber"),
            (107.0, "all_red"),
        ]

    def test_a_zero_second_phase_0_hands_over_on_the_first_tick(
        self, junction: dict[int, MagicMock]
    ) -> None:
        controller = SignalController(
            name="flash",
            phases=(
                Phase("clear", 0.0, (PhaseState(_NORTH, "red"),)),
                Phase("go", 5.0, (PhaseState(_NORTH, "green"),)),
            ),
        )
        world = _World()
        controller.prime(world)
        junction[_NORTH].set_state.assert_called_once_with(_RED)

        controller.tick(world)

        assert controller.current_phase is not None
        assert controller.current_phase.name == "go"
        junction[_NORTH].set_state.assert_called_with(_GREEN)

    def test_a_running_controller_is_not_primed_again(
        self, junction: dict[int, MagicMock]
    ) -> None:
        controller, world = _cycle(), _World()
        _run_to(controller, world, 6.0)
        self._forget(junction)

        controller.prime(world)

        junction[_NORTH].set_state.assert_not_called()
        assert controller.current_phase is not None
        assert controller.current_phase.name == "ns_amber"

    def test_a_jump_after_the_prime_still_sets_the_lights(
        self, junction: dict[int, MagicMock]
    ) -> None:
        controller, world = _cycle(), _World()
        controller.prime(world)
        self._forget(junction)

        assert controller.change_phase_to("ew_green", world)
        junction[_EAST].set_state.assert_called_once_with(_GREEN)

    def test_a_delayed_controller_is_not_primed(
        self, junction: dict[int, MagicMock]
    ) -> None:
        """Its lights are CARLA's until its delay is over."""
        first = _cycle("first")
        second = SignalController(
            name="second",
            phases=(Phase("go", 5.0, (PhaseState(_EAST, "green"),)),),
            delay_seconds=3.0,
            reference=first,
        )
        world = _World()
        first.prime(world)
        self._forget(junction)

        second.prime(world)

        junction[_EAST].set_state.assert_not_called()

        first.tick(world)
        world.now = 3.0
        second.tick(world)
        junction[_EAST].set_state.assert_called_once_with(_GREEN)

    def test_a_controller_offset_by_nothing_is_primed(
        self, junction: dict[int, MagicMock]
    ) -> None:
        first = _cycle("first")
        second = SignalController(
            name="second",
            phases=(Phase("go", 5.0, (PhaseState(_EAST, "green"),)),),
            delay_seconds=0.0,
            reference=first,
        )
        world = _World()

        first.prime(world)
        self._forget(junction)
        second.prime(world)
        junction[_EAST].set_state.assert_called_once_with(_GREEN)
        self._forget(junction)

        first.tick(world)
        second.tick(world)
        assert second.current_phase is not None
        junction[_EAST].set_state.assert_not_called()

    def test_a_loop_of_references_is_not_primed(
        self, junction: dict[int, MagicMock]
    ) -> None:
        """The validator rejects one; the walk is bounded should one get by."""
        first = _cycle("first")
        second = _cycle("second")
        first.reference, second.reference = second, first

        first.prime(_World())

        junction[_NORTH].set_state.assert_not_called()


class TestAJumpInTheInitPhase:
    """A *Set Junction Phase* card in the init phase is a prime of its phase (#2805).

    It sets the lights; the cycle starts in that phase on the run's first tick,
    for its full duration, so the wait for the ego is not counted against it.
    """

    def test_the_wait_is_not_spent_in_the_jumped_phase(
        self, junction: dict[int, MagicMock]
    ) -> None:
        controller, world = _cycle(), _World()
        world.now = 10.0
        controller.prime(world)
        assert controller.change_phase_to("ew_green", world) is True
        junction[_EAST].set_state.assert_called_with(_GREEN)
        assert controller.current_phase is None
        assert controller.started_at is None
        for light in junction.values():
            light.reset_mock()

        # Longer than a whole cycle (13 s): the wait for the ego, the run-up.
        world.now = 40.0
        controller.tick(world)

        assert controller.current_phase is not None
        assert controller.current_phase.name == "ew_green"
        assert controller.started_at == 40.0
        assert [p.name for p in controller.phases if controller.showed(p.name)] == [
            "ew_green"
        ]
        # Shown since the init phase: the first tick does not set it again.
        junction[_NORTH].set_state.assert_not_called()
        junction[_EAST].set_state.assert_not_called()

        world.now = 44.9
        controller.tick(world)
        assert controller.current_phase.name == "ew_green"
        world.now = 45.0
        controller.tick(world)
        assert controller.current_phase.name == "ns_green"
        junction[_NORTH].set_state.assert_called_once_with(_GREEN)

    def test_the_prime_after_it_keeps_the_jumped_phase(
        self, junction: dict[int, MagicMock]
    ) -> None:
        controller, world = _cycle(), _World()
        controller.change_phase_to("ew_green", world)
        junction[_NORTH].reset_mock()

        controller.prime(world)
        junction[_NORTH].set_state.assert_not_called()

        controller.tick(world)
        assert controller.current_phase is not None
        assert controller.current_phase.name == "ew_green"

    def test_a_controller_offset_from_it_counts_from_the_run(
        self, junction: dict[int, MagicMock]
    ) -> None:
        first = _cycle("first")
        second = SignalController(
            name="second",
            phases=(Phase("go", 5.0, (PhaseState(_EAST, "green"),)),),
            delay_seconds=3.0,
            reference=first,
        )
        world = _World()
        first.change_phase_to("ew_green", world)

        world.now = 50.0
        first.tick(world)
        second.tick(world)
        assert first.started_at == 50.0
        assert second.current_phase is None

        world.now = 52.5
        first.tick(world)
        second.tick(world)
        assert second.current_phase is None
        world.now = 53.0
        first.tick(world)
        second.tick(world)
        assert second.started_at == 53.0

    def test_a_delayed_controller_jumped_in_the_init_phase_starts_with_the_run(
        self, junction: dict[int, MagicMock]
    ) -> None:
        """As a jump during the run starts it at once, delay or not."""
        first = _cycle("first")
        second = SignalController(
            name="second",
            phases=(
                Phase("go", 5.0, (PhaseState(_EAST, "green"),)),
                Phase("stop", 5.0, (PhaseState(_EAST, "red"),)),
            ),
            delay_seconds=30.0,
            reference=first,
        )
        world = _World()
        second.change_phase_to("stop", world)
        junction[_EAST].set_state.assert_called_once_with(_RED)

        world.now = 20.0
        first.tick(world)
        junction[_EAST].reset_mock()
        second.tick(world)
        assert second.current_phase is not None
        assert second.current_phase.name == "stop"
        assert second.started_at == 20.0
        junction[_EAST].set_state.assert_not_called()

    def test_a_jump_during_the_run_is_anchored_at_the_jump(
        self, junction: dict[int, MagicMock]
    ) -> None:
        """Before its delay is over too: the run has started."""
        first = _cycle("first")
        second = SignalController(
            name="second",
            phases=(
                Phase("go", 5.0, (PhaseState(_EAST, "green"),)),
                Phase("stop", 5.0, (PhaseState(_EAST, "red"),)),
            ),
            delay_seconds=30.0,
            reference=first,
        )
        world = _World()
        first.tick(world)
        second.tick(world)
        assert second.current_phase is None

        world.now = 2.0
        assert second.change_phase_to("stop", world)
        assert second.current_phase is not None
        assert second.current_phase.name == "stop"
        assert second.started_at == 2.0


def _go_clear_stop(go_seconds: float = 10.0) -> SignalController:
    """The issue's controller: ``go``, a 0 s ``clear``, then ``stop`` (#4258)."""
    return SignalController(
        name="crossing",
        phases=(
            Phase("go", go_seconds, (PhaseState(_NORTH, "green"),)),
            Phase("clear", 0.0, (PhaseState(_NORTH, "yellow"),)),
            Phase("stop", 10.0, (PhaseState(_NORTH, "red"),)),
        ),
    )


def _run_loop(
    controller: SignalController,
    world: _World,
    condition: TrafficSignalControllerCondition,
    until: float,
    *,
    pre_tick: tuple[TrafficSignalControllerAction, ...] = (),
    post_tick: tuple[TrafficSignalControllerAction, ...] = (),
) -> list[tuple[str, float]]:
    """Run the runner's tick loop at 0.5 s, and say where *condition* fired.

    In ``ScenarioRunner``'s order: the pre-tick actions, then the pre-tick
    callbacks (the controller's tick), the world's tick, then the post-tick
    actions and the pass conditions.  *condition* is read where a condition is
    read: ahead of the pre-tick actions (``"pre"``, as a pre-tick action's
    trigger the actions before it see) and after the post-tick actions
    (``"post"``, as a pass condition).  Returns the reads that fired.
    """
    fired: list[tuple[str, float]] = []
    while world.now <= until + 1e-9:
        pre_tick_elapsed = world.now
        if condition.check(cast(Any, world), pre_tick_elapsed) is not None:
            fired.append(("pre", pre_tick_elapsed))
        for action in pre_tick:
            action.tick(cast(Any, world), pre_tick_elapsed)
        controller.tick(cast(Any, world))
        world.now = round(world.now + 0.5, 6)
        elapsed = world.now
        for action in post_tick:
            action.tick(cast(Any, world), elapsed)
        if condition.check(cast(Any, world), elapsed) is not None:
            fired.append(("post", elapsed))
    return fired


def _jump(phase: str, at: float, timing: TickTiming) -> TrafficSignalControllerAction:
    return TrafficSignalControllerAction(
        controller="crossing",
        phase=phase,
        condition=ElapsedTimeCondition(at, label="at"),
        timing=timing,
        label="jump",
    )


class TestARunTimeJumpIsShownOnce:
    """A run-time jump's phase counts as shown on the tick it lands, once (#4258).

    A pre-tick action's jump lands ahead of the controller's tick, which
    leaves a 0 s phase at once; it is counted for the same reads as a 0 s
    phase the cycle passes -- the pass conditions after that tick and the
    pre-tick triggers of the next one -- and for no others.
    """

    def test_a_phase_the_cycle_passes_is_read_once(
        self, junction: dict[int, MagicMock]
    ) -> None:
        """The reference: what #935 gives a 0 s phase the schedule passes."""
        controller = _go_clear_stop(go_seconds=2.0)
        register_signal_controller(controller)
        clear = TrafficSignalControllerCondition(
            controller="crossing", phase="clear", label="clear"
        )

        fired = _run_loop(controller, _World(), clear, 5.0)

        # The tick that began at 2.0 passed it.
        assert fired == [("post", 2.5), ("pre", 2.5)]

    def test_a_pre_tick_jump_to_a_0_s_phase_fires_once(
        self, junction: dict[int, MagicMock]
    ) -> None:
        """The issue's case: it used to fire never."""
        controller = _go_clear_stop()
        register_signal_controller(controller)
        clear = TrafficSignalControllerCondition(
            controller="crossing", phase="clear", label="clear"
        )
        world = _World()

        fired = _run_loop(
            controller,
            world,
            clear,
            5.0,
            pre_tick=(_jump("clear", 1.5, TickTiming.PRE_TICK),),
        )

        # The tick that began at 1.5 jumped and left it: the reads after it,
        # until the next tick, see it -- as for a phase the cycle passes.
        assert fired == [("post", 2.0), ("pre", 2.0)]
        assert controller.current_phase is not None
        assert controller.current_phase.name == "stop"

    def test_a_post_tick_jump_to_a_0_s_phase_fires_once(
        self, junction: dict[int, MagicMock]
    ) -> None:
        """It is the current phase until the next tick, which does not count
        it again on leaving it."""
        controller = _go_clear_stop()
        register_signal_controller(controller)
        clear = TrafficSignalControllerCondition(
            controller="crossing", phase="clear", label="clear"
        )

        fired = _run_loop(
            controller,
            _World(),
            clear,
            5.0,
            post_tick=(_jump("clear", 1.5, TickTiming.POST_TICK),),
        )

        assert fired == [("post", 1.5), ("pre", 1.5)]

    @pytest.mark.parametrize("timing", [TickTiming.PRE_TICK, TickTiming.POST_TICK])
    def test_a_jump_to_a_longer_phase_is_shown_by_being_current(
        self, junction: dict[int, MagicMock], timing: TickTiming
    ) -> None:
        """Not counted as passed too, and not when the cycle leaves it later."""
        controller = _go_clear_stop()
        register_signal_controller(controller)
        stop = TrafficSignalControllerCondition(
            controller="crossing", phase="stop", label="stop"
        )
        action = _jump("stop", 1.5, timing)
        world = _World()
        pre = (action,) if timing is TickTiming.PRE_TICK else ()
        post = (action,) if timing is TickTiming.POST_TICK else ()

        _run_loop(controller, world, stop, 2.0, pre_tick=pre, post_tick=post)
        assert controller.current_phase is not None
        assert controller.current_phase.name == "stop"
        assert controller._passed == []

        # 10 s from the jump at 1.5, the cycle moves on to "go": "stop" was
        # shown all along, so the tick that leaves it does not count it.
        fired = _run_loop(controller, world, stop, 12.0, pre_tick=pre, post_tick=post)
        assert fired[-1] == ("pre", 11.5)
        assert controller.current_phase.name == "go"
        assert not controller.showed("stop")

    def test_a_jump_is_counted_on_its_own_tick_only(
        self, junction: dict[int, MagicMock]
    ) -> None:
        """The tick after the landing tick does not count it again."""
        controller = _go_clear_stop()
        world = _World()
        controller.tick(world)
        world.now = 1.0
        assert controller.change_phase_to("clear", world)
        controller.tick(world)
        assert controller.showed("clear")

        world.now = 1.5
        controller.tick(world)
        assert not controller.showed("clear")

    def test_of_two_pre_tick_jumps_in_one_tick_only_the_last_counts(
        self, junction: dict[int, MagicMock]
    ) -> None:
        """The first jump's phase was current only between the two jumps."""
        controller = SignalController(
            name="crossing",
            phases=(
                Phase("go", 10.0, (PhaseState(_NORTH, "green"),)),
                Phase("clear", 0.0, (PhaseState(_NORTH, "yellow"),)),
                Phase("flash", 0.0, (PhaseState(_NORTH, "off"),)),
                Phase("stop", 10.0, (PhaseState(_NORTH, "red"),)),
            ),
        )
        world = _World()
        controller.tick(world)
        world.now = 1.0
        assert controller.change_phase_to("clear", world)
        assert controller.change_phase_to("flash", world)
        controller.tick(world)

        assert controller.current_phase is not None
        assert controller.current_phase.name == "stop"
        assert controller.showed("flash")
        assert not controller.showed("clear")

    def test_a_post_tick_jump_is_not_counted_by_the_next_tick(
        self, junction: dict[int, MagicMock]
    ) -> None:
        controller = _go_clear_stop()
        world = _World()
        controller.tick(world)
        world.now = 1.0
        assert controller.change_phase_to("clear", world, pre_tick=False)
        assert controller.showed("clear")
        controller.tick(world)
        assert controller.current_phase is not None
        assert controller.current_phase.name == "stop"
        assert not controller.showed("clear")

    def test_a_jump_in_an_all_zero_cycle_is_counted(
        self, junction: dict[int, MagicMock]
    ) -> None:
        """The cycle that moves one phase a tick leaves the jumped one at once."""
        controller = SignalController(
            name="crossing",
            phases=(
                Phase("a", 0.0, (PhaseState(_NORTH, "green"),)),
                Phase("b", 0.0, (PhaseState(_NORTH, "red"),)),
                Phase("c", 0.0, (PhaseState(_NORTH, "yellow"),)),
            ),
        )
        world = _World()
        controller.tick(world)
        world.now = 0.5
        assert controller.change_phase_to("b", world)
        controller.tick(world)

        assert controller.current_phase is not None
        assert controller.current_phase.name == "c"
        assert controller.showed("b")
        assert not controller.showed("a")

    def test_the_lights_end_the_tick_in_the_phase_after_it(
        self, junction: dict[int, MagicMock]
    ) -> None:
        """Counted, but passed over like a 0 s phase the cycle passes: the
        phase the tick ends in sets the lights last."""
        controller = _go_clear_stop()
        world = _World()
        controller.tick(world)
        north = junction[_NORTH]
        north.set_state.reset_mock()

        world.now = 1.5
        controller.change_phase_to("clear", world)
        controller.tick(world)

        assert north.set_state.call_args_list[-1].args == (_RED,)

    def test_a_signal_the_next_phase_leaves_out_keeps_the_jumped_colour(
        self, junction: dict[int, MagicMock]
    ) -> None:
        """Unlike a 0 s phase the cycle passes, which sets no light."""
        controller = SignalController(
            name="crossing",
            phases=(
                Phase("go", 10.0, (PhaseState(_NORTH, "green"),)),
                Phase("clear", 0.0, (PhaseState(_EAST, "yellow"),)),
                Phase("stop", 10.0, (PhaseState(_NORTH, "red"),)),
            ),
        )
        world = _World()
        controller.tick(world)
        east = junction[_EAST]
        east.set_state.assert_not_called()

        world.now = 1.5
        controller.change_phase_to("clear", world)
        controller.tick(world)

        assert controller.current_phase is not None
        assert controller.current_phase.name == "stop"
        assert east.set_state.call_args_list[-1].args == (_YELLOW,)


class TestCardsOnControlledLights:
    """An init or untriggered ``traffic_signal`` card on a light a controller
    drives lasts only until the next phase change, and is warned about (#2450).
    """

    _WARNING = "next phase change"

    @staticmethod
    def _warnings(card: dict[str, Any]) -> list[str]:
        raw = new_document().model_dump(mode="json")
        raw["map"]["signal_groups"] = [
            {
                "name": "ns",
                "lanelet2_regulatory_element_ids": [_NORTH, 1003],
                "conflicts_with": ["ew"],
            },
            {"name": "ew", "lanelet2_regulatory_element_ids": [_EAST]},
        ]
        raw["map"]["traffic_signal_controllers"] = [
            {
                "name": "crossing",
                "phases": [
                    {
                        "name": "ns_green",
                        "duration_seconds": 5.0,
                        "states": [
                            {"group": "ns", "state": "green"},
                            {"group": "ew", "state": "red"},
                        ],
                    }
                ],
            }
        ]
        raw["actions"].append(card)
        report = validate_document(ScenarioDocument.model_validate(raw))
        assert report.ok, [f"{i.path}: {i.message}" for i in report.errors]
        return [f"{i.path}: {i.message}" for i in report.warnings]

    @staticmethod
    def _card(
        ids: "list[int] | None", *, phase: str = "pre_tick", triggered: bool = False
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"state": "Red", "target": "all"}
        if ids is not None:
            params = {
                "state": "Red",
                "target": "ids",
                "lanelet2_traffic_light_ids": ids,
            }
        card: dict[str, Any] = {
            "type": "traffic_signal",
            "phase": phase,
            "params": params,
        }
        if triggered:
            card["trigger"] = {
                "type": "elapsed_time",
                "params": {"duration_seconds": 1.0},
            }
        return card

    def _hits(self, card: dict[str, Any]) -> list[str]:
        return [w for w in self._warnings(card) if self._WARNING in w]

    def test_an_init_card_on_a_grouped_light_is_warned_about(self) -> None:
        (warning,) = self._hits(self._card([1003], phase="init"))
        assert "initialization phase" in warning
        assert "1003" in warning
        assert "'crossing'" in warning
        assert warning.startswith("actions[")
        assert ".lanelet2_traffic_light_ids:" in warning

    def test_an_untriggered_card_on_a_controlled_light_is_warned_about(
        self,
    ) -> None:
        (warning,) = self._hits(self._card([_EAST, 4242]))
        assert "no trigger" in warning
        assert str(_EAST) in warning
        assert "4242" not in warning

    def test_an_untriggered_card_on_every_light_is_warned_about(self) -> None:
        (warning,) = self._hits(self._card(None))
        assert ".target:" in warning

    def test_a_triggered_card_is_not(self) -> None:
        assert self._hits(self._card([_NORTH], triggered=True)) == []

    def test_a_card_on_a_light_no_controller_drives_is_not(self) -> None:
        assert self._hits(self._card([4242], phase="init")) == []


class TestRefusedNumbers:
    """A bool, a string and an int too big for a float are no duration or
    delay: True was taken as 1 s, the others raised a TypeError or an
    OverflowError naming nothing (#3309)."""

    @pytest.mark.parametrize(
        ("value", "problem"),
        [
            (True, "a number"),
            (False, "a number"),
            ("5", "a number"),
            pytest.param(10**400, "finite", id="10**400"),
            (float("nan"), "finite"),
            (float("inf"), "finite"),
        ],
    )
    def test_a_phase_duration_that_is_no_finite_number_is_refused(
        self, value: object, problem: str
    ) -> None:
        with pytest.raises(
            ValueError, match=f"^phase duration_seconds must be {problem}"
        ):
            Phase("p", value, ())  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        ("value", "problem"),
        [
            (True, "a number"),
            ("5", "a number"),
            pytest.param(10**400, "finite", id="10**400"),
            (float("nan"), "finite"),
        ],
    )
    def test_a_delay_that_is_no_finite_number_is_refused(
        self, value: object, problem: str
    ) -> None:
        with pytest.raises(ValueError, match=f"^delay_seconds must be {problem}"):
            SignalController(
                name="c",
                phases=(Phase("go", 5.0, (PhaseState(_EAST, "green"),)),),
                delay_seconds=value,  # type: ignore[arg-type]
            )

    def test_negative_numbers_are_still_refused(self) -> None:
        with pytest.raises(ValueError, match=r"finite and not negative \(got -1\)"):
            Phase("p", -1, ())
        with pytest.raises(ValueError, match=r"finite and not negative \(got -1\)"):
            SignalController(
                name="c",
                phases=(Phase("go", 5.0, (PhaseState(_EAST, "green"),)),),
                delay_seconds=-1,
            )

    def test_numbers_are_stored_as_floats(self) -> None:
        phase = Phase("p", 5, ())
        assert phase.duration_seconds == 5.0
        assert type(phase.duration_seconds) is float
        controller = SignalController(name="c", phases=(phase,), delay_seconds=3)
        assert type(controller.delay_seconds) is float
        assert controller.delay_seconds == 3.0


class _ColourLight:
    """A light that remembers the colour it was last set to, or ``None``."""

    def __init__(self) -> None:
        self.state: "carla.TrafficLightState | None" = None

    def set_state(self, state: "carla.TrafficLightState") -> None:
        self.state = state

    def freeze(self, frozen: bool) -> None:
        pass


#: The groups of the cross-check below: one of two signals, two of one.
_CROSS_GROUPS = {"a": [1, 2], "b": [3], "c": [4]}


def _random_crossing(rng: Any) -> ScenarioDocument:
    """One controller over three groups, with random conflicts, and phases
    that each state some of the groups -- often not all of them."""
    pairs = [("a", "b"), ("a", "c"), ("b", "c")]
    conflicts: dict[str, list[str]] = {name: [] for name in _CROSS_GROUPS}
    for first, second in pairs:
        if rng.random() < 0.6:
            conflicts[first].append(second)
    document = new_document()
    document.map.signal_groups = [
        SignalGroupRef(
            name=name,
            lanelet2_regulatory_element_ids=ids,
            conflicts_with=conflicts[name],
        )
        for name, ids in _CROSS_GROUPS.items()
    ]
    phases = []
    for index in range(rng.randint(1, 4)):
        named = rng.sample(sorted(_CROSS_GROUPS), rng.randint(0, 3))
        phases.append(
            SignalPhaseRef(
                name=f"p{index}",
                duration_seconds=rng.choice([0.0, 1.0, 1.0, 2.0]),
                states=[
                    SignalStateRef(
                        group=group, state=rng.choice(["green", "yellow", "red", "off"])
                    )
                    for group in named
                ],
            )
        )
    document.map.traffic_signal_controllers = [
        SignalControllerRef(name="crossing", phases=phases)
    ]
    return document


def _shown_conflicts(
    document: ScenarioDocument,
) -> tuple[bool, set[str]]:
    """Run *document*'s controller on fake lights for three cycles.

    Returns whether the junction ever showed two crossing groups green or
    amber together, and the phases it did so in.
    """
    lights = {
        signal: _ColourLight() for ids in _CROSS_GROUPS.values() for signal in ids
    }
    permissive = {_GREEN, _YELLOW}
    crossing = [
        (group.name, other)
        for group in document.map.signal_groups
        for other in group.conflicts_with
    ]

    def find(world: object, lanelet2_id: int) -> list[_ColourLight]:
        return [lights[lanelet2_id]] if lanelet2_id in lights else []

    def through(name: str) -> bool:
        return any(lights[s].state in permissive for s in _CROSS_GROUPS[name])

    seen: set[str] = set()
    with patch(
        "autoware_carla_scenario.signals.controller"
        ".find_traffic_lights_for_lanelet2_id",
        find,
    ):
        (controller,) = build_controllers(
            document.map.traffic_signal_controllers, document.map.signal_groups
        )
        world = _World()

        def sample(phase: str) -> None:
            if any(through(first) and through(second) for first, second in crossing):
                seen.add(phase)

        controller.prime(cast(Any, world))
        sample(controller.phases[0].name)
        cycle = sum(phase.duration_seconds for phase in controller.phases)
        ticks = (
            int(3 * cycle / 0.5) + 2 if cycle > 0 else 3 * len(controller.phases) + 2
        )
        for _ in range(ticks):
            controller.tick(cast(Any, world))
            current = controller.current_phase
            assert current is not None
            sample(current.name)
            world.now = round(world.now + 0.5, 6)
    return bool(seen), seen


@pytest.mark.parametrize("seed", range(5))
def test_the_validator_refuses_what_the_junction_shows(seed: int) -> None:
    """The conflict check against the running controller (#4257).

    Every table whose junction shows two crossing groups through together is
    refused, and every conflict refused for a colour an earlier phase left
    behind is one the junction does show, in that phase.
    """
    import random

    rng = random.Random(4257 + seed)
    for _ in range(80):
        document = _random_crossing(rng)
        errors = [
            issue
            for issue in validate_document(document).errors
            if "movements as crossing" in issue.message
        ]
        shown, phases = _shown_conflicts(document)
        if shown:
            assert errors, document.map.model_dump()
        for issue in errors:
            if "a phase sets only the signals it states" not in issue.message:
                continue
            phase = issue.message.split("'")[1]
            assert phase in phases, (issue.message, document.map.model_dump())
