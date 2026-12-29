"""Actions that command the same control domain of an entity conflict.

OpenSCENARIO's control domains (longitudinal, lateral, lighting, animation):
an action takes the ones it commands as it fires, and one fired to command a
domain another action holds raises :class:`ControlConflictError` instead of
commanding anything.
"""

from __future__ import annotations

from typing import Any, Optional

import pytest

from autoware_carla_scenario.action_state import ActionState
from autoware_carla_scenario.actions.base import BaseAction, control_holder
from autoware_carla_scenario.conditions.base import BaseCondition, ScenarioResult
from autoware_carla_scenario.control_domain import (
    MOVEMENT,
    ControlConflictError,
    ControlDomain,
)

LON = ControlDomain.LONGITUDINAL
LAT = ControlDomain.LATERAL


class _Switch(BaseCondition):
    """Satisfied while it is on."""

    def __init__(self, on: bool = False) -> None:
        super().__init__(label="switch")
        self.on = on

    def check(self, world: object, elapsed: float) -> Optional[ScenarioResult]:
        if not self.on:
            return None
        return ScenarioResult(passed=True, message="on", elapsed_seconds=elapsed)


class _Command(BaseAction):
    """An action commanding *domains* of *entity*; it runs on until *until*
    is on, if it has one."""

    def __init__(
        self,
        label: str,
        domains: tuple[ControlDomain, ...],
        entity: str = "npc",
        until: Optional[_Switch] = None,
        once: bool = True,
        overrides: bool = False,
    ) -> None:
        super().__init__(label=label, until=until, once=once, overrides=overrides)
        self.entity = entity
        self.domains = domains
        self.executed = 0

    def _control_claims(self) -> list[tuple[str, ControlDomain]]:
        return [(self.entity, domain) for domain in self.domains]

    def execute(self, world: object) -> None:
        self.executed += 1


class TestActions:
    def test_a_conflict_names_both_actions_and_takes_nothing(self) -> None:
        _Command("lane", (LAT,), until=_Switch()).tick(None, 0.0)
        walk = _Command("walk", MOVEMENT)
        with pytest.raises(ControlConflictError) as raised:
            walk.tick(None, 1.0)
        assert (raised.value.entity, raised.value.domain) == ("npc", LAT)
        assert raised.value.holder == "_Command 'lane'"
        assert raised.value.claimant == "_Command 'walk'"
        assert control_holder("npc", LON, 1.0) is None

    def test_other_domains_and_entities_are_free(self) -> None:
        _Command("speed", (LON,), until=_Switch()).tick(None, 0.0)
        _Command("lane", (LAT,), until=_Switch()).tick(None, 0.0)
        _Command("other", (LON,), entity="other", until=_Switch()).tick(None, 0.0)
        assert control_holder("npc", LAT, 9.0) == "_Command 'lane'"
        assert control_holder("npc", ControlDomain.LIGHTING, 9.0) is None

    def test_a_running_action_blocks_another_on_its_domain(self) -> None:
        holding = _Command("speed", (LON,), until=_Switch())
        holding.tick(None, 0.0)
        assert holding.state is ActionState.START_TRANSITION
        second = _Command("speed2", (LON,))
        with pytest.raises(ControlConflictError, match="speed2.*'npc'.*speed"):
            second.tick(None, 1.0)
        assert second.executed == 0

    def test_movement_takes_both_domains(self) -> None:
        _Command("walk", MOVEMENT, until=_Switch()).tick(None, 0.0)
        with pytest.raises(ControlConflictError):
            _Command("lane", (LAT,)).tick(None, 1.0)

    def test_a_finished_run_gives_its_domains_back(self) -> None:
        switch = _Switch()
        holding = _Command("speed", (LON,), until=switch)
        holding.tick(None, 0.0)
        holding.tick(None, 0.05)
        switch.on = True
        holding.tick(None, 0.1)
        assert holding.state is ActionState.END_TRANSITION
        _Command("speed2", (LON,)).tick(None, 0.15)

    def test_two_commands_in_one_tick_conflict(self) -> None:
        _Command("lane", (LAT,)).tick(None, 2.0)
        with pytest.raises(ControlConflictError):
            _Command("turn", (LAT,)).tick(None, 2.0)

    def test_commands_on_successive_ticks_do_not(self) -> None:
        first = _Command("speed", (LON,))
        first.tick(None, 2.0)
        _Command("speed2", (LON,)).tick(None, 2.05)
        first.tick(None, 2.05)
        assert first.state is ActionState.COMPLETE

    def test_a_post_tick_command_and_the_next_pre_tick_one_share_a_step(
        self,
    ) -> None:
        """The runner hands a pre-tick action the time read before
        ``world.tick()``, which is the time the post-tick actions of the loop
        before were handed: both commands are sent between the same two world
        steps, so only the later one reaches the simulation.  That is two
        commands in one tick (docs/architecture.md, *Control domains*), not two
        a frame apart (#1972)."""
        dt = 0.05
        post = _Command("post", (LON,))
        post.tick(None, 2 * dt)  # loop 2, after world.tick(): t = 0.10
        pre = _Command("pre", (LON,))
        with pytest.raises(ControlConflictError):
            pre.tick(None, 2 * dt)  # loop 3, before world.tick(): t = 0.10

    def test_a_pre_tick_command_and_the_same_loop_s_post_tick_one_do_not(
        self,
    ) -> None:
        """The pre-tick command is stepped by this loop's ``world.tick()``,
        the post-tick one by the next loop's: two different steps."""
        dt = 0.05
        _Command("pre", (LON,)).tick(None, 2 * dt)  # loop 3, before the step
        _Command("post", (LON,)).tick(None, 3 * dt)  # loop 3, after it

    def test_a_repeating_action_takes_its_domain_again(self) -> None:
        repeating = _Command("speed", (LON,), until=_Switch(on=True), once=False)
        for i in range(6):
            repeating.tick(None, i * 0.05)
        assert repeating.executed >= 2

    def test_closing_an_action_gives_its_domains_back(self) -> None:
        holding = _Command("speed", (LON,), until=_Switch())
        holding.tick(None, 0.0)
        holding.close()
        assert control_holder("npc", LON, 1.0) is None

    def test_an_action_on_no_entity_takes_nothing(self) -> None:
        _Command("weather", ()).tick(None, 0.0)
        _Command("weather2", ()).tick(None, 0.0)


class TestTheEgoUnderItsNames:
    """The ego is one entity under each of its names (#2273)."""

    @pytest.mark.parametrize("other", ["ego", "hero", "HERO", "Ego"])
    def test_two_names_of_the_ego_conflict(self, other: str) -> None:
        _Command("speed", (LON,), entity="Ego").tick(None, 0.0)
        with pytest.raises(ControlConflictError) as raised:
            _Command("speed2", (LON,), entity=other).tick(None, 0.0)
        assert raised.value.entity == "Ego"

    def test_the_holder_is_found_under_any_name(self) -> None:
        _Command("speed", (LON,), entity="hero", until=_Switch()).tick(None, 0.0)
        assert control_holder("Ego", LON, 1.0) == "_Command 'speed'"
        assert control_holder("ego", LON, 1.0) == "_Command 'speed'"

    def test_a_release_frees_the_domain_under_every_name(self) -> None:
        holding = _Command("speed", (LON,), entity="hero", until=_Switch())
        holding.tick(None, 0.0)
        holding.close()
        assert control_holder("Ego", LON, 1.0) is None
        _Command("speed2", (LON,), entity="Ego", until=_Switch()).tick(None, 1.0)

    def test_an_npc_name_is_not_folded(self) -> None:
        _Command("speed", (LON,), entity="npc1").tick(None, 0.0)
        _Command("speed2", (LON,), entity="NPC1").tick(None, 0.0)


class TestOverride:
    def test_an_overriding_action_stops_the_holder(self) -> None:
        holding = _Command("walk", MOVEMENT, until=_Switch())
        holding.tick(None, 0.0)
        holding.tick(None, 0.05)
        assert holding.state is ActionState.RUNNING
        taking = _Command("speed", (LON,), until=_Switch(), overrides=True)
        taking.tick(None, 0.1)
        assert taking.executed == 1
        assert holding.state is ActionState.COMPLETE
        assert control_holder("npc", LON, 0.1) == "_Command 'speed'"
        # The stopped action gave its lateral domain back too.
        _Command("lane", (LAT,)).tick(None, 0.15)
        # And is not run again.
        holding.tick(None, 0.2)
        assert holding.executed == 1

    def test_an_overriding_action_takes_a_domain_commanded_this_tick(self) -> None:
        _Command("speed", (LON,)).tick(None, 1.0)
        _Command("speed2", (LON,), overrides=True).tick(None, 1.0)

    def test_an_action_held_over_still_refuses_one_that_does_not_override(
        self,
    ) -> None:
        _Command("speed", (LON,), until=_Switch(), overrides=True).tick(None, 0.0)
        with pytest.raises(ControlConflictError):
            _Command("speed2", (LON,)).tick(None, 0.05)


class _Recording(_Command):
    """A :class:`_Command` that remembers being stopped by an override."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.stopped_in: Optional[object] = None

    def _stopped(self, world: Any) -> None:
        self.stopped_in = world


class TestRunsThatHandOff:
    def test_an_overridden_action_undoes_what_its_run_left(self) -> None:
        world = object()
        holding = _Recording("cut_in", MOVEMENT, until=_Switch())
        holding.tick(world, 0.0)
        _Command("brake", (LON,), until=_Switch(), overrides=True).tick(world, 0.5)
        assert holding.stopped_in is world

    def test_an_init_action_left_running_controls_nothing(self) -> None:
        """Nothing ticks an init action again: a route handed to the ego's
        driver there must not keep the ego's lateral domain for the run."""
        route = _Command("route", (LAT,), until=_Switch())
        route.tick(None, 0.0)
        route._settle_start(None, 0.0)
        assert route.state is ActionState.RUNNING
        assert control_holder("npc", LAT, 0.0) is None
        _Command("turn", (LAT,)).tick(None, 0.0)

    def test_an_adversity_s_own_path_takes_no_domain(self) -> None:
        from autoware_carla_scenario.actions._adversarial_execution import (
            AdversarialExecution,
        )
        from autoware_carla_scenario.adversity.geometry import PredictedState

        path = [
            PredictedState(x=0.0, y=0.0, yaw=0.0, speed=1.0, t=0.0),
            PredictedState(x=1.0, y=0.0, yaw=0.0, speed=1.0, t=1.0),
        ]
        execution = AdversarialExecution("npc", path)
        assert execution._follow._claims_control is False


LIGHTS = ControlDomain.LIGHTING


class _Bits(_Command):
    """A lighting command writing *bits* of the entity's light state."""

    def __init__(self, label: str, bits: int, **kwargs: Any) -> None:
        super().__init__(label, (LIGHTS,), **kwargs)
        self.bits = bits

    def _control_bits(self, domain: ControlDomain) -> int:
        return self.bits


class TestTheDomainInParts:
    """A domain is taken in parts, by the bits an action writes (#4441)."""

    def test_disjoint_bits_share_a_tick(self) -> None:
        _Bits("beams", 0b01).tick(None, 0.0)
        _Bits("blink", 0b10).tick(None, 0.0)

    def test_shared_bits_in_a_tick_conflict(self) -> None:
        _Bits("beams", 0b011).tick(None, 0.0)
        with pytest.raises(ControlConflictError) as raised:
            _Bits("high", 0b110).tick(None, 0.0)
        assert raised.value.domain is LIGHTS
        assert raised.value.holder == "_Bits 'beams'"

    def test_the_whole_domain_meets_any_part(self) -> None:
        _Bits("beams", 0b01).tick(None, 0.0)
        with pytest.raises(ControlConflictError):
            _Command("all", (LIGHTS,)).tick(None, 0.0)

    def test_no_bits_take_nothing(self) -> None:
        _Bits("nothing", 0).tick(None, 0.0)
        assert control_holder("npc", LIGHTS, 0.0) is None
        _Command("all", (LIGHTS,)).tick(None, 0.0)

    def test_a_running_part_blocks_only_its_bits(self) -> None:
        switch = _Switch()
        running = _Bits("blink", 0b10, until=switch)
        running.tick(None, 0.0)
        _Bits("beams", 0b01).tick(None, 0.0)
        _Bits("beams2", 0b01).tick(None, 1.0)
        with pytest.raises(ControlConflictError, match="blink2.*blink"):
            _Bits("blink2", 0b10).tick(None, 1.0)
        assert control_holder("npc", LIGHTS, 1.0) == "_Bits 'blink'"
        switch.on = True
        running.tick(None, 1.1)
        _Bits("blink3", 0b10).tick(None, 1.2)

    def test_an_override_stops_only_a_holder_of_the_same_bits(self) -> None:
        beams = _Bits("beams", 0b01, until=_Switch())
        blink = _Bits("blink", 0b10, until=_Switch())
        beams.tick(None, 0.0)
        blink.tick(None, 0.0)
        _Bits("hazard", 0b10, overrides=True).tick(None, 1.0)
        assert blink.state is ActionState.COMPLETE
        assert beams.state is not ActionState.COMPLETE
        with pytest.raises(ControlConflictError, match="beams"):
            _Bits("beams2", 0b01).tick(None, 1.0)

    def test_an_override_stops_every_holder_it_overlaps(self) -> None:
        low = _Bits("low", 0b01)
        high = _Bits("high", 0b10)
        low.tick(None, 0.0)
        high.tick(None, 0.0)
        _Bits("both", 0b11, overrides=True).tick(None, 0.0)
        assert low.state is ActionState.COMPLETE
        assert high.state is ActionState.COMPLETE
        assert control_holder("npc", LIGHTS, 0.0) == "_Bits 'both'"

    def test_an_override_stops_every_running_holder_it_overlaps(self) -> None:
        world = object()
        low = _RecordingBits("low", 0b01, until=_Switch())
        high = _RecordingBits("high", 0b10, until=_Switch())
        low.tick(world, 0.0)
        high.tick(world, 0.0)
        _Bits("both", 0b11, overrides=True).tick(world, 1.0)
        assert low.state is ActionState.COMPLETE
        assert high.state is ActionState.COMPLETE
        assert low.stopped_in is world and high.stopped_in is world
        assert control_holder("npc", LIGHTS, 2.0) is None

    def test_a_claim_over_two_holders_conflicts_without_override(self) -> None:
        low = _Bits("low", 0b01, until=_Switch())
        high = _Bits("high", 0b10, until=_Switch())
        low.tick(None, 0.0)
        high.tick(None, 0.0)
        with pytest.raises(ControlConflictError):
            _Bits("both", 0b11).tick(None, 1.0)
        assert low.state is not ActionState.COMPLETE
        assert high.state is not ActionState.COMPLETE


class _RecordingBits(_Bits):
    """A :class:`_Bits` that remembers being stopped by an override."""

    def __init__(self, label: str, bits: int, **kwargs: Any) -> None:
        super().__init__(label, bits, **kwargs)
        self.stopped_in: Optional[object] = None

    def _stopped(self, world: Any) -> None:
        self.stopped_in = world
