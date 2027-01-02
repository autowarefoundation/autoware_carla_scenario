"""A traffic signal controller: the thing that cycles a junction's phases.

The framework already had an action that sets one light and a condition that
reads one, which is enough to make a junction inconsistent -- two conflicting
approaches green is a state no real road reaches -- and not enough to describe
how a junction actually behaves.  A real junction runs a *cycle*: north green
for twenty seconds, north amber for three, everything red for one, then the
same for east.  The amber is not a detail.  It is where an ego decides whether
to stop or to go, so a framework that cannot express it cannot test the
decision.

This is that cycle, modelled the way OpenSCENARIO models it and the way
``scenario_simulator_v2`` implements it:

* a :class:`Phase` names a duration and the state each signal it states
  holds for it (a signal it leaves out keeps what it showed);
* a :class:`SignalController` owns an ordered list of phases and walks them in
  a loop, each for its own duration;
* a phase can also be jumped to by name, which is what
  ``TrafficSignalControllerAction`` does.

Groups are resolved here, not carried
-------------------------------------
A phase in the document usually names *signal groups* -- the movements the map
says change as one -- rather than individual regulatory elements.  That is an
authoring concern: :func:`build_controllers` expands each group into one
:class:`PhaseState` per member, and everything from there down deals in single
signals.

Phase 0 is shown from the init phase
------------------------------------
A controller that starts with the run shows its first phase from the
scenario's init phase (:meth:`SignalController.prime`), not from the first
tick of the loop: everything that happens between the two -- the wait for the
ego, a policy's run-up (``driver.warmup_s``) -- then sees the junction the run
starts from, frozen, and leaves it alone.  Priming sets the lights only: the
schedule still starts on the first tick, so phase 0 lasts its declared duration
from the run's start however long the wait was, and that tick does not set the
lights again -- a ``traffic_signal`` card that changed one of them meanwhile
stands until the controller's next phase change.

A jump to a phase made before the first tick -- an init-phase *Set Junction
Phase* card -- is a prime of that phase (#2805): it sets the lights and
remembers the phase, and the first tick starts the cycle in it, for its full
duration from the run's start.  Anchoring it at the jump instead would count the
wait for the ego as time spent in it, and start the run phases or cycles later.

A jump during the run is shown on the tick it lands, once
---------------------------------------------------------
A run-time jump is anchored at the jump, and :meth:`SignalController.showed`
counts its phase for the conditions read after it (#4258).  A jump by a
pre-tick action lands before the controller's own tick in the same tick -- the
runner runs pre-tick actions before pre-tick callbacks -- so the pre-tick
actions after the jumping one see its phase as the current one, and a 0 s phase
it jumps to is then left by that tick at once.  The tick counts it as passed,
so from there it is read as a phase the schedule passes is: by the post-tick
actions and the pass conditions of that tick and the pre-tick actions of the
next, until the next tick.  A jump to a longer phase is counted by being the
current phase.  A jump by a post-tick action lands after the tick, so its phase
is the current one for everything read until the next tick, which leaves a 0 s
one without counting it again.  Of two pre-tick jumps in one tick only the
last is counted past the tick: the first was left by the second, and only the
reads between the two saw it.

Unlike a 0 s phase the schedule passes, which sets no light, a 0 s phase a
jump lands in sets its lights at the jump (:meth:`SignalController.change_phase_to`),
and the phase the tick ends in sets only what it states: a signal the jumped
phase names that the next phase leaves out keeps the jumped colour.  The
document's validator walks the cycle in its own order and does not see it.

Time is the world's
-------------------
Durations are simulated seconds, read from the world rather than from a wall
clock, because a scenario is measured on the world's clock and on nothing else
(see :class:`~autoware_carla_scenario.scenario_runner._ScenarioClock`).  Only
*differences* are ever taken, so the world's own elapsed time serves directly
and the controller needs no reference to the run's start.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

import typesafe_carla.carla as carla

from ..coordinate.traffic_light import find_traffic_lights_for_lanelet2_id
from ..coordinate.traffic_light_arrows import set_green_arrows
from ..kinematics.walker_motion import world_seconds
from ..number_settings import finite_number_setting
from ..value_text import shown

logger = logging.getLogger(__name__)

__all__ = [
    "STATE_NAMES",
    "Phase",
    "PhaseState",
    "SignalController",
    "build_controllers",
]

#: How far :meth:`SignalController.prime` follows a chain of references.  The
#: validator rejects a loop of them; this bounds the walk should one get past it.
_MAX_REFERENCE_DEPTH = 64

#: The signal states a phase may name, and what each is in CARLA.
#:
#: Spelled in the document as lower-case words rather than as CARLA enum
#: members, so a scenario file does not name a simulator's API -- the same rule
#: the traffic seam follows.  ``off`` and ``unknown`` are CARLA's own: a dark
#: signal and one whose state cannot be established are different things, and a
#: junction under test may legitimately contain either.
STATE_NAMES: "dict[str, carla.TrafficLightState]" = {
    "green": carla.TrafficLightState.Green,
    "yellow": carla.TrafficLightState.Yellow,
    "red": carla.TrafficLightState.Red,
    "off": carla.TrafficLightState.Off,
    "unknown": carla.TrafficLightState.Unknown,
}


@dataclass(frozen=True)
class PhaseState:
    """One signal's state for the duration of a phase.

    Always one signal: a phase the document wrote against a *group* is expanded
    into one of these per member at build time, so nothing downstream of
    :func:`build_controllers` has to know that groups exist.  Applying a phase
    stays a flat walk over signals, which is what it has to be in the end.

    Attributes:
        lanelet2_regulatory_element_id: The signal, named by the Lanelet2
            regulatory element it belongs to -- the same id, and the same name
            for it, that every other signal primitive here takes.
        state: One of :data:`STATE_NAMES`.
        group: The signal group this came from, when it came from one.  Carried
            for diagnostics only: a warning that says which *movement* failed to
            resolve is actionable, where one naming a bare id is a lookup.
    """

    lanelet2_regulatory_element_id: int
    state: str
    group: Optional[str] = None


@dataclass(frozen=True)
class Phase:
    """One step of a cycle: what the signals it states show, and for how long.

    Applying a phase sets the signals it states and only those: a signal it
    leaves out keeps the colour it showed -- the one an earlier phase set, or,
    before any phase has set it, whatever CARLA's own cycle left it at, since
    a light is frozen only once a phase sets it.  A phase that states every
    signal its controller drives therefore puts the junction into a known
    whole whatever came before it, a jump to it included; one that states only
    what changes shows what the phases before it left.  The document's
    validator judges the second kind on the colours the cycle carries into it
    (#4257); a controller built in code is not checked.

    Attributes:
        name: What the scenario calls this phase.  Unique within a controller.
        duration_seconds: How long it holds before the cycle moves on.  Zero is
            allowed and means the cycle passes straight through -- useful for
            an all-red clearance a scenario wants declared but not waited on.
        states: The signals and their states.

    Raises:
        ValueError: naming ``duration_seconds``, on a duration that is not a
            finite number (a bool, a string, a NaN, an infinity or an integer
            too big for a float) or is negative.  A number is stored as a
            ``float`` (#3309).
    """

    name: str
    duration_seconds: float
    states: "tuple[PhaseState, ...]"

    def __post_init__(self) -> None:
        # NaN fails every comparison, so a NaN duration would hold the phase
        # for ever, and an infinite one does the same.  A bool is no duration
        # (True held the phase 1 s), and a string or an int too big for a
        # float raised a TypeError or OverflowError naming nothing; the
        # number is kept as a float (#3309).
        duration = finite_number_setting(
            "phase duration_seconds", self.duration_seconds
        )
        if duration < 0:
            raise ValueError(
                "phase duration_seconds must be finite and not negative "
                f"(got {shown(self.duration_seconds)})"
            )
        object.__setattr__(self, "duration_seconds", duration)


def _no_indices() -> "list[int]":
    """An empty, typed index list (a bare ``list`` factory is untyped)."""
    return []


@dataclass
class SignalController:
    """A junction's cycle, running on simulated time.

    Attributes:
        name: What the scenario calls this controller.
        phases: The cycle, in order.  Walked circularly.
        delay_seconds: How long after *reference* starts its first phase this
            controller starts its own.  Zero without a *reference* means it
            starts with the run.
        reference: Another controller this one is offset from, which is how a
            progressive system -- a green wave along a corridor -- is written.

    Raises:
        ValueError: On no phases, or, naming ``delay_seconds``, on a delay
            that is not a finite number (a bool, a string, a NaN, an infinity
            or an integer too big for a float) or is negative.  A number is
            stored as a ``float`` (#3309).
    """

    name: str
    phases: "tuple[Phase, ...]"
    delay_seconds: float = 0.0
    reference: Optional["SignalController"] = None

    #: Index of the phase now showing, or ``None`` before the cycle starts.
    _current: Optional[int] = field(default=None, init=False, repr=False)
    #: World time the current phase began, in simulated seconds.
    _phase_started_at: float = field(default=0.0, init=False, repr=False)
    #: World time this controller's first phase began.  A controller that
    #: references this one measures its own delay from here.
    _started_at: Optional[float] = field(default=None, init=False, repr=False)
    #: Indices of the phases the latest tick entered and left again -- a 0 s
    #: phase, or any phase shorter than the gap between ticks.  Never shown,
    #: but they did happen, and :meth:`showed` counts them.
    _passed: "list[int]" = field(default_factory=_no_indices, init=False, repr=False)
    #: Whether :meth:`prime` showed phase 0, or an init-phase jump
    #: (:meth:`change_phase_to`) the pending phase, before the cycle started,
    #: so the tick that starts it does not set the lights a second time.
    _primed: bool = field(default=False, init=False, repr=False)
    #: The phase a jump before the first tick chose (#2805): shown since, and
    #: the one the first tick starts the cycle in, rather than phase 0.
    _pending: Optional[int] = field(default=None, init=False, repr=False)
    #: Whether :meth:`tick` has run: a jump before it is the init phase's,
    #: one after it the run's.
    _ticked: bool = field(default=False, init=False, repr=False)
    #: Whether the current phase was entered by a run-time jump made ahead of
    #: the next :meth:`tick` in the same tick (a pre-tick action), so that tick
    #: counts it as passed if it leaves it at once -- a 0 s phase (#4258).
    _jumped: bool = field(default=False, init=False, repr=False)
    #: How far the controller's clock is ahead of the world's (:meth:`slip`).
    _slipped_s: float = field(default=0.0, init=False, repr=False)

    def __post_init__(self) -> None:
        # A cycle of no phases has nothing to show, and its first tick would
        # index into nothing.  The document path refuses it while it is being
        # written; this is the same refusal for a controller built in code.
        # A delay without a reference is not refused here: build_controllers
        # attaches the reference after construction.
        if not self.phases:
            raise ValueError(f"SignalController '{self.name}' has no phases")
        # A NaN delay is never over, so the controller would never start.  A
        # bool is no delay (True offset it 1 s), and a string or an int too
        # big for a float raised a TypeError or OverflowError naming nothing;
        # the number is kept as a float (#3309).
        delay = finite_number_setting("delay_seconds", self.delay_seconds)
        if delay < 0:
            raise ValueError(
                "delay_seconds must be finite and not negative "
                f"(got {shown(self.delay_seconds)})"
            )
        self.delay_seconds = delay

    # ------------------------------------------------------------------
    # Observation
    # ------------------------------------------------------------------

    @property
    def current_phase(self) -> Optional[Phase]:
        """The phase now showing, or ``None`` before the cycle has started."""
        if self._current is None:
            return None
        return self.phases[self._current]

    @property
    def started_at(self) -> Optional[float]:
        """Simulated time this controller began its first phase."""
        return self._started_at

    def showed(self, phase_name: str) -> bool:
        """Whether *phase_name* is showing, or the latest tick passed through it.

        A phase the schedule enters and leaves within one tick -- a 0 s
        clearance, or any phase after a long gap -- is never
        :attr:`current_phase`, so a condition asking only that would wait
        for it forever.  It did happen, though, on that tick, and this
        counts it for that tick (#935).  So does a 0 s phase a pre-tick
        action jumped to, which the same tick leaves at once (#4258).
        """
        current = self.current_phase
        if current is not None and current.name == phase_name:
            return True
        for index in self._passed:
            if self.phases[index].name == phase_name:
                return True
        return False

    # ------------------------------------------------------------------
    # Running
    # ------------------------------------------------------------------

    def prime(self, world: "carla.World") -> None:
        """Show phase 0 before the cycle starts: the scenario's init phase.

        Registered as an init callback, so the junction is in its first phase
        -- every signal it states set and frozen -- before anything else ticks the world:
        the runner's tick after the init phase makes the lights read frozen,
        and a policy's run-up then leaves them as they are rather than freezing
        CARLA's own cycle and thawing it on arrival (docs/driver_interface.md).

        Only the lights: the schedule is untouched, so the first :meth:`tick`
        still starts the cycle, on the run's first tick, and phase 0 lasts its
        declared duration from there.  That tick does not set the lights again,
        so what changed one of them in between -- an init-phase or untriggered
        ``traffic_signal`` card -- stands until the next phase change.

        A controller that starts later than the run -- offset by a delay from
        its reference -- is left alone: its lights are not its own until then.
        Nor does a controller already running prime again, nor one an
        init-phase jump already put in another phase (:meth:`change_phase_to`).
        """
        if (
            self._current is not None
            or self._pending is not None
            or not self._starts_with_run()
        ):
            return
        _apply(self.phases[0], world, self.name)
        self._primed = True

    def tick(self, world: "carla.World") -> None:
        """Advance the cycle if it is due, and hold it where it is otherwise.

        Registered as a pre-tick callback, so this runs once per tick before
        anything observes the world.  It reads the world's own simulated time
        rather than being handed one: only differences are taken, so the run's
        start cancels out and there is nothing to keep in step.

        Phase boundaries are kept on the declared schedule rather than on the
        tick that noticed them (#935): each phase starts exactly *duration*
        after the one before it, however late a tick saw that.  So a 0 s
        phase is passed within the tick, a duration that is not a whole
        number of ticks is not rounded up phase after phase, and controllers
        offset from one another keep their offset.  The lights are set once,
        for the phase the tick ends in: the ones passed over set no light, so
        nothing they state is carried on -- except a 0 s phase a run-time jump
        landed in, whose lights :meth:`change_phase_to` set at the jump, so a
        signal it names that the phase the tick ends in leaves out keeps the
        jumped colour.  The tick
        that starts the cycle sets none when :meth:`prime` already showed the
        phase it ends in.

        A phase jumped to before this first tick (:meth:`change_phase_to`)
        is the one the cycle starts in, now, as a jump during the run starts
        it at once -- delay or not -- and for its full duration: the wait
        before the run is not counted against it.

        A phase a run-time jump made ahead of this tick put the cycle in (a
        pre-tick action's, :meth:`change_phase_to`) counts as passed when this
        tick leaves it at once -- a 0 s phase -- since no condition has read
        it yet (#4258).
        """
        now = self._now(world)
        self._passed = []
        self._ticked = True
        jumped = self._jumped
        self._jumped = False

        entering = self._current is None
        if entering:
            pending = self._pending
            if pending is not None:
                self._pending = None
                self._enter(pending, now)
            else:
                start = self._scheduled_start(now)
                if start is None:
                    return
                self._enter(0, start)

        changed = self._advance(now, entering, jumped)
        primed = self._primed
        self._primed = False
        if changed or (entering and not primed):
            _apply(self.phases[self._index()], world, self.name)

    def change_phase_to(
        self, phase_name: str, world: "carla.World", *, pre_tick: bool = True
    ) -> bool:
        """Jump to the named phase, restarting its duration from now.

        This is what an action does.  The cycle carries on from there, so a
        scenario that forces a junction green does not also freeze it a phase
        later -- holding it is a separate decision, made by whatever the
        scenario does next.

        Before the first :meth:`tick` -- an init-phase card -- the jump is a
        :meth:`prime` of the named phase (#2805): the lights are set, and the
        first tick starts the cycle in that phase, for its full duration from
        the run's start, without setting them again.  Starting its clock now
        would count the wait for the ego and a policy's run-up as time spent in
        it, and controllers offset from this one would measure their delay from
        the init phase rather than from the run.

        During the run the phase is shown on the tick the jump lands, once
        (#4258).  A pre-tick action's jump lands ahead of this tick's
        :meth:`tick`, which leaves a 0 s phase at once; that tick counts it as
        passed, so :meth:`showed` reports it to the conditions read until the
        next tick, as it does a phase the schedule passed.  A post-tick
        action's jump lands after the tick, and its phase is the current one
        for every condition read until the next tick, which then leaves a 0 s
        one without counting it again.  Of two pre-tick jumps in one tick,
        only the last is counted by the tick: the earlier one's phase was
        the current one only for the reads between the two jumps.

        Args:
            phase_name: The phase to jump to.
            world: The world whose lights the phase sets, and whose clock the
                jump is anchored on.
            pre_tick: Whether the jump is made ahead of this tick's
                :meth:`tick` -- by a pre-tick action, or anything else that
                runs before the controller's pre-tick callback.  ``False`` for
                a post-tick action's.  No difference before the first tick.
                It must match where the caller runs:
                :class:`~autoware_carla_scenario.TrafficSignalControllerAction`
                passes it from its ``timing``, which is right only while the
                action is registered with the matching
                ``register_pre_tick`` or ``register_post_tick`` of
                :class:`~autoware_carla_scenario.scenario_base.BaseScenario`
                (a scenario document's cards are registered by their
                ``timing``).  A pre-tick jump said to be post-tick is
                never counted when its 0 s phase is left; a post-tick one said
                to be pre-tick is counted a second tick.

        Returns:
            ``True`` when the phase was found and applied.
        """
        for index, phase in enumerate(self.phases):
            if phase.name == phase_name:
                if not self._ticked:
                    self._pending = index
                    self._primed = True
                    _apply(phase, world, self.name)
                    return True
                # Anchored at now, not at the schedule: a jump is an explicit
                # decision taken on this tick, and the cycle runs on from it.
                self._enter(index, self._now(world))
                self._primed = False
                self._jumped = pre_tick
                _apply(phase, world, self.name)
                return True
        logger.warning(
            "SignalController '%s': no phase named '%s'; it has %s",
            self.name,
            phase_name,
            ", ".join(repr(p.name) for p in self.phases) or "none",
        )
        return False

    def slip(self, seconds: float) -> None:
        """Put the controller's clock *seconds* ahead, or, negative, behind.

        For a cycle that goes with something other than the clock: recorded
        lights with the recording, where a replay follows the ego
        (:class:`~autoware_carla_scenario.ReplayTrafficAction`), which calls
        this every tick with how much further the recording went than the
        clock.  A controller offset from this one keeps the world's clock.
        """
        self._slipped_s += seconds

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _now(self, world: "carla.World") -> float:
        """The controller's time: the world's, and what it slipped by."""
        return world_seconds(world) + self._slipped_s

    def _index(self) -> int:
        """Index of the phase now showing; only called once the cycle runs."""
        current = self._current
        assert current is not None
        return current

    def _starts_with_run(self) -> bool:
        """Whether the cycle begins on the run's first tick.

        So it does without a reference, and with a chain of references whose
        delays add up to nothing.  A chain that does not end -- a loop the
        validator rejects -- never starts, as :meth:`_scheduled_start` would
        have it.
        """
        delay = 0.0
        current = self
        for _ in range(_MAX_REFERENCE_DEPTH):
            reference = current.reference
            if reference is None:
                # The tolerance _scheduled_start() and _advance() use.
                return delay < 1e-9
            delay += current.delay_seconds
            current = reference
        return False

    def _scheduled_start(self, now: float) -> Optional[float]:
        """When the cycle begins, or ``None`` while it is not yet due.

        A controller with no reference starts as soon as it is first ticked.
        One with a reference starts *delay* seconds after that reference began
        its own first phase, so a corridor's junctions can be offset into a
        green wave by declaring the offsets rather than by timing actions.

        The start returned for a referenced controller is the scheduled one,
        ``reference.started_at + delay``, not the tick that noticed it is due:
        a delay that is not a whole number of ticks would otherwise be rounded
        up, and every later phase boundary with it (#935).
        """
        if self.reference is None:
            return now
        reference_started = self.reference.started_at
        if reference_started is None:
            return None
        # Tolerant of float error in the summed clock, as _advance() is.
        if now - reference_started < self.delay_seconds - 1e-9:
            return None
        return reference_started + self.delay_seconds

    def _advance(self, now: float, entering: bool, jumped: bool = False) -> bool:
        """Move to the phase the schedule says is showing at *now*.

        Every boundary is the previous one plus the phase's duration, so the
        cycle stays on its declared schedule however the ticks fall, and a run
        of phases that has all elapsed -- a 0 s phase above all -- is passed
        within the one tick.  Returns whether the phase changed.

        A cycle whose phases add up to no time at all has no schedule to keep
        (the validator rejects negative durations but allows every phase to be
        zero), and walking it until it is due would never end.  It moves one
        phase per tick instead, anchored to that tick.

        *jumped* says the phase the tick began in was entered by a jump made
        ahead of it in this tick (:meth:`change_phase_to`): no condition has
        read it yet, so leaving it counts it as passed, as a phase entered
        within the tick is (#4258).
        """
        current = self._index()
        count = len(self.phases)
        cycle = 0.0
        for phase in self.phases:
            cycle += phase.duration_seconds
        # CARLA's elapsed_seconds is a running sum of the tick, so a duration
        # that is a whole number of ticks can come out a hair short of it; the
        # tolerance stops that from holding the phase one tick too long.
        tolerance = 1e-9

        if not cycle > tolerance:
            # Also reached by a NaN cycle, which compares false everywhere and
            # so simply holds.
            if entering:
                return False
            if now - self._phase_started_at >= (
                self.phases[current].duration_seconds - tolerance
            ):
                if jumped:
                    self._passed.append(current)
                self._enter((current + 1) % count, now)
                return True
            return False

        started = self._phase_started_at
        # Whole cycles come back to the same phase, so they are skipped in one
        # step; only a long gap between ticks has any, and a short cycle would
        # otherwise walk every one of them.
        elapsed = now - started
        skipped = elapsed >= cycle
        if skipped:
            started += float(int(elapsed // cycle)) * cycle
            # A skipped cycle entered and left every phase within this tick,
            # the one the tick began in included, so each of them counts for
            # showed() -- a 0 s phase above all, which no tick ever shows.
            for index in range(count):
                self._passed.append(index)

        changed = False
        # Bounded rather than open: after the skip at most one cycle (and a
        # tolerance) is left, so this is generous, and no duration -- negative,
        # infinite or not a number -- can turn it into a hang.
        for _ in range(2 * count + 1):
            if now - started < self.phases[current].duration_seconds - tolerance:
                break
            started += self.phases[current].duration_seconds
            # The phase the tick began in was shown on earlier ticks, unless
            # the cycle only starts now or a jump ahead of this tick put it
            # there (#4258); every later one is entered and left within this
            # tick.  After a skip, every phase is passed already.
            if (changed or entering or jumped) and not skipped:
                self._passed.append(current)
            current = (current + 1) % count
            changed = True
        self._current = current
        self._phase_started_at = started
        return changed

    def _enter(self, index: int, started_at: float) -> None:
        """Make phase *index* the current one, begun at *started_at*.

        Only the bookkeeping: the caller sets the lights, once it knows which
        phase the tick ends in.
        """
        self._current = index
        self._phase_started_at = started_at
        if self._started_at is None:
            self._started_at = started_at


def _apply(phase: Phase, world: "carla.World", controller_name: str) -> None:
    """Set every signal the phase names, and freeze it there.

    Only those: a signal the phase does not name keeps what it showed.

    Frozen because CARLA runs its own cycle otherwise, and a junction the
    simulator is also driving is not one the scenario can assert about.  The
    controller re-applies on every phase change, so freezing costs nothing it
    would otherwise have.
    """
    unresolved: list[str] = []
    for entry in phase.states:
        state = STATE_NAMES[entry.state] if entry.state in STATE_NAMES else None
        if state is None:
            # The validator rejects this while the document is being written,
            # so reaching here means something bypassed it.  One signal left
            # alone beats a run that dies mid-cycle on a KeyError.
            logger.warning(
                "SignalController '%s': phase '%s' asks for unknown state "
                "'%s'; leaving signal %s alone",
                controller_name,
                phase.name,
                entry.state,
                _describe(entry),
            )
            continue
        lights = find_traffic_lights_for_lanelet2_id(
            world, entry.lanelet2_regulatory_element_id
        )
        if not lights:
            unresolved.append(_describe(entry))
            continue
        for light in lights:
            light.set_state(state)
            light.freeze(True)
            # A phase lights no arrows: the ones an action lit go out.
            set_green_arrows(light, state, ())

    if unresolved:
        # Warned rather than debugged: a phase that names a signal the map does
        # not have is a document that describes a junction this map has not
        # got, and every cycle of the run will be wrong in the same way.
        logger.warning(
            "SignalController '%s': phase '%s' names %d signal(s) the map does "
            "not resolve: %s",
            controller_name,
            phase.name,
            len(unresolved),
            ", ".join(unresolved),
        )


def _describe(entry: PhaseState) -> str:
    """Name a signal the way a reader can act on it.

    A bare id sends the reader to the map to find out which movement it was; the
    group name says it outright, so it is given whenever the phase named one.
    """
    if entry.group is None:
        return str(entry.lanelet2_regulatory_element_id)
    return f"{entry.lanelet2_regulatory_element_id} (group '{entry.group}')"


def _group_members(declared_groups: "list[Any]") -> "dict[str, tuple[int, ...]]":
    """Index the map's signal groups by name.

    A later declaration of an already-taken name wins and says so, rather than
    being merged into the first: the validator rejects the duplicate while the
    document is being written, and silently driving the union of two groups
    somebody meant as one would be a junction nobody wrote.
    """
    members: "dict[str, tuple[int, ...]]" = {}
    for group in declared_groups or ():
        name = str(group.name)
        if name in members:
            logger.warning(
                "Signal group '%s' is declared more than once on this map; "
                "the last declaration wins",
                name,
            )
        members[name] = tuple(int(i) for i in group.lanelet2_regulatory_element_ids)
    return members


def _phase_states(
    phase: "Any",
    controller_name: str,
    members: "dict[str, tuple[int, ...]]",
) -> "tuple[PhaseState, ...]":
    """Expand one declared phase into one :class:`PhaseState` per signal.

    Every complaint here is a warning rather than a raise, for the reason the
    rest of this module gives: the validator rejects each of these while the
    document is being written, so reaching them means something bypassed it, and
    a junction missing one movement is a better report than a run that would not
    start.
    """
    states: "list[PhaseState]" = []
    for entry in phase.states:
        # Lower-cased here rather than demanded of the author: the older
        # single-signal card spells the same colours as CARLA's enum members,
        # and a document that mixes 'Green' and 'green' should not mean two
        # different things.
        state = str(entry.state).lower()
        # A blank group reads as "not named", matching the validator: that is
        # what a form submits for an untouched field.
        group = (getattr(entry, "group", None) or "").strip() or None
        signal_id = getattr(entry, "lanelet2_regulatory_element_id", None)

        if group is None:
            if signal_id is None:
                logger.warning(
                    "SignalController '%s': phase '%s' has a state naming "
                    "neither a signal group nor a regulatory element; skipping it",
                    controller_name,
                    phase.name,
                )
                continue
            states.append(
                PhaseState(lanelet2_regulatory_element_id=int(signal_id), state=state)
            )
            continue

        if signal_id is not None:
            # The group is the movement the author was describing, so it is the
            # one kept; saying which was dropped is what makes the warning
            # actionable.
            logger.warning(
                "SignalController '%s': phase '%s' names both signal group '%s' "
                "and regulatory element %s; driving the group and ignoring the "
                "element",
                controller_name,
                phase.name,
                group,
                signal_id,
            )

        ids = members.get(group)
        if ids is None:
            logger.warning(
                "SignalController '%s': phase '%s' names signal group '%s', "
                "which this map does not declare; that movement will not be "
                "driven",
                controller_name,
                phase.name,
                group,
            )
            continue
        if not ids:
            logger.warning(
                "SignalController '%s': phase '%s' names signal group '%s', "
                "which drives no signal",
                controller_name,
                phase.name,
                group,
            )
        states.extend(
            PhaseState(lanelet2_regulatory_element_id=signal, state=state, group=group)
            for signal in ids
        )
    return tuple(states)


def build_controllers(
    declared: "list[Any]", signal_groups: "Optional[list[Any]]" = None
) -> "tuple[SignalController, ...]":
    """Turn the scenario's declared controllers into running ones.

    Resolves two things a declaration only names.  ``reference`` becomes the
    controller object, which is why this builds them all together rather than
    one at a time: a green wave is a graph, and half of it is not runnable.  And
    each phase state naming a *signal group* becomes one
    :class:`PhaseState` per regulatory element that group covers, so the
    running controller deals only in signals.

    A reference naming a controller that does not exist is dropped with a
    warning rather than raising.  The validator rejects it while the document
    is being written, so reaching here means something bypassed that, and a run
    that loses one junction's offset is better than a run that will not start.

    Args:
        declared: ``MapRef.traffic_signal_controllers`` -- typed loosely so
            this module stays independent of the authoring package.
        signal_groups: ``MapRef.signal_groups``, the map's statement of which
            signals move together.  Omit it for a document whose phases name
            regulatory elements directly.

    Returns:
        The controllers, in declaration order except that a referenced
        controller comes before every controller offset from it.  The caller
        ticks them in this order, and a controller whose reference has not yet
        started in that tick would enter its cycle a tick late (#2699).
    """
    members = _group_members(signal_groups or [])
    built: "dict[str, SignalController]" = {}
    for spec in declared:
        built[spec.name] = SignalController(
            name=spec.name,
            phases=tuple(
                Phase(
                    name=phase.name,
                    duration_seconds=float(phase.duration_seconds),
                    states=_phase_states(phase, spec.name, members),
                )
                for phase in spec.phases
            ),
            delay_seconds=float(spec.delay_seconds),
        )

    for spec in declared:
        if spec.reference is None:
            continue
        reference = built.get(spec.reference)
        if reference is None:
            logger.warning(
                "SignalController '%s' is offset from '%s', which no "
                "controller on this map declares; it will start with the run "
                "instead",
                spec.name,
                spec.reference,
            )
            continue
        built[spec.name].reference = reference

    return _references_first(tuple(built.values()))


def _references_first(
    controllers: "tuple[SignalController, ...]",
) -> "tuple[SignalController, ...]":
    """*controllers* with each one's reference ahead of it, otherwise in order.

    A stable depth-first order: a controller is placed once the chain it is
    offset from has been.  A loop of references (which the authoring checks
    reject) is left where the walk meets it rather than looped over.
    """
    ordered: "list[SignalController]" = []
    placed: "set[int]" = set()
    for controller in controllers:
        chain: "list[SignalController]" = []
        seen: "set[int]" = set()
        node: "Optional[SignalController]" = controller
        while node is not None and id(node) not in placed and id(node) not in seen:
            chain.append(node)
            seen.add(id(node))
            node = node.reference
        for link in reversed(chain):
            ordered.append(link)
            placed.add(id(link))
    return tuple(ordered)
