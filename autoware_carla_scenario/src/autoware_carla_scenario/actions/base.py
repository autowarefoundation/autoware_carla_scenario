"""Base class for conditional actions executed during scenario tick loops."""

from __future__ import annotations

import enum
import logging
from dataclasses import dataclass
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, ClassVar, Optional

from ..enum_settings import bool_setting
from ..action_state import ActionState
from ..conditions.base import BaseCondition, refuse_post_run
from ..conditions.always_true import AlwaysTrueCondition
from ..adversity_event import AdversityEvent
from ..control_domain import ControlConflictError, ControlDomain
from ..entity_role import canonical_role_name
from ..waypoint_arrival import WaypointArrival

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

logger = logging.getLogger(__name__)

#: Re-exported so ``from .base import ActionState`` keeps working for callers
#: that already have the action in hand.
__all__ = ["ActionState", "BaseAction", "TickTiming", "check_required_blueprints"]

#: How far apart (m) the points of :meth:`BaseAction._path_ahead` are.
PATH_AHEAD_STEP_M = 0.5

#: What :meth:`BaseAction._control_bits` answers for a domain the action
#: commands as a whole: every bit, so it overlaps any other claim on it.
WHOLE_DOMAIN: int = -1


class TickTiming(enum.Enum):
    """When the action is evaluated within the tick loop."""

    PRE_TICK = "pre_tick"
    POST_TICK = "post_tick"


class BaseAction(ABC):
    """Abstract base for actions that fire when a condition is met.

    Subclasses must implement :meth:`execute`.  The action is registered on a
    :class:`~autoware_carla_scenario.BaseScenario` via
    :meth:`~autoware_carla_scenario.BaseScenario.register_pre_tick` or
    :meth:`~autoware_carla_scenario.BaseScenario.register_post_tick` depending
    on *timing*.

    Args:
        condition: A :class:`BaseCondition` whose :meth:`check` is called each
            tick.  When ``check`` returns a non-``None`` result the action's
            :meth:`execute` is invoked.  Defaults to
            :class:`AlwaysTrueCondition` (fires unconditionally).
        timing: Whether to run on the pre-tick or post-tick phase.
        once: If ``True`` (default), the action fires at most once.  After
            ``execute`` has been called the condition is no longer evaluated.
            With ``False`` it is checked on every tick, a run's included, so
            a stateful trigger sees them all, but it fires the action only
            from standby.
        until: A :class:`BaseCondition` that ends the run, on the first tick
            it returns a non-``None`` result -- the same "a result means it
            fired" convention the trigger uses, so a failing result ends the
            run too.  It is reset (:meth:`BaseCondition.reset`) as each run
            of a repeating action after its first begins, so a run never ends
            on what an earlier run left in it.  ``None`` (default) makes the action
            instantaneous: it is over on the tick after the one it was
            commanded on.
        reissue: Whether :meth:`execute` is called again on every tick of the
            run, overriding what the action would decide for itself.  ``None``
            (default) leaves that decision to
            :meth:`~BaseAction.reissues_while_running`.
        overrides: Whether the action, firing to command a control domain of
            an entity another action holds, takes it over, stopping that
            action, rather than raise
            :class:`~autoware_carla_scenario.control_domain.ControlConflictError`
            (default) -- :attr:`overrides`.

    Raises:
        ValueError: *label* is empty, or *condition* or *until* is a
            :class:`~autoware_carla_scenario.MetricCondition`, which is judged
            once the run is over and so would never fire on a tick.

    Firing and finishing are two different moments.  :meth:`execute` only
    *starts* the work -- a lane change request returns long before the vehicle
    is in the next lane -- so an action stays observable afterwards through
    *until*, and :attr:`state` reports where it is in the :class:`ActionState`
    lifecycle.  Anything reacting to a manoeuvre having finished has to wait for
    :attr:`ActionState.COMPLETE`; :attr:`done` only says the command went out.

    A run has two independent questions, and they are asked separately because
    the answers come from different places:

    * **When does it end?**  *until*, a condition -- the same kind the trigger
      is written in, which is what lets the two be read together.  This is
      about the world.
    * **Does :meth:`execute` repeat while it runs?**
      :meth:`reissues_while_running`.  This is about the *command*, not the
      manoeuvre: whether the thing the action called holds the intent by itself
      or has to be re-sent.  A TrafficManager target persists until it is
      changed; a command that walks a target towards a goal has to be re-sent
      on every tick to move it at all.

    Keeping them apart is what lets both shapes exist.  An action that hands
    work to the simulator and then watches for it to land -- a lane change
    request returns long before the vehicle is in the next lane -- says when it is over
    without ever repeating its command.  An action that keeps acting says both.

    Whether a command has to be reissued is a property of **whatever is driving
    the entity**, not of the scenario, so it has an injection point rather than
    being fixed by the action's class: see :meth:`reissues_while_running`.

    *until* and *reissue* are both independent of *once*, which says whether
    another run may begin once this one has ended.

    An action that reissues has an :meth:`execute` that runs many times, and
    must be written for it -- idempotent, or advancing the work by one tick.
    """

    #: What :meth:`reissues_while_running` answers when nothing was injected
    #: and the action does not decide for itself.  Overriding
    #: :meth:`_reissues_by_default` is the way to decide per instance.
    REISSUES_BY_DEFAULT: ClassVar[bool] = False

    label: str
    _condition: BaseCondition
    _timing: TickTiming
    _once: bool
    _until: Optional[BaseCondition]
    _reissue: Optional[bool]
    _done: bool
    _lifecycle: ActionState
    _overrides: bool
    _claims_control: bool
    _missing_reported: bool
    _unfit_reported: bool

    def __init__(
        self,
        label: str,
        condition: Optional[BaseCondition] = None,
        timing: TickTiming = TickTiming.POST_TICK,
        *,
        once: bool = True,
        until: Optional[BaseCondition] = None,
        reissue: Optional[bool] = None,
        overrides: bool = False,
    ) -> None:
        if not label:
            raise ValueError(
                f"{type(self).__name__}: label must not be empty. "
                "Provide a non-empty string to identify this action."
            )
        self.label = label
        # Read every tick, like a wrapper's condition, where a MetricCondition
        # (judged once the run is over) reads nothing: the action would stay
        # in STANDBY, or never end (#2287).
        if until is not None:
            refuse_post_run(until, f"{type(self).__name__} {label!r}: until")
        if condition is not None:
            refuse_post_run(condition, f"{type(self).__name__} {label!r}: condition")
            self._condition = condition
        else:
            self._condition = AlwaysTrueCondition()
        self._timing = timing
        # "false" would read as true (#3468).
        self._once = bool_setting("once", once)
        self._until = until
        self._reissue = None if reissue is None else bool_setting("reissue", reissue)
        self._done = False
        self._lifecycle = ActionState.STANDBY
        self._overrides = bool_setting("overrides", overrides)
        # False for an action another drives as a part of its own run (an
        # adversity's path), whose domains that one holds.
        self._claims_control = True
        self._missing_reported = False
        self._unfit_reported = False

    @property
    def timing(self) -> TickTiming:
        """The tick phase this action is bound to."""
        return self._timing

    @property
    def done(self) -> bool:
        """Whether this action has already fired (relevant when *once=True*)."""
        return self._done

    @property
    def state(self) -> ActionState:
        """Where this action is in its :class:`ActionState` lifecycle.

        Stored as ``_lifecycle`` rather than ``_state`` because subclasses
        already use ``_state`` for their own payload -- ``TrafficSignalAction``
        holds the light state it sets there.
        """
        return self._lifecycle

    @property
    def importance_sampling_weight(self) -> float:
        """The likelihood ratio the action has put on the run: ``1`` unless it
        samples what happens importance-sampled (NADE's
        :class:`~autoware_carla_scenario.AdversarialTrafficAction`).  A
        scenario's weight is the product of its actions'."""
        return 1.0

    @property
    def importance_sampled(self) -> bool:
        """Whether the action samples what happens importance-sampled, so that
        its run's outcome is recorded with :attr:`importance_sampling_weight`;
        ``False`` but for NADE's
        :class:`~autoware_carla_scenario.AdversarialTrafficAction`."""
        return False

    def take_adversity_events(self) -> list[AdversityEvent]:
        """The adversities the action sampled since it was last asked, for
        the run's log; none unless it samples them."""
        none: list[AdversityEvent] = []
        return none

    def take_waypoint_arrivals(self) -> list[WaypointArrival]:
        """The timed waypoints reached since the last call, for the run's
        log; none unless the action paces a route."""
        none: list[WaypointArrival] = []
        return none

    def take_spawns(self) -> list[tuple[str, int]]:
        """The ``(role, actor id)`` brought in since the last call, for the
        run's log; none unless the action brings entities in."""
        none: list[tuple[str, int]] = []
        return none

    def recorded_track(self, role: str) -> Optional[str]:
        """The recorded track the entity *role* brought in replays, for the
        run's log; ``None`` unless the action replays a recording."""
        return None

    def take_despawns(self) -> list[tuple[str, int]]:
        """The ``(role, actor id)`` removed since the last call, for the
        run's log; none unless the action removes entities."""
        none: list[tuple[str, int]] = []
        return none

    def check_world_blueprints(self, world: "carla.World") -> None:
        """Check requirements based on blueprint attributes rather than ids."""

    def required_blueprints(self) -> Mapping[str, frozenset[str]]:
        """The CARLA blueprints the action needs the server to have, checked
        once at setup (:func:`check_required_blueprints`): by what needs them
        (a label, in the error), the blueprint ids at least one of which must
        be there.  None by default."""
        return {}

    @property
    def sets_tire_friction(self) -> bool:
        """Whether the action sets the vehicles' grip (an
        :class:`~autoware_carla_scenario.EnvironmentAction` on a wet road):
        a scenario registering one has the vehicles spawned later follow it."""
        return False

    @property
    def needs_tick_loop(self) -> bool:
        """Whether the action has to run on the tick loop: it keeps acting
        after the tick it fired on (it reissues, or steps something along), or
        its run waits on an *until* the world has to reach.  One registered for
        initialization is put on the loop instead, from the first tick
        (:meth:`~autoware_carla_scenario.scenario_base.BaseScenario.register_init`):
        the initialization phase performs an action once and never ticks it
        again, so it would be left running with nothing driving it.

        By default, whether it :attr:`reissues_while_running` -- given
        ``reissue=True`` or reissuing on its own -- since nothing but the tick
        loop calls :meth:`execute` again.  An action that steps or waits on
        something itself says so by overriding this."""
        return self.reissues_while_running

    @property
    def reissues_while_running(self) -> bool:
        """Whether :meth:`execute` is called again on every tick of the run.

        Resolved in the order the knowledge is available:

        1. the *reissue* argument, when one was given.  That is the injection
           point for whoever knows what is driving the entity -- the same
           action against a backend whose command persists needs no repeat,
           and against one that holds only the last value needs one every tick.
        2. :meth:`_reissues_by_default`, which is the action's own answer.
        3. :attr:`REISSUES_BY_DEFAULT`, which that returns unless overridden.

        Not an override point itself: overriding it would lose step 1, and
        with it the ability to say from outside what a backend needs.
        """
        if self._reissue is not None:
            return self._reissue
        return self._reissues_by_default()

    def _reissues_by_default(self) -> bool:
        """The action's own answer for :meth:`reissues_while_running`.

        Override to decide per instance -- on how the action was configured, or
        by asking the entity what is driving it.  A class with one answer can
        set :attr:`REISSUES_BY_DEFAULT` instead.
        """
        return self.REISSUES_BY_DEFAULT

    @property
    def _yields_control(self) -> bool:
        """Whether the run gives the domains it holds to any action that
        fires to command one, ``overrides`` or not: stopped as an override
        stops it (:meth:`_stop_overridden`), with no
        :class:`~autoware_carla_scenario.control_domain.ControlConflictError`.
        ``False`` by default; asked as the newcomer fires.  For a run that is
        only finishing what it did -- a vehicle braked to rest at the end of
        its path -- which nothing written after it should have to override.
        """
        return False

    def _control_claims(self) -> list[tuple[str, ControlDomain]]:
        """The ``(entity, domain)`` the action commands when it fires
        (:mod:`~autoware_carla_scenario.control_domain`); none unless it
        moves, steers, lights or animates an entity.  Asked as it fires, so
        the answer may depend on what the entity is."""
        none: list[tuple[str, ControlDomain]] = []
        return none

    def _control_bits(self, domain: ControlDomain) -> int:
        """Which part of *domain* the action commands, as a bit mask: two
        actions on the same domain of an entity conflict only where their
        masks share a bit.  :data:`WHOLE_DOMAIN` (every bit) by default;
        the lighting actions answer the bits of CARLA's light state they
        write (#4441), so headlights and an indicator switched in one tick
        both apply.  A claim of no bits is not taken."""
        return WHOLE_DOMAIN

    def _take_control(self, world: "carla.World", at: float) -> None:
        """Take the domains the action commands as it fires at *at*: for its
        run if it runs on, else for this tick.

        Raises:
            ControlConflictError: If another action holds one of them.
        """
        if not self._claims_control:
            return
        claims = self._control_claims()
        if not claims:
            return
        runs = self._until is not None or self.reissues_while_running
        for stopped in _SLOTS.take(self, claims, at, runs):
            stopped._stop_overridden(world, self._control_name)
        self._take_lights(claims)

    def _take_lights(self, claims: list[tuple[str, ControlDomain]]) -> None:
        """Tell the traffic backend of each vehicle of *claims* whose lights
        the action switches -- those a backend may switch too
        (:func:`~autoware_carla_scenario.utils.vehicles.traffic_manager_light_bits`)
        -- that they are the scenario's from now on
        (:meth:`~autoware_carla_scenario.traffic.base.TrafficBackend.take_lights`):
        the lights a lighting action sets stay so until set again, which a
        TrafficManager lighting the vehicle would undo the next tick.  The
        siren lights alone take nothing: no backend switches them."""
        from ..entity.registry import find_vehicle_entity  # noqa: PLC0415
        from ..utils.vehicles import traffic_manager_light_bits  # noqa: PLC0415

        managed = 0
        for named, domain in claims:
            if domain != ControlDomain.LIGHTING:
                continue
            if managed == 0:
                managed = traffic_manager_light_bits()
            bits = self._control_bits(domain)
            if bits & managed == 0:
                continue
            # Any object may be registered (register_entity): one that is
            # no BackendDriven has no backend to take its lights from.
            take = getattr(find_vehicle_entity(named), "take_lights", None)
            if callable(take):
                take(bits)

    @property
    def _control_name(self) -> str:
        """How a control conflict names the action: its class and label."""
        return f"{type(self).__name__} '{self.label}'"

    @property
    def overrides(self) -> bool:
        """Whether the action, firing to command a control domain another
        action holds, takes it over -- stopping that action, as OpenSCENARIO
        has every action do -- rather than raise
        :class:`~autoware_carla_scenario.control_domain.ControlConflictError`
        (the default).  Read as the action fires."""
        return self._overrides

    def _stop_overridden(
        self, world: "carla.World", by: str, *, despawned: str = ""
    ) -> None:
        """Stop the run, overridden by the action *by*: OpenSCENARIO's stop
        transition, to ``completeState``; what it held is given back.

        With *despawned*, the entity of that name the run held left the
        scenario instead (:func:`stop_control_of`, #3317): stopped the same
        way, logged as such."""
        if despawned:
            logger.info(
                "%s stopped: its entity '%s' was despawned (%s)",
                self._control_name,
                despawned,
                by,
            )
        else:
            logger.info("%s overridden by %s", self._control_name, by)
        self._lifecycle = ActionState.COMPLETE
        self._stopped(world)

    def _stopped(self, world: "carla.World") -> None:
        """Undo what the run left in place, now that it is stopped before its
        end -- an entity it took from its driver, given back.  Nothing unless
        the action takes one."""
        return

    def _report_missing(self) -> bool:
        """Whether to log that the entity the action names is not in the
        world: ``True`` the first time it is asked in a run, ``False`` after.

        An entity despawned (:class:`~.despawn.DespawnAction`), or never
        spawned, is looked up again on every tick an action still naming it
        executes -- every tick for one that reissues or repeats -- and saying
        so each time only floods the log (#2430).  The action logs it once and
        does nothing; :meth:`reset` lets the next run say it again.
        """
        if self._missing_reported:
            return False
        self._missing_reported = True
        return True

    def _report_unfit(self) -> bool:
        """Whether to log that the entity the action names is in the world but
        is not one it can act on (a walker for an action on a vehicle's lights,
        an ego not driven through the HILS bridge): ``True`` the first time it
        is asked in a run, ``False`` after.

        What an entity is does not change while a run lasts, so an action that
        repeats or reissues would say the same thing on every tick (#3470).
        Kept apart from :meth:`_report_missing`, so an entity that is first
        missing and then spawns as the wrong kind is still said to be that.
        :meth:`reset` lets the next run say it again.
        """
        if self._unfit_reported:
            return False
        self._unfit_reported = True
        return True

    def _retime_path(
        self, target_speed: float, rate: float, at: float, delay: float = 0.0
    ) -> str:
        """Change the pace of the path run this action drives its entity
        along, from scenario time *at*: to *target_speed* (m/s) at *rate*
        (m/s²), the ramp starting *delay* seconds after *at* (the pace held
        until then) -- what a :class:`~.follow_speed.FollowSpeedAction` asks
        of the action holding its entity's longitudinal control.

        Returns:
            ``""`` once retimed, else why not: by default, that the action
            drives no entity along a path
            (:class:`~._trajectory_run.TrajectoryRun` does).
        """
        return f"{self._control_name} does not drive it along a path"

    def _path_position(
        self, x: float, y: float, at: float
    ) -> Optional[tuple[float, float, float]]:
        """Where the entity this action drives along a path is on it at
        scenario time *at*, against the CARLA world point ``(x, y)``:
        ``(metres left to the point along the path, the run's pace in m/s,
        how far the point lies off the path in m)`` -- what an
        :class:`~.arrive_together.ArriveTogetherAction` reads of the action
        holding an entity's longitudinal control.

        Returns:
            ``None`` by default: the action drives no entity along a path
            (:class:`~._trajectory_run.TrajectoryRun` does).
        """
        return None

    def _path_ahead(self, at: float) -> list[tuple[float, float]]:
        """The path this action drives its entity along, from where the
        entity is on it at scenario time *at* to its end (a lap of a closed
        one), as CARLA world points about :data:`PATH_AHEAD_STEP_M` apart --
        where an :class:`~.arrive_together.ArriveTogetherAction` looks for
        the crossing of two paths.

        Returns:
            No points by default: the action drives no entity along a path.
        """
        none: list[tuple[float, float]] = []
        return none

    def _places_its_entity(self) -> bool:
        """Whether this action moves its entity by placing it on its path
        every tick (a kinematic replay), heading the path's tangent, rather
        than driving it -- where a driven car heads short of a curve's
        tangent by its slip angle (:func:`~._path_crossing.find_reference_meeting`).

        Returns:
            ``False`` by default.
        """
        return False

    def _release_control(self) -> None:
        """Give back the domains the action took, as its run ends."""
        _SLOTS.release(self)

    def _hold_for_the_trigger_tick(self) -> None:
        """Hold the domains the run took for the tick it fired on alone, now
        that it is over the moment it was commanded: taken as one that runs
        on (it has an *until*, or was waiting for something), the run turned
        out to end on its trigger's call -- what it waited for is already
        there -- so it holds them as an instantaneous action does, rather
        than into the tick its *until* is next asked on (#2658, #2687).
        Called from :meth:`execute` on the trigger's call; nothing for an
        action that took no domain."""
        _SLOTS.hold_for_the_tick(self)

    def _resume_control(self) -> bool:
        """Hold again, for the rest of the run, what the run took and
        :meth:`held for the trigger's tick alone <_hold_for_the_trigger_tick>`,
        now that it turns out to run on after all -- if it still holds it:
        no other action has taken it since, and its entity has not left.

        Returns:
            Whether the run holds what it commands (trivially, for an action
            that took no domain); ``False`` leaves the holds as they were.
        """
        if not self._claims_control:
            return True
        return _SLOTS.resume(self, self._control_claims())

    def close(self) -> None:
        """Close the action's trigger and its *until* condition, at the run's
        end (:meth:`BaseCondition.close`), and give back what it controls."""
        self._release_control()
        self._condition.close()
        if self._until is not None:
            until: BaseCondition = self._until
            until.close()

    def reset(self) -> None:
        """Back to standby, never fired, before a run begins, and reset the
        trigger and the *until* condition (:meth:`BaseCondition.reset`).

        An action a scenario registers in ``__init__`` is the same object on
        every run of it -- a retry, or a second ``run_all()``
        (:meth:`~autoware_carla_scenario.BaseScenario._reset_registrations`)
        -- so the runner resets it before each one: a ``once`` action that
        fired in an earlier run fires again in this one.  An action that
        keeps state of its own across ticks clears it here too.
        """
        self._done = False
        self._lifecycle = ActionState.STANDBY
        self._missing_reported = False
        self._unfit_reported = False
        self._condition.reset()
        if self._until is not None:
            until: BaseCondition = self._until
            until.reset()

    @abstractmethod
    def execute(self, world: "carla.World") -> None:
        """Perform the action.

        Called when the condition is satisfied, and then again on every tick
        of the run when :meth:`reissues_while_running` is true -- see
        :class:`BaseAction` for what that asks of an implementation.

        Args:
            world: The CARLA world instance.
        """
        ...

    def _settle_start(self, world: "carla.World", elapsed: float) -> None:
        """Step one that fired out of ``startTransition`` without running it
        again or looking at its trigger: under way, or -- one that ended the
        moment it was commanded and does not reissue -- complete (standby for
        a repeating one).  For the init phase, which has no ticks for an
        action's lifecycle to step through."""
        if self._lifecycle is not ActionState.START_TRANSITION:
            return
        # Nothing ticks it again: what it commanded is left to the entity's
        # driver (an action that keeps acting is put on the tick loop
        # instead), so it controls nothing from here.
        self._release_control()
        self._lifecycle = ActionState.RUNNING
        if self.reissues_while_running:
            return
        if self._until is None or self._until.check(world, elapsed) is not None:
            self._lifecycle = (
                ActionState.COMPLETE if self._once else ActionState.STANDBY
            )

    def _watch_trigger(self, world: "carla.World", elapsed: float) -> None:
        """Check the trigger of a repeating action on a tick it cannot fire
        on (its run is under way, or ending), dropping the result: a stateful
        trigger -- a :class:`~..conditions.persistent.PersistentCondition`
        timing a hold, a :class:`~..conditions.sticky.StickyCondition`
        latching -- has to see every tick to be right on the one it is next
        asked on (#2219), as the children of an ``And`` / ``Or`` do (#663).
        Not for a ``once`` action, which never asks it again."""
        if self._once:
            return
        self._condition.check(world, elapsed)

    def tick(self, world: "carla.World", elapsed: float) -> None:
        """Evaluate the condition and, if met, run :meth:`execute`.

        Called by the scenario runner's tick loop with the current elapsed
        time so that time-based conditions work correctly.

        Args:
            world: The CARLA world instance.
            elapsed: Simulated seconds since the run began.
        """
        # Transitions are resolved before the trigger is looked at, so a
        # repeating action is back in standby in time to fire again on this
        # tick -- `once=False` has always meant "every tick the condition
        # holds", and going through the lifecycle must not slow that down.
        just_started = False
        if self._lifecycle is ActionState.START_TRANSITION:
            self._lifecycle = ActionState.RUNNING
            just_started = True

        if self._lifecycle is ActionState.RUNNING:
            # Read once: an override may ask the entity what drives it, and the
            # answer has to be the same for both uses below.
            reissues = self.reissues_while_running
            if reissues:
                # Every tick of the run, this one included.  The trigger's
                # `execute` ran on the *previous* tick -- entering
                # `runningState` is what this tick did -- so standing down here
                # would leave a frame with no command in it.
                self.execute(world)
            # Asked second, and separately: what ends the run is a question
            # about the world, not about whether the command had to be re-sent.
            # No `until` means there was nothing to wait for.
            finished = (
                self._until is None or self._until.check(world, elapsed) is not None
            )
            if not finished:
                # A repeating action cannot start a second run on top of one
                # that has not finished: its trigger is checked, so that a
                # stateful one sees this tick, but what it says is dropped.
                self._watch_trigger(world, elapsed)
                return
            self._lifecycle = ActionState.END_TRANSITION
            self._release_control()
            if not just_started or self._until is not None or reissues:
                # A manoeuvre that genuinely took time holds `endTransition`
                # for a tick, so a condition can watch for it.  An action given
                # an `until` condition, or one that reissues, is never the
                # instantaneous case: the first was waiting on the world and
                # the second was acting.  Holding the transition is also what
                # stops a reissuing action from beginning its next run in the
                # tick it ended this one, which would put two commands in one
                # frame.  One that finished the moment it was commanded never
                # ran, and pausing on a transition it passed straight through
                # would only make every instantaneous action a tick slower to
                # repeat.
                self._watch_trigger(world, elapsed)
                return

        if self._lifecycle is ActionState.END_TRANSITION:
            # A repeating action goes back to standby to be triggered again,
            # which is what OpenSCENARIO does for an element with a maximum
            # execution count above one.
            self._lifecycle = (
                ActionState.COMPLETE if self._once else ActionState.STANDBY
            )

        if self._lifecycle is not ActionState.STANDBY:
            return

        result = self._condition.check(world, elapsed)
        if result is None:
            return
        logger.info(
            "%s triggered: %s",
            type(self).__name__,
            result.message,
        )
        # Before it commands anything: a conflict raises with the entity
        # untouched.
        self._take_control(world, elapsed)
        if self._done and self._until is not None:
            # Each run waits on its own `until`: a latch, or a hold timed, in
            # an earlier run of a repeating action is not this run's (#2219).
            # Only from the second run on: the runner reset it before the
            # first, and resetting it again there would only clear what a
            # condition shared with the scenario (a success condition, a
            # collision sensor) had seen.  Before `execute`, so what that
            # sets up for it is kept.
            run_until: BaseCondition = self._until
            run_until.reset()
        self.execute(world)
        self._done = True
        # Held for this whole tick, so a condition watching `startTransition`
        # has a tick on which to see it.
        self._lifecycle = ActionState.START_TRANSITION


@dataclass
class _Hold:
    """A control domain taken by an action."""

    owner: BaseAction
    at: float
    runs: bool


#: A hold's key: the entity's canonical name, the domain's value, and the
#: bits of the domain it holds (:meth:`BaseAction._control_bits`).
_HoldKey = tuple[str, str, int]


class _ControlSlots:
    """Who holds each control domain of each entity
    (:mod:`~autoware_carla_scenario.control_domain`).

    An entity is keyed on its :func:`canonical_role_name`, so the ego is one
    entity under each of its names (``"Ego"``, ``"ego"``, ``"hero"``): two
    actions commanding it under two of them conflict (#2273).  A release is
    by owner, so it frees whatever name the domain was taken under.

    A domain is held in parts, by bit mask (:meth:`BaseAction._control_bits`):
    actions whose masks on it share no bit hold it side by side.
    """

    _holds: dict[_HoldKey, _Hold]

    def __init__(self) -> None:
        self._holds = {}

    def take(
        self,
        owner: BaseAction,
        claims: list[tuple[str, ControlDomain]],
        at: float,
        runs: bool,
    ) -> list[BaseAction]:
        """Take each ``(entity, domain)`` of *claims* for *owner*, fired at
        scenario time *at*: until it is :meth:`released <release>` if it
        *runs* on, else for that tick alone.

        Returns:
            The actions it took a domain over from (*owner* overrides), each
            released of everything it held, to be stopped.

        Raises:
            ControlConflictError: If another action holds one of them and
                *owner* does not override; none is taken then.
        """
        overridden: list[BaseAction] = []
        keys = self._keys(owner, claims)
        for key in keys:
            # Every action holding a bit of it: holders of disjoint parts of
            # the bits taken are all overridden, not only the first (#4441).
            for holder in self._holders(key, at):
                if not owner.overrides and not holder._yields_control:
                    raise ControlConflictError(
                        key[0],
                        ControlDomain(key[1]),
                        holder._control_name,
                        owner._control_name,
                    )
                if not any(stopped is holder for stopped in overridden):
                    overridden.append(holder)
        for stopped in overridden:
            self.release(stopped)
        for key in keys:
            # Every live hold on these bits was overridden and released just
            # now, so what still overlaps them is a hold of a past tick.
            for over in [k for k in self._holds if _overlap(k, key)]:
                del self._holds[over]
            self._holds[key] = _Hold(owner, at, runs)
        return overridden

    @staticmethod
    def _keys(
        owner: BaseAction, claims: list[tuple[str, ControlDomain]]
    ) -> list[_HoldKey]:
        """The key of each of *claims* of *owner*'s, with the bits it takes;
        a claim of no bits is left out, as it takes nothing."""
        keys: list[_HoldKey] = []
        for named, domain in claims:
            bits = owner._control_bits(domain)
            if bits != 0:
                keys.append((canonical_role_name(named), domain.value, bits))
        return keys

    def release(self, owner: BaseAction) -> None:
        """Give back what *owner* took."""
        for key in [k for k, hold in self._holds.items() if hold.owner is owner]:
            del self._holds[key]

    def release_entity(self, entity: str) -> list[BaseAction]:
        """Drop every hold on any domain of *entity* (under any of its names),
        now that it has left the scenario (#3317).

        Returns:
            The distinct actions among them that held a domain for their
            run, to be stopped: one that held it for the tick it fired on
            alone has nothing left to stop.  What else they hold is kept
            here; the caller releases it as it stops them.
        """
        key_entity = canonical_role_name(entity)
        owners: list[BaseAction] = []
        for key in [k for k in self._holds if k[0] == key_entity]:
            hold = self._holds.pop(key)
            if hold.runs and not any(o is hold.owner for o in owners):
                owners.append(hold.owner)
        return owners

    def hold_for_the_tick(self, owner: BaseAction) -> None:
        """Hold what *owner* took for the tick it took it at alone, rather
        than until it is released.  For an action that commands nothing
        after that tick: one that goes on reissuing would do so unheld."""
        for key in [k for k, hold in self._holds.items() if hold.owner is owner]:
            held = self._holds[key]
            self._holds[key] = _Hold(owner, held.at, False)

    def resume(
        self, owner: BaseAction, claims: list[tuple[str, ControlDomain]]
    ) -> bool:
        """Hold each ``(entity, domain)`` of *claims* that *owner* holds for
        the tick it took it at (:meth:`hold_for_the_tick`) until it is
        released again -- all of them, or none if another action has taken
        one since or its entity left (:meth:`release_entity`).

        Returns:
            Whether *owner* holds all of *claims* for its run now.
        """
        keys = self._keys(owner, claims)
        for key in keys:
            if key not in self._holds or self._holds[key].owner is not owner:
                return False
        for key in keys:
            held = self._holds[key]
            self._holds[key] = _Hold(owner, held.at, True)
        return True

    def holder(
        self, entity: str, domain: ControlDomain, at: float
    ) -> Optional[BaseAction]:
        """The action holding *domain* of *entity* (any part of it) at
        scenario time *at*, or ``None``."""
        return self._holder(
            (canonical_role_name(entity), domain.value, WHOLE_DOMAIN), at
        )

    def _holder(self, wanted: _HoldKey, at: float) -> Optional[BaseAction]:
        """The first action holding any bit of *wanted* at scenario time
        *at*, or ``None``."""
        holders = self._holders(wanted, at)
        if not holders:
            return None
        return holders[0]

    def _holders(self, wanted: _HoldKey, at: float) -> list[BaseAction]:
        """Each action holding any bit of *wanted* at scenario time *at*,
        once, in the order they took it."""
        holders: list[BaseAction] = []
        for key, hold in self._holds.items():
            if not _overlap(key, wanted) or not (hold.runs or hold.at == at):
                continue
            if not any(held is hold.owner for held in holders):
                holders.append(hold.owner)
        return holders

    def clear(self) -> None:
        """Forget every hold."""
        self._holds = {}


def _overlap(key: _HoldKey, other: _HoldKey) -> bool:
    """Whether two holds' keys are on the same domain of the same entity and
    share a bit of it."""
    return key[0] == other[0] and key[1] == other[1] and (key[2] & other[2]) != 0


#: Who controls which entity: process-wide, as the entity registry is.
_SLOTS = _ControlSlots()


def control_holder(entity: str, domain: ControlDomain, at: float) -> Optional[str]:
    """The :attr:`~BaseAction._control_name` of the action holding *domain* of
    *entity* at scenario time *at*, or ``None``."""
    held = _SLOTS.holder(entity, domain, at)
    if held is None:
        return None
    holder: BaseAction = held
    return holder._control_name


def control_holding(
    entity: str, domain: ControlDomain, at: float
) -> Optional[BaseAction]:
    """The action holding *domain* of *entity* at scenario time *at*, or
    ``None`` (:func:`control_holder` names it)."""
    return _SLOTS.holder(entity, domain, at)


def stop_control_of(world: "carla.World", entity: str, by: str) -> list[BaseAction]:
    """End the runs holding a control domain of *entity*, which has left the
    scenario (despawned), as an override ends them: each is released of
    every domain it holds -- of other entities too -- and stopped, to
    ``completeState``, its :meth:`~BaseAction._stopped` hook run with the
    entity gone (#3317).  Otherwise their *until* (a lane change settling, a
    speed reached) never holds for an entity no longer there: they would run
    for ever, keep its domains from an entity spawned again under its name,
    and a reissuing one would drive that entity.

    Nothing when no run holds it (a despawn after the run has ended).

    Args:
        world: The CARLA world, for the stopped runs' hooks.
        entity: The ``role_name`` of the entity gone.
        by: What took it out, for the log.

    Returns:
        The runs stopped.
    """
    stopped = _SLOTS.release_entity(entity)
    for run in stopped:
        _SLOTS.release(run)
    for run in stopped:
        try:
            run._stop_overridden(world, by, despawned=entity)
        except ControlConflictError:
            raise
        except RuntimeError:
            # A hook commanding the destroyed actor: the run is stopped all
            # the same, but say what failed (#3317).
            logger.warning(
                "%s: stopping it for '%s', despawned, failed",
                run._control_name,
                entity,
                exc_info=True,
            )
    return stopped


def reset_control_slots() -> None:
    """Forget who controls which entity, as a run begins: what an action of a
    previous run that never finished held is not this run's."""
    _SLOTS.clear()


def check_required_blueprints(
    actions: Sequence[BaseAction],
    world: "carla.World",
    library: Optional["carla.BlueprintLibrary"] = None,
) -> None:
    """Refuse a scenario, at setup, one of whose *actions* needs blueprints
    none of which the server has (:meth:`BaseAction.required_blueprints`).

    Such an action -- a prop, a construction zone, on a server without
    ``static.prop.*`` -- would put nothing in the scene, and the run would be
    judged, passed or failed, on a scene without what it was written to test.
    It errors instead, with no verdict, as a run does whose route search
    matches nothing on the map or whose vehicle has no blueprint on
    the server: the scenario cannot be run on this server.  Checked at setup,
    before the warm-up and the drive up to the action's trigger, and whether
    or not its trigger ever holds (docs/adversity.md, "Construction zones").
    The world's blueprint library is read once, and only when an action
    needs a blueprint -- or is *library*, read already.

    Raises:
        ValueError: Naming the action's label and the blueprints it needs.
    """
    for action in actions:
        action.check_world_blueprints(world)
    wanted = [needs for needs in (a.required_blueprints() for a in actions) if needs]
    if not wanted:
        return
    if library is None:
        library = world.get_blueprint_library()
    for needs in wanted:
        for label, alternatives in needs.items():
            if any(len(library.filter(name)) > 0 for name in alternatives):
                continue
            names = ", ".join(repr(name) for name in sorted(alternatives))
            raise ValueError(
                f"{label}: the server has none of the blueprints it needs "
                f"({names}); the scenario cannot be run on this server"
            )
