"""Set-speed action: command a vehicle's target speed during a run."""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Optional, Union, cast

from ..enum_settings import bool_setting
from ..action_state import ActionState
from ..conditions.always_true import NeverCondition
from ..conditions.base import BaseCondition, ScenarioResult, find_actor_by_role_name
from ..constants import tick_seconds
from ..conditions.comparison import ComparisonRule
from ..conditions.composition.base import CompositionCondition, entity_axes
from ..conditions.composition.distance_measure import _box_centre, half_extent_along
from ..conditions.composition.speed import SpeedCondition
from ..conditions.entity_existence import find_present_actor_by_role_name
from ..entity.commanded_speed import command_speed
from ..entity.registry import fail_if_pedestrian, find_vehicle_entity
from ..entity_role import EntityRole
from ..kinematics import Vector3
from ..kinematics.walker_motion import (
    WalkerVelocities,
    is_walker,
    simulated_seconds,
)
from ..traffic.base import entity_actor_gone
from ..traffic.driven import BackendDriven
from ..control_domain import ControlDomain
from .base import BaseAction, TickTiming
from ..number_settings import is_finite
from ..value_text import shown

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

logger = logging.getLogger(__name__)

__all__ = ["SetSpeedAction", "ARRIVAL_TOLERANCE_KMH", "ARRIVAL_TOLERANCE_FRACTION"]

#: How close to the target counts as having arrived, in km/h, at the least.
#:
#: The run ends on the *vehicle's* speed rather than on a stopwatch, so it needs
#: a band: whatever drives the vehicle is chasing a target under its own control
#: law and will sit near it rather than exactly on it.
ARRIVAL_TOLERANCE_KMH: float = 0.5

#: The arrival band's share of the target, where that is wider than
#: :data:`ARRIVAL_TOLERANCE_KMH`.
#:
#: A controller settles a little short of its target -- the TrafficManager's
#: by about 1.5-2 % -- so a fixed band would leave a fast target never
#: reached (#3432): 80 km/h is reached within 2.4 km/h.
ARRIVAL_TOLERANCE_FRACTION: float = 0.03

#: How far a rate-limited command may lead the vehicle's speed beyond the
#: tick's step, in km/h, at the least, and as a share of that speed where that
#: is wider.
#:
#: The commanded target is walked at the rate on its own clock, so a vehicle
#: lagging the walk by its controller's usual shortfall (a few km/h) is not
#: slowed by it; one held up by traffic or a speed limit, trailing by more than
#: this, has the command held this far ahead of it rather than run off to the
#: target.
_LEAD_MIN_KMH: float = 5.0
_LEAD_FRACTION: float = 0.1

_KMH_PER_MS: float = 3.6


class _ResolvedTarget:
    """The target read from the reference for this run (``None`` until
    read), shared with the condition that says it arrived."""

    kmh: Optional[float]

    def __init__(self) -> None:
        self.kmh = None


class _ReachedResolvedTarget(CompositionCondition):
    """A rate-limited relative change's arrival: the entity within the
    arrival band (:func:`_arrival_tolerance_kmh`) of :class:`_ResolvedTarget`."""

    _resolved: _ResolvedTarget

    def __init__(
        self,
        entity_name: Union[EntityRole, str],
        resolved: _ResolvedTarget,
        *,
        label: str,
    ) -> None:
        super().__init__(entity_name=entity_name, label=label)
        self._resolved = resolved

    def _check(self, world: "carla.World", elapsed: float) -> Optional[ScenarioResult]:
        target = self._resolved.kmh
        if target is None:
            return None
        assert self._entity_name is not None  # noqa: S101
        actor = find_actor_by_role_name(world, self._entity_name)
        if actor is None:
            return None
        speed = _actor_speed_kmh(actor)
        if abs(speed - target) > _arrival_tolerance_kmh(target):
            return None
        return ScenarioResult(
            passed=True,
            message=(
                f"Entity '{self._entity_name}' reached {speed:.1f} km/h, "
                f"its relative target {target:.1f} km/h"
            ),
            elapsed_seconds=elapsed,
        )


def _arrival_tolerance_kmh(target_kmh: float) -> float:
    """The arrival band around *target_kmh*: :data:`ARRIVAL_TOLERANCE_KMH`, or
    :data:`ARRIVAL_TOLERANCE_FRACTION` of the target where that is wider."""
    return max(ARRIVAL_TOLERANCE_KMH, ARRIVAL_TOLERANCE_FRACTION * target_kmh)


def _actor_speed_kmh(actor: "carla.Actor") -> float:
    """*actor*'s speed in km/h."""
    velocity = actor.get_velocity()
    return (velocity.x**2 + velocity.y**2 + velocity.z**2) ** 0.5 * _KMH_PER_MS


class SetSpeedAction(BaseAction):
    """Command a vehicle to drive at a new speed.

    The framework could say what speed a vehicle *started* at and nothing
    else, so "the car ahead brakes to 3 m/s once the ego is within 30 m" had no
    way of being written.  This is that missing half.

    What the command reaches depends on what drives the vehicle: the intent
    goes to the entity, which carries it to its traffic backend.  For a
    TrafficManager-driven vehicle that is ``set_desired_speed``.

    **The target is a target.** Whatever drives the vehicle gets it there under
    its own acceleration limits, so commanding a speed is not commanding a
    velocity, and an immediate change of target is not an immediate change of
    speed.

    Giving *rate_kmh_s* asks for the change to be made no faster than that.  It
    is honoured by walking the commanded target up or down at the rate, on its
    own clock, from the vehicle's speed when the run began: ``rate_kmh_s *
    tick_seconds`` each tick, stopping on the target.  OpenSCENARIO's
    ``dynamicsShape: linear`` with ``dynamicsDimension: rate`` is this.  The
    walk is not re-anchored on the measured speed every tick: a controller
    settles a little short of its target (the TrafficManager's by about
    1.5-2 %), and a command one step ahead of the vehicle would then leave it
    standing still, the more so the shorter the tick (#3432).  It is still tied
    to the vehicle, which is why the number means something: the command never
    leads the vehicle's **actual** speed by more than a step and a band
    (5 km/h, or 10 % of that speed where that is wider), far more than a
    controller's usual shortfall or lag, so a vehicle held up by traffic or a
    speed limit simply takes longer rather than being chased by a target it
    never reached.  A vehicle released from such a hold may briefly close that
    band faster than the rate, before the walk carries on at the rate.

    **Closing on the reference.**  A driver that follows the vehicle in front
    on its own terms takes over from the command once that vehicle is close
    enough, and brakes for it however hard it takes: the TrafficManager does
    within its look-ahead, ``2.5 + (0.36 * v)**2`` m past the vehicle's front
    at ``v`` m/s and, as it is laid on its 5 m apart waypoints, up to three
    spacings beyond
    (:meth:`~autoware_carla_scenario.traffic.base.TrafficBackend.following_reach_m`),
    at 4-7 m/s² for a vehicle that comes up on it a few m/s faster.  So with
    *relative_to* and a rate, while the reference is ahead in the vehicle's
    path (going its way, overlapping its width), the walk heads no
    faster than the reference's speed plus what the vehicle can shed at the
    rate -- less the deceleration the reference is braking at -- before that
    distance: ``v_ref + sqrt(2 * a * (gap - reach))``.  A vehicle sent to
    come up behind another (``delta_kmh`` above it) slows to its speed at the
    rate as it closes, and keeps behind at that distance; one that would
    stay ahead is not held.  A backend whose driver keeps its own
    deceleration limits when it follows (SUMO's) answers no distance, and
    nothing is held.

    **A target relative to another entity.**  With *relative_to*, the target
    is that entity's speed times *factor* plus *delta_kmh* (OpenSCENARIO's
    ``RelativeTargetSpeed``; a result below 0 is 0): ``relative_to="ego",
    delta_kmh=10`` drives 10 km/h faster than the ego.  A walker's speed is
    measured from where it moved (CARLA reports a walker on its controller
    standing).  Without *continuous* the target is read once, when the action
    fires (each time, for a repeating one), and held for that run -- a
    rate-limited change then completes when the vehicle reaches it, as an
    absolute one does.  With *continuous* it is read again every
    tick, so the vehicle keeps following the other's speed; such an action
    never arrives, and runs until the scenario ends (or its *until* holds).
    A reference that is not in the scene (not spawned yet, or parked out of
    sight) gives no target: nothing is commanded until it is -- or, given
    *otherwise_kmh*, that is the target meanwhile.  *max_kmh* caps the
    target.  *relative_to* may name an entity selector
    (:mod:`~autoware_carla_scenario.actions.entity_selection`): a continuous
    one then follows whichever entity it picks each tick, and *otherwise_kmh*
    holds while it picks none.  On the tick
    loop an immediate relative change (no *rate_kmh_s*, not *continuous*, no
    *until*) is therefore held
    :attr:`~autoware_carla_scenario.action_state.ActionState.RUNNING`, and
    tried again every tick, until the reference's speed has been read and the
    target commanded once -- a walker's first read gives none, since its speed
    is measured from a move, nor does its first read after ticks it was not
    read (absent, hidden under the map, or a selector's pick elsewhere),
    since its move over the gap is not its speed now (#4600) -- and then
    completes as an absolute immediate
    change does (#2658).  While it waits it keeps the vehicle's longitudinal
    control, so another speed action on the vehicle that does not
    *overrides* conflicts with it meanwhile.  A vehicle that is not there
    (despawned) is not waited for: the run ends, holding its control for the
    trigger's tick alone, as an absolute immediate change does.  Registered
    for initialization it gets one try in that phase, as an absolute
    immediate change does: commanded if the reference has a speed then, else
    nothing.
    With an explicit *reissue* it does not wait: ``reissue=False`` gets one
    try, and ``reissue=True`` is sent again for its run as an absolute
    immediate change is, whether or not the reference had a speed.

    ``duration`` is deliberately not offered.  A transition stated as a time
    would have to be interpolated open-loop, and a TrafficManager that could
    not keep up would leave the commanded value describing a manoeuvre that
    never happened -- the scenario's number kept while its meaning changed.

    A rate-limited change holds the action
    :attr:`~autoware_carla_scenario.action_state.ActionState.RUNNING` until the
    vehicle is within the arrival band of the target --
    :data:`ARRIVAL_TOLERANCE_KMH`, or :data:`ARRIVAL_TOLERANCE_FRACTION` of the
    target where that is wider, so a controller settled a little short of a
    fast target has arrived -- and ``completeState`` means the vehicle got
    there rather than that the commands stopped.  On arriving the target itself
    is commanded, so that is what the vehicle is left holding.  A vehicle that
    never gets there never completes, which is the same answer a lane change
    that does not happen gives.  Without an *until* given, a vehicle that is
    not there (despawned) when it fires is not waited for: the run holds its
    control for the trigger's tick alone and ends, passing
    ``endTransition`` as a reissuing action does (#3469).  A vehicle that is
    there again before the run has ended is walked to the target after all,
    the run holding its control again, unless another action took it
    meanwhile.  An *until* given is still waited for.

    Args:
        entity_name: ``role_name`` of the vehicle to command.
        target_speed_kmh: The speed to hold, in km/h.  Given unless
            *relative_to* is, never with it.
        rate_kmh_s: Most the commanded speed may change per second.  ``None``
            (default) commands the target at once.
        condition: Trigger condition (see :class:`BaseCondition`).
        timing: Tick phase.
        label: Human-readable identifier.
        once: If ``True`` (default) the action fires at most once.
        overrides: Take over a control domain of the entity another action
            holds (:attr:`~BaseAction.overrides`).
        until: Overrides what counts as having arrived.  Defaults to the
            vehicle being within the arrival band of the target (above) for
            a rate-limited change, and to nothing at all for an immediate
            one -- there is no manoeuvre to wait for when the target is simply
            handed over (an immediate relative one waits for its target to be
            read and commanded once, above).
        reissue: Overrides whether the command is re-sent every tick.  It is
            the injection point for an *immediate* change, whose single call a
            backend that does not hold its target would need repeated.  A
            rate-limited change has no such choice: the seam carries a target
            and not a rate, so the walk advances only by being re-sent, and
            ``reissue=False`` beside a rate is refused rather than left to
            stall one step short.
        relative_to: ``role_name`` of the entity whose speed the target is
            relative to; ``None`` (default) for an absolute target.
        delta_kmh: Added to the reference's speed (times *factor*), in
            km/h; negative for slower.  Only with *relative_to*.
        factor: The reference's speed is multiplied by it before
            *delta_kmh* is added.  Only with *relative_to*.
        continuous: Follow the reference's speed every tick rather than
            take it once when the action starts.  Only with *relative_to*.
        max_kmh: The relative target is never faster than this, in km/h:
            ``relative_to=<the vehicle ahead>, delta_kmh=7.2,
            max_kmh=40`` closes on it at 2 m/s more, but no faster than
            40 km/h.  Only with *relative_to*.
        otherwise_kmh: The target while the reference is not in the scene,
            in km/h (capped by *max_kmh*): one that is not there yet, or
            gone, or an entity selector that picked none this tick.  Without
            it nothing is commanded meanwhile (below).  A walker in the scene
            whose speed is not measured yet (its first read) is no absent
            reference: the action waits for its next read, as without it.
            Only with *relative_to*.

    Raises:
        ValueError: If the target is given neither or both ways, or a
            relative-only argument without *relative_to*; if a number is out
            of range (*target_speed_kmh* and *factor* negative, *rate_kmh_s*
            not positive), not finite or a boolean; or if *reissue* is
            ``False`` where the command must be re-sent (a rate, or
            *continuous*).  A rate of zero is a change that never arrives,
            and a rate never re-sent is a walk that never takes its second
            step; both are worth reporting rather than running.
    """

    # Declared for the static check (docs/typecheck.md).
    _entity_name: str
    _target_speed_kmh: Optional[float]
    _rate_kmh_s: Optional[float]
    _relative_to: Optional[str]
    _delta_kmh: float
    _factor: float
    _continuous: bool
    _max_kmh: Optional[float]
    _otherwise_kmh: Optional[float]
    _resolved: _ResolvedTarget
    _commanded_kmh: Optional[float]
    _reference_last: Optional[tuple[float, float]]
    _velocities: WalkerVelocities
    _awaits: Optional[BaseCondition]
    _dropped_without_vehicle: Optional[BaseCondition]

    def __init__(
        self,
        entity_name: Union[EntityRole, str],
        target_speed_kmh: Optional[float] = None,
        rate_kmh_s: Optional[float] = None,
        condition: Optional[BaseCondition] = None,
        timing: TickTiming = TickTiming.PRE_TICK,
        *,
        label: str = "set_speed",
        once: bool = True,
        overrides: bool = False,
        until: Optional[BaseCondition] = None,
        reissue: Optional[bool] = None,
        relative_to: Union[EntityRole, str, None] = None,
        delta_kmh: Optional[float] = None,
        factor: Optional[float] = None,
        continuous: Optional[bool] = None,
        max_kmh: Optional[float] = None,
        otherwise_kmh: Optional[float] = None,
    ) -> None:
        # None is "not given"; "true" would read as true (#3468).
        follows = continuous is not None and bool_setting("continuous", continuous)
        if relative_to is None:
            if target_speed_kmh is None:
                raise ValueError(
                    "SetSpeedAction needs a target: target_speed_kmh, or "
                    "relative_to (with delta_kmh and/or factor)"
                )
            for name, given in (
                ("delta_kmh", delta_kmh is not None),
                ("factor", factor is not None),
                ("max_kmh", max_kmh is not None),
                ("otherwise_kmh", otherwise_kmh is not None),
                # False is the default an editor's checkbox sends.
                ("continuous", follows),
            ):
                if given:
                    raise ValueError(
                        f"{name} is relative to another entity's speed: "
                        "give relative_to too"
                    )
            # Finite as well as in range: NaN fails every comparison, so a
            # NaN target would never arrive and be sent to the backend every
            # tick.  ``inf`` is refused as well: no backend can hold an
            # infinite speed, and an unbounded rate is already said by
            # ``rate_kmh_s=None``.  A boolean is refused too: True would be
            # read as 1 km/h (#2191).
            absolute: float = target_speed_kmh
            if isinstance(absolute, bool) or not (
                is_finite(absolute) and absolute >= 0
            ):
                raise ValueError(
                    "target_speed_kmh must be finite and not negative, "
                    f"not {shown(target_speed_kmh)}"
                )
        else:
            if target_speed_kmh is not None:
                raise ValueError(
                    "target_speed_kmh and relative_to are two ways to say the "
                    "target: give one (delta_kmh and factor say the relative "
                    "one)"
                )
            if delta_kmh is not None:
                delta: float = delta_kmh
                if isinstance(delta, bool) or not is_finite(delta):
                    raise ValueError(
                        f"delta_kmh must be finite, not {shown(delta_kmh)}"
                    )
            if factor is not None:
                scale: float = factor
                if isinstance(scale, bool) or not (is_finite(scale) and scale >= 0):
                    raise ValueError(
                        f"factor must be finite and not negative, not {shown(factor)}"
                    )
            for name, bound in (("max_kmh", max_kmh), ("otherwise_kmh", otherwise_kmh)):
                if bound is not None and (
                    isinstance(bound, bool) or not (is_finite(bound) and bound >= 0)
                ):
                    raise ValueError(
                        f"{name} must be finite and not negative, not {shown(bound)}"
                    )
        if rate_kmh_s is not None and (
            isinstance(rate_kmh_s, bool)
            or not (is_finite(rate_kmh_s) and rate_kmh_s > 0)
        ):
            raise ValueError(
                f"rate_kmh_s must be positive and finite, not {shown(rate_kmh_s)}"
            )
        if rate_kmh_s is not None and reissue is False:
            raise ValueError(
                "a rate-limited speed change must reissue: the traffic seam "
                "carries a target and not a rate, so the walk towards it only "
                "advances by being re-sent. A backend that honours a rate "
                "natively cannot be told one through set_desired_speed, so "
                "drop rate_kmh_s to command the target at once."
            )

        # Refused above without relative_to.
        if follows and reissue is False:
            raise ValueError(
                "a continuous relative speed follows the reference by being "
                "read and re-sent every tick: reissue=False would send it once"
            )
        resolved = _ResolvedTarget()
        awaits: Optional[BaseCondition] = None
        # The default *until* of a run that has a target to reach: a vehicle
        # that is not there never reaches it.
        arrival: Optional[BaseCondition] = None
        if until is None and follows:
            # It follows the reference for the rest of the run: an action with
            # no *until* would be over on the tick after it fired.
            forever: BaseCondition = NeverCondition()
            until = forever
        elif until is None and rate_kmh_s is not None:
            if target_speed_kmh is None:
                # Measured against the target read when the action fired.
                reached: BaseCondition = _ReachedResolvedTarget(
                    entity_name, resolved, label=f"{label}_arrived"
                )
                until = reached
                arrival = reached
            else:
                arrived: BaseCondition = SpeedCondition(
                    entity_name=entity_name,
                    value=target_speed_kmh / _KMH_PER_MS,
                    rule=ComparisonRule.EQUAL_TO,
                    tolerance=_arrival_tolerance_kmh(target_speed_kmh) / _KMH_PER_MS,
                    label=f"{label}_arrived",
                )
                until = arrived
                arrival = arrived
        elif until is None and relative_to is not None and reissue is None:
            # An immediate relative change: its target is not known until the
            # reference has a speed (#2658), so the run is held open -- the
            # *until* is dropped once the target is commanded (`execute`) and
            # put back for the next run (`_take_control`, `reset`).
            waiting: BaseCondition = NeverCondition(label=f"{label}_commanded")
            awaits = waiting
            until = waiting

        super().__init__(
            label=label,
            condition=condition,
            timing=timing,
            once=once,
            overrides=overrides,
            until=until,
            reissue=reissue,
        )
        self._entity_name = str(entity_name)
        self._target_speed_kmh = target_speed_kmh
        self._rate_kmh_s = rate_kmh_s
        self._relative_to = str(relative_to) if relative_to is not None else None
        self._delta_kmh = delta_kmh if delta_kmh is not None else 0.0
        self._factor = factor if factor is not None else 1.0
        self._continuous = follows
        self._max_kmh = max_kmh
        self._otherwise_kmh = otherwise_kmh
        self._resolved = resolved
        # Where a rate-limited run's walk has got to, else ``None``.
        self._commanded_kmh = None
        # A walker reference's speed, measured from where it moved on the tick
        # before: not across ticks it was not read -- absent, hidden, or a
        # selector's pick elsewhere -- which would read its move over the gap
        # as its speed (#4600).
        self._velocities = WalkerVelocities(consecutive=True)
        # When the reference was last measured, and its speed along the
        # vehicle's heading then (`_closing_cap_kmh`), else ``None``.
        self._reference_last = None
        # The *until* an immediate relative change waits on, else ``None``.
        self._awaits = awaits
        # The default *until* a run with no vehicle drops (`execute`) and the
        # next run puts back (`_take_control`, `reset`): the waiting of an
        # immediate relative change, the arrival of a rate-limited one; else
        # ``None`` -- an *until* given, or a continuous one's, is kept.
        self._dropped_without_vehicle = awaits if awaits is not None else arrival

    def reset(self) -> None:
        """Back to standby (:meth:`BaseAction.reset`), forgetting the walkers
        measured: the next scenario run measures its own."""
        self._rearm()
        super().reset()
        self._velocities.clear()

    def _rearm(self) -> None:
        """Put back the default *until* the last run dropped: the one an
        immediate relative change waits on, dropped when it commanded the
        target, or either that or a rate-limited change's arrival, dropped
        when there was no vehicle."""
        if self._dropped_without_vehicle is not None:
            self._until = self._dropped_without_vehicle

    # ------------------------------------------------------------------
    # BaseAction interface
    # ------------------------------------------------------------------

    @property
    def needs_tick_loop(self) -> bool:
        """With an *until* -- a rate's arrival, or one given: the target is
        walked to (or waited for) a tick at a time -- or reissued: the
        command is sent again every tick.  An immediate change with neither is
        one call, which the initialization phase can make.  An immediate
        relative one is that too: the waiting for its reference to have a
        speed is the tick loop's, and in the initialization phase it gets its
        one try (:meth:`_settle_start`)."""
        if self._awaits is not None:
            # Its *until* and its retries are only the waiting, which is the
            # tick loop's alone: in the initialization phase it gets one try.
            return False
        return self._until is not None or self.reissues_while_running

    def _reissues_by_default(self) -> bool:
        """A rate is walked towards, so its target has to be moved every tick;
        a continuous relative target follows the reference, so it is read and
        sent again every tick.

        An immediate change is one call: ``set_desired_speed`` holds what it was
        given, and repeating it would say the same thing again.  An immediate
        relative one is tried again only until that call has been made: until
        then the reference had no speed to give it.  It is waiting while its
        *until* is in place, which `execute` drops once it has commanded.
        """
        if self._rate_kmh_s is not None or self._continuous:
            return True
        return self._awaits is not None and self._until is not None

    def _settle_start(self, world: "carla.World", elapsed: float) -> None:
        """:meth:`BaseAction._settle_start`, for the initialization phase,
        which gives an action one try: an immediate relative change that
        commanded nothing there stops waiting, rather than be left running
        with nothing ticking it."""
        if self._awaits is not None:
            self._until = None
        super()._settle_start(world, elapsed)

    def _take_control(self, world: "carla.World", at: float) -> None:
        """:meth:`BaseAction._take_control`, as a run begins with its *until*
        back in place: whether the run holds control depends on it."""
        self._rearm()
        super()._take_control(world, at)

    def _target_kmh(self, world: "carla.World") -> Optional[float]:
        """The target this tick: the absolute one, or the one relative to the
        reference -- read now when continuous, else the one read when this
        run of the action fired.  ``None`` while the reference is not in the
        scene, or is a walker not measured yet."""
        if self._relative_to is None:
            return self._target_speed_kmh
        if not self._continuous and self._resolved.kmh is not None:
            return self._resolved.kmh
        reference = self._reference_in_scene(world)
        if reference is None:
            # No reference in the scene (*otherwise_kmh*): the target is that,
            # capped, and a run that is not continuous keeps it.
            if self._otherwise_kmh is None:
                return None
            target = self._capped(self._otherwise_kmh)
        else:
            read = self._velocities.velocity(reference, simulated_seconds(world))
            if read is None:
                # A walker present but not measured yet: it is in the scene,
                # so *otherwise_kmh* is not its target; it waits for the
                # next read, as without *otherwise_kmh* (#4568).
                return None
            velocity: Vector3 = read
            speed_kmh = velocity.magnitude() * _KMH_PER_MS
            target = self._capped(max(0.0, speed_kmh * self._factor + self._delta_kmh))
        if not self._continuous:
            self._resolved.kmh = target
        return target

    def _reference_in_scene(self, world: "carla.World") -> Optional["carla.Actor"]:
        """The reference in the scene this tick, else ``None``.

        A walker is measured only across ticks it is read on: where no
        reference is in the scene (absent, hidden under the map, a selector
        that picked none) or the one there is no walker (a selector's pick
        elsewhere), the walkers measured are forgotten, so one read again is
        measured afresh -- its speed not known on that read -- rather than
        from where it stood before the gap (#4600); so are they on a tick
        with no vehicle to command (:meth:`execute`).  The reader's own gap
        (``consecutive``) covers the ticks it was not read on otherwise,
        once it has learnt its tick.  The reference's last speed ahead
        (`_closing_cap_kmh`'s braking) is forgotten only where there is no
        reference: a vehicle's is kept from tick to tick, and a walker's is
        not taken across a gap there."""
        if self._relative_to is None:
            return None
        relative_to: str = self._relative_to
        reference = find_present_actor_by_role_name(world, relative_to)
        if reference is None:
            self._velocities.clear()
            self._reference_last = None
        elif not is_walker(reference):
            self._velocities.clear()
        return reference

    def _capped(self, kmh: float) -> float:
        """*kmh*, no faster than *max_kmh*."""
        return kmh if self._max_kmh is None else min(kmh, self._max_kmh)

    def _control_claims(self) -> list[tuple[str, ControlDomain]]:
        """The vehicle's speed: its longitudinal domain."""
        return [(str(self._entity_name), ControlDomain.LONGITUDINAL)]

    def execute(self, world: "carla.World") -> None:
        """Command the target, or this tick's step towards it."""
        if self._lifecycle is not ActionState.RUNNING:
            # The trigger fired: a run of its own, which reads the reference
            # anew (a repeating action fires again after it completed).
            self._resolved.kmh = None
            # The walk starts afresh, from the vehicle's speed.
            self._commanded_kmh = None
            # A walker reference was last measured in the previous run: its
            # move since then is an average over the gap, not its speed now.
            # Measured afresh, it reads as on a first run (#2831).
            self._velocities.clear()
            self._reference_last = None
        entity = find_vehicle_entity(self._entity_name)
        gone = entity is not None and entity_actor_gone(entity)
        if gone:
            # Its actor was destroyed (a traffic backend removed it): no
            # vehicle to command, as when there is no entity at all, rather
            # than read a destroyed actor's speed (#4239).
            entity = None
        if entity is None:
            # No vehicle: the reference is not read this tick, so a walker
            # read again once the vehicle is back is measured afresh (#4600).
            self._velocities.clear()
            self._reference_last = None
            if not gone:
                fail_if_pedestrian(self._entity_name, "set_desired_speed")
            if self._report_missing():
                logger.warning(
                    "SetSpeedAction: entity '%s' %s",
                    str(self._entity_name),
                    "is gone" if gone else "not found",
                )
            if self._dropped_without_vehicle is not None:
                # No vehicle to command: an immediate relative change, and a
                # rate-limited one (whose arrival an absent vehicle never
                # meets, #3469), end as an absolute immediate one does, rather
                # than wait for ever holding the vehicle's speed (a later
                # speed card on it would conflict), as a lane change of no
                # vehicle does (#2898).
                self._until = None
                if self._lifecycle is not ActionState.RUNNING:
                    self._hold_for_the_trigger_tick()
            return

        if (
            self._until is None
            and self._rate_kmh_s is not None
            and self._dropped_without_vehicle is not None
        ):
            # The arrival was dropped on the trigger's tick, the vehicle not
            # there then, and it is now, with the run not over yet (a reissue
            # before its end): the run walks it to the target after all,
            # holding its speed again -- unless another action took it
            # meanwhile, which this run then leaves alone, ending.
            if not self._resume_control():
                return
            self._until = self._dropped_without_vehicle

        found = self._target_kmh(world)
        if found is None:
            if self._report_missing():
                logger.warning(
                    "SetSpeedAction: reference '%s' of '%s' not in the scene",
                    str(self._relative_to),
                    str(self._entity_name),
                )
            return
        target_kmh: float = found

        if self._rate_kmh_s is None:
            command_speed(entity, world, self._entity_name, target_kmh)
            if self._awaits is not None:
                # Commanded: nothing more to wait for, so the run ends on this
                # tick's check (or the next, from the trigger) as an absolute
                # immediate change does.
                self._until = None
                if self._lifecycle is not ActionState.RUNNING:
                    # Held for the trigger tick alone, as an absolute
                    # immediate change is: the run took control while its
                    # target was unknown, for as long as it waited, and the
                    # target is commanded on the tick it fired.
                    self._hold_for_the_trigger_tick()
            if not self._continuous:
                logger.info(
                    "SetSpeedAction: '%s' commanded to %.1f km/h%s",
                    self._entity_name,
                    target_kmh,
                    ""
                    if self._relative_to is None
                    else f", relative to '{self._relative_to}'",
                )
            return

        now_kmh = _current_speed_kmh(entity)
        # Closing on the reference in its path, the walk heads no faster than
        # lets the vehicle be down to the reference's speed, at the rate,
        # before its driver's own following takes over (`_closing_cap_kmh`).
        cap = self._closing_cap_kmh(world, entity, now_kmh)
        if cap is not None and cap < target_kmh:
            target_kmh = cap
        if abs(now_kmh - target_kmh) <= _arrival_tolerance_kmh(target_kmh):
            # Inside the arrival band the walk is over, so send the target
            # itself rather than one more step towards it.
            #
            # This is what the run ends on, and `execute` runs before `until`
            # is asked within the same tick, so the value the backend is left
            # holding is the one the scenario asked for.  Stepping here instead
            # would leave an intermediate target in force forever whenever
            # `rate_kmh_s * delta_seconds` is smaller than the band -- a brake
            # to a stop would complete while still commanding a crawl.
            command_speed(entity, world, self._entity_name, target_kmh)
            self._commanded_kmh = target_kmh
            return

        # The walk runs on its own clock, from the vehicle's speed when the run
        # began: re-anchoring it on the measured speed every tick let a
        # controller that settles short of its target stall it (#3432).
        walked: float = now_kmh if self._commanded_kmh is None else self._commanded_kmh
        rate: float = self._rate_kmh_s
        step = rate * tick_seconds(world)
        walked = _toward(walked, target_kmh, step)
        # A vehicle trailing by more than a controller's usual shortfall is
        # held up: the command waits a step and the band ahead of it rather
        # than run off to the target.
        lead = step + max(_LEAD_MIN_KMH, _LEAD_FRACTION * now_kmh)
        walked = min(max(walked, now_kmh - lead), now_kmh + lead)
        self._commanded_kmh = walked
        command_speed(entity, world, self._entity_name, walked)

    def _closing_cap_kmh(
        self, world: "carla.World", entity: BackendDriven, now_kmh: float
    ) -> Optional[float]:
        """The fastest a rate-limited command may head for while the vehicle
        closes on its reference ahead in its path, in km/h; ``None`` where
        nothing holds it.

        A driver that follows on its own terms -- the TrafficManager's, which
        within its look-ahead takes the speed of a slower vehicle in its path
        at once and brakes for it as hard as it takes -- breaks a rate when
        the vehicle comes within that distance still faster than the one in
        front (:meth:`TrafficBackend.following_reach_m`).  So the walk heads
        no faster than the reference's speed along the vehicle's heading plus
        ``sqrt(2 * a * room)``: what the vehicle can shed at the rate by the
        time the room left before that distance is gone.  ``a`` is the rate
        less the deceleration the reference is braking at, measured from its
        speed between ticks, since the vehicle has to shed that as well.

        The reference is in the path when it lies ahead of the vehicle, going
        its way, and its box overlaps the vehicle's width across the heading
        half way between the two: on a bend of one curvature the line between
        them is parallel to that, so a vehicle round the bend ahead in the
        same lane is in the path and one in the next lane is not.  The gap is
        measured along that heading too.
        """
        if self._relative_to is None or self._rate_kmh_s is None:
            return None
        reach_of = getattr(entity, "following_reach_m", None)
        actor = cast("Optional[carla.Actor]", getattr(entity, "actor", None))
        if reach_of is None or actor is None:
            return None
        reference = self._reference_in_scene(world)
        if reference is None:
            return None
        axes = entity_axes(actor)
        now_s = simulated_seconds(world)
        if axes is None or now_s is None:
            return None
        forward = axes[0]
        read = self._velocities.velocity(reference, now_s)
        if read is None:
            return None
        ahead_mps = max(0.0, read.dot(forward))
        braking_mps2 = 0.0
        last = self._reference_last
        self._reference_last = (now_s, ahead_mps)
        if (
            last is not None
            and now_s > last[0]
            and not self._velocities.spans_gap(now_s - last[0])
        ):
            # Not across ticks it was not read, which would spread a change
            # over the gap (#4600).
            braking_mps2 = max(0.0, (last[1] - ahead_mps) / (now_s - last[0]))
        gap = _gap_in_path_m(actor, reference, forward)
        if gap is None:
            return None
        reach = reach_of(now_kmh / _KMH_PER_MS)
        if reach is None:
            return None
        shed_mps2 = self._rate_kmh_s / _KMH_PER_MS - braking_mps2
        room = max(0.0, gap - float(reach))
        closing_mps = math.sqrt(2.0 * shed_mps2 * room) if shed_mps2 > 0.0 else 0.0
        return (ahead_mps + closing_mps) * _KMH_PER_MS


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _gap_in_path_m(
    actor: "carla.Actor", reference: "carla.Actor", forward: Vector3
) -> Optional[float]:
    """How far *reference*'s box is ahead of *actor*'s (*forward* its
    heading), box to box (0 once they touch), or ``None`` unless *reference*
    is ahead going *actor*'s way and in its path.

    Both are measured along the heading half way between the two, and the
    boxes must overlap across it: the chord of a bend of one curvature is
    parallel to that heading, so this holds round a bend as on the straight.
    """
    axes = entity_axes(reference)
    if axes is None:
        return None
    ahead = forward + axes[0]
    length = math.hypot(ahead.x, ahead.y)
    if forward.dot(axes[0]) <= 0.0 or length <= 0.0:
        # Coming the other way, or across: not a vehicle to follow.
        return None
    along_axis = Vector3(ahead.x / length, ahead.y / length, 0.0)
    across_axis = Vector3(along_axis.y, -along_axis.x, 0.0)
    offset = _box_centre(reference) - _box_centre(actor)
    along = offset.x * along_axis.x + offset.y * along_axis.y
    across = offset.x * across_axis.x + offset.y * across_axis.y
    if along <= 0.0:
        return None
    if abs(across) >= half_extent_along(actor, across_axis) + half_extent_along(
        reference, across_axis
    ):
        return None
    gap = (
        along
        - half_extent_along(actor, along_axis)
        - half_extent_along(reference, along_axis)
    )
    return max(0.0, gap)


def _toward(now_kmh: float, target_kmh: float, step_kmh: float) -> float:
    """Return *now_kmh* moved at most *step_kmh* towards *target_kmh*."""
    if target_kmh > now_kmh:
        return min(now_kmh + step_kmh, target_kmh)
    return max(now_kmh - step_kmh, target_kmh)


def _current_speed_kmh(entity: BackendDriven) -> float:
    """Return *entity*'s present speed in km/h, or 0.0 when unknowable.

    The walk starts from the vehicle's own speed, and is held within a band of
    it, which is what keeps the commanded target from running ahead of it.  An
    entity with no actor yet -- or one whose actor has gone -- reads as
    stopped, which is the only honest answer available and never worse than
    refusing to command anything.
    """
    # BackendDriven, the mixin, declares no actor; the entities it is mixed
    # into do, hence getattr.
    actor = cast("Optional[carla.Actor]", getattr(entity, "actor", None))
    if actor is None:
        return 0.0
    return _actor_speed_kmh(actor)
