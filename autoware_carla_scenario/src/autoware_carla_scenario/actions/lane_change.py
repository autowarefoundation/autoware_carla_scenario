"""Lane-change action: ask a vehicle's traffic backend for a lane change."""

from __future__ import annotations

import enum
import logging
from typing import TYPE_CHECKING, Optional, Union

from ..action_state import ActionState
from ..conditions.base import BaseCondition
from ..conditions.lane_change_settled import LaneChangeSettledCondition
from ..entity.registry import fail_if_pedestrian, find_vehicle_entity
from ..traffic import LaneChangeDirection
from ..traffic.base import entity_actor_gone
from ..entity_role import EntityRole
from ..enum_settings import enum_setting
from ..control_domain import ControlDomain
from .base import BaseAction, TickTiming
from ..number_settings import is_finite
from ..value_text import shown

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

logger = logging.getLogger(__name__)


class LaneChoice(enum.Enum):
    """Which lane a :class:`LaneChangeAction` takes the vehicle to: one of
    the sides, as :class:`~autoware_carla_scenario.traffic.LaneChangeDirection`
    names them, or ``KEEP`` -- the lane it is on, a lane change under way
    that the action takes over dropped (#4523)."""

    LEFT = "left"
    RIGHT = "right"
    KEEP = "keep"


class LaneChangeAction(BaseAction):
    """Ask a vehicle to change one lane, through whatever drives it.

    When the associated condition is satisfied, this action:

    1. Locates the target vehicle by its ``role_name``
    2. Calls ``entity.change_lane(world, direction)`` on it

    The action does not name a mechanism: the entity carries the request out
    itself, and what happens depends on what drives it.

    * A vehicle the run's traffic backend drives (an NPC, or a plain
      :class:`~autoware_carla_scenario.entity.ego.EgoVehicle`; see
      :class:`~autoware_carla_scenario.traffic.driven.BackendDriven`) hands
      the request to that backend's ``change_lane``:

      * the TrafficManager backend (the default) calls
        ``TrafficManager.force_lane_change(actor, direction)``;
      * the SUMO backend calls ``traci.vehicle.changeLane`` towards the
        adjacent lane (logging a warning, but still asking, when the marking
        forbids the change).  A vehicle SUMO simulates mesoscopically has no
        lanes, so it logs a warning and does nothing; a scenario vehicle SUMO
        leaves to the TrafficManager gets ``force_lane_change`` as above;
      * a backend that cannot change lane (the ``none`` backend, or SUMO for a
        vehicle it does not drive) logs a warning and does nothing.

      Each answers whether it took the request up
      (:meth:`~autoware_carla_scenario.traffic.TrafficBackend.change_lane`);
      one refused ends the run on its trigger's tick (below).

    * An ego driven by a stack of its own (an
      :class:`~autoware_carla_scenario.entity.externally_driven.ExternallyDrivenEgo`:
      Autoware, an external driver policy, ROS 2 nodes) refuses: the stack
      plans its own manoeuvres, so it logs a warning and does nothing.

    The command only starts the manoeuvre, so the action keeps watching the
    vehicle afterwards and stays
    :attr:`~autoware_carla_scenario.actions.base.ActionState.RUNNING` until the
    vehicle has actually settled onto the next lane.  That is the signal another
    actor can react to; ``done`` would fire while the car is still straddling
    the line.  With no such vehicle in the world there is nothing to settle:
    a run on the default *until* ends, holding the vehicle's lateral domain
    for its trigger's tick alone, not for the rest of the run (#2898).  So
    does a lane change the vehicle refuses (``change_lane`` answers
    ``False``: an ego driven by its own stack, a backend that cannot change
    lane, a vehicle SUMO simulates mesoscopically, one with no lane that way
    when it is to cross at once), which nothing would settle either.  A
    vehicle whose actor was destroyed (a traffic backend removed it) is gone,
    and the same: one warning and no command when it fires, and a run on the
    default *until* that it is destroyed during ends on the next tick (#4405).
    So does a run on the default *until* whose lane change the backend took
    up and then dropped (:meth:`LaneChangeSettledCondition.dropped`: one to
    start after some driving with no lane that way by then, a SUMO vehicle
    that jumped in a jam teleport), asked each tick (#2898).

    The waiting is a :class:`LaneChangeSettledCondition` supplied as the run's
    *until*, so the end of the manoeuvre is written in the same vocabulary as
    the trigger that started it.  The command itself is **not** reissued: one
    request starts the manoeuvre, and sending it again every tick would restart
    it.

    By default the manoeuvre's place and shape are the backend's own.
    *start_after_m* and *lane_change_length_m* ask for them, in metres the
    vehicle drives, so a slower vehicle takes longer over the same geometry and
    a stopped one waits.  With *lane_change_length_m*, the vehicle also slows
    for what is ahead of it between it and the lane it goes to, on the
    TrafficManager and SUMO backends (SUMO's stretched crossing needs its
    sublane model); *start_after_m* alone only moves where the backend's own
    lane change starts.

    Args:
        entity_name: ``role_name`` of the vehicle actor to control.
        direction: :class:`LaneChangeDirection` — ``LEFT`` or ``RIGHT`` --
            or :class:`LaneChoice`, which can also be ``KEEP``: no lane
            change, the vehicle's lateral domain taken (overriding, a lane
            change under way is stopped: :meth:`_stopped`) and given back as
            the run ends, on its trigger's tick.
        condition: Trigger condition (see :class:`BaseCondition`).
        timing: Tick phase (``PRE_TICK`` or ``POST_TICK``).
        label: Human-readable identifier.
        once: If ``True`` (default) the action fires at most once.
        overrides: Take over a control domain of the entity another action
            holds (:attr:`~BaseAction.overrides`).
        until: Overrides what counts as the manoeuvre having settled.  Defaults
            to :class:`LaneChangeSettledCondition` on *entity_name*.  One that
            ends the run before the vehicle has settled stops the lane change
            still to be carried out, as an override does (:meth:`tick`).
        start_after_m: How far to drive after the trigger before starting to
            cross, m.  ``0.0`` (default): at once.
        lane_change_length_m: How far to drive while crossing, m.  ``0.0``
            (default): as far as the backend takes.
        target_lane_offset_m: Metres left of the new lane's centre the vehicle
            keeps once across (negative is right), through its backend's
            ``set_lane_offset``, as OpenSCENARIO's ``targetLaneOffset``:
            a TrafficManager vehicle's stretched crossing ends there, and it
            drives on there.  ``None`` (default): the lane offset it keeps
            already (none unless a route or an earlier change set one).  An
            ego driven by a policy or its own stack keeps its own place in
            the lane.
        lanelets_ahead: Cross onto the lane beside the lanelet this many
            lanelets on from the one the vehicle is on when the action fires
            (straight on at each fork,
            :func:`~autoware_carla_scenario.trajectory.relative_lane.lanelet_ahead`):
            *start_after_m* is then counted from that lanelet's start.  ``0``
            (default): beside the lanelet it is on.  Where the lane ends
            first, there is no lane change (warned of).

    Raises:
        ValueError: *start_after_m* or *lane_change_length_m* is a boolean,
            negative or not finite; *lanelets_ahead* is a boolean, negative or
            not whole, or not ``0`` with ``KEEP``.
    """

    # Declared for the static check (docs/typecheck.md).
    _entity_name: str
    _direction: Optional[LaneChangeDirection]
    _lanelets_ahead: int
    _start_after_m: float
    _lane_change_length_m: float
    _target_lane_offset_m: Optional[float]
    _settled: LaneChangeSettledCondition
    _awaits: Optional[BaseCondition]

    def __init__(
        self,
        entity_name: Union[EntityRole, str],
        direction: Union[LaneChangeDirection, LaneChoice],
        condition: Optional[BaseCondition] = None,
        timing: TickTiming = TickTiming.PRE_TICK,
        *,
        label: str = "lane_change",
        once: bool = True,
        overrides: bool = False,
        until: Optional[BaseCondition] = None,
        start_after_m: float = 0.0,
        lane_change_length_m: float = 0.0,
        lanelets_ahead: int = 0,
        target_lane_offset_m: Optional[float] = None,
    ) -> None:
        # #2077: NaN passed `< 0` and changed lanes at once; infinity held
        # the vehicle (and its lateral domain) for the rest of the run.
        # A boolean would read as 0 or 1 m (#2273).
        if (
            isinstance(start_after_m, bool)
            or not is_finite(start_after_m)
            or start_after_m < 0.0
        ):
            raise ValueError(
                f"start_after_m must be finite and not negative, not {shown(start_after_m)}"
            )
        if (
            isinstance(lane_change_length_m, bool)
            or not is_finite(lane_change_length_m)
            or lane_change_length_m < 0.0
        ):
            raise ValueError(
                "lane_change_length_m must be finite and not negative, "
                f"not {shown(lane_change_length_m)}"
            )
        if target_lane_offset_m is not None and (
            isinstance(target_lane_offset_m, bool)
            or not is_finite(target_lane_offset_m)
        ):
            raise ValueError(
                "target_lane_offset_m must be a finite number, not "
                f"{shown(target_lane_offset_m)}"
            )
        if (
            isinstance(lanelets_ahead, bool)
            or not isinstance(lanelets_ahead, int)
            or lanelets_ahead < 0
        ):
            raise ValueError(
                "lanelets_ahead must be a whole number not negative, not "
                f"{lanelets_ahead!r}"
            )
        # The default *until*, the vehicle settling, which a run that commands
        # no lane change drops (:meth:`execute`); a given one is kept.
        awaits: Optional[BaseCondition] = None
        if until is None:
            settled: BaseCondition = LaneChangeSettledCondition(
                entity_name, label=f"{label}_settled"
            )
            until = settled
            awaits = settled
        super().__init__(
            label=label,
            condition=condition,
            timing=timing,
            once=once,
            overrides=overrides,
            until=until,
        )
        self._entity_name = str(entity_name)
        choice = (
            direction
            if isinstance(direction, (LaneChoice, LaneChangeDirection))
            else enum_setting("direction", LaneChoice, direction)
        )
        if choice is LaneChoice.KEEP:
            if lanelets_ahead:
                raise ValueError(
                    "lanelets_ahead must be 0 when the lane is kept, not "
                    f"{lanelets_ahead!r}"
                )
            self._direction = None
        else:
            self._direction = enum_setting(
                "direction", LaneChangeDirection, choice.name
            )
        self._lanelets_ahead = lanelets_ahead
        self._start_after_m = start_after_m
        self._lane_change_length_m = lane_change_length_m
        self._target_lane_offset_m = (
            None if target_lane_offset_m is None else float(target_lane_offset_m)
        )
        # Whether the vehicle has settled, asked as a run ends: one its
        # *until* ended before then is stopped (:meth:`tick`).
        self._settled = LaneChangeSettledCondition(
            entity_name, label=f"{label}_settled"
        )
        self._awaits = awaits

    @property
    def needs_tick_loop(self) -> bool:
        """Always: the run waits on its *until*, the vehicle settling onto the
        next lane, which only a tick can see."""
        return True

    def tick(self, world: "carla.World", elapsed: float) -> None:
        """Step the run (:meth:`BaseAction.tick`); one its *until* ends before
        the vehicle has settled onto the next lane is a stop, as an overridden
        one is (:meth:`_stopped`): the lane change still to be carried out is
        dropped, so it does not happen on top of a later lateral action."""
        if (
            self.state in (ActionState.START_TRANSITION, ActionState.RUNNING)
            and self._awaits is not None
            and self._until is self._awaits
            and self._vehicle_gone()
        ):
            # Destroyed mid-manoeuvre: it never settles, so the run ends
            # rather than hold the vehicle's lane for the rest of the run
            # (#4405), as one fired with no vehicle does.
            if self._report_missing():
                logger.warning(
                    "LaneChangeAction: entity '%s' is gone; its lane change ends",
                    str(self._entity_name),
                )
            self._until = None
        elif (
            self.state in (ActionState.START_TRANSITION, ActionState.RUNNING)
            and self._awaits is not None
            and self._until is self._awaits
            and self._settled.dropped(world)
        ):
            # Taken up, then dropped by the backend: it never settles, as a
            # refused one does not (#2898).  The run ends on this tick, as a
            # destroyed vehicle's does; not _no_lane_change(), which is for
            # the trigger's tick.
            logger.warning(
                "LaneChangeAction: the lane change of '%s' was dropped; it ends",
                str(self._entity_name),
            )
            self._until = None
        super().tick(world, elapsed)
        if (
            self.state is ActionState.END_TRANSITION
            and self._settled.check(world, elapsed) is None
        ):
            self._stopped(world)

    def _vehicle_gone(self) -> bool:
        """Whether the vehicle's actor was destroyed during the run."""
        entity = find_vehicle_entity(self._entity_name)
        return entity is not None and entity_actor_gone(entity)

    # ------------------------------------------------------------------
    # BaseAction interface
    # ------------------------------------------------------------------

    def _control_claims(self) -> list[tuple[str, ControlDomain]]:
        """The vehicle's lane: its lateral domain."""
        return [(str(self._entity_name), ControlDomain.LATERAL)]

    def execute(self, world: "carla.World") -> None:
        """Ask the named entity to change lane."""
        entity = find_vehicle_entity(self._entity_name)
        gone = entity is not None and entity_actor_gone(entity)
        if gone:
            # Its actor was destroyed (a traffic backend removed it): no
            # vehicle to command, as when there is no entity at all, rather
            # than read a destroyed actor (#4405).
            entity = None
        if entity is None:
            if not gone:
                fail_if_pedestrian(self._entity_name, "change_lane")
            if self._report_missing():
                logger.warning(
                    "LaneChangeAction: entity '%s' %s",
                    str(self._entity_name),
                    "is gone" if gone else "not found",
                )
            self._no_lane_change()
            return
        if self._direction is None:
            # KEEP: taking the lateral domain over was the point; a lane change
            # under way was stopped as it was overridden.
            logger.info("LaneChangeAction: '%s' keeps its lane", self._entity_name)
            self._no_lane_change()
            return
        start_after_m = self._start_after_m
        if self._lanelets_ahead:
            ahead_m = self._ahead_m(world)
            if ahead_m is None:
                self._no_lane_change()
                return
            start_after_m += ahead_m
        if start_after_m > 0.0 and self._lane_ends_before(world, start_after_m):
            self._no_lane_change()
            return
        accepted = entity.change_lane(
            world, self._direction, start_after_m, self._lane_change_length_m
        )
        if accepted is False:
            # Refused (warned of where it was refused): an ego driven by its
            # own stack, a backend that cannot change lane, a vehicle with no
            # lane that way.  Nothing will settle, as with no vehicle (#2898).
            # Anything but False (an entity that reports nothing) waits.
            self._no_lane_change()
            return
        if self._target_lane_offset_m is not None:
            keep = getattr(entity, "set_lane_offset", None)
            if callable(keep):
                # Asked with the lane change under way or to come: the
                # crossing ends on it, rather than the vehicle moving there
                # in its old lane first.
                keep(world, self._target_lane_offset_m, ending_lane_change=True)
            else:
                logger.warning(
                    "LaneChangeAction: '%s' has no lane offset to keep; its "
                    "target lane offset is not carried out",
                    self._entity_name,
                )

    def _no_lane_change(self) -> None:
        """No lane change to settle: the run ends rather than wait for ever,
        and holds the lane for its trigger's tick alone, not for the rest of
        the run (#2898)."""
        if self._awaits is not None:
            self._until = None
            self._hold_for_the_trigger_tick()

    def _ahead_m(self, world: "carla.World") -> Optional[float]:
        """How far the vehicle drives to the lanelet *lanelets_ahead* on, m;
        ``None`` (warned of) where its lane ends first."""
        from ..conditions.base import find_actor_by_role_name  # noqa: PLC0415
        from ..coordinate.map_manager import MapManager  # noqa: PLC0415
        from ..coordinate.poses import CarlaWorldPose  # noqa: PLC0415
        from ..trajectory.relative_lane import (  # noqa: PLC0415
            lanelet_ahead,
            reference_lane_pose_of,
        )

        actor = find_actor_by_role_name(world, self._entity_name)
        if actor is None:
            return None
        at = reference_lane_pose_of(
            CarlaWorldPose.from_carla_transform(actor.get_transform())
        )
        manager = MapManager.get_instance()
        found = lanelet_ahead(
            manager.lanelet_map, manager.routing_graph, at, self._lanelets_ahead
        )
        if found is None:
            logger.warning(
                "LaneChangeAction: the lane of '%s' ends within %d lanelets of "
                "lanelet %d; no lane change",
                self._entity_name,
                self._lanelets_ahead,
                at.lanelet_id,
            )
            return None
        return found[1]

    def _lane_ends_before(self, world: "carla.World", start_after_m: float) -> bool:
        """Whether the vehicle's lane ends (straight on, a lanelet with no
        successor) before it has driven *start_after_m*, where the lane change
        would start: it never gets there, as a vehicle stopped at its road's
        end does not (warned of).  scenario_simulator_v2 has no way into the
        next lane from there either, and its lane change ends at once."""
        from ..conditions.base import find_actor_by_role_name  # noqa: PLC0415
        from ..coordinate.map_manager import MapManager  # noqa: PLC0415
        from ..coordinate.poses import CarlaWorldPose  # noqa: PLC0415
        from ..trajectory.relative_lane import (  # noqa: PLC0415
            lane_end_ahead_m,
            reference_lane_pose_of,
        )

        manager = MapManager.get_instance()
        try:
            manager.lanelet_map
        except RuntimeError:
            return False  # no Lanelet2 map: nothing tells where the lane ends
        actor = find_actor_by_role_name(world, self._entity_name)
        if actor is None:
            return False
        try:
            at = reference_lane_pose_of(
                CarlaWorldPose.from_carla_transform(actor.get_transform())
            )
            end = lane_end_ahead_m(
                manager.lanelet_map, manager.routing_graph, at, start_after_m
            )
        except (RuntimeError, ValueError):
            # No Lanelet2 map loaded, or none of its lanelets: nothing tells
            # where the lane ends, and the lane change is asked for as given.
            return False
        if end is None or end >= start_after_m:
            return False
        logger.warning(
            "LaneChangeAction: the lane of '%s' ends %.1f m on, before the "
            "%.1f m after which its lane change starts; no lane change",
            self._entity_name,
            end,
            start_after_m,
        )
        return True

    def _take_control(self, world: "carla.World", at: float) -> None:
        """:meth:`BaseAction._take_control`, as a run begins with its *until*
        back in place: whether the run holds control depends on it."""
        self._rearm()
        super()._take_control(world, at)

    def reset(self) -> None:
        """Back to standby (:meth:`BaseAction.reset`), with the default
        *until* a run with no entity dropped back in place."""
        self._rearm()
        super().reset()

    def _rearm(self) -> None:
        if self._awaits is not None:
            self._until = self._awaits

    def _stopped(self, world: "carla.World") -> None:
        """Overridden mid-run (:meth:`BaseAction._stop_overridden`), or the
        run ended by its *until* before the vehicle settled (:meth:`tick`):
        the lane change the backend is still to carry out -- one waiting for its
        *start_after_m*, or being stretched over its *lane_change_length_m* --
        is dropped, so it does not happen on top of what took the lane over
        (#2430).  One that is done is left as it is
        (:meth:`~autoware_carla_scenario.traffic.TrafficBackend.cancel_lane_change`)."""
        entity = find_vehicle_entity(self._entity_name)
        if entity is None:
            return
        entity.cancel_lane_change(world)
