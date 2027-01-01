"""Traffic signal action: control traffic lights via Lanelet2 regulatory element IDs."""

from __future__ import annotations

import enum
import logging
import math
import operator
from typing import TYPE_CHECKING, Optional, Sequence, Union

from ..enum_settings import bool_setting
from ..conditions.base import BaseCondition
from ..coordinate.traffic_light import find_traffic_lights_for_lanelet2_id
from ..coordinate.traffic_light_arrows import arrows_setting, set_green_arrows
from ..utils.traffic_light import (
    traffic_light_state_name,
    traffic_light_state_setting,
)
from ..value_text import shown
from .base import BaseAction, TickTiming

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

logger = logging.getLogger(__name__)

__all__ = [
    "TrafficLightTarget",
    "TrafficSignalAction",
]


class TrafficLightTarget(enum.Enum):
    """Special target modes for traffic light selection."""

    ALL = "all"
    #: The lights of a path through a junction of the scenario's route:
    #: ``route_junction``, ``route_approach``, ``route_turn``.
    ROUTE = "route"


class TrafficSignalAction(BaseAction):
    """Control traffic light states using Lanelet2 regulatory element IDs.

    This action follows the :class:`BaseAction` pattern, enabling composable
    and condition-aware traffic light control.  For example, a signal change
    can be delayed using :class:`ElapsedTimeCondition` instead of hand-rolled
    closures with manual time tracking.

    Four target modes are supported:

    - ``None`` (default): NOP -- does nothing (safety default).
    - :attr:`TrafficLightTarget.ALL`: Sets all ``traffic.traffic_light*`` actors.
    - A sequence of Lanelet2 regulatory element IDs: Sets only the lights
      matching those IDs.
    - :attr:`TrafficLightTarget.ROUTE`: The lights of the paths through
      junction ``route_junction`` of the scenario's route that enter it from
      ``route_approach`` (``same`` -- the ego's own approach --, ``left``,
      ``right``, ``opposite``) and turn ``route_turn`` (``any``: any way) -- placed on the map the run is on when the action fires
      (:func:`~autoware_carla_scenario.route.positions.junction_traffic_lights`),
      so a logical scenario names a light without naming a map.

    Args:
        state: The desired :class:`carla.TrafficLightState`
            (e.g. ``carla.TrafficLightState.Green``), or a member's name in
            any case (``"Green"``) or value.
        lanelet2_traffic_light_ids: Target specification -- see above.
        condition: Trigger condition (see :class:`BaseCondition`).
        timing: Tick phase (``PRE_TICK`` or ``POST_TICK``).
        label: Human-readable label for logging.
        once: If ``True`` (default) the action fires at most once.
        freeze: If ``True`` (default), freeze every light so that the
            CARLA traffic manager does not override the state.
        route_junction / route_approach / route_turn: The route target;
            ``route_junction`` is a whole number from 0 (``2.0`` read as 2).
        green_arrows: The arrow lamps lit green beside ``state`` -- ``left``,
            ``right``, ``straight``, as a list or joined by ``+``
            (``"left+straight"``; ``"none"``: none)
            (:mod:`~..coordinate.traffic_light_arrows`):
            ``state="Red", green_arrows=["right"]`` is a red with a green arrow
            for the right turn. Empty (the default) puts the lights' arrows out.
            They go out with the state: once a light shows another, it shows
            none.

    Raises:
        ValueError: For a ``state`` that is no state (an unknown name, a
            boolean, an int no state has), a route approach or turn that is not one, a
            ``route_junction`` that is a boolean, a fraction, NaN, infinite
            or negative, or ``lanelet2_traffic_light_ids`` that is neither a
            target nor a sequence of whole numbers (a string, a single id, a
            boolean or a fractional id), or ``green_arrows`` that is not a
            list of arrows, checked here rather than when the action fires.
    """

    _state: "carla.TrafficLightState"
    #: The target, split by kind, as it is one of three.
    _all_lights: bool
    _lanelet2_ids: Optional[list[int]]
    _freeze: bool
    _route: bool
    _route_junction: int
    _route_approach: str
    _route_turn: Optional[str]
    _green_arrows: tuple[str, ...]

    def __init__(
        self,
        state: "carla.TrafficLightState",
        lanelet2_traffic_light_ids: Union[
            Sequence[int], TrafficLightTarget, None
        ] = None,
        condition: Optional[BaseCondition] = None,
        timing: TickTiming = TickTiming.PRE_TICK,
        *,
        label: str = "traffic_signal",
        once: bool = True,
        freeze: bool = True,
        route_junction: int = 0,
        route_approach: str = "same",
        route_turn: str = "any",
        green_arrows: Optional[Sequence[str]] = None,
    ) -> None:
        from ..route.model import PATH_APPROACHES, PATH_TURNS  # noqa: PLC0415

        super().__init__(label=label, condition=condition, timing=timing, once=once)
        # A name was stored as is and raised in set_state() mid-run (#3791).
        self._state = traffic_light_state_setting("state", state)
        self._all_lights = False
        self._route = False
        self._lanelet2_ids = None
        if isinstance(lanelet2_traffic_light_ids, TrafficLightTarget):
            if lanelet2_traffic_light_ids == TrafficLightTarget.ROUTE:
                self._route = True
            else:
                self._all_lights = True
        elif lanelet2_traffic_light_ids is not None:
            self._lanelet2_ids = _traffic_light_ids(label, lanelet2_traffic_light_ids)
        self._freeze = bool_setting("freeze", freeze)
        self._green_arrows = arrows_setting(label, green_arrows)
        if route_approach not in PATH_APPROACHES:
            raise ValueError(
                f"{label}: route_approach must be one of {list(PATH_APPROACHES)}"
            )
        turn: Optional[str] = None
        if route_turn != "any":
            if route_turn not in PATH_TURNS:
                raise ValueError(
                    f"{label}: route_turn must be one of {list(PATH_TURNS)}"
                )
            turn = route_turn
        # int() alone would take junction 0.5 as 0 and True as 1, and fail on
        # NaN with its own message.
        if isinstance(route_junction, (bool, str)):
            raise ValueError(
                f"{label}: route_junction must be a whole number, "
                f"got {route_junction!r}"
            )
        try:
            junction = float(route_junction)
        except OverflowError:
            # An int too large for a float (10**400): refused as infinity
            # is, not with a bare OverflowError (#4572).
            raise ValueError(
                f"{label}: route_junction must be a whole number, "
                f"got {shown(route_junction)}"
            ) from None
        if not math.isfinite(junction) or math.floor(junction) != junction:
            raise ValueError(
                f"{label}: route_junction must be a whole number, "
                f"got {route_junction!r}"
            )
        if junction < 0.0:
            raise ValueError(f"{label}: route_junction counts from 0")
        self._route_junction = int(route_junction)
        self._route_approach = route_approach
        self._route_turn = turn

    # ------------------------------------------------------------------
    # BaseAction interface
    # ------------------------------------------------------------------

    def execute(self, world: "carla.World") -> None:
        """Set the traffic light state according to the target specification."""
        if self._all_lights:
            self._set_all(world)
            return
        if self._route:
            ids = self._route_light_ids()
            if ids:
                self._set_by_lanelet2_ids(world, ids)
            return

        lanelet2_ids = self._lanelet2_ids
        if lanelet2_ids is None:
            logger.debug("TrafficSignalAction: target is None -- NOP")
            return
        self._set_by_lanelet2_ids(world, lanelet2_ids)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _route_light_ids(self) -> list[int]:
        """The route target's lights on the map the run is on (said if none)."""
        from ..route.active import scenario_route_frame  # noqa: PLC0415
        from ..route.positions import junction_traffic_lights  # noqa: PLC0415

        turn = self._route_turn
        try:
            ids = junction_traffic_lights(
                scenario_route_frame(),
                self._route_junction,
                self._route_approach,
                turn,
            )
        except (ValueError, IndexError) as exc:
            # A repeating action fires on every tick its trigger holds, and
            # the route is the same on each: said once a run (#2430).
            if self._report_missing():
                logger.warning("TrafficSignalAction [%s]: %s", self.label, exc)
            return []
        if not ids and self._report_missing():
            shown = "any way"
            if turn:
                shown = turn
            logger.warning(
                "TrafficSignalAction [%s]: no traffic light on the paths into route "
                "junction %d from %s turning %s",
                self.label,
                self._route_junction,
                self._route_approach,
                shown,
            )
        return ids

    def _shown_state(self) -> str:
        """The state set, with its arrows: ``Red with green arrows right``."""
        # Its name: str() of the IntEnum is "0" from Python 3.11 on.
        name = traffic_light_state_name(self._state)
        if self._green_arrows:
            name += f" with green arrows {', '.join(self._green_arrows)}"
        return name

    def _set_all(self, world: "carla.World") -> None:
        """Set every traffic light actor in the world."""
        count = 0
        for actor in world.get_actors().filter("traffic.traffic_light*"):
            actor.set_state(self._state)
            actor.freeze(self._freeze)
            set_green_arrows(actor, self._state, self._green_arrows)
            count += 1
        logger.info(
            "TrafficSignalAction [%s]: set %d traffic lights to %s (freeze=%s)",
            self.label,
            count,
            self._shown_state(),
            self._freeze,
        )

    def _set_by_lanelet2_ids(
        self,
        world: "carla.World",
        lanelet2_ids: Sequence[int],
    ) -> None:
        """Set traffic lights matching the given Lanelet2 regulatory element IDs.

        Each id resolves as the condition and the signal controllers resolve
        it (:func:`~..coordinate.traffic_light.find_traffic_lights_for_lanelet2_id`):
        by its OpenDRIVE controller, or, where no controller is named after it
        (a roadgen map), by the lanes: each CARLA light whose lanes -- those
        its OpenDRIVE signal's ``<validity>`` names
        (:func:`~..utils.light_lanes.signal_stops`), else its stop waypoints'
        -- walked forward up to :data:`~..utils.light_lanes.LIGHT_SEARCH_M`,
        reach this element first (the first lanelet on each branch carrying a
        ``traffic_light`` element, :func:`~..utils.light_lanes.elements_ahead`),
        unless another element's controller controls its signal.
        """
        seen: set[int] = set()  # actor ids: a light two ids name is set once
        count = 0
        unfound: list[int] = []
        for ll2_id in lanelet2_ids:
            lights = find_traffic_lights_for_lanelet2_id(world, ll2_id)
            if not lights:
                unfound.append(ll2_id)
                continue
            for light in lights:
                light_id = int(light.id)
                if light_id in seen:
                    continue
                seen.add(light_id)
                light.set_state(self._state)
                light.freeze(self._freeze)
                set_green_arrows(light, self._state, self._green_arrows)
                count += 1

        # A repeating action fires on every tick its trigger holds, and the
        # map's lights are the same on each: what it finds no light for is
        # said once a run (#2430), every such id in the one run.
        say = False
        if unfound or count == 0:
            say = self._report_missing()
        if say:
            for ll2_id in unfound:
                logger.warning(
                    "TrafficSignalAction [%s]: no traffic light found for "
                    "Lanelet2 traffic light ID %d",
                    self.label,
                    ll2_id,
                )
        if count == 0:
            if say:
                logger.warning(
                    "TrafficSignalAction [%s]: no matching signals found for "
                    "Lanelet2 IDs %s",
                    self.label,
                    list(lanelet2_ids),
                )
            return

        logger.info(
            "TrafficSignalAction [%s]: set %d traffic lights to %s "
            "for Lanelet2 IDs %s (freeze=%s)",
            self.label,
            count,
            self._shown_state(),
            list(lanelet2_ids),
            self._freeze,
        )


def _traffic_light_ids(label: str, given: Sequence[int]) -> list[int]:
    """*given* as a list of Lanelet2 ids, each a whole number (a numpy integer
    too), refused with a :class:`ValueError` naming
    ``lanelet2_traffic_light_ids`` otherwise.

    Checked as the action is built: a single id (``123``) failed only as the
    action fired, and a string (``"123"``) iterated as the ids ``'1'``,
    ``'2'``, ``'3'`` and set no light (#2273).
    """
    if isinstance(given, str):
        raise ValueError(
            f"{label}: lanelet2_traffic_light_ids must be a sequence of "
            f"Lanelet2 ids (ints), got {given!r}"
        )
    ids: list[int] = []
    try:
        for each in given:
            # True would read as id 1; operator.index() refuses a fraction
            # and a string, and takes a numpy integer.
            if isinstance(each, bool):
                raise TypeError("a boolean is not an id")
            ids.append(operator.index(each))
    except TypeError:
        raise ValueError(
            f"{label}: lanelet2_traffic_light_ids must be a sequence of "
            f"Lanelet2 ids (ints), got {given!r}"
        ) from None
    return ids
