"""Traffic signal controller action: put a junction into a named phase."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional

from ..conditions.base import BaseCondition
from ..signals.registry import find_signal_controller
from .base import BaseAction, TickTiming

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

logger = logging.getLogger(__name__)

__all__ = ["TrafficSignalControllerAction"]


class TrafficSignalControllerAction(BaseAction):
    """Jump a junction's controller to one of its declared phases.

    The difference from :class:`~autoware_carla_scenario.TrafficSignalAction`
    is not bureaucratic.  That one sets the lights it is given to the colour it
    is given, so a junction has to be assembled a light at a time -- and a
    scenario that forgets one, or that is interrupted between two of them,
    leaves two conflicting approaches green, a state no real road reaches.  A
    *phase* sets its signals together, at once.  A jump applies only what the
    target phase states: a signal it leaves out keeps the colour it showed
    before the jump (#4257).  So a phase meant as a jump target is best written
    whole, stating every signal its controller drives; it then puts the
    junction into a known state whatever was showing.  That holds for a 0 s
    target too, which the cycle leaves within the tick: its lights are set at
    the jump, so a signal it names that the next phase leaves out keeps the
    jumped colour, where a 0 s phase the cycle passes sets none.

    The phases themselves are declared in the document, under
    ``map.traffic_signal_controllers``, not here: this action only says *which*
    of them to show, by name.  They are the scenario's own -- a test of an ego
    creeping into a long amber and a test of the same crossing on a short cycle
    are two scenarios on one road.  What the *map* contributes is
    ``map.signal_groups``: which signals move together and which movements
    cross.  OpenSCENARIO splits it the same way, keeping its controllers under
    ``RoadNetwork/TrafficSignals``, a section of the scenario file rather than
    of the map.

    The cycle carries on from the phase this jumps to.  A junction forced green
    does not therefore stay green: that would be a second decision, and a
    scenario that wants it makes it by naming a phase whose duration is long
    enough, or by declaring a controller with one phase.

    The phase it jumps to counts as shown on the tick the jump lands, once,
    for :class:`~autoware_carla_scenario.TrafficSignalControllerCondition` --
    a 0 s phase too, which the cycle leaves within that tick (#4258).  Its
    ``timing`` must match where it is registered (``register_pre_tick`` or
    ``register_post_tick``): it tells the controller whether the jump lands
    ahead of the controller's tick or after it.

    Args:
        controller: Name of the controller, as declared in the document under
            ``map.traffic_signal_controllers``.
        phase: Name of the phase to show.
        condition: Trigger condition (see :class:`BaseCondition`).
        timing: Tick phase.
        label: Human-readable identifier.
        once: If ``True`` (default) the action fires at most once.
    """

    _controller: str
    _phase: str

    def __init__(
        self,
        controller: str,
        phase: str,
        condition: Optional[BaseCondition] = None,
        timing: TickTiming = TickTiming.PRE_TICK,
        *,
        label: str = "traffic_signal_controller",
        once: bool = True,
    ) -> None:
        super().__init__(label=label, condition=condition, timing=timing, once=once)
        self._controller = controller
        self._phase = phase

    def execute(self, world: "carla.World") -> None:
        """Show the named phase, and let the cycle continue from it."""
        controller = find_signal_controller(self._controller)
        if controller is None:
            # Looked up again on every tick a repeating action executes: said
            # once a run, not every tick (#2430).
            if self._report_missing():
                logger.warning(
                    "TrafficSignalControllerAction [%s]: no controller named "
                    "'%s' is running; this scenario declares none by that name",
                    self.label,
                    self._controller,
                )
            return

        # A pre-tick action jumps ahead of the controller's own tick, which
        # then counts a 0 s phase it leaves at once as shown (#4258); a
        # post-tick one jumps after it, and its phase is the current one.
        pre_tick = self.timing is not TickTiming.POST_TICK
        if controller.change_phase_to(self._phase, world, pre_tick=pre_tick):
            logger.info(
                "TrafficSignalControllerAction [%s]: '%s' now in phase '%s'",
                self.label,
                self._controller,
                self._phase,
            )
