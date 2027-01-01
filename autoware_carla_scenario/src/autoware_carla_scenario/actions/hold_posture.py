"""Hold-posture action: keep a pedestrian lying, sitting or crouching (#3577)."""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar, Optional, Union

import typesafe_carla.carla as carla

from ..action_state import ActionState
from ..conditions.base import BaseCondition
from ..entity_role import EntityRole
from ..kinematics.walker_motion import world_seconds
from ..pedestrian.posture import get_posture
from .base import TickTiming
from .play_motion import MotionFrames, PlayMotionAction, _Standing

__all__ = ["HoldPostureAction"]


class HoldPostureAction(PlayMotionAction):
    """Hold a pedestrian in a posture of the bundled table
    (:mod:`~autoware_carla_scenario.pedestrian.posture`): ``lying_supine``,
    ``lying_prone``, ``lying_side``, ``sitting``, ``crouching``.

    The posture is a motion of one frame, shown on the whole body as
    :class:`PlayMotionAction` shows one (``upper_body_only=False``,
    ``loop=True``): through CARLA's custom pose, the body lowered so its
    lowest point rests on the ground, the walker actor, its capsule and its
    bounding box left standing where CARLA has them.

    Unlike a motion, it fires on its *condition* alone -- from the first
    tick, with none -- and takes the pedestrian's animation and its movement
    then: nothing may walk or animate it from that tick on, whichever of the
    two fires first on it (a conflict,
    :class:`~autoware_carla_scenario.control_domain.ControlConflictError`,
    unless the other overrides).  It shows the posture once the pedestrian
    stands -- measured over two ticks, so from the second tick at the
    earliest, and for a hidden pedestrian once it is brought in -- and holds
    it until *duration_s* is up, or with none until the run ends, and then
    hands the walker back to its animation.  A pedestrian that stands but
    has no bones to pose ends it, warned.

    A pedestrian entity given a posture
    (:attr:`~autoware_carla_scenario.entity.pedestrian_entity.PedestrianEntityConfig.posture`,
    a scenario document's ``posture``) is held in it by one of these from
    when it is registered.

    Args:
        entity_name: ``role_name`` of the pedestrian.
        posture: The posture's name in the bundled table
            (:func:`~autoware_carla_scenario.pedestrian.posture.posture_names`;
            not ``standing``, the animation's own).
        condition: Trigger condition (see :class:`BaseCondition`).
        timing: Tick phase.
        label: Human-readable identifier.
        once: If ``True`` (default) the action fires at most once.
        duration_s: Stop holding it after this many simulated seconds of
            showing it.  ``None`` (default): hold it until the scenario ends.
        overrides: Take over a control domain of the pedestrian another
            action holds (:attr:`~BaseAction.overrides`).

    Raises:
        ValueError: If the table has no such posture, or *duration_s* is not
            finite and positive.
    """

    TRIGGER_WAITS_TO_STAND: ClassVar[bool] = False

    # Declared for the static check (docs/typecheck.md).
    _stands: _Standing
    _waiting: bool

    def __init__(
        self,
        entity_name: Union[EntityRole, str],
        posture: str,
        condition: Optional[BaseCondition] = None,
        timing: TickTiming = TickTiming.PRE_TICK,
        *,
        label: str = "hold_posture",
        once: bool = True,
        duration_s: Optional[float] = None,
        overrides: bool = False,
    ) -> None:
        super().__init__(
            entity_name,
            posture,
            condition,
            timing,
            label=label,
            once=once,
            loop=True,
            duration_s=duration_s,
            upper_body_only=False,
            overrides=overrides,
        )
        self._stands = _Standing(str(entity_name), label)
        self._waiting = False

    @property
    def posture(self) -> str:
        """The posture held."""
        return self._motion_path

    @property
    def waiting(self) -> bool:
        """Whether it has fired and waits for the pedestrian to stand."""
        return self._waiting

    def _load_motion(
        self, motion_path: Union[str, Path], fps: Optional[float]
    ) -> MotionFrames:
        """The bundled table's posture named *motion_path*."""
        del fps
        return get_posture(str(motion_path))

    def _in_progress(self) -> bool:
        """Whether the run is not over: waiting to stand, or holding it."""
        return self._playing or self._waiting

    def execute(self, world: carla.World) -> None:
        """Take the pedestrian over on the trigger's call; show the posture
        from the tick it stands, then on every tick of the run."""
        if self.state is ActionState.STANDBY:
            self._playing = False
            self._waiting = True
        if self._waiting:
            if self._stands.check(world, world_seconds(world)) is None:
                return
            self._waiting = False
            # Not posed (no bones, or gone under it): over, warned.
            self._start(world)
            return
        self._step(world)

    def reset(self) -> None:
        """Forget the earlier runs (:meth:`PlayMotionAction.reset`)."""
        super().reset()
        self._waiting = False
        self._stands.reset()

    def close(self) -> None:
        """Stop waiting, and hand the walker back (:meth:`PlayMotionAction.close`)."""
        self._waiting = False
        self._stands.close()
        super().close()

    def _stop(self) -> None:
        """Stop waiting, and hand the walker back to its animation."""
        self._waiting = False
        super()._stop()
