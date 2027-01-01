"""Hold-posture action: keep a pedestrian lying, sitting or crouching (#3577)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

from ..conditions.base import BaseCondition
from ..entity_role import EntityRole
from ..pedestrian.posture import get_posture
from .base import TickTiming
from .play_motion import MotionFrames, PlayMotionAction

__all__ = ["HoldPostureAction"]


class HoldPostureAction(PlayMotionAction):
    """Hold a pedestrian in a posture of the bundled table
    (:mod:`~autoware_carla_scenario.pedestrian.posture`): ``lying_supine``,
    ``lying_prone``, ``lying_side``, ``sitting``, ``crouching``.

    The posture is a motion of one frame, shown on the whole body as
    :class:`PlayMotionAction` shows one (``upper_body_only=False``,
    ``loop=True``): through CARLA's custom pose, the body lowered so its
    lowest point rests on the ground, the walker actor, its capsule and its
    bounding box left standing where CARLA has them.  So it begins as a
    motion does, once the pedestrian stands (and its *condition* holds), and
    takes the pedestrian's animation and its movement: nothing may walk it
    while it holds the posture.  It holds it until *duration_s* is up, or
    with none until the run ends, and then hands the walker back to its
    animation.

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
        duration_s: Stop holding it after this many simulated seconds.
            ``None`` (default): hold it until the scenario ends.
        overrides: Take over a control domain of the pedestrian another
            action holds (:attr:`~BaseAction.overrides`).

    Raises:
        ValueError: If the table has no such posture, or *duration_s* is not
            finite and positive.
    """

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

    @property
    def posture(self) -> str:
        """The posture held."""
        return self._motion_path

    def _load_motion(
        self, motion_path: Union[str, Path], fps: Optional[float]
    ) -> MotionFrames:
        """The bundled table's posture named *motion_path*."""
        del fps
        return get_posture(str(motion_path))
