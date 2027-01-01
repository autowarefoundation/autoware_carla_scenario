"""Play-motion action: pose a pedestrian after a SOMA motion file."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import ClassVar, Optional, Protocol, Union

import typesafe_carla.carla as carla

from ..enum_settings import bool_setting
from ..action_state import ActionState
from ..conditions.and_condition import AndCondition
from ..conditions.base import BaseCondition, ScenarioResult
from ..control_domain import ControlDomain, movement_of
from ..entity.registry import find_pedestrian_entity
from ..entity_role import EntityRole
from ..kinematics.vector import Vector3
from ..kinematics.walker_motion import WalkerVelocities, world_seconds
from ..utils.clearance import HIDDEN_BELOW_M
from ..pedestrian.contract import MAX_MOTION_FPS
from ..pedestrian.poser import WalkerPoser, motion_frame
from ..pedestrian.skeleton import Vector
from ..pedestrian.soma import load_soma_motion
from .base import BaseAction, TickTiming
from ..number_settings import is_finite
from ..value_text import shown

logger = logging.getLogger(__name__)

__all__ = ["STANDING_SPEED_MS", "MotionFrames", "PlayMotionAction"]

#: The speed (m/s) at or under which a pedestrian stands, and may play a motion.
STANDING_SPEED_MS: float = 0.1


class MotionFrames(Protocol):
    """What :class:`PlayMotionAction` plays: a SOMA motion
    (:class:`~autoware_carla_scenario.pedestrian.soma.SomaMotion`) or a held
    posture (:class:`~autoware_carla_scenario.pedestrian.posture.Posture`)."""

    @property
    def fps(self) -> float:
        """Frames per second."""
        ...

    @property
    def frame_count(self) -> int:
        """How many frames it has."""
        ...

    def frame(self, index: int) -> dict[str, Vector]:
        """Frame *index*'s bone directions, by SOMA joint."""
        ...


class PlayMotionAction(BaseAction):
    """Play a SOMA motion -- a wave, a beckon -- on a pedestrian's skeleton.

    *motion_path* names an ``.npz`` written by SOMA-X's
    ``soma.io.save_soma_npz`` (`NVlabs/SOMA-X
    <https://github.com/NVlabs/SOMA-X>`_).  Every identity model SOMA-X has
    (MHR, SOMA, Anny, SMPL) moves the same SOMA skeleton, so a motion is played
    the same whichever body it was made for.  The walker keeps its blueprint's
    mesh; the motion is retargeted onto its ``crl_*`` bones
    (:mod:`~autoware_carla_scenario.pedestrian`) and shown through
    CARLA's custom pose (``Walker.set_bones()`` / ``blend_pose()``), one frame
    every tick, at the motion's own rate in simulated time.

    The custom pose is the whole skeleton: the bones the motion does not drive
    hold the frame of the walker's animation the motion began on.  So a walker
    plays a motion standing, and the action fires only while the pedestrian
    stands (no faster than :data:`STANDING_SPEED_MS`, measured from where it
    stood a tick before), as well as its *condition* holds: stop it first
    (``WalkStraightAction`` at speed 0).  A pedestrian parked under the map
    does not stand, nor one whose speed is not known yet (the first tick it
    is read, and the tick it is brought in): CARLA reports a walker on its
    controller standing even while it walks.  The
    hips are never driven: where the walker stands and faces stays CARLA's,
    and the motion is turned to face the way the walker does.

    **Control domains** (:mod:`~autoware_carla_scenario.control_domain`).  The
    motion takes the pedestrian's *animation* domain; driving the whole body
    (``upper_body_only=False``), its legs too, it takes its movement as well,
    so nothing may walk it while it plays.  With *upper_body_only* its
    movement stays free -- but a pedestrian walked under a motion glides,
    its legs frozen.

    The action runs until the motion has played (each loop of it, with
    *loop*, until *duration_s*), then hands the walker back to its animation,
    as it does when another action overrides it or the run ends mid-motion.

    Args:
        entity_name: ``role_name`` of the pedestrian.
        motion_path: The SOMA ``.npz``.  A relative path is taken from the
            working directory.
        condition: Trigger condition (see :class:`BaseCondition`).
        timing: Tick phase.
        label: Human-readable identifier.
        once: If ``True`` (default) the action fires at most once.
        fps: The motion's frames per second.  ``None`` (default): the file's
            ``fps`` if it stores one, else 30.  At most
            :data:`~autoware_carla_scenario.pedestrian.contract.MAX_MOTION_FPS`.
        loop: Play the motion over again when it ends.
        duration_s: Stop after this many simulated seconds.  ``None``
            (default): when the motion ends; with *loop*, never -- it plays
            until the scenario ends.
        upper_body_only: Drive the spine, neck and arms only (default); the
            legs keep the animation's pose.
        overrides: Take over a control domain of the pedestrian another
            action holds (:attr:`~BaseAction.overrides`).

    Raises:
        FileNotFoundError: If there is no file at *motion_path*.
        ValueError: If the file is not a SOMA body motion, *fps* (given or
            the file's) is not finite and positive or is above
            :data:`~autoware_carla_scenario.pedestrian.contract.MAX_MOTION_FPS`, or *duration_s* is not
            finite and positive, or either is a boolean.
    """

    # Declared for the static check (docs/typecheck.md).
    _entity_name: str
    _motion_path: str
    _motion: MotionFrames
    _loop: bool
    _duration_s: Optional[float]
    _upper_body_only: bool
    _poser: WalkerPoser
    _started_at: float
    _playing: bool

    REISSUES_BY_DEFAULT = True

    #: Whether the trigger waits for the pedestrian to stand, so the action
    #: fires (and takes its control domains) only then.  ``HoldPostureAction``
    #: fires on its trigger alone and waits to stand while it runs.
    TRIGGER_WAITS_TO_STAND: ClassVar[bool] = True

    def __init__(
        self,
        entity_name: Union[EntityRole, str],
        motion_path: Union[str, Path],
        condition: Optional[BaseCondition] = None,
        timing: TickTiming = TickTiming.PRE_TICK,
        *,
        label: str = "play_motion",
        once: bool = True,
        fps: Optional[float] = None,
        loop: bool = False,
        duration_s: Optional[float] = None,
        upper_body_only: bool = True,
        overrides: bool = False,
    ) -> None:
        # NaN passes `<= 0`, and NaN or infinity would fail int() mid-run.
        # A boolean would read as 0 or 1 (#2273, #2597).
        # One past MAX_MOTION_FPS overflows its frame numbers mid-run (#4092).
        if fps is not None and (
            isinstance(fps, bool)
            or not is_finite(fps)
            or fps <= 0
            or fps > MAX_MOTION_FPS
        ):
            raise ValueError(
                f"fps must be finite, positive and at most {MAX_MOTION_FPS:g}, "
                f"not {shown(fps)}"
            )
        if duration_s is not None and (
            isinstance(duration_s, bool) or not is_finite(duration_s) or duration_s <= 0
        ):
            raise ValueError(
                f"duration_s must be finite and positive, not {shown(duration_s)}"
            )
        finished: BaseCondition = _MotionPlayed(self, label)
        trigger: Optional[BaseCondition] = condition
        if self.TRIGGER_WAITS_TO_STAND:
            standing: BaseCondition = _Standing(str(entity_name), label)
            trigger = standing
            if condition is not None:
                given: BaseCondition = condition
                both: BaseCondition = AndCondition([given, standing], label=given.label)
                trigger = both
        super().__init__(
            label=label,
            condition=trigger,
            timing=timing,
            once=once,
            until=finished,
            overrides=overrides,
        )
        self._entity_name = str(entity_name)
        self._motion_path = str(motion_path)
        self._motion = self._load_motion(motion_path, fps)
        self._loop = bool_setting("loop", loop)
        self._duration_s = duration_s
        self._upper_body_only = bool_setting("upper_body_only", upper_body_only)
        self._poser = WalkerPoser(self._entity_name, type(self).__name__)
        self._started_at = 0.0
        self._playing = False

    def _load_motion(
        self, motion_path: Union[str, Path], fps: Optional[float]
    ) -> MotionFrames:
        """The motion *motion_path* names: a SOMA ``.npz``."""
        return load_soma_motion(motion_path, fps)

    @property
    def playing(self) -> bool:
        """Whether the motion is showing on the walker."""
        return self._playing

    def _in_progress(self) -> bool:
        """Whether the run is not over: the motion showing."""
        return self._playing

    @property
    def needs_tick_loop(self) -> bool:
        """Always: the motion is shown a frame every tick until it has played."""
        return True

    def _control_claims(self) -> list[tuple[str, ControlDomain]]:
        """The pedestrian's animation; its movement too for the whole body."""
        claims = [(self._entity_name, ControlDomain.ANIMATION)]
        if not self._upper_body_only:
            claims.extend(movement_of(self._entity_name))
        return claims

    def reset(self) -> None:
        """Forget the earlier runs' motion (:meth:`BaseAction.reset`)."""
        super().reset()
        self._started_at = 0.0
        self._playing = False

    def close(self) -> None:
        """Hand the walker back to its animation if the run ends mid-motion,
        and close the conditions (:meth:`BaseAction.close`)."""
        self._stop()
        super().close()

    def execute(self, world: carla.World) -> None:
        """Begin the motion on the trigger's call, then show its next frame on
        every tick of the run."""
        if self.state is ActionState.STANDBY:
            self._start(world)
            if not self._playing:
                # Nothing to play (no walker, one without the driven bones,
                # or one destroyed before its first frame): over the moment it was commanded, so it holds the
                # pedestrian's animation for this tick alone, not into the
                # next one its *until* is asked on (#2752).
                self._hold_for_the_trigger_tick()
            return
        self._step(world)

    def _start(self, world: carla.World) -> None:
        self._playing = False
        if not self._poser.begin(self._upper_body_only):
            logger.warning(
                "%s: not playing %s on '%s'",
                type(self).__name__,
                self._motion_path,
                self._entity_name,
            )
            return
        self._started_at = world_seconds(world)
        self._playing = True
        logger.info(
            "%s: '%s' plays %s (%d frames at %.1f fps)",
            type(self).__name__,
            self._entity_name,
            self._motion_path,
            self._motion.frame_count,
            self._motion.fps,
        )
        self._show(0)

    def _step(self, world: carla.World) -> None:
        if not self._playing:
            return
        elapsed = world_seconds(world) - self._started_at
        frame = motion_frame(elapsed, self._motion.fps, self._duration_s)
        if frame is None:
            self._stop()
            return
        count = self._motion.frame_count
        if frame >= count:
            if not self._loop:
                self._stop()
                return
            frame %= count
        self._show(frame)

    def _show(self, frame: int) -> None:
        if not self._poser.show(self._motion.frame(frame)):
            # The walker was destroyed under the motion.
            self._playing = False

    def _stopped(self, world: carla.World) -> None:
        """Overridden mid-motion: hand the walker back, as at the motion's end."""
        self._stop()

    def _stop(self) -> None:
        """Hand the walker back to its animation."""
        self._playing = False
        if self._poser.end():
            logger.info(
                "%s: '%s' finished its motion", type(self).__name__, self._entity_name
            )


class _MotionPlayed(BaseCondition):
    """Satisfied once the motion it watches is no longer showing."""

    _action: PlayMotionAction

    def __init__(self, action: PlayMotionAction, label: str) -> None:
        super().__init__(label=f"{label}_played")
        self._action = action

    def check(self, world: carla.World, elapsed: float) -> Optional[ScenarioResult]:
        if self._action._in_progress():
            return None
        return ScenarioResult(
            passed=True, message="the motion has played", elapsed_seconds=elapsed
        )


class _Standing(BaseCondition):
    """Satisfied while the pedestrian stands: no faster than
    :data:`STANDING_SPEED_MS`, measured as a walker moves
    (:meth:`~..kinematics.walker_motion.WalkerVelocities.velocity`).

    Read as the other conditions read an entity, present only: a pedestrian
    parked under the map (below
    :data:`~..utils.clearance.HIDDEN_BELOW_M`) does not stand, and
    nor does one whose speed is not known yet -- the first read, the first
    after it is brought in, or the first after ticks it was not checked on (a
    repeating action's runs, which check no trigger, or the pedestrian not
    there) -- since CARLA reports a walker on its controller standing even
    while it walks, and its move over the gap is not its speed now (#4600).
    """

    _entity_name: str
    _velocities: WalkerVelocities

    def __init__(self, entity_name: str, label: str) -> None:
        super().__init__(label=f"{label}_standing")
        self._entity_name = entity_name
        # The pedestrian's velocity, measured from where it stood when last
        # checked -- on the tick before: not across ticks the trigger was not
        # checked on, such as a repeating action's runs (#4600).
        self._velocities = WalkerVelocities(consecutive=True)

    def close(self) -> None:
        """Forget the pedestrian measured (the run is over)."""
        self._velocities.clear()
        super().close()

    def reset(self) -> None:
        """Forget the pedestrian measured (:meth:`BaseCondition.reset`)."""
        super().reset()
        self._velocities.clear()

    def check(self, world: carla.World, elapsed: float) -> Optional[ScenarioResult]:
        entity = find_pedestrian_entity(self._entity_name)
        if entity is None:
            return None
        actor = entity.actor
        if actor is None:
            return None
        walker: carla.Actor = actor
        if float(walker.get_location().z) < HIDDEN_BELOW_M:
            # Parked under the map: not in the scene.  Forget where it stood,
            # so it is measured afresh once it is brought in.
            self._velocities.forget(int(walker.id))
            return None
        read = self._velocities.velocity(walker, elapsed)
        if read is None:
            return None  # not known yet: nothing measured since it came in
        velocity: Vector3 = read
        speed = velocity.magnitude()
        if speed > STANDING_SPEED_MS:
            return None
        return ScenarioResult(
            passed=True,
            message=f"'{self._entity_name}' stands ({speed:.2f} m/s)",
            elapsed_seconds=elapsed,
        )
