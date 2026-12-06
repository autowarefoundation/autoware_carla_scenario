"""Smart-pedestrian action: a pedestrian moved by a motion generator (ARDY).

The motion is generated as the run plays it, by a model told what the
pedestrian is to do: in words (``"a man walks to the kerb, looks left and
right, then crosses"``), along a path of waypoints, through full-body
keyframes.  The model runs in its own container (:class:`ArdyBackend`),
started before the run by the queue (``@need_prepare``).
"""

from __future__ import annotations

import itertools
import json
import logging
import math
import numbers
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Union

import typesafe_carla.carla as carla

from ..action_state import ActionState
from ..conditions.base import BaseCondition, ScenarioResult
from ..control_domain import ControlDomain, movement_of
from ..entity.registry import find_pedestrian_entity
from ..entity_role import EntityRole
from ..pedestrian.ardy import ArdyBackend
from ..pedestrian.motion_client import (
    GeneratedFrame,
    PedestrianMotionClient,
    PoseKeyframe,
    RootWaypoint,
    TextSpan,
    to_carla,
    to_contract,
)
from ..pedestrian.poser import WalkerPoser, motion_frame
from ..pedestrian.skeleton import Vector, directions_from_joints
from ..prepare.declare import need_prepare
from ..prepare.pool import running_backend
from ..kinematics.walker_motion import world_seconds
from ..seed import SMART_PEDESTRIAN_STREAM, check_seed, derived_seed, resolve_seed
from .base import BaseAction, TickTiming

logger = logging.getLogger(__name__)

__all__ = ["SmartPedestrianControllerAction", "TimedPrompt", "WalkWaypoint"]

#: Ask for more motion once no more than this many seconds of it are left.
_REPLAN_LEAD_S = 0.25

_SESSIONS = itertools.count(1)


@dataclass(frozen=True)
class TimedPrompt:
    """What a pedestrian does from *time_s* seconds into its motion on, in
    words (:class:`SmartPedestrianControllerAction`'s *prompts*)."""

    time_s: float
    text: str


@dataclass(frozen=True)
class WalkWaypoint:
    """A CARLA world point a pedestrian passes
    (:class:`SmartPedestrianControllerAction`'s *waypoints*)."""

    x: float
    y: float


@need_prepare(ArdyBackend)
class SmartPedestrianControllerAction(BaseAction):
    """Move a pedestrian -- its whole body and where it goes -- as a motion
    generator (`ARDY <https://github.com/nv-tlabs/ardy>`_) has it move.

    Conditioned by any of:

    - **text**: *prompt*, the whole run's, or *prompts*
      (:class:`TimedPrompt`), each taking over at its time into the motion;
    - **waypoints**: CARLA world points (:class:`WalkWaypoint`) the
      pedestrian passes, in order, at *speed_ms* along the path from where it
      stands;
    - **keyframes**: a JSON file of full-body poses the motion passes
      through (see ``docs/pedestrian_motion.md``).

    The generator runs in a container the queue starts before the run
    (``backends.ardy`` of the config), on a GPU of this host; a host that
    cannot run it fails the run before it starts.  Every tick the action
    places the walker at the motion's root and poses its skeleton
    (:mod:`~autoware_carla_scenario.pedestrian`); the walker stays on the
    ground it stood on when the motion began.  It asks the generator for
    more as the motion it has runs out, synchronously, so a run replays
    exactly from the same *seed*.

    **Control domains**: the pedestrian's movement and animation, both, for
    as long as the motion plays.

    The action runs for *duration_s*; without one, until the last waypoint's
    or keyframe's time, whichever is later, and without either, until the
    scenario ends. A prompt that starts after that time never plays.

    Args:
        entity_name: ``role_name`` of the pedestrian.
        prompt: What the pedestrian does, in words; ``""``: no text.
        condition: Trigger condition (see :class:`BaseCondition`).
        timing: Tick phase.
        label: Human-readable identifier.
        once: If ``True`` (default) the action fires at most once.
        prompts: Texts, each taking over at its time into the motion (after
            *prompt*, from 0).
        waypoints: CARLA world points to pass, in order.
        speed_ms: Walking speed along *waypoints*, m/s.
        keyframes: A JSON file of full-body poses.  A relative path is taken
            from the working directory.
        duration_s: Stop after this many simulated seconds.
        seed: The seed of the generator's draws; ``None`` (the default)
            follows the run's seed (:func:`~autoware_carla_scenario.seed.resolve_seed`)
            through a stream of it keyed by *label*
            (:func:`~autoware_carla_scenario.seed.derived_seed`), so two
            pedestrians following the run's seed move apart, and neither
            draws what another consumer of the run's seed does (#2798).  A
            seed given is the generator's seed as it is.
        overrides: Take over a control domain of the pedestrian another
            action holds (:attr:`~BaseAction.overrides`).

    Raises:
        FileNotFoundError: If there is no file at *keyframes*.
        ValueError: If *speed_ms* or *duration_s* is not finite and
            positive or is a boolean, a prompt's time is not finite or is
            negative, a waypoint's ``x`` or ``y`` is not finite, or the
            keyframes file is malformed (a keyframe's ``time_s``, joints,
            ``x``, ``y`` or ``yaw_deg`` not finite included) -- a boolean
            or what is not a real number (a string) is refused for a
            prompt's time, a waypoint and a keyframe's values too -- or *seed* is not a whole number (``2`` or
            ``2.0``, read as 2; not ``2.5``, NaN, infinity or a boolean) or
            is negative.  The error names the parameter.

    When the action starts, a ValueError is raised too if a waypoint, a
    prompt or a keyframe falls on a frame of the generator's (its time times
    the generator's frame rate, a waypoint's the walk to it from the walker
    at *speed_ms*) that is not finite or is past ``2**63 - 1``, the largest
    the contract carries (#3005): the walker is handed back first.
    """

    _entity_name: str
    _texts: tuple[tuple[float, str], ...]
    _waypoints: tuple[tuple[float, float], ...]
    _speed_ms: float
    _keyframes: tuple["_Keyframe", ...]
    _duration_s: Optional[float]
    _seed: int  # the seed given, or the run's
    _draw_seed: int  # the generator's: _seed, or a stream of the run's
    _poser: WalkerPoser
    _client: Optional[PedestrianMotionClient]
    _session: str
    _fps: float
    _frames: list[GeneratedFrame]
    _started_at: float
    _end_s: Optional[float]
    _ground_z: float
    _moving: bool

    REISSUES_BY_DEFAULT = True

    def __init__(
        self,
        entity_name: Union[EntityRole, str],
        prompt: str = "",
        condition: Optional[BaseCondition] = None,
        timing: TickTiming = TickTiming.PRE_TICK,
        *,
        label: str = "smart_pedestrian",
        once: bool = True,
        prompts: Sequence[TimedPrompt] = (),
        waypoints: Sequence[WalkWaypoint] = (),
        speed_ms: float = 1.3,
        keyframes: Optional[str] = None,
        duration_s: Optional[float] = None,
        seed: Optional[int] = None,
        overrides: bool = False,
    ) -> None:
        # NaN passes `<= 0` and `< 0`: it would fail int() at start, or never
        # reach the end of the run; infinity would put every waypoint at 0.
        # A boolean would read as 0 or 1 (#2273, #2597).
        if isinstance(speed_ms, bool) or not math.isfinite(speed_ms) or speed_ms <= 0:
            raise ValueError(f"speed_ms must be finite and positive, not {speed_ms!r}")
        if duration_s is not None and (
            isinstance(duration_s, bool)
            or not math.isfinite(duration_s)
            or duration_s <= 0
        ):
            raise ValueError(
                f"duration_s must be finite and positive, not {duration_s!r}"
            )
        # Checked as TrafficSourceAction's seed is: int() alone would read
        # 2.5 or True as a seed, and take a negative one (#1495).
        if seed is not None:
            seed = check_seed("seed", seed)
        texts = [(0.0, prompt)] if prompt else []
        for timed in prompts:
            # A boolean would read as 0 s or 1 s, a string fail the
            # comparison with a TypeError (#2752).
            time_s = _real(timed.time_s, "a prompt's time_s")
            if not math.isfinite(time_s) or time_s < 0:
                raise ValueError(
                    "a prompt's time_s must be finite and not negative, "
                    f"not {timed.time_s!r}"
                )
            texts.append((time_s, str(timed.text)))
        # A NaN or infinite point would fail int() only when the action
        # starts, after the generator is up and the walker taken over; a
        # boolean would read as 0 m or 1 m, and float() would take a string
        # (#2752).
        points = []
        for index, point in enumerate(waypoints):
            x = _real(point.x, f"waypoint {index}'s x")
            y = _real(point.y, f"waypoint {index}'s y")
            if not (math.isfinite(x) and math.isfinite(y)):
                raise ValueError(
                    f"waypoint {index} must be finite, not ({point.x!r}, {point.y!r})"
                )
            points.append((x, y))
        super().__init__(
            label=label,
            condition=condition,
            timing=timing,
            once=once,
            until=_MotionEnded(self, label),
            overrides=overrides,
        )
        self._entity_name = str(entity_name)
        self._texts = tuple(sorted(texts, key=lambda span: span[0]))
        self._waypoints = tuple(points)
        self._speed_ms = float(speed_ms)
        self._keyframes = () if keyframes is None else _read_keyframes(keyframes)
        self._duration_s = duration_s
        # None takes the run's seed, as the other actions that draw do
        # (:mod:`~autoware_carla_scenario.seed`, #1835).
        self._seed = resolve_seed(seed)
        # The run's seed is every consumer's: a stream of it keyed by the
        # label, so two pedestrians following it do not move alike (#2798).
        self._draw_seed = (
            self._seed
            if seed is not None
            else derived_seed(self._seed, SMART_PEDESTRIAN_STREAM, self.label)
        )
        self._poser = WalkerPoser(self._entity_name, "SmartPedestrianControllerAction")
        self._client = None
        self._session = ""
        self._fps = 0.0
        self._frames = []
        self._started_at = 0.0
        self._end_s = None
        self._ground_z = 0.0
        self._moving = False

    @property
    def moving(self) -> bool:
        """Whether the generated motion moves the walker."""
        return self._moving

    @property
    def needs_tick_loop(self) -> bool:
        """Always: the motion is played a frame every tick until it ends."""
        return True

    def _control_claims(self) -> list[tuple[str, ControlDomain]]:
        """The pedestrian's movement and its animation."""
        return [
            *movement_of(self._entity_name),
            (self._entity_name, ControlDomain.ANIMATION),
        ]

    def execute(self, world: carla.World) -> None:
        """Open the session on the trigger's call; then, every tick, show the
        frame the run is at, asking for more motion as it runs out."""
        if self.state is ActionState.STANDBY:
            self._start(world)
            if self._moving:
                self._step(world)
            if not self._moving:
                # Nothing to move (no walker, or a motion over at once, e.g.
                # a lone keyframe at 0 s): over the moment it was commanded,
                # so it holds the pedestrian's movement and animation for
                # this tick alone, not into the next one its *until* is
                # asked on (#2752).
                self._hold_for_the_trigger_tick()
            return
        if self._moving:
            self._step(world)

    def _start(self, world: carla.World) -> None:
        self._end()
        entity = find_pedestrian_entity(self._entity_name)
        if entity is not None:
            entity.release_from_traffic(world)
        if not self._poser.begin(upper_body_only=False):
            return
        actor = self._poser.actor
        if actor is None:  # pragma: no cover - begin() succeeded
            return
        here = actor.get_transform()
        self._ground_z = float(here.location.z)
        backend = running_backend(ArdyBackend)
        # Kept at once: a call below that fails still has _end() close it
        # and hand the walker back.
        self._client = PedestrianMotionClient(
            backend.address(), timeout_s=backend.timeout_s
        )
        try:
            self._open(world, self._client, here)
        except BaseException:
            self._end()
            raise

    def _open(
        self, world: carla.World, client: PedestrianMotionClient, here: carla.Transform
    ) -> None:
        info = client.negotiate()
        self._fps = info.fps
        x, y, heading = to_contract(here.location.x, here.location.y, here.rotation.yaw)
        waypoints = _timed_waypoints((x, y), self._waypoints, self._speed_ms, info.fps)
        self._session = f"{self._entity_name}/{self.label}/{next(_SESSIONS)}"
        client.open_session(
            self._session,
            (x, y),
            heading,
            seed=self._draw_seed,
            texts=[
                TextSpan(
                    start_frame=_frame_at(at * info.fps, f"the prompt at {at!r} s"),
                    text=text,
                )
                for at, text in self._texts
            ],
            waypoints=waypoints,
            keyframes=[
                key.contract(info.joint_names, info.fps, (x, y, heading))
                for key in self._keyframes
            ],
        )
        self._frames = client.step(self._session, -1)
        self._started_at = world_seconds(world)
        ends = [waypoints[-1].frame / info.fps] if waypoints else []
        ends += [key.time_s for key in self._keyframes]
        if self._duration_s is not None:
            self._end_s = self._duration_s
        else:
            self._end_s = max(ends) if ends else None
        self._moving = True
        logger.info(
            "SmartPedestrianControllerAction: '%s' moves by %s %s (%s) at %.0f fps",
            self._entity_name,
            info.backend,
            info.backend_version,
            info.model,
            info.fps,
        )

    def _step(self, world: carla.World) -> None:
        elapsed = world_seconds(world) - self._started_at
        frame = motion_frame(elapsed, self._fps, self._end_s)
        if frame is None:
            self._end()
            return
        client = self._client
        if client is None:
            return
        last = self._frames[-1].frame if self._frames else -1
        if last - frame <= int(math.ceil(_REPLAN_LEAD_S * self._fps)):
            fresh = client.step(self._session, min(frame + 1, last))
            # The generator may keep more history than asked (whole tokens):
            # its frames take over from the first it sends.
            start = fresh[0].frame if fresh else last + 1
            # Frames already shown are dropped: a long run keeps only the plan ahead.
            self._frames = [f for f in self._frames if frame <= f.frame < start] + fresh
        self._show(frame)

    def _show(self, frame: int) -> None:
        frames = self._frames
        if not frames:
            return
        index = max(0, min(frame - frames[0].frame, len(frames) - 1))
        now = frames[index]
        after = frames[min(index + 1, len(frames) - 1)]
        x, y, yaw = to_carla(now.root[0], now.root[1], now.heading)
        nx, ny, _ = to_carla(after.root[0], after.root[1], after.heading)
        steps = max(1, after.frame - now.frame)
        velocity = carla.Vector3D(
            (nx - x) * self._fps / steps, (ny - y) * self._fps / steps, 0.0
        )
        if not self._poser.place(
            directions_from_joints(now.joints, now.heading),
            carla.Location(x=x, y=y, z=self._ground_z),
            yaw,
            velocity,
        ):
            # The walker was destroyed under the motion.
            self._end()

    def _end(self) -> None:
        """Hand the walker back and close the session."""
        was_moving = self._moving
        self._moving = False
        self._frames = []
        self._poser.end()
        client = self._client
        self._client = None
        if client is not None:
            if self._session:
                client.close_session(self._session)
            client.close()
        self._session = ""
        if was_moving:
            logger.info(
                "SmartPedestrianControllerAction: '%s' finished its motion",
                self._entity_name,
            )

    def _stopped(self, world: carla.World) -> None:
        self._end()

    def close(self) -> None:
        self._end()
        super().close()


class _Keyframe:
    """One full-body pose of a keyframes file, before the generator's joint
    order and rate are known."""

    def __init__(
        self,
        time_s: float,
        joints: dict[str, Vector],
        root: Optional[tuple[float, float]],
        yaw_deg: Optional[float],
    ) -> None:
        self.time_s = time_s
        self.joints = joints
        self.root = root
        self.yaw_deg = yaw_deg

    def contract(
        self, names: Sequence[str], fps: float, start: tuple[float, float, float]
    ) -> PoseKeyframe:
        """The pose in the contract frame, its joints in *names*' order, placed
        at its root (the motion's start pose where it gives none)."""
        missing = [name for name in names if name not in self.joints]
        if missing:
            raise ValueError(
                f"a keyframe at {self.time_s} s lacks joints the generator "
                f"places: {missing}"
            )
        if self.root is None:
            x, y = start[0], start[1]
        else:
            x, y, _ = to_contract(self.root[0], self.root[1], 0.0)
        heading = (
            start[2] if self.yaw_deg is None else to_contract(0.0, 0.0, self.yaw_deg)[2]
        )
        cos, sin = math.cos(heading), math.sin(heading)
        joints = []
        for name in names:
            forward, left, up = self.joints[name]
            joints.append(
                (x + forward * cos - left * sin, y + forward * sin + left * cos, up)
            )
        frame = _frame_at(self.time_s * fps, f"the keyframe at {self.time_s!r} s")
        return PoseKeyframe(frame=frame, joints=tuple(joints))


def _read_keyframes(path: Union[str, Path]) -> tuple[_Keyframe, ...]:
    """The poses of a keyframes file (``docs/pedestrian_motion.md``)."""
    file = Path(path).expanduser()
    if not file.is_file():
        raise FileNotFoundError(f"no keyframes file at {file}")
    try:
        document = json.loads(file.read_text())
        poses = []
        for entry in document["keyframes"]:
            time_s = _finite(entry["time_s"], "time_s")
            if time_s < 0:
                raise ValueError(
                    f"time_s must be finite and not negative, not {time_s!r}"
                )
            joints = {
                str(name): (
                    _finite(p[0], f"joint {name}"),
                    _finite(p[1], f"joint {name}"),
                    _finite(p[2], f"joint {name}"),
                )
                for name, p in entry["joints"].items()
            }
            if ("x" in entry) != ("y" in entry):
                # Its root would be dropped, the pose left at the start (#2553).
                given, absent = ("x", "y") if "x" in entry else ("y", "x")
                raise ValueError(
                    f"the keyframe at {time_s} s gives {given} without {absent}: "
                    "give both or neither"
                )
            root = (
                (_finite(entry["x"], "x"), _finite(entry["y"], "y"))
                if "x" in entry
                else None
            )
            yaw = _finite(entry["yaw_deg"], "yaw_deg") if "yaw_deg" in entry else None
            poses.append(_Keyframe(time_s, joints, root, yaw))
    except (
        KeyError,
        TypeError,
        ValueError,
        IndexError,
        AttributeError,
        json.JSONDecodeError,
    ) as error:
        raise ValueError(f"{file}: not a keyframes file ({error})") from None
    return tuple(sorted(poses, key=lambda pose: pose.time_s))


def _real(value: object, what: str) -> float:
    """*value* as a float, if it is a real number.  A boolean is refused, as
    *speed_ms* refuses one: ``True`` would read as 1 (#2273, #2532); so is
    what is not a real number, a string ``float()`` would take included
    (#2752).

    Raises:
        ValueError: If *value* is a boolean or not a real number.  The error
            names *what*.
    """
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{what} must be a finite number, not {value!r}")
    return float(value)


def _finite(value: object, what: str) -> float:
    """*value* (a keyframes file's) as a float.  ``json`` reads ``NaN`` and
    ``Infinity``, which would fail ``int()`` or place the pose nowhere only
    when the action starts.

    Raises:
        ValueError: If *value* is a boolean, not a real number (:func:`_real`)
            or not finite.  The error names *what*.
    """
    number = _real(value, what)
    if not math.isfinite(number):
        raise ValueError(f"{what} must be finite, not {number!r}")
    return number


def _timed_waypoints(
    start: tuple[float, float],
    points: Sequence[tuple[float, float]],
    speed_ms: float,
    fps: float,
) -> list[RootWaypoint]:
    """*points* (CARLA) in the contract frame, each at the frame a walk at
    *speed_ms* from *start* (contract) reaches it."""
    timed: list[RootWaypoint] = []
    x, y = start
    distance = 0.0
    for index, (px, py) in enumerate(points):
        cx, cy, _ = to_contract(px, py, 0.0)
        distance += math.hypot(cx - x, cy - y)
        x, y = cx, cy
        frame = _frame_at(
            distance / speed_ms * fps,
            f"the walk to waypoint {index} ({distance!r} m at speed_ms={speed_ms!r})",
        )
        timed.append(RootWaypoint(frame=frame, x=cx, y=cy))
    return timed


_MAX_FRAME = 2**63 - 1  # the contract's frame numbers are int64


def _frame_at(frames: float, what: str) -> int:
    """*frames* rounded to the generator's frame number *what* falls on.

    A finite time and speed can still make an infinite frame (a subnormal
    speed, points far apart, a time near the largest float) or one past
    int64: int() would raise an OverflowError, protobuf a ValueError of its
    own, when the action starts (#3005).

    Raises:
        ValueError: If *frames* is not finite or rounds past ``2**63 - 1``.
            The error names *what*.
    """
    frame = round(frames) if math.isfinite(frames) else None
    if frame is None or frame > _MAX_FRAME:
        raise ValueError(
            f"smart pedestrian: {what} takes too many frames ({frames!r}: "
            f"not finite or more than {_MAX_FRAME})"
        )
    return int(frame)


class _MotionEnded(BaseCondition):
    """Satisfied once the motion it watches has started and no longer moves
    the walker."""

    _action: SmartPedestrianControllerAction

    def __init__(self, action: SmartPedestrianControllerAction, label: str) -> None:
        super().__init__(label=f"{label}_ended")
        self._action = action

    def check(self, world: carla.World, elapsed: float) -> Optional[ScenarioResult]:
        if self._action.moving:
            return None
        return ScenarioResult(
            passed=True, message="the motion has ended", elapsed_seconds=elapsed
        )
