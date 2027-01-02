"""Replay a recorded scene's road users around the ego, as they were recorded.

:class:`ReplayTrafficAction` is an environment action: it acts on no
entity, but brings into the world every road user of a recording -- a T4Scene
or a T4 dataset (:func:`~autoware_carla_scenario.replay.load_recording`) --
but its ego, and places each, every tick, where the recording has it at that
time: a kinematic replay, as a ``POSITION``-mode route is (docs/trajectory.md),
with no scenario entity behind it.  A road user is brought in when the
recording first has it, hidden while it is unseen (between two samples
farther apart than *max_gap_s*), and taken out of the world after its last
sample; when the recording ends -- or *until* fires -- every one left is.

**Time.**  The recording's clock starts when the action fires: on the tick it
does, the replay is at *start_time_s* seconds into the recording, and it runs
at the simulation's pace from there.  With ``follow="ego"`` it goes instead
by how far along the recorded ego's drive the ego has come
(:class:`~autoware_carla_scenario.replay.PlaceClock`): it waits for a slower
ego, skips ahead with a faster one, and runs by the clock again while the ego
has been standing for *standstill_s*.  The road users still do not react to it.

**Place.**  A recording is in Autoware's ``map`` frame, so it has to be
replayed on **the map it was recorded on**, loaded with the same projector:
a box's centre is put in CARLA's frame with the map's offsets
(:class:`~autoware_carla_scenario.coordinate.map_manager.MapManager`), and the
actor's origin where that puts its own box's centre.  With no Lanelet2 map
loaded the ``map`` frame is taken to be CARLA's with ``y`` flipped.

**Who they are.**  A road user is played by a CARLA blueprint of its kind
(``car``, ``truck``, ``bus``, ``motorcycle``, ``bicycle``; ``pedestrian``
with *include_pedestrians*): *blueprints* names one per kind, else the
server's own of that kind is taken.  Each is spawned as
``replay<N>`` (its role name), which the run's log records with its
recorded track id; *N* counts from 1 in each run, across every replay of it
(:func:`forget_replay_roles`), so a run names its road users the same
whatever ran before it in the process.  Vehicles keep their physics, and are
given the velocity between the samples they are placed between, so what reads
their speed sees the recording's; a pedestrian is walked at it.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Optional, Union

from ..authoring.entity_kinds import DEFAULT_MODELS
from ..conditions.base import (
    BaseCondition,
    ScenarioResult,
    find_actor_by_role_name,
)
from ..enum_settings import bool_setting
from ..conditions.or_condition import OrCondition
from ..constants import EGO_ROLE_NAME
from ..coordinate.transform import carla_xy_to_map, map_xy_to_carla
from ..entity.pedestrian_entity import walker_blueprints, walker_control_speed
from ..entity.vehicle_entity import _blueprints_of_base_type
from ..kinematics.walker_motion import is_walker
from ..replay import (
    KINDS,
    PEDESTRIAN,
    EgoPath,
    PlaceClock,
    RecordedPose,
    RecordedTrack,
    load_recording,
)
from ..replay.recording import is_gap
from ..signals.registry import find_signal_controller
from ..trajectory_recorder import map_frame_offset
from ._trajectory_run import HIDDEN_DEPTH_M, _as_walker
from .base import ActionState, BaseAction, TickTiming
from ..number_settings import is_finite
from ..value_text import shown

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

logger = logging.getLogger(__name__)

__all__ = ["ReplayTrafficAction", "forget_replay_roles"]

#: The role names of replayed road users: ``replay1``, ``replay2``...  One
#: count for every replay of a run, so two in a scenario never share a name;
#: started again when a run starts (:func:`forget_replay_roles`), so a run's
#: names -- and the WOSAC object ids taken from them -- do not depend on the
#: runs before it in the process (#3331).  A road user's number is taken at
#: its first spawn attempt in a playthrough, in the recording's order, and
#: kept for that playthrough (a repeat takes new ones): a spawn refused
#: and retried on a later tick tries the same name again, so a refusal in one
#: rollout and not another names each road user alike (#3422).
_ROLE_PREFIX = "replay"
_next_role_number = 1

#: What a replay may go by.
_FOLLOWS = ("clock", "ego")
#: The most of its recorded speed a road user is given as the recording catches
#: up with the ego: where it skips ahead there is no speed to speak of.
_MAX_RATE = 2.0


def forget_replay_roles() -> None:
    """Number the next road user replayed ``replay1`` again (a run starts)."""
    global _next_role_number
    _next_role_number = 1


class _ReplayOver(BaseCondition):
    """Holds once the replay has run past the recording's end."""

    def __init__(self, action: "ReplayTrafficAction", label: str) -> None:
        super().__init__(label=f"{label}_recording_ended")
        self._action = action

    def check(self, world: "carla.World", elapsed: float) -> Optional[ScenarioResult]:
        if not self._action.finished:
            return None
        return ScenarioResult(
            passed=True,
            message=f"{self._action.label}: the recording ended",
            elapsed_seconds=elapsed,
        )


class _Replayed:
    """A track's actor in the world, and where its box sits off its origin."""

    def __init__(self, role: str, actor: "carla.Actor") -> None:
        self.role = role
        self.actor = actor
        self.walker = is_walker(actor)
        box = actor.bounding_box.location
        self.box = (float(box.x), float(box.y), float(box.z))
        self.hidden = False


class ReplayTrafficAction(BaseAction):
    """Replay the road users of a recorded scene, as they were recorded.

    Args:
        path: The recording: a T4Scene file (``.t4scene.pb``) or a T4 dataset
            directory (``Run.t4``, one of its versions, or its
            ``annotation/``).  Relative to the working directory; a
            leading ``~`` is the home directory.  A directory is read as a
            T4 dataset, a file as a T4Scene.
        start_time_s: How far into the recording (s) the replay starts when
            the action fires: from 0 to the recording's duration (and the
            half frame its last frame is held for).
        include_pedestrians: Replay the recording's pedestrians too; by
            default only its vehicles (cars, trucks, buses, motorcycles,
            bicycles).
        max_gap_s: A road user is not shown between two of its samples more
            than this far apart (s): it was not seen in between.  Positive,
            and not below the recording's frame interval
            (:attr:`~autoware_carla_scenario.replay.Recording.step_s`, the
            median of its intervals), which is refused: most intervals would
            be gaps, and road users would stand still and jump from sample
            to sample.  The median alone does not keep that off a recording
            whose frames jitter: leave a margin, about 1.5 times the frame
            interval.
        end_time_s: How far into the recording (s) the replay ends, after
            *start_time_s*; by default at the recording's end.
        follow: What the recording goes by: ``"clock"``, or ``"ego"`` for the
            ego's place along the recorded ego's drive, which needs a T4Scene
            with the ego's poses and shape.
        standstill_s: With ``follow="ego"``, how long the ego stands still
            before the recording runs on by the clock, until it moves.
        signal_controller: The name of the signal controller that plays the
            recording's lights, kept in step with the replay
            (:meth:`~autoware_carla_scenario.signals.SignalController.slip`).
        blueprints: The CARLA blueprint a kind (``car``, ``truck``, ``bus``,
            ``motorcycle``, ``bicycle``, ``pedestrian``) is played by; a kind
            it does not name takes the server's own.
        label, condition, timing, once: as for
            :class:`~autoware_carla_scenario.actions.base.BaseAction`.
        until: Ends the replay early, taking every replayed road user out of
            the world; with none it runs until the recording ends.

    Raises:
        ValueError: If the recording cannot be read, a kind of *blueprints*
            is unknown, *start_time_s* or *max_gap_s* is negative or not
            finite, *start_time_s* is past the recording's end (nothing would
            be replayed), *max_gap_s* is 0 or below the recording's frame
            interval (#3764), *end_time_s* is not after *start_time_s*,
            *follow* is neither of its two, or it is ``"ego"`` and the
            recording does not have the ego's drive.
    """

    REISSUES_BY_DEFAULT = True

    _tracks: tuple[RecordedTrack, ...]
    _hold_s: float
    _start_time_s: float
    _max_gap_s: float
    _blueprints: dict[str, str]
    _chosen: dict[str, Optional["carla.ActorBlueprint"]]
    _elapsed: float
    _started_at: float
    _replayed: dict[str, _Replayed]
    _roles: dict[str, str]
    _spawns: list[tuple[str, int]]
    _despawns: list[tuple[str, int]]
    _offsets: Optional[tuple[float, float, float]]
    _finished: bool
    _end_s: float
    _ego: Optional[EgoPath]
    _standstill_s: float
    _signal_controller: Optional[str]
    _clock: Optional[PlaceClock]
    _time_s: float
    _read_at: float
    _rate: float

    def __init__(
        self,
        path: Union[str, Path],
        *,
        start_time_s: float = 0.0,
        include_pedestrians: bool = False,
        max_gap_s: float = 1.0,
        end_time_s: Optional[float] = None,
        follow: str = "clock",
        standstill_s: float = 5.0,
        signal_controller: Optional[str] = None,
        blueprints: Optional[Mapping[str, str]] = None,
        label: str = "replay_traffic",
        condition: Optional[BaseCondition] = None,
        timing: TickTiming = TickTiming.PRE_TICK,
        once: bool = True,
        until: Optional[BaseCondition] = None,
    ) -> None:
        # "false" would read as true (#3468).
        include_pedestrians = bool_setting("include_pedestrians", include_pedestrians)
        for key, value in (
            ("start_time_s", start_time_s),
            ("max_gap_s", max_gap_s),
            ("standstill_s", standstill_s),
            ("end_time_s", start_time_s if end_time_s is None else end_time_s),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not is_finite(value)
                or value < 0
            ):
                raise ValueError(
                    f"{key} must be finite and not negative, not {shown(value)}"
                )
        if max_gap_s == 0:
            raise ValueError(
                "max_gap_s must be positive, not 0: every interval between "
                "samples would be a gap"
            )
        if end_time_s is not None and end_time_s <= start_time_s:
            raise ValueError(
                f"end_time_s {end_time_s!r} is not after start_time_s {start_time_s!r}"
            )
        if follow not in _FOLLOWS:
            raise ValueError(
                f"follow must be one of {', '.join(_FOLLOWS)}, not {shown(follow)}"
            )
        chosen = dict(blueprints or {})
        for kind in chosen:
            if kind not in KINDS:
                raise ValueError(
                    f"blueprints: unknown kind {kind!r} (one of {', '.join(KINDS)})"
                )
        ended: BaseCondition = _ReplayOver(self, label)
        super().__init__(
            label,
            condition=condition,
            timing=timing,
            once=once,
            until=ended if until is None else OrCondition([until, ended]),
        )
        recording = load_recording(path)
        # Past the end, the first execute() would find the recording over and
        # replay nothing (#3764).  Its end is execute()'s: its last frame and
        # the half frame that is held -- which also keeps a start at the
        # duration itself, rounded from the frames' timestamps, in.
        if start_time_s > recording.duration_s + recording.hold_s:
            raise ValueError(
                f"start_time_s {start_time_s!r} is past the end of "
                f"{recording.source} ({recording.duration_s:g} s long): "
                "nothing would be replayed"
            )
        # pose_at() treats two samples farther apart than max_gap_s as unseen
        # in between: below the frame interval, most are, and road users
        # would stand still and jump at each sample (#3764).  Tested as
        # pose_at() tests an interval, with its tolerance of the stamps'
        # rounding: a 10 Hz recording's median interval may be
        # 0.10000000000000142 s, and a max_gap_s of 0.1 is no gap below it.
        step_s = recording.step_s
        if is_gap(step_s, max_gap_s):
            raise ValueError(
                f"max_gap_s {max_gap_s!r} is below the frame interval of "
                f"{recording.source} ({step_s:.6g} s, the median of its "
                "frames' intervals): road users would stand still and jump "
                f"from sample to sample; give at least {step_s:.6g}, or "
                f"about {1.5 * step_s:.6g} to leave a margin for jitter"
            )
        if follow == "ego" and recording.ego is None:
            raise ValueError(
                f"follow 'ego' needs the recorded ego's drive, and "
                f"{recording.source} has none: it is read from a T4Scene with "
                "the ego's poses, its length and its base_link_to_front"
            )
        self._tracks = tuple(
            track
            for track in recording.tracks
            if include_pedestrians or track.kind != PEDESTRIAN
        )
        self._hold_s = recording.hold_s
        self._end_s = recording.duration_s + recording.hold_s
        if end_time_s is not None:
            # The time is a sum of ticks: it may reach the end a hair late.
            self._end_s = min(self._end_s, float(end_time_s) + 1e-6)
        self._ego = recording.ego if follow == "ego" else None
        self._standstill_s = float(standstill_s)
        self._signal_controller = signal_controller or None
        self._start_time_s = float(start_time_s)
        self._max_gap_s = float(max_gap_s)
        self._blueprints = chosen
        self._chosen = {}
        self._offsets = None
        self._elapsed = 0.0
        self._replayed = {}
        self._spawns = []
        self._despawns = []
        self._start_run()
        logger.info(
            "%s: %d road user(s), %.1f s, from %s",
            self.label,
            len(self._tracks),
            recording.duration_s,
            recording.source,
        )

    def _start_run(self) -> None:
        self._started_at = self._elapsed
        self._time_s = self._start_time_s
        self._read_at = self._elapsed
        self._rate = 1.0
        self._clock = (
            None
            if self._ego is None
            else PlaceClock(self._ego, self._start_time_s, self._standstill_s)
        )
        self._finished = False
        # A playthrough, the first or a repeat, names its road users afresh.
        self._roles = {}

    @property
    def finished(self) -> bool:
        """Whether the replay has run past the recording's end, or
        *end_time_s*."""
        return self._finished

    @property
    def needs_tick_loop(self) -> bool:
        """``True``: the replay places its road users on every tick."""
        return True

    @property
    def replayed(self) -> dict[str, str]:
        """``{track id: role name}`` of the road users in the world now."""
        return {track: got.role for track, got in self._replayed.items()}

    def take_spawns(self) -> list[tuple[str, int]]:
        """The road users brought in since the last call, for the run's log."""
        taken, self._spawns = self._spawns, []
        return taken

    def recorded_track(self, role: str) -> Optional[str]:
        """The track id of the road user named *role* in this replay."""
        return next((t for t, named in self._roles.items() if named == role), None)

    def take_despawns(self) -> list[tuple[str, int]]:
        """The road users taken out since the last call, for the run's log."""
        taken, self._despawns = self._despawns, []
        return taken

    def tick(self, world: "carla.World", elapsed: float) -> None:
        """Remember the scenario time, which :meth:`execute` is not given,
        and take every road user out once the run ends -- by the recording's
        end or by *until*."""
        self._elapsed = elapsed
        BaseAction.tick(self, world, elapsed)
        if self.state is ActionState.END_TRANSITION:
            self._remove_all()

    def execute(self, world: "carla.World") -> None:
        """Place every road user where the recording has it now."""
        if self.state is ActionState.STANDBY:
            # The trigger's call: a run starts, the first or a repeat.
            self._start_run()
        if self._finished:
            return
        t = self._recording_time(world)
        hold = self._hold_s
        if t > self._end_s:
            self._remove_all()
            self._finished = True
            logger.info("%s: the recording ended", self.label)
            return
        for track in self._tracks:
            pose = track.pose_at(t, self._max_gap_s, hold)
            replayed = self._replayed.get(track.track_id)
            if pose is None:
                if replayed is None:
                    continue
                if t > track.end_s + hold:
                    self._remove(track.track_id)
                else:
                    self._hide(replayed)
                continue
            if replayed is None:
                replayed = self._bring_in(world, track, pose)
                if replayed is None:
                    continue
            self._place(replayed, pose)

    def _recording_time(self, world: "carla.World") -> float:
        """How far into the recording the replay is now (s)."""
        if self._clock is None:
            return self._start_time_s + (self._elapsed - self._started_at)
        dt = self._elapsed - self._read_at
        self._read_at = self._elapsed
        if dt <= 0.0:
            return self._time_s
        ego = find_actor_by_role_name(world, EGO_ROLE_NAME)
        before = self._time_s
        if ego is None:
            # No place to go by.
            self._rate = 1.0
            self._time_s = self._clock.run_on(dt)
            return self._time_s
        ox, oy, _oz = self._map_offsets()
        pose = ego.get_transform()
        moving = ego.get_velocity()
        x, y = carla_xy_to_map(pose.location.x, pose.location.y, (ox, oy))
        self._time_s = self._clock.advance(
            x, y, -math.radians(pose.rotation.yaw), math.hypot(moving.x, moving.y), dt
        )
        went = self._time_s - before
        self._rate = min(went / dt, _MAX_RATE)
        self._slip_lights(went - dt)
        return self._time_s

    def _slip_lights(self, seconds: float) -> None:
        """Keep the recorded lights in step with the recording."""
        if self._signal_controller is None:
            return
        controller = find_signal_controller(self._signal_controller)
        if controller is not None:
            controller.slip(seconds)
        elif self._report_missing():
            logger.warning(
                "%s: no signal controller named %r is running; the recorded "
                "lights do not follow the replay",
                self.label,
                self._signal_controller,
            )

    def _stopped(self, world: "carla.World") -> None:
        self._remove_all()

    def close(self) -> None:
        """Take every replayed road user out of the world, at the run's end."""
        self._remove_all()
        BaseAction.close(self)

    def reset(self) -> None:
        """Replay from the start in the next run (:meth:`BaseAction.reset`)."""
        self._remove_all()
        BaseAction.reset(self)
        self._chosen = {}
        self._offsets = None
        self._elapsed = 0.0
        self._spawns = []
        self._despawns = []
        self._start_run()

    # -- the world -----------------------------------------------------------

    def _remove_all(self) -> None:
        for track_id in list(self._replayed):
            self._remove(track_id)

    def _remove(self, track_id: str) -> None:
        replayed = self._replayed.pop(track_id)
        actor_id = int(replayed.actor.id)
        try:
            replayed.actor.destroy()
        except Exception:  # noqa: BLE001 - gone already: the runner's sweep
            logger.debug("%s: %s was gone already", self.label, replayed.role)
        self._despawns.append((replayed.role, actor_id))

    def _map_offsets(self) -> tuple[float, float, float]:
        """The ``map`` frame's ``(x, y, z)`` offsets from CARLA's."""
        if self._offsets is None:
            offsets = map_frame_offset()
            if offsets is None:
                logger.warning(
                    "%s: no Lanelet2 map is loaded; the recording's map frame "
                    "is taken as CARLA's with y flipped",
                    self.label,
                )
                offsets = (0.0, 0.0, 0.0)
            self._offsets = offsets
        return self._offsets

    def check_world_blueprints(self, world: "carla.World") -> None:
        """Refuse a nonempty replay when no included kind can be played."""
        kinds = sorted({track.kind for track in self._tracks})
        if kinds and not any(
            self._blueprint(world, kind) is not None for kind in kinds
        ):
            raise ValueError(
                f"{self.label}: no replay blueprint for {', '.join(kinds)} "
                "on this server"
            )

    def _blueprint(
        self, world: "carla.World", kind: str
    ) -> Optional["carla.ActorBlueprint"]:
        """The blueprint *kind* is played by, chosen once a run."""
        if kind in self._chosen:
            return self._chosen[kind]
        name = self._blueprints.get(kind) or _server_blueprint(world, kind)
        blueprint: Optional["carla.ActorBlueprint"] = None
        if name is not None:
            try:
                blueprint = world.get_blueprint_library().find(name)
            except (IndexError, RuntimeError):
                blueprint = None
        if blueprint is None:
            logger.warning(
                "%s: the server has no blueprint %s for a %s; its road users "
                "are not replayed",
                self.label,
                repr(name) if name else "",
                kind,
            )
        self._chosen[kind] = blueprint
        return blueprint

    def _bring_in(
        self, world: "carla.World", track: RecordedTrack, pose: RecordedPose
    ) -> Optional[_Replayed]:
        import typesafe_carla.carla as carla  # noqa: PLC0415

        global _next_role_number
        blueprint = self._blueprint(world, track.kind)
        if blueprint is None:
            return None
        # The track's name, taken at its first spawn attempt and kept, so
        # a refused spawn retried later is named as if it had gone in at once
        # (#3331, #3422).
        role = self._roles.get(track.track_id)
        if role is None:
            role = f"{_ROLE_PREFIX}{_next_role_number}"
            _next_role_number += 1
            self._roles[track.track_id] = role
        if blueprint.has_attribute("role_name"):
            blueprint.set_attribute("role_name", role)
        x, y, z, _yaw = self._carla_pose(pose)
        actor = world.try_spawn_actor(
            blueprint,
            carla.Transform(carla.Location(x=x, y=y, z=z - HIDDEN_DEPTH_M)),
        )
        if actor is None:
            # Tried again on the next tick it is seen.
            logger.debug(
                "%s: could not bring track %r in yet", self.label, track.track_id
            )
            return None
        replayed = _Replayed(role, actor)
        self._replayed[track.track_id] = replayed
        self._spawns.append((role, int(actor.id)))
        logger.info(
            "%s: track %r (%s) brought in as %s (%s)",
            self.label,
            track.track_id,
            track.kind,
            role,
            blueprint.id,
        )
        return replayed

    def _carla_pose(self, pose: RecordedPose) -> tuple[float, float, float, float]:
        """A recorded box centre and heading in CARLA's frame: ``(x, y, z,
        yaw)``, yaw in degrees."""
        ox, oy, oz = self._map_offsets()
        x, y = map_xy_to_carla(pose.x, pose.y, (ox, oy))
        return x, y, pose.z - oz, -math.degrees(pose.yaw)

    def _hide(self, replayed: _Replayed) -> None:
        if replayed.hidden:
            return
        import typesafe_carla.carla as carla  # noqa: PLC0415

        actor = replayed.actor
        location = actor.get_location()
        actor.set_simulate_physics(False)
        actor.set_transform(
            carla.Transform(
                carla.Location(
                    x=location.x, y=location.y, z=location.z - HIDDEN_DEPTH_M
                )
            )
        )
        replayed.hidden = True

    def _place(self, replayed: _Replayed, pose: RecordedPose) -> None:
        import typesafe_carla.carla as carla  # noqa: PLC0415

        actor = replayed.actor
        if replayed.hidden:
            actor.set_simulate_physics(True)
            replayed.hidden = False
        x, y, z, yaw = self._carla_pose(pose)
        # The actor's origin, where it puts its own box's centre on the
        # recorded one: its box sits off its origin (a vehicle's is above it).
        bx, by, bz = replayed.box
        heading = math.radians(yaw)
        cos_h, sin_h = math.cos(heading), math.sin(heading)
        origin = carla.Location(
            x=x - (cos_h * bx - sin_h * by),
            y=y - (sin_h * bx + cos_h * by),
            z=z - bz,
        )
        actor.set_transform(carla.Transform(origin, carla.Rotation(yaw=yaw)))
        # As fast as it is being moved: a recording held back stands.
        rate = self._rate
        vx, vy = rate * pose.vx, -rate * pose.vy
        if replayed.walker:
            speed = math.hypot(vx, vy)
            direction = (
                carla.Vector3D(vx / speed, vy / speed, 0.0)
                if speed > 1e-6
                else carla.Vector3D(cos_h, sin_h, 0.0)
            )
            _as_walker(actor).apply_control(
                carla.WalkerControl(
                    direction=direction, speed=walker_control_speed(speed)
                )
            )
            return
        actor.set_target_velocity(carla.Vector3D(vx, vy, 0.0))
        actor.set_target_angular_velocity(
            carla.Vector3D(0.0, 0.0, -math.degrees(rate * pose.yaw_rate))
        )


def _server_blueprint(world: "carla.World", kind: str) -> Optional[str]:
    """The server's own blueprint for a road user of *kind*: an entity's
    default (``DEFAULT_MODELS``) for a car or a pedestrian, else the first of
    the server's of its kind, by id."""
    if kind == PEDESTRIAN:
        preferred = DEFAULT_MODELS["pedestrian"]
        found = walker_blueprints(world)
    else:
        # A kind is the vehicle's CARLA ``base_type``.
        preferred = DEFAULT_MODELS["vehicle"] if kind == "car" else ""
        found = _blueprints_of_base_type(world, kind)
    if preferred in found:
        return preferred
    return found[0] if found else None
