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
at the simulation's pace from there.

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
recorded track id.  Vehicles keep their physics, and are given the velocity
between the samples they are placed between, so what reads their speed sees
the recording's; a pedestrian is walked at it.
"""

from __future__ import annotations

import itertools
import logging
import math
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Optional, Union

from ..conditions.base import BaseCondition, ScenarioResult
from ..conditions.or_condition import OrCondition
from ..replay import (
    KINDS,
    PEDESTRIAN,
    RecordedPose,
    RecordedTrack,
    Recording,
    load_recording,
)
from .base import BaseAction, TickTiming

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

logger = logging.getLogger(__name__)

__all__ = ["ReplayTrafficAction"]

#: How far under where it is recorded a road user waits while it is unseen, m.
_HIDDEN_DEPTH_M = 500.0
#: The role names of replayed road users: ``replay1``, ``replay2``...
_ROLE_PREFIX = "replay"
_ROLE_NUMBERS = itertools.count(1)

#: A kind's CARLA ``base_type``, for the server's own blueprint of it.
_BASE_TYPES: dict[str, str] = {
    "car": "car",
    "truck": "truck",
    "bus": "bus",
    "motorcycle": "motorcycle",
    "bicycle": "bicycle",
}
#: The blueprint a car is played by when *blueprints* names none, as a
#: vehicle entity's default (``authoring.entity_kinds.DEFAULT_MODELS``).
_DEFAULT_CAR = "vehicle.mini.cooper"
#: A pedestrian's, as a pedestrian entity's.
_DEFAULT_PEDESTRIAN = "walker.pedestrian.0015"


class _ReplayOver(BaseCondition):
    """Holds once the replay has run past the recording's end."""

    def __init__(self, action: "ReplayTrafficAction") -> None:
        super().__init__(label=f"{action.label}_recording_ended")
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
    """A track's actor in the world."""

    def __init__(self, role: str, actor: "carla.Actor", walker: bool) -> None:
        self.role = role
        self.actor = actor
        self.walker = walker
        self.hidden = False


class ReplayTrafficAction(BaseAction):
    """Replay the road users of a recorded scene, as they were recorded.

    Args:
        path: The recording: a T4Scene file (``.t4scene.pb``) or a T4 dataset
            directory (``Run.t4``, one of its versions, or its
            ``annotation/``).  Relative to the working directory.  A
            directory is read as a T4 dataset, a file as a T4Scene.
        start_time_s: How far into the recording (s) the replay starts when
            the action fires.
        include_pedestrians: Replay the recording's pedestrians too; by
            default only its vehicles (cars, trucks, buses, motorcycles,
            bicycles).
        max_gap_s: A road user is not shown between two of its samples more
            than this far apart (s): it was not seen in between.
        blueprints: The CARLA blueprint a kind (``car``, ``truck``, ``bus``,
            ``motorcycle``, ``bicycle``, ``pedestrian``) is played by; a kind
            it does not name takes the server's own.
        label, condition, timing, once, reissue: as for
            :class:`~autoware_carla_scenario.actions.base.BaseAction`.
        until: Ends the replay early, taking every replayed road user out of
            the world; with none it runs until the recording ends.

    Raises:
        ValueError: If the recording cannot be read, a kind of *blueprints*
            is unknown, or *start_time_s* or *max_gap_s* is
            negative or not finite.
    """

    REISSUES_BY_DEFAULT = True

    _recording: Recording
    _start_time_s: float
    _max_gap_s: float
    _include_pedestrians: bool
    _blueprints: dict[str, str]
    _chosen: dict[str, Optional[str]]
    _elapsed: float
    _started_at: Optional[float]
    _replayed: dict[str, _Replayed]
    _gone: set[str]
    _unplaced: set[str]
    _spawns: list[tuple[str, int]]
    _despawns: list[tuple[str, int]]
    _offsets: Optional[tuple[float, float, float]]
    _finished: bool

    def __init__(
        self,
        path: Union[str, Path],
        *,
        start_time_s: float = 0.0,
        include_pedestrians: bool = False,
        max_gap_s: float = 1.0,
        blueprints: Optional[Mapping[str, str]] = None,
        label: str = "replay_traffic",
        condition: Optional[BaseCondition] = None,
        timing: TickTiming = TickTiming.PRE_TICK,
        once: bool = True,
        until: Optional[BaseCondition] = None,
        reissue: Optional[bool] = None,
    ) -> None:
        for key, value in (("start_time_s", start_time_s), ("max_gap_s", max_gap_s)):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(
                    f"{key} must be finite and not negative, not {value!r}"
                )
        chosen = dict(blueprints or {})
        for kind in chosen:
            if kind not in KINDS:
                raise ValueError(
                    f"blueprints: unknown kind {kind!r} (one of {', '.join(KINDS)})"
                )
        super().__init__(
            label,
            condition=condition,
            timing=timing,
            once=once,
            until=until,
            reissue=reissue,
        )
        ended = _ReplayOver(self)
        self._until = ended if until is None else OrCondition([until, ended])
        self._recording = load_recording(path)
        self._start_time_s = float(start_time_s)
        self._max_gap_s = float(max_gap_s)
        self._include_pedestrians = bool(include_pedestrians)
        self._blueprints = chosen
        self._fresh_run()
        logger.info(
            "%s: %d road user(s), %.1f s, from %s",
            self.label,
            len(self._tracks()),
            self._recording.duration_s,
            self._recording.source,
        )

    def _fresh_run(self) -> None:
        self._chosen = {}
        self._elapsed = 0.0
        self._started_at = None
        self._replayed = {}
        self._gone = set()
        self._unplaced = set()
        self._spawns = []
        self._despawns = []
        self._offsets = None
        self._finished = False

    @property
    def recording(self) -> Recording:
        """The recording replayed."""
        return self._recording

    @property
    def finished(self) -> bool:
        """Whether the replay has run past the recording's end."""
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

    def take_despawns(self) -> list[tuple[str, int]]:
        """The road users taken out since the last call, for the run's log."""
        taken, self._despawns = self._despawns, []
        return taken

    def tick(self, world: "carla.World", elapsed: float) -> None:
        """Remember the scenario time, which :meth:`execute` is not given."""
        self._elapsed = elapsed
        BaseAction.tick(self, world, elapsed)

    def execute(self, world: "carla.World") -> None:
        """Place every road user where the recording has it now."""
        if self._finished:
            return
        if self._started_at is None:
            self._started_at = self._elapsed
        t = self._start_time_s + (self._elapsed - self._started_at)
        recording = self._recording
        hold = recording.hold_s
        if t > recording.duration_s + hold:
            self._clear(world)
            self._finished = True
            logger.info("%s: the recording ended", self.label)
            return
        for track in self._tracks():
            if track.track_id in self._gone:
                continue
            pose = track.pose_at(t, self._max_gap_s, hold)
            replayed = self._replayed.get(track.track_id)
            if pose is None:
                if t > track.end_s + hold:
                    self._remove(track.track_id)
                    self._gone.add(track.track_id)
                elif replayed is not None:
                    self._hide(replayed)
                continue
            if replayed is None:
                replayed = self._bring_in(world, track, pose)
                if replayed is None:
                    continue
            self._place(world, replayed, pose)

    def _stopped(self, world: "carla.World") -> None:
        self._clear(world)

    def close(self) -> None:
        """Take every replayed road user out of the world, at the run's end."""
        for track_id in list(self._replayed):
            self._remove(track_id)
        BaseAction.close(self)

    def reset(self) -> None:
        """Replay from the start in the next run (:meth:`BaseAction.reset`)."""
        for track_id in list(self._replayed):
            self._remove(track_id)
        BaseAction.reset(self)
        self._fresh_run()

    # -- the tracks ----------------------------------------------------------

    def _tracks(self) -> tuple[RecordedTrack, ...]:
        return tuple(
            track
            for track in self._recording.tracks
            if self._include_pedestrians or track.kind != PEDESTRIAN
        )

    def _clear(self, world: "carla.World") -> None:
        for track_id in list(self._replayed):
            self._remove(track_id)

    def _remove(self, track_id: str) -> None:
        replayed = self._replayed.pop(track_id, None)
        if replayed is None:
            return
        actor_id = int(replayed.actor.id)
        try:
            replayed.actor.destroy()
        except Exception:  # noqa: BLE001 - gone already: the runner's sweep
            logger.debug("%s: %s was gone already", self.label, replayed.role)
        self._despawns.append((replayed.role, actor_id))

    # -- the world -----------------------------------------------------------

    def _map_offsets(self) -> tuple[float, float, float]:
        """The ``map`` frame's ``(x, y, z)`` offsets from CARLA's."""
        if self._offsets is None:
            from ..coordinate.map_manager import MapManager  # noqa: PLC0415

            manager = MapManager.get_instance()
            try:
                ox, oy = manager.mgrs_offset
                oz = manager.z_offset
            except RuntimeError:
                logger.warning(
                    "%s: no Lanelet2 map is loaded; the recording's map frame "
                    "is taken as CARLA's with y flipped",
                    self.label,
                )
                ox, oy, oz = 0.0, 0.0, 0.0
            self._offsets = (float(ox), float(oy), float(oz))
        return self._offsets

    def _blueprint(self, world: "carla.World", kind: str) -> Optional[str]:
        """The blueprint *kind* is played by, chosen once a run."""
        if kind in self._chosen:
            return self._chosen[kind]
        named = self._blueprints.get(kind)
        found: Optional[str] = named
        if found is None:
            found = _server_blueprint(world, kind)
        if found is None:
            logger.warning(
                "%s: the server has no blueprint for a %s; its road users are "
                "not replayed",
                self.label,
                kind,
            )
        self._chosen[kind] = found
        return found

    def _bring_in(
        self, world: "carla.World", track: RecordedTrack, pose: RecordedPose
    ) -> Optional[_Replayed]:
        import typesafe_carla.carla as carla  # noqa: PLC0415

        name = self._blueprint(world, track.kind)
        if name is None:
            return None
        library = world.get_blueprint_library()
        try:
            blueprint = library.find(name)
        except (IndexError, RuntimeError):
            if track.track_id not in self._unplaced:
                self._unplaced.add(track.track_id)
                logger.warning("%s: no blueprint %r on the server", self.label, name)
            return None
        role = f"{_ROLE_PREFIX}{next(_ROLE_NUMBERS)}"
        if blueprint.has_attribute("role_name"):
            blueprint.set_attribute("role_name", role)
        x, y, z, _yaw = self._carla_pose(pose)
        actor = world.try_spawn_actor(
            blueprint,
            carla.Transform(carla.Location(x=x, y=y, z=z - _HIDDEN_DEPTH_M)),
        )
        if actor is None:
            if track.track_id not in self._unplaced:
                self._unplaced.add(track.track_id)
                logger.warning(
                    "%s: could not bring track %r in yet; trying again",
                    self.label,
                    track.track_id,
                )
            return None
        walker = str(actor.type_id).startswith("walker.")
        replayed = _Replayed(role, actor, walker)
        self._replayed[track.track_id] = replayed
        self._spawns.append((role, int(actor.id)))
        logger.info(
            "%s: track %r (%s) brought in as %s (%s)",
            self.label,
            track.track_id,
            track.kind,
            role,
            name,
        )
        return replayed

    def _carla_pose(self, pose: RecordedPose) -> tuple[float, float, float, float]:
        """A recorded box centre and heading in CARLA's frame: ``(x, y, z,
        yaw)``, yaw in degrees."""
        ox, oy, oz = self._map_offsets()
        return pose.x - ox, -(pose.y - oy), pose.z - oz, -math.degrees(pose.yaw)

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
                    x=location.x, y=location.y, z=location.z - _HIDDEN_DEPTH_M
                )
            )
        )
        replayed.hidden = True

    def _place(
        self, world: "carla.World", replayed: _Replayed, pose: RecordedPose
    ) -> None:
        import typesafe_carla.carla as carla  # noqa: PLC0415

        actor = replayed.actor
        if replayed.hidden:
            actor.set_simulate_physics(True)
            replayed.hidden = False
        x, y, z, yaw = self._carla_pose(pose)
        # The actor's origin, where it puts its own box's centre on the
        # recorded one: its box sits off its origin (a vehicle's is above it).
        box = actor.bounding_box.location
        heading = math.radians(yaw)
        cos_h, sin_h = math.cos(heading), math.sin(heading)
        origin = carla.Location(
            x=x - (cos_h * box.x - sin_h * box.y),
            y=y - (sin_h * box.x + cos_h * box.y),
            z=z - box.z,
        )
        actor.set_transform(carla.Transform(origin, carla.Rotation(yaw=yaw)))
        vx, vy = pose.vx, -pose.vy
        if replayed.walker:
            from ._trajectory_run import _as_walker, _walker_speed  # noqa: PLC0415

            speed = math.hypot(vx, vy)
            direction = (
                carla.Vector3D(vx / speed, vy / speed, 0.0)
                if speed > 1e-6
                else carla.Vector3D(cos_h, sin_h, 0.0)
            )
            _as_walker(actor).apply_control(
                carla.WalkerControl(direction=direction, speed=_walker_speed(speed))
            )
            return
        actor.set_target_velocity(carla.Vector3D(vx, vy, 0.0))
        actor.set_target_angular_velocity(
            carla.Vector3D(0.0, 0.0, -math.degrees(pose.yaw_rate))
        )


def _server_blueprint(world: "carla.World", kind: str) -> Optional[str]:
    """The server's own blueprint for a road user of *kind*: a vehicle
    entity's default car, the first of the other vehicles' ``base_type``,
    a pedestrian entity's default walker."""
    library = world.get_blueprint_library()
    if kind == PEDESTRIAN:
        preferred = _DEFAULT_PEDESTRIAN
        pattern = "walker.pedestrian.*"
    else:
        preferred = _DEFAULT_CAR if kind == "car" else ""
        pattern = "vehicle.*"
    found: list[str] = []
    for blueprint in library.filter(pattern):
        name = str(blueprint.id)
        if name == preferred:
            return name
        if kind == PEDESTRIAN:
            found.append(name)
            continue
        if (
            blueprint.has_attribute("base_type")
            and blueprint.get_attribute("base_type").as_str().lower()
            == _BASE_TYPES[kind]
        ):
            found.append(name)
    if found:
        return sorted(found)[0]
    return None
