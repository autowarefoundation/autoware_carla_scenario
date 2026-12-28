"""A run's trajectory log as one WOSAC rollout (docs/wosac.md).

The Waymo Open Sim Agents Challenge (WOSAC) takes a simulation as
``sim_agents_submission.proto``'s messages: a ``JointScene`` -- one rollout,
every simulated agent's ``SimulatedTrajectory`` (box centre and heading, 10 Hz)
-- many of which, run from the same initial conditions, make a scenario's
``ScenarioRollouts``.  This module reads a run's trajectory log
(``{stem}.trajectory.jsonl``, docs/trajectory_log.md; no CARLA needed) and
writes it as a ``ScenarioRollouts`` of one ``JointScene``, so the runs of one
scenario -- its seeds -- are its rollouts: :mod:`.pack` merges them and builds
the submission.

The rows are WOSAC's: 10 Hz from the log's first tick, the current state at
``current_index`` (WOSAC's ``current_time_index``, 10: 1 s of history) and the
``steps`` rows after it (80, the 8 s WOSAC scores) in the rollout.  The agents
are the vehicles and walkers on the scene at the current row, as WOSAC
simulates the objects valid at its current step.  Each one's ``object_id`` is
derived from its role name (:func:`object_id_of`), which the scenario gives
it, so an entity has the same id in every run of a scenario, whatever CARLA
actor id it got.  A row where an agent is not in the log (it was despawned, or
the log skipped the tick) holds its last pose, and is marked invalid in
``valid`` when the boxes are written (``with_boxes``).  An agent is followed
by its role on every row, so a new actor of its role (a walker CARLA's crowd
took for run over, re-spawned) goes on as the same agent.  A value the log
holds as null (not finite) is unknown: a road user whose pose or box is
unknown on a row is not on it (docs/wosac.md).
"""

from __future__ import annotations

import logging
from collections.abc import Container, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, cast

import numpy as np
import orjson

from ..atomic_file import write_bytes_atomically
from ..constants import CARLA_BICYCLE_BLUEPRINTS
from ..entity_role import canonical_role_name
from ..run_results.comparison import record_verdict
from ..run_outputs import WOSAC_SUFFIX, wosac_agents_path

# The trajectory log's reader and its frame math are the T4Scene export's.
from ..t4_scene.convert import _Log, _MapFrame, _read_log, box_poses
from ..t4_scene.grid import is_ego, scene_stem
from ..utils.clearance import HIDDEN_BELOW_M
from ._proto import scenario_pb2, sim_agents_submission_pb2

# The ids and counts are wosac.ids', re-exported here, where they were.
from .ids import (
    _INT32_MAX,
    _checked_object_ids,
    checked_count,
    object_id_of,
    scenario_id_of,
)

__all__ = [
    "CURRENT_INDEX",
    "FUTURE_STEPS",
    "STEP_S",
    "WosacAgent",
    "WosacRollout",
    "checked_count",
    "object_id_of",
    "object_type_of",
    "scenario_id_of",
    "trajectory_log_to_rollout",
    "write_rollout",
]

logger = logging.getLogger(__name__)

#: WOSAC's time step: its scenarios and rollouts are 10 Hz.
STEP_S = 0.1
#: WOSAC's ``current_time_index``: the rows 0-10 are the history, 10 the
#: current state the rollouts start from.
CURRENT_INDEX = 10
#: The rows after the current one a WOSAC rollout holds: 8 s.
FUTURE_STEPS = 80

_TRACK = scenario_pb2.Track


@dataclass(frozen=True)
class WosacAgent:
    """One simulated agent of a rollout: who its ``object_id`` stands for."""

    #: The ``SimulatedTrajectory.object_id``.
    object_id: int
    #: Its role name, as :func:`canonical_role_name` reads it (``Ego``).
    role: str
    #: Its CARLA actor id in this run.
    actor_id: int
    #: Its blueprint.
    type_id: str
    #: The rows of the rollout the log has it on (the others hold its pose).
    valid_steps: int
    #: Its box centre and heading on the current row (``x, y, z, heading``,
    #: in the rollout's frame): the initial state every rollout of the
    #: scenario has to share (:func:`.pack.check_runs`).
    current: tuple[float, float, float, float]

    @property
    def object_type(self) -> int:
        """Its ``Track.ObjectType`` (:func:`object_type_of`)."""
        return object_type_of(self.type_id)

    @property
    def ego(self) -> bool:
        """Whether it is the ego."""
        return is_ego(self.role)


@dataclass(frozen=True)
class WosacRollout:
    """A converted log: its ``ScenarioRollouts`` (one ``JointScene``), and
    what :func:`write_rollout` writes beside it."""

    rollouts: sim_agents_submission_pb2.ScenarioRollouts
    agents: tuple[WosacAgent, ...]
    #: The log's stem.
    stem: str
    #: The CARLA frame of the current row.
    current_frame: int
    #: Whether positions are in Autoware's ``map`` frame, offsets and all.
    map_frame: bool
    #: The offset added to every position: the map's MGRS and elevation
    #: offsets with :attr:`map_frame`, else zero.
    offset: tuple[float, float, float]
    current_index: int
    steps: int
    #: The rows after the end of the log, which hold every agent's last pose.
    padded_steps: int
    #: The run's verdict, the log's ``result`` record (``None`` without one).
    result: Optional[Mapping[str, Any]]
    #: The run's seed, the log's ``run`` record (``None`` without one).
    seed: Optional[int] = None
    #: The digest of the concrete scenario the run ran, its seed aside
    #: (:mod:`~autoware_carla_scenario.scenario_hash`; ``None`` without one).
    scenario_hash: Optional[str] = None

    @property
    def current_t(self) -> float:
        """The current row's time after the log's first tick, seconds."""
        return round(self.current_index * STEP_S, 6)

    @property
    def frame(self) -> str:
        """``map`` (Autoware's ``map`` frame) or ``local`` (its axes at
        CARLA's world origin: no MGRS or elevation offset)."""
        return "map" if self.map_frame else "local"

    def metadata(self) -> dict[str, Any]:
        """What ``{stem}.wosac.json`` holds: the rollout's grid, frame and
        agents, which the ``ScenarioRollouts`` has no field for."""
        result = None
        if self.result is not None:
            result = {
                "passed": self.result.get("passed"),
                # Inferred for a log written before its result record had
                # one: an invalid run is neither a pass nor a failure (#4391).
                "verdict": record_verdict(self.result),
                "message": self.result.get("message"),
            }
        return {
            "scenario_id": self.rollouts.scenario_id,
            "stem": self.stem,
            "step_s": STEP_S,
            "current_index": self.current_index,
            "steps": self.steps,
            "padded_steps": self.padded_steps,
            "current_frame": self.current_frame,
            "current_t": self.current_t,
            "frame": self.frame,
            "offset": list(self.offset),
            "result": result,
            "seed": self.seed,
            "scenario_hash": self.scenario_hash,
            "agents": [
                {
                    "object_id": agent.object_id,
                    "role": agent.role,
                    "actor_id": agent.actor_id,
                    "type_id": agent.type_id,
                    "object_type": _TRACK.ObjectType.Name(agent.object_type),
                    "ego": agent.ego,
                    "valid_steps": agent.valid_steps,
                    "current": list(agent.current),
                }
                for agent in self.agents
            ],
        }


def object_type_of(type_id: str) -> int:
    """The ``Track.ObjectType`` of a CARLA blueprint: a walker is a
    pedestrian, one of CARLA's bicycles a cyclist, any other vehicle a
    vehicle (motorcycles too, as in the Waymo Open Dataset), else other."""
    if type_id.startswith("walker."):
        return _TRACK.TYPE_PEDESTRIAN
    if type_id in CARLA_BICYCLE_BLUEPRINTS:
        return _TRACK.TYPE_CYCLIST
    if type_id.startswith("vehicle."):
        return _TRACK.TYPE_VEHICLE
    return _TRACK.TYPE_OTHER


def _unknown(log: _Log, states: Any, frame: int) -> Any:
    """Which of the (N, 10) actor *states* of the tick on *frame* are road
    users on the scene whose pose there, or whose box, is unknown: a
    position, rotation, ``extent`` or ``center`` value the log holds as null
    (a non-finite one), which :func:`box_poses` would turn into NaN.  One
    whose height alone is unknown is also not :meth:`_Log.present`; one
    hidden under the map (a known height below ``HIDDEN_BELOW_M``) is off the
    scene, whatever else is unknown."""
    unknown = []
    for state in states:
        actor = log.actors.get(int(state[0]))
        hidden = bool(np.isfinite(state[3]) and state[3] < HIDDEN_BELOW_M)
        unknown.append(
            actor is not None
            and log.on_scene(int(state[0]), frame)
            and not hidden
            and not (
                np.isfinite(state[1:7]).all()
                and np.isfinite(actor.extent + actor.center).all()
            )
        )
    return np.array(unknown, dtype=bool).reshape(-1)


def _roles_at(
    log: _Log,
    states: Any,
    frame: int,
    include_ego: bool,
    path: Path,
    only: Optional[Container[str]] = None,
) -> tuple[dict[str, tuple[int, int]], list[int], list[tuple[str, int]]]:
    """The road users of the (N, 10) actor *states* of the tick on *frame*
    that are on the scene, by canonical role: each one's (index in *states*,
    actor id), in the order the log has them; the actor ids of the ones
    without a role name; and the (canonical role, actor id) of the named ones
    whose pose or box is unknown there (:func:`_unknown`), which are not
    among the roles.  Two of one role are refused, whether their poses are
    known or not.

    With *only* (the agents' roles), the others are left out unchecked: a
    road user that is not an agent is not read, so two of its role on a row
    after the current one do not stop the export."""
    roles: dict[str, tuple[int, int]] = {}
    unnamed: list[int] = []
    lost: list[tuple[str, int]] = []
    #: The actor of each role seen, its pose known or not.
    seen: dict[str, int] = {}
    unknown = _unknown(log, states, frame)
    for index in np.flatnonzero(log.present(states, frame) | unknown):
        actor_id = int(states[index][0])
        actor = log.actors[actor_id]
        if is_ego(actor.role) and not include_ego:
            continue
        if not actor.role:
            unnamed.append(actor_id)
            continue
        role = canonical_role_name(actor.role)
        if only is not None and role not in only:
            continue
        if role in seen:
            raise ValueError(
                f"{path}: actors {seen[role]} and {actor_id} are both "
                f"{role!r}: an agent's object id is its role's, which has to be "
                "one actor's"
            )
        seen[role] = actor_id
        if unknown[index]:
            lost.append((role, actor_id))
            continue
        roles[role] = (int(index), actor_id)
    return roles, unnamed, lost


def _agents_at(
    log: _Log,
    frame: int,
    include_ego: bool,
    path: Path,
    required: Container[str] = (),
) -> list[tuple[int, str]]:
    """The (actor id, canonical role) of every road user on the scene at
    *frame*, in the order the log has them: the ones WOSAC would simulate.

    One without a role name has no id that holds across runs, and is left
    out with a warning; two of one role are refused.  One whose pose or box
    is unknown there (null in the log) has no current state to simulate
    from: it is left out with a warning, but the ego and a role in
    *required* (one given an object id) are refused.
    """
    roles, unnamed, lost = _roles_at(log, log.states(frame), frame, include_ego, path)
    for role, actor_id in lost:
        if is_ego(log.actors[actor_id].role) or role in required:
            raise ValueError(
                f"{path}: the pose or box of {role!r} (actor {actor_id}) at the "
                f"current row (frame {frame}) is unknown (null in the log): it "
                "has no state to simulate from"
            )
    if lost:
        logger.warning(
            "%s: leaving out %s, whose pose or box at the current row (frame %d) "
            "is unknown (null in the log)",
            path,
            ", ".join(f"{role!r} (actor {actor_id})" for role, actor_id in lost),
            frame,
        )
    if unnamed:
        logger.warning(
            "%s: leaving out actors %s, which have no role name to give them "
            "an object id that holds across runs",
            path,
            ", ".join(str(i) for i in unnamed),
        )
    return [(actor_id, role) for role, (_, actor_id) in roles.items()]


def trajectory_log_to_rollout(
    log_path: Path | str,
    *,
    scenario_id: Optional[str] = None,
    current_index: int = CURRENT_INDEX,
    steps: Optional[int] = FUTURE_STEPS,
    pad: bool = False,
    include_ego: bool = True,
    map_frame: bool = False,
    with_boxes: bool = False,
    object_ids: Optional[Mapping[str, int]] = None,
) -> WosacRollout:
    """Read the trajectory log at *log_path* as one WOSAC rollout.

    Args:
        log_path: A run's ``{stem}.trajectory.jsonl``.
        scenario_id: The ``ScenarioRollouts.scenario_id``: what its runs have
            in common, a non-empty string.  Default: :func:`scenario_id_of`
            the log's stem.
        current_index: The current row, counted at 10 Hz from the log's first
            tick (WOSAC's ``current_time_index``, 10).
        steps: The rows after the current one in the rollout (WOSAC's 80);
            ``None`` takes every one up to the log's end.
        pad: Hold every agent's last pose on the rows after the end of the
            log (marked invalid), rather than refuse a log too short for
            *steps*.
        include_ego: Whether the ego is one of the agents.
        map_frame: Write positions in Autoware's ``map`` frame, the Lanelet2
            map's, offsets and all; by default in its axes at CARLA's world
            origin, where single precision keeps millimetres.
        with_boxes: Also write the optional ``width``, ``length``,
            ``height``, ``valid`` and ``object_type`` (what WOSAC's scenario
            generation challenge reads; the sim agents challenge ignores
            them).
        object_ids: The ``object_id`` of a role name, overriding
            :func:`object_id_of`'s: a scenario replaying a Waymo scenario
            gives its entities the tracks' ids.

    Raises:
        ValueError: If the log cannot be read, is too short for *steps* (and
            not *pad*) or has nothing on the current row, two agents share a
            role or an object id, two *object_ids* keys are one role, or an
            option is out of range (an empty *scenario_id*).
    """
    path = Path(log_path)
    if scenario_id is not None and (
        not isinstance(scenario_id, str) or not scenario_id
    ):
        # An empty id is stored as none, which pack() refuses later.
        raise ValueError(
            f"scenario_id must be a non-empty string or None, not {scenario_id!r}"
        )
    current_index = checked_count(current_index, "current_index", 0, _INT32_MAX)
    if steps is not None:
        steps = checked_count(steps, "steps", 1, _INT32_MAX)
    given_ids = _checked_object_ids(object_ids or {})
    log = _read_log(path, step_s=STEP_S)
    stride = log.step_frames
    stem = scene_stem(path.name)

    current_frame = log.first_frame + current_index * stride
    available = (log.last_frame - current_frame) // stride
    if current_frame not in log.rows:
        raise ValueError(
            f"{path} has no tick at row {current_index} (frame {current_frame}, "
            f"{current_index * STEP_S:g} s after its first): it is "
            + ("too short" if available < 0 else "a tick without road users")
        )
    if steps is None:
        steps = available
        if steps < 1:
            raise ValueError(f"{path} ends at row {current_index}: no rows after it")
    elif available < steps and not pad:
        raise ValueError(
            f"{path} has {available} rows after row {current_index}, not the "
            f"{steps} asked for: ask for fewer steps, or pad the rest"
        )
    padded = max(steps - available, 0)

    roles = _agents_at(log, current_frame, include_ego, path, given_ids)
    if not roles:
        raise ValueError(f"{path} has no road user on the scene at row {current_index}")
    ids = [given_ids.get(role, object_id_of(role)) for _, role in roles]
    seen: dict[int, str] = {}
    for object_id, (_, role) in zip(ids, roles):
        if object_id in seen:
            raise ValueError(
                f"{path}: {seen[object_id]!r} and {role!r} have the same object "
                f"id, {object_id}: give one another"
            )
        seen[object_id] = role

    frame_of = _MapFrame.of(log.map) if map_frame else _MapFrame(np.zeros(3))
    actor_ids = [actor_id for actor_id, _ in roles]
    actors = [log.actors[i] for i in actor_ids]
    agent_roles = {role for _, role in roles}

    # Row 0 is the current one, which every agent is on; the rest hold the
    # last pose where an agent is not.  An agent is its role on every row,
    # whichever actor has it there: a walker CARLA's crowd took for run over
    # is replaced by a new actor of its role (#2643).
    count = len(actors)
    positions = np.zeros((steps + 1, count, 3))
    headings = np.zeros((steps + 1, count))
    valid = np.zeros((steps + 1, count), dtype=bool)
    for row in range(steps + 1):
        frame = current_frame + row * stride
        if row > 0:
            positions[row] = positions[row - 1]
            headings[row] = headings[row - 1]
        states = log.states(frame)
        # An agent whose pose or box is unknown on the row is not on it.
        on_row, _, _ = _roles_at(log, states, frame, include_ego, path, agent_roles)
        found = [on_row.get(role) for _, role in roles]
        here = np.array([f is not None for f in found], dtype=bool)
        if not here.any():
            continue
        picked = [f for f in found if f is not None]
        positions[row, here], headings[row, here], _ = box_poses(
            frame_of,
            states[[index for index, _ in picked]],
            [log.actors[actor_id] for _, actor_id in picked],
        )
        valid[row, here] = True

    scene = sim_agents_submission_pb2.JointScene()
    agents: list[WosacAgent] = []
    for n, actor in enumerate(actors):
        trajectory = scene.simulated_trajectories.add(object_id=ids[n])
        trajectory.center_x.extend(positions[1:, n, 0].tolist())
        trajectory.center_y.extend(positions[1:, n, 1].tolist())
        trajectory.center_z.extend(positions[1:, n, 2].tolist())
        trajectory.heading.extend(headings[1:, n].tolist())
        object_type = object_type_of(actor.type_id)
        if with_boxes:
            length, width, height = (2.0 * np.asarray(actor.extent)).tolist()
            trajectory.length.extend([length] * steps)
            trajectory.width.extend([width] * steps)
            trajectory.height.extend([height] * steps)
            trajectory.valid.extend(valid[1:, n].tolist())
            trajectory.object_type = cast("scenario_pb2.Track.ObjectType", object_type)
        agents.append(
            WosacAgent(
                object_id=ids[n],
                role=roles[n][1],
                actor_id=actor_ids[n],
                type_id=actor.type_id,
                valid_steps=int(valid[1:, n].sum()),
                current=(
                    float(positions[0, n, 0]),
                    float(positions[0, n, 1]),
                    float(positions[0, n, 2]),
                    float(headings[0, n]),
                ),
            )
        )
    run = log.run
    rollouts = sim_agents_submission_pb2.ScenarioRollouts(
        scenario_id=scenario_id_of(stem) if scenario_id is None else scenario_id,
        joint_scenes=[scene],
    )
    return WosacRollout(
        rollouts=rollouts,
        agents=tuple(agents),
        stem=stem,
        current_frame=current_frame,
        map_frame=map_frame,
        offset=(
            float(frame_of.offset[0]),
            float(frame_of.offset[1]),
            float(frame_of.offset[2]),
        ),
        current_index=current_index,
        steps=steps,
        padded_steps=padded,
        result=log.result,
        seed=None if run is None or run.get("seed") is None else int(run["seed"]),
        scenario_hash=None if run is None else run.get("scenario_hash"),
    )


def write_rollout(
    log_path: Path | str,
    output_dir: Optional[Path | str] = None,
    **options: Any,
) -> tuple[Path, Path]:
    """Convert *log_path* and write ``{stem}.wosac.pb`` (the serialised
    ``ScenarioRollouts``) and ``{stem}.wosac.json`` (its agents and grid,
    :meth:`WosacRollout.metadata`) beside it, or in *output_dir*.

    Each file is written in one rename (:func:`write_bytes_atomically`): a
    run killed while it writes leaves no truncated message, which would
    often still parse.  The rollout of an earlier export is removed first and
    the new one written last, after its ``.wosac.json``: a ``.wosac.pb`` on
    disk always has its own sidecar beside it, never none (which ``pack``
    lets through as a merged file) nor an earlier export's.

    *options* are :func:`trajectory_log_to_rollout`'s.

    Returns:
        The two paths.
    """
    path = Path(log_path)
    rollout = trajectory_log_to_rollout(path, **options)
    directory = path.parent if output_dir is None else Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    rollouts_path = directory / f"{rollout.stem}{WOSAC_SUFFIX}"
    agents_path = wosac_agents_path(rollouts_path)
    rollouts_path.unlink(missing_ok=True)
    write_bytes_atomically(
        agents_path,
        orjson.dumps(rollout.metadata(), option=orjson.OPT_INDENT_2) + b"\n",
    )
    write_bytes_atomically(
        rollouts_path, rollout.rollouts.SerializeToString(deterministic=True)
    )
    return rollouts_path, agents_path
