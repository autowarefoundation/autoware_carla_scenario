"""The checks of a WOSAC submission's rollouts that need no message (docs/wosac.md).

What :mod:`.pack` decides once it has read a run's ``{stem}.wosac.json`` or a
rollout's trajectories into plain values: the tolerances an initial state is
compared within, and the comparison (:func:`check_initial_state`); that the
runs of one scenario ran one concrete scenario, each with a seed of its own
(:class:`RunIdentities`); how many rollouts a scenario has
(:func:`check_rollout_count`), which agents every one of them simulates
(:func:`common_object_ids`) and how many rows each trajectory is
(:func:`trajectory_rows`, :func:`same_rows`); and the shards a submission is
written as (:func:`shard_name`, :func:`shard_bounds`).

Pure: it reads no file and builds no protobuf message; :mod:`.pack`
re-exports its names.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Set, Tuple

from ..value_text import shown

__all__ = [
    "HEADING_TOLERANCE_RAD",
    "POSITION_TOLERANCE_M",
    "SHARD_PREFIX",
    "RunIdentities",
    "check_initial_state",
    "check_rollout_count",
    "check_tolerance",
    "common_object_ids",
    "same_rows",
    "shard_bounds",
    "shard_name",
    "trajectory_rows",
]

#: The shards' names: ``submission.binproto-{index:05d}-of-{count:05d}``, as
#: WOSAC's submission tutorial writes them.
SHARD_PREFIX = "submission.binproto"

#: How far apart an agent may be, and how differently headed, on the current
#: row of two rollouts of one scenario (:func:`.pack.check_runs`): its history
#: is simulated too, and a stack that is not deterministic drifts a little.
POSITION_TOLERANCE_M = 0.5
HEADING_TOLERANCE_RAD = 0.1

#: The fields of a ``SimulatedTrajectory`` that hold a value per row: these
#: always, and the optional ones none or as many.
_REQUIRED = ("center_x", "center_y", "center_z", "heading")
_OPTIONAL = ("width", "length", "height", "valid")


def shard_name(index: int, count: int) -> str:
    """The file name of shard *index* (from 0) of *count*."""
    return f"{SHARD_PREFIX}-{index:05d}-of-{count:05d}"


def shard_bounds(index: int, count: int, shards: int) -> Tuple[int, int]:
    """The ``[start, stop)`` of the *count* scenarios that shard *index* (from
    0) of *shards* holds: a contiguous share, the shares differing by one
    scenario at most."""
    return index * count // shards, (index + 1) * count // shards


def check_tolerance(name: str, value: float) -> float:
    """*value*, the tolerance *name*, checked: a finite number >= 0.

    Raises:
        ValueError: naming *name*, for an infinity, a NaN, a negative value
            or an int too large for a float.
    """
    try:
        finite = math.isfinite(value)
    except OverflowError:  # an int too large for a float (#3279)
        finite = False
    if not finite or value < 0:
        raise ValueError(f"{name} must be a finite number >= 0, not {shown(value)}")
    return value


def check_initial_state(
    scenario_id: str,
    reference: Dict[int, List[float]],
    reference_source: str,
    poses: Dict[int, List[float]],
    source: str,
    position_tolerance_m: float,
    heading_tolerance_rad: float,
) -> None:
    """Check that every agent of *poses* (a run's current row, ``(x, y, z,
    heading)`` by object id, from *source*) starts where it does in
    *reference* (the first run's, from *reference_source*), within the
    tolerances.  An agent *reference* lacks is let through.

    Raises:
        ValueError: For the first agent that starts too far away or too
            differently headed, naming both runs.
    """
    for object_id, pose in poses.items():
        if object_id not in reference:
            continue
        start = reference[object_id]
        distance = math.dist(pose[:3], start[:3])
        # Each heading wrapped first: the difference of two headings near the
        # largest float overflows to an infinity, which remainder() refuses
        # (#2968).  pose[3] is wrapped before start[3] is read, as it always
        # was.  Wrapped here, not with kinematics.normalize_angle_rad: the
        # kinematics package imports the CARLA client, which pack must not.
        heading = math.remainder(pose[3], math.tau)
        turn = abs(
            math.remainder(heading - math.remainder(start[3], math.tau), math.tau)
        )
        if distance > position_tolerance_m or turn > heading_tolerance_rad:
            raise ValueError(
                f"scenario {scenario_id!r}: object {object_id} starts its "
                f"future {distance:.3f} m and {turn:.3f} rad away in "
                f"{source} from where it does in {reference_source} (at "
                f"most {position_tolerance_m:g} m and "
                f"{heading_tolerance_rad:g} rad), so they do not share an "
                "initial state: is something placed at random before the "
                "current row?"
            )


class RunIdentities:
    """What the runs of one scenario ran, checked a run at a time: one
    concrete scenario (one ``scenario_hash``), each run with a seed of its
    own.

    Attributes:
        scenario_id: The scenario the runs are rollouts of.
        unknown: The runs that said no hash or no seed, in the order added.
    """

    scenario_id: str
    unknown: List[str]
    _first_hash: Optional[Tuple[str, str]]
    _seeds: Dict[int, str]

    def __init__(self, scenario_id: str) -> None:
        self.scenario_id = scenario_id
        self.unknown = []
        self._first_hash = None
        self._seeds = {}

    def add_hash(self, digest: Optional[str], seed_given: bool, source: str) -> None:
        """Note the ``scenario_hash`` *digest* of the run from *source*
        (``None`` when it says none), and whether it says a seed.

        Raises:
            ValueError: If an earlier run ran another scenario.
        """
        if digest is None or not seed_given:
            self.unknown.append(source)
        if digest is not None:
            self._note_hash(digest, source)

    def _note_hash(self, digest: str, source: str) -> None:
        first = self._first_hash
        if first is None:
            self._first_hash = (digest, source)
        elif digest != first[0]:
            raise ValueError(
                f"scenario {self.scenario_id!r}: {first[1]} and {source} ran "
                f"different scenarios (scenario_hash {first[0][:12]}... "
                f"and {digest[:12]}...), which are not rollouts of one: "
                "give them different scenario ids"
            )

    def add_seed(self, seed: int, source: str) -> None:
        """Note the seed of the run from *source*.

        Raises:
            ValueError: If an earlier run ran that seed.
        """
        if seed in self._seeds:
            raise ValueError(
                f"scenario {self.scenario_id!r}: {self._seeds[seed]} and {source} "
                f"both ran seed {seed}, so they are one rollout run twice: give "
                "every rollout its own seed"
            )
        self._seeds[seed] = source


def check_rollout_count(
    scenario_id: str, num_rollouts: Optional[int], sources: List[str]
) -> None:
    """Check that the scenario has *num_rollouts* rollouts (any number when
    ``None``), one from each of *sources*.

    Raises:
        ValueError: Listing *sources*, if it has another number.
    """
    if num_rollouts is not None and len(sources) != num_rollouts:
        raise ValueError(
            f"scenario {scenario_id!r} has {len(sources)} rollouts, not "
            f"{num_rollouts}: " + ", ".join(sources)
        )


def common_object_ids(
    scenario_id: str,
    object_ids: List[List[int]],
    sources: List[str],
    common_agents: bool,
) -> Tuple[Set[int], List[int]]:
    """The agents every rollout of a scenario simulates, and those left out
    (sorted): *object_ids* holds each rollout's object ids, *sources* where
    it came from (at least one rollout).

    Raises:
        ValueError: If a rollout holds an object id twice, or the rollouts
            simulate different agents and not *common_agents*, or with
            *common_agents* when no agent is in every rollout.
    """
    id_sets: List[Set[int]] = []
    for ids, source in zip(object_ids, sources):
        counts: Dict[int, int] = {}
        for object_id in ids:
            counts[object_id] = counts.get(object_id, 0) + 1
        duplicated = sorted([i for i, n in counts.items() if n > 1])
        if duplicated:
            raise ValueError(f"{source}: object ids {duplicated} appear twice")
        id_sets.append(set(ids))
    common = set(id_sets[0])
    union = set(id_sets[0])
    for ids_set in id_sets[1:]:
        common &= ids_set
        union |= ids_set
    if common == union:
        return common, []
    if not common_agents:
        first = id_sets[0]
        other = 0
        for index, ids_set in enumerate(id_sets):
            if ids_set != first:
                other = index
                break
        raise ValueError(
            f"scenario {scenario_id!r}: {sources[0]} and {sources[other]} "
            f"do not simulate the same agents (only in the first: "
            f"{sorted(first - id_sets[other])}, only in the second: "
            f"{sorted(id_sets[other] - first)}); keep the agents common to "
            "every rollout, or give the scenarios different ids"
        )
    if not common:
        raise ValueError(f"scenario {scenario_id!r}: no agent is in every rollout")
    return common, sorted(union - common)


def trajectory_rows(object_id: int, lengths: Dict[str, int], where: str) -> int:
    """The rows of the trajectory of *object_id*, whose per-row fields hold
    *lengths* values (by field name): as many as ``center_x``, every
    required one, and an optional one that many or none.

    Raises:
        ValueError: naming *where* and the first field of another length.
    """
    rows = lengths["center_x"]
    for name in _REQUIRED + _OPTIONAL:
        count = lengths[name]
        if (name in _REQUIRED or count) and count != rows:
            raise ValueError(
                f"{where}: object {object_id} has {count} "
                f"{name} values and {rows} center_x values"
            )
    return rows


def same_rows(
    scenario_id: str, source: str, object_id: int, length: int, rows: Optional[int]
) -> int:
    """The rows every trajectory of a scenario is: *rows* (``None`` before the
    first trajectory), which the trajectory of *object_id* from *source*,
    *length* rows long, must be as long as.

    Raises:
        ValueError: If it is not.
    """
    if rows is None:
        return length
    if length != rows:
        raise ValueError(
            f"scenario {scenario_id!r}: {source} has object "
            f"{object_id} {length} rows long, where an "
            f"earlier one is {rows}: every trajectory of a scenario "
            "has to be as long"
        )
    return rows
