"""The pure pieces of a T4Scene's time grid: the step in ticks, the scene's
stem, who the ego is, who is on the scene, the ego's turn indicator and how
far from it a road user is still one of the scene's objects.

t4_scene.convert (the offline converter), t4_scene.live (the scenes written
as a run goes) and the ``scenario-t4scene`` command share these, so they
agree on what a step, a stem and a row mean.  The command finds the logs it
converts here too, and the two of one stem it refuses to write into one
directory (:func:`trajectory_logs`, :func:`stem_collision`); the command
itself parses its arguments with argparse.  Nothing here reads a log or builds
a message.
"""

from __future__ import annotations

import logging
import math
import os
import stat
from pathlib import Path
from typing import Optional

from ..constants import EGO_ROLES, FIXED_DELTA_SECONDS, tick_multiple
from ..rerun import TRAJECTORY_SUFFIX
from ..run_outputs import trajectory_stem

__all__ = [
    "checked_max_distance",
    "checked_step",
    "files_under",
    "indicator_at",
    "is_ego",
    "on_scene",
    "scene_stem",
    "sensor_rows",
    "stem_collision",
    "step_frames",
    "trajectory_logs",
]

logger = logging.getLogger(__name__)


def step_frames(step_s: float, tick_s: float = FIXED_DELTA_SECONDS) -> int:
    """The ticks in one step of *step_s* seconds.

    Raises:
        ValueError: If *step_s* is a bool or not a number
            (:func:`checked_step`), or not a positive multiple of the tick.
    """
    return tick_multiple(checked_step(step_s, tick_s=tick_s), "step_s", tick_s)


def checked_step(
    step_s: float, key: str = "step_s", tick_s: Optional[float] = FIXED_DELTA_SECONDS
) -> float:
    """Validate a positive interval and, when known, its alignment to the tick.

    A bool is refused: Hydra reads ``step_s=true`` as one, and ``float()``
    would take it for 1 s, a valid step, so every scene would be written at
    1 s (#1502).  A string is refused too, rather than parsed, and anything
    else ``float()`` cannot read (``None``, a list) with an error naming *key*.

    Args:
        step_s: The step, seconds.
        key: The setting's name, which the error names (``t4scene.step_s``).
        tick_s: Pass ``None`` before reading a log's recorded clock. The caller
            then checks alignment with that clock before sampling any frames.

    Raises:
        ValueError: If *step_s* is a bool or not a number, or not a positive
            multiple of the tick.
    """
    error = ValueError(f"{key} must be a number of seconds, not {step_s!r}")
    if isinstance(step_s, bool) or isinstance(step_s, str):
        raise error
    try:
        value = float(step_s)
    except (TypeError, OverflowError):
        raise error
    if tick_s is not None:
        tick_multiple(value, key, tick_s)
    elif not math.isfinite(value) or value <= 0:
        raise ValueError(f"{key} must be positive and finite, got {value!r}")
    return value


def sensor_rows(
    sensor_step_s: Optional[float], step_s: float, key: str = "sensor_step_s"
) -> int:
    """The rows of *step_s* seconds in one *sensor_step_s*, the time between
    two rows with sensor data; ``None`` is every row, 1.

    Raises:
        ValueError: If *sensor_step_s* is not a number (:func:`checked_step`)
            or not a positive multiple of *step_s*, naming *key*.
    """
    if sensor_step_s is None:
        return 1
    # Against the step alone: a log's own tick, which the step is a multiple
    # of, need not be the default one.
    value = checked_step(sensor_step_s, key, tick_s=None)
    try:
        return tick_multiple(value, key, step_s)
    except ValueError:
        raise ValueError(
            f"{key}={sensor_step_s} is not a multiple of the scene's {step_s} s step"
        ) from None


def checked_max_distance(
    max_distance_m: Optional[float],
    key: str = "max_distance_m",
    unlimited: str = "None",
) -> Optional[float]:
    """*max_distance_m* as a float, which must be positive and finite;
    ``None`` (every road user, however far) stays ``None``.

    0, a negative distance or NaN would keep no road user and infinity is
    what ``None`` says, so each is refused before a scene is written rather
    than leaving it silently empty.  A bool is refused too: ``true`` is not
    a distance, though ``float()`` would read it as 1 m, and so is a string
    or anything else that is not a number, with an error naming *key*.

    Args:
        max_distance_m: The distance, metres.
        key: The setting's name, which the error names (``t4scene.max_distance_m``).
        unlimited: What the error says takes every road user instead
            (``null``, ``--all-objects``).

    Raises:
        ValueError: If *max_distance_m* is a bool, not a number, or not
            positive and finite.
    """
    if max_distance_m is None:
        return None
    error = ValueError(
        f"{key} must be positive and finite ({unlimited} for no limit), "
        f"not {max_distance_m!r}"
    )
    if isinstance(max_distance_m, bool) or isinstance(max_distance_m, str):
        raise error
    try:
        value: float = float(max_distance_m)
    except (TypeError, OverflowError):
        raise error
    if not (math.isfinite(value) and value > 0.0):
        raise error
    return value


def scene_stem(name: str) -> str:
    """The run's stem of a trajectory log's file *name*: the name without
    ``.trajectory.jsonl``, or without its last suffix for any other name:
    run_outputs's rule (:func:`.run_outputs.trajectory_stem`,
    #2298), which names the run's other outputs too."""
    return trajectory_stem(Path(name))


def files_under(paths: list[Path], suffix: str) -> list[Path]:
    """The files *paths* name: a file itself, or every ``*{suffix}`` regular
    file under a directory (sorted).

    Each file once, where it is first named: a file named twice -- itself
    and under a directory given too, or by two spellings of one path -- was
    converted twice, and with ``-o`` refused as two logs of one stem (#2283).

    Under a directory, an entry of the name that is no regular file -- a
    FIFO, a socket, a device, a directory, a dangling link -- is left out
    with a warning naming it: a FIFO there blocked its reader forever
    (#3604).  A link to a regular file is a file, followed as before.  A
    path named itself is kept whatever it is, for its reader to refuse
    naming it (:func:`~autoware_carla_scenario.regular_file.open_regular`).
    """
    found: list[Path] = []
    seen: set[Path] = set()
    for path in paths:
        named = (
            [file for file in sorted(path.rglob(f"*{suffix}")) if _regular(file)]
            if path.is_dir()
            else [path]
        )
        for file in named:
            resolved = file.resolve()
            if resolved not in seen:
                seen.add(resolved)
                found.append(file)
    return found


def _regular(path: Path) -> bool:
    """Whether *path* is a regular file (a link followed), warning naming it
    when it is not: :func:`files_under` leaves it out."""
    try:
        regular = stat.S_ISREG(os.stat(path).st_mode)
    except (OSError, ValueError):
        regular = False
    if not regular:
        logger.warning("%s: skipped, not a regular file", path)
    return regular


def trajectory_logs(paths: list[Path]) -> list[Path]:
    """The trajectory logs *paths* name: a log itself, or every log under a
    directory (``*.trajectory.jsonl``, sorted)."""
    return files_under(paths, TRAJECTORY_SUFFIX)


def stem_collision(logs: list[Path], output_dir: Path) -> Optional[str]:
    """Why *logs* cannot all be written into *output_dir*, or ``None``: the
    first two of them of one stem (:func:`scene_stem`), whose scenes would
    overwrite each other there.  ``scenario-t4scene -o`` refuses them."""
    stems: dict[str, Path] = {}
    for log in logs:
        stem = scene_stem(log.name)
        if stem in stems:
            return (
                f"{stems[stem]} and {log} would both be written to "
                f"{output_dir / stem}.*; convert them without -o"
            )
        stems[stem] = log
    return None


def is_ego(role: str) -> bool:
    """Whether an actor of *role* is the ego (any case)."""
    return role.lower() in EGO_ROLES


def on_scene(spawned: Optional[int], despawned: Optional[int], frame: int) -> bool:
    """Whether a road user is on the scene at *frame*: not parked out of
    sight before its ``SpawnAction``'s frame *spawned*, nor gone after its
    ``DespawnAction``'s, *despawned*; ``None``: it has no such action.

    Both frames are the tick logged last when the action ran, and each can
    hold a valid row (#2352): a pre-tick spawn (the default) moves the actor
    before the world is stepped to *spawned*, so that tick shows it on its
    place; a post-tick despawn, or the run's of a walker lying fallen,
    destroys it after *despawned* was logged with it still there.  The other
    phase's row is no box all the same: a post-tick spawn's tick shows the
    actor still parked under the map, which the caller leaves out by its
    height, and a pre-tick despawn's has no row of it at all.
    """
    if spawned is not None:
        first: int = spawned
        if frame < first:
            return False
    if despawned is not None:
        last: int = despawned
        if frame > last:
            return False
    return True


def indicator_at(frames: list[int], states: list[str], frame: int) -> Optional[str]:
    """The turn indicator's state at *frame*: the state of the last change
    at or before it, the changes being on *frames* (in order) with
    *states*; ``None`` before the first."""
    low = 0
    high = len(frames)
    while low < high:
        middle = (low + high) // 2
        if frame < frames[middle]:
            high = middle
        else:
            low = middle + 1
    if low == 0:
        return None
    return states[low - 1]
