"""``scenario-wosac``: write trajectory logs as WOSAC rollouts, and pack
rollouts as a WOSAC submission (docs/wosac.md)."""

from __future__ import annotations

import argparse
import logging
import math
import sys
from pathlib import Path
from typing import Any, Optional

import orjson
import yaml

from ..authoring.persistence import load_yaml
from ..t4_scene.grid import stem_collision, trajectory_logs
from ..value_text import shown
from .convert import CURRENT_INDEX, FUTURE_STEPS, write_rollout
from .ids import _INT32_MAX, _checked_object_ids
from .pack import (
    HEADING_TOLERANCE_RAD,
    POSITION_TOLERANCE_M,
    build_submission,
    check_runs,
    merge_rollouts,
    read_rollouts,
    read_run,
    rollout_files,
    write_submission,
)


def _mapping(path: Path, what: str) -> dict[str, Any]:
    """The mapping in the YAML or JSON file at *path*."""
    try:
        # Only true/false are booleans: a role named `on` or `yes` stays one.
        data = load_yaml(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise ValueError(f"{what} {path}: {error}") from error
    if not isinstance(data, dict):
        raise ValueError(f"{what} {path} does not hold a mapping")
    return data


def _check_counts(
    parser: argparse.ArgumentParser, counts: tuple[tuple[str, Optional[int], int], ...]
) -> None:
    """Refuse each ``(flag, value, minimum)`` of *counts* whose value is
    below its minimum or past an int32 (``None``, not given, is let through),
    naming the flag: the functions behind them refuse it too, but naming
    their parameters, and ``export`` once per log (#2265, #3279)."""
    for flag, value, minimum in counts:
        if value is not None and not minimum <= value <= _INT32_MAX:
            parser.error(
                f"{flag} must be a whole number from {minimum} to {_INT32_MAX}, "
                f"not {shown(value)}"
            )


def _export(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    _check_counts(
        parser,
        (
            ("--current-index", args.current_index, 0),
            ("--steps", None if args.all_steps else args.steps, 1),
        ),
    )
    if args.scenario_id is not None and not args.scenario_id:
        # Stored as none, which pack would refuse later (#2265).
        parser.error("--scenario-id must not be empty")
    missing = next((path for path in args.paths if not path.exists()), None)
    if missing is not None:
        # A usage error, as a directory holding no log is (#2333).
        parser.error(f"{missing}: no such file or directory")
    logs = trajectory_logs(args.paths)
    if not logs:
        parser.error("no trajectory log found")
    if args.output_dir is not None:
        collision = stem_collision(logs, args.output_dir)
        if collision is not None:
            parser.error(collision)
    object_ids = None
    if args.object_ids is not None:
        try:
            object_ids = _mapping(args.object_ids, "--object-ids")
        except ValueError as error:
            parser.error(str(error))
        try:
            # write_rollout() checks them too, but once per log (#2553).
            _checked_object_ids(object_ids)
        except ValueError as error:
            parser.error(f"--object-ids {args.object_ids}: {error}")
    failed = False
    for log in logs:
        try:
            rollouts, agents = write_rollout(
                log,
                args.output_dir,
                scenario_id=args.scenario_id,
                current_index=args.current_index,
                steps=None if args.all_steps else args.steps,
                pad=args.pad,
                include_ego=not args.no_ego,
                map_frame=args.map_frame,
                with_boxes=args.with_boxes,
                object_ids=object_ids,
            )
        except Exception as error:  # noqa: BLE001 - one bad log does not stop the rest
            print(f"{log}: {error}", file=sys.stderr)  # noqa: T201
            failed = True
            continue
        print(f"{rollouts} (agents: {agents})")  # noqa: T201
    return 1 if failed else 0


def _pack(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    # check_runs() refuses them too, but naming its parameters: the user
    # typed the flags (#2208).
    for flag, value in (
        ("--position-tolerance", args.position_tolerance),
        ("--heading-tolerance", args.heading_tolerance),
    ):
        if not math.isfinite(value) or value < 0:
            parser.error(f"{flag} must be a finite number >= 0, not {value!r}")
    _check_counts(
        parser, (("--rollouts", args.rollouts, 1), ("--shards", args.shards, 1))
    )
    missing = next((path for path in args.paths if not path.exists()), None)
    if missing is not None:
        # A usage error, as in export (#2333), not a read failure (#2778).
        parser.error(f"{missing}: no such file or directory")
    files = rollout_files(args.paths)
    if not files:
        parser.error("no rollout (*.wosac.pb) found")
    try:
        metadata = (
            None if args.metadata is None else _mapping(args.metadata, "--metadata")
        )
        # A rollout without its .wosac.json is let through with a warning.
        check_runs(
            [(read_run(path), str(path)) for path in files],
            position_tolerance_m=args.position_tolerance,
            heading_tolerance_rad=args.heading_tolerance,
        )
        merged = merge_rollouts(
            ((read_rollouts(path), str(path)) for path in files),
            num_rollouts=args.rollouts,
            common_agents=args.common_agents,
        )
        submission = build_submission(merged, metadata)
        del merged  # The submission holds the rollouts now.
        paths = write_submission(
            submission, args.output_dir, shards=args.shards, tar=args.tar
        )
    except (ValueError, OSError) as error:
        print(f"scenario-wosac pack: {error}", file=sys.stderr)  # noqa: T201
        return 1
    summary = {
        scenario.scenario_id: len(scenario.joint_scenes)
        for scenario in submission.scenario_rollouts
    }
    print(orjson.dumps({"rollouts": summary}).decode())  # noqa: T201
    for path in paths:
        print(path)  # noqa: T201
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    """Ctrl-C prints one line, not a traceback, and exits 130 (#2333)."""
    try:
        return _main(argv)
    except KeyboardInterrupt:
        print("scenario-wosac: interrupted", file=sys.stderr)  # noqa: T201
        return 130


def _main(argv: Optional[list[str]]) -> int:
    parser = argparse.ArgumentParser(prog="scenario-wosac", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    export = commands.add_parser(
        "export",
        help="write each trajectory log as one rollout, {stem}.wosac.pb",
        description="Write each trajectory log as a ScenarioRollouts of one "
        "JointScene ({stem}.wosac.pb), and its agents ({stem}.wosac.json).",
    )
    export.add_argument(
        "paths",
        nargs="+",
        type=Path,
        help="trajectory logs ({stem}.trajectory.jsonl), or directories to find them under",
    )
    export.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        help="where to write (default: beside each log)",
    )
    export.add_argument(
        "--scenario-id",
        help="the rollouts' scenario_id (default: the log's stem without its "
        "run counter, CutInScenario-2 -> CutInScenario)",
    )
    export.add_argument(
        "--current-index",
        type=int,
        default=CURRENT_INDEX,
        help=f"the current row, at 10 Hz from the log's first tick (default {CURRENT_INDEX})",
    )
    steps = export.add_mutually_exclusive_group()
    steps.add_argument(
        "--steps",
        type=int,
        default=FUTURE_STEPS,
        help=f"the rows after the current one (default {FUTURE_STEPS}, 8 s)",
    )
    steps.add_argument(
        "--all-steps", action="store_true", help="every row up to the log's end"
    )
    export.add_argument(
        "--pad",
        action="store_true",
        help="hold the last poses past the log's end rather than refuse a short log",
    )
    export.add_argument("--no-ego", action="store_true", help="leave the ego out")
    export.add_argument(
        "--map-frame",
        action="store_true",
        help="positions in Autoware's map frame, MGRS offset and all "
        "(default: its axes at CARLA's origin)",
    )
    export.add_argument(
        "--with-boxes",
        action="store_true",
        help="also write width, length, height, valid and object_type",
    )
    export.add_argument(
        "--object-ids",
        type=Path,
        help="a YAML or JSON mapping of role names to object ids, over the "
        "ids derived from them",
    )

    pack = commands.add_parser(
        "pack",
        help="merge rollouts by scenario into a WOSAC submission",
        description="Merge rollouts (*.wosac.pb) by scenario_id and write them "
        "as SimAgentsChallengeSubmission shards.",
    )
    pack.add_argument(
        "paths",
        nargs="+",
        type=Path,
        help="rollouts ({stem}.wosac.pb), or directories to find them under",
    )
    pack.add_argument(
        "-o", "--output-dir", type=Path, required=True, help="where to write the shards"
    )
    pack.add_argument(
        "--rollouts",
        type=int,
        help="how many rollouts every scenario must have (WOSAC's 32; default: any)",
    )
    pack.add_argument(
        "--common-agents",
        action="store_true",
        help="keep only the agents every rollout of a scenario has, rather than refuse",
    )
    pack.add_argument(
        "--position-tolerance",
        type=float,
        default=POSITION_TOLERANCE_M,
        help="how far apart, in metres, an agent may start the future of two "
        f"rollouts of a scenario (default {POSITION_TOLERANCE_M:g})",
    )
    pack.add_argument(
        "--heading-tolerance",
        type=float,
        default=HEADING_TOLERANCE_RAD,
        help="how differently headed, in radians, an agent may start it "
        f"(default {HEADING_TOLERANCE_RAD:g})",
    )
    pack.add_argument(
        "--metadata",
        type=Path,
        help="a YAML or JSON mapping of the submission's fields (account_name, "
        "unique_method_name, authors, ...)",
    )
    pack.add_argument(
        "--shards",
        type=int,
        default=1,
        help="how many files to split it into (default 1)",
    )
    pack.add_argument(
        "--tar", action="store_true", help="also write submission.tar.gz of the shards"
    )

    args = parser.parse_args(argv)
    # Bash leaves ~ in --flag=~/x as it is (#3553).
    args.paths = [path.expanduser() for path in args.paths]
    for name in ("output_dir", "object_ids", "metadata"):
        if getattr(args, name, None) is not None:
            setattr(args, name, getattr(args, name).expanduser())
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.command == "export":
        return _export(args, export)
    return _pack(args, pack)


if __name__ == "__main__":
    sys.exit(main())
