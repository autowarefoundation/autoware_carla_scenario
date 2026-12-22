"""``scenario-t4scene``: write trajectory logs as T4Scenes (docs/t4_scene.md)."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional

from ..constants import FIXED_DELTA_SECONDS, tick_multiple
from .convert import LOG_SUFFIX, checked_rear_axle_offset, write_t4_scene
from .grid import checked_max_distance, sensor_rows, stem_collision, trajectory_logs


def main(argv: Optional[list[str]] = None) -> int:
    """Ctrl-C prints one line, not a traceback, and exits 130 (#2333)."""
    try:
        return _main(argv)
    except KeyboardInterrupt:
        print("scenario-t4scene: interrupted", file=sys.stderr)  # noqa: T201
        return 130


def _main(argv: Optional[list[str]]) -> int:
    parser = argparse.ArgumentParser(prog="scenario-t4scene", description=__doc__)
    parser.add_argument(
        "paths",
        nargs="+",
        type=Path,
        help=f"trajectory logs ({{stem}}{LOG_SUFFIX}), or directories to find them under",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        help="where to write the scenes (default: beside each log)",
    )
    parser.add_argument(
        "--step",
        type=float,
        default=0.1,
        help=f"the scene's time step in seconds, a multiple of the {FIXED_DELTA_SECONDS} s tick "
        "(default 0.1)",
    )
    parser.add_argument(
        "--current-index",
        type=int,
        default=0,
        help="the scene's anchor row; negative counts from the end (default 0)",
    )
    parser.add_argument(
        "--max-distance",
        type=float,
        default=100.0,
        help="annotate the road users within this many metres of the ego (default 100)",
    )
    parser.add_argument(
        "--all-objects",
        action="store_true",
        help="annotate every road user, however far",
    )
    parser.add_argument(
        "--rear-axle-offset",
        type=float,
        help=(
            "the ego's rear axle from its origin, metres along x (default: the"
            " log's rear_axle record, else a quarter of its box length back,"
            " -0.5 * extent.x); negative is behind, any finite value"
        ),
    )
    parser.add_argument(
        "--no-map", action="store_true", help="write the scene without a map"
    )
    parser.add_argument(
        "--no-route",
        action="store_true",
        help=(
            "leave out the route (with a map, the route the log recorded, else the "
            "lanelets the ego drove along)"
        ),
    )
    parser.add_argument(
        "--lanelet2",
        type=Path,
        help="the Lanelet2 map, when it has moved since the run",
    )
    parser.add_argument(
        "--xodr", type=Path, help="the OpenDRIVE file, when it has moved since the run"
    )
    parser.add_argument(
        "--lidar",
        action="store_true",
        help="write the LiDAR sweeps, from the run's T4 dataset beside the log",
    )
    parser.add_argument(
        "--cameras",
        action="store_true",
        help=(
            "write the camera images, uncompressed, from the run's T4 dataset "
            "beside the log"
        ),
    )
    parser.add_argument(
        "--sensor-step",
        type=float,
        help=(
            "the time between two rows with sensor data in seconds, a multiple "
            "of --step (default: every row)"
        ),
    )
    args = parser.parse_args(argv)
    # Bash leaves ~ in --flag=~/x as it is (#3553).
    args.paths = [path.expanduser() for path in args.paths]
    for name in ("output_dir", "lanelet2", "xodr"):
        if getattr(args, name) is not None:
            setattr(args, name, getattr(args, name).expanduser())
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    try:
        tick_multiple(args.step, "--step")
        sensor_rows(args.sensor_step, args.step, "--sensor-step")
        if not args.all_objects:
            # --all-objects takes every road user, so --max-distance is unread
            # and not checked (#2165).
            checked_max_distance(args.max_distance, "--max-distance", "--all-objects")
        if args.rear_axle_offset is not None:
            checked_rear_axle_offset(args.rear_axle_offset, "--rear-axle-offset")
    except ValueError as error:
        parser.error(str(error))
    if not args.no_map:
        # --no-map reads neither map file, so neither is checked.
        for option, given in (("--lanelet2", args.lanelet2), ("--xodr", args.xodr)):
            if given is not None and not given.is_file():
                # A usage error up front, not one failure per log.
                parser.error(f"{option} {given}: not a file")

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
    failed = False
    for log in logs:
        try:
            scene, resource = write_t4_scene(
                log,
                args.output_dir,
                step_s=args.step,
                current_index=args.current_index,
                max_distance_m=None if args.all_objects else args.max_distance,
                rear_axle_offset_m=args.rear_axle_offset,
                with_map=not args.no_map,
                lanelet2_path=args.lanelet2,
                xodr_path=args.xodr,
                with_route=not args.no_route,
                lidar=args.lidar,
                cameras=args.cameras,
                sensor_step_s=args.sensor_step,
            )
        except Exception as error:  # noqa: BLE001 - one bad log does not stop the rest
            print(f"{log}: {error}", file=sys.stderr)  # noqa: T201
            failed = True
            continue
        print(scene if resource is None else f"{scene} (map: {resource})")  # noqa: T201
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
