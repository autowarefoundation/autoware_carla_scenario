"""``scenario-video``: a bird's-eye video (MP4) of a run, from its trajectory log.

Drawn after the run from ``{stem}.trajectory.jsonl`` alone, over the Lanelet2
map the log names: the ego with its route and plan, the other traffic and the
traffic lights, north up and centred on the ego, in the scenario's own time,
and the verdict at the end (docs/usage.md, "As a video")::

    scenario-video outputs/2026-11-13/

It needs the ``ffmpeg`` command, and neither CARLA nor a GPU. A run itself
draws nothing: :mod:`~autoware_carla_scenario.rerun` makes the recording to
look into a run with, this a file to watch or attach.
"""

from __future__ import annotations

import argparse
import functools
import logging
import math
import multiprocessing
import os
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence

import orjson
from PIL import Image, ImageDraw, ImageFont

from .regular_file import open_regular
from .run_results.comparison import record_verdict
from .run_outputs import TRAJECTORY_SUFFIX, VIDEO_SUFFIX, trajectory_stem
from .t4_scene.grid import is_ego, stem_collision, trajectory_logs
from .utils.clearance import HIDDEN_BELOW_M

__all__ = ["main", "video_path", "write_video"]

logger = logging.getLogger(__name__)

#: The last picture, with the verdict, stays this long.
HOLD_S = 2.0
#: Shapes are drawn this many times larger, then reduced: Pillow does not antialias.
SUPERSAMPLE = 2

Point = tuple[float, float]
Color = tuple[int, int, int]

BACKGROUND: Color = (24, 26, 30)
ROAD: Color = (58, 62, 70)
CROSSWALK: Color = (84, 88, 98)
BOUNDARY: Color = (128, 134, 144)
STOP_LINE: Color = (240, 240, 240)
TEXT: Color = (235, 235, 235)
EGO: Color = (64, 196, 255)
VEHICLE: Color = (255, 167, 64)
WALKER: Color = (255, 120, 200)
PROP: Color = (170, 140, 110)
ROUTE: Color = (52, 84, 104)
PLAN: Color = (96, 230, 130)
COLLISION: Color = (255, 64, 64)
LIGHTS: dict[str, Color] = {
    "Red": (255, 64, 64),
    "Yellow": (255, 210, 64),
    "Green": (64, 220, 96),
}
LEGEND = (("ego", EGO), ("vehicle", VEHICLE), ("pedestrian", WALKER), ("plan", PLAN))


def video_path(log: Path) -> Path:
    """The video of *log*: ``X.mp4`` beside ``X.trajectory.jsonl``."""
    return log.with_name(trajectory_stem(log) + VIDEO_SUFFIX)


def read_records(log: Path) -> Iterator[dict[str, Any]]:
    """The log's records. A killed run may have cut its last line off: that
    one is left out, and one that is not JSON anywhere else is refused."""
    cut: Optional[str] = None
    with open_regular(log) as stream:
        for number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            if cut is not None:
                raise ValueError(cut)
            try:
                record = orjson.loads(line)
            except orjson.JSONDecodeError as error:
                cut = f"{log}:{number}: not a JSON line ({error})"
                continue
            yield record
    if cut is not None:
        logger.warning("%s: a tick cut off when the run was killed, left out", cut)


# -- the map -------------------------------------------------------------------------------


@dataclass
class Shape:
    """A polygon (``fill``) or a line of the map, in the CARLA world's x and y."""

    points: list[Point]
    color: Color
    fill: bool = False
    width_m: float = 0.15
    #: min x, min y, max x, max y
    box: tuple[float, float, float, float] = field(init=False)

    def __post_init__(self) -> None:
        xs, ys = zip(*self.points)
        self.box = (min(xs), min(ys), max(xs), max(ys))


@functools.lru_cache(maxsize=2)  # the cases of a batch share their map
def read_lanelet2(path: str, offset: Point) -> list[Shape]:
    """The lanelets, their boundaries and the stop lines of a Lanelet2 map.

    *offset* is the log's ``mgrs_offset``. The world is the map's ``local_x`` / ``local_y`` less
    the offset, with y mirrored; a node without them is left out.
    """
    nodes: dict[str, Point] = {}
    ways: dict[str, list[Point]] = {}
    stop_lines: list[Shape] = []
    lanelets: list[tuple[list[Point], list[Point], str]] = []
    root = None
    for event, element in ET.iterparse(path, events=("start", "end")):
        if root is None:
            root = element
        if event == "start" or element.tag not in ("node", "way", "relation"):
            continue
        tags = {tag.get("k"): tag.get("v") for tag in element.iter("tag")}
        if element.tag == "node":
            if "local_x" in tags and "local_y" in tags:
                x, y = float(tags["local_x"] or "nan"), float(tags["local_y"] or "nan")
                nodes[element.get("id", "")] = (x - offset[0], offset[1] - y)
        elif element.tag == "way":
            refs = (nd.get("ref", "") for nd in element.iter("nd"))
            points = [nodes[ref] for ref in refs if ref in nodes]
            ways[element.get("id", "")] = points
            if tags.get("type") == "stop_line" and len(points) > 1:
                stop_lines.append(Shape(points, STOP_LINE, width_m=0.4))
        elif tags.get("type") == "lanelet":
            bounds: dict[str, list[Point]] = {"left": [], "right": []}
            for member in element.iter("member"):
                role = member.get("role", "")
                if role in bounds:
                    bounds[role] = _join(
                        bounds[role], ways.get(member.get("ref", ""), [])
                    )
            if len(bounds["left"]) > 1 and len(bounds["right"]) > 1:
                lanelets.append(
                    (bounds["left"], bounds["right"], tags.get("subtype") or "")
                )
        root.clear()  # an Autoware map can be 100 MB
    areas, lines = [], []
    # Crosswalks over the roads they cross.
    for left, right, subtype in sorted(
        lanelets, key=lambda lanelet: lanelet[2] == "crosswalk"
    ):
        color = CROSSWALK if subtype == "crosswalk" else ROAD
        areas.append(Shape(_join(left, right), color, fill=True))
        lines += [Shape(left, BOUNDARY), Shape(right, BOUNDARY)]
    return areas + lines + stop_lines


def _join(line: list[Point], more: list[Point]) -> list[Point]:
    """*line* and then *more*, each the way round that leaves the shortest gap between them."""
    if not line or not more:
        return line or more
    options = [(a, b) for a in (line, line[::-1]) for b in (more, more[::-1])]
    a, b = min(options, key=lambda option: math.dist(option[0][-1], option[1][0]))
    return a + b


# -- the picture ---------------------------------------------------------------------------


@dataclass
class Scene:
    """What the log has said up to a tick."""

    title: str
    shapes: list[Shape] = field(default_factory=list)
    t: float = 0.0
    #: ``actor`` and ``prop`` records, by id.
    bodies: dict[int, dict[str, Any]] = field(default_factory=dict)
    props: dict[int, dict[str, Any]] = field(default_factory=dict)
    #: The tick's actor rows: id, x, y, z, roll, pitch, yaw, vx, vy, vz.
    actors: list[list[Any]] = field(default_factory=list)
    light_stops: dict[str, list[list[Any]]] = field(default_factory=dict)
    light_states: dict[str, str] = field(default_factory=dict)
    route: list[Point] = field(default_factory=list)
    plan: list[Point] = field(default_factory=list)
    collided: set[int] = field(default_factory=set)
    result: Optional[dict[str, Any]] = None
    ended: bool = False
    #: The view's centre: the ego, where it was last seen.
    center: Point = (0.0, 0.0)

    def update(self, record: dict[str, Any]) -> None:
        kind = record["type"]
        if kind == "tick":
            self.t = record["t"]
            # An entity not spawned yet, or taken out, is parked under the map.
            self.actors = [
                row
                for row in record["actors"]
                if None not in (row[1], row[2], row[3], row[6])
                and row[3] >= HIDDEN_BELOW_M
            ]
            self.light_states.update(record.get("lights") or {})
            followed = self.ego() or (self.actors[0] if self.actors else None)
            if followed is not None:
                self.center = (followed[1], followed[2])
        elif kind == "actor":
            self.bodies[record["id"]] = record
        elif kind == "prop":
            self.props[record["id"]] = record
        elif kind == "prop_gone":
            self.props.pop(record["id"], None)
        elif kind == "traffic_light":
            self.light_stops[str(record["id"])] = record["stops"]
        elif kind == "route":
            self.route = _finite(record["points"])
        elif kind == "markers" and not record.get("polylines"):
            # The recorder writes a plan right after its markers, on the same
            # tick.  Empty markers that no plan follows say the ego has none
            # any more (an entity that stopped tracking one), as the Rerun
            # converter reads them; markers that draw something but carry no
            # plan clear only the drawing, and a log whose plans come without
            # markers keeps each until the next.
            self.plan = []
        elif kind == "plan":
            self.plan = _finite([point[1:3] for point in record["points"]])
        elif kind == "collision":
            self.collided.update(i for i in record["ids"] if i is not None)
        elif kind == "result":
            self.result = record
        elif kind == "map" and record.get("lanelet2"):
            path = record["lanelet2"]["path"]
            offset = record.get("mgrs_offset") or (0.0, 0.0)
            try:
                self.shapes = read_lanelet2(path, (offset[0], offset[1]))
            except (OSError, ET.ParseError) as error:
                logger.warning("drawn without the map: %s", error)
            else:
                if not self.shapes:
                    logger.warning(
                        "drawn without the map: %s has no lanelet with "
                        "local_x/local_y",
                        path,
                    )

    def is_ego(self, actor: int) -> bool:
        return is_ego(self.bodies.get(actor, {}).get("role") or "")

    def ego(self) -> Optional[list[Any]]:
        return next((row for row in self.actors if self.is_ego(row[0])), None)


def _finite(points: Sequence[Sequence[Any]]) -> list[Point]:
    return [(p[0], p[1]) for p in points if p[0] is not None and p[1] is not None]


def _box(x: float, y: float, yaw_deg: float, body: dict[str, Any]) -> list[Point]:
    """The body's bounding box from above, front left corner first, and the middle of its front."""
    ex, ey = ((v or 0.5) for v in (body.get("extent") or (0.5, 0.5))[:2])
    cx, cy = ((v or 0.0) for v in (body.get("center") or (0.0, 0.0))[:2])
    cos, sin = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    corners = [(ex, -ey), (ex, ey), (-ex, ey), (-ex, -ey), (ex, 0.0)]
    return [
        (x + (cx + dx) * cos - (cy + dy) * sin, y + (cx + dx) * sin + (cy + dy) * cos)
        for dx, dy in corners
    ]


def _font(size: int) -> Any:
    for name in ("DejaVuSans.ttf", "LiberationSans-Regular.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    try:
        return ImageFont.load_default(size)
    except TypeError:  # before Pillow 10.1: one small bitmap font
        return ImageFont.load_default()


class Renderer:
    """Draws a :class:`Scene`: CARLA's x to the right and y down, which is north up."""

    def __init__(self, size: tuple[int, int], width_m: float) -> None:
        self.size = size
        self.scale = size[0] * SUPERSAMPLE / width_m
        self.half_m = (width_m / 2, width_m / 2 * size[1] / size[0])
        self.font = _font(size[1] // 36)
        self.large = _font(size[1] // 24)

    def draw(self, scene: Scene) -> Image.Image:
        width, height = self.size
        image = Image.new(
            "RGB", (width * SUPERSAMPLE, height * SUPERSAMPLE), BACKGROUND
        )
        draw = ImageDraw.Draw(image)
        left, top = scene.center[0] - self.half_m[0], scene.center[1] - self.half_m[1]
        right, bottom = (
            scene.center[0] + self.half_m[0],
            scene.center[1] + self.half_m[1],
        )
        scale = self.scale

        def pixels(points: Sequence[Point]) -> list[Point]:
            return [((x - left) * scale, (y - top) * scale) for x, y in points]

        def line(points: Sequence[Point], color: Color, width_m: float) -> None:
            if len(points) > 1:
                # Only a wide line shows gaps at its corners, and rounding them is slow.
                joint = "curve" if width_m > 0.2 else None
                draw.line(
                    pixels(points), color, max(round(width_m * scale), 1), joint=joint
                )

        def body(
            corners: list[Point], color: Color, outline: Optional[Color] = None
        ) -> None:
            draw.polygon(pixels(corners[:4]), fill=color)
            line(
                [corners[3], corners[4], corners[2]], BACKGROUND, 0.2
            )  # points forwards
            if outline:
                line([*corners[:4], corners[0]], outline, 0.4)

        seen = [
            shape
            for shape in scene.shapes
            if shape.box[0] < right
            and shape.box[2] > left
            and shape.box[1] < bottom
            and shape.box[3] > top
        ]
        for shape in seen:
            if shape.fill:
                draw.polygon(pixels(shape.points), fill=shape.color)
        line(scene.route, ROUTE, 1.6)
        for shape in seen:
            if not shape.fill:
                line(shape.points, shape.color, shape.width_m)
        for light, stops in scene.light_stops.items():
            color = LIGHTS.get(scene.light_states.get(light, ""))
            for x, y in _finite(stops) if color else ():
                (px, py), radius = pixels([(x, y)])[0], 0.7 * scale
                draw.ellipse(
                    (px - radius, py - radius, px + radius, py + radius), fill=color
                )
        for prop in scene.props.values():
            x, y, *_, yaw = prop["pose"]
            if None not in (x, y, yaw):
                draw.polygon(pixels(_box(x, y, yaw, prop)[:4]), fill=PROP)
        # The ego last, over the others.
        for row in sorted(scene.actors, key=lambda row: scene.is_ego(row[0])):
            about = scene.bodies.get(row[0], {})
            walker = about.get("type_id", "").startswith("walker.")
            color = EGO if scene.is_ego(row[0]) else WALKER if walker else VEHICLE
            hit = COLLISION if row[0] in scene.collided else None
            body(_box(row[1], row[2], row[6], about), color, hit)
        line(scene.plan, PLAN, 0.35)
        image = image.reduce(SUPERSAMPLE)
        self._write(image, scene)
        return image

    def _write(self, image: Image.Image, scene: Scene) -> None:
        """The text, on the picture at its final size."""
        draw = ImageDraw.Draw(image)
        width, height = self.size
        margin = height // 45
        row = height // 26

        def text(
            x: float, y: float, value: str, color: Color = TEXT, font: Any = None
        ) -> float:
            # Pillow's built-in font, the last resort, has Latin-1 only.
            value = value.encode("latin-1", "replace").decode("latin-1")
            font = font or self.font
            draw.text(
                (x, y), value, color, font=font, stroke_width=2, stroke_fill=BACKGROUND
            )
            return x + draw.textlength(value, font=font)

        text(margin, margin, scene.title)
        status = f"t = {scene.t:.2f} s"
        ego = scene.ego()
        if ego is not None and None not in ego[7:9]:
            status += f"    ego {math.hypot(ego[7], ego[8]) * 3.6:.1f} km/h"
        text(margin, margin + row, status)
        if scene.collided:
            text(margin, margin + 2 * row, "COLLISION", COLLISION)
        x: float = margin
        for name, color in LEGEND:
            x = text(x, height - margin - row, name, color) + 2 * margin

        # A 10 m scale bar.
        end, bar_y = width - margin, height - margin
        start = end - 10 * self.scale / SUPERSAMPLE
        draw.line((start, bar_y, end, bar_y), TEXT, 3)
        text(start, bar_y - row, "10 m")

        if scene.ended:
            verdict, color, message = "NO RESULT", LIGHTS["Yellow"], "the log ends here"
            if scene.result is not None:
                verdict, color = _verdict(scene.result)
                message = str(scene.result.get("message", ""))
            draw.rectangle((0, height * 0.78, width, height * 0.9), fill=BACKGROUND)
            text(margin, height * 0.79, verdict, color, self.large)
            text(margin, height * 0.85, " ".join(message.split()))


def _invalid(result: dict[str, Any]) -> bool:
    """Whether the result record *result* is an invalid run's: one an invalid
    condition ended (docs/usage.md), so neither a pass nor a failure
    (:func:`.run_results.comparison.record_verdict`, which reads the
    record's ``verdict``, or infers it in a log written before it had one)."""
    return record_verdict(result) == "invalid"


def _verdict(result: dict[str, Any]) -> tuple[str, Color]:
    """The verdict the last picture names for the result record *result*, and
    its colour: an invalid run is not a failure of the ego, so it is not red."""
    if _invalid(result):
        return "INVALID", BOUNDARY
    if result["passed"]:
        return "PASSED", LIGHTS["Green"]
    return "FAILED", LIGHTS["Red"]


# -- the video -----------------------------------------------------------------------------


def scenes(log: Path, fps: float) -> Iterator[tuple[Scene, int]]:
    """The scene at each picture of the video, and how many frames it stays."""
    # Its directory tells the runs of one scenario apart: the test, or the case of a batch.
    scene = Scene(f"{log.resolve().parent.name}/{trajectory_stem(log)}")
    frames = 0
    ticked = False

    def due() -> int:
        """The frames up to the scene's time that are not drawn yet."""
        return int(scene.t * fps + 1e-6) + 1 - frames

    for record in read_records(log):
        # What a tick brought follows it, so it is complete when the next one starts.
        if record["type"] == "tick":
            if ticked and due() > 0:
                count = due()
                yield scene, count
                frames += count
            ticked = True
        scene.update(record)
    if not ticked:
        raise ValueError(f"{log}: no tick to draw")
    scene.ended = True
    yield scene, max(due(), 0) + round(HOLD_S * fps)


def write_video(
    log: Path,
    output: Optional[Path] = None,
    size: tuple[int, int] = (1280, 720),
    width_m: float = 100.0,
    fps: float = 20.0,
) -> Path:
    """Draw the trajectory log *log* as an MP4 (H.264), and return its path.

    The view is *width_m* wide. The file appears when it is complete.
    """
    output = output or video_path(log)
    partial = output.with_name(output.name + ".part")
    renderer = Renderer(size, width_m)
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
    command += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}"]
    command += ["-r", str(fps), "-i", "pipe:0"]
    # yuv420p and faststart: browsers and chat tools play nothing else, or only when loaded.
    command += ["-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p"]
    command += ["-movflags", "+faststart", "-f", "mp4", str(partial)]
    try:
        with tempfile.TemporaryFile() as errors:
            with subprocess.Popen(
                command, stdin=subprocess.PIPE, stderr=errors
            ) as ffmpeg:
                assert ffmpeg.stdin is not None
                try:
                    for scene, count in scenes(log, fps):
                        picture = renderer.draw(scene).tobytes()
                        for _ in range(count):
                            ffmpeg.stdin.write(picture)
                    ffmpeg.stdin.close()
                except BrokenPipeError:
                    pass  # ffmpeg gave up; it says why
            if ffmpeg.returncode != 0:
                errors.seek(0)
                raise RuntimeError(
                    f"ffmpeg failed: {errors.read().decode(errors='replace')}"
                )
        partial.replace(output)
    finally:
        partial.unlink(missing_ok=True)
    return output


def _try_video(
    log: Path,
    output_dir: Optional[Path],
    size: tuple[int, int],
    width_m: float,
    fps: float,
) -> tuple[str, str]:
    """The video of *log*, or why there is none: one of the two is empty."""
    output = video_path(log if output_dir is None else output_dir / log.name)
    try:
        return str(write_video(log, output, size, width_m, fps)), ""
    except FileNotFoundError as error:
        missing = error.filename == "ffmpeg"
        hint = "scenario-video needs ffmpeg (apt install ffmpeg)" if missing else error
        return "", f"{log}: {hint}"
    except Exception as error:  # noqa: BLE001 - one bad log does not stop the rest
        return "", f"{log}: {type(error).__name__}: {error}"


def _size(text: str) -> tuple[int, int]:
    try:
        width, height = (int(v) for v in text.split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not <width>x<height>") from None
    if width < 2 or height < 2 or width % 2 or height % 2:
        raise argparse.ArgumentTypeError(
            f"{text}: H.264 needs an even width and height"
        )
    return width, height


def _positive(text: str) -> float:
    value = float(text)
    if not (math.isfinite(value) and value > 0):
        raise argparse.ArgumentTypeError(f"{text} is not a positive number")
    return value


def _jobs(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, not {value}")
    return value


def main(argv: Optional[list[str]] = None) -> int:
    """Exit 1 if a log could not be drawn, 2 on a usage error (no log at all
    included); Ctrl-C prints one line and exits 130."""
    try:
        return _main(argv)
    except KeyboardInterrupt:
        print("scenario-video: interrupted", file=sys.stderr)  # noqa: T201
        return 130


def _main(argv: Optional[list[str]]) -> int:
    parser = argparse.ArgumentParser(
        prog="scenario-video",
        description="Draw trajectory logs as bird's-eye videos ({stem}.mp4).",
    )
    parser.add_argument(
        "paths",
        nargs="+",
        type=Path,
        help=f"trajectory logs ({{stem}}{TRAJECTORY_SUFFIX}), or directories to "
        "find them under",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        help="where to write the videos (default: beside each log)",
    )
    parser.add_argument(
        "--size",
        type=_size,
        default=(1280, 720),
        metavar="WxH",
        help="the video's size in pixels (default 1280x720)",
    )
    parser.add_argument(
        "--width-m",
        type=_positive,
        default=100.0,
        help="how many metres the view is wide (default 100)",
    )
    parser.add_argument(
        "--fps", type=_positive, default=20.0, help="frames per second (default 20)"
    )
    parser.add_argument(
        "--jobs",
        type=_jobs,
        # ffmpeg takes its share of the processors.
        default=max((os.cpu_count() or 1) // 2, 1),
        help="logs drawn at a time (default: half the processors)",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    # Bash leaves ~ in --flag=~/x as it is (#3553).
    paths = [path.expanduser() for path in args.paths]
    missing = next((path for path in paths if not path.exists()), None)
    if missing is not None:
        parser.error(f"{missing}: no such file or directory")
    logs = trajectory_logs(paths)
    if not logs:
        parser.error("no trajectory log found")
    output_dir: Optional[Path] = args.output_dir
    if output_dir is not None:
        output_dir = output_dir.expanduser()
        collision = stem_collision(logs, output_dir)
        if collision is not None:
            parser.error(collision)
        try:
            output_dir.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            # An existing file, a path under a file, no permission (#4468).
            parser.error(f"-o {output_dir}: {error.strerror or error}")
    draw = functools.partial(
        _try_video,
        output_dir=output_dir,
        size=args.size,
        width_m=args.width_m,
        fps=args.fps,
    )
    workers = min(args.jobs, len(logs))
    if workers == 1:
        return _report(map(draw, logs))
    # Spawned, not forked: the package's native libraries may have threads.
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=context) as pool:
        return _report(pool.map(draw, logs))


def _report(drawn: Iterator[tuple[str, str]]) -> int:
    failed = False
    for video, problem in drawn:
        if problem:
            print(f"scenario-video: {problem}", file=sys.stderr, flush=True)  # noqa: T201
            failed = True
        else:
            print(video, flush=True)  # noqa: T201
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
