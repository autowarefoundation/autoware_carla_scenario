"""The SUMO network of the road network a CARLA world runs.

The OpenDRIVE comes from the world itself (``world.get_map().to_opendrive()``),
or from the file the run installed, and is converted by roadgen
(https://github.com/autowarefoundation/roadgen) into netconvert's plain-XML
input, which netconvert then builds into a ``.net.xml``.  roadgen writes the
network without offset normalisation, so its x/y are OpenDRIVE's.

Ambient demand comes from SUMO's own ``randomTrips.py``, weighted by the
``network.safe.*`` files roadgen writes beside the network (sources and sinks
away from dead ends); pedestrian and bicycle demand from the same tool,
unweighted.  With ``cycle_on_sidewalks`` roadgen lays bicycle edges along
every sidewalk, so bicycles ride them as well as the carriageway.

Beside the network go roadgen's traces -- the IR dump, what each element of the
OpenDRIVE became (``map.xodr.trace.json``) and what each became in SUMO -- which
join a CARLA traffic light, by its OpenDRIVE signal id, to the SUMO signal links
it switches (:class:`SignalTable`).

A road roadgen writes as a self-loop -- both its ends at the same junction,
which netconvert refuses to build -- is split in two at its middle, or folded
into the junction where that covers it (:func:`_build_roadgen_network`).  A
map roadgen refuses, or whose
roadgen network netconvert still fails to build, is imported by netconvert's
own OpenDRIVE reader instead (:func:`build_network`): that network has neither
the safe weights (demand is then weighted by the fringe factor) nor the traces
(CARLA's lights are then matched by position).  A left-hand-traffic map is
never imported that way: netconvert's reader ignores ``rule="LHT"`` and builds
every lane of it backwards (#3448).

The network and what goes with it are cached under a directory named after a
hash of the OpenDRIVE text as roadgen is given it
(:func:`sanitize_opendrive`'s), of the roadgen and SUMO package versions, of
what the netconvert that builds it says it is (``--version``) and of how this
module builds it (:data:`_BUILD_REVISION`), so a map is converted once per
machine.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import io
import logging
import math
import os
import shutil
import signal
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING
from xml.etree import ElementTree

from ...atomic_file import make_staging_dir
from ...traffic_side import TrafficSide
from ...utils.cache_entry import publish_entry
from ...utils.opendrive import sanitize_opendrive
from ...utils.process_group import kill_group
from ..base import TrafficBackendError, TrafficBackendUnavailable
from .options import random_trips_argv, ride_options, trip_options, walk_options

if TYPE_CHECKING:
    import roadgen

logger = logging.getLogger(__name__)

# roadgen's plain XML names its schema under this prefix: written back under
# it (_write_xml), not ElementTree's ns0.
ElementTree.register_namespace("xsi", "http://www.w3.org/2001/XMLSchema-instance")

__all__ = [
    "SignalTable",
    "SumoNetwork",
    "build_network",
    "crossing_edges",
    "generate_rides",
    "generate_trips",
    "generate_walks",
    "sanitize_opendrive",
    "sumo_home",
]

_INSTALL = "install the `sumo` extra (autoware-carla-scenario[sumo])"

#: How long netconvert, and randomTrips.py, may run before the run gives up
#: on them, seconds: generous (netconvert builds a 6400-junction grid with
#: crossings in about 12 s), but a stuck tool no longer hangs the run
#: (#2327).  Read when they run, not bound once.
_NETCONVERT_TIMEOUT_S = 600.0
_RANDOM_TRIPS_TIMEOUT_S = 600.0

#: How this module builds a network from the same inputs, in the cache key:
#: raised when that changes, so an entry the old way built is not reused.
#: 2 (#3448): roadgen's self-looped roads split, and no netconvert import of a
#: left-hand-traffic map -- which an entry of 1 may hold, every lane backwards.
_BUILD_REVISION = 2


@dataclass(frozen=True)
class SumoNetwork:
    """A built network and the files that go with it."""

    net_file: Path
    #: ``randomTrips --weights-prefix``: ``<prefix>.src.xml`` and friends.
    weights_prefix: Path

    @property
    def trace_files(self) -> tuple[Path, Path, Path]:
        """The IR dump, the OpenDRIVE's read trace and the SUMO trace."""
        directory = self.net_file.parent
        return (
            directory / "network.ir.json",
            directory / "map.xodr.trace.json",
            directory / "network.sumo.trace.json",
        )


class SignalTable:
    """Which SUMO signal links each OpenDRIVE signal switches, from roadgen's traces.

    The OpenDRIVE is CARLA's own, so a signal's id there is
    ``TrafficLight.get_opendrive_id()``: the table is the CARLA light to the
    ``(tls id, link index)`` of every movement it governs in SUMO.
    """

    _trace: roadgen.Trace

    def __init__(self, trace: roadgen.Trace) -> None:
        self._trace = trace

    @classmethod
    def load(cls, network: SumoNetwork) -> SignalTable | None:
        """The table of *network*, or ``None`` when it was built without traces."""
        if not all(path.is_file() for path in network.trace_files):
            return None
        import roadgen  # noqa: PLC0415

        # The files are this cache's own and never change, but they were renamed
        # from roadgen's prefix to `network.*` after the traces recorded them.
        ir, read, sumo = network.trace_files
        return cls(roadgen.Trace.load(str(ir), str(read), str(sumo), check_files=False))

    def links(self, signal_id: str) -> list[tuple[str, int]]:
        """The ``(tls id, link index)`` pairs the signal *signal_id* switches."""
        try:
            answers = self._trace.translate(
                "opendrive", f"signal:{signal_id}", to="sumo"
            )
        except ValueError:  # an id roadgen cannot read; one it lacks gives []
            return []
        links = set()
        for answer in answers:
            ref = answer["ref"]
            if answer.get("role") != "link" or not ref.startswith("tls:"):
                continue
            tls, _, index = ref[len("tls:") :].rpartition("/")
            links.add((tls, int(index)))
        return sorted(links)


def _sumo_package_homes() -> list[Path]:
    """Where the ``eclipse-sumo`` package says SUMO is, and where it lies; none
    when it is not installed."""
    try:
        import sumo  # noqa: PLC0415 - the eclipse-sumo package
    except ImportError:
        return []
    return [Path(sumo.SUMO_HOME), Path(sumo.__file__).parent]


def sumo_home() -> Path:
    """The SUMO installation: the first of ``$SUMO_HOME`` and the ``eclipse-sumo``
    package that holds SUMO's binaries and tools.

    ``$SUMO_HOME`` alone is not trusted: importing libsumo points it at the
    ``sumo-data`` package, which holds neither.
    """
    candidates: list[Path] = []
    if os.environ.get("SUMO_HOME"):
        candidates.append(Path(os.environ["SUMO_HOME"]))
    candidates += _sumo_package_homes()
    for home in candidates:
        if (home / "tools" / "randomTrips.py").is_file() and (home / "bin").is_dir():
            return home
    raise TrafficBackendUnavailable(f"SUMO is not installed: {_INSTALL}")


def _binary(name: str) -> str:
    """SUMO's binary *name*: in :func:`sumo_home`'s ``bin``, else on ``PATH``
    (a SUMO installed without its tools, or without ``$SUMO_HOME``)."""
    try:
        path = sumo_home() / "bin" / name
        if path.is_file():
            return str(path)
    except TrafficBackendUnavailable:
        pass
    found = shutil.which(name)
    if found is None:
        raise TrafficBackendUnavailable(f"SUMO's {name} was not found: {_INSTALL}")
    return found


def _versions() -> str:
    out = []
    for dist in ("roadgen", "eclipse-sumo"):
        try:
            out.append(f"{dist}={importlib.metadata.version(dist)}")
        except importlib.metadata.PackageNotFoundError:
            out.append(f"{dist}=?")
    return ",".join(out)


def _netconvert_version(netconvert: str) -> str:
    """What *netconvert* says it is (``--version``): the build that builds a
    network, which ``$SUMO_HOME`` may make another SUMO's than the package's
    (#2637).  ``?`` when it cannot say; building with it reports why."""
    try:
        proc = subprocess.run(  # noqa: S603 - a fixed tool invocation
            [netconvert, "--version"],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=_NETCONVERT_TIMEOUT_S,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return "?"
    except OSError:
        return "?"
    if proc.returncode != 0:
        return "?"
    return proc.stdout.strip()


def build_network(
    opendrive: str,
    cache_dir: Path,
    curve_lateral_acceleration: float | None = None,
    *,
    pedestrian_crossings: bool = False,
    cycle_on_sidewalks: bool = False,
) -> SumoNetwork:
    """The SUMO network of *opendrive* (OpenDRIVE text), built or cached.

    Args:
        curve_lateral_acceleration: Hold traffic in bends to this lateral
            acceleration, m/s² (roadgen's option of the same name); ``None``
            converts the map as it is.
        pedestrian_crossings: Have netconvert guess a pedestrian crossing
            across each road at a junction where footways meet it
            (``--crossings.guess``), and with them the walking areas joining
            footways and crossings.  At a signalised junction netconvert
            appends the crossings' links after the vehicle links, so those keep
            the indices roadgen's trace gives them.
        cycle_on_sidewalks: Let bicycles ride the sidewalks both ways as well
            as the carriageway (roadgen's option of the same name): each
            sidewalk gets a bicycle edge each way along it, with rides onto
            and off the carriageway at every junction and every 50 m between,
            across the road where a crossing is, and back at a dead end.
            roadgen traces every ride a light controls to that light.

    A road roadgen writes as a self-loop -- one whose two ends meet the same
    junction, as eight roads of the Nishishinjuku map do between the parts of
    a junction (#3445) -- is split in two at its middle, or folded into the
    junction where that covers it, with a warning
    (:func:`_build_roadgen_network`): netconvert drops a self-looped edge,
    then fails on its lanes and connections.

    A map roadgen refuses -- one whose geometry fails its validation, as
    CARLA's Town13 does -- or whose roadgen network netconvert fails to build
    is converted by netconvert's own OpenDRIVE import instead, with a
    warning: the network a ``net_path`` would give, without roadgen's traces
    (the ``sumo`` backend then matches CARLA's lights to SUMO's by position)
    or safe weights, and without *curve_lateral_acceleration* and
    *cycle_on_sidewalks*.  It is cached under the same key: which path builds
    a map depends on nothing the key does not hold.  Not for a map that drives
    on the left (``rule="LHT"``), which that import builds with every lane
    backwards (#3448): the build fails instead.  A netconvert that does not
    finish, or cannot be run, or is killed by a signal, is no reason to fall
    back, and fails the build without caching anything.

    Raises:
        TrafficBackendUnavailable: roadgen or SUMO is not installed.
        TrafficBackendError: Neither roadgen's network nor netconvert's own
            import could be built (the message names both failures), roadgen's
            could not be built for a left-hand-traffic map, or netconvert did
            not finish, could not be run, or was killed.
    """
    try:
        import roadgen  # noqa: PLC0415
    except ImportError as exc:
        raise TrafficBackendUnavailable(
            f"roadgen is not installed: {_INSTALL}"
        ) from exc
    options = f"curve_lateral_acceleration={curve_lateral_acceleration}"
    if pedestrian_crossings:
        # Only when on: a network built without keeps the key it had.
        options += ";crossings.guess"
    if cycle_on_sidewalks:
        options += ";cycle_on_sidewalks"
    # What roadgen converts, and the netconvert that builds it (#2637).
    sanitized = sanitize_opendrive(opendrive)
    try:
        netconvert_version = _netconvert_version(_binary("netconvert"))
    except TrafficBackendUnavailable:
        netconvert_version = "?"  # building says so
    key = hashlib.sha256(
        "\0".join(
            (
                _versions(),
                f"netconvert={netconvert_version}",
                f"build={_BUILD_REVISION}",
                options,
                sanitized,
            )
        ).encode()
    ).hexdigest()[:16]
    target = cache_dir / key
    network = SumoNetwork(target / "network.net.xml", target / "network.safe")
    if network.net_file.is_file():
        return network

    cache_dir.mkdir(parents=True, exist_ok=True)
    # Not mkdtemp: its 0700 would become the entry's (#4199).
    tmp = make_staging_dir(cache_dir, f".{key}.")
    try:
        xodr = tmp / "map.xodr"
        xodr.write_text(sanitized, encoding="utf-8")
        netconvert = _binary("netconvert")
        prefix = ""
        refused = ""
        neither = ""
        try:
            road_map = roadgen.read_opendrive(str(xodr))
            prefix = road_map.export_sumo(
                str(tmp),
                curve_lateral_acceleration=curve_lateral_acceleration,
                cycle_on_sidewalks=cycle_on_sidewalks,
            )
            road_map.export_ir(str(tmp / "network.ir.json"))
            road_map.write_read_trace(str(tmp / f"{xodr.name}.trace.json"))
            for warning in road_map.sumo_warnings():
                logger.debug("roadgen: %s", warning)
        except Exception as exc:  # roadgen raises ValueError, among others
            refused = f"roadgen could not convert the map ({_first_line(exc)})"
            neither = "neither could netconvert"
        if not refused:
            try:
                _build_roadgen_network(
                    netconvert,
                    [
                        "-c",
                        f"{prefix}.netccfg",
                        *(["--crossings.guess"] if pedestrian_crossings else []),
                    ],
                    tmp,
                    prefix,
                )
            except _NetconvertFailed as exc:
                # roadgen converted the map, but netconvert cannot build what
                # it wrote -- as it could not the Nishishinjuku map's
                # self-looped roads before they were split (#3445).
                refused = (
                    "netconvert could not build roadgen's network "
                    f"({exc.returncode}: {_first_error(exc.stderr)})"
                )
                neither = "neither could its own OpenDRIVE import"
        if refused and _drives_on_the_left(sanitized):
            # netconvert's own import ignores rule="LHT": every lane of such a
            # map would run backwards (#3448).  Better no network than one
            # whose traffic drives the wrong way.
            raise TrafficBackendError(
                f"{refused}, and netconvert's own OpenDRIVE import cannot stand "
                'in: the map drives on the left (rule="LHT"), which that '
                "import ignores, building every lane backwards"
            )
        if refused:
            # roadgen refuses a map it cannot vouch for -- Town13's junctions
            # join lanes up to 0.8 m apart -- where netconvert's own OpenDRIVE
            # import builds one: the network a `net_path` gives, without
            # roadgen's traces (CARLA's lights are then matched by position),
            # its safe weights or its options.  Nothing roadgen wrote is kept:
            # its traces and weights name edges this network does not have.
            for path in list(tmp.iterdir()):
                if path != xodr:
                    if path.is_dir():
                        shutil.rmtree(path)
                    else:
                        path.unlink()
            logger.warning(
                "%s; building the SUMO network with netconvert's own OpenDRIVE "
                "import instead, without roadgen's traces or safe weights%s",
                refused,
                _unapplied(curve_lateral_acceleration, cycle_on_sidewalks),
            )
            _run_netconvert(
                netconvert,
                [
                    "--opendrive-files",
                    xodr.name,
                    "--output-file",
                    network.net_file.name,
                    *_NETCONVERT_OPENDRIVE_OPTIONS,
                    *(["--crossings.guess"] if pedestrian_crossings else []),
                ],
                tmp,
                network.net_file.name,
                f"{refused}, and {neither}",
            )
        elif prefix != "network":
            # roadgen names what it writes after the map, which may itself
            # be `map`; the OpenDRIVE and its read trace are this
            # function's own.
            own = {xodr.name, f"{xodr.name}.trace.json"}
            for path in tmp.glob(f"{prefix}.*"):
                if path.name not in own:
                    path.rename(tmp / path.name.replace(prefix, "network", 1))
        # Replaces an entry that lost its network (#3374).
        publish_entry(tmp, target, network.net_file.name)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    logger.info("Built the SUMO network %s", network.net_file)
    return network


#: netconvert's options for a network it imports from OpenDRIVE itself
#: (:func:`build_network`'s fallback): CARLA's frame kept (no offset), bends
#: too tight for a vehicle eased, and junctions as the map draws them.
_NETCONVERT_OPENDRIVE_OPTIONS = (
    "--offset.disable-normalization",
    "true",
    "--geometry.min-radius.fix",
    "true",
    "--junctions.join",
    "false",
    "--no-warnings",
    "true",
)


#: The suffix of the second half of a self-looped edge split in two
#: (:func:`_split_self_loops`); its middle node is the edge's id with
#: :data:`_MIDDLE`.
_SECOND_HALF = "#2"
_MIDDLE = "#middle"
#: The least share of its half of a self-looped road each half split from it
#: keeps in the network netconvert builds; less, and the road lies inside its
#: junction's shape, which netconvert cuts the halves back to, leaving stubs
#: joined backwards (:func:`_build_roadgen_network`).
_KEPT_HALF = 0.25


def _drives_on_the_left(opendrive: str) -> bool:
    """Whether a road of the OpenDRIVE text *opendrive* that has a driving
    lane is left-hand traffic (``rule="LHT"``; OpenDRIVE's default is
    ``RHT``).  Read as a stream, whatever namespace the tags are in (OpenDRIVE
    1.8 gives them a default one).  A rule is stripped and upper-cased, and
    any but ``LHT`` is right-hand traffic
    (:meth:`~...traffic_side.TrafficSide.from_opendrive_rule_lenient`).
    ``False`` for text that does not parse."""
    left_road = False
    try:
        for event, element in ElementTree.iterparse(
            io.BytesIO(opendrive.encode("utf-8")), events=("start", "end")
        ):
            tag = element.tag.rsplit("}", 1)[-1]
            if event == "start":
                if tag == "road":
                    rule = (element.get("rule") or "RHT").strip().upper()
                    left_road = (
                        TrafficSide.from_opendrive_rule_lenient(rule)
                        is TrafficSide.RIGHT
                    )
                elif tag == "lane" and left_road:
                    if element.get("type") == "driving":
                        return True
            elif tag == "road":
                left_road = False
                element.clear()
    except ElementTree.ParseError:
        return False
    return False


def _shape(text: str) -> list[tuple[float, ...]]:
    """A SUMO ``shape`` attribute's points."""
    return [tuple(float(v) for v in point.split(",")) for point in text.split()]


def _shape_text(points: list[tuple[float, ...]]) -> str:
    return " ".join(",".join(f"{v:.3f}" for v in point) for point in points)


def _halves(
    points: list[tuple[float, ...]],
) -> tuple[list[tuple[float, ...]], list[tuple[float, ...]]] | None:
    """The polyline *points* cut at half its plan-view length, the middle
    point in both halves; ``None`` for one without length."""
    lengths = [math.dist(a[:2], b[:2]) for a, b in zip(points, points[1:])]
    half = sum(lengths) / 2.0
    if not half > 0.0:
        return None
    run = 0.0
    for i, length in enumerate(lengths):
        if length > 0.0 and run + length >= half:
            t = (half - run) / length
            a, b = points[i], points[i + 1]
            middle = tuple(u + (v - u) * t for u, v in zip(a, b))
            return [*points[: i + 1], middle], [middle, *points[i + 1 :]]
        run += length
    return None


def _write_xml(root: ElementTree.Element, path: Path) -> None:
    """Write the plain-XML document *root* to *path*, its schema reference
    under the prefix roadgen gave it."""
    ElementTree.ElementTree(root).write(path, encoding="UTF-8", xml_declaration=True)


def _self_loops(directory: Path, prefix: str) -> dict[str, float]:
    """The self-looped edges of roadgen's plain XML at *prefix* in
    *directory* -- each from a junction back to it -- and the plan-view length
    of each one's shape."""
    edges_file = directory / f"{prefix}.edg.xml"
    if not edges_file.is_file():
        return {}
    loops: dict[str, float] = {}
    for edge in ElementTree.parse(edges_file).getroot().iter("edge"):
        if edge.get("from") != edge.get("to"):
            continue
        points = _shape(edge.get("shape") or "")
        loops[str(edge.get("id"))] = sum(
            math.dist(a[:2], b[:2]) for a, b in zip(points, points[1:])
        )
    return loops


def _split_self_loops(directory: Path, prefix: str, loops: list[str]) -> list[str]:
    """Split each of the self-looped edges *loops* of roadgen's plain XML at
    *prefix* in *directory* in two at its middle; those split, in order (one
    without a shape to cut is not).

    The edge keeps its id, its lanes and the connections into it, and runs to
    a new node at its middle (its id and :data:`_MIDDLE`); its second half
    (its id and :data:`_SECOND_HALF`), lanes alike, runs from there back to
    the junction, and every connection and traffic-light link out of the
    edge -- each with the link index roadgen gave it -- leaves from the second
    half instead.  The safe weights of the edge are shared between the two.
    roadgen's traces still name the edge alone: the signal links they give
    (``tls:<id>/<index>``, all :class:`SignalTable` reads) are the same.
    """
    edges_file = directory / f"{prefix}.edg.xml"
    edges_tree = ElementTree.parse(edges_file)
    edges_root = edges_tree.getroot()
    # edge id -> (second half's id, middle point, lane count)
    split: dict[str, tuple[str, tuple[float, ...], int]] = {}
    for edge in list(edges_root):
        edge_id = str(edge.get("id"))
        if edge.tag != "edge" or edge_id not in loops:
            continue
        halves = _halves(_shape(edge.get("shape") or ""))
        lanes = edge.findall("lane")
        lane_halves = [_halves(_shape(lane.get("shape") or "")) for lane in lanes]
        if halves is None or any(
            lane.get("shape") and h is None for lane, h in zip(lanes, lane_halves)
        ):
            continue  # nothing to cut: netconvert says what it makes of it
        second = copy.deepcopy(edge)
        second.set("id", edge_id + _SECOND_HALF)
        middle = edge_id + _MIDDLE
        edge.set("to", middle)
        second.set("from", middle)
        edge.set("shape", _shape_text(halves[0]))
        second.set("shape", _shape_text(halves[1]))
        for lane, copied, cut in zip(lanes, second.findall("lane"), lane_halves):
            if cut is not None:
                lane.set("shape", _shape_text(cut[0]))
                copied.set("shape", _shape_text(cut[1]))
        edges_root.insert(list(edges_root).index(edge) + 1, second)
        split[edge_id] = (edge_id + _SECOND_HALF, halves[0][-1], len(lanes))
    if not split:
        return []
    _write_xml(edges_tree.getroot(), edges_file)

    nodes_file = directory / f"{prefix}.nod.xml"
    nodes_tree = ElementTree.parse(nodes_file)
    for edge_id, (_second, point, _lanes) in split.items():
        node = ElementTree.SubElement(nodes_tree.getroot(), "node")
        node.set("id", edge_id + _MIDDLE)
        for axis, value in zip("xyz", point):
            node.set(axis, f"{value:.3f}")
        node.set("type", "priority")
    _write_xml(nodes_tree.getroot(), nodes_file)

    for suffix in ("con", "tll"):
        path = directory / f"{prefix}.{suffix}.xml"
        if not path.is_file():
            continue
        tree = ElementTree.parse(path)
        for element in tree.getroot().iter():
            if element.tag in ("connection", "delete"):
                source = element.get("from")
                if source in split:
                    element.set("from", split[source][0])
        if suffix == "con":
            for edge_id, (second_id, _point, count) in split.items():
                for index in range(count):
                    link = ElementTree.SubElement(tree.getroot(), "connection")
                    link.set("from", edge_id)
                    link.set("to", second_id)
                    link.set("fromLane", str(index))
                    link.set("toLane", str(index))
        _write_xml(tree.getroot(), path)

    for kind in ("src", "dst", "via"):
        path = directory / f"{prefix}.safe.{kind}.xml"
        if not path.is_file():
            continue
        tree = ElementTree.parse(path)
        for interval in tree.getroot().iter("interval"):
            for weight in list(interval):
                weighted = str(weight.get("id"))
                if weight.tag != "edge" or weighted not in split:
                    continue
                value = float(weight.get("value") or 0.0) / 2.0
                weight.set("value", f"{value:.3f}")
                half = copy.deepcopy(weight)
                half.set("id", split[weighted][0])
                interval.insert(list(interval).index(weight) + 1, half)
        _write_xml(tree.getroot(), path)
    return list(split)


def _fold_self_loops(directory: Path, prefix: str, loops: list[str]) -> None:
    """Fold each of the self-looped edges *loops* of roadgen's plain XML at
    *prefix* in *directory* into its junction, as netconvert's shape of the
    junction already holds it.

    Each way through the edge -- a connection into a lane of it, and one out
    of that lane, or, where that lane has none (the road changed lanes), out
    of the nearest lane that has one -- becomes one connection across the
    junction, along the first's shape, the lane's and the second's (none
    where a connection
    between the same lanes is there already; a ``<delete>`` of the two edges'
    goes), under the traffic-light link of the way in, or of the way out where
    only that one has a light; the edge, its connections, its links and its
    safe weights go.  An edge whose only way on was the loop, which had none,
    gets a ``<delete>`` of every way out of the junction it has none for, so
    that netconvert guesses it none.  The light's other link indices are left
    unused (netconvert warns), so the rest keep the indices roadgen's trace
    gives them.
    """
    edges_file = directory / f"{prefix}.edg.xml"
    edges_tree = ElementTree.parse(edges_file)
    edges_root = edges_tree.getroot()
    lane_shapes: dict[str, dict[int, list[tuple[float, ...]]]] = {}
    junctions = {str(e.get("id")): str(e.get("from")) for e in edges_root.iter("edge")}
    leaving: dict[str, list[str]] = {}
    for edge in edges_root.iter("edge"):
        if edge.get("id") not in loops:
            leaving.setdefault(str(edge.get("from")), []).append(str(edge.get("id")))
    for edge in list(edges_root):
        if edge.tag == "edge" and edge.get("id") in loops:
            lane_shapes[str(edge.get("id"))] = {
                int(lane.get("index") or 0): _shape(lane.get("shape") or "")
                for lane in edge.iter("lane")
            }
            edges_root.remove(edge)
    _write_xml(edges_tree.getroot(), edges_file)

    con_file = directory / f"{prefix}.con.xml"
    con_tree = ElementTree.parse(con_file)
    con_root = con_tree.getroot()
    tll_file = directory / f"{prefix}.tll.xml"
    tll_tree = ElementTree.parse(tll_file) if tll_file.is_file() else None

    def lanes_of(element: ElementTree.Element) -> tuple[str, int, str, int]:
        return (
            str(element.get("from")),
            int(element.get("fromLane") or 0),
            str(element.get("to")),
            int(element.get("toLane") or 0),
        )

    sources: dict[str, str] = {}  # an edge into a loop -> the loop's junction
    for loop in loops:
        into = [c for c in con_root.iter("connection") if c.get("to") == loop]
        for first in into:
            if first.get("from") not in loops:
                sources[str(first.get("from"))] = junctions[loop]
        out_of = [c for c in con_root.iter("connection") if c.get("from") == loop]
        links: dict[tuple[str, int, str, int], ElementTree.Element] = {}
        if tll_tree is not None:
            for link in tll_tree.getroot().iter("connection"):
                if loop in (link.get("from"), link.get("to")):
                    links[lanes_of(link)] = link
        present = {lanes_of(c) for c in con_root.iter("connection")}
        added: list[ElementTree.Element] = []
        new_links: list[ElementTree.Element] = []
        for first in into:
            source, source_lane, _loop, lane = lanes_of(first)
            if source == loop or not out_of:
                continue
            # The ways out of the lane it comes onto; where there is none, it
            # would have changed lanes along the road: those out of the
            # nearest lane that has one, so that the road in is no dead end.
            nearest = min(abs(lanes_of(c)[1] - lane) for c in out_of)
            for second in out_of:
                _loop, from_lane, target, target_lane = lanes_of(second)
                key = (source, source_lane, target, target_lane)
                if abs(from_lane - lane) != nearest or key in present:
                    continue
                present.add(key)
                points = [
                    *_shape(first.get("shape") or ""),
                    *lane_shapes.get(loop, {}).get(lane, []),
                    *_shape(second.get("shape") or ""),
                ]
                deduplicated = [
                    point
                    for i, point in enumerate(points)
                    if i == 0 or math.dist(point[:2], points[i - 1][:2]) > 1e-3
                ]
                folded = ElementTree.Element("connection")
                folded.set("from", source)
                folded.set("to", target)
                folded.set("fromLane", str(source_lane))
                folded.set("toLane", str(target_lane))
                if len(deduplicated) >= 2:
                    folded.set("shape", _shape_text(deduplicated))
                added.append(folded)
                # An Element without children is falsy: no `or` here.
                light = links.get(lanes_of(first))
                if light is None:
                    light = links.get(lanes_of(second))
                if light is not None:
                    link = ElementTree.Element("connection")
                    for name in ("from", "to", "fromLane", "toLane"):
                        link.set(name, str(folded.get(name)))
                    link.set("tl", str(light.get("tl")))
                    link.set("linkIndex", str(light.get("linkIndex")))
                    new_links.append(link)
        # Gone with the loop: its connections, and roadgen's word that a way
        # it now carries is none (a <delete> of netconvert's guess).
        ways = {(c.get("from"), c.get("to")) for c in added}
        for element in list(con_root):
            if loop in (element.get("from"), element.get("to")) or (
                element.tag == "delete"
                and (element.get("from"), element.get("to")) in ways
            ):
                con_root.remove(element)
        con_root.extend(added)
        if tll_tree is not None:
            tll_root = tll_tree.getroot()
            for element in list(tll_root):
                if element.tag == "connection" and loop in (
                    element.get("from"),
                    element.get("to"),
                ):
                    tll_root.remove(element)
            tll_root.extend(new_links)
    # An edge whose only way on was a loop with none -- a dead end inside the
    # junction -- is one too: netconvert would guess it ways roadgen gave none.
    connected = {c.get("from") for c in con_root.iter("connection")}
    cuts = {(c.get("from"), c.get("to")) for c in con_root.iter("delete")}
    for source, junction in sources.items():
        if source in connected:
            continue
        for target in leaving.get(junction, []):
            if (source, target) in cuts:
                continue
            cuts.add((source, target))
            cut = ElementTree.SubElement(con_root, "delete")
            cut.set("from", source)
            cut.set("to", target)
    _write_xml(con_tree.getroot(), con_file)
    if tll_tree is not None:
        _write_xml(tll_tree.getroot(), tll_file)

    for kind in ("src", "dst", "via"):
        path = directory / f"{prefix}.safe.{kind}.xml"
        if not path.is_file():
            continue
        tree = ElementTree.parse(path)
        for interval in tree.getroot().iter("interval"):
            for weight in list(interval):
                if weight.get("id") in loops:
                    interval.remove(weight)
        _write_xml(tree.getroot(), path)


def _lane_lengths(net_file: Path, edges: set[str]) -> dict[str, float]:
    """The length of the first lane of each of *edges* in *net_file*."""
    lengths: dict[str, float] = {}
    for _event, element in ElementTree.iterparse(str(net_file)):
        if element.tag == "edge" and element.get("id") in edges:
            lane = element.find("lane")
            if lane is not None:
                lengths[str(element.get("id"))] = float(lane.get("length") or 0.0)
            element.clear()
    return lengths


def _build_roadgen_network(
    netconvert: str, args: list[str], directory: Path, prefix: str
) -> None:
    """Build roadgen's network at *prefix* in *directory* with *netconvert*
    and *args*, its self-looped roads first split or folded.

    roadgen makes each OpenDRIVE junction one node, so a road both of whose
    ends meet the same junction -- one between two parts of it -- becomes an
    edge from a node to itself, which netconvert ignores, then fails on its
    lanes and on every connection to or from it (#3445).  Each such road is
    split in two at its middle (:func:`_split_self_loops`).  netconvert cuts
    each half back to its junction's shape, which covers a short road whole:
    one whose half keeps less than :data:`_KEPT_HALF` of its length is left
    stubs joined backwards, so it is folded into its junction instead
    (:func:`_fold_self_loops`), and the network built again.  A warning
    names both kinds.

    Raises:
        TrafficBackendError: netconvert did not finish, could not be run, or
            was killed.
        _NetconvertFailed: It failed on the network.
    """
    output = f"{prefix}.net.xml"
    loops = _self_loops(directory, prefix)
    if not loops:
        _run_netconvert(netconvert, args, directory, output, "netconvert failed")
        return
    roadgens = {path: path.read_bytes() for path in directory.glob(f"{prefix}.*.xml")}
    split = _split_self_loops(directory, prefix, list(loops))
    _run_netconvert(netconvert, args, directory, output, "netconvert failed")
    built = _lane_lengths(
        directory / output, {*split, *(edge + _SECOND_HALF for edge in split)}
    )
    folded = [
        edge
        for edge in split
        if min(built.get(edge, 0.0), built.get(edge + _SECOND_HALF, 0.0))
        < _KEPT_HALF * loops[edge] / 2.0
    ]
    if folded:
        (directory / output).unlink()
        for path, data in roadgens.items():
            path.write_bytes(data)
        _fold_self_loops(directory, prefix, folded)
        split = _split_self_loops(
            directory, prefix, [edge for edge in loops if edge not in folded]
        )
        _run_netconvert(netconvert, args, directory, output, "netconvert failed")
    logger.warning(
        "roadgen's network has %d self-looped road(s), both ends at the same "
        "junction, which netconvert cannot build as they are: %s split in two "
        "at the middle (the second half '<edge>%s'), %s folded into the "
        "junction that covers it",
        len(loops),
        ", ".join(split) or "none",
        _SECOND_HALF,
        ", ".join(folded) or "none",
    )


def _first_line(exc: Exception) -> str:
    """*exc*'s message up to its first line break: roadgen lists every issue
    it found, hundreds of lines for a large map."""
    return str(exc).strip().splitlines()[0] if str(exc).strip() else repr(exc)


def _first_error(stderr: str) -> str:
    """netconvert's first ``Error:`` line of *stderr* (its last line when it
    has none): it repeats one error per edge, and warns before it."""
    lines = [line.strip() for line in stderr.splitlines() if line.strip()]
    for line in lines:
        if line.startswith("Error:"):
            return line
    return lines[-1] if lines else "no output"


def _unapplied(
    curve_lateral_acceleration: float | None, cycle_on_sidewalks: bool
) -> str:
    """What a network netconvert imports does not have of the options asked
    for, as a clause of the fallback's warning (empty when nothing)."""
    lost = []
    if curve_lateral_acceleration is not None:
        lost.append("curve_lateral_acceleration")
    if cycle_on_sidewalks:
        lost.append("cycle_on_sidewalks")
    return f" ({', '.join(lost)}: roadgen's, not applied)" if lost else ""


def _signal_name(number: int) -> str:
    """The name of signal *number* (``SIGKILL``), or its number when unknown."""
    try:
        return signal.Signals(number).name
    except ValueError:
        return f"signal {number}"


class _NetconvertFailed(TrafficBackendError):
    """netconvert ran and failed on the map: it exited with an error, or
    exited 0 without writing its output -- not when a signal killed it."""

    def __init__(self, message: str, returncode: int, stderr: str) -> None:
        super().__init__(message)
        self.returncode = returncode
        self.stderr = stderr


def _run_netconvert(
    netconvert: str, args: list[str], cwd: Path, output: str, failure: str
) -> None:
    """Run *netconvert* with *args* in *cwd*, which must write *output* there.

    Raises:
        TrafficBackendError: It did not finish, could not be run, or was
            killed by a signal.
        _NetconvertFailed: It failed; the message says *failure* first.
    """
    timeout = _NETCONVERT_TIMEOUT_S
    try:
        proc = subprocess.run(  # noqa: S603 - a fixed tool invocation
            [netconvert, *args],
            cwd=cwd,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise TrafficBackendError(
            f"SUMO's netconvert ({netconvert}) did not finish within {timeout:g} s"
        ) from exc
    except OSError as exc:
        # Found but not runnable: gone since, not executable, or a script
        # whose interpreter is missing (#2321).
        raise TrafficBackendError(
            f"Could not run SUMO's netconvert ({netconvert}): {exc}"
        ) from exc
    if proc.returncode < 0:
        # Killed (the OOM killer, a SIGKILL): says nothing of the map, so no
        # reason to fall back -- and cache -- netconvert's own import.
        tail = proc.stderr.strip()[-2000:]
        raise TrafficBackendError(
            f"{failure}: SUMO's netconvert ({netconvert}) was killed by "
            f"{_signal_name(-proc.returncode)}" + (f": {tail}" if tail else "")
        )
    if proc.returncode != 0 or not (cwd / output).is_file():
        raise _NetconvertFailed(
            f"{failure} ({proc.returncode}): {proc.stderr.strip()[-2000:]}",
            proc.returncode,
            proc.stderr,
        )


def _random_trips(
    network: SumoNetwork,
    out: Path,
    *,
    seed: int,
    period: float,
    end: float,
    prefix: str,
    options: list[str],
    what: str = "",
) -> Path:
    """Run SUMO's ``randomTrips.py`` on *network*, validated routes into *out*
    (a ``.rou.xml``), with *options* beside the ones every demand shares.

    Raises:
        TrafficBackendError: It failed; *what* names the demand in the message.
    """
    tool = sumo_home() / "tools" / "randomTrips.py"
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = random_trips_argv(
        sys.executable,
        tool,
        network.net_file,
        out,
        seed,
        period,
        end,
        prefix,
        options,
    )
    home = str(sumo_home())
    env = os.environ.copy()
    env["SUMO_HOME"] = home
    timeout = _RANDOM_TRIPS_TIMEOUT_S
    try:
        # In a session of its own: randomTrips.py runs duarouter as its own
        # child, which killing randomTrips.py alone would leave running.
        process = subprocess.Popen(  # noqa: S603
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            encoding="utf-8",
            errors="replace",
            env=env,
            start_new_session=True,
        )
    except OSError as exc:
        # The interpreter that runs it could not be started (#2321).
        raise TrafficBackendError(
            f"Could not run randomTrips.py{what} ({cmd[0]}): {exc}"
        ) from exc
    # Closes its pipes, and reaps it, however this ends.
    with process:
        try:
            _stdout, stderr = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            kill_group(process)
            process.wait()
            raise TrafficBackendError(
                f"randomTrips.py{what} did not finish within {timeout:g} s"
            ) from exc
        except BaseException:
            # An interrupt: the group, in a session of its own, did not get
            # the terminal's SIGINT.
            kill_group(process)
            process.wait()
            raise
    if process.returncode != 0 or not out.is_file():
        tail = stderr.strip()[-2000:] if stderr else ""
        raise TrafficBackendError(
            f"randomTrips.py{what} failed ({process.returncode}): {tail}"
        )
    return out


def generate_trips(
    network: SumoNetwork,
    out: Path,
    *,
    seed: int,
    period: float,
    end: float,
    safe_weights: bool = True,
    fringe_factor: float = 5.0,
) -> Path:
    """Ambient demand for *network*, written to *out* (a ``.rou.xml``).

    Weighted by roadgen's ``network.safe.*`` files when *safe_weights* and the
    network has them, by *fringe_factor* otherwise.
    """
    found = safe_weights and Path(f"{network.weights_prefix}.src.xml").is_file()
    return _random_trips(
        network,
        out,
        seed=seed,
        period=period,
        end=end,
        prefix="sumo",
        options=trip_options(network.weights_prefix, found, fringe_factor),
    )


def generate_walks(
    network: SumoNetwork,
    out: Path,
    *,
    seed: int,
    period: float,
    end: float,
    max_distance: float,
) -> Path:
    """Pedestrian demand for *network*, written to *out* (a ``.rou.xml``).

    Unweighted: roadgen's weights are for cars, and say nothing of where
    people walk.
    """
    return _random_trips(
        network,
        out,
        seed=seed,
        period=period,
        end=end,
        prefix="sumoped",
        options=walk_options(max_distance),
        what=" --pedestrians",
    )


def generate_rides(
    network: SumoNetwork,
    out: Path,
    *,
    seed: int,
    period: float,
    end: float,
    min_distance: float = 0.0,
    max_distance: float | None = None,
    bicycle_type: Path | None = None,
) -> Path:
    """Bicycle demand for *network*, written to *out* (a ``.rou.xml``).

    Every ride is of SUMO's default bicycle type, ``DEFAULT_BIKETYPE``, and
    starts and ends on an edge a bicycle may use -- a sidewalk's bicycle edges
    among them, when the network has them.  *bicycle_type* is an additional
    file redefining that type, which the routing has to know.  Unweighted:
    roadgen's weights are for cars, and give every bicycle edge 0.
    """
    return _random_trips(
        network,
        out,
        seed=seed,
        period=period,
        end=end,
        prefix="sumobike",
        options=ride_options(out, min_distance, max_distance, bicycle_type),
        what=" --vclass bicycle",
    )


def crossing_edges(net_file: Path) -> dict[str, frozenset[str]]:
    """Each pedestrian crossing of *net_file*, and the roads it crosses.

    Read off the ``crossingEdges`` of each ``function="crossing"`` edge, which
    sumolib does not keep.
    """
    from xml.etree import ElementTree  # noqa: PLC0415

    out: dict[str, frozenset[str]] = {}
    for _event, element in ElementTree.iterparse(str(net_file)):
        if element.tag == "edge" and element.get("function") == "crossing":
            out[str(element.get("id"))] = frozenset(
                (element.get("crossingEdges") or "").split()
            )
        element.clear()
    return out
