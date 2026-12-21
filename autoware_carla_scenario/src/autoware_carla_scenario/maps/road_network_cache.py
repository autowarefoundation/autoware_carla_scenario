"""Remember a map's pyxodr roads across runs.

The first read of :attr:`~..coordinate.map_manager.MapManager.road_network`
builds every road of the OpenDRIVE map, its reference line, lane sections and
lanes: on a large map (Odaiba, 3,890 roads) that is some 15 seconds of every
run, for objects that only change with the map. They are kept under the map
cache's ``.derived`` directory, keyed by the content of the OpenDRIVE file and
by what pyxodr was asked to build from it, so an edited map file is a new key
rather than a stale value. Reading an entry touches it, so its mtime says
when it was last used.

An entry is a pickle of the network's roads that refers to the XML by position:
each lxml element is stored as its index in the document's ``root.iter()``,
and the document is parsed afresh from the file when the entry is read. So the
XML is never stored, and every element a loaded road holds is one of
``RoadNetwork.root``'s tree, as it is in a built one.

Unpickling runs code, and a map cache may be a tree other users can reach
(a group-shared ``AUTOWARE_DATA_DIR``, #2325), so an entry is read only when
both it and its directory belong to the current user and neither is writable
by the group or others, and only the classes and functions this module writes
(:data:`_ALLOWED_GLOBALS`) are resolved from it.  An entry refused for either
reason is a cache miss, with a warning: the roads are built, and stored again
when the directory is the user's own.  A directory of the user's that the group
may write to (made under a umask of ``002``) is closed to it when an entry is
stored, so it is refused once, not on every run; and where the directory is
another user's (a map root shared with a group), this user's entries go to a
sibling of their own, ``road_network-<uid>`` (:func:`_own_directory`).
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import io
import logging
import os
import pickle
import stat
import tempfile
import time
import weakref
from collections.abc import Iterable
from enum import Enum
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, cast

import numpy as np
from lxml import etree
from pyxodr.road_objects.network import RoadNetwork
from pyxodr.road_objects.road import Road

from .cache import DERIVED_SUBDIR, map_root

logger = logging.getLogger(__name__)

__all__ = ["load_roads", "open_road_network"]

#: Bumped whenever this module's format or the pyxodr objects it stores change,
#: so entries written the old way are not reused.
_METHOD_VERSION = 2

#: The sha256 of the bytes each network open_road_network() opened was parsed from.
_DIGESTS: weakref.WeakKeyDictionary[RoadNetwork, str] = weakref.WeakKeyDictionary()

#: What open_road_network() repaired in each network's XML, for load_roads()
#: to report when it builds the roads.
_REPAIRS: weakref.WeakKeyDictionary[RoadNetwork, list[str]] = (
    weakref.WeakKeyDictionary()
)


@functools.cache
def _pyxodr_version() -> str:
    try:
        return version("pyxodr")
    except PackageNotFoundError:
        return "unknown"


def _road_network_key(network: RoadNetwork, content_digest: str) -> str:
    """The cache key: the file's content, pyxodr and its options, the method."""
    digest = hashlib.sha256()
    for part in (
        f"v{_METHOD_VERSION}",
        _pyxodr_version(),
        repr(float(network.resolution)),
        repr(sorted(network.ignored_lane_types)),
        content_digest,
    ):
        digest.update(part.encode())
        digest.update(b"\0")
    return digest.hexdigest()


def open_road_network(xodr_path: Path) -> RoadNetwork:
    """Parse *xodr_path* as pyxodr does, its roads not built yet.

    The file is read once: the network is parsed from the same bytes its cache
    key is taken from, so the key always describes the document it is used with.
    Its options (``resolution``, ``ignored_lane_types``) are read into the key
    when the roads are loaded.  What pyxodr cannot build is repaired in the
    XML here (:func:`_repair`), so the root read before the roads are built is
    the document they are built from.
    """
    content = xodr_path.read_bytes()
    # pyxodr hands its argument to lxml.etree.parse, which takes a file object
    # (pyxodr annotates it as a path).
    network = RoadNetwork(cast(Any, io.BytesIO(content)))
    _DIGESTS[network] = hashlib.sha256(content).hexdigest()
    _REPAIRS[network] = _repair(network.root)
    return network


def _repair(root: etree._Element) -> list[str]:
    """Repair *root* where pyxodr cannot build it as it is; what was done."""
    repairs = _merge_short_lane_sections(root)
    repairs += _drop_dangling_lane_links(root)
    return repairs


def _is_node(value: object) -> bool:
    """A pyxodr object (a road, lane section, lane...), its enums aside."""
    return type(value).__module__.startswith("pyxodr.") and not isinstance(value, Enum)


def _nodes(roads: Iterable[object]) -> list[Any]:
    """Every pyxodr object reachable from *roads*, each once."""
    seen: set[int] = set()
    nodes: list[Any] = []
    pending: list[object] = list(roads)
    while pending:
        value = pending.pop()
        if isinstance(value, (list, tuple)):
            pending.extend(value)
        elif isinstance(value, dict):
            pending.extend(value.values())
        elif _is_node(value) and id(value) not in seen:
            seen.add(id(value))
            nodes.append(value)
            pending.extend(vars(value).values())
    return nodes


class _Refused(pickle.UnpicklingError):
    """An entry this module will not read: whose file, or directory, may have
    been written by someone else, or that names a class it never writes.
    *foreign_directory*: its directory is another user's, so an entry stored
    there would be refused again."""

    def __init__(self, reason: str, *, foreign_directory: bool = False) -> None:
        super().__init__(reason)
        self.foreign_directory = foreign_directory


def _distrust(info: os.stat_result, what: str) -> str | None:
    """Why the file or directory *info* describes may have been written by
    someone else, or None: it is another user's, or the group or others may
    write to it."""
    uid = os.getuid()
    if info.st_uid != uid:
        return f"{what} is owned by uid {info.st_uid}, not {uid}"
    if info.st_mode & _GROUP_OTHER_WRITE:
        return f"{what} is writable by others (mode {stat.S_IMODE(info.st_mode):o})"
    return None


_GROUP_OTHER_WRITE = stat.S_IWGRP | stat.S_IWOTH


def _own_directory(directory: Path) -> Path:
    """*directory*, or where this user's entries go when it is another user's:
    ``<directory>-<uid>`` beside it, so that users sharing a map root each
    cache their own roads instead of rebuilding them on every run."""
    try:
        owner = os.stat(directory).st_uid
    except OSError:
        return directory  # made by _dump, as the user's
    uid = os.getuid()
    if owner == uid:
        return directory
    return directory.with_name(f"{directory.name}-{uid}")


def _shell(cls: type[Any]) -> object:
    """An instance of *cls* with no state yet: the state is set after."""
    return object.__new__(cls)


def _view(base: np.ndarray, offset: int, shape: Any, strides: Any) -> np.ndarray:
    return np.ndarray(shape, base.dtype, buffer=base, offset=offset, strides=strides)


class _Pickler(pickle.Pickler):
    """Writes elements as their index in the tree, views as views of their base.

    *shelled* are the pyxodr objects written state first: an object is written
    as an empty shell (:func:`_shell`) and its state written after every shell,
    so a long chain of linked lanes is never pickled one recursion level per
    link.
    """

    def __init__(
        self, file: io.BufferedIOBase, elements: dict[Any, int], shelled: set[int]
    ) -> None:
        super().__init__(file, protocol=pickle.HIGHEST_PROTOCOL)
        self._elements = elements
        self._shelled = shelled

    def persistent_id(self, obj: Any) -> int | None:
        if isinstance(obj, etree._Element):
            return self._elements[obj]
        return None

    def reducer_override(self, obj: Any) -> Any:
        if id(obj) in self._shelled:
            return _shell, (type(obj),)
        # pyxodr slices lane sections and lanes out of their road's lines: kept
        # as views of the one base, not as copies of their own.
        if isinstance(obj, np.ndarray):
            base = obj.base
            if (
                isinstance(base, np.ndarray)
                and base.base is None
                and base.flags.c_contiguous
                and base.dtype == obj.dtype
                and not obj.dtype.hasobject
            ):
                offset = (
                    obj.__array_interface__["data"][0]
                    - base.__array_interface__["data"][0]
                )
                return _view, (base, offset, obj.shape, obj.strides)
        return NotImplemented


#: Every global an entry may name, as ``(module, name)``: what :class:`_Pickler`
#: writes (read off a written entry with ``pickletools``) -- the shells and
#: views above, numpy's arrays (and its scalars, which a road's state may
#: hold), and pyxodr's roads, lane sections, lanes and their enums.
_ALLOWED_GLOBALS: frozenset[tuple[str, str]] = frozenset(
    {
        (__name__, "_shell"),
        (__name__, "_view"),
        ("numpy", "dtype"),
        ("numpy", "ndarray"),
        ("numpy._core.multiarray", "_reconstruct"),
        ("numpy._core.multiarray", "scalar"),
        ("numpy._core.numeric", "_frombuffer"),
        # numpy 1.x's names of the same (numpy>=1.21 is allowed), so that an
        # entry written there is not refused on every run.
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy.core.multiarray", "scalar"),
        ("numpy.core.numeric", "_frombuffer"),
        ("pyxodr.road_objects.lane", "ConnectionPosition"),
        ("pyxodr.road_objects.lane", "Lane"),
        ("pyxodr.road_objects.lane", "LaneOrientation"),
        ("pyxodr.road_objects.lane", "TrafficOrientation"),
        ("pyxodr.road_objects.lane_section", "LaneSection"),
        ("pyxodr.road_objects.road", "Road"),
    }
)


class _Unpickler(pickle.Unpickler):
    def __init__(self, file: io.BufferedIOBase, elements: list[Any]) -> None:
        super().__init__(file)
        self._elements = elements

    def persistent_load(self, pid: Any) -> Any:
        return self._elements[pid]

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) not in _ALLOWED_GLOBALS:
            raise _Refused(f"it names {module}.{name}, which the cache never writes")
        return super().find_class(module, name)


def _build_lanes(road: Any) -> None:
    """Build *road*'s lane sections and their lanes, raising what pyxodr raises."""
    for section in road.lane_sections:
        section.left_lanes  # noqa: B018 -- built for the cache
        section.right_lanes  # noqa: B018


def _force(roads: Iterable[Any]) -> None:
    """Build what pyxodr builds only for linked roads: lane sections, lanes.

    So that a loaded network needs no building. A road whose lanes raise (a
    zero-length lane, say) is left partly unbuilt, to raise where it is used,
    as it does unloaded.
    """
    for road in roads:
        with contextlib.suppress(Exception):  # raised again where it is used
            _build_lanes(road)


def _dump(network: RoadNetwork, entry: Path) -> None:
    elements = {element: i for i, element in enumerate(network.root.iter())}
    nodes = _nodes(network.road_ids_to_object.values())
    # Through a scratch file mkstemp names in the entry's directory, as
    # maps.cache._write_atomically writes: two writers storing the same key --
    # other processes, or other hosts sharing the map root -- never write one
    # file (#2165).  The rename is atomic, so a reader sees one whole entry or
    # none, and the scratch file is removed when the write fails.
    # A directory its group or others may write to is never read from
    # (_load): made 0o755 (less the umask), and one of the user's that is open
    # to writing -- made before, under a umask of 002 -- is closed, so that
    # what is stored now is read on the next run.
    entry.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
    info = os.stat(entry.parent)
    if info.st_uid == os.getuid() and info.st_mode & _GROUP_OTHER_WRITE:
        os.chmod(entry.parent, stat.S_IMODE(info.st_mode) & ~_GROUP_OTHER_WRITE)
    fd, name = tempfile.mkstemp(
        prefix=f".{entry.name}.", suffix=".tmp", dir=str(entry.parent)
    )
    try:
        with os.fdopen(fd, "wb") as stream:
            _Pickler(stream, elements, set(map(id, nodes))).dump(
                (
                    len(elements),
                    nodes,
                    [vars(node) for node in nodes],
                    network.road_ids_to_object,
                )
            )
        # What open("wb") makes under the usual umask, not mkstemp's 0o600.
        os.chmod(name, 0o644)
        os.replace(name, entry)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(name)
        raise


def _load(network: RoadNetwork, entry: Path) -> dict[str, Any]:
    """The roads *entry* holds for *network*.

    Raises:
        FileNotFoundError: There is no entry.
        _Refused: The entry, or its directory, may have been written by
            another user, or it names a class the cache never writes.
    """
    # Opened first, so that a missing entry is a plain miss, and not through
    # a symlink; the checks are of the file opened.
    fd = os.open(entry, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    with os.fdopen(fd, "rb") as stream:
        directory = os.stat(entry.parent)
        problem = _distrust(directory, "its directory")
        if problem is not None:
            raise _Refused(problem, foreign_directory=directory.st_uid != os.getuid())
        problem = _distrust(os.fstat(stream.fileno()), "the entry")
        if problem is not None:
            raise _Refused(problem)
        elements = list(network.root.iter())
        count, nodes, states, roads = _Unpickler(stream, elements).load()  # type: ignore[arg-type]
    if count != len(elements) or len(nodes) != len(states):
        raise ValueError("the entry is not of this document")
    for node, state in zip(nodes, states):
        vars(node).update(state)
    if not isinstance(roads, dict):
        raise TypeError("the entry holds no roads")
    return roads


# pyxodr cannot build every road of every map. What follows works around that
# from outside, and so leans on how pyxodr 0.1.3 builds roads: get_roads()
# makes each Road as ``Road(road_xml, resolution, ignored_lane_types)`` and
# reuses one already in road_ids_to_object; a Road's reference line is
# resampled to ``round(length / resolution)`` points and split among its lane
# sections by ``s``; and a lane offset line or a lane section's lanes cannot be
# built from fewer than two points. The pyxodr requirement in pyproject.toml
# is bounded below 0.2 for this.

#: A lane section shorter than this (m) is merged into the one before it
#: (:func:`_merge_short_lane_sections`) rather than sampled: sampling it would
#: take points closer than this all along its road (a 1 um section of a 36 m
#: road, in Town03, would take some 10^8).
_MIN_SECTION_LENGTH = 0.01

#: A road pyxodr cannot build is built again at its shortest span -- its length
#: or a lane section's -- divided by this (:func:`_buildable`).
_SPAN_INTERVALS = 4


def _merge_short_lane_sections(root: etree._Element) -> list[str]:
    """Merge each lane section shorter than :data:`_MIN_SECTION_LENGTH`, but
    the first of its road, into the one before it; say what was merged.

    The lane section before it then runs on to the next one's ``s``, and its
    lanes' successors and the next section's lanes' predecessors are the ones
    the merged section's lanes link to (none for a lane it does not have).
    CARLA's Town03 has a 1 um lane section, which no resolution samples.
    """
    merged: list[str] = []
    for road in root.iter("road"):
        lanes = road.find("lanes")
        if lanes is None:
            continue
        sections = lanes.findall("laneSection")
        ends = [float(s.attrib["s"]) for s in sections[1:]]
        ends.append(float(road.get("length", "inf")))
        index = 1
        while index < len(sections):
            section = sections[index]
            span = ends[index] - float(section.attrib["s"])
            if span >= _MIN_SECTION_LENGTH:
                index += 1
                continue
            links = {
                int(lane.attrib["id"]): lane.find("link")
                for lane in section.iter("lane")
            }
            neighbours = [(sections[index - 1], "successor")]
            if index + 1 < len(sections):
                neighbours.append((sections[index + 1], "predecessor"))
            for neighbour, tag in neighbours:
                for link in neighbour.iterfind("*/lane/link"):
                    for old in link.findall(tag):
                        through = links.get(int(old.attrib["id"]))
                        for new in [] if through is None else through.findall(tag):
                            old.addprevious(etree.Element(tag, id=new.attrib["id"]))
                        link.remove(old)
            merged.append(
                f"Merging lane section {index} of road {road.attrib['id']}, "
                f"{span:.3g} m long, into the one before it"
            )
            lanes.remove(section)
            del sections[index]
            del ends[index - 1]
    return merged


def _drop_dangling_lane_links(root: etree._Element) -> list[str]:
    """Remove the lane links that name a lane the next lane section lacks;
    say which.

    pyxodr links each lane to the lanes its ``predecessor`` and ``successor``
    name in the lane section before and after it, and fails with a
    ``KeyError`` on one that section does not have (CARLA's Town07 has one).
    A link between two lane sections of one road is checked here; one to
    another road is left to pyxodr.
    """
    dropped: list[str] = []
    for road in root.iter("road"):
        sections = road.findall("lanes/laneSection")
        ids = [{int(lane.attrib["id"]) for lane in s.iter("lane")} for s in sections]
        for index, section in enumerate(sections):
            for lane in section.iter("lane"):
                for links in lane.findall("link"):
                    for link in list(links):
                        neighbour = index + (-1 if link.tag == "predecessor" else 1)
                        if not 0 <= neighbour < len(sections):
                            continue
                        if int(link.attrib["id"]) in ids[neighbour]:
                            continue
                        dropped.append(
                            f"Ignoring the link of lane {lane.attrib['id']} in lane "
                            f"section {index} of road {road.attrib['id']} to "
                            f"{link.tag} lane {link.attrib['id']}, which lane "
                            f"section {neighbour} does not have"
                        )
                        links.remove(link)
    return dropped


def _fails_to_build(road: Road) -> bool:
    """Whether building *road*'s lanes raises the ``IndexError`` pyxodr raises
    for a line of fewer than two points. Any other error is left to raise
    where the lanes are used, as it did before."""
    try:
        _build_lanes(road)
    except IndexError:
        return True
    except Exception:  # noqa: BLE001 -- raised again where it is used
        return False
    return False


def _buildable(road: Road) -> Road:
    """*road*, or, if pyxodr cannot build it, the road built again from its
    XML at a resolution that samples each of its spans.

    A road shorter than 1.5 times the resolution (0.15 m at the default 0.1 m)
    gets fewer than two points, as does a lane section shorter than their
    spacing (CARLA's Town03, Town05 and Town07 have both). Every road pyxodr
    can build is returned as it is, so it is the one it always was.
    """
    if not _fails_to_build(road):
        return road
    xml = road.road_xml
    length = float(xml.get("length", 0.0))
    starts = [float(s.attrib["s"]) for s in xml.findall("lanes/laneSection")]
    spans = [end - start for start, end in zip(starts, [*starts[1:], length])]
    # Shorter lane sections were merged away, but for a road's first: it is
    # not sampled for either, so the points stay at least
    # _MIN_SECTION_LENGTH / _SPAN_INTERVALS (2.5 mm) apart on a road longer
    # than that, however short a section it has.
    shortest = min([length, *(span for span in spans if span >= _MIN_SECTION_LENGTH)])
    if shortest <= 0.0:
        return road
    return Road(
        xml,
        resolution=min(road.resolution, shortest / _SPAN_INTERVALS),
        ignored_lane_types=road.ignored_lane_types,
    )


def _build_roads(network: RoadNetwork, repairs: list[str]) -> None:
    """Build and link *network*'s roads, as ``get_roads()`` does, but each
    made :func:`_buildable` before ``get_roads()`` links them; warn of the
    *repairs* made to its XML first."""
    for repair in repairs:
        logger.warning("%s", repair)
    roads = network.road_ids_to_object
    for road_xml in network.root.findall("road"):
        road_id = road_xml.attrib["id"]
        if road_id in roads:  # get_roads() keeps the first of a repeated id
            continue
        roads[road_id] = _buildable(
            Road(
                road_xml,
                resolution=network.resolution,
                ignored_lane_types=network.ignored_lane_types,
            )
        )
    network.get_roads()


def load_roads(network: RoadNetwork, *, root: Path | None = None) -> None:
    """Fill *network*'s roads: from the cache, else built by pyxodr and stored.

    Either way the roads are linked, as ``get_roads()`` links them; once loaded,
    ``get_roads()`` must not be called on the network, which would link them a
    second time, and this does nothing. A network open_road_network() did not
    open is only built.
    A cache that cannot be read or written is not an error: the roads are then
    built, as they were before there was a cache.
    """
    if network.road_ids_to_object:
        return
    # Before anything is read or built, so that a cached entry, which refers
    # to the XML by position, is of the same document either way: when the
    # network was opened, else now. Said once, when the roads are built: a
    # cache hit repeats it only for debugging.
    repairs = _REPAIRS.pop(network, None)
    if repairs is None:
        repairs = _repair(network.root)
    content_digest = _DIGESTS.get(network)
    if content_digest is None:
        _build_roads(network, repairs)
        return
    key = _road_network_key(network, content_digest)
    directory = _own_directory(root or map_root() / DERIVED_SUBDIR / "road_network")
    entry = directory / f"{key}.pickle"

    started = time.monotonic()
    store = True
    try:
        roads = _load(network, entry)
    except FileNotFoundError:
        pass
    except _Refused as refused:
        logger.warning("Not reading the cached roads at %s: %s", entry, refused)
        # Not stored where the next run would refuse them again.
        store = not refused.foreign_directory
    except Exception:  # noqa: BLE001 -- any unreadable entry is a miss
        logger.warning("Could not read the cached roads at %s", entry, exc_info=True)
    else:
        network.road_ids_to_object = roads
        for repair in repairs:
            logger.debug("%s", repair)
        # An entry's mtime is when it was last used, so a cache kept within a
        # budget (the Scenario Editor's preview, #3692) drops the least
        # recently used entries first.
        with contextlib.suppress(OSError):
            os.utime(entry)
        logger.info(
            "Loaded %d OpenDRIVE roads from the cache in %.1f s (%s)",
            len(roads),
            time.monotonic() - started,
            entry.name,
        )
        return

    _build_roads(network, repairs)
    _force(network.road_ids_to_object.values())
    logger.info(
        "Built %d OpenDRIVE roads in %.1f s",
        len(network.road_ids_to_object),
        time.monotonic() - started,
    )
    if not store:
        return
    try:
        _dump(network, entry)
    except Exception:  # noqa: BLE001 -- the roads are built, caching is a bonus
        logger.warning(
            "Could not cache the OpenDRIVE roads at %s", entry, exc_info=True
        )
