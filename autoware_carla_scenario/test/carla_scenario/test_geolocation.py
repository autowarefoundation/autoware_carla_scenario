"""CARLA's geolocation puts a Lanelet2 node on its own latitude and longitude.

The ODD probes (``odd/probes.py``'s ``_read_geolocation``, which openodd's
COD export writes as each sample's position) and the HILS bridge's ego state
(``hils/bridge.py``) read ``carla.Map.transform_to_geolocation``.  A client
that projects CARLA's left-handed y without negating it mirrors every
position north-south about the map origin (#3421: typesafe-carla 0.15.1's
``ue5-dev`` build, 113 m off at node 4 and 557 m at node 54 of the fixture).

Each node of the fixture's ``.osm`` is taken through :func:`map_xy_to_carla`
(from its ``local_x``/``local_y`` tags) and then CARLA's geolocation, and must
land within a metre of the ``lat``/``lon`` the ``.osm`` gives it.  The client
build is chosen once per process (``TYPESAFE_CARLA_CARLA_REF``), so every
build the installed typesafe_carla ships is checked in a process of its own,
and the one this process loaded in-process.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple

import pytest

from autoware_carla_scenario.carla_release import CARLA_REF_ENV, select_client
from autoware_carla_scenario.coordinate.map_manager import MapManager
from autoware_carla_scenario.coordinate.transform import map_xy_to_carla

_DATA = Path(__file__).resolve().parents[3] / "data"
_XODR = _DATA / "nishishinjuku_carla.xodr"
_OSM = _DATA / "nishishinjuku.osm"

#: The client builds typesafe_carla ships: CARLA 1.0 (the framework's
#: default), ue58-dev (mini-carla's) and ue5-dev (CARLA 0.10, the one #3421
#: found mirrored).
_REFS = ("1.0", "ue58-dev", "ue5-dev")

#: The nodes #3421 measured.
_ISSUE_NODES = (4, 54)

_TOLERANCE_M = 1.0

_Node = Tuple[float, float, float, float]  # lat, lon, local_x, local_y


def _osm_nodes() -> Dict[int, _Node]:
    """Every node of the fixture with its local tags: ``id -> (lat, lon,
    local_x, local_y)``."""
    nodes: Dict[int, _Node] = {}
    for _, element in ET.iterparse(_OSM, events=("end",)):
        if element.tag == "node":
            tags = {t.get("k"): t.get("v") for t in element.iter("tag")}
            if "local_x" in tags and "local_y" in tags:
                nodes[int(element.get("id", ""))] = (
                    float(element.get("lat", "")),
                    float(element.get("lon", "")),
                    float(tags["local_x"] or ""),
                    float(tags["local_y"] or ""),
                )
        elif element.tag == "way":
            break  # The nodes come first.
        if element.tag != "tag":
            element.clear()
    return nodes


def _error_m(
    latitude: float, longitude: float, expected: Tuple[float, float]
) -> Tuple[float, float]:
    """``(north, east)`` metres from *expected* ``(lat, lon)`` to the given
    position (small-distance approximation)."""
    lat0, lon0 = expected
    metres_per_degree = 111_320.0
    return (
        (latitude - lat0) * metres_per_degree,
        (longitude - lon0) * metres_per_degree * math.cos(math.radians(lat0)),
    )


@pytest.fixture(scope="module")
def loaded_map() -> Iterator[MapManager]:
    saved = MapManager._instance
    MapManager.reset()
    manager = MapManager.get_instance()
    manager.initialize(_XODR, _OSM)
    yield manager
    MapManager._instance = saved


@pytest.fixture(scope="module")
def cases(loaded_map: MapManager) -> List[Tuple[int, float, float, float, float]]:
    """``(node, carla_x, carla_y, lat, lon)``: #3421's nodes and the nodes
    farthest north, south, east and west of the map origin, where a mirror
    or a scale error is largest."""
    nodes = _osm_nodes()
    offset = loaded_map.mgrs_offset
    carla_xy = {
        i: map_xy_to_carla(local_x, local_y, offset)
        for i, (_, _, local_x, local_y) in nodes.items()
    }
    picked = list(_ISSUE_NODES)
    picked += [
        min(carla_xy, key=lambda i: carla_xy[i][1]),  # north (CARLA -y)
        max(carla_xy, key=lambda i: carla_xy[i][1]),  # south
        min(carla_xy, key=lambda i: carla_xy[i][0]),  # west
        max(carla_xy, key=lambda i: carla_xy[i][0]),  # east
    ]
    return [(i, *carla_xy[i], nodes[i][0], nodes[i][1]) for i in dict.fromkeys(picked)]


def _check(
    cases: List[Tuple[int, float, float, float, float]],
    geolocations: List[Tuple[float, float]],
    client: str,
) -> None:
    far = []
    for (node, x, y, lat, lon), (latitude, longitude) in zip(
        cases, geolocations, strict=True
    ):
        north, east = _error_m(latitude, longitude, (lat, lon))
        if math.hypot(north, east) > _TOLERANCE_M:
            far.append(
                f"node {node} at CARLA ({x:.2f}, {y:.2f}): {latitude:.6f}, "
                f"{longitude:.6f} is {north:+.1f} m north, {east:+.1f} m east "
                f"of its OSM {lat:.6f}, {lon:.6f}"
            )
    assert not far, f"the {client} client's geolocation is off:\n" + "\n".join(far)


def test_the_cases_reach_far_from_the_origin(
    cases: List[Tuple[int, float, float, float, float]],
) -> None:
    """A mirror's error is twice the CARLA y: the nodes reach far enough
    north and south of the origin that a mirrored client could not pass."""
    ys = [y for _, _, y, _, _ in cases]
    assert min(ys) < -250.0 and max(ys) > 250.0


def test_this_process_client_puts_osm_nodes_on_their_lat_lon(
    loaded_map: MapManager, cases: List[Tuple[int, float, float, float, float]]
) -> None:
    """The client this process loaded (the framework's default unless
    ``TYPESAFE_CARLA_CARLA_REF`` says otherwise), through the map
    :class:`MapManager` builds."""
    carla = pytest.importorskip("typesafe_carla.carla")
    carla_map = loaded_map.carla_map
    if carla_map is None:
        carla_map = carla.Map("nishishinjuku", _XODR.read_text())
    geolocations = []
    for _, x, y, _, _ in cases:
        geo = carla_map.transform_to_geolocation(carla.Location(x, y, 0.0))
        geolocations.append((geo.latitude, geo.longitude))
    from typesafe_carla.carla import _carla_ref  # noqa: PLC0415

    _check(cases, geolocations, _carla_ref.CARLA_REF)


_CHILD = """
import json, sys
import typesafe_carla.carla as carla
from typesafe_carla.carla import _carla_ref

xodr, points = sys.argv[1], json.loads(sys.argv[2])
carla_map = carla.Map("nishishinjuku", open(xodr).read())
out = []
for x, y in points:
    geo = carla_map.transform_to_geolocation(carla.Location(x, y, 0.0))
    out.append([geo.latitude, geo.longitude])
print(json.dumps({"ref": _carla_ref.CARLA_REF, "geolocations": out}))
"""


def _shipped_refs() -> Dict[str, Any]:
    paths = pytest.importorskip("typesafe_carla.paths")
    return dict(paths.carla_refs())


@pytest.mark.parametrize("ref", _REFS)
def test_each_client_build_puts_osm_nodes_on_their_lat_lon(
    ref: str,
    cases: List[Tuple[int, float, float, float, float]],
    tmp_path: Path,
) -> None:
    if ref not in _shipped_refs():
        pytest.skip(f"the installed typesafe_carla ships no {ref} client")
    env = dict(os.environ)
    select_client(ref, env)
    # The CPython package is prebuilt; a unit test must not start its build.
    env.setdefault("TYPESAFE_CARLA_PYCARLA_BUILD", "0")
    env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    points = [[x, y] for _, x, y, _, _ in cases]
    result = subprocess.run(
        [sys.executable, "-c", _CHILD, str(_XODR), json.dumps(points)],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    reply = json.loads(result.stdout.strip().splitlines()[-1])
    assert reply["ref"] == env[CARLA_REF_ENV]
    _check(cases, [tuple(g) for g in reply["geolocations"]], ref)
