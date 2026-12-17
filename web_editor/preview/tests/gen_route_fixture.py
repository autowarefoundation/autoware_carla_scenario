"""Writes web_editor/preview/tests/fixtures/nishishinjuku_route.json: the
lanelets within RADIUS_M of the route 183 -> 187 -> 348 -> 141 (and their
neighbours), in CARLA coordinates, in PreviewInput's `lanelets` shape.

Run from the repository root: `uv run python web_editor/preview/tests/gen_route_fixture.py`.
"""

import json
import sys
from pathlib import Path
from autoware_carla_scenario.coordinate.map_manager import MapManager

root = Path(__file__).resolve().parents[3]
mm = MapManager.get_instance()
mm.initialize(root / "data/nishishinjuku_carla.xodr", root / "data/nishishinjuku.osm")
lmap = mm.lanelet_map
graph = mm.routing_graph
ox, oy = mm.mgrs_offset
print("mgrs_offset", ox, oy, file=sys.stderr)


def carla(ls):
    return [[round(p.x - ox, 2), round(-(p.y - oy), 2)] for p in ls]


route = [183, 187, 348, 141]
wanted = set(route)
for lid in route:
    ll = lmap.laneletLayer[lid]
    for n in (graph.left(ll), graph.right(ll)):
        if n is not None:
            wanted.add(n.id)
    for s in graph.following(ll):
        wanted.add(s.id)
    for p in graph.previous(ll):
        wanted.add(p.id)
RADIUS_M = 90.0
route_pts = [p for lid in route for p in list(lmap.laneletLayer[lid].centerline)]
for ll in lmap.laneletLayer:
    if any(
        (p.x - q.x) ** 2 + (p.y - q.y) ** 2 < RADIUS_M**2
        for p in list(ll.centerline)[:: max(1, len(ll.centerline) // 4)]
        for q in route_pts[::3]
    ):
        wanted.add(ll.id)
# one more ring: neighbours/successors of what we have
for lid in list(wanted):
    ll = lmap.laneletLayer[lid]
    for n in (graph.left(ll), graph.right(ll)):
        if n is not None:
            wanted.add(n.id)
    for s in graph.following(ll):
        wanted.add(s.id)


def speed(ll):
    a = ll.attributes
    if "speed_limit" in a:
        try:
            return round(float(a["speed_limit"]) / 3.6, 3)
        except ValueError:
            return None
    return None


out = {}
for lid in sorted(wanted):
    ll = lmap.laneletLayer[lid]
    a = ll.attributes
    left = graph.left(ll)
    right = graph.right(ll)
    lights = []
    stop_line = None
    for reg in ll.regulatoryElements:
        if "subtype" in reg.attributes and reg.attributes["subtype"] == "traffic_light":
            lights.append(reg.id)
            sl = reg.stopLine if hasattr(reg, "stopLine") else None
            if sl is not None:
                stop_line = carla(sl)
    out[str(lid)] = {
        "centerline": carla(ll.centerline),
        "left": carla(ll.leftBound),
        "right": carla(ll.rightBound),
        "successors": [s.id for s in graph.following(ll)],
        "left_lanelet": left.id if left is not None else None,
        "right_lanelet": right.id if right is not None else None,
        "speed_limit_mps": speed(ll),
        "subtype": a["subtype"] if "subtype" in a else None,
        "turn_direction": a["turn_direction"] if "turn_direction" in a else None,
        "traffic_light_ids": lights,
        "stop_line": stop_line,
    }
dest = root / "web_editor/preview/tests/fixtures/nishishinjuku_route.json"
dest.write_text(
    json.dumps(
        {"mgrs_offset": [ox, oy], "route": route, "lanelets": out},
        separators=(",", ":"),
    )
    + "\n"
)
print(len(out), "lanelets", dest.stat().st_size, "bytes", file=sys.stderr)
for lid in route + [184]:
    d = out[str(lid)]
    print(
        lid,
        d["centerline"][0],
        d["centerline"][-1],
        "succ",
        d["successors"],
        "L",
        d["left_lanelet"],
        "R",
        d["right_lanelet"],
        d["turn_direction"],
        d["speed_limit_mps"],
        d["traffic_light_ids"],
        d["stop_line"],
        file=sys.stderr,
    )
