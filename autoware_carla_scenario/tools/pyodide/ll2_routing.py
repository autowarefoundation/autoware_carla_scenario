import time
import lanelet2
import lanelet2.io
import lanelet2.routing
import lanelet2.traffic_rules
import lanelet2.projection
from autoware_lanelet2_extension_python.projection import MGRSProjector

t = time.perf_counter()
ORIGIN = lanelet2.io.Origin(35.688048454307285, 139.69209391669355, 0.0)
proj = MGRSProjector(ORIGIN)
m = lanelet2.io.load("/data/nishishinjuku.osm", proj)
t_load = time.perf_counter() - t
rules = lanelet2.traffic_rules.create(
    lanelet2.traffic_rules.Locations.Germany,
    lanelet2.traffic_rules.Participants.Vehicle,
)
t = time.perf_counter()
g = lanelet2.routing.RoutingGraph(m, rules)
t_graph = time.perf_counter() - t
ids = sorted(l.id for l in m.laneletLayer)
start = m.laneletLayer[ids[0]]
reach = sorted(l.id for l in g.reachableSet(start, 1e9, 0))
best = None
for goal_id in reach[::-1]:
    p = g.shortestPath(start, m.laneletLayer[goal_id])
    if p is not None and len(p) > 3:
        best = (goal_id, [l.id for l in p])
        break
print("lanelets", len(ids), "reachable from", start.id, ":", len(reach))
print("shortest path", start.id, "->", best[0], ":", best[1])
r = g.getRoute(start, m.laneletLayer[best[0]])
print("route length", r.length2d() if hasattr(r, "length2d") else None)
print("load %.2fs graph %.2fs" % (t_load, t_graph))
