"""Measure, from ACS trajectory logs, the errors stl_driver keeps clear of.

The driver's margins are measured, not chosen (`stl_driver.config`):

* ``accel``: how far a vehicle's acceleration strays from the plan's
  (``ACCEL_TRACKING_ERROR_MPS2``, ``Limits.accel_tracking_error_mps2``);
* ``position``: how far a vehicle's box strays outside the box its plan put
  it in, at its corners (``EGO_TRACKING_ERROR_M``,
  ``Limits.ego_tracking_error_m``, the clearance ``collision_free`` keeps),
  over every tick of every run; with the rear axle's error across and along
  the plan's heading beside it;
* ``latency``: how far a vehicle's acceleration lags behind its plans'
  commands (``ACTUATION_LAG_S``, ``Limits.actuation_lag_s``), from which
  with the session's timing the RSS response time is reckoned
  (``Limits.rss_response``);
* ``prediction``: how far an actor's box strays outside the box the driver's
  nominal prediction put it in, by actor category and by how far ahead the
  prediction is. A record of the nominal model's error, which the driver does
  not keep clear of: what other road users may do is answered by RSS, from
  the bounds of the scenario's ranges, not by a footprint grown by it. On
  898 logs of scenario campaigns (8.6 million predictions) a vehicle's
  largest was 0.48 m 0.1 s ahead, 3.9 m 1 s ahead and 32 m 4 s ahead (a
  lead braking to a stop from 11 m/s), its p99 0.06, 1.8 and 17 m; every
  category's median under a centimetre.

Each reads trajectory logs (``*.trajectory.jsonl``, gzipped or not, as the
ACS ``TrajectoryRecorder`` writes them: ``docs/trajectory_log.md``) and
prints the table entries the measurement gives, with what it measured them
over; ``--json`` writes the per-run figures too. Run from ``stl_driver/``
with the stl_driver package importable (``prediction`` calls its core)::

    python tools/measure_errors.py position  RUN_DIR/runs/*/*.trajectory.jsonl
    python tools/measure_errors.py prediction RUN_DIR/runs/*/*.trajectory.jsonl
    python tools/measure_errors.py accel --campaign RUN_DIR
    python tools/measure_errors.py latency RUN_DIR/runs

A file is named on the command line or found under a directory given
(recursively). The logs of every run of a campaign are what a table entry is
measured over: the value is the largest over them.
"""

from __future__ import annotations

import argparse
import bisect
import glob
import gzip
import json
import math
import os
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

#: The ego's roles in a log (``EGO_ROLES``).
EGO_ROLES = ("Ego", "ego", "hero")
#: A plan older than this when a tick reads it was not replaced on time (the
#: policy runs every 0.1 s, the simulator every 0.05 s): the tick is still
#: measured against it -- it is the plan the vehicle was following -- and
#: counted (``stale_ticks``).
STALE_PLAN_S = 0.25
#: CARLA ``z`` below which an actor is parked under the map, not on the road
#: (``autoware_carla_scenario.utils.clearance.HIDDEN_BELOW_M``): the runtime
#: does not report it to a policy.
HIDDEN_BELOW_M = -100.0
#: How far an actor moves between two ticks (0.05 s) for the move to be a
#: teleport (a ``SpawnAction`` bringing it in, a walk starting elsewhere),
#: not motion: 40 m/s.
TELEPORT_M = 2.0
#: The runtime's road ahead (``DriverConfig.route_horizon_m``,
#: ``route_resolution_m``) and how far it reports actors
#: (``actor_horizon_m``).
ROUTE_HORIZON_M = 80.0
ROUTE_RESOLUTION_M = 2.0
ACTOR_HORIZON_M = 150.0
#: The policy step: what a walker's velocity is measured over
#: (``WalkerVelocities``, at each observation build).
POLICY_STEP_S = 0.1
#: The prediction categories (``Actor`` in the core).
CATEGORIES = ("vehicle", "bicycle", "motorcycle", "pedestrian", "static")
#: The edges of the bins the prediction errors are counted in, for their
#: quantiles: every centimetre to 2 m, every 10 cm to 50 m.
BIN_EDGES = [i / 100.0 for i in range(201)] + [2.0 + i / 10.0 for i in range(1, 481)]


def _bin(value: float) -> int:
    return min(bisect.bisect_left(BIN_EDGES, value), len(BIN_EDGES) - 1)


def log_files(paths: Iterable[str]) -> list[str]:
    """Every trajectory log named or under a directory named, sorted."""
    found: list[str] = []
    for path in paths:
        if os.path.isdir(path):
            found += glob.glob(os.path.join(path, "**", "*.trajectory.jsonl*"), recursive=True)
        else:
            found += glob.glob(path)
    return sorted(set(found))


def records(path: str) -> Iterator[dict[str, Any]]:
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as stream:  # type: ignore[operator]
        for line in stream:
            if line.strip():
                yield json.loads(line)


def category(type_id: str) -> str:
    """The prediction category of a blueprint, as the policy tells them apart
    (`stl_driver.policy._actor`)."""
    from stl_driver.policy import CARLA_BICYCLE_BLUEPRINTS, CARLA_MOTORCYCLE_BLUEPRINTS

    if type_id.startswith("walker."):
        return "pedestrian"
    if type_id in CARLA_BICYCLE_BLUEPRINTS:
        return "bicycle"
    if type_id in CARLA_MOTORCYCLE_BLUEPRINTS:
        return "motorcycle"
    if type_id.startswith("static."):
        return "static"
    return "vehicle"


def ceil_mm(value: float) -> float:
    """``value`` rounded up to the millimetre: a table entry never below what
    was measured."""
    return math.ceil(value * 1000.0 - 1e-9) / 1000.0


# -- the run, as a log holds it ------------------------------------------------


class Run:
    """One log: its ego, its plans, every actor's track, the route."""

    def __init__(self, path: str) -> None:
        self.path = path
        self.ego: int | None = None
        self.ego_type: str | None = None
        self.ego_extent: tuple[float, float] = (0.0, 0.0)
        self.ego_center: tuple[float, float] = (0.0, 0.0)
        self.rear_axle_m = 0.0
        self.warmup_end_frame = -1
        self.types: dict[int, str] = {}
        self.extents: dict[int, tuple[float, float]] = {}
        self.centers: dict[int, tuple[float, float]] = {}
        #: (t, points) of each plan of the ego's, in time order.
        self.plans: list[tuple[float, list[list[float]]]] = []
        #: Whether each of `plans` was the fallback plan.
        self.plan_fallback: list[bool] = []
        #: id -> {t: (x, y, z, yaw_deg, vx, vy)}, CARLA's frame.
        self.tracks: dict[int, dict[float, tuple[float, ...]]] = defaultdict(dict)
        #: The tick times, in order.
        self.ticks: list[float] = []
        #: (t, accel [ax, ay, az]) of the ego's, and the plan in force at it.
        self.accels: list[tuple[float, list[float], dict[str, Any] | None, float, float]] = []
        #: (t, points) of each route record of the ego's.
        self.routes: list[tuple[float, list[list[float]]]] = []
        #: id -> [(t, pose)] of each prop record; id -> t gone.
        self.props: dict[int, list[tuple[float, list[float]]]] = defaultdict(list)
        self.props_gone: dict[int, float] = {}
        self._read()

    def _read(self) -> None:
        plan: dict[str, Any] | None = None
        for r in records(self.path):
            kind = r["type"]
            if kind == "actor":
                self.types[r["id"]] = r["type_id"]
                self.extents[r["id"]] = (r["extent"][0], r["extent"][1])
                self.centers[r["id"]] = (r["center"][0], r["center"][1])
                if r.get("role") in EGO_ROLES and self.ego is None:
                    self.ego = r["id"]
                    self.ego_type = r["type_id"]
                    self.ego_extent = self.extents[r["id"]]
                    self.ego_center = self.centers[r["id"]]
            elif kind == "rear_axle" and r["id"] == self.ego:
                self.rear_axle_m = float(r["offset"])
            elif kind == "warmup":
                self.warmup_end_frame = int(r["end_frame"])
            elif kind == "plan" and r.get("actor") == self.ego:
                plan = r
                if r.get("points"):
                    self.plans.append((float(r["t"]), r["points"]))
                    fallback = (r.get("debug_scalars") or {}).get("stl_fallback")
                    self.plan_fallback.append(bool(fallback))
            elif kind == "route" and r.get("actor") == self.ego:
                self.routes.append((float(r["t"]), r.get("points") or []))
            elif kind == "prop":
                self.types[r["id"]] = r["type_id"]
                self.extents[r["id"]] = (r["extent"][0], r["extent"][1])
                self.centers[r["id"]] = (r["center"][0], r["center"][1])
                self.props[r["id"]].append((float(r["t"]), r["pose"]))
            elif kind == "prop_gone":
                self.props_gone[r["id"]] = float(r["t"])
            elif kind == "tick":
                t = float(r["t"])
                self.ticks.append(t)
                for a in r["actors"]:
                    self.tracks[a[0]][t] = (a[1], a[2], a[3], a[6], a[7], a[8])
                accel = r.get("acceleration") or r.get("probe_accel") or {}
                ego = str(self.ego)
                if ego in accel and r["frame"] > self.warmup_end_frame:
                    row = next(a for a in r["actors"] if a[0] == self.ego)
                    self.accels.append((t, accel[ego], plan, row[6], math.hypot(row[7], row[8])))

    def plan_at(self, t: float) -> tuple[float, list[list[float]]] | None:
        """The ego's plan in force at ``t``: the latest made by then."""
        times = [p[0] for p in self.plans]
        i = bisect.bisect_right(times, t + 1e-9) - 1
        return self.plans[i] if i >= 0 else None

    def route_at(self, t: float) -> list[list[float]]:
        times = [r[0] for r in self.routes]
        i = bisect.bisect_right(times, t + 1e-9) - 1
        return self.routes[i][1] if i >= 0 else []


# -- position: the ego against its plan -----------------------------------------


def _plan_point(points: list[list[float]], dt: float) -> tuple[float, float, float] | None:
    """The plan's rear axle ``dt`` after it was made: ``(x, y, yaw_deg)``,
    interpolated between its points (``[dt, x, y, z, yaw]``)."""
    for a, b in zip(points, points[1:], strict=False):
        if a[0] <= dt <= b[0]:
            f = (dt - a[0]) / max(b[0] - a[0], 1e-9)
            yaw = a[4] + f * ((b[4] - a[4] + 180.0) % 360.0 - 180.0)
            return a[1] + f * (b[1] - a[1]), a[2] + f * (b[2] - a[2]), yaw
    return None


def position_errors(path: str) -> dict[str, Any] | None:
    """For every tick of the run, the ego's rear axle against the point of
    the plan in force at that tick's time: the difference across and along
    the plan's heading, its heading difference, and the most a corner of the
    ego's box stands outside the plan's box. No tick is left out: a plan
    that was not replaced on time is still the one in force
    (``stale_ticks``); only a tick before the first plan, or past the end
    of the one in force, has no planned box to stand outside, and those are
    counted (``unplanned_ticks``)."""
    run = Run(path)
    if run.ego is None or not run.plans:
        return None
    lateral = longitudinal = heading = corner = 0.0
    worst: dict[str, Any] = {}
    n = stale = unplanned = 0
    lag: dict[float, int] = defaultdict(int)
    corners: list[float] = []
    for t in run.ticks:
        if t not in run.tracks[run.ego]:
            continue
        plan = run.plan_at(t)
        point = None if plan is None else _plan_point(plan[1], t - plan[0])
        if plan is None or point is None:
            unplanned += 1
            continue
        dt = t - plan[0]
        stale += dt > STALE_PLAN_S
        x, y, _, yaw, _, _ = run.tracks[run.ego][t]
        h = math.radians(yaw)
        # The rear axle (base_link): the actor origin moved along its heading.
        ax, ay = x + run.rear_axle_m * math.cos(h), y + run.rear_axle_m * math.sin(h)
        px, py, pyaw = point
        ph = math.radians(pyaw)
        dx, dy = ax - px, ay - py
        lon = dx * math.cos(ph) + dy * math.sin(ph)
        lat = -dx * math.sin(ph) + dy * math.cos(ph)
        dpsi = (yaw - pyaw + 180.0) % 360.0 - 180.0
        # The ego's box as driven against the box the plan put it in.
        out = _box_outside(
            _box(ax, ay, h, run.ego_center[0] - run.rear_axle_m, run.ego_center[1], run.ego_extent),
            (px, py, ph, run.ego_center[0] - run.rear_axle_m, run.ego_center[1], run.ego_extent),
        )
        n += 1
        lag[round(dt, 2)] += 1
        if abs(lat) > lateral:
            lateral = abs(lat)
            worst["lateral"] = {"t": t, "dt": round(dt, 3), "m": round(lat, 4)}
        if abs(lon) > longitudinal:
            longitudinal = abs(lon)
            worst["longitudinal"] = {"t": t, "dt": round(dt, 3), "m": round(lon, 4)}
        heading = max(heading, abs(dpsi))
        corners.append(out)
        if out > corner:
            corner = out
            worst["corner"] = {
                "t": t,
                "dt": round(dt, 3),
                "m": round(out, 4),
                "speed_mps": round(math.hypot(*run.tracks[run.ego][t][4:6]), 2),
                "heading_deg": round(dpsi, 3),
            }
    if not n:
        return None
    return {
        "run": path,
        "vehicle": run.ego_type,
        "ticks": n,
        "stale_ticks": stale,
        "unplanned_ticks": unplanned,
        "plan_age_s": dict(sorted(lag.items())),
        "lateral_m": lateral,
        "longitudinal_m": longitudinal,
        "heading_deg": heading,
        "corner_m": corner,
        # Counts of ticks by corner error, in centimetre bins.
        "corner_cm": dict(sorted(Counter(math.ceil(c * 100.0) for c in corners).items())),
        "worst": worst,
    }


def _moved(x: float, y: float, c: float, s: float, cx: float, cy: float) -> tuple[float, float]:
    """``(x, y)`` moved by ``(cx, cy)`` in the frame turned to the heading
    whose cosine and sine are ``c`` and ``s``: a box's centre from its
    reference point."""
    return x + cx * c - cy * s, y + cx * s + cy * c


def _box(
    x: float, y: float, h: float, cx: float, cy: float, extent: tuple[float, float]
) -> list[tuple[float, float]]:
    """The corners of a box whose reference point is at ``(x, y)`` heading
    ``h``, its centre ``(cx, cy)`` from it in its own frame."""
    c, s = math.cos(h), math.sin(h)
    ox, oy = _moved(x, y, c, s, cx, cy)
    return [
        (ox + i * extent[0] * c - j * extent[1] * s, oy + i * extent[0] * s + j * extent[1] * c)
        for i, j in ((1, 1), (1, -1), (-1, -1), (-1, 1))
    ]


def _box_outside(
    corners: list[tuple[float, float]],
    box: tuple[float, float, float, float, float, tuple[float, float]],
) -> float:
    """The most any of ``corners`` stands outside ``box`` (reference point,
    heading, centre offset, half extents), m; 0 inside."""
    x, y, h, cx, cy, extent = box
    c, s = math.cos(h), math.sin(h)
    ox, oy = _moved(x, y, c, s, cx, cy)
    out = 0.0
    for px, py in corners:
        dx, dy = px - ox, py - oy
        u, v = dx * c + dy * s, -dx * s + dy * c
        out = max(out, math.hypot(max(abs(u) - extent[0], 0.0), max(abs(v) - extent[1], 0.0)))
    return out


def summarise_position(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_vehicle: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_vehicle[r["vehicle"]].append(r)
    table = {}
    for vehicle, runs in sorted(by_vehicle.items()):
        worst_corner = max(runs, key=lambda r: r["corner_m"])
        bins: Counter[int] = Counter()
        for r in runs:
            bins.update({int(k): v for k, v in r["corner_cm"].items()})
        total = sum(bins.values())
        quantiles = {}
        for q in (0.5, 0.99, 0.999, 0.9999):
            seen = 0
            for cm in sorted(bins):
                seen += bins[cm]
                if seen >= q * total:
                    quantiles[str(q)] = cm / 100.0
                    break
        lat = max(runs, key=lambda r: r["lateral_m"])
        lon = max(runs, key=lambda r: r["longitudinal_m"])
        lags: dict[float, int] = defaultdict(int)
        for r in runs:
            for k, v in r["plan_age_s"].items():
                lags[k] += v
        table[vehicle] = {
            "entry": (ceil_mm(lat["lateral_m"]), ceil_mm(lon["longitudinal_m"])),
            "runs": len(runs),
            "ticks": sum(r["ticks"] for r in runs),
            "stale_ticks": sum(r.get("stale_ticks", 0) for r in runs),
            "unplanned_ticks": sum(r.get("unplanned_ticks", 0) for r in runs),
            "plan_age_s": dict(sorted(lags.items())),
            "worst_lateral": {"run": lat["run"], **lat["worst"]["lateral"]},
            "worst_longitudinal": {"run": lon["run"], **lon["worst"]["longitudinal"]},
            "heading_deg_max": round(max(r["heading_deg"] for r in runs), 3),
            # The ego's tracking error as collision_free takes it
            # (`Limits.ego_tracking_error_m`): the most a corner of the box as
            # driven stood outside the box the plan put it in.
            "corner_entry": ceil_mm(worst_corner["corner_m"]),
            "corner_quantiles_m": quantiles,
            "worst_corner": {"run": worst_corner["run"], **worst_corner["worst"]["corner"]},
        }
    return table


# -- prediction: an actor against the driver's prediction of it -------------------


def _local(x: float, y: float) -> tuple[float, float]:
    """CARLA's (left-handed) frame to the local (right-handed) frame the
    runtime reports to a policy in: ``y`` flipped."""
    return x, -y


def _quat(yaw: float) -> list[float]:
    return [0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)]


def _box_centre(
    track: tuple[float, ...], center: tuple[float, float]
) -> tuple[float, float, float]:
    """An actor's box centre and heading in the local frame, as the runtime
    reports it (`CarlaRenderer._candidates`): the origin plus the box's offset
    turned by the yaw."""
    x, y, _, yaw_deg = track[:4]
    h = math.radians(yaw_deg)
    bx, by = _moved(x, y, math.cos(h), math.sin(h), center[0], center[1])
    lx, ly = _local(bx, by)
    return lx, ly, -h


def _route_ahead(route: list[list[float]], rig: tuple[float, float]) -> list[list[float]] | None:
    """The road ahead the runtime sends from ``rig`` (local frame) along the
    route line (`_along_the_route_line`): its points from level with the rig
    for `ROUTE_HORIZON_M`, every `ROUTE_RESOLUTION_M`; past the line's end,
    straight on (the runtime walks the lane on; the table runs straight on
    past its last point the same way)."""
    pts = [_local(p[0], p[1]) for p in route]
    if len(pts) < 2:
        return None
    arc = [0.0]
    for a, b in zip(pts, pts[1:], strict=False):
        arc.append(arc[-1] + math.dist(a, b))
    d, i, f = _nearest_on(pts, rig)
    here = arc[i] + f * (arc[i + 1] - arc[i]) if d < math.inf else 0.0
    out = []
    s = here
    while s <= here + ROUTE_HORIZON_M + 1e-9:
        out.append(_along(pts, arc, s))
        s += ROUTE_RESOLUTION_M
    return [[p[0], p[1], 0.0] for p in out]


def _nearest_on(
    polyline: Sequence[Sequence[float]], point: Sequence[float]
) -> tuple[float, int, float]:
    """The point of ``polyline`` nearest ``point``: how far it is, the
    segment it is on (the first, of equally near ones) and how far along it,
    a share; ``(inf, 0, 0.0)`` with no segment."""
    best = (math.inf, 0, 0.0)
    for i, (a, b) in enumerate(zip(polyline, polyline[1:], strict=False)):
        seg = (b[0] - a[0], b[1] - a[1])
        l2 = seg[0] ** 2 + seg[1] ** 2
        f = 0.0 if l2 < 1e-12 else ((point[0] - a[0]) * seg[0] + (point[1] - a[1]) * seg[1]) / l2
        f = min(max(f, 0.0), 1.0)
        d = math.dist(point, (a[0] + f * seg[0], a[1] + f * seg[1]))
        if d < best[0]:
            best = (d, i, f)
    return best


def _along(pts: list[tuple[float, float]], arc: list[float], s: float) -> tuple[float, float]:
    if s >= arc[-1]:
        a, b = pts[-2], pts[-1]
        length = max(math.dist(a, b), 1e-9)
        over = s - arc[-1]
        return b[0] + over * (b[0] - a[0]) / length, b[1] + over * (b[1] - a[1]) / length
    i = max(bisect.bisect_right(arc, s) - 1, 0)
    f = (s - arc[i]) / max(arc[i + 1] - arc[i], 1e-9)
    return (
        pts[i][0] + f * (pts[i + 1][0] - pts[i][0]),
        pts[i][1] + f * (pts[i + 1][1] - pts[i][1]),
    )


def _to_rig(anchor: tuple[float, float, float], x: float, y: float) -> tuple[float, float]:
    ax, ay, ah = anchor
    dx, dy = x - ax, y - ay
    c, s = math.cos(ah), math.sin(ah)
    return dx * c + dy * s, -dx * s + dy * c


def prediction_errors(args: tuple[str, str]) -> dict[str, Any]:
    """For every plan of the ego's: every other actor as the runtime reported
    it then, predicted by the driver's own model (`_core.predict_actor_boxes`)
    to each row of the horizon, against where its box was at that row's
    time: the most a corner of the true box stands outside the predicted box.
    By category, the largest at each row; and what was left out, by reason."""
    path, config_json = args
    from stl_driver import _core

    config = json.loads(config_json)
    n_steps = config["horizon"]["n_steps"]
    step_s = config["horizon"]["step_s"]
    run = Run(path)
    envelope: dict[str, list[float]] = {c: [0.0] * n_steps for c in CATEGORIES}
    worst: dict[str, list[Any]] = {c: [None] * n_steps for c in CATEGORIES}
    samples: dict[str, int] = defaultdict(int)
    skipped: dict[str, int] = defaultdict(int)
    #: (category, in reach of the lane, row) -> {bin: count}
    counts: dict[str, dict[int, int]] = defaultdict(lambda: defaultdict(int))
    lane_reach = _lane_reach(config)
    result = {
        "run": path,
        "envelope": envelope,
        "samples": samples,
        "skipped": skipped,
        "worst": worst,
        "counts": counts,
    }
    if run.ego is None or not run.plans:
        skipped["no ego plan"] += 1
        return result
    ticks = run.ticks
    # First tick each actor is on the road (not hidden), and its teleports.
    appeared: dict[int, float] = {}
    jumps: dict[int, list[float]] = defaultdict(list)
    for aid, track in run.tracks.items():
        if aid == run.ego:
            continue
        before = None
        for t in sorted(track):
            x, y, z = track[t][:3]
            if z < HIDDEN_BELOW_M:
                before = None
                appeared.pop(aid, None)
                continue
            appeared.setdefault(aid, t)
            if before is not None and math.dist(before, (x, y)) > TELEPORT_M:
                jumps[aid].append(t)
            before = (x, y)

    def nearest_tick(t: float) -> float | None:
        i = bisect.bisect_left(ticks, t - 1e-6)
        if i < len(ticks) and abs(ticks[i] - t) < 1e-6:
            return ticks[i]
        return None

    for t0, _points in run.plans:
        tick0 = nearest_tick(t0)
        if tick0 is None or tick0 not in run.tracks[run.ego]:
            skipped["no tick at the plan"] += 1
            continue
        ex, ey, _, eyaw = run.tracks[run.ego][tick0][:4]
        h = math.radians(eyaw)
        rx, ry = _local(ex + run.rear_axle_m * math.cos(h), ey + run.rear_axle_m * math.sin(h))
        anchor = (rx, ry, -h)
        route = run.route_at(t0)
        ahead = _route_ahead(route, (rx, ry)) if route else None
        if ahead is None:
            skipped["no route"] += 1
            continue
        route_rig = [[*_to_rig(anchor, p[0], p[1]), 0.0] for p in ahead]
        actors: list[dict[str, Any]] = []
        observed: list[tuple[int, str]] = []
        for aid, track in run.tracks.items():
            if aid == run.ego or tick0 not in track or aid not in run.types:
                continue
            x, y, z, _, vx, vy = track[tick0]
            if z < HIDDEN_BELOW_M:
                continue
            first = appeared.get(aid)
            if first is None or t0 - first < POLICY_STEP_S - 1e-6:
                skipped["just spawned or brought in"] += 1
                continue
            if any(0.0 <= t0 - j < POLICY_STEP_S + 1e-6 for j in jumps.get(aid, ())):
                skipped["just teleported"] += 1
                continue
            cx, cy, yaw = _box_centre(track[tick0], run.centers[aid])
            if math.dist((cx, cy), (rx, ry)) > ACTOR_HORIZON_M:
                continue
            kind = category(run.types[aid])
            if kind == "pedestrian":
                # Measured over the policy step, as the runtime measures a
                # walker's (CARLA reports 0 for one walking on its controller).
                back = nearest_tick(t0 - POLICY_STEP_S)
                if back is None or back not in track:
                    skipped["walker without a step to measure over"] += 1
                    continue
                px, py = track[back][:2]
                vlx, vly = _local((x - px) / POLICY_STEP_S, (y - py) / POLICY_STEP_S)
            else:
                vlx, vly = _local(vx, vy)
            ext = run.extents[aid]
            actors.append(
                {
                    "pose": {"position": [cx, cy, 0.0], "quat_xyzw": _quat(yaw)},
                    "velocity_mps": [vlx, vly, 0.0],
                    "size_m": [2.0 * ext[0], 2.0 * ext[1]],
                }
            )
            observed.append((aid, kind))
        props = _props_at(run, t0)
        for aid, pose in props:
            cx, cy, yaw = _box_centre((pose[0], pose[1], pose[2], pose[5]), run.centers[aid])
            if math.dist((cx, cy), (rx, ry)) > ACTOR_HORIZON_M:
                continue
            ext = run.extents[aid]
            actors.append(
                {
                    "pose": {"position": [cx, cy, 0.0], "quat_xyzw": _quat(yaw)},
                    "velocity_mps": [0.0, 0.0, 0.0],
                    "size_m": [2.0 * ext[0], 2.0 * ext[1]],
                }
            )
            observed.append((aid, "static"))
        if not actors:
            continue
        predicted = json.loads(
            _core.predict_actor_boxes(
                config_json,
                json.dumps(route_rig),
                json.dumps({"position": [rx, ry, 0.0], "quat_xyzw": _quat(-h)}),
                json.dumps(actors),
            )
        )
        # Each actor's nearest approach to the route over the horizon.
        predicted["offsets"] = [
            min(_offset(route_rig, row[a]) for row in predicted["centres"])
            for a in range(len(actors))
        ]
        for k in range(n_steps):
            t = t0 + (k + 1) * step_s
            tick = nearest_tick(t)
            for a, (aid, kind) in enumerate(observed):
                if kind == "static":
                    truth = _prop_pose_at(run, aid, t)
                    if tick is None:
                        skipped["the run ended within the horizon"] += 1
                        continue
                    if truth is None:
                        skipped["gone within the horizon"] += 1
                        continue
                    track_t: tuple[float, ...] = (truth[0], truth[1], truth[2], truth[5])
                else:
                    if tick is None:
                        skipped["the run ended within the horizon"] += 1
                        continue
                    if tick not in run.tracks[aid]:
                        skipped["gone within the horizon"] += 1
                        continue
                    track_t = run.tracks[aid][tick]
                    if track_t[2] < HIDDEN_BELOW_M:
                        skipped["hidden within the horizon"] += 1
                        continue
                    if any(t0 < j <= t + 1e-6 for j in jumps.get(aid, ())):
                        skipped["teleported within the horizon"] += 1
                        continue
                tx, ty, tyaw = _box_centre(track_t, run.centers[aid])
                ext = run.extents[aid]
                cx, cy = predicted["centres"][k][a]
                hx, hy = predicted["headings"][k][a]
                ph = math.atan2(hy, hx)
                # Both in the rig frame.
                qx, qy = _to_rig(anchor, tx, ty)
                corners = _box(qx, qy, tyaw - anchor[2], 0.0, 0.0, ext)
                out = _box_outside(corners, (cx, cy, ph, 0.0, 0.0, ext))
                samples[kind] += 1
                near = abs(predicted["offsets"][a]) <= lane_reach + math.hypot(*ext)
                counts[f"{kind}|{'lane' if near else 'any'}|{k}"][_bin(out)] += 1
                if out > envelope[kind][k]:
                    envelope[kind][k] = out
                    worst[kind][k] = {
                        "t": round(t0, 3),
                        "id": aid,
                        "type_id": run.types[aid],
                        "m": round(out, 4),
                    }
    result["samples"] = dict(samples)
    result["skipped"] = dict(skipped)
    result["counts"] = {key: dict(c) for key, c in counts.items()}
    return result


def _lane_reach(config: dict[str, Any]) -> float:
    """How near the route a predicted actor's discs come for the driver to
    keep it for ``collision_free`` (`drop_traffic_out_of_lane`), less the
    actor's own disc radius: the lane's half width, the ego's disc radius and
    the clearance."""
    limits = config["limits"]
    half_length, half_width = limits["ego_length_m"] / 2.0, limits["ego_width_m"] / 2.0
    return (
        limits["lane_half_width_m"]
        + math.hypot(min(half_length, half_width), half_width)
        + limits["collision_margin_m"]
    )


def _offset(route: list[list[float]], point: list[float]) -> float:
    """How far ``point`` is from the polyline ``route``."""
    return _nearest_on(route, point)[0]


def _props_at(run: Run, t: float) -> list[tuple[int, list[float]]]:
    out = []
    for aid in run.props:
        pose = _prop_pose_at(run, aid, t)
        if pose is not None and pose[2] >= HIDDEN_BELOW_M:
            out.append((aid, pose))
    return out


def _prop_pose_at(run: Run, aid: int, t: float) -> list[float] | None:
    """A prop's pose at ``t``: its last ``prop`` record by then; ``None``
    before its first or once it is gone."""
    if aid in run.props_gone and run.props_gone[aid] <= t + 1e-9:
        return None
    pose = None
    for when, p in run.props[aid]:
        if when <= t + 1e-9:
            pose = p
    return pose


def summarise_prediction(rows: list[dict[str, Any]], step_s: float) -> dict[str, Any]:
    n_steps = len(next(iter(rows[0]["envelope"].values())))
    envelope = {c: [0.0] * n_steps for c in CATEGORIES}
    worst: dict[str, list[Any]] = {c: [None] * n_steps for c in CATEGORIES}
    samples: dict[str, int] = defaultdict(int)
    skipped: dict[str, int] = defaultdict(int)
    for r in rows:
        for c in CATEGORIES:
            for k, v in enumerate(r["envelope"][c]):
                if v > envelope[c][k]:
                    envelope[c][k] = v
                    worst[c][k] = {"run": r["run"], **r["worst"][c][k]}
        for c, n in r["samples"].items():
            samples[c] += n
        for why, n in r["skipped"].items():
            skipped[why] += n
    counts: dict[str, dict[int, int]] = defaultdict(lambda: defaultdict(int))
    for r in rows:
        for key, c in r["counts"].items():
            for b, n in c.items():
                counts[key][int(b)] += n
    quantiles: dict[str, Any] = {}
    for c in CATEGORIES:
        for where in ("lane", "all"):
            rowsq = []
            for k in range(n_steps):
                merged: dict[int, int] = defaultdict(int)
                for w in ("lane",) if where == "lane" else ("lane", "any"):
                    for b, n in counts.get(f"{c}|{w}|{k}", {}).items():
                        merged[b] += n
                total = sum(merged.values())
                if not total:
                    rowsq.append(None)
                    continue
                q = {}
                for p in (0.5, 0.99, 0.999, 1.0):
                    seen = 0
                    for b in sorted(merged):
                        seen += merged[b]
                        if seen >= p * total:
                            q[str(p)] = BIN_EDGES[b]
                            break
                rowsq.append(q)
            quantiles[f"{c}|{where}"] = rowsq
    return {
        "step_s": step_s,
        "entry": {c: tuple(ceil_mm(v) for v in envelope[c]) for c in CATEGORIES if samples[c]},
        "unmeasured": [c for c in CATEGORIES if not samples[c]],
        "runs": len(rows),
        "samples": dict(samples),
        "skipped": dict(skipped),
        "worst": {c: worst[c] for c in CATEGORIES if samples[c]},
        #: Upper bin edges of the quantiles, by category, over every actor
        #: ("all") and over those the driver keeps for collision_free
        #: ("lane"), at each row.
        "quantiles": quantiles,
    }


# -- accel: the ego's acceleration against the plan's bounds --------------------

#: The ticks a 0.5 s persistence spans at 0.05 s a tick.
PERSISTENCE_TICKS = 11

#: The decimals the trajectory log keeps an actor's state to -- the ego's
#: acceleration components and its yaw in degrees
#: (``TrajectoryRecorder._state_value``: to the thousandth).
LOGGED_DECIMALS = 3


def logged_along_bound(ax: float, ay: float, yaw_deg: float) -> float:
    """How far the acceleration along the heading, read from a log that keeps
    ``ax``, ``ay`` and the yaw to `LOGGED_DECIMALS`, may lie from the value
    the run's conditions read (the same CARLA acceleration, unrounded).

    Each logged value is within half a unit ``h`` in its last place of the
    true one (``h_yaw`` for the yaw, in radians); ``ax cos(yaw) + ay
    sin(yaw)`` then moves by at most ``h (|cos| + |sin| + 2 h_yaw) +
    |ay cos - ax sin| h_yaw + (|ax| + |ay|) h_yaw² / 2`` (the heading's
    cosine and sine each move by at most ``h_yaw``, and by their second order
    along themselves).
    A band read to less than that is finer than the log: a run it clears by
    less can still have broken the requirement it is meant to keep."""
    half = 0.5 * 10.0**-LOGGED_DECIMALS
    yaw = math.radians(yaw_deg)
    c, s = math.cos(yaw), math.sin(yaw)
    turn = math.radians(half)
    return (
        half * (abs(c) + abs(s) + 2.0 * turn)
        + abs(ay * c - ax * s) * turn
        + (abs(ax) + abs(ay)) * turn * turn / 2.0
    )


def accel_errors(args: tuple[str, float, float, float | None]) -> dict[str, Any] | None:
    """Per run, the most the acceleration CARLA reports (the ``acceleration``
    field of the ego's ticks, or ``probe_accel``, as earlier recorders named
    it), along the heading flattened to the ground, stayed above the plan's
    ceiling (below its floor) for 0.5 s on end -- the rolling minimum
    (maximum) over the `PERSISTENCE_TICKS` ticks it spans -- leaving out the
    windows where a plan in force was the fallback plan or itself broke
    ``comfort``. Each tick's value is taken at the far end of what the log's
    rounding allows (`logged_along_bound`): above the ceiling it is read as
    high as it may have been, below the floor as low, so the band measured
    keeps the requirement on the unrounded acceleration the run's
    conditions check. The plan's ceiling is ``max_accel - band``, its floor
    ``-(max_decel - band)`` (`Limits.plan_accel_envelope`), with the limits
    and the band the run was driven with: where its settings gave none, its
    vehicle's (``ACCEL_TRACKING_ERROR_MPS2``, what a session drives it by)."""
    import numpy as np

    from stl_driver.config import ACCEL_TRACKING_ERROR_MPS2

    path, max_accel, max_decel, band = args
    run = Run(path)
    if run.ego is None or len(run.accels) < PERSISTENCE_TICKS:
        return None
    if band is None:
        band = ACCEL_TRACKING_ERROR_MPS2.get(run.ego_type)
        if band is None:
            raise SystemExit(
                f"{path}: {run.ego_type} has no accel_tracking_error_mps2 measured and the "
                "run's settings give none: give --band, the one it was driven with"
            )
    top, floor = max_accel - band, -(max_decel - band)
    high = []
    low = []
    keeps = []
    for _t, (ax, ay, _az), plan, yaw_deg, _v in run.accels:
        yaw = math.radians(yaw_deg)
        along = ax * math.cos(yaw) + ay * math.sin(yaw)
        slack = logged_along_bound(ax, ay, yaw_deg)
        high.append(along + slack)
        low.append(along - slack)
        scalars = (plan or {}).get("debug_scalars", {})
        kept = scalars.get("stl_rule_comfort", 1.0) >= 0.0 and not scalars.get("stl_fallback")
        keeps.append(kept)
    windows = np.lib.stride_tricks.sliding_window_view
    kept = windows(np.array(keeps), PERSISTENCE_TICKS).all(1)
    held_up = np.where(kept, windows(np.array(high), PERSISTENCE_TICKS).min(1), -np.inf)
    held_dn = np.where(kept, windows(np.array(low), PERSISTENCE_TICKS).max(1), np.inf)
    return {
        "run": path,
        "vehicle": run.ego_type,
        "max_accel_mps2": max_accel,
        "max_decel_mps2": max_decel,
        "band_mps2": band,
        "over_ceiling_mps2": float(held_up.max() - top),
        "under_floor_mps2": float(floor - held_dn.min()),
    }


def _campaign_limits(campaign: str) -> dict[str, tuple[float, float, float | None]]:
    """Each run's ``(max_accel, max_decel, band)``, from a
    campaign's directory: ``campaign.json`` names the shards, each shard's
    ``batch_results.json`` the document each run is of, and
    ``driver_settings/<document>.yaml`` the driver settings it ran with; a
    limit none names is the core's default, a band none names the vehicle's
    (``None`` here, `accel_errors`): it has no default."""
    import yaml

    from stl_driver import config as stl_config

    defaults = stl_config._DEFAULTS["limits"]
    limits = {}
    for results in glob.glob(os.path.join(campaign, "runs", "*", "batch_results.json")):
        shard = Path(results).parent
        with open(results) as f:
            for r in json.load(f):
                doc = r["scenario"].split("/")[-1].split("#")[0]
                with open(os.path.join(campaign, "driver_settings", f"{doc}.yaml")) as g:
                    settings = yaml.safe_load(g) or {}
                lim = (settings.get("config") or settings).get("limits", {})
                limits[str(shard / f"{r['stem']}.trajectory.jsonl")] = (
                    lim.get("max_accel_mps2", defaults["max_accel_mps2"]),
                    lim.get("max_decel_mps2", defaults["max_decel_mps2"]),
                    lim.get("accel_tracking_error_mps2"),
                )
    return limits


def summarise_accel(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_vehicle: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_vehicle[r["vehicle"]].append(r)
    table = {}
    for vehicle, runs in sorted(by_vehicle.items()):
        up = [r for r in runs if r["over_ceiling_mps2"] > 0.0]
        dn = [r for r in runs if r["under_floor_mps2"] > 0.0]
        worst = max(runs, key=lambda r: max(r["over_ceiling_mps2"], r["under_floor_mps2"]))
        value = max(0.0, worst["over_ceiling_mps2"], worst["under_floor_mps2"])
        table[vehicle] = {
            "entry": ceil_mm(value),
            "runs": len(runs),
            "over_the_ceiling": len(up),
            "under_the_floor": len(dn),
            "worst": worst,
        }
    return table


# -- latency: from a plan's command to the ego's response -----------------------

#: The lags tried, s: every tick (0.05 s) from 0.2 s early to 1.5 s late
#: (early: should a log's plan times run late of its ticks, it shows).
LAGS_S = [k * 0.05 for k in range(-4, 31)]


def _commanded_accels(points: list[list[float]]) -> list[tuple[float, float]]:
    """The acceleration a plan commands along its first second, ``(time
    after the plan, m/s²)``: the change of speed between consecutive
    segments of its rows (a segment's speed is its length over its time,
    at its middle), at the time between their middles."""
    rows = [p for p in points if p[0] <= 1.0 + 1e-9]
    speeds = [
        (math.hypot(b[1] - a[1], b[2] - a[2]) / (b[0] - a[0]), 0.5 * (a[0] + b[0]))
        for a, b in zip(rows, rows[1:], strict=False)
        if b[0] > a[0]
    ]
    return [
        (0.5 * (ta + tb), (vb - va) / (tb - ta))
        for (va, ta), (vb, tb) in zip(speeds, speeds[1:], strict=False)
        if tb > ta
    ]


def _command_at(samples: list[tuple[float, float]], after_s: float) -> float:
    """`_commanded_accels` at ``after_s`` after its plan, linear between
    samples, held beyond them."""
    if after_s <= samples[0][0]:
        return samples[0][1]
    for (ta, a), (tb, b) in zip(samples, samples[1:], strict=False):
        if after_s <= tb:
            return a + (b - a) * (after_s - ta) / (tb - ta)
    return samples[-1][1]


def _ego_accels(run: Run) -> list[tuple[float, float, float]]:
    """``(t, acceleration along the heading, speed)`` at each of the ego's
    ticks after the warm-up: the acceleration CARLA reports where the log
    has it, otherwise the centred difference of the velocity along the
    heading over the ticks either side (a centred difference is late by
    nothing)."""
    if run.accels:
        out = []
        for t, (ax, ay, _az), _plan, yaw_deg, v in run.accels:
            yaw = math.radians(yaw_deg)
            out.append((t, ax * math.cos(yaw) + ay * math.sin(yaw), v))
        return out
    track = run.tracks.get(run.ego, {})
    times = sorted(track)
    out = []
    for a, b, c in zip(times, times[1:], times[2:], strict=False):
        yaw = math.radians(track[b][3])
        h = (math.cos(yaw), math.sin(yaw))
        va = track[a][4] * h[0] + track[a][5] * h[1]
        vc = track[c][4] * h[0] + track[c][5] * h[1]
        out.append((b, (vc - va) / (c - a), math.hypot(track[b][4], track[b][5])))
    return out


def latency_errors(path: str) -> dict[str, Any] | None:
    """Per run, how well the acceleration CARLA reports along the ego's
    heading follows the acceleration its plans command
    (`_commanded_accels`, from the plan in force, at the time into it) at each lag in
    `LAGS_S`: the sum of the squared difference over the ticks the ego is
    under way (above 1 m/s, where a commanded change of speed is one the
    vehicle can make -- at rest a plan's braking does nothing) and no plan
    in force was the fallback; and the period plans were made at."""
    run = Run(path)
    if run.ego is None or len(run.plans) < 2:
        return None
    commands = []
    for (t, points), fallback in zip(run.plans, run.plan_fallback, strict=True):
        samples = _commanded_accels(points)
        if samples:
            commands.append((t, samples, fallback))
    if len(commands) < 2:
        return None
    times = [c[0] for c in commands]
    sums = [0.0 for _ in LAGS_S]
    n = 0
    for t, along, v in _ego_accels(run):
        if v <= 1.0:
            continue
        row = []
        for lag in LAGS_S:
            i = bisect.bisect_right(times, t - lag + 1e-9) - 1
            if i < 0 or commands[i][2]:
                break
            row.append((along - _command_at(commands[i][1], t - lag - commands[i][0])) ** 2)
        if len(row) < len(LAGS_S):
            continue
        for k, e in enumerate(row):
            sums[k] += e
        n += 1
    # Every plan of the ego's counts, a fallback one too: it is a plan the
    # ego answers, and the interval to the next is one a hazard can wait.
    planned = [t for t, _ in run.plans]
    gaps = [b - a for a, b in zip(planned, planned[1:], strict=False)]
    return {
        "run": path,
        "vehicle": run.ego_type,
        "ticks": n,
        "squared_error": sums,
        "plan_interval_max_s": max(gaps) if gaps else None,
    }


def summarise_latency(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """By vehicle, the lag that best fits its response to its plans' commands
    (`latency_errors`), refined between ticks on the parabola through the
    best and its neighbours, the longest interval between two of its plans in
    any run (every plan counted, a fallback one too: RSS needs the worst
    case), and the response time RSS reckons with. A hazard that appears
    between ticks is first seen at the next tick; seen just after a plan
    was made, it waits the interval for the plan that answers it, which the
    vehicle then responds to after the lag: the response time
    (`Limits.rss_response`) = the tick + the longest interval + the lag, not
    less than 0. The lag alone is the vehicle's (``ACTUATION_LAG_S``,
    ``Limits.actuation_lag_s``); a session reckons the rest from its own
    timing.

    A plan sets out from the acceleration the ego has (its jerk bound), so
    its command agrees with the response as it sets out whatever the lag:
    the fit is carried by how the commands change from plan to plan."""
    by_vehicle: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if r["ticks"]:
            by_vehicle[r["vehicle"]].append(r)
    table = {}
    for vehicle, runs in sorted(by_vehicle.items()):
        n = sum(r["ticks"] for r in runs)
        rms = [math.sqrt(sum(r["squared_error"][k] for r in runs) / n) for k in range(len(LAGS_S))]
        k = min(range(len(rms)), key=rms.__getitem__)
        lag = LAGS_S[k]
        if 0 < k < len(rms) - 1:
            a, b, c = rms[k - 1], rms[k], rms[k + 1]
            curve = a - 2 * b + c
            if curve > 0:
                lag += 0.5 * (a - c) / curve * (LAGS_S[1] - LAGS_S[0])
        tick = LAGS_S[1] - LAGS_S[0]
        period = max(r["plan_interval_max_s"] for r in runs if r["plan_interval_max_s"])
        table[vehicle] = {
            "lag_s": round(lag, 3),
            "plan_interval_max_s": round(period, 3),
            "entry": math.ceil((max(lag, 0.0) + period + tick) * 1000.0 - 1e-6) / 1000.0,
            "runs": len(runs),
            "ticks": n,
            "rms_by_lag_mps2": [round(e, 4) for e in rms],
        }
    return table


def _map(function: Any, items: list[Any], jobs: int) -> list[Any]:
    if jobs <= 1:
        return [function(i) for i in items]
    with ProcessPoolExecutor(jobs) as pool:
        return list(pool.map(function, items, chunksize=4))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="what", required=True)
    for name in ("position", "prediction", "accel", "latency"):
        p = sub.add_parser(name)
        p.add_argument("logs", nargs="*", help="trajectory logs, or directories of them")
        p.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
        p.add_argument("--json", help="write the summary and every run's figures here")
    sub.choices["accel"].add_argument(
        "--campaign",
        action="append",
        default=[],
        help="a campaign directory: its runs, with the limits each ran with",
    )
    for flag, help_ in (
        ("--max-accel", "the max_accel_mps2 the runs were driven with"),
        ("--max-decel", "the max_decel_mps2 the runs were driven with"),
        ("--band", "the accel_tracking_error_mps2 the runs were driven with"),
    ):
        sub.choices["accel"].add_argument(flag, type=float, help=help_)
    sub.choices["prediction"].add_argument(
        "--config", help="the driver settings (JSON mapping) the prediction is made under"
    )
    args = parser.parse_args(argv)

    if args.what == "position":
        rows = [r for r in _map(position_errors, log_files(args.logs), args.jobs) if r]
        summary: Any = summarise_position(rows)
        print("Rear axle's errors by vehicle (lateral_m, longitudinal_m):")
        for vehicle, s in summary.items():
            print(f'    "{vehicle}": {s["entry"]},  # {s["runs"]} runs, {s["ticks"]} ticks')
        print("EGO_TRACKING_ERROR_M entries (box corners):")
        for vehicle, s in summary.items():
            print(
                f'    "{vehicle}": {s["corner_entry"]},  # {s["runs"]} runs, {s["ticks"]} ticks '
                f'({s["stale_ticks"]} on a stale plan; {s["unplanned_ticks"]} with no plan)'
            )
    elif args.what == "prediction":
        from stl_driver import _core

        mapping = json.loads(args.config) if args.config else {}
        config_json = _core.config_from_mapping(json.dumps(mapping), None)
        step_s = json.loads(config_json)["horizon"]["step_s"]
        files = log_files(args.logs)
        rows = _map(prediction_errors, [(f, config_json) for f in files], args.jobs)
        summary = summarise_prediction(rows, step_s)
        print(f"PREDICTION_ERROR_M entries (rows every {step_s} s):")
        for c, values in summary["entry"].items():
            print(f'    "{c}": {values},  # {summary["samples"][c]} samples')
        print("unmeasured:", summary["unmeasured"], "skipped:", summary["skipped"])
    elif args.what == "latency":
        rows = [r for r in _map(latency_errors, log_files(args.logs), args.jobs) if r]
        summary = summarise_latency(rows)
        print(
            "ACTUATION_LAG_S entries (the lag of the response; the session's timing is not in it):"
        )
        for vehicle, s in summary.items():
            print(
                f'    "{vehicle}": {s["lag_s"]},  # {s["runs"]} runs, {s["ticks"]} ticks; '
                f'the response with these runs\' timing: tick + interval '
                f'{s["plan_interval_max_s"]} s + lag = {s["entry"]} s'
            )
    else:
        limits: dict[str, tuple[float, float, float | None]] = {}
        for campaign in args.campaign:
            limits.update(_campaign_limits(campaign))
        files = log_files(args.logs) or sorted(limits)
        items = []
        for log in files:
            given = limits.get(log.removesuffix(".gz"), (None, None, None))
            values = [
                v if v is not None else g
                for v, g in zip((args.max_accel, args.max_decel, args.band), given, strict=True)
            ]
            if None in values[:2]:
                parser.error(
                    f"{log}: the limits it was driven with are unknown: give --campaign, "
                    "or --max-accel, --max-decel and --band"
                )
            items.append((log, *values))
        rows = [r for r in _map(accel_errors, items, args.jobs) if r]
        summary = summarise_accel(rows)
        print("ACCEL_TRACKING_ERROR_MPS2 entries:")
        for vehicle, s in summary.items():
            print(
                f'    "{vehicle}": {s["entry"]},  # {s["runs"]} runs, '
                f'{s["over_the_ceiling"]} over the ceiling, {s["under_the_floor"]} under the floor'
            )
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"summary": summary, "runs": rows}, f, indent=1, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main())
