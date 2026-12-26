# SPDX-License-Identifier: Apache-2.0
"""The whole loop, over real gRPC, without a simulator.

Everything else in this suite tests a piece.  These tests drive the policy the
way the runtime does -- session start, observations, ``drive``, repeat -- and
judge it on where the vehicle ends up.

The stock ``FakeWorld`` reports no traffic lights and no actors, so two of the
most interesting rules would never fire against it.  The subclasses here inject
them.  Since an injected actor is not physically simulated, they assert on the
*ego's own trajectory* rather than on a collision counter that would read zero
either way.
"""

from __future__ import annotations

import functools

import numpy as np
import pytest
from carla_driver_interface.geometry import Pose
from carla_driver_interface.protocol import (
    AABB,
    CarlaActorState,
    CarlaRendererData,
    DynamicState,
    TrafficLightState,
    Vec3,
)
from carla_driver_interface.protocol import Pose as PoseProto
from carla_driver_interface.protocol import Quat as QuatProto

from stl_driver.policy import EgoPolicy, warmed_up_policy
from tests.fake_world import FakeWorld, Rollout, straight_then_curve_route

pytestmark = pytest.mark.slow


@functools.cache
def shared_policy() -> EgoPolicy:
    """One policy for the module, loaded as a runtime should load it; every
    session resets the per-rollout state, as it would for a runtime's
    scenarios."""
    return warmed_up_policy()


def run_rollout(world: FakeWorld | None = None, *, steps: int = 200) -> Rollout:
    """Serve the policy and drive one rollout against it."""
    return (world or FakeWorld()).run(shared_policy(), steps)


# ---------------------------------------------------------------------------
# The happy path
# ---------------------------------------------------------------------------


def test_it_drives_the_route_without_incident():
    rollout = run_rollout()

    assert not rollout.terminated_by_policy
    assert rollout.distance_travelled_m > 40.0
    assert rollout.route_completion > 0.5


def test_it_tracks_the_route_closely():
    """Lateral error against the route, measured by the loop rather than the policy."""
    assert run_rollout().max_route_error_m < 1.5


def test_it_keeps_below_the_reported_speed_limit():
    """`FakeWorld.speed_limit_mps` is what it publishes as the limit."""
    rollout = run_rollout(FakeWorld(speed_limit_mps=6.0))
    assert rollout.speeds.max() < 6.5


def test_it_pulls_away_from_a_standstill():
    """The anti-parking property, end to end rather than in one solve.

    Asserted as "clearly moving" rather than against a particular speed. The
    search degrades to fewer refinement steps when the machine is busy -- by
    design -- and plans a little more conservatively as a result, so a tight
    speed threshold here would be measuring the load on the test runner rather
    than the policy.
    """
    rollout = run_rollout(steps=80)
    speeds = rollout.speeds
    positions = rollout.positions
    assert speeds[0] < 0.5
    assert speeds[-20:].mean() > 1.5
    assert np.linalg.norm(positions[-1] - positions[0]) > 8.0


# ---------------------------------------------------------------------------
# Rules the stock fake world never exercises
# ---------------------------------------------------------------------------


class RedLightWorld(FakeWorld):
    """A fake world with a red light at a fixed station along the route.

    Stock ``FakeWorld`` always reports ``TRAFFIC_LIGHT_STATE_NONE``, so
    ``stop_on_red`` would never be evaluated against it.
    """

    def __init__(self, *args, light_station_m: float = 30.0, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.light_station_m = light_station_m

    def environment(self, pose: Pose, now_us: int) -> CarlaRendererData:
        data = super().environment(pose, now_us)
        travelled = float(np.linalg.norm(pose.position[:2] - self.route[0, :2]))
        remaining = self.light_station_m - travelled
        if remaining > 0.0:
            data.ego_traffic_light = TrafficLightState.TRAFFIC_LIGHT_STATE_RED
            data.ego_traffic_light_distance_m = remaining
        return data


class ObstacleWorld(FakeWorld):
    """A fake world with one stationary vehicle parked on the route.

    Not physically simulated, so the ego can drive through it -- which is
    exactly why the test asserts on where the ego stops instead.
    """

    def __init__(self, *args, obstacle_station_m: float = 35.0, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        index = int(np.searchsorted(self._arc, obstacle_station_m))
        self.obstacle_xy = self.route[min(index, len(self.route) - 1), :2]

    def environment(self, pose: Pose, now_us: int) -> CarlaRendererData:
        data = super().environment(pose, now_us)
        data.actors.append(
            CarlaActorState(
                track_id="parked",
                type_id="vehicle.tesla.model3",
                pose_local_to_aabb=PoseProto(
                    vec=Vec3(x=float(self.obstacle_xy[0]), y=float(self.obstacle_xy[1]), z=0.0),
                    quat=QuatProto(w=1.0, x=0.0, y=0.0, z=0.0),
                ),
                aabb=AABB(size_x=4.5, size_y=2.0, size_z=1.6),
                dynamic_state=DynamicState(linear_velocity=Vec3(x=0.0, y=0.0, z=0.0)),
            )
        )
        return data


def test_it_stops_for_a_red_light():
    """The ego must come to rest short of the line and stay there."""
    rollout = run_rollout(RedLightWorld(light_station_m=30.0), steps=220)
    positions = rollout.positions
    travelled = np.linalg.norm(positions - positions[0], axis=1)

    assert travelled.max() < 30.0  # never crossed the line
    assert rollout.speeds[-10:].mean() < 0.5  # and settled there


def test_it_stops_for_a_red_light_on_a_route_starting_ahead_of_it():
    """A route published from the actor's centre, 1.4 m ahead of the rig, as
    the runtime sends where no lane leads in (#1141).

    Planned from the route's start rather than from the ego, every plan began
    1.4 m ahead of it: each step carried the ego that far on, from rest, and
    it ran the light.
    """
    rollout = run_rollout(RedLightWorld(light_station_m=30.0, route_lead_m=1.4), steps=220)
    positions = rollout.positions
    travelled = np.linalg.norm(positions - positions[0], axis=1)

    assert travelled.max() < 30.0
    assert rollout.speeds[-10:].mean() < 0.5


class StopLineWorld(FakeWorld):
    """A light on a long straight, at a station measured along the route.

    Red from the start, or -- with ``red_with_room_m`` -- green until the
    first step at which the room left once the ego has stopped comfortably,
    the distance to the line less the policy's own `Limits.stop_room_m` for
    the ego's speed and acceleration, falls under ``red_with_room_m``. That
    puts the change where the policy cannot keep its full margin whatever
    speed the search happens to have settled at, which is what makes it a
    dilemma rather than an ordinary approach.
    """

    def __init__(
        self,
        *,
        light_station_m: float,
        red_with_room_m: float | None = None,
        state: TrafficLightState = TrafficLightState.TRAFFIC_LIGHT_STATE_RED,
        **kwargs,
    ) -> None:
        kwargs.setdefault("route", straight_then_curve_route(straight_m=150.0))
        super().__init__(**kwargs)
        self.light_station_m = light_station_m
        self.red_with_room_m = red_with_room_m
        self.state = state
        self.room_at_change_m: float | None = None
        self.speed_at_change_mps: float | None = None
        self._speed = self._accel = 0.0

    def _observe(self, stub, session, now_us, pose, speed, accel, station) -> None:
        self._speed, self._accel = speed, accel
        super()._observe(stub, session, now_us, pose, speed, accel, station)

    def environment(self, pose: Pose, now_us: int) -> CarlaRendererData:
        data = super().environment(pose, now_us)
        station, _ = self.station_of(pose.position[:2])
        remaining = self.light_station_m - station
        if self.red_with_room_m is not None and self.room_at_change_m is None:
            limits = shared_policy().config.limits
            room = remaining - limits.stop_room_m(self._speed, self._accel)
            if room >= self.red_with_room_m:
                data.ego_traffic_light = TrafficLightState.TRAFFIC_LIGHT_STATE_GREEN
                data.ego_traffic_light_distance_m = remaining
                return data
            self.room_at_change_m = room
            self.speed_at_change_mps = self._speed
        data.ego_traffic_light = self.state
        data.ego_traffic_light_distance_m = remaining
        return data


def _fallbacks_while(monkeypatch, world: FakeWorld, steps: int) -> tuple[Rollout, list[float]]:
    """Run ``world`` and record, per step, whether the emergency fallback drove."""
    policy = shared_policy()
    fallbacks: list[float] = []
    original = policy.drive

    def recording(ctx):
        result = original(ctx)
        fallbacks.append(result.debug_scalars.get("stl_fallback", 0.0))
        return result

    monkeypatch.setattr(policy, "drive", recording)
    return run_rollout(world, steps=steps), fallbacks


def _assert_stopped_at_the_margin(rollout: Rollout, light_station_m: float) -> None:
    """At rest, the rear axle within reach of ``line - stop_line_margin_m``.

    Never past it by more than a quarter metre, and short of it by no more
    than `liveness_stop_gap_m` -- the room `makes_progress` lets a vehicle at
    rest leave -- plus the same quarter metre.
    """
    limits = shared_policy().config.limits
    target = light_station_m - limits.stop_line_margin_m
    final = rollout.stations_m[-1]
    assert rollout.speeds[-10:].mean() < 0.1
    assert max(rollout.stations_m) <= target + 0.25, (max(rollout.stations_m), target)
    assert final >= target - limits.liveness_stop_gap_m - 0.25, (final, target)


def test_it_stops_at_the_margin_on_approach():
    """The stop station must not slide forward as the vehicle closes in (#1147).

    Within two margins of the line the margin used to be half the distance
    left, so every metre crept moved the stop half a metre on: a red light
    30 m ahead stopped the rear axle at 28.1 m rather than 26 m -- the front
    bumper, 3.75 m ahead of it, nearly two metres over the line.
    """
    rollout = run_rollout(RedLightWorld(light_station_m=30.0), steps=220)
    _assert_stopped_at_the_margin(rollout, 30.0)


def test_it_stops_at_the_margin_from_cruising_speed():
    world = StopLineWorld(light_station_m=70.0, speed_limit_mps=8.0)
    rollout = run_rollout(world, steps=260)
    assert rollout.speeds.max() > 6.0  # it was at speed when it braked
    _assert_stopped_at_the_margin(rollout, 70.0)


def test_it_stays_at_the_margin_from_rest():
    """At rest eight metres out, there is four metres to cover and no more."""
    world = StopLineWorld(light_station_m=8.0)
    rollout = run_rollout(world, steps=120)
    _assert_stopped_at_the_margin(rollout, 8.0)


def test_a_light_turning_red_inside_the_margin_leaves_a_feasible_stop(monkeypatch):
    """A light that turns red where the full margin is out of reach.

    The vehicle can still stop comfortably short of the line, just not a full
    margin short of it, so the stop station has to come forward to where a
    comfortable stop ends. Asking for the whole margin -- or, as the halving
    rule did, for whatever half the distance happened to leave -- made every
    candidate violate `stop_on_red` and handed the step to the emergency
    fallback on a perfectly stoppable approach.
    """
    world = StopLineWorld(light_station_m=80.0, red_with_room_m=2.0, speed_limit_mps=8.0)
    rollout, fallbacks = _fallbacks_while(monkeypatch, world, steps=240)

    assert world.speed_at_change_mps is not None and world.speed_at_change_mps > 6.0
    assert 0.0 <= world.room_at_change_m < shared_policy().config.limits.stop_line_margin_m
    assert sum(fallbacks) == 0.0
    assert max(rollout.stations_m) < 80.0  # the rear axle never reached the line
    assert rollout.speeds[-10:].mean() < 0.1


def test_it_stops_behind_a_parked_vehicle():
    """Stopping is judged by where the ego ends up, not by a collision count.

    The obstacle is injected into the observation stream but not into the
    fake world, so nothing would stop the ego driving through it -- which
    makes the ego's own trajectory the only honest evidence.
    """
    world = ObstacleWorld(obstacle_station_m=35.0)
    rollout = run_rollout(world, steps=220)
    closest = np.linalg.norm(rollout.positions - world.obstacle_xy, axis=1).min()

    # Ego discs reach 3.5 m ahead of the rear axle and the parked car is
    # 4.5 m long, so stopping cleanly leaves several metres between origins.
    assert closest > 3.0
    assert rollout.speeds[-10:].mean() < 1.5


def test_a_green_light_does_not_stop_it():
    """The control for `test_it_stops_for_a_red_light`."""

    class GreenLightWorld(FakeWorld):
        def environment(self, pose: Pose, now_us: int) -> CarlaRendererData:
            data = super().environment(pose, now_us)
            data.ego_traffic_light = TrafficLightState.TRAFFIC_LIGHT_STATE_GREEN
            data.ego_traffic_light_distance_m = 20.0
            return data

    rollout = run_rollout(GreenLightWorld(), steps=200)
    positions = rollout.positions
    assert np.linalg.norm(positions - positions[0], axis=1).max() > 40.0


# ---------------------------------------------------------------------------
# What the policy reports
# ---------------------------------------------------------------------------


def test_the_policy_reports_a_rule_breakdown_every_step(monkeypatch):
    """The debug channel is the thing that makes behaviour explainable."""
    policy = shared_policy()
    seen: list[dict[str, float]] = []
    original = policy.drive

    def recording(ctx):
        result = original(ctx)
        seen.append(dict(result.debug_scalars))
        return result

    monkeypatch.setattr(policy, "drive", recording)
    run_rollout(steps=40)

    assert seen
    # Once the route arrives, every rule is reported.
    with_rules = [scalars for scalars in seen if "stl_robustness" in scalars]
    assert with_rules
    for name in policy.rules.names:
        assert all(f"stl_rule_{name}" in scalars for scalars in with_rules)


def test_the_fallback_is_not_needed_on_an_ordinary_rollout(monkeypatch):
    """If this starts failing, the specification has become unsatisfiable."""
    policy = shared_policy()
    fallbacks: list[float] = []
    original = policy.drive

    def recording(ctx):
        result = original(ctx)
        fallbacks.append(result.debug_scalars.get("stl_fallback", 0.0))
        return result

    monkeypatch.setattr(policy, "drive", recording)
    run_rollout(steps=150)
    assert sum(fallbacks) == 0.0


def test_an_actor_with_a_non_finite_reading_does_not_end_the_rollout():
    """One actor's NaN used to fail every drive call over the RPC (#3626).

    It is dropped instead and the rest of the scene is still driven by: the
    parked car stops the ego as it does without the broken actor beside it.
    """

    class BrokenActorWorld(ObstacleWorld):
        def environment(self, pose: Pose, now_us: int) -> CarlaRendererData:
            data = super().environment(pose, now_us)
            data.actors.append(
                CarlaActorState(
                    track_id="broken",
                    type_id="walker.pedestrian.0001",
                    pose_local_to_aabb=PoseProto(
                        vec=Vec3(x=float("nan"), y=0.0, z=0.0),
                        quat=QuatProto(w=1.0, x=0.0, y=0.0, z=0.0),
                    ),
                    aabb=AABB(size_x=0.5, size_y=0.5, size_z=1.8),
                    dynamic_state=DynamicState(linear_velocity=Vec3(x=0.0, y=0.0, z=0.0)),
                )
            )
            return data

    world = BrokenActorWorld(obstacle_station_m=35.0)
    rollout = run_rollout(world, steps=220)
    assert len(rollout.poses) == 220
    closest = np.linalg.norm(rollout.positions - world.obstacle_xy, axis=1).min()
    assert closest > 3.0
    assert rollout.speeds[-10:].mean() < 1.5


def test_a_parked_car_with_a_non_finite_velocity_and_size_is_still_stopped_behind():
    """Its position is known, so it is not dropped: a zero velocity and a
    fallback size keep it an obstacle the ego stops for (#3626)."""

    class BrokenReadingsWorld(ObstacleWorld):
        def environment(self, pose: Pose, now_us: int) -> CarlaRendererData:
            data = super().environment(pose, now_us)
            data.actors[0].dynamic_state.linear_velocity.y = float("nan")
            data.actors[0].aabb.size_x = float("inf")
            return data

    world = BrokenReadingsWorld(obstacle_station_m=35.0)
    rollout = run_rollout(world, steps=220)
    closest = np.linalg.norm(rollout.positions - world.obstacle_xy, axis=1).min()
    assert closest > 3.0
    assert rollout.speeds[-10:].mean() < 1.5


# ---------------------------------------------------------------------------
# A stop line no traffic light governs
# ---------------------------------------------------------------------------


class StopSignWorld(FakeWorld):
    """A straight road whose map set lists a stop line no light governs
    (in its manifest, as autoware_carla_scenario writes it): the policy
    finds it on the map, as it would in a run."""

    def __init__(self, *args, map_id: str, **kwargs) -> None:
        kwargs.setdefault("route", straight_then_curve_route(straight_m=150.0))
        super().__init__(*args, **kwargs)
        self.map_id = map_id

    def environment(self, pose: Pose, now_us: int) -> CarlaRendererData:
        data = super().environment(pose, now_us)
        data.map_id = self.map_id
        return data


def test_it_stops_at_a_stop_line_stands_and_goes_on(tmp_path):
    """A full stop, the front at or before the line, a stand of at least
    `stop_sign.dwell_s` at under the scenario conditions' standstill speed,
    and then on past the line, not stopping for it again."""
    import json

    from stl_driver.policy import MANIFEST_FILE, STOP_LINES_VERSION
    from tests.test_road import _MAP_ID, _write_map_set

    _write_map_set(tmp_path)
    line_m = 40.0
    directory = tmp_path / _MAP_ID
    ego_lane = [[-50.0, 1.75], [1600.0, 1.75], [1600.0, -1.75], [-50.0, -1.75]]
    line = {
        "kind": "stop_sign",
        "points": [[line_m, -1.75], [line_m, 1.75]],
        "lanelets": [{"id": 100, "s": line_m + 50.0, "outline": ego_lane, "heading_rad": 0.0}],
    }
    (directory / "stop_lines.json").write_text(
        json.dumps({"version": STOP_LINES_VERSION, "stop_lines": [line]})
    )
    manifest = json.loads((directory / MANIFEST_FILE).read_text())
    manifest["stop_lines"] = {"path": "stop_lines.json", "version": STOP_LINES_VERSION}
    (directory / MANIFEST_FILE).write_text(json.dumps(manifest))
    policy = shared_policy()
    settings = policy.config.stop_sign
    front = policy.config.limits.ego_front_m()
    policy.map_dir = str(tmp_path)
    try:
        rollout = run_rollout(StopSignWorld(map_id=_MAP_ID, speed_limit_mps=8.0), steps=260)
    finally:
        policy.map_dir = None

    stations = np.asarray(rollout.stations_m)
    still = rollout.speeds <= settings.standstill_mps
    # The longest run of steps at a standstill once under way.
    runs, run = [], 0
    for k, s in enumerate(still):
        run = run + 1 if s and stations[k] > 1.0 else 0
        runs.append(run)
    longest = max(runs)
    longest_end = runs.index(longest)
    stood_s = longest * 0.1
    stood_at = stations[longest_end]
    assert stood_s >= settings.dwell_s - 1e-9, stood_s
    assert stood_at + front <= line_m, (stood_at, front)
    assert line_m - (stood_at + front) < 2.5, (stood_at, front)
    # Before that stand the front never reached the line.
    assert stations[: longest_end + 1].max() + front <= line_m + 1e-6
    # And on past the line, never standing at it again.
    assert stations[-1] > line_m + 15.0
    assert not still[longest_end + 1 :].any()


# ---------------------------------------------------------------------------
# A pedestrian waiting at a crosswalk
# ---------------------------------------------------------------------------


class CrosswalkWorld(StopSignWorld):
    """The SIF-WAIT-1 pattern under a green light: a pedestrian stands 1 m
    beyond the kerb-side end of a crosswalk and crosses it, at 1.4 m/s to
    1 m beyond the other end, where they stand, once the ego has slowed under
    0.5 m/s within 20 m of them."""

    def __init__(self, *args, x_m: float, half_m: float, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.walker_xy = np.array([x_m, -half_m - 1.0])
        self.half_m = half_m
        self.crossing = False
        #: Where the walker is, per step, and whether it is off the far end.
        self.walker_ys: list[float] = []
        self._last: tuple[np.ndarray, int] | None = None

    def environment(self, pose: Pose, now_us: int) -> CarlaRendererData:
        data = super().environment(pose, now_us)
        ego = np.asarray(pose.position[:2], dtype=np.float64)
        speed = 0.0
        if self._last is not None and now_us > self._last[1]:
            speed = float(np.linalg.norm(ego - self._last[0])) / ((now_us - self._last[1]) * 1e-6)
            if self.crossing and self.walker_xy[1] < self.half_m + 1.0:
                dt = (now_us - self._last[1]) * 1e-6
                self.walker_xy[1] = min(self.walker_xy[1] + 1.4 * dt, self.half_m + 1.0)
        self._last = (ego, now_us)
        if not self.crossing and speed < 0.5 and 0.0 < self.walker_xy[0] - ego[0] <= 20.0:
            self.crossing = True
        walking = self.crossing and self.walker_xy[1] < self.half_m + 1.0
        self.walker_ys.append(float(self.walker_xy[1]))
        data.ego_traffic_light = TrafficLightState.TRAFFIC_LIGHT_STATE_GREEN
        data.actors.append(
            CarlaActorState(
                track_id="walker",
                type_id="walker.pedestrian.0001",
                pose_local_to_aabb=PoseProto(
                    vec=Vec3(x=float(self.walker_xy[0]), y=float(self.walker_xy[1]), z=0.0),
                    quat=QuatProto(w=1.0, x=0.0, y=0.0, z=0.0),
                ),
                aabb=AABB(size_x=0.5, size_y=0.5, size_z=1.8),
                dynamic_state=DynamicState(
                    linear_velocity=Vec3(x=0.0, y=1.4 if walking else 0.0, z=0.0)
                ),
            )
        )
        return data


def test_it_yields_to_a_pedestrian_waiting_at_a_crosswalk(tmp_path):
    """Stops with its front before the crosswalk, stays while the pedestrian
    crosses -- past its own lane, until off the road -- then goes on, though
    they still stand in the crosswalk's outline, over the pavement."""
    from tests.test_road import _MAP_ID, _write_map_set

    _write_map_set(tmp_path)
    near, far, half = 40.0, 44.0, 8.0
    # A crosswalk lanelet across the map's road, walked from y -half to +half.
    corners = {1: (near, -half), 2: (near, half), 3: (far, -half), 4: (far, half)}
    crosswalk = "".join(
        f'<node id="{80_000 + k}" lat="0" lon="0"><tag k="local_x" v="{x}"/>'
        f'<tag k="local_y" v="{y}"/></node>'
        for k, (x, y) in corners.items()
    )
    crosswalk += '<way id="8001"><nd ref="80001"/><nd ref="80002"/></way>'
    crosswalk += '<way id="8002"><nd ref="80003"/><nd ref="80004"/></way>'
    crosswalk += (
        '<relation id="8000"><member type="way" ref="8001" role="left"/>'
        '<member type="way" ref="8002" role="right"/>'
        '<tag k="type" v="lanelet"/><tag k="subtype" v="crosswalk"/></relation>'
    )
    osm = tmp_path / _MAP_ID / "lanelet2_map.osm"
    osm.write_text(osm.read_text().replace("</osm>", crosswalk + "</osm>"))
    policy = shared_policy()
    front = policy.config.limits.ego_front_m()
    policy.map_dir = str(tmp_path)
    world = CrosswalkWorld(map_id=_MAP_ID, speed_limit_mps=8.0, x_m=0.5 * (near + far), half_m=half)
    try:
        rollout = run_rollout(world, steps=400)
    finally:
        policy.map_dir = None

    stations = np.asarray(rollout.stations_m)
    # The crosswalk is drawn past the road, which is the ego's lane and the
    # oncoming one (y -1.75..5.25; a bicycle lane right of it): on it is over
    # the road, before its far edge.
    road_edge = 5.25
    on = np.asarray(world.walker_ys[: len(stations)]) <= road_edge
    assert world.crossing, "the pedestrian never crossed"
    assert (rollout.speeds[on] <= 0.1).any(), "never stopped for the pedestrian"
    # The front stayed before the crosswalk until the pedestrian was off it.
    assert stations[on].max() + front <= near + 1e-6, stations[on].max()
    assert near - (stations[on].max() + front) < 2.5
    # And on past it.
    assert stations[-1] > far + 15.0, stations[-1]
