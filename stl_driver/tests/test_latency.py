# SPDX-License-Identifier: Apache-2.0
"""How long a step actually takes.

The runtime calls ``drive`` every 100 ms.  By default the search takes a fixed
number of refinement steps and nothing cuts it short (``time_budget_s`` is
``None``), so a slow step is late rather than shallower; a deployment that
opts into a budget gets fewer steps instead, and must still get some.  This
is not a correctness test -- but a policy that quietly stopped refining
would look fine everywhere else while driving noticeably worse, and that is
worth noticing.

Measured, not estimated.  On the machine the Rust core was moved on, a
``drive`` takes a median 6.8 ms (p95 7.5 ms): 3.8 ms of search in the core,
about 2.6 ms building the ``DriveResult``'s poses (one scipy rotation each, for
the plan and the four alternatives) and 0.2 ms of JSON. The torch
implementation took 73 ms. The thresholds are loose enough to survive a busy
machine and tight enough to catch a real regression -- a step five times
slower than today's still passes, one back at torch's speed does not.
"""

from __future__ import annotations

import statistics
import time
from dataclasses import replace

import numpy as np
import pytest
from carla_driver_interface.driver import DriveContext, SessionState
from carla_driver_interface.geometry import Pose, Trajectory
from carla_driver_interface.protocol import DynamicState, Vec3

from stl_driver.config import STLDriverConfig
from stl_driver.policy import EgoPolicy
from tests.conftest import curved_route

#: Every test here is slow (each builds or drives a policy); only those that
#: measure wall-clock time are also ``latency``, which CI does not run.  The
#: rest run in CI's slow job.
pytestmark = pytest.mark.slow

N_MEASUREMENTS = 40
#: The budget a deployment holding the 100 ms step would opt into.
OPT_IN_BUDGET_S = 0.060


def make_context(route: np.ndarray, speed_mps: float, time_now_us: int) -> DriveContext:
    """A DriveContext as the service would build it, without the gRPC."""
    session = SessionState(uuid="latency", seed=0, scene_id="bench", cameras={})
    session.route_waypoints_in_rig = np.asarray(route, dtype=np.float64)
    session.ego_trajectory = Trajectory([time_now_us], [Pose.identity()])
    session.dynamic_states = [DynamicState(linear_velocity=Vec3(x=speed_mps, y=0.0, z=0.0))]
    return DriveContext(
        session=session,
        time_now_us=time_now_us,
        time_query_us=time_now_us + 100_000,
        renderer_data=None,
    )


@pytest.fixture(scope="module")
def warm_policy() -> EgoPolicy:
    policy = EgoPolicy()
    # A session started as the service starts one, before any observation.
    policy.on_session_start(SessionState(uuid="warm", seed=0, scene_id="warm", cameras={}))
    return policy


def measure(policy: EgoPolicy, route: np.ndarray) -> list[float]:
    durations = []
    for index in range(N_MEASUREMENTS):
        # Vary the speed so every step solves a genuinely different problem
        # rather than repeatedly hitting the same warm start.
        ctx = make_context(route, speed_mps=2.0 + 0.2 * index, time_now_us=index * 100_000)
        started = time.perf_counter()
        policy.drive(ctx)
        durations.append(time.perf_counter() - started)
    return durations


@pytest.mark.latency
def test_a_step_fits_inside_the_policy_timestep(warm_policy):
    durations = measure(warm_policy, curved_route(radius_m=60.0))
    median_ms = statistics.median(durations) * 1000.0
    worst_ms = max(durations) * 1000.0
    print(f"\n  drive: median {median_ms:.1f} ms, worst {worst_ms:.1f} ms")
    assert median_ms < 35.0
    assert worst_ms < 100.0


@pytest.mark.latency
def test_the_search_fits_inside_the_policy_step(warm_policy):
    """``stl_solve_seconds`` is the core's own timing of its search."""
    ctx = make_context(curved_route(radius_m=60.0), speed_mps=7.0, time_now_us=0)
    result = warm_policy.drive(ctx)
    assert 0.0 < result.debug_scalars["stl_solve_seconds"] < 0.020


@pytest.mark.latency
def test_refinement_still_runs_under_an_opt_in_budget():
    """A deployment's budget must leave room to refine, not just to sample.

    `time_budget_s` is off by default, so this sets the 60 ms a deployment
    holding the 100 ms step would choose. A search whose sampling stage alone
    grew to fill it would still meet the deadline -- by refining nothing,
    a silent downgrade nothing else would notice.
    """
    base = STLDriverConfig()
    config = replace(base, optimizer=replace(base.optimizer, time_budget_s=OPT_IN_BUDGET_S))
    policy = EgoPolicy(config=config)
    policy.on_session_start(SessionState(uuid="budget", seed=0, scene_id="budget", cameras={}))

    ctx = make_context(curved_route(radius_m=60.0), speed_mps=7.0, time_now_us=0)
    result = policy.drive(ctx)
    assert policy.config.optimizer.time_budget_s == OPT_IN_BUDGET_S
    assert result.debug_scalars["stl_refine_steps"] >= 2.0


@pytest.mark.latency
def test_the_first_step_after_a_session_starts_is_a_full_search_in_time():
    """No warm-up is owed any more: the first step of a fresh policy's first
    session takes every refinement step and lands well inside the 100 ms step."""
    policy = EgoPolicy()
    policy.on_session_start(SessionState(uuid="w", seed=0, scene_id="w", cameras={}))

    started = time.perf_counter()
    result = policy.drive(make_context(curved_route(radius_m=60.0), 5.0, 0))
    first_ms = (time.perf_counter() - started) * 1000.0

    print(f"\n  first step after session start: {first_ms:.1f} ms")
    assert first_ms < 50.0
    # And it was the whole search: with no budget nothing may cut it short,
    # so a step that fits only by refining less is a regression too.
    assert policy.config.optimizer.time_budget_s is None
    assert result.debug_scalars["stl_refine_steps"] == policy.config.optimizer.n_refine_steps
