# SPDX-License-Identifier: Apache-2.0
"""Scenario fixtures shared across the tests.

Routes as the runtime publishes them, in the rig frame, so that a test can
state its scenario in one line and assert on behaviour.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import replace

import numpy as np
import pytest

from stl_driver.config import RoadUsers, Steering, STLDriverConfig
from stl_driver.policy import EgoPolicy, SessionState


@pytest.fixture(scope="session")
def config() -> STLDriverConfig:
    return STLDriverConfig()


@pytest.fixture(autouse=True)
def _road_users_unbounded(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Drive the actors of a test as the core plans against a road user whose
    kind has no bounds given (no lateral safe distance; a lead that may stop
    at once), rather than refuse them: a session refuses them
    (`RoadUsers.check`), and these tests, older than the bounds, are of
    other things. A test marked ``road_users_checked`` keeps the refusal."""
    if request.node.get_closest_marker("road_users_checked") is None:
        monkeypatch.setattr(RoadUsers, "check", lambda self, kind: None)


#: A made-up ego's steering, not any vehicle's: a 35 deg lock on a 2.8 m
#: wheelbase, losing authority with speed. The input rates are the Chaos
#: defaults mini-carla steers by (`autoware_carla_scenario.driver.control.
#: STEERING_INPUT_RATE_PER_S`).
MADE_UP_STEERING = Steering(
    lock_rad=math.radians(35.0),
    wheelbase_m=2.8,
    curve=((0.0, 1.0), (20.0, 0.9), (60.0, 0.8), (120.0, 0.7)),
    input_rate_rise_per_s=2.5,
    input_rate_fall_per_s=5.0,
)
#: A made-up specification's tightest turn for that ego, /m (a 4 m radius).
MADE_UP_MAX_CURVATURE_PER_M = 0.25
#: The made-up ego's tracking errors (`Limits.ego_tracking_error_m`, m, and
#: `Limits.accel_tracking_error_mps2`, m/s²): made up, at what the tests were
#: written against. Neither has a default: each is the vehicle's, measured.
MADE_UP_TRACKING_ERROR_M = 0.942
MADE_UP_ACCEL_TRACKING_ERROR_MPS2 = 0.054
#: A made-up session's timing and the made-up ego's lag, s
#: (`Limits.replan_period_s`, `tick_s`, `actuation_lag_s`): a 0.15 s response.
MADE_UP_TIMING = {"replan_period_s": 0.1, "tick_s": 0.05, "actuation_lag_s": 0.0}


def made_up_ego(config: STLDriverConfig) -> STLDriverConfig:
    """``config`` with the made-up ego's turning and tracking errors where it
    gives none."""
    if config.steering.missing():
        config = replace(config, steering=MADE_UP_STEERING)
    if config.limits.max_curvature_per_m is None:
        config = replace(
            config, limits=replace(config.limits, max_curvature_per_m=MADE_UP_MAX_CURVATURE_PER_M)
        )
    if config.limits.ego_tracking_error_m is None:
        config = replace(
            config, limits=replace(config.limits, ego_tracking_error_m=MADE_UP_TRACKING_ERROR_M)
        )
    if config.limits.accel_tracking_error_mps2 is None:
        config = replace(
            config,
            limits=replace(
                config.limits, accel_tracking_error_mps2=MADE_UP_ACCEL_TRACKING_ERROR_MPS2
            ),
        )
    missing = {k: v for k, v in MADE_UP_TIMING.items() if getattr(config.limits, k) is None}
    if missing:
        config = replace(config, limits=replace(config.limits, **missing))
    return config


#: Whether the running test keeps the ego's turning as given (`_made_up_ego`).
_EGO_TURNING_CHECKED = {"now": False}


@pytest.fixture(scope="session", autouse=True)
def _made_up_ego_everywhere() -> Iterator[None]:
    """Drive each session's ego as the made-up one where neither the runtime
    nor the specification gives its turning (`made_up_ego`), as a runtime
    lends a vehicle's steering and a specification gives its tightest turn:
    without them a session is refused (`STLDriverConfig.check_ego`, and the
    core's), and these tests, older than the bounds, are of other things. A
    test marked ``ego_turning_checked`` drives the session as given
    (`_made_up_ego`). Session-wide, so that a policy a module's fixture
    starts a session on before any test is given one too."""
    given = EgoPolicy.session_config

    def made_up(self: EgoPolicy, session: SessionState) -> STLDriverConfig:
        config = given(self, session)
        return config if _EGO_TURNING_CHECKED["now"] else made_up_ego(config)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(EgoPolicy, "session_config", made_up)
        yield


@pytest.fixture(autouse=True)
def _made_up_ego(request: pytest.FixtureRequest) -> Iterator[None]:
    """Drive the session as given for a test marked ``ego_turning_checked``."""
    _EGO_TURNING_CHECKED["now"] = request.node.get_closest_marker("ego_turning_checked") is not None
    yield
    _EGO_TURNING_CHECKED["now"] = False


def straight_route(length_m: float = 300.0, spacing_m: float = 2.0) -> np.ndarray:
    """A straight route ahead in the rig frame, as the runtime would publish."""
    stations = np.arange(0.0, length_m + spacing_m, spacing_m)
    return np.stack([stations, np.zeros_like(stations), np.zeros_like(stations)], axis=1)


def curved_route(radius_m: float = 60.0, sweep_rad: float = 1.2) -> np.ndarray:
    """A constant-radius left turn starting at the rig origin."""
    angles = np.linspace(0.0, sweep_rad, 120)
    x = radius_m * np.sin(angles)
    y = radius_m * (1.0 - np.cos(angles))
    return np.stack([x, y, np.zeros_like(x)], axis=1)
