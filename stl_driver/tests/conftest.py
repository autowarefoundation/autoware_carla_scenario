# SPDX-License-Identifier: Apache-2.0
"""Scenario fixtures shared across the tests.

Routes as the runtime publishes them, in the rig frame, so that a test can
state its scenario in one line and assert on behaviour.
"""

from __future__ import annotations

import numpy as np
import pytest

from stl_driver.config import RoadUsers, STLDriverConfig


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
