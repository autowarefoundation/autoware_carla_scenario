"""`tools/measure_errors.py accel` reads the acceleration at the far end of
what the trajectory log's rounding allows."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import pytest

_TOOL = Path(__file__).resolve().parents[1] / "tools" / "measure_errors.py"


@pytest.fixture(scope="module")
def tool():
    spec = importlib.util.spec_from_file_location("measure_errors", _TOOL)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["measure_errors"] = module
    spec.loader.exec_module(module)
    return module


def test_the_bound_is_half_a_unit_per_component_along_an_axis(tool):
    # Heading east, accelerating along it: only ax's rounding moves it to the
    # first order (a turn of the heading changes it by its cosine).
    assert tool.logged_along_bound(1.0, 0.0, 0.0) == pytest.approx(0.0005, rel=1e-4)
    # Across the heading, the yaw's rounding turns the lateral part into it.
    assert tool.logged_along_bound(0.0, 1.0, 0.0) == pytest.approx(
        0.0005 + math.radians(0.0005), rel=1e-4
    )


def test_the_bound_covers_every_rounding_of_the_logged_values(tool):
    ax, ay, yaw = 0.7071, 0.7071, 45.0
    along = ax * math.cos(math.radians(yaw)) + ay * math.sin(math.radians(yaw))
    bound = tool.logged_along_bound(ax, ay, yaw)
    h = 0.0005
    worst = max(
        abs(
            (ax + dx) * math.cos(math.radians(yaw + dy))
            + (ay + dz) * math.sin(math.radians(yaw + dy))
            - along
        )
        for dx in (-h, h)
        for dz in (-h, h)
        for dy in (-h, h)
    )
    assert worst <= bound
    assert bound < 0.002
