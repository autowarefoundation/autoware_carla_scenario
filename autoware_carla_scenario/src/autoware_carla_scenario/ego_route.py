"""The route an ego drives to its goal, as the run records it.

A driver policy is not given a destination but the road ahead, and the road
ahead runs along the lanes of one route to the scenario's goal, fixed like an
Autoware mission route until the goal is routed to again
(:meth:`CarlaDriverEntity.route_to
<autoware_carla_scenario.entity.carla_driver_entity.CarlaDriverEntity.route_to>`).
:meth:`EgoVehicle.mission_route
<autoware_carla_scenario.entity.ego.EgoVehicle.mission_route>` hands that route
out as an :class:`EgoRoute`, and :class:`~autoware_carla_scenario.scenario_runner.ScenarioRunner`
writes it into the run's trajectory log whenever it changes (a ``route`` record,
docs/trajectory_log.md): what the policy was shown, which the lanes the ego
ended up driving need not be.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple, Union

import numpy as np
import numpy.typing as npt

__all__ = ["EgoRoute", "grade_along_rad"]


@dataclass(frozen=True)
class EgoRoute:
    """One route of an ego to its goal.

    Attributes:
        lanelet_ids: The route's Lanelet2 lanelets, in the order it runs along
            them.
        points: Their centre line in CARLA's world frame, metres; empty when
            the map could not draw it (the road ahead then follows the lane the
            ego is on, taking the route's way at a fork).
    """

    lanelet_ids: Tuple[int, ...]
    points: Tuple[Tuple[float, float, float], ...]


def grade_along_rad(
    points: Union[Sequence[Tuple[float, float, float]], npt.NDArray[np.float64]],
    location: Tuple[float, float, float],
) -> Optional[float]:
    """The grade of the line through *points* (CARLA's world frame, metres)
    where *location* is nearest to it, rad, positive as the line climbs: each
    segment's grade at its middle, interpolated along the line between them,
    so it changes with no step at a vertex. Nearest in three dimensions, so a
    route passing under itself is read where the vehicle is. ``None`` with no
    segment that climbs or runs anywhere."""
    line = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(line) < 2:
        return None
    steps = np.diff(line, axis=0)
    runs = np.hypot(steps[:, 0], steps[:, 1])
    keep = runs > 1e-6
    if not keep.any():
        return None
    line = np.vstack((line[:-1][keep], line[1:][keep][-1:]))
    steps = np.diff(line, axis=0)
    runs = np.hypot(steps[:, 0], steps[:, 1])
    grades = np.arctan2(steps[:, 2], runs)
    here = np.asarray(location, dtype=np.float64)
    squared = np.maximum((steps**2).sum(axis=1), 1e-12)
    fractions = np.clip(((here - line[:-1]) * steps).sum(axis=1) / squared, 0.0, 1.0)
    nearest = line[:-1] + fractions[:, None] * steps
    k = int(np.argmin(((nearest - here) ** 2).sum(axis=1)))
    arc = np.concatenate(([0.0], np.cumsum(runs)))
    middles = arc[:-1] + runs / 2.0
    return float(np.interp(arc[k] + fractions[k] * runs[k], middles, grades))
