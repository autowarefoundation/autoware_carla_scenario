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
from typing import Tuple

__all__ = ["EgoRoute"]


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
