"""Trajectories for entities to follow: the waypoints of a `RoutingAction`.

* :mod:`.model` -- the OpenSCENARIO-style trajectory (polyline, vertices,
  timing, following mode) and its interpolation;
* :mod:`.resolve` -- placing one in CARLA world coordinates;
* :mod:`.relative_lane` -- resolving a lane-relative vertex
  (:class:`~.model.RelativeLanePose`) to a lanelet pose;
* :mod:`.relative_to` -- a spawn's or teleport's place against where another
  entity is as it fires (:class:`~.relative_to.RelativeObjectPose`, in its
  frame, or a ``RelativeLanePose``);
* :mod:`.authoring` -- building one from what a scenario document states;
* :mod:`.authored` -- the typed builders :mod:`.authoring` re-exports (a
  goal, via lanelets, timing, a lanelet path);
* :mod:`.vertex_text` -- the editor's text of vertices, and what is read
  off typed rows.
* :mod:`.gap` -- settling a route pose placed by the gap between two
  bounding boxes (``gap=``, ``ref=``) to the origin's ``ds``.
* :mod:`.lane_shift` -- the stretch arriving at a route vertex with
  ``lateral_speed`` / ``lateral_acceleration``, drawn as the quickest
  sideways move those bounds allow at the run's speed.

Reading a recorded scene (a T4 dataset) into trajectories is left to tools
outside the framework, such as ``scene_to_scenario_transpiler``.

The action that follows a trajectory is
:class:`~autoware_carla_scenario.actions.RoutingAction`.
"""

from .model import (
    MapPose,
    ReferenceContext,
    RelativeLanePose,
    ResolvedTrajectory,
    RouteCrossingPose,
    RouteCrosswalkPose,
    RouteLanePose,
    RouteOppositePose,
    RouteRoadsidePose,
    Trajectory,
    TrajectoryFollowingMode,
    TrajectoryPosition,
    TrajectorySample,
    TrajectoryTiming,
    TrajectoryVertex,
)
from .relative_to import RelativeObjectPose

__all__ = [
    "MapPose",
    "ReferenceContext",
    "RelativeLanePose",
    "RelativeObjectPose",
    "ResolvedTrajectory",
    "RouteCrossingPose",
    "RouteCrosswalkPose",
    "RouteLanePose",
    "RouteOppositePose",
    "RouteRoadsidePose",
    "Trajectory",
    "TrajectoryFollowingMode",
    "TrajectoryPosition",
    "TrajectorySample",
    "TrajectoryTiming",
    "TrajectoryVertex",
]
