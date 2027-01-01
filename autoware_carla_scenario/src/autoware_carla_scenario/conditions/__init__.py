"""Scenario pass/fail conditions for CARLA scenario testing.

``conditions.adversity_feasible`` (``AdversityFeasibleCondition``) and
``conditions.adversity_active`` (``AdversityActiveCondition``) are the
conditions not re-exported here: they pull in the Lanelet2 map layer, which
every scenario would then import.  Import them from their modules, or from
the package's top level.
"""

from .action_state import ActionStateCondition
from .always_true import AlwaysTrueCondition
from .and_condition import AndCondition
from .base import (
    BaseCondition,
    ConditionStatus,
    ScenarioResult,
    find_actor_by_role_name,
    find_actor_in_list,
)
from .collision import CollisionCondition, CollisionTargetType
from .comparison import ComparisonRule, ScalarComparisonRule, compare
from .composition import (
    AccelerationCondition,
    AccelerationDirection,
    DistanceCoordinateSystem,
    EntityAreaDistanceCondition,
    EntityDistanceCondition,
    RelativeDistanceType,
    EntityLaneOfCondition,
    EntityLanePositionCondition,
    beside_lane_id,
    EntityPositionDistanceCondition,
    EntitySightCondition,
    PlaceSightCondition,
    RelativeSpeedCondition,
    RequestedIndicator,
    SightLayer,
    SightState,
    SpeedCondition,
    SpeedCoordinateSystem,
    SpeedDirection,
    RelativeHeadingCondition,
    StandstillCondition,
    TemporaryStopCondition,
    TimeHeadwayCondition,
    TimeToCollisionCondition,
    TurnIndicatorCondition,
    TurnIndicatorState,
    WaypointCheckType,
    WaypointCondition,
)
from .elapsed_time import ElapsedTimeCondition
from .metric import MetricCondition
from .entity_existence import EntityExistenceCondition
from .not_condition import NotCondition
from .off_road_fraction import OffRoadFractionCondition
from .or_condition import OrCondition
from .persistent import PersistentCondition
from .entity_count import EntityCountCondition
from .entity_filter import (
    EntityFilter,
    RoadUserKind,
    SelectedEntity,
    entity_filter_from_fields,
)
from .map_area import AreaGround, MapArea, map_area_from_fields
from .place_clear import PlaceClearCondition
from .relative_clearance import RelativeClearanceCondition
from .route_arrival_time import RouteArrivalTimeCondition
from .route_progress import RouteProgressCondition
from .ecu_value import EcuValueCondition
from .trajectory_time import TrajectoryTimeCondition
from .lane_change_settled import LaneChangeSettledCondition
from .sticky import StickyCondition
from .timeout import TimeoutCondition
from .traffic_signal import TrafficSignalCondition
from .traffic_signal_controller import TrafficSignalControllerCondition

__all__ = [
    "AccelerationCondition",
    "AccelerationDirection",
    "ActionStateCondition",
    "AlwaysTrueCondition",
    "AndCondition",
    "BaseCondition",
    "CollisionCondition",
    "CollisionTargetType",
    "ComparisonRule",
    "ConditionStatus",
    "compare",
    "ElapsedTimeCondition",
    "MetricCondition",
    "TrajectoryTimeCondition",
    "DistanceCoordinateSystem",
    "EntityCountCondition",
    "EntityAreaDistanceCondition",
    "EntityDistanceCondition",
    "EntityFilter",
    "RoadUserKind",
    "EntityExistenceCondition",
    "EntityLaneOfCondition",
    "EntityLanePositionCondition",
    "beside_lane_id",
    "EntityPositionDistanceCondition",
    "EntitySightCondition",
    "NotCondition",
    "OffRoadFractionCondition",
    "OrCondition",
    "PersistentCondition",
    "AreaGround",
    "MapArea",
    "map_area_from_fields",
    "PlaceClearCondition",
    "RelativeClearanceCondition",
    "PlaceSightCondition",
    "RelativeDistanceType",
    "RelativeSpeedCondition",
    "RequestedIndicator",
    "RouteArrivalTimeCondition",
    "RouteProgressCondition",
    "EcuValueCondition",
    "ScalarComparisonRule",
    "SelectedEntity",
    "entity_filter_from_fields",
    "ScenarioResult",
    "SightLayer",
    "SightState",
    "SpeedCondition",
    "SpeedCoordinateSystem",
    "SpeedDirection",
    "RelativeHeadingCondition",
    "StandstillCondition",
    "LaneChangeSettledCondition",
    "StickyCondition",
    "TemporaryStopCondition",
    "TimeHeadwayCondition",
    "TimeToCollisionCondition",
    "TimeoutCondition",
    "TurnIndicatorCondition",
    "TurnIndicatorState",
    "WaypointCheckType",
    "WaypointCondition",
    "TrafficSignalCondition",
    "TrafficSignalControllerCondition",
    "find_actor_by_role_name",
    "find_actor_in_list",
]
