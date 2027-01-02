"""A minimal external scenario: verify the ego reaches its goal lanelets.

This module lives in a **separate installable package**, not inside
``autoware_carla_scenario``.  It only depends on the framework's public API,
which it imports from the top-level package.

Note: importing this module pulls in :class:`BaseScenario`, which imports CARLA
at module scope, so it requires the framework's runtime environment.  The
package ``__init__`` imports this module lazily (inside ``register()``) so that
merely discovering the entry point stays lightweight.  The CARLA world itself
is only touched inside :meth:`setup`, which runs on the live server.
"""

from __future__ import annotations

import logging

import typesafe_carla.carla as carla

from autoware_carla_scenario import (
    EGO_ROLE_NAME,
    AndCondition,
    BaseCondition,
    BaseScenario,
    EgoConfig,
    EntityLanePositionCondition,
    GroundProjectionConfig,
    Lanelet2Pose,
    StickyCondition,
    TimeoutCondition,
    TrafficLightTarget,
    TrafficSignalAction,
)

from .configs import ReachGoalConfig

logger = logging.getLogger(__name__)


class ReachGoalScenario(BaseScenario):
    """Pass when the ego has been on every configured goal lanelet.

    The lanelets themselves, not their roads: each latched once the ego has
    been on it, in any order.
    """

    _config: ReachGoalConfig

    def __init__(
        self,
        ego_config: EgoConfig,
        spawn_pose: Lanelet2Pose,
        config: ReachGoalConfig | None = None,
        ground_projection: GroundProjectionConfig | None = None,
    ) -> None:
        super().__init__(
            ego_config, spawn_pose=spawn_pose, ground_projection=ground_projection
        )
        self._config = config or ReachGoalConfig()

    def setup(self) -> None:
        """Snap the ego spawn, set the lights green and register the
        pass/fail conditions."""
        cfg = self._config
        # An empty goal list is refused by the config (__post_init__), before
        # anything starts.

        # 1. Every scenario says where its ego is going, and this one already
        #    has: the last lanelet it asserts the ego reaches is the destination.
        #    A goal given in the config wins.
        self.derive_goal_from_route(cfg.goal_lanelet_ids)

        # 2. Snap the Lanelet2 spawn pose to the CARLA road surface, which is
        #    also where the goal is handed to an ego that plans its own route.
        self._setup_ego_spawn()

        # 3. Every traffic light green from the start: the default route
        #    crosses a signalised junction a few metres past the spawn, and
        #    an ego that stops at a red light would pass or time out on the
        #    light's phase rather than on whether it can reach its goal.
        self.register_init(
            TrafficSignalAction(
                state=carla.TrafficLightState.Green,
                lanelet2_traffic_light_ids=TrafficLightTarget.ALL,
                label="set_all_green",
            )
        )

        # 4. Pass condition: the ego reaches each goal lanelet (latched via Sticky).
        stickies: list[BaseCondition] = []
        logger.info("Goal lanelets: %s", list(cfg.goal_lanelet_ids))
        for lanelet_id in cfg.goal_lanelet_ids:
            # The lanelet goes in whole: it names one lane, and the condition
            # resolves it.  Reducing it to a road here would assert only that
            # the ego reached the road, which is also true in the lane beside
            # the one the goal names.
            # The ego is sent to the start of the last one, and may stop a
            # little short of it: its front bumper is on it by then, its
            # centre may never be.
            last = lanelet_id == cfg.goal_lanelet_ids[-1]
            stickies.append(
                StickyCondition(
                    EntityLanePositionCondition(
                        EGO_ROLE_NAME,
                        Lanelet2Pose(lanelet_id=lanelet_id, s=0.0),
                        reference_point="front_bumper" if last else "origin",
                        label=f"ego_on_lanelet_{lanelet_id}",
                    )
                )
            )
        # AndCondition needs at least two children: one goal is its own
        # pass condition.
        reach_goals: BaseCondition
        if len(stickies) == 1:
            reach_goals = stickies[0]
        else:
            reach_goals = AndCondition(stickies)
        self.register_pass_condition(reach_goals)

        # 5. Fail-safe timeout.
        self.register_fail_condition(
            TimeoutCondition(cfg.timeout_seconds, label="scenario_timeout")
        )

    def is_done(self) -> bool:
        """Termination is driven entirely by the pass/fail conditions."""
        return False
