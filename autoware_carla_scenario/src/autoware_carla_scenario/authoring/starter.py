"""Starter documents -- what "New scenario" gives you.

A blank canvas is a bad first experience for a declarative editor: nothing on
screen explains what a swimlane or a trigger condition is.  :func:`new_document`
therefore returns a small but *complete and valid* cut-in scenario -- an ego,
one NPC, their speeds, a triggered lane change, and PASS/FAIL assertions --
that a user can run, and that passes, then edit into whatever they actually
wanted.
"""

from __future__ import annotations

import math

from .models import (
    ActionNode,
    Assertions,
    ConditionNode,
    DocumentParameter,
    Entity,
    GoalSpec,
    MapRef,
    ScenarioDocument,
    SpawnSpec,
    SpecifiedVehicle,
    SValue,
)
from .registry import default_params, get_action_spec, get_condition_spec

__all__ = ["blank_document", "new_document"]

#: Where a starter sends its ego.  Lanelet 141 is up the road from the 183 both
#: starters spawn on -- 183, 187, 348, 141 is the route the map's own routing
#: graph gives -- so the ego has somewhere to drive to rather than arriving the
#: moment it starts.  Every scenario needs a goal, and a starter that shipped
#: without one would open invalid.
_DEFAULT_GOAL_LANELET_ID = 141


def _starter_ego_vehicle() -> SpecifiedVehicle:
    """The vehicle the starter's ego is: the one it runs as,
    ``vehicle.mini.cooper`` (``ego.vehicle_type``'s default), as mini-carla
    1.6.0's vehicle table gives it.

    Its box is 4.552 x 2.096 x 1.772 m (``extent`` 2.276, 1.048, 0.886); its
    front wheels are 1.37 m ahead of the centre and the rear 1.626 m behind
    (a 2.996 m wheelbase), 0.913 m to each side (a 1.826 m track), and turn
    up to 70 deg (``max_steer_angle``). The radius is the outer front
    wheel's centre's, with the rear axle's centre on a circle of
    ``wheelbase / tan(lock)``, as the driver's steering takes the lock
    (``core/src/steering.rs``); a preview turns it back into that circle.
    """
    wheelbase_m, track_m = 2.996, 1.826
    rear_axle_m = wheelbase_m / math.tan(math.radians(70.0))
    return SpecifiedVehicle(
        category="passenger_car",
        length_m=4.552,
        width_m=2.096,
        height_m=1.772,
        wheelbase_m=wheelbase_m,
        wheel_tread_m=track_m,
        minimum_turning_radius_m=math.hypot(wheelbase_m, rear_axle_m + track_m / 2.0),
    )


def _vehicle_bounds() -> list[DocumentParameter]:
    """What another vehicle may do, as the STL driver keeps the ego safe from
    it (:mod:`.road_user_bounds`): the starter's NPC1 is a passenger
    car. None is the driver's own; each is a published one.

    * ``vehicle_lateral_speed_max_mps`` 1.8: the largest lateral speed of a
      cut-in in real traffic, JAMA, Automated Driving Safety Evaluation
      Framework Ver 4.0, section 6.3 (p. 100).
    * ``vehicle_lateral_accel_max_mps2`` 1.6: the largest lateral
      acceleration recorded in the highD data set (Krajewski et al.,
      arXiv:1903.04249, Fig. 23).
    * ``vehicle_decel_max_mps2`` 9.81: the reasonably foreseeable hardest
      braking, 1.0 G, JAMA Ver 4.0, Annex G (3).
    """
    return [
        DocumentParameter(
            name=name,
            default=value,
            unit=unit,
            description=description,
            min=0.0,
            max=value,
        )
        for name, value, unit, description in (
            (
                "vehicle_lateral_speed_max_mps",
                1.8,
                "m/s",
                "The fastest another vehicle moves sideways (JAMA Ver 4.0, 6.3)",
            ),
            (
                "vehicle_lateral_accel_max_mps2",
                1.6,
                "m/s^2",
                "The hardest another vehicle accelerates sideways (highD)",
            ),
            (
                "vehicle_decel_max_mps2",
                9.81,
                "m/s^2",
                "The hardest another vehicle brakes (JAMA Ver 4.0, Annex G)",
            ),
        )
    ]


def _default_map() -> MapRef:
    """Return the built-in Nishishinjuku map, as ``conf/map/nishishinjuku.yaml`` names it.

    The group's own fallbacks, relative to the current directory, and never
    ``NISHISHINJUKU_XODR_PATH`` / ``NISHISHINJUKU_LANELET2_PATH``: a document
    is saved and exported into scenario packages that run on other machines,
    and an absolute path read from this machine's environment would travel
    with it.  A run does not need them in the document -- the ``map`` group is
    composed after the scenario, so its ``${oc.env:...}`` paths are what a run
    on this group reads, resolved where it runs (#2340).
    """
    return MapRef(
        group="nishishinjuku",
        name="NishishinjukuMap",
        xodr_path="data/nishishinjuku_carla.xodr",
        lanelet2_path="data/nishishinjuku.osm",
    )


def _condition(type_id: str, **params: object) -> ConditionNode:
    """Return a condition node seeded with its spec defaults plus *params*."""
    spec = get_condition_spec(type_id)
    assert spec is not None  # noqa: S101 -- built-in types are always registered
    merged = default_params(spec.fields)
    merged.update(params)
    return ConditionNode(type=type_id, params=merged)


def _action(type_id: str, actor: str, title: str, **params: object) -> ActionNode:
    """Return an action node seeded with its spec defaults plus *params*."""
    spec = get_action_spec(type_id)
    assert spec is not None  # noqa: S101 -- built-in types are always registered
    merged = default_params(spec.fields)
    merged.update(params)
    return ActionNode(
        type=type_id,
        title=title,
        actor=actor,
        params=merged,
        phase=spec.default_phase,
    )


def blank_document(
    scenario_id: str = "new_scenario", title: str = ""
) -> ScenarioDocument:
    """Return the smallest document that still validates: an ego, a PASS and a FAIL."""
    document = ScenarioDocument(
        id=scenario_id,
        title=title or "New scenario",
        map=_default_map(),
        entities=[
            Entity(
                id="ego",
                kind="ego",
                title="Ego",
                spawn=SpawnSpec(mode="fixed", lanelet_id=183, s=SValue(value=0.0)),
                goal=GoalSpec(lanelet_id=_DEFAULT_GOAL_LANELET_ID),
                specified_vehicle=_starter_ego_vehicle(),
            )
        ],
        assertions=Assertions(
            **{
                "pass": [_condition("elapsed_time", duration_seconds=10.0)],
                "fail": [_condition("collision")],
            }
        ),
    )
    document.sync_layout()
    return document


def new_document(
    scenario_id: str = "my_cut_in", title: str = "Cut in"
) -> ScenarioDocument:
    """Return a runnable cut-in scenario to start editing from.

    Its id is ``my_cut_in``, not ``cut_in``: that names the built-in cut-in
    scenario, which an exported package may not take (#1808).

    The ego starts 20 m into lanelet 183 and NPC1 level with the start of
    183, in lanelet 184: the lane to the ego's right, in the same direction,
    across a dashed line that allows the change, and 83.7 m long.  NPC1 is
    faster; once it is more than 8 m ahead of the ego it changes lanes to the
    left, into the ego's lane.  That has to happen on 183/184: 184 runs into
    188, whose left neighbour 187 is across a solid line, so a cut-in that
    started there could not happen (the reason the starter used to time out).
    Both spawns are fixed, so every run is the same.
    """
    ego = Entity(
        id="ego",
        kind="ego",
        title="Ego",
        initial_speed_kmh=10.0,
        spawn=SpawnSpec(mode="fixed", lanelet_id=183, s=SValue(value=20.0)),
        goal=GoalSpec(lanelet_id=_DEFAULT_GOAL_LANELET_ID),
        specified_vehicle=_starter_ego_vehicle(),
    )
    npc = Entity(
        id="npc1",
        kind="vehicle",
        title="NPC1",
        initial_speed_kmh=30.0,
        # The lane the ego is *not* in: starting NPC1 on the ego's own lanelet
        # would satisfy the PASS assertion below before the cut-in ran at all.
        # 184's left neighbour is 183, which is what the left lane change
        # below describes.
        spawn=SpawnSpec(mode="fixed", lanelet_id=184, s=SValue(value=0.0)),
    )

    # Both speeds are held, not only started at.  The TrafficManager would
    # otherwise take each vehicle up to the speed limit: the autopilot ego
    # would then be the faster of the two and NPC1 would never get ahead of
    # it, and the TrafficManager does not carry out a forced lane change at
    # such a speed (on this map NPC1 still changes lanes at 30 km/h, and does
    # not at 40 km/h).  An ego that Autoware drives keeps its own speed, so
    # drop "Hold 10 km/h" and move the trigger if it drives faster.
    ego_speed = _action(
        "set_speed", actor="ego", title="Hold 10 km/h", target_speed_kmh=10.0
    )
    npc_speed = _action(
        "set_speed", actor="npc1", title="Hold 30 km/h", target_speed_kmh=30.0
    )
    lane_change = _action("lane_change", actor="npc1", title="Cut in", direction="left")
    # How far the ego is ahead of NPC1, along the road the two share:
    # negative once NPC1 has passed it, so -8 reads "NPC1 is more than 8 m
    # ahead of the ego".  NPC1 then cuts in ahead of the ego, as a cut-in
    # does, rather than into it from beside or behind.
    lane_change.trigger = _condition(
        "entity_distance",
        source="npc1",
        target="ego",
        rule="less_than",
        distance=-8.0,
        measure="lane",
        signed=True,
    )

    document = ScenarioDocument(
        id=scenario_id,
        title=title,
        description="NPC1 overtakes the ego and cuts into its lane 8 m ahead of it.",
        timeout_seconds=30.0,
        map=_default_map(),
        parameters=_vehicle_bounds(),
        entities=[ego, npc],
        actions=[lane_change, npc_speed, ego_speed],
        assertions=Assertions(
            **{
                "pass": [
                    ConditionNode(
                        type="sticky",
                        children=[
                            # The lanelet names the ego's lane, and now pins
                            # it: lanelets 183 and 184 share one OpenDRIVE
                            # road, so a road-only check would already hold
                            # while NPC1 sat in its own lane.
                            _condition(
                                "entity_lane_position",
                                entity="npc1",
                                lanelet_id=183,
                            )
                        ],
                    )
                ],
                # No timeout card: the document's own ``timeout_seconds``
                # already ends the run, and a fixed card would end it first
                # whatever that field or ``scenario.timeout_seconds=...``
                # said (#3834).
                "fail": [_condition("collision")],
            }
        ),
    )
    # The hold is armed from the first tick, as the cut-in is, and neither
    # waits on the other: one step, not two (the cut-in waits on its trigger).
    document.ui.set_column(npc_speed.id, 0)
    document.sync_layout()
    return document
