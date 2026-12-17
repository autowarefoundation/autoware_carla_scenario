"""The starter with a searched NPC, for the tests of what a search brings.

The starter (:func:`~autoware_carla_scenario.authoring.starter.new_document`)
spawns both of its vehicles at fixed places, so that its cut-in happens on
every run.  The tests of a constraint search, of what is derived from it and
of the sweep it compiles to need one: :func:`searched_cut_in` is the starter
with NPC1 found by a search instead, and its longitudinal offset derived from
the nearest stop line.
"""

from __future__ import annotations

from autoware_carla_scenario.authoring.models import (
    BindingRef,
    ConstraintNode,
    ScenarioDocument,
    SpawnSpec,
    SValue,
)
from autoware_carla_scenario.authoring.starter import new_document


def searched_cut_in() -> ScenarioDocument:
    """The starter, with NPC1 spawned by a constraint search (lanelet 184
    when nothing is swept) and its ``s`` derived from the nearest stop line."""
    document = new_document()
    npc = document.entity("npc1")
    assert npc is not None
    npc.spawn = SpawnSpec(
        mode="constraint_search",
        lanelet_id=184,
        s=SValue(
            mode="derived",
            value=10.0,
            binding=BindingRef(type="stop_line_offset", params={"offset": 15.0}),
        ),
        constraints=[
            ConstraintNode(
                type="and",
                constraints=[
                    ConstraintNode(type="has_adjacent", params={"value": "left"}),
                    ConstraintNode(
                        type="lanelet_length",
                        params={"rule": "greater_than_or_equal", "value": 10.0},
                    ),
                    ConstraintNode(
                        type="not",
                        constraints=[ConstraintNode(type="is_junction")],
                    ),
                    ConstraintNode(
                        type="not",
                        constraints=[
                            ConstraintNode(
                                type="in_set",
                                params={"values": "${map.no_3d_model_lanelet_ids}"},
                            )
                        ],
                    ),
                ],
            )
        ],
    )
    return document
