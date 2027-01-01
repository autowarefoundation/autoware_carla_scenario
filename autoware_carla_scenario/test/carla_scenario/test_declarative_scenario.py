"""DeclarativeScenario builds the framework's own runtime objects.

The point of the declarative path is that it adds no runtime of its own, so
these tests assert the *types* that come out of the builders: an authored
trigger must be the same condition a hand-written scenario would have
registered.

Spawning and ticking need a live CARLA server and are covered by the
integration suite; everything here runs against constructors only.
"""

from __future__ import annotations

from typing import Any


import typesafe_carla.carla as carla
import pytest

from autoware_carla_scenario import (
    CollisionCondition,
    EgoConfig,
    EntityDistanceCondition,
    Lanelet2Pose,
    SpawnTransform,
    StickyCondition,
    TimeoutCondition,
)
from autoware_carla_scenario.actions import LaneChangeAction, TickTiming
from autoware_carla_scenario.authoring.builders import (
    instantiate_action,
    instantiate_condition,
)
from autoware_carla_scenario.authoring.compiler import BuildContext, compile_document
from autoware_carla_scenario.authoring.models import (
    ConditionNode,
    SignalControllerRef,
    SignalGroupRef,
    SignalPhaseRef,
    SignalStateRef,
)
from autoware_carla_scenario.authoring.starter import new_document
from autoware_carla_scenario.declarative import (
    DeclarativeScenario,
    DeclarativeScenarioConfig,
)
from autoware_carla_scenario.signals import (
    clear_signal_controllers,
    find_signal_controller,
)


def _ego_config() -> EgoConfig:
    return EgoConfig(
        spawn_location=SpawnTransform(
            carla.Transform(carla.Location(x=0.0, y=0.0, z=0.0))
        )
    )


def _scenario(document=None, config=None) -> DeclarativeScenario:
    return DeclarativeScenario(
        _ego_config(),
        spawn_pose=Lanelet2Pose(lanelet_id=183, s=0.0),
        config=config,
        document=document or new_document(),
    )


@pytest.mark.parametrize("seconds", [True, 0, -5.0, float("nan"), "abc"])
def test_a_config_timeout_is_refused_when_the_scenario_is_built(seconds: Any) -> None:
    # True was a 1 s limit, 0 or NaN failed only at the end of setup(), and
    # 'abc' raised naming no key (#2936).
    with pytest.raises(ValueError, match="scenario.timeout_seconds"):
        _scenario(config=DeclarativeScenarioConfig(timeout_seconds=seconds))


def test_a_config_timeout_is_kept_as_a_float() -> None:
    scenario = _scenario(config=DeclarativeScenarioConfig(timeout_seconds=30))
    assert scenario.timeout_seconds == 30.0


class TestTheEgoGoal:
    """A document names where the ego is going; the ego config carries it."""

    @staticmethod
    def _document_with_goal(lanelet_id: int | None = 265, s: float = 12.5):
        """The starter document, with the goal replaced -- or removed."""
        from autoware_carla_scenario.authoring.models import GoalSpec

        document = new_document()
        ego = document.ego
        assert ego is not None
        ego.goal = None if lanelet_id is None else GoalSpec(lanelet_id=lanelet_id, s=s)
        return document

    def test_the_documents_goal_lands_on_the_ego_config(self) -> None:
        scenario = _scenario(self._document_with_goal())

        assert scenario.goal_pose is not None
        assert (scenario.goal_pose.lanelet_id, scenario.goal_pose.s) == (265, 12.5)
        assert scenario.ego_config.goal_pose is scenario.goal_pose

    def test_a_goal_already_on_the_config_wins(self) -> None:
        """A CLI override reaches the scenario as a goal on the ego config."""
        ego_config = EgoConfig(
            spawn_location=SpawnTransform(
                carla.Transform(carla.Location(x=0.0, y=0.0, z=0.0))
            ),
            goal_pose=Lanelet2Pose(lanelet_id=42, s=1.0),
        )
        scenario = DeclarativeScenario(
            ego_config,
            spawn_pose=Lanelet2Pose(lanelet_id=183, s=0.0),
            document=self._document_with_goal(),
        )

        assert scenario.goal_pose is not None
        assert scenario.goal_pose.lanelet_id == 42

    def test_an_autoware_document_without_a_goal_does_not_run(self) -> None:
        """Autoware will not move without one, so the document cannot compile."""
        from autoware_carla_scenario.authoring.compiler import CompilationError

        document = self._document_with_goal(lanelet_id=None)
        ego = document.ego
        assert ego is not None
        ego.driven_by = "autoware"

        with pytest.raises(CompilationError, match="no goal"):
            _scenario(document)

    def test_a_trafficmanager_document_without_a_goal_runs(self) -> None:
        # The ego is driven for it and reads no goal: the run is about what
        # happens on the way.
        scenario = _scenario(self._document_with_goal(lanelet_id=None))

        assert scenario.goal_pose is None

    def test_the_starter_document_brings_its_own_goal(self) -> None:
        assert _scenario().goal_pose is not None


class TestConstruction:
    def test_the_document_is_compiled_up_front(self) -> None:
        """An invalid document should not cost a CARLA session to discover."""
        scenario = _scenario()
        assert scenario.compiled.roles == {"ego": "Ego", "npc1": "npc1"}
        # The cut-in and the two speed holds.
        assert len(scenario.compiled.actions) == 3

    def test_an_invalid_document_raises_at_construction(self) -> None:
        from autoware_carla_scenario.authoring.compiler import CompilationError

        document = new_document()
        document.assertions.pass_conditions = []
        with pytest.raises(CompilationError):
            _scenario(document)

    def test_timeout_defaults_to_the_document(self) -> None:
        assert _scenario().timeout_seconds == 30.0

    def test_hydra_can_override_the_timeout(self) -> None:
        config = DeclarativeScenarioConfig(name="cut_in", timeout_seconds=7.5)
        assert _scenario(config=config).timeout_seconds == 7.5

    def test_a_missing_document_path_is_reported_clearly(self, tmp_path) -> None:
        config = DeclarativeScenarioConfig(
            name="x", document_path=str(tmp_path / "nope.yaml")
        )
        with pytest.raises(ValueError, match="not found"):
            DeclarativeScenario(
                _ego_config(),
                spawn_pose=Lanelet2Pose(lanelet_id=1, s=0.0),
                config=config,
            )

    def test_a_document_loads_from_a_path(self, tmp_path) -> None:
        from autoware_carla_scenario.authoring.persistence import save_document

        path = save_document(new_document(), tmp_path / "document.yaml")
        config = DeclarativeScenarioConfig(name="my_cut_in", document_path=str(path))
        assert _scenario_from(config).document.id == "my_cut_in"

    def test_spawn_overrides_reach_the_entity(self) -> None:
        """This is how a swept NPC spawn arrives from the sweeper."""
        config = DeclarativeScenarioConfig(
            name="cut_in", spawn_overrides={"npc1": {"lanelet_id": 999, "s": 3.5}}
        )
        scenario = _scenario(config=config)
        npc = scenario.document.entity("npc1")
        assert npc is not None
        assert npc.spawn.lanelet_id == 999
        assert npc.spawn.s.value == 3.5

    def test_spawn_overrides_for_an_unknown_entity_are_ignored(self) -> None:
        config = DeclarativeScenarioConfig(
            name="cut_in", spawn_overrides={"ghost": {"lanelet_id": 1}}
        )
        assert _scenario(config=config).document.entity("ghost") is None

    def test_spawn_overrides_take_a_whole_float_and_zero(self) -> None:
        config = DeclarativeScenarioConfig(
            name="cut_in", spawn_overrides={"npc1": {"lanelet_id": 999.0, "s": 0}}
        )
        npc = _scenario(config=config).document.entity("npc1")
        assert npc is not None
        assert npc.spawn.lanelet_id == 999 and isinstance(npc.spawn.lanelet_id, int)
        assert npc.spawn.s.value == 0.0

    @pytest.mark.parametrize(
        ("override", "message"),
        [
            (
                {"lanelet_id": 2.7},
                "scenario.spawn_overrides.npc1.lanelet_id must be a whole number, "
                "got 2.7",
            ),
            (
                {"lanelet_id": True},
                "scenario.spawn_overrides.npc1.lanelet_id must be a whole number, "
                "got True",
            ),
            (
                {"lanelet_id": ""},
                "scenario.spawn_overrides.npc1.lanelet_id must be a whole number, "
                "got ''",
            ),
            ({"s": True}, "scenario.spawn_overrides.npc1.s must be a number, got True"),
            ({"s": " "}, "scenario.spawn_overrides.npc1.s must be a number, got ' '"),
            (
                {"s": "far"},
                "scenario.spawn_overrides.npc1.s must be a number, got 'far'",
            ),
            (
                {"s": float("nan")},
                "scenario.spawn_overrides.npc1.s must be finite, got nan",
            ),
            (
                5,
                "scenario.spawn_overrides.npc1 must be a mapping of fields to "
                "values, got 5",
            ),
        ],
    )
    def test_a_malformed_spawn_override_is_refused_naming_its_key(
        self, override: Any, message: str
    ) -> None:
        """#2143: ``int()`` read 2.7 as 2 and true as 1, ``float()`` true as
        1.0, and a non-mapping crashed on ``.get`` naming no key."""
        config = DeclarativeScenarioConfig(
            name="cut_in", spawn_overrides={"npc1": override}
        )
        with pytest.raises(ValueError) as error:
            _scenario(config=config)
        assert str(error.value) == message

    @pytest.mark.parametrize(
        ("override", "message"),
        [
            (
                {"lanelet": 999},
                "scenario.spawn_overrides.npc1.lanelet is no spawn override "
                "field, got 999 (did you mean lanelet_id?): the fields are "
                "lanelet_id, s",
            ),
            (
                {"lanelet_id": 999, "S": 3.5},
                "scenario.spawn_overrides.npc1.S is no spawn override field, "
                "got 3.5 (did you mean s?): the fields are lanelet_id, s",
            ),
            (
                {"s": 3.5, "t": 1.0},
                "scenario.spawn_overrides.npc1.t is no spawn override field, "
                "got 1.0: the fields are lanelet_id, s",
            ),
            (
                {"lanelet": None},
                "scenario.spawn_overrides.npc1.lanelet is no spawn override "
                "field, got None (did you mean lanelet_id?): the fields are "
                "lanelet_id, s",
            ),
        ],
    )
    def test_an_unknown_spawn_override_field_is_refused_naming_it(
        self, override: dict[str, Any], message: str
    ) -> None:
        """#3879: only ``lanelet_id`` and ``s`` were read, so any other field
        was dropped and the entity spawned where the document put it.  The
        config refuses it as it is built, before the scenario is."""
        with pytest.raises(ValueError) as error:
            DeclarativeScenarioConfig(name="cut_in", spawn_overrides={"npc1": override})
        assert str(error.value) == message

    def test_an_unknown_field_is_refused_for_an_unknown_entity_too(self) -> None:
        """The fields are every entity's: a stale entity is skipped, a
        misspelled field is not."""
        with pytest.raises(ValueError, match=r"spawn_overrides\.ghost\.lanelet "):
            DeclarativeScenarioConfig(
                name="cut_in", spawn_overrides={"ghost": {"lanelet": 1}}
            )

    def test_an_unknown_field_written_after_the_config_is_refused(self) -> None:
        config = DeclarativeScenarioConfig(name="cut_in")
        config.spawn_overrides = {"npc1": {"lanelet": 999}}
        with pytest.raises(ValueError, match=r"spawn_overrides\.npc1\.lanelet "):
            _scenario(config=config)

    def test_the_pre_run_check_reads_a_declarative_scenario_s_alone(self) -> None:
        """#3879: the run refuses the field before anything starts, for a
        scenario with a registered document; another scenario's
        ``spawn_overrides`` is its own."""
        from omegaconf import OmegaConf

        from autoware_carla_scenario.examples.run import _check_spawn_overrides

        cfg = OmegaConf.create(
            {
                "scenario": {
                    "name": "no_such_scenario_3879",
                    "spawn_overrides": {"npc1": {"lanelet": "${oops}"}},
                }
            }
        )
        documents: dict[str, Any] = {}
        _check_spawn_overrides(cfg, documents)
        assert documents == {"no_such_scenario_3879": None}
        documents["no_such_scenario_3879"] = new_document()
        with pytest.raises(
            ValueError,
            match=r"^scenario\.spawn_overrides\.npc1\.lanelet is no spawn "
            r"override field, got '\$\{oops\}'",
        ):
            _check_spawn_overrides(cfg, documents)

    def test_the_declared_null_fields_are_accepted(self) -> None:
        """What an export declares (``{lanelet_id: null, s: null}``) and a
        null override are the document's values."""
        config = DeclarativeScenarioConfig(
            name="cut_in",
            spawn_overrides={"npc1": {"lanelet_id": None, "s": None}, "npc2": None},
        )
        declared = new_document().entity("npc1")
        npc = _scenario(config=config).document.entity("npc1")
        assert npc is not None and declared is not None
        assert (npc.spawn.lanelet_id, npc.spawn.s.value) == (
            declared.spawn.lanelet_id,
            declared.spawn.s.value,
        )

    def test_overrides_leave_the_caller_s_document_alone(self) -> None:
        """#2841: the overrides were written into the passed document, so
        the next case built from it ran with this case's."""
        document = new_document()
        npc = document.entity("npc1")
        assert npc is not None
        before = (npc.spawn.lanelet_id, npc.spawn.s.value)
        overridden = _scenario(
            document,
            DeclarativeScenarioConfig(
                name="cut_in", spawn_overrides={"npc1": {"lanelet_id": 999, "s": 7.0}}
            ),
        )
        moved = overridden.document.entity("npc1")
        assert moved is not None
        assert (moved.spawn.lanelet_id, moved.spawn.s.value) == (999, 7.0)
        assert (npc.spawn.lanelet_id, npc.spawn.s.value) == before
        plain = _scenario(document, DeclarativeScenarioConfig(name="cut_in"))
        again = plain.document.entity("npc1")
        assert again is not None
        assert (again.spawn.lanelet_id, again.spawn.s.value) == before

    def test_param_overrides_leave_the_caller_s_document_alone(self) -> None:
        document = new_document()
        node = document.actions[0]
        assert node.params["direction"] == "left"
        config = DeclarativeScenarioConfig(
            name="cut_in", param_overrides={node.id: {"direction": "right"}}
        )
        scenario = _scenario(document, config)
        overridden = scenario.document.action(node.id)
        assert overridden is not None
        assert overridden.params["direction"] == "right"
        assert node.params["direction"] == "left"

    @staticmethod
    def _with_a_record(reference: Any) -> Any:
        from autoware_carla_scenario.authoring.models import ActionNode

        document = new_document()
        params: dict[str, Any] = {"partner": "ego", "meet": "paths_cross"}
        if reference is not None:
            params["partner_reference"] = reference
        document.actions.append(
            ActionNode(id="sync", type="arrive_together", actor="npc1", params=params)
        )
        return document

    @staticmethod
    def _reference(scenario: DeclarativeScenario) -> Any:
        node = scenario.document.action("sync")
        assert node is not None
        return node.params.get("partner_reference")

    def test_a_null_sub_field_keeps_a_record_s_value(self) -> None:
        """#2841: a single record merged ``{**current, **value}``, so a null
        sub-field overwrote it, where a record list's row skips a null."""
        config = DeclarativeScenarioConfig(
            name="cut_in",
            param_overrides={"sync": {"partner_reference": {"x": None, "y": 0.5}}},
        )
        scenario = _scenario(self._with_a_record({"x": 2.3, "y": 0.0}), config)
        assert self._reference(scenario) == {"x": 2.3, "y": 0.5}

    def test_an_unset_record_takes_only_the_non_null_fields(self) -> None:
        config = DeclarativeScenarioConfig(
            name="cut_in",
            param_overrides={"sync": {"partner_reference": {"x": None, "y": 0.5}}},
        )
        scenario = _scenario(self._with_a_record(None), config)
        assert self._reference(scenario) == {"y": 0.5}

    def test_an_all_null_override_leaves_an_unset_record_unset(self) -> None:
        config = DeclarativeScenarioConfig(
            name="cut_in",
            param_overrides={"sync": {"partner_reference": {"x": None, "y": None}}},
        )
        scenario = _scenario(self._with_a_record(None), config)
        assert self._reference(scenario) is None

    def test_an_ego_spawn_override_is_refused(self) -> None:
        """#2841: it was written onto the document's ego and changed
        nothing, the ego spawning from ``ego.spawn_lanelet_id``/``spawn_s``."""
        ego = new_document().ego
        assert ego is not None
        config = DeclarativeScenarioConfig(
            name="cut_in", spawn_overrides={ego.id: {"lanelet_id": 999}}
        )
        with pytest.raises(ValueError) as error:
            _scenario(config=config)
        assert str(error.value) == (
            f"scenario.spawn_overrides.{ego.id} overrides the ego, which spawns "
            "from ego.spawn_lanelet_id / ego.spawn_s; override those instead"
        )

    @pytest.mark.parametrize(
        "override", [{"s": 3.0}, {"lanelet_id": None, "s": 3.0}, {"lanelet_id": 999}]
    )
    def test_an_ego_override_with_any_value_is_refused(self, override: Any) -> None:
        ego = new_document().ego
        assert ego is not None
        config = DeclarativeScenarioConfig(
            name="cut_in", spawn_overrides={ego.id: override}
        )
        with pytest.raises(ValueError, match="ego.spawn_lanelet_id / ego.spawn_s"):
            _scenario(config=config)

    def test_an_all_null_ego_spawn_override_is_no_override(self) -> None:
        """Every field null is "the document's values", as a null override is."""
        document = new_document()
        ego = document.ego
        assert ego is not None
        config = DeclarativeScenarioConfig(
            name="cut_in",
            spawn_overrides={ego.id: {"lanelet_id": None, "s": None}},
        )
        spawned = _scenario(document, config).document.ego
        assert spawned is not None
        assert spawned.spawn.lanelet_id == ego.spawn.lanelet_id
        assert spawned.spawn.s.value == ego.spawn.s.value

    def test_a_null_ego_spawn_override_is_no_override(self) -> None:
        ego = new_document().ego
        assert ego is not None
        config = DeclarativeScenarioConfig(
            name="cut_in", spawn_overrides={ego.id: None}
        )
        assert _scenario(config=config).document.ego is not None

    @pytest.mark.parametrize("override", [5, "lanelet", False, [1]])
    def test_a_param_override_that_is_no_mapping_is_refused(
        self, override: Any
    ) -> None:
        config = DeclarativeScenarioConfig(
            name="cut_in", param_overrides={"node": override}
        )
        with pytest.raises(ValueError) as error:
            _scenario(config=config)
        assert str(error.value) == (
            "scenario.param_overrides.node must be a mapping of fields to "
            f"values, got {override!r}"
        )


def _scenario_from(config: DeclarativeScenarioConfig) -> DeclarativeScenario:
    return DeclarativeScenario(
        _ego_config(), spawn_pose=Lanelet2Pose(lanelet_id=183, s=0.0), config=config
    )


class TestTheBuildContextRefusesAStalePositionalCall:
    """`client` and `tm_port` used to sit between `scenario` and `actions`.

    Removing them would otherwise let an old ``BuildContext(scenario, client)``
    bind the client to ``actions``, which fails much later and somewhere else --
    when a builder looks an action up in what it thinks is a mapping.
    """

    def test_a_second_positional_argument_is_refused(self) -> None:
        # Through a variable, because mypy refuses the call outright -- which is
        # itself the point, and is not what this test is checking.
        build_context: Any = BuildContext
        with pytest.raises(TypeError):
            build_context(None, object())

    def test_the_scenario_is_still_positional(self) -> None:
        assert BuildContext(None).actions == {}


class TestBuildersProduceFrameworkObjects:
    def test_a_trigger_becomes_the_framework_condition_tree(self) -> None:
        compiled = compile_document(new_document())
        ctx = BuildContext(scenario=None)
        trigger = compiled.actions[0].trigger
        assert trigger is not None

        condition = instantiate_condition(trigger, ctx)
        assert isinstance(condition, EntityDistanceCondition)
        details = condition.get_details()
        assert (details["source"], details["target"]) == ("npc1", "Ego")
        assert details["value"] == -8.0
        assert details["coordinate_system"] == "LANE"
        assert details["signed"] is True

    def test_an_action_becomes_the_framework_action(self) -> None:
        compiled = compile_document(new_document())
        ctx = BuildContext(scenario=None)
        action = instantiate_action(compiled.actions[0], ctx)
        assert isinstance(action, LaneChangeAction)
        assert action.timing is TickTiming.PRE_TICK
        assert action.label == "Cut in"

    def test_assertions_become_framework_conditions(self) -> None:
        document = new_document()
        document.assertions.pass_conditions = [
            ConditionNode(
                type="sticky",
                children=[
                    ConditionNode(
                        type="elapsed_time",
                        params={"rule": "greater_than_or_equal", "duration_seconds": 5},
                    )
                ],
            )
        ]
        document.assertions.fail_conditions.append(
            ConditionNode(type="timeout", params={"timeout_seconds": 20.0})
        )
        compiled = compile_document(document)
        ctx = BuildContext(scenario=None)

        passes = [instantiate_condition(c, ctx) for c in compiled.pass_conditions]
        fails = [instantiate_condition(c, ctx) for c in compiled.fail_conditions]
        assert isinstance(passes[0], StickyCondition)
        assert isinstance(fails[0], CollisionCondition)
        assert isinstance(fails[1], TimeoutCondition)

    def test_every_condition_gets_a_non_empty_label(self) -> None:
        """BaseCondition rejects an empty label, so the compiler must supply one."""
        compiled = compile_document(new_document())
        ctx = BuildContext(scenario=None)
        trigger = compiled.actions[0].trigger
        assert trigger is not None
        assert instantiate_condition(trigger, ctx).label

    def test_an_unregistered_builder_is_reported(self) -> None:
        from dataclasses import replace

        from autoware_carla_scenario.authoring import builders

        compiled = compile_document(new_document())
        broken = compiled.fail_conditions[0]
        broken = type(broken)(
            spec=replace(broken.spec, builder="build_nothing"),
            node=broken.node,
            params=broken.params,
        )
        with pytest.raises(LookupError, match="build_nothing"):
            builders.instantiate_condition(broken, BuildContext(scenario=None))


class TestRoutingActionBuilder:
    """A goal card compiles into the action that hands an entity its mission.

    The ego needs a goal during initialization -- the runner waits for it to be
    ready before the loop starts, and it is not ready until it has routed.  That
    is a constraint on *the ego's first* routing, not on the action: re-routing
    part-way through a run, or routing another entity once something has
    happened, is an ordinary tick-loop action.
    """

    @staticmethod
    def _document_with_a_goal(actor: str):
        from autoware_carla_scenario.authoring.models import ActionNode

        document = new_document()
        document.actions = [
            ActionNode(
                type="routing",
                title="Drive to the far side",
                actor=actor,
                params={"goal_lanelet_id": 265, "goal_s": 4.0},
            )
        ]
        return document

    def test_a_goal_on_the_ego_becomes_a_routing_action(self) -> None:
        from autoware_carla_scenario.actions import RoutingAction

        compiled = compile_document(self._document_with_a_goal("ego"))

        action = instantiate_action(compiled.actions[0], BuildContext(scenario=None))

        assert isinstance(action, RoutingAction)

        assert action.goal is not None
        assert action.goal.lanelet_id == 265
        assert action.goal.s == 4.0
        assert action.label == "Drive to the far side"

    def test_a_card_that_overrides_builds_an_action_that_does(self) -> None:
        document = self._document_with_a_goal("ego")
        document.actions[0].overrides = True
        compiled = compile_document(document)
        action = instantiate_action(compiled.actions[0], BuildContext(scenario=None))
        assert action.overrides is True
        document.actions[0].overrides = False
        compiled = compile_document(document)
        action = instantiate_action(compiled.actions[0], BuildContext(scenario=None))
        assert action.overrides is False

    def test_the_action_names_its_entity_rather_than_holding_one(self) -> None:
        """Like every other action, and for the same reason.

        The document is compiled before the scenario has spawned anything, so an
        action handed an entity now would be handed nothing.  It carries the
        role and looks the entity up when it runs.
        """
        from autoware_carla_scenario.actions import RoutingAction
        from autoware_carla_scenario.constants import EGO_ROLE_NAME

        compiled = compile_document(self._document_with_a_goal("ego"))

        action = instantiate_action(compiled.actions[0], BuildContext(scenario=None))

        assert isinstance(action, RoutingAction)
        assert action.entity_name == str(EGO_ROLE_NAME)

    def test_the_card_carries_the_role_an_author_drew_it_on(self) -> None:
        """Routing an NPC is allowed: the entity decides what it means.

        An NPC the traffic backend drives is handed the route to the goal
        (``BackendDriven.route_to``).
        """
        from autoware_carla_scenario.actions import RoutingAction

        compiled = compile_document(self._document_with_a_goal("npc1"))

        action = instantiate_action(compiled.actions[0], BuildContext(scenario=None))

        assert isinstance(action, RoutingAction)
        assert action.entity_name == "npc1"

    def test_via_lanelets_become_waypoints(self) -> None:
        """One pose at the start of each, in order: what route_to passes through."""
        from autoware_carla_scenario.actions import RoutingAction
        from autoware_carla_scenario.coordinate import Lanelet2Pose

        document = self._document_with_a_goal("npc1")
        document.actions[0].params["waypoint_lanelet_ids"] = [263, 264]
        compiled = compile_document(document)

        action = instantiate_action(compiled.actions[0], BuildContext(scenario=None))

        assert isinstance(action, RoutingAction)
        assert action.waypoints == (Lanelet2Pose(263, 0.0), Lanelet2Pose(264, 0.0))

    def test_a_walking_speed_reaches_the_action(self) -> None:
        from autoware_carla_scenario.actions import RoutingAction

        document = self._document_with_a_goal("npc1")
        document.actions[0].params["walking_speed"] = 0.8
        compiled = compile_document(document)

        action = instantiate_action(compiled.actions[0], BuildContext(scenario=None))

        assert isinstance(action, RoutingAction)
        assert action._walking_speed == 0.8

    def test_no_via_lanelets_no_waypoints(self) -> None:
        """A card written before the field existed still compiles, to none."""
        from autoware_carla_scenario.actions import RoutingAction

        compiled = compile_document(self._document_with_a_goal("npc1"))

        action = instantiate_action(compiled.actions[0], BuildContext(scenario=None))

        assert isinstance(action, RoutingAction)
        assert action.waypoints == ()

    def test_a_re_route_can_live_on_the_tick_loop(self) -> None:
        """The phase and ``once`` come from the document, not from the action.

        Only the ego's *first* goal has to be handed over during initialization;
        a later one is triggered like any other action.
        """
        from autoware_carla_scenario.actions import TickTiming

        document = self._document_with_a_goal("ego")
        document.actions[0].phase = "post_tick"
        document.actions[0].once = False
        compiled = compile_document(document)

        action = instantiate_action(compiled.actions[0], BuildContext(scenario=None))

        assert action.timing is TickTiming.POST_TICK
        assert action._once is False


class TestTheInitPhaseIsAPhaseAndNotATick:
    """An init action is registered before the loop, not on it.

    The runner waits for the ego to report ready before the tick loop starts,
    and an Autoware ego only becomes ready once it has been routed.  A goal
    registered on the loop would be delivered to a stack the runner is already
    done waiting for, so which register_* an action reaches is the whole of
    whether it works.
    """

    def test_routing_lands_in_init_by_default(self) -> None:
        from autoware_carla_scenario.authoring.registry import get_action_spec

        spec = get_action_spec("routing")
        assert spec is not None
        assert spec.default_phase == "init"

    def test_an_init_action_is_kept_out_of_the_steps(self) -> None:
        from autoware_carla_scenario.authoring.models import (
            ActionNode,
            ScenarioDocument,
        )

        document = ScenarioDocument(id="s", title="s")
        document.actions.append(
            ActionNode(id="a_init", type="routing", actor=None, phase="init")
        )
        document.actions.append(
            ActionNode(id="a_step", type="traffic_signal", actor=None)
        )

        assert [a.id for a in document.init_actions(None)] == ["a_init"]
        stepped = [a.id for slot in document.action_slots(None) for a in slot]
        assert stepped == ["a_step"]

    def test_a_draft_written_before_the_rename_still_loads(self) -> None:
        from autoware_carla_scenario.authoring.models import ActionNode

        # `extra="forbid"` would otherwise reject every draft on disk.
        assert ActionNode.model_validate(
            {"type": "t", "timing": "post_tick"}
        ).phase == ("post_tick")


@pytest.fixture(autouse=True)
def _clean_signal_registry() -> "Any":
    """The controller registry is module state, so it is cleared around tests."""
    clear_signal_controllers()
    yield
    clear_signal_controllers()


class TestSignalControllersStart:
    """The map's junction cycles are set running at setup, not by the storyboard.

    A controller is not something the scenario *does*; it is a part of the road
    that keeps running underneath it.  So it goes on the pre-tick list rather
    than into the actions, where an ``action_completed`` condition could name
    it.
    """

    @staticmethod
    def _with_a_crossing() -> Any:
        document = new_document()
        document.map.traffic_signal_controllers = [
            SignalControllerRef(
                name="crossing",
                phases=[
                    SignalPhaseRef(
                        name="ns_green",
                        duration_seconds=5.0,
                        states=[
                            SignalStateRef(
                                lanelet2_regulatory_element_id=1001, state="green"
                            )
                        ],
                    )
                ],
            )
        ]
        return document

    def test_the_declared_controller_is_registered_and_ticked(self) -> None:
        scenario = _scenario(self._with_a_crossing())
        before = len(scenario._pre_tick_callbacks)

        scenario._start_signal_controllers()

        assert find_signal_controller("crossing") is not None
        assert len(scenario._pre_tick_callbacks) == before + 1

    def test_its_phase_0_is_shown_in_the_init_phase(self) -> None:
        """An init callback primes it (#2450), so the wait for the ego and a
        policy's run-up see the junction the run starts from, frozen."""
        scenario = _scenario(self._with_a_crossing())
        before = len(scenario._init_callbacks)

        scenario._start_signal_controllers()

        controller = find_signal_controller("crossing")
        assert controller is not None
        assert len(scenario._init_callbacks) == before + 1
        assert scenario._init_callbacks[-1] == controller.prime

    def test_a_document_without_controllers_registers_nothing(self) -> None:
        scenario = _scenario()
        before = len(scenario._pre_tick_callbacks)
        before_init = len(scenario._init_callbacks)

        scenario._start_signal_controllers()

        assert len(scenario._pre_tick_callbacks) == before
        assert len(scenario._init_callbacks) == before_init

    def test_the_previous_scenarios_controllers_do_not_carry_over(self) -> None:
        """The registry outlives one scenario; a leftover would drive lights
        this run never declared, which reads in a report as a junction
        misbehaving."""
        _scenario(self._with_a_crossing())._start_signal_controllers()
        assert find_signal_controller("crossing") is not None

        _scenario()._start_signal_controllers()

        assert find_signal_controller("crossing") is None

    def test_the_maps_signal_groups_reach_the_controller(self) -> None:
        """Otherwise a group-addressed phase would build as an empty one.

        The groups and the cycle are declared in two places and joined here, so
        this is the seam worth pinning: a controller that started with no states
        would cycle silently and drive nothing.
        """
        document = new_document()
        document.map.signal_groups = [
            SignalGroupRef(name="ns", lanelet2_regulatory_element_ids=[1001, 1003])
        ]
        document.map.traffic_signal_controllers = [
            SignalControllerRef(
                name="crossing",
                phases=[
                    SignalPhaseRef(
                        name="ns_green",
                        duration_seconds=5.0,
                        states=[SignalStateRef(group="ns", state="green")],
                    )
                ],
            )
        ]

        _scenario(document)._start_signal_controllers()

        controller = find_signal_controller("crossing")
        assert controller is not None
        assert [
            s.lanelet2_regulatory_element_id for s in controller.phases[0].states
        ] == [1001, 1003]


class TestTheDocumentTimeoutIsTheScenariosOwn:
    """Setup registers the document's timeout, not the runner.

    The runner adds no default timeout to a scenario that registers one of its
    own.  A document whose assertions hold a ``timeout`` node would then lose
    its document-level timeout -- and the ``scenario.timeout_seconds``
    override with it -- unless the scenario registers that one itself.
    """

    @staticmethod
    def _set_up(
        config: DeclarativeScenarioConfig | None = None, *, with_node: bool = True
    ) -> Any:
        from autoware_carla_scenario.authoring.starter import _condition
        from autoware_carla_scenario.coordinate import OpenDrivePose

        document = new_document()
        # The starter's lane check reads the map; the clock does not.
        document.assertions.pass_conditions = [_condition("elapsed_time")]
        if with_node:
            # The node allows longer than the document, so only the
            # document's own timeout can explain a shorter limit.
            document.assertions.fail_conditions.append(
                _condition("timeout", timeout_seconds=60.0)
            )
        scenario = _scenario(document, config=config)
        scenario._prepare_route = lambda: None  # type: ignore[method-assign]
        scenario._setup_ego_spawn = lambda: OpenDrivePose(  # type: ignore[method-assign]
            road_id="1", lane_id=-1, s=0.0
        )
        scenario._spawn_npcs = lambda: None  # type: ignore[method-assign]
        scenario.setup()
        return scenario

    @staticmethod
    def _timeouts(scenario: Any) -> list[tuple[str, float]]:
        return [
            (c.label, c.timeout_seconds)
            for c in scenario._fail_conditions
            if isinstance(c, TimeoutCondition)
        ]

    def test_the_document_timeout_is_registered_beside_the_node(self) -> None:
        timeouts = self._timeouts(self._set_up())
        assert ("document_timeout", 30.0) in timeouts
        assert 60.0 in [seconds for _, seconds in timeouts]

    @pytest.mark.parametrize(("override", "expected"), [(None, 30.0), (45.0, 45.0)])
    def test_the_starter_ends_at_its_timeout_or_the_override(
        self, override: float | None, expected: float
    ) -> None:
        """No Timeout card of the starter's own cuts the run short (#3834)."""
        config = DeclarativeScenarioConfig(name="cut_in", timeout_seconds=override)
        timeouts = self._timeouts(self._set_up(config, with_node=False))
        assert timeouts == [("document_timeout", expected)]

    def test_the_hydra_override_is_what_gets_registered(self) -> None:
        config = DeclarativeScenarioConfig(name="cut_in", timeout_seconds=7.5)
        timeouts = self._timeouts(self._set_up(config))
        assert ("document_timeout", 7.5) in timeouts


class TestTheGateRecord:
    """A logical scenario with a gate leaves a record of each run (docs/gate.md)."""

    @staticmethod
    def _gated() -> DeclarativeScenario:
        from autoware_carla_scenario.authoring.models import (
            GateSpec,
            LaneSegment,
            RouteSearch,
        )
        from autoware_carla_scenario.gate.probe import GateProbe
        from autoware_carla_scenario.route.model import RouteMatch, RouteSegmentMatch

        scenario = _scenario()
        # Set after compiling: the starter document searches lanelets, which a
        # route search refuses; only the record is under test.
        scenario._document.route = RouteSearch(segments=[LaneSegment()])
        scenario._document.gate = GateSpec(min_success_rate=0.9)
        scenario._route_match = RouteMatch(
            (7, 8), 0.0, 5.0, (RouteSegmentMatch("lane", 0.0, 25.0, (7, 8)),), index=2
        )
        scenario._case_count = 5
        scenario._gate_probe = GateProbe()
        scenario._gate_probe.rows.append((0.0, 1.0, 0.2, 3.0))
        return scenario

    def test_a_run_of_a_gated_logical_scenario_is_recorded(self) -> None:
        from autoware_carla_scenario.conditions import ScenarioResult

        scenario = self._gated()
        record = scenario.gate_record(
            ScenarioResult(passed=True, message="ok", elapsed_seconds=3.0), "Left-1"
        )
        assert record is not None
        assert record.gate == {
            "min_runs": 1,
            "min_success_rate": 0.9,
            "coverage_items": [],
            "consistency_stations": 20,
            "consistency_min_runs": 2,
        }
        assert (record.case.index, record.case.lanelet_ids) == (2, (7, 8))
        assert record.case.case_count == 5
        assert not record.case.matches_counted
        assert record.case.segment_ends == (25.0,)
        assert record.case.segment_lanelets == (2,)
        # The runner names the outputs it wrote (scenario_runner._write_gate_record).
        assert record.files == {}
        assert record.ego == [(0.0, 1.0, 0.2, 3.0)]

    def test_an_unexpanded_run_records_that_it_counted_matches(self) -> None:
        # #3986: its count is of route matches, and the record says so.
        from autoware_carla_scenario.conditions import ScenarioResult

        scenario = self._gated()
        scenario._matches_counted = True
        record = scenario.gate_record(
            ScenarioResult(passed=True, message="ok", elapsed_seconds=3.0), "Left-1"
        )
        assert record is not None
        assert record.case.matches_counted

    def test_the_parameters_drawn_are_recorded_beside_the_case(self) -> None:
        # #2813: a sample's drawn values are no case of their own; the
        # expansion names them (scenario.route.drawn_params).
        from autoware_carla_scenario.conditions import ScenarioResult
        from autoware_carla_scenario.declarative import _drawn_params_setting

        scenario = self._gated()
        scenario._params = {"v": 10, "gap": 5.5, "unset": None}
        scenario._drawn_params = _drawn_params_setting(["gap"])
        record = scenario.gate_record(
            ScenarioResult(passed=True, message="", elapsed_seconds=1.0), "X"
        )
        assert record is not None
        assert record.case.parameters == "v=10"
        assert record.case.drawn_parameters == "gap=5.5"
        # Not told (a run not expanded, or by an older expansion): every
        # parameter is part of the case, as before.
        scenario._drawn_params = _drawn_params_setting(None)
        record = scenario.gate_record(
            ScenarioResult(passed=True, message="", elapsed_seconds=1.0), "X"
        )
        assert record is not None
        assert (record.case.parameters, record.case.drawn_parameters) == (
            "gap=5.5 v=10",
            "",
        )
        with pytest.raises(ValueError, match="scenario.route.drawn_params"):
            _drawn_params_setting("gap")

    def test_no_gate_no_record(self) -> None:
        from autoware_carla_scenario.conditions import ScenarioResult

        scenario = _scenario()
        assert (
            scenario.gate_record(
                ScenarioResult(passed=True, message="", elapsed_seconds=0.0), "X"
            )
            is None
        )

    def test_every_case_has_the_documents_digest(self) -> None:
        from autoware_carla_scenario.declarative import document_digest

        document = new_document()
        moved = document.model_copy(deep=True)
        moved.ui.actor_order = list(reversed(moved.ui.actor_order)) + ["x"]
        assert document_digest(document) == document_digest(moved)
        retitled = document.model_copy(deep=True)
        retitled.title = "Another"
        assert document_digest(document) != document_digest(retitled)


@pytest.mark.parametrize(
    ("driven_by", "stops"), [("autoware", True), ("autopilot", False)]
)
def test_an_autoware_ego_s_goal_is_where_it_stops(driven_by: str, stops: bool) -> None:
    # Autoware stops at its goal: a driver standing in for it is shown the road
    # ending there. An ego the TrafficManager drives is routed on through it.
    from autoware_carla_scenario.authoring.models import GoalSpec
    from autoware_carla_scenario.route.active import (
        clear_scenario_route,
        is_ego_stop,
    )

    document = new_document()
    assert document.ego is not None
    document.ego.driven_by = driven_by  # type: ignore[assignment]
    document.ego.goal = GoalSpec(lanelet_id=183, s=40.0)
    scenario = _scenario(document=document)
    try:
        scenario._prepare_route()
        assert is_ego_stop(Lanelet2Pose(lanelet_id=183, s=40.0)) is stops
    finally:
        clear_scenario_route()


class TestRoadUsersStopWithinTheirBounds:
    """A road user's routing run is braked to its stop at the end no harder
    than the document's ``<kind>_decel_max_mps2`` bound (its max)."""

    @staticmethod
    def _document_with_a_cyclist(bound: float | None = 4.0):
        from autoware_carla_scenario.authoring.models import (
            DocumentParameter,
            Entity,
        )

        document = new_document()
        npc = document.entity("npc1")
        assert npc is not None
        cyclist = Entity.model_validate(
            {
                **npc.model_dump(exclude_none=True),
                "id": "cyclist",
                "kind": "bicycle",
                "vehicle_type": "vehicle.bh.crossbike",
            }
        )
        document.entities.append(cyclist)
        document.parameters.append(
            DocumentParameter(
                name="bicycle_lateral_accel_max_mps2", default=1.0, max=2.0
            )
        )
        if bound is not None:
            document.parameters.append(
                DocumentParameter(
                    name="bicycle_decel_max_mps2", default=bound / 2, max=bound
                )
            )
        return document

    @staticmethod
    def _follow_run(entity: str, **kwargs: Any) -> Any:
        from autoware_carla_scenario.actions import RoutingAction, RoutingMode
        from autoware_carla_scenario.coordinate.poses import CarlaWorldPose
        from autoware_carla_scenario.trajectory.model import (
            Trajectory,
            TrajectoryVertex,
        )

        line = Trajectory(
            "line",
            [
                TrajectoryVertex(CarlaWorldPose(x, 0.0, 0.0, yaw=0.0), None)
                for x in (0.0, 20.0)
            ],
        )
        return RoutingAction(entity, trajectory=line, mode=RoutingMode.FOLLOW, **kwargs)

    def test_the_bounds_are_the_max_of_each_kind_s_parameter(self) -> None:
        from autoware_carla_scenario.declarative import road_user_decelerations

        document = self._document_with_a_cyclist(4.0)
        # The starter's vehicle bound, and the cyclist's: the max, not the
        # default a case draws.
        assert road_user_decelerations(document) == {"vehicle": 9.81, "bicycle": 4.0}

    def test_a_road_user_s_run_is_bound_by_its_kind(self) -> None:
        scenario = _scenario(document=self._document_with_a_cyclist(4.0))
        cyclist, car, ego = (
            self._follow_run("cyclist"),
            self._follow_run("npc1"),
            self._follow_run("ego"),
        )
        scenario._bound_end_braking("cyclist", cyclist)
        scenario._bound_end_braking("npc1", car)
        scenario._bound_end_braking("ego", ego)
        assert cyclist.end_deceleration == 4.0
        assert car.end_deceleration == 9.81
        assert ego.end_deceleration is None

    def test_a_tighter_bound_of_the_action_s_own_is_kept(self) -> None:
        scenario = _scenario(document=self._document_with_a_cyclist(4.0))
        tighter = self._follow_run("cyclist", end_deceleration=2.5)
        looser = self._follow_run("cyclist", end_deceleration=6.0)
        scenario._bound_end_braking("cyclist", tighter)
        scenario._bound_end_braking("cyclist", looser)
        assert tighter.end_deceleration == 2.5
        assert looser.end_deceleration == 4.0

    def test_a_kind_with_no_braking_bound_is_braked_as_before(self) -> None:
        scenario = _scenario(document=self._document_with_a_cyclist(None))
        run = self._follow_run("cyclist")
        scenario._bound_end_braking("cyclist", run)
        scenario._bound_end_braking(None, run)
        scenario._bound_end_braking("nobody", run)
        assert run.end_deceleration is None

    def test_an_action_that_runs_no_trajectory_is_left_alone(self) -> None:
        scenario = _scenario(document=self._document_with_a_cyclist(4.0))

        class _NotARun:
            end_deceleration = None

            def bound_end_deceleration(self, deceleration: Any) -> None:
                raise AssertionError("only a trajectory run is bound")

        scenario._bound_end_braking("cyclist", _NotARun())
