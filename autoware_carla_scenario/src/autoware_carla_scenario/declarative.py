"""Run an authored :class:`ScenarioDocument` on the existing scenario runtime.

:class:`DeclarativeScenario` is an ordinary :class:`BaseScenario`.  It owns no
tick loop, no condition evaluation and no result handling of its own: it reads a
compiled document and calls the same :meth:`~BaseScenario.register_pre_tick`,
:meth:`~BaseScenario.register_post_tick`,
:meth:`~BaseScenario.register_pass_condition` and
:meth:`~BaseScenario.register_fail_condition` hooks a hand-written scenario
would.  That is the whole point -- an authored scenario and a hand-written one
are the same thing to ``ScenarioRunner``.

Importing this module pulls in CARLA (via :class:`BaseScenario`), so the editor
never imports it; only a live scenario run does.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Sequence, Union

from .authoring.builders import instantiate_action, instantiate_condition
from .authoring.compiler import BuildContext, CompiledScenario, compile_document
from .authoring.models import PROP_KINDS, Entity, ScenarioDocument, color_attribute
from .authoring.persistence import load_document
from .authoring.registry import get_action_spec, get_condition_spec
from .authoring.road_user_bounds import bounds_of_document, road_user_kind
from .action_state import ActionState
from .actions._trajectory_run import TrajectoryRun
from .actions.base import TickTiming, check_required_blueprints
from .conditions import TimeoutCondition
from .signals import (
    build_controllers,
    clear_signal_controllers,
    register_signal_controller,
)
from .actions.spawn import SpawnAction
from .coordinate import (
    CarlaWorldPose,
    GroundProjectionConfig,
    Lanelet2Pose,
    snap_to_carla_road,
)
from .entity._spawn import SpawnTransform
from .entity.pedestrian_entity import PedestrianEntity, PedestrianEntityConfig
from .entity.vehicle_entity import (
    ANY_BICYCLE,
    ANY_MOTORCYCLE,
    BicycleEntity,
    MotorcycleEntity,
    VehicleEntity,
    VehicleEntityConfig,
)
from .gate.probe import GateProbe
from .route.model import ego_stop_depart_id
from .number_settings import finite_number_setting
from .run_timeout import check_run_timeout
from .scenario_base import BaseScenario, EgoConfig
from .value_text import shown

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

    from .conditions import ScenarioResult
    from .coordinate import OpenDrivePose
    from .gate.record import GateRecord
    from .route.model import EgoStopSpec, RouteMatch

logger = logging.getLogger(__name__)

#: CARLA's float's relative precision (single precision, 2^-23): a width
#: read from a box agrees with the same width written to it
#: (``_check_ego_width``).
_SINGLE_PRECISION = 2.0**-23

__all__ = [
    "DeclarativeScenario",
    "DeclarativeScenarioConfig",
    "TURN_LOOKAHEAD_M",
    "document_digest",
]

#: How far (m) before a route junction an ego the TrafficManager drives is told
#: which way to turn there -- within the turn action's own search distance.
TURN_LOOKAHEAD_M = 100.0

#: The NPC entity class an entity of a kind other than a plain vehicle is
#: spawned as: one that picks the server's blueprint of its kind.
_NPC_CLASSES: dict[str, type[VehicleEntity]] = {
    "motorcycle": MotorcycleEntity,
    "bicycle": BicycleEntity,
}


class _NotBuiltAction:
    """What an action a case leaves out (``enabled`` false) stands as, for
    the conditions that name it: an action that never started.

    It is never registered, so nothing ticks it; an ``action_state``
    condition (:class:`~autoware_carla_scenario.conditions.ActionStateCondition`)
    reads its :attr:`state`, which stays ``standbyState`` for the whole run:
    one waiting on ``completeState`` never holds, one on ``standbyState``
    always does.
    """

    def __init__(self, action_id: str) -> None:
        self.label = action_id
        self.state = ActionState.STANDBY


def document_digest(document: ScenarioDocument) -> str:
    """The SHA-256 of *document*'s content, its ``ui`` layout left out.

    What a gate record names the document by (``docs/gate.md``): records of
    one scenario id with different digests ran different versions of it.
    """
    import hashlib  # noqa: PLC0415
    import json  # noqa: PLC0415

    content = document.to_yaml_dict()
    content.pop("ui", None)
    text = json.dumps(content, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def road_user_decelerations(document: ScenarioDocument) -> dict[str, float]:
    """The hardest each kind of road user *document* places brakes (m/s²),
    by kind (``vehicle``, ``bicycle``, ...): the max of its
    ``<kind>_decel_max_mps2`` parameter
    (:func:`~.authoring.road_user_bounds.bounds_of_document`), where it
    gives one and it is positive.  A run of a road user's is braked to its
    stop at the end no harder (:meth:`DeclarativeScenario._bound_end_braking`).
    """
    settings = bounds_of_document(document.to_yaml_dict())["road_users"]
    suffix = "_decel_max_mps2"
    out: dict[str, float] = {}
    for name, value in settings.items():
        if not name.endswith(suffix):
            continue
        if math.isfinite(value) and value > 0.0:
            out[name[: -len(suffix)]] = float(value)
    return out


@dataclass
class DeclarativeScenarioConfig:
    """Hydra config group for a declarative scenario.

    An exported scenario package's YAML sets these; everything else about the
    scenario lives in the document, which is version-controlled next to it.

    Attributes:
        name: Registry name, matching what ``register_scenario`` was given.
        document_path: Path to ``document.yaml``.  Relative paths resolve
            against the current working directory; an exported package passes
            an absolute path from its ``register()``.
        timeout_seconds: Overrides the document's own timeout when set, so the
            usual ``scenario.timeout_seconds=...`` CLI override keeps working.
        spawn_overrides: Per-entity spawn overrides, ``{entity_id: {lanelet_id,
            s}}``.  The ego spawns through the framework's own
            ``ego.spawn_lanelet_id`` / ``ego.spawn_s`` keys; this sub-tree gives
            every *other* entity an equivalent addressable key so the
            lanelet-constraint sweeper can drive an NPC spawn with the same
            plain ``key=value`` overrides.  An exported package declares the
            keys in its YAML, so Hydra's struct mode accepts them.
        param_overrides: Per-node parameter overrides, ``{node_id: {field:
            value}}``.  The same channel as *spawn_overrides*, for the lanelet
            an action or a condition names: a document may leave that lanelet to
            the constraint sweeper too, and the sweeper only knows how to write
            a Hydra key.
        route: A logical scenario's route match, as ``scenario-expand``
            writes it (:meth:`~autoware_carla_scenario.route.model.RouteMatch.to_config`),
            with the expansion's ``case_count`` and ``drawn_params`` (the
            parameters drawn for the case, which its gate case does not key
            by).  Empty -- a run that was not expanded -- searches the map the run
            is on and takes the document's ``route.match_index``.
        route_exclude: The lanelets a run that was not expanded keeps its
            route off, as ``scenario-expand`` keeps its cases off those
            ``sweep.exclude`` names (#3835): a match is skipped when the ego's
            spawn or goal lanelet, or any lanelet of the route, is one of
            them, and ``route.match_index`` counts the matches left -- the
            expansion's cases, in its order.  An export writes
            ``${map.no_3d_model_lanelet_ids}``, the list its ``sweep.exclude``
            names for those keys; an expanded case, given its match, does not
            read it.
        params: The document's parameter values, ``{name: value}``
            (``scenario.params.<name>``), each in place of its default;
            ``None`` leaves the default.  A case of the document's sweep
            sets them; an exported package declares every parameter's key,
            ``null``.
        case_tags: The tags the case carries (``scenario.case_tags``, which
            an expansion of a sweep with ``tags`` writes); logged and
            recorded, read by nothing else.
    """

    name: str = "declarative"
    document_path: Optional[str] = None
    timeout_seconds: Optional[float] = None
    spawn_overrides: dict[str, Any] = field(default_factory=dict)
    param_overrides: dict[str, Any] = field(default_factory=dict)
    route: dict[str, Any] = field(default_factory=dict)
    route_exclude: list[int] = field(default_factory=list)
    params: dict[str, Any] = field(default_factory=dict)
    case_tags: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Refuse a spawn override's field other than ``lanelet_id`` / ``s``
        (:func:`check_spawn_override_fields`, #3879)."""
        check_spawn_override_fields(self.spawn_overrides)


class DeclarativeScenario(BaseScenario):
    """A :class:`BaseScenario` whose content comes from a :class:`ScenarioDocument`.

    Args:
        ego_config: Ego spawn configuration, built by the runner as usual.
        spawn_pose: Ego spawn pose from the Hydra config (``ego.spawn_lanelet_id``
            / ``ego.spawn_s``).  The lanelet-constraint sweeper overrides those
            keys, so a swept run reaches the scenario through the same path a
            hand-written one does.
        config: The Hydra config group; supplies ``document_path`` when
            *document* is not passed directly.
        ground_projection: Ground-projection settings for spawn snapping.
        document: A pre-loaded document, which takes precedence over
            ``config.document_path``.  The scenario works on a deep copy of
            it, so the run's overrides never reach the caller's object: one
            loaded document can build every case of a sweep (#2841).
            :attr:`document` is that copy, the overrides in it.

    Raises:
        ValueError: If neither *document* nor a readable ``document_path`` is
            given, an override is malformed (an ego spawn override among
            them, :meth:`_apply_spawn_overrides`), or ``config.timeout_seconds``
            is not positive and finite.
    """

    def __init__(
        self,
        ego_config: EgoConfig,
        spawn_pose: Lanelet2Pose,
        config: DeclarativeScenarioConfig | None = None,
        ground_projection: GroundProjectionConfig | None = None,
        document: ScenarioDocument | None = None,
    ) -> None:
        super().__init__(
            ego_config, spawn_pose=spawn_pose, ground_projection=ground_projection
        )
        self._config = config or DeclarativeScenarioConfig()
        if self._config.timeout_seconds is not None:
            # Refused now, before anything spawns, as the CLI refuses it:
            # True was a 1 s limit, and 0 or NaN failed only at the end of
            # setup() (#2936).  Checked only: the caller's config is not
            # written to (#2841).
            check_run_timeout(
                self._config.timeout_seconds, key="scenario.timeout_seconds"
            )
        # A copy: the overrides below write into the document, and the
        # caller's object must not carry one case's overrides into the next
        # (#2841).
        self._document = (
            document.model_copy(deep=True)
            if document is not None
            else self._load_document(self._config)
        )
        # Before the overrides fold a case's lanelets into the document: every
        # case of one logical scenario has the digest of the one document.
        # Only a gate record reads it.
        self._document_digest = (
            document_digest(self._document) if self._document.gate is not None else ""
        )
        # The map anchors the route search reads, from the document as
        # written, as the expansion's sweep.route has them: not from a case's
        # concrete document, where an ``enabled: ${on}`` false drops a card's
        # anchors the expansion keeps (#4488).  _prepare_route searches with
        # them, so the matches skipped agree.
        self._route_anchors: list[str] = self._document.route_anchors()
        self._route_match: Optional[RouteMatch] = None
        # Filled as the entities spawn (_spawn_npcs): where each one was
        # declared to spawn, by role -- None for one with no spawn of its own
        # to bring it in at.
        self._declared: dict[str, Optional[tuple["carla.Transform", Lanelet2Pose]]] = {}
        self._case_count = 0
        # Whether _case_count counts the route matches alone (a run that was
        # not expanded counted them itself): its gate case is judged by its
        # route, the unit of that count (#3986).
        self._matches_counted = False
        self._gate_probe: Optional[GateProbe] = None
        # The ego's spawn, goal and waypoints as the first setup() found them,
        # before the route was laid: every later setup() of this object (a
        # retry, a re-run) starts from them again (_prepare_route, #4102).
        self._configured_route: Optional[
            tuple[Optional[Lanelet2Pose], Optional[Lanelet2Pose], list[Lanelet2Pose]]
        ] = None
        # The ego stops' re-routing actions (``route.ego_stops``), by label
        # (``ego_stop_<i>_depart``): published beside the document's actions
        # in setup(), so an ``action_state`` condition can name one (#4138).
        # Planned anew by every _prepare_route().
        self._ego_stop_actions: dict[str, Any] = {}
        self._apply_spawn_overrides()
        self._apply_param_overrides()
        self._apply_ego_goal()
        # Compiling here (not in setup) surfaces an invalid document before the
        # runner has spent anything on a CARLA session.  A document with
        # parameters compiles at the values the run was given; from here on
        # the scenario runs that concrete document, every expression a number.
        self._params = _params_setting(self._config.params)
        self._case_tags = _tags_setting(self._config.case_tags)
        # The parameters the expansion drew for this case: recorded beside its
        # gate case, not as part of it (docs/gate.md, "Case coverage").
        self._drawn_params = _drawn_params_setting(
            (self._config.route or {}).get("drawn_params")
        )
        # The hardest each kind of road user brakes, by the bounds the
        # document's parameters give (their max): read off the document as
        # written, since the concrete one holds no parameters.
        self._road_user_decel: dict[str, float] = road_user_decelerations(
            self._document
        )
        self._compiled: CompiledScenario = compile_document(
            self._document, params=self._params
        )
        if self._params or self._case_tags:
            logger.info(
                "DeclarativeScenario '%s': parameters %s, tags %s",
                self._document.id,
                {k: v for k, v in self._params.items() if v is not None},
                self._case_tags,
            )
        self._document = self._compiled.document
        # After validation, which refuses a colour that is none.
        self._apply_ego_color()
        for warning in self._compiled.warnings:
            logger.warning("%s: %s", warning.path, warning.message)

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _load_document(config: DeclarativeScenarioConfig) -> ScenarioDocument:
        """Load the document named by *config*."""
        if not config.document_path:
            raise ValueError(
                "DeclarativeScenario needs either a document or config.document_path."
            )
        path = Path(config.document_path)
        if not path.is_file():
            raise ValueError(f"Scenario document not found: {path}")
        return load_document(path)

    def _apply_spawn_overrides(self) -> None:
        """Fold ``config.spawn_overrides`` into the document's entity spawns.

        This is how a swept NPC spawn reaches the scenario: the sweeper writes
        ``scenario.spawn_overrides.<entity>.lanelet_id=<id>`` and the value
        lands on the entity here, before compilation.

        Only null leaves a value as the document has it.  ``lanelet_id`` is a
        whole number (``int()`` alone read ``2.7`` as 2 and ``true`` as 1) and
        ``s`` a finite number, not a boolean or a blank (#2143); an override
        that is not a mapping is refused, naming its key, as is a field other
        than those two (:func:`check_spawn_override_fields`).

        An unknown entity is logged and skipped, a stale override being the
        run's opinion about a document.  The ego's is refused unless every
        field of it is null (the document's values): the ego spawns
        from ``spawn_pose`` (``ego.spawn_lanelet_id`` / ``ego.spawn_s``), so
        an override here would change :attr:`document` and not the run
        (#2841).  No export declares one; only a hand-written override does.

        Raises:
            ValueError: naming the key, ``scenario.spawn_overrides.<entity>``
                or ``scenario.spawn_overrides.<entity>.<field>``; for the
                ego's, naming ``ego.spawn_lanelet_id`` / ``ego.spawn_s``.
        """
        overrides = self._config.spawn_overrides or {}
        if not overrides:
            return
        # Checked again: the config may have been written to since it was
        # built.
        check_spawn_override_fields(overrides)
        # odd.sampler pulls openodd in; only a run with overrides needs it.
        from .odd.sampler import whole_number_setting  # noqa: PLC0415

        for entity_id, override in overrides.items():
            if override is None:
                continue
            key = f"scenario.spawn_overrides.{entity_id}"
            _check_override_mapping(key, override)
            entity = self._document.entity(str(entity_id))
            if entity is None:
                logger.warning(
                    "spawn_overrides names unknown entity %r; ignoring.", entity_id
                )
                continue
            if entity.kind == "ego":
                if all(value is None for value in override.values()):
                    # Every field null: the document's values, no override.
                    continue
                raise ValueError(
                    f"{key} overrides the ego, which spawns from "
                    "ego.spawn_lanelet_id / ego.spawn_s; override those instead"
                )
            lanelet_id = whole_number_setting(
                f"{key}.lanelet_id", override.get("lanelet_id")
            )
            if lanelet_id is not None:
                entity.spawn.lanelet_id = lanelet_id
            offset = override.get("s")
            if offset is not None:
                # A quoted number (``...s='3.5'``) is read as it spells, as it
                # always was; a boolean and a blank are no number (#2143,
                # #2398).
                entity.spawn.s.value = finite_number_setting(
                    f"{key}.s", offset, text=True
                )

    def _apply_param_overrides(self) -> None:
        """Fold ``config.param_overrides`` into the document's action/condition params.

        How a swept lanelet reaches a card: the sweeper writes
        ``scenario.param_overrides.<node>.<field>=<id>`` and the value lands on
        the node here, before compilation coerces it.  A node the document no
        longer has is logged and skipped rather than raised on -- an override is
        a run's opinion about a document, and a stale one must not make the
        scenario unrunnable.

        A list of records (a ``record_list`` field) is overridden one record's
        field at a time, ``...<field>.<index>.<sub>=<value>``: the value
        arrives as ``{index: {sub: value}}`` and is merged into that record.
        A whole list replaces the field as any other value does.  A single
        record (a ``record`` field) is overridden a field at a time,
        ``...<field>.<sub>=<value>``, merged into it.  A null sub-field keeps
        the record's value in both, as a null field keeps the node's; a
        record the node leaves unset takes the override's non-null fields,
        and stays unset when there are none.

        Raises:
            ValueError: When a node's override is not a mapping, naming
                ``scenario.param_overrides.<node>``, or a record's, naming
                ``scenario.param_overrides.<node>.<records>.<index>``.
        """
        for node_id, override in (self._config.param_overrides or {}).items():
            if override is None:
                continue
            _check_override_mapping(f"scenario.param_overrides.{node_id}", override)
            node = self._document.action(str(node_id)) or self._document.condition(
                str(node_id)
            )
            if node is None:
                logger.warning(
                    "param_overrides names unknown node %r; ignoring.", node_id
                )
                continue
            spec = get_action_spec(node.type) or get_condition_spec(node.type)
            records = {
                f.name for f in (spec.fields if spec else ()) if f.kind == "record_list"
            }
            singles = {
                f.name for f in (spec.fields if spec else ()) if f.kind == "record"
            }
            for name, value in override.items():
                if value is None:
                    continue
                current = node.params.get(str(name))
                if (
                    str(name) in records
                    and isinstance(current, list)
                    and isinstance(value, Mapping)
                ):
                    _merge_records(str(node_id), str(name), current, value)
                elif (
                    str(name) in singles
                    and (current is None or isinstance(current, dict))
                    and isinstance(value, Mapping)
                ):
                    # One record's fields: ``...<field>.<sub>=<value>``.
                    fields = {
                        str(sub): sub_value
                        for sub, sub_value in value.items()
                        if sub_value is not None
                    }
                    if current is None and not fields:
                        continue
                    node.params[str(name)] = {**(current or {}), **fields}
                else:
                    node.params[str(name)] = value

    def _apply_ego_goal(self) -> None:
        """Give the ego the goal the document names, unless the run named one.

        Where the ego is going belongs to the ego, so it lands on the scenario's
        ego config.  An exported package renders this same goal into
        ``ego.goal_lanelet_id``, which means a Hydra run arrives with it already
        on the config -- and a CLI override naming a different goal has to win,
        hence "unless".  Applying it here is what makes a document
        self-sufficient when the scenario is built directly, with an ego config
        the caller assembled itself.
        """
        ego = self._document.ego
        if self.goal_pose is not None or ego is None or ego.goal is None:
            return
        self.goal_pose = Lanelet2Pose(lanelet_id=ego.goal.lanelet_id, s=ego.goal.s)

    def _apply_ego_color(self) -> None:
        """Paint the ego the colour the document names, unless the run's ego
        config names one.

        The runner spawns the ego from :attr:`ego_config` after
        :meth:`setup`, so the colour lands there, as the goal does.
        """
        ego = self._document.ego
        if ego is None or ego.color is None or self.ego_config.color is not None:
            return
        self.ego_config.color = entity_color(ego)

    @property
    def document(self) -> ScenarioDocument:
        """The document this scenario runs: concrete, its case's values in
        place of every expression."""
        return self._document

    @property
    def params(self) -> dict[str, Any]:
        """The parameter values the run was given (``scenario.params``)."""
        return dict(self._params)

    @property
    def case_tags(self) -> list[str]:
        """The tags of the case this run runs (``scenario.case_tags``)."""
        return list(self._case_tags)

    @property
    def compiled(self) -> CompiledScenario:
        """The compiled plan built from :attr:`document`."""
        return self._compiled

    @property
    def timeout_seconds(self) -> float:
        """Effective timeout: the Hydra override when set, else the document's.

        :meth:`setup` registers it as a fail condition, so it bounds the run
        whatever timeout the runner would otherwise default to.
        """
        if self._config.timeout_seconds is not None:
            return float(self._config.timeout_seconds)
        return float(self._document.timeout_seconds)

    # ------------------------------------------------------------------
    # BaseScenario interface
    # ------------------------------------------------------------------

    def _start_signal_controllers(self) -> None:
        """Build the document's signal controllers and set them running.

        Registered as pre-tick callbacks rather than as actions: a controller
        is not something the storyboard does, it is a part of the road that
        keeps running underneath it, and registering it as an action would put
        it in the list an ``action_completed`` condition can name.  Each is
        also registered as an init callback that shows its phase 0
        (:meth:`~autoware_carla_scenario.signals.SignalController.prime`), so
        the wait for the ego and a policy's run-up see the junction the run
        starts from, frozen; the cycle itself still starts on the first tick.

        Cleared first, because the registry outlives a single scenario and a
        controller left over from the previous one would go on driving lights
        that this one never declared -- which reads in a report as this
        junction misbehaving.
        """
        clear_signal_controllers()
        controllers = build_controllers(
            self._document.map.traffic_signal_controllers,
            self._document.map.signal_groups,
        )
        for controller in controllers:
            register_signal_controller(controller)
            self.register_init(controller.prime)
            self.register_pre_tick(controller.tick)
        if controllers:
            logger.info(
                "DeclarativeScenario '%s': running %d signal controller(s): %s",
                self._document.id,
                len(controllers),
                ", ".join(c.name for c in controllers),
            )

    def _prepare_route(self) -> None:
        """Choose a logical scenario's route, and put the ego on it.

        The match an expansion wrote (``scenario.route``) is taken as it is;
        the ego's spawn and goal came with it.  Without one the route search
        runs on the loaded map and match ``route.match_index`` is taken of
        the matches an expansion would make cases of -- those the ego can be
        placed on, none through a lanelet of ``scenario.route_exclude``
        (:func:`~autoware_carla_scenario.sweeper.expand.find_placed_route_matches`,
        #3835), ``max_matches`` of them, the skipped ones not counted
        (#4227) -- the ego spawning ``ego_spawn_s`` along it and -- unless
        the run named a goal -- sent to its end.  Either way the route becomes the scenario's
        (:func:`~autoware_carla_scenario.route.set_scenario_route`), and the ego
        is sent along it: an Autoware ego through the route's lanelets as
        waypoints, an ego the TrafficManager drives by a turn at each of the
        route's junctions as it comes to it.

        Raises:
            ValueError: If ``scenario.route_exclude`` is not a list of whole
                numbers, the map has no matching route, every match is
                skipped, or fewer are left than ``match_index`` asks for.
        """
        from .coordinate.map_manager import MapManager  # noqa: PLC0415
        from .route import clear_scenario_route, set_scenario_route  # noqa: PLC0415
        from .route.model import RouteMatch, parse_route_search  # noqa: PLC0415

        clear_scenario_route()
        self._restore_configured_route()
        self._ego_stop_actions = {}
        search = self._document.route
        if search is None:
            ego = self._document.ego
            if (
                ego is not None
                and ego.driven_by == "autoware"
                and self.goal_pose is not None
            ):
                # Autoware stops at its goal: a driver standing in for it
                # (carla_driver) is shown the road ending there, rather than
                # driving on past it.
                from .route.active import set_ego_stops  # noqa: PLC0415

                set_ego_stops([self.goal_pose])
            return
        from .route.frame import RouteFrame  # noqa: PLC0415

        manager = MapManager.get_instance()
        lanelet_map, routing_graph = manager.lanelet_map, manager.routing_graph
        # With the anchors the document as written reads on its route, as
        # the expansion's sweep.route has them: the matches skipped agree.
        spec = parse_route_search(
            self._document.route_search_dict(anchors=self._route_anchors) or {}
        )
        if spec.ego_width_m is not None:
            self._check_ego_width(spec.ego_width_m)
        match = RouteMatch.from_config(self._config.route or {})
        # How many cases the expansion found on this map: what a gate's case
        # coverage is counted against (docs/gate.md).  A whole number, 0 or
        # more; absent or null is 0, but 2.5, true or "x" is refused (#2143).
        from .odd.sampler import whole_number_setting  # noqa: PLC0415

        case_count = whole_number_setting(
            "scenario.route.case_count",
            (self._config.route or {}).get("case_count"),
            minimum=0,
        )
        self._case_count = 0 if case_count is None else case_count
        self._matches_counted = False
        # The frame the ego was placed on, when the run laid the route on the
        # map itself: the scenario's route is laid on it, not again (#2266).
        placed_on: Optional[RouteFrame] = None
        # Route s of the ego's spawn, when the run placed it along the route.
        placed_at: Optional[float] = None
        if match is None:
            from .authoring.hydra_config import ROUTE_EXCLUDED_KEYS  # noqa: PLC0415
            from .sweeper.expand import find_placed_route_matches  # noqa: PLC0415

            excluded = _route_exclude_setting(self._config.route_exclude)
            # The matches an expansion makes its cases of, in its order: the
            # ego placed on each, none through an excluded lanelet (#3835),
            # max_matches of them, the skipped ones not counted (#4227).
            placed, skipped = find_placed_route_matches(
                spec,
                lanelet_map,
                routing_graph,
                lanelet2_path=manager.lanelet2_path if spec.needs_sight else None,
                exclude={key: excluded for key in ROUTE_EXCLUDED_KEYS},
                exclude_label="scenario.route_exclude",
                quiet=True,
            )
            if not placed and not skipped:
                raise ValueError(
                    f"DeclarativeScenario '{self._document.id}': no route of "
                    "this map matches the document's route search"
                )
            found = len(placed) + skipped
            if skipped:
                logger.info(
                    "DeclarativeScenario '%s': %d of the %d route match(es) "
                    "skipped, as an expansion skips them: the ego cannot be "
                    "placed on them, or they hold a lanelet "
                    "scenario.route_exclude names",
                    self._document.id,
                    skipped,
                    found,
                )
            if not placed:
                raise ValueError(
                    f"DeclarativeScenario '{self._document.id}': every one of "
                    f"the {found} route(s) of this map matching the "
                    "document's route search cannot place the ego or goes "
                    "through a lanelet scenario.route_exclude names "
                    f"({excluded})"
                )
            if spec.match_index >= len(placed):
                raise ValueError(
                    f"DeclarativeScenario '{self._document.id}': route.match_index "
                    f"is {spec.match_index}, but this map has {len(placed)} "
                    f"matching route(s) the ego can be placed on, none through "
                    f"a lanelet scenario.route_exclude names (of "
                    f"{found} found)"
                )
            chosen = placed[spec.match_index]
            match = chosen.match
            # Unexpanded, the run counts the matches itself, as the
            # expansion counts its route cases.  It knows no grid, so the
            # count is of matches alone, not of combinations on them: its
            # gate case says so, and is judged by its route (#3986).
            self._case_count = len(placed)
            self._matches_counted = True
            placed_on = chosen.frame
            (spawn_id, spawn_s), goal = chosen.spawn, chosen.goal
            placed_at = spec.ego_spawn_s
            # The route places the ego along it; across the lane and turned
            # against it is still what the run asked for.
            authored = self._spawn_pose
            self._spawn_pose = Lanelet2Pose(
                lanelet_id=spawn_id,
                s=spawn_s,
                t=authored.t if authored is not None else 0.0,
                heading=authored.heading if authored is not None else 0.0,
            )
            if goal is not None and self.goal_pose is None:
                self.goal_pose = Lanelet2Pose(lanelet_id=goal[0], s=goal[1])
        set_scenario_route(
            match,
            lanelet_map,
            routing_graph,
            frame=placed_on,
            kerb_pass=spec.kerb_pass,
            ego_length_m=spec.ego_length_m,
        )
        self._route_match = match
        logger.info(
            "DeclarativeScenario '%s': route match %d through lanelets %s "
            "(%.1f m, %d segment(s))",
            self._document.id,
            match.index,
            list(match.lanelet_ids),
            match.length,
            len(match.segments),
        )
        self._plan_ego_stops(spec.ego_stops, match, placed_at)
        self._send_ego_along(match, placed_at)

    def _check_ego_width(self, declared: float) -> None:
        """Say how a route search's ``ego_width_m`` compares with the vehicle
        the ego is driven as on this server (``ego.vehicle_type``, its box read
        as :func:`~.entity.fit.blueprint_sizes` reads it).

        The width is the one the route has to hold -- a specified ego's,
        which the vehicle a server has nearest it need not match (#4306).
        An expansion and a run read it from the same document, so both count
        the same list of matches whatever the vehicle (``match_index``);
        nothing is refused.  A vehicle wider than *declared* is warned of: it
        may drive out of a lane the search kept for the narrower width.
        """
        from .entity.fit import blueprint_sizes  # noqa: PLC0415

        blueprint = str(self.ego_config.vehicle_type)
        sizes = blueprint_sizes(self.world, [blueprint])
        if blueprint not in sizes:
            logger.warning(
                "DeclarativeScenario '%s': route.ego_width_m is %g m; this "
                "server has no %s (ego.vehicle_type) to compare it with",
                self._document.id,
                declared,
                blueprint,
            )
            return
        width = sizes[blueprint][1]
        if width > declared and not math.isclose(
            width, declared, rel_tol=_SINGLE_PRECISION
        ):
            logger.warning(
                "DeclarativeScenario '%s': the ego (%s, ego.vehicle_type) is "
                "%g m wide, %g m wider than the route's ego_width_m (%g m): it "
                "may leave a lane the route search kept",
                self._document.id,
                blueprint,
                width,
                width - declared,
                declared,
            )
            return
        logger.info(
            "DeclarativeScenario '%s': route.ego_width_m %g m, the ego (%s) "
            "%g m wide",
            self._document.id,
            declared,
            blueprint,
            width,
        )

    def _restore_configured_route(self) -> None:
        """Start laying the route from the ego's spawn, goal and waypoints as
        they were before the first :meth:`setup`.

        Laying the route writes them -- the spawn the route places the ego at,
        the first ego stop as its goal (:meth:`_plan_ego_stops`), the route's
        lanelets as its waypoints (:meth:`_send_ego_along`) -- and they live on
        the ego config, which outlasts an attempt.  The first call remembers
        them, and every later one restores them, so a retry or a re-run of
        this object lays the same route to the same goal as the first attempt
        did, not one towards the first attempt's first stop (#4102).
        """
        if self._configured_route is None:
            self._configured_route = (
                self._spawn_pose,
                self.goal_pose,
                list(self.waypoint_poses),
            )
            return
        spawn, goal, waypoints = self._configured_route
        self._spawn_pose = spawn
        self.goal_pose = goal
        self.waypoint_poses = waypoints

    def _plan_ego_stops(
        self,
        stops: "Sequence[EgoStopSpec]",
        match: "RouteMatch",
        spawn_s: Optional[float] = None,
    ) -> None:
        """Send the ego to its first stop, and on from each once it has stood
        there its dwell (``route.ego_stops``, docs/logical_scenarios.md).

        The goal the route gave the ego becomes its last leg's: the ego is
        routed to the first stop -- the route's lanelets up to it its
        waypoints, as for a goal (:meth:`_send_ego_along`) -- and a
        :class:`~autoware_carla_scenario.actions.RoutingAction` per stop
        re-routes it to the next stop, or the goal, once it has stood still
        for the stop's ``dwell_s`` within
        :data:`~autoware_carla_scenario.route.model.EGO_STOP_REACH_M` of it
        along the route.

        The stops must lie in order along the route, ahead of the ego's spawn
        (*spawn_s*, its route s; ``None`` measures the spawn pose) and before
        its goal: the ego is first routed to the first stop, and one behind
        its spawn it would never reach, nor depart from (#3544).

        Raises:
            ValueError: A stop the route cannot place, or stops not in order
                along the route, ahead of the spawn and before the goal.
        """
        if not stops:
            return
        goal = self.goal_pose
        if goal is None:
            logger.warning(
                "DeclarativeScenario '%s': route.ego_stops needs a goal for the "
                "ego (route.ego_goal, or its own); the ego is not stopped",
                self._document.id,
            )
            # Nothing departs: a condition naming a stop's departure sees it
            # never started, as it sees an action a case leaves out.
            for index in range(len(stops)):
                label = ego_stop_depart_id(index)
                self._ego_stop_actions[label] = _NotBuiltAction(label)
            return
        from .actions import RoutingAction  # noqa: PLC0415
        from .conditions import (  # noqa: PLC0415
            AndCondition,
            RouteProgressCondition,
            StandstillCondition,
        )
        from .conditions.comparison import ComparisonRule  # noqa: PLC0415
        from .constants import EGO_ROLE_NAME  # noqa: PLC0415
        from .route.active import scenario_route_frame  # noqa: PLC0415
        from .route.model import EGO_STOP_REACH_M  # noqa: PLC0415
        from .route.positions import resolve_route_pose  # noqa: PLC0415
        from .trajectory.model import RouteLanePose  # noqa: PLC0415

        frame = scenario_route_frame()
        places: list[tuple[Lanelet2Pose, float]] = []
        for index, stop in enumerate(stops):
            pose = resolve_route_pose(
                RouteLanePose(
                    ds=stop.ds,
                    offset=stop.offset,
                    anchor=stop.anchor or "start",
                    side=stop.side,
                ),
                frame,
            )
            if not isinstance(pose, Lanelet2Pose):  # A lane pose always is.
                raise ValueError(f"route.ego_stops[{index}] is not on a lane")
            places.append((pose, frame.route_s_of(pose.lanelet_id, pose.s)))
        goal_s = frame.route_s_of(goal.lanelet_id, goal.s)
        if spawn_s is None and self._spawn_pose is not None:
            try:
                spawn_s = frame.route_s_of(
                    self._spawn_pose.lanelet_id, self._spawn_pose.s
                )
            except ValueError:
                # A spawn not on the route's map: nothing to measure it by
                # (_spawn_route_s() warns of it); only the stops' order is
                # checked.
                spawn_s = None
        stops_s = [s for _, s in places]
        along = ([] if spawn_s is None else [spawn_s]) + stops_s + [goal_s]
        if any(b <= a for a, b in zip(along, along[1:])):
            # The authored place too: a ds before the route's start is
            # clamped to route s 0, which alone would mislead.
            authored = ", ".join(
                f"{stop.anchor or 'start'} {stop.ds:+g} m (route s {s:.1f} m)"
                for stop, s in zip(stops, stops_s)
            )
            if spawn_s is None:
                where, spawn = "before the ego's goal", ""
            else:
                where = "ahead of the ego's spawn and before its goal"
                spawn = f"spawn route s {spawn_s:.1f} m, "
            raise ValueError(
                f"route.ego_stops must lie in order along the route, {where}: "
                f"{authored}; {spawn}goal route s {goal_s:.1f} m"
            )
        ids = list(match.lanelet_ids)
        targets = [pose for pose, _ in places[1:]] + [goal]
        for index, ((pose, s), target) in enumerate(zip(places, targets)):
            first = ids.index(pose.lanelet_id) + 1 if pose.lanelet_id in ids else 0
            last = (
                ids.index(target.lanelet_id) if target.lanelet_id in ids else len(ids)
            )
            dwell = stops[index].dwell_s
            depart = RoutingAction(
                EGO_ROLE_NAME,
                target,
                condition=AndCondition(
                    [
                        RouteProgressCondition(
                            EGO_ROLE_NAME,
                            s - EGO_STOP_REACH_M,
                            label=f"ego_stop_{index}_reached",
                        ),
                        RouteProgressCondition(
                            EGO_ROLE_NAME,
                            s + EGO_STOP_REACH_M,
                            ComparisonRule.LESS_THAN_OR_EQUAL,
                            label=f"ego_stop_{index}_not_passed",
                        ),
                        StandstillCondition(
                            EGO_ROLE_NAME,
                            dwell,
                            label=f"ego_stop_{index}_dwell",
                        ),
                    ],
                    label=f"ego_stop_{index}_done",
                ),
                ground_projection=self._ground_projection,
                waypoints=[
                    Lanelet2Pose(lanelet_id=lanelet_id, s=0.0)
                    for lanelet_id in ids[first:last]
                ],
                label=ego_stop_depart_id(index),
            )
            self._ego_stop_actions[depart.label] = depart
            self.register_pre_tick(depart)
        logger.info(
            "DeclarativeScenario '%s': the ego stops %d time(s) on its way, at "
            "route s %s m",
            self._document.id,
            len(places),
            [round(s, 1) for _, s in places],
        )
        self.goal_pose = places[0][0]
        from .route.active import set_ego_stops  # noqa: PLC0415

        set_ego_stops([pose for pose, _ in places])

    def _spawn_route_s(self) -> float:
        """Route s of the ego's spawn pose on the scenario's route.

        Measured as a :class:`~autoware_carla_scenario.conditions.RouteProgressCondition`
        measures the ego (:meth:`~autoware_carla_scenario.route.frame.RouteFrame.route_s_of`);
        0.0 -- the route's start -- with no spawn pose, or one on a lanelet
        the map does not have.
        """
        spawn = self._spawn_pose
        if spawn is None:
            return 0.0
        from .route.active import scenario_route_frame  # noqa: PLC0415

        try:
            return scenario_route_frame().route_s_of(spawn.lanelet_id, spawn.s)
        except ValueError:
            logger.warning(
                "The ego's spawn (lanelet %s) is not on the route's map; its "
                "turns are armed from the route's start",
                spawn.lanelet_id,
                exc_info=True,
            )
            return 0.0

    def _abreast_of_spawn(self, ids: list[int]) -> int:
        """Where *ids* (the route's lanelets) are waypoints from, for an ego
        spawned off them: after the route lanelet its spawn is abreast of.

        An ego spawned lanes across from the route (``ego_spawn_d_lane``) is
        on none of its lanelets; a waypoint at the start of the one beside it
        would be behind it, and the route to it would go round a loop (#3520).
        0 -- every lanelet -- with no spawn pose, or one the route has no
        lanelet abreast of.
        """
        if self._spawn_pose is None:
            return 0
        from .route.active import scenario_route_frame  # noqa: PLC0415

        try:
            abreast, _s = scenario_route_frame().locate(self._spawn_route_s())
        except ValueError:
            return 0
        return ids.index(abreast) + 1 if abreast in ids else 0

    def _send_ego_along(
        self, match: "RouteMatch", spawn_s: Optional[float] = None
    ) -> None:
        """Make the route the ego's: waypoints with a goal, turns without one.

        With a goal, the route's lanelets between the ego's spawn and goal
        lanelets become its waypoints (unless some were configured), which the
        ego's :class:`~autoware_carla_scenario.actions.RoutingAction` hands it:
        an Autoware ego plans the matched route rather than the shortest one,
        and one a traffic backend drives is handed the whole route as one path
        (:meth:`~autoware_carla_scenario.traffic.driven.BackendDriven.route_to`).
        Without one -- only an ego driven for it may have none -- nothing is
        handed over, and the ego is turned at each junction ahead of its spawn
        instead (*spawn_s*, its route s; ``None`` measures the spawn pose).

        A turn means "at the next junction", so one behind the spawn would be
        taken at the junction after it (#3454): a junction the ego spawns past
        is skipped, and so is one it spawns in -- the turn would skip the
        junction the ego is in, as the TrafficManager is already on its way
        through it.
        """
        if self.ego_requires_goal or self.goal_pose is not None:
            if self.waypoint_poses:
                return
            ids = list(match.lanelet_ids)
            spawn = self._spawn_pose.lanelet_id if self._spawn_pose else None
            goal = self.goal_pose.lanelet_id if self.goal_pose else None
            first = (
                ids.index(spawn) + 1 if spawn in ids else self._abreast_of_spawn(ids)
            )
            last = ids.index(goal) if goal in ids else len(ids)
            self.waypoint_poses = [
                Lanelet2Pose(lanelet_id=lanelet_id, s=0.0)
                for lanelet_id in ids[first:last]
            ]
            return
        from .conditions import RouteProgressCondition  # noqa: PLC0415
        from .actions import TurnAction  # noqa: PLC0415
        from .constants import EGO_ROLE_NAME  # noqa: PLC0415
        from .traffic import TurnDirection  # noqa: PLC0415

        if spawn_s is None:
            spawn_s = self._spawn_route_s()
        # The first turn is armed from the spawn, not the route's start.
        previous_exit = spawn_s
        for index, junction in enumerate(match.junctions):
            if junction.start <= spawn_s:
                logger.info(
                    "Route junction %d (route s %.1f-%.1f m) is not ahead of "
                    "the ego's spawn (route s %.1f m); the ego is not turned "
                    "there",
                    index,
                    junction.start,
                    junction.end,
                    spawn_s,
                )
                previous_exit = max(previous_exit, junction.end)
                continue
            if junction.turn not in ("left", "right", "straight"):
                logger.warning(
                    "Route junction %d turns both ways (%s); the ego is not "
                    "steered through it",
                    index,
                    junction.turn,
                )
                previous_exit = junction.end
                continue
            arm_at = max(previous_exit, junction.start - TURN_LOOKAHEAD_M)
            self.register_pre_tick(
                TurnAction(
                    EGO_ROLE_NAME,
                    TurnDirection(junction.turn),
                    condition=RouteProgressCondition(
                        EGO_ROLE_NAME, arm_at, label=f"route_junction_{index}_ahead"
                    ),
                    label=f"route_turn_{index}",
                )
            )
            previous_exit = junction.end

    def setup(self) -> None:
        """Spawn the entities and register the document's actions and assertions."""
        self._prepare_route()
        if self._document.gate is not None and self._route_match is not None:
            # The ego's drive in the route's frame, for the gate's trajectory
            # criteria (docs/gate.md).
            self._gate_probe = GateProbe()
            self.register_post_tick(self._gate_probe)
        od_pose: OpenDrivePose = self._setup_ego_spawn()
        logger.info(
            "DeclarativeScenario '%s': ego spawned on OpenDRIVE road '%s'",
            self._document.id,
            od_pose.road_id,
        )

        self._spawn_npcs()
        self._start_signal_controllers()

        ctx = BuildContext(scenario=self)
        # The ego stops' departures first, under their labels: an
        # ``action_state`` condition may wait on one (#4138).  The validator
        # refuses a document action of the same id, so none is overwritten.
        ctx.actions.update(self._ego_stop_actions)
        # An action this case leaves out (``enabled`` false, or its entity's)
        # is not built; a condition naming it sees it never started.
        for entity_id in self._compiled.disabled_entities:
            logger.info(
                "DeclarativeScenario '%s': %s is disabled in this case: not spawned",
                self._document.id,
                entity_id,
            )
        for action_id in self._compiled.disabled_actions:
            ctx.actions[action_id] = _NotBuiltAction(action_id)
            logger.info(
                "DeclarativeScenario '%s': action %s is disabled in this case: "
                "not built",
                self._document.id,
                action_id,
            )

        for compiled_action in self._compiled.actions:
            action = instantiate_action(compiled_action, ctx)
            self._bound_end_braking(compiled_action.node.actor, action)
            # Published under the document's own id so an ``action_completed``
            # condition -- possibly one built earlier, in another action's
            # trigger -- can find it.
            ctx.actions[compiled_action.node.id] = action
            if isinstance(action, SpawnAction) and action.entity_name:
                self._declare_spawn(action)
            # The phase is read from the document, not from the action: `init`
            # is not a tick position, and an action that has to happen before
            # the loop -- a goal the ego needs to become ready -- would never be
            # performed if it were registered on the loop.
            phase = compiled_action.node.phase
            if phase == "init":
                self.register_init(action)
            elif action.timing is TickTiming.POST_TICK:
                self.register_post_tick(action)
            else:
                self.register_pre_tick(action)
            logger.info(
                "Registered action %s (%s) on %s in %s",
                action.label,
                compiled_action.spec.type_id,
                compiled_action.actor_role or "world",
                phase,
            )

        self._register_selectors(ctx)
        self._run_speed_caps_last()

        for compiled_condition in self._compiled.pass_conditions:
            self.register_pass_condition(instantiate_condition(compiled_condition, ctx))
        for compiled_condition in self._compiled.fail_conditions:
            self.register_fail_condition(instantiate_condition(compiled_condition, ctx))
        for compiled_condition in self._compiled.invalid_conditions:
            self.register_invalid_condition(
                instantiate_condition(compiled_condition, ctx)
            )
        # The document's own timeout, registered here rather than left to the
        # runner's default: a document with a ``timeout`` node of its own
        # would otherwise lose it, since the runner adds no default to a
        # scenario that already has a timeout.
        self.register_fail_condition(
            TimeoutCondition(self.timeout_seconds, label="document_timeout")
        )

        logger.info(
            "DeclarativeScenario '%s': %d action(s), %d pass / %d fail / "
            "%d invalid condition(s)",
            self._document.id,
            len(self._compiled.actions),
            len(self._compiled.pass_conditions),
            len(self._compiled.fail_conditions),
            len(self._compiled.invalid_conditions),
        )

    def _bound_end_braking(self, actor_id: Optional[str], action: Any) -> None:
        """Hold the stop at the end of *action*'s run, a trajectory run of
        the road user *actor_id*, to how hard the scenario says its kind
        brakes at most (``<kind>_decel_max_mps2``,
        :mod:`.authoring.road_user_bounds`): a ``follow`` vehicle braked
        there no harder than that
        (:meth:`~.actions._trajectory_run.TrajectoryRun.bound_end_deceleration`).
        An action given its own bound keeps the tighter of the two.
        Nothing for the ego, a prop, an action of no entity, or a kind the
        document gives no braking bound of: braked on full brake, as it was.
        """
        if not isinstance(action, TrajectoryRun) or actor_id is None:
            return
        entity = self._document.entity(actor_id)
        if entity is None:
            return
        kind = road_user_kind(entity.concrete_kind, {})
        bound = None if kind is None else self._road_user_decel.get(kind)
        if bound is None:
            return
        given = action.end_deceleration
        action.bound_end_deceleration(bound if given is None else min(given, bound))

    def _register_selectors(self, ctx: BuildContext) -> None:
        """The document's entity selectors (:mod:`.actions.entity_selection`),
        picked by one action registered first among the pre-tick actions:
        every tick picks before any action reads a pick."""
        from .actions.entity_selection import (  # noqa: PLC0415
            EntitySelectionAction,
            Selector,
            SelectorCandidate,
        )

        if not self._compiled.selectors:
            return
        built = tuple(
            Selector(
                role=s.role,
                candidates=tuple(
                    SelectorCandidate(
                        role=c.role,
                        where=None
                        if c.where is None
                        else instantiate_condition(c.where, ctx),
                    )
                    for c in s.candidates
                ),
                pick=s.pick.type,
                of=s.of_role,
                within_m=s.pick.within_m,
                same_lane=s.pick.same_lane,
            )
            for s in self._compiled.selectors
        )
        action = EntitySelectionAction(built)
        self.register_pre_tick(action)
        # First: an action registered before it would read last tick's picks.
        self._pre_tick_actions.remove(action)
        self._pre_tick_actions.insert(0, action)
        logger.info(
            "DeclarativeScenario '%s': %d entity selector(s), picked each tick",
            self._document.id,
            len(built),
        )

    def _run_speed_caps_last(self) -> None:
        """Move the speed caps (:class:`~.actions.speed_cap.SpeedCapAction`)
        to the end of the pre-tick actions, in their order: each caps the
        target the speed cards commanded, so it acts after all of them."""
        from .actions.speed_cap import SpeedCapAction  # noqa: PLC0415

        caps = [a for a in self._pre_tick_actions if isinstance(a, SpeedCapAction)]
        for cap in caps:
            self._pre_tick_actions.remove(cap)
        self._pre_tick_actions.extend(caps)

    def is_done(self) -> bool:
        """Always ``False`` -- termination is driven by the pass/fail conditions."""
        return False

    # ------------------------------------------------------------------
    # Gate
    # ------------------------------------------------------------------

    def gate_record(
        self, result: "ScenarioResult", file_stem: str
    ) -> "Optional[GateRecord]":
        """What this run leaves for its logical scenario's gate, or ``None``.

        ``None`` for a document with no gate, and for a run that never chose
        a route (it raised before).  The runner names the outputs it wrote
        beside it and writes it as ``{file_stem}_gate.json``
        (``docs/gate.md``).
        """
        from .coordinate.map_manager import MapManager  # noqa: PLC0415
        from .gate.record import GateCase, GateRecord  # noqa: PLC0415
        from .world_reset import short_map_name  # noqa: PLC0415

        gate = self._document.gate
        match = self._route_match
        if gate is None or match is None:
            return None
        map_name = self._document.map.name
        try:
            carla_map = MapManager.get_instance().carla_map
            if carla_map is not None:
                map_name = short_map_name(carla_map.name)
        except Exception:  # noqa: BLE001 -- the document's name stands in
            logger.debug("no CARLA map to name the gate case by", exc_info=True)
        failure = result.failure
        return GateRecord(
            scenario=self._document.id,
            title=self._document.title,
            digest=self._document_digest,
            gate=gate.to_dict(),
            case=GateCase(
                map=map_name,
                index=match.index,
                lanelet_ids=tuple(int(v) for v in match.lanelet_ids),
                case_count=self._case_count,
                segment_kinds=tuple(seg.kind for seg in match.segments),
                segment_ends=tuple(float(seg.end) for seg in match.segments),
                segment_lanelets=tuple(len(seg.lanelet_ids) for seg in match.segments),
                parameters=_parameters_text(
                    self._params, lambda name: name not in self._drawn_params
                ),
                drawn_parameters=_parameters_text(
                    self._params, lambda name: name in self._drawn_params
                ),
                matches_counted=self._matches_counted,
            ),
            passed=result.passed,
            message=result.message,
            elapsed_seconds=result.elapsed_seconds,
            failure_category=(
                None if failure is None else failure.to_dict()["category"]
            ),
            invalid=result.invalid is not None,
            ego=list(self._gate_probe.rows) if self._gate_probe is not None else [],
        )

    # ------------------------------------------------------------------
    # Entity spawning
    # ------------------------------------------------------------------

    def _parked(self, entity: Entity) -> bool:
        """Whether *entity* waits out of the world with no lanelet of its own.

        A logical scenario's road users are brought in by their actions, on
        whatever map the route was found; the lanelet a hidden one spawns on
        would name a lanelet of one map only, so it is not asked for.
        """
        return entity.spawn.hidden and (
            self._document.route is not None or entity.spawn.lanelet_id <= 0
        )

    def _parked_declared(
        self, entity: Entity, world: "carla.World"
    ) -> Optional[tuple["carla.Transform", Lanelet2Pose]]:
        """Where a parked *entity* was declared to spawn, as a pose it is
        brought in at would be (a vehicle snapped to the road, a pedestrian
        not): ``None`` on lanelet 0 or less, or on one this map does not have
        (said) -- a logical scenario's lanelet names a lanelet of one map."""
        from .coordinate.transform import to_carla_world  # noqa: PLC0415

        if entity.spawn.lanelet_id <= 0:
            return None
        pose = _spawn_pose(entity)
        try:
            if entity.concrete_kind == "pedestrian":
                at = to_carla_world(pose)
            else:
                at = snap_to_carla_road(
                    pose, world, ground_projection=self._ground_projection
                )
        except Exception:  # noqa: BLE001 -- said; it is just not brought in
            logger.warning(
                "%s: its spawn, lanelet %d, is not on this map: a Spawn card "
                "with no place will not bring it in",
                entity.id,
                entity.spawn.lanelet_id,
                exc_info=True,
            )
            return None
        return (at.to_carla_transform(), pose)

    def _declare_spawn(self, action: SpawnAction) -> None:
        """Tell an entity's *action* where the entity was declared to spawn,
        which it is brought in at with no place of its own (#2014)."""
        declared = self._declared.get(action.entity_name)
        if declared is None:
            action.declare_spawn(None)
            return
        transform, lane = declared
        action.declare_spawn(CarlaWorldPose.from_carla_transform(transform), lane)

    def _spawn_npcs(self) -> None:
        """Spawn every non-ego entity at its document spawn position; declare
        a hidden one (``spawn.hidden``) without spawning it.

        A hidden entity is in the scenario from the start -- registered, so
        an action or a condition can name it -- but has no place and no
        actor in CARLA until its Spawn action brings it in (``pending``:
        :meth:`~.entity.vehicle_entity.VehicleEntity.defer`).  Its box is
        read now (:func:`~.entity.fit.blueprint_sizes`), while the world can
        still be ticked, for the place it is brought in at to be cleared for.

        A prop entity (:data:`~.authoring.models.PROP_KINDS`) is put in as a
        prop (:meth:`_place_prop`), every one's blueprint checked against the
        server before any entity is spawned.
        """
        world = self.world
        self._declared = {}
        npcs = self._compiled.npcs
        props = {
            entity.id: self._place_prop(entity, world)
            for entity in npcs
            if entity.concrete_kind in PROP_KINDS
        }
        placed = [place for place in props.values() if place is not None]
        library = world.get_blueprint_library() if placed else None
        # As the runner checks the actions' props, but now: they are put now.
        check_required_blueprints(placed, world, library)
        deferred: list[tuple[Union[VehicleEntity, PedestrianEntity], str]] = []
        for entity in npcs:
            hidden = entity.spawn.hidden
            if entity.id in props:
                place = props[entity.id]
                if place is not None:
                    place.apply(world, library=library)
                continue
            made: Union[VehicleEntity, PedestrianEntity]
            if entity.concrete_kind == "pedestrian":
                made = self._build_pedestrian(entity, world)
            else:
                made = self._build_npc(entity, world)
            if hidden:
                deferred.append((made, made.defer(world)))
            else:
                made.spawn(world)
            if isinstance(made, PedestrianEntity):
                self.register_pedestrian(made)
            else:
                self.register_entity(made)
            logger.info(
                "%s %s %s (%s) on lanelet %d at s=%.1f",
                "Declared, not spawned until brought in," if hidden else "Spawned",
                entity.concrete_kind,
                entity.id,
                self._compiled.role_of(entity.id),
                entity.spawn.lanelet_id,
                entity.spawn.s.value,
            )
        if len(deferred) > 0:
            from .entity.fit import blueprint_centres, blueprint_sizes  # noqa: PLC0415

            ids = [blueprint for _, blueprint in deferred]
            sizes = blueprint_sizes(world, ids)
            centres = blueprint_centres(world, ids)
            for declared, blueprint in deferred:
                declared.deferred_size = sizes.get(blueprint)
                declared.deferred_centre = centres.get(blueprint)

    def _place_prop(
        self, entity: Entity, world: "carla.World"
    ) -> Optional[SpawnAction]:
        """Declare the prop *entity* -- a static obstacle no traffic drives
        and no entity registry holds -- and, unless it is spawned hidden,
        return the action that puts it at its spawn, on the road surface
        under it.  Either way it is put in as a Spawn card's prop is
        (:class:`SpawnAction`'s *actor_prop*), under its role, by which a
        condition finds it as it finds a road user; hidden, its Spawn card
        puts it in."""
        role = self._compiled.role_of(entity.id)
        transform = self._declare(entity, world, snapped=False)
        if entity.spawn.hidden:
            logger.info(
                "Declared, not spawned until brought in, prop %s (%s)",
                entity.id,
                role,
            )
            return None
        return SpawnAction(
            role,
            label=entity.id,
            position=CarlaWorldPose.from_carla_transform(transform),
            actor_prop=entity.blueprint,
        )

    def _build_pedestrian(
        self, entity: Entity, world: "carla.World"
    ) -> PedestrianEntity:
        """Return the :class:`PedestrianEntity` for *entity*.

        Deliberately **not** snapped to the road.  ``snap_to_carla_road`` puts a
        pose on the nearest driving surface, which for a pedestrian is the one
        place it must not start: the lanelet an author picks for a walker is a
        crossing or a footway, and snapping would move it into the carriageway
        and call that a spawn.

        The cost is that a pedestrian's z comes from the Lanelet2 map rather
        than from CARLA's mesh, so a map whose footway heights are wrong puts
        the walker slightly above or below the pavement.  That is visible and
        fixable; a pedestrian standing in the road is neither.

        Its ``posture`` goes on its config, and a posture other than
        ``standing`` is held from when it is registered to the end of the
        run (:meth:`~.scenario_base.BaseScenario.register_pedestrian`).
        """
        transform = self._declare(entity, world, snapped=False)
        return PedestrianEntity(
            PedestrianEntityConfig(
                role_name=self._compiled.role_of(entity.id),
                spawn_location=SpawnTransform(transform),
                walker_type=entity.blueprint,
                # Held from when it is registered (register_pedestrian).
                posture=entity.concrete_posture,
            )
        )

    def _build_npc(self, entity: Entity, world: "carla.World") -> VehicleEntity:
        """Return the :class:`VehicleEntity` for *entity*, snapped to the road:
        a :class:`MotorcycleEntity` for a ``motorcycle``, a
        :class:`BicycleEntity` for a ``bicycle``."""
        vehicle_type = _vehicle_type(entity, world)
        npc_class = _NPC_CLASSES.get(entity.concrete_kind, VehicleEntity)
        return npc_class(
            VehicleEntityConfig(
                # The role the compiler already resolved every condition to.
                # Deriving it a second time here is how a vehicle ends up
                # spawned under a name no condition is watching.
                role_name=self._compiled.role_of(entity.id),
                spawn_location=SpawnTransform(
                    self._declare(entity, world, snapped=True)
                ),
                vehicle_type=vehicle_type,
                initial_speed_kmh=float(entity.initial_speed_kmh),
                spawn_retry_max_count=self.ego_config.spawn_retry_max_count,
                spawn_retry_t_step=self.ego_config.spawn_retry_t_step,
                spawn_retry_z_step=self.ego_config.spawn_retry_z_step,
                ground_projection=self._ground_projection,
                color=entity_color(entity),
            )
        )

    def _declare(
        self, entity: Entity, world: "carla.World", *, snapped: bool
    ) -> "carla.Transform":
        """Note where *entity* was declared to spawn (``_declared``) and
        return the transform it spawns at: its Lanelet2 spawn in CARLA,
        *snapped* to the road (a vehicle; a pedestrian is not).  A parked
        one (:meth:`_parked`) is declared at no place: its Spawn action's
        place is the one it spawns at."""
        role = self._compiled.role_of(entity.id)
        if self._parked(entity):
            import typesafe_carla.carla as carla  # noqa: PLC0415

            self._declared[role] = self._parked_declared(entity, world)
            return carla.Transform()
        pose = _spawn_pose(entity)
        if snapped:
            # Snapped as the Lanelet2 pose it was authored as.
            at = snap_to_carla_road(
                pose, world, ground_projection=self._ground_projection
            )
        else:
            from .coordinate.transform import to_carla_world  # noqa: PLC0415

            at = to_carla_world(pose)
        transform = at.to_carla_transform()
        self._declared[role] = (transform, pose)
        return transform


def entity_color(entity: Entity) -> Optional[str]:
    """*entity*'s colour as its blueprint's ``color`` attribute takes it,
    ``"R,G,B"``: its :attr:`~.authoring.models.Entity.color` read by
    :func:`~.authoring.models.color_attribute`; ``None`` for none."""
    if entity.color is None:
        return None
    return color_attribute(entity.color)


#: The blueprint a motorcycle or a bicycle of ``vehicle_type: auto`` with no
#: size is spawned as -- whichever of its kind the server has, which its
#: entity picks when it spawns -- by kind; a size chooses among its kind's
#: blueprints (``base_type``) instead.
_ANY_TWO_WHEELER = {"motorcycle": ANY_MOTORCYCLE, "bicycle": ANY_BICYCLE}


def _vehicle_type(entity: Entity, world: "carla.World") -> str:
    """*entity*'s blueprint: the one it names, or with ``vehicle_type: auto``
    the vehicle of *world* nearest its size (the kind's default where there
    is none).  A motorcycle or a bicycle is chosen so among its kind's
    blueprints (their ``base_type``), and with no size is whichever of its
    kind the server has."""
    from .authoring.models import AUTO_MODEL, DEFAULT_MODELS  # noqa: PLC0415

    if entity.blueprint != AUTO_MODEL:
        return entity.blueprint
    kind = entity.concrete_kind
    two_wheeler = _ANY_TWO_WHEELER.get(kind)
    if two_wheeler is not None and entity.size is None:
        # Its entity picks the server's motorcycle or bicycle when it spawns.
        return two_wheeler
    base_type = None if two_wheeler is None else kind
    from .entity.fit import bounded_vehicle, fitted_vehicle  # noqa: PLC0415

    if entity.size is not None and entity.size.bounds.ranged:
        bounds = entity.size.bounds
        picked = bounded_vehicle(world, *bounds, base_type=base_type)
        if picked is None:
            raise ValueError(
                f"no blueprint fits {entity.id} on this server: no "
                f"{base_type or 'vehicle'}'s box lies in {_bounds_text(bounds)}"
            )
        logger.info(
            "%s: %s, the vehicle nearest the middle of %s",
            entity.id,
            picked,
            _bounds_text(bounds),
        )
        return picked
    if entity.size is not None:
        length, width = entity.size.metres
        height = entity.size.bounds.height[0]
        # A height only where there is one: without, the fit is by the
        # length and width alone, as before.
        extra = {} if height is None else {"height": height}
        chosen = fitted_vehicle(world, length, width, base_type=base_type, **extra)
        if chosen is not None:
            logger.info(
                "%s: %s, the vehicle nearest %.2f x %.2f%s m",
                entity.id,
                chosen,
                length,
                width,
                "" if height is None else f" x {height:.2f}",
            )
            return chosen
    if two_wheeler is not None:
        logger.warning(
            "%s: this server has no %s to fit its size; spawned as whichever " "it has",
            entity.id,
            kind,
        )
        return two_wheeler
    fallback = DEFAULT_MODELS[entity.concrete_kind]
    logger.warning(
        "%s: no vehicle of this server fits its size; spawned as %s",
        entity.id,
        fallback,
    )
    return fallback


def _bounds_text(bounds: Any) -> str:
    """*bounds* (:class:`~.authoring.models.SizeBounds`) as said in a log:
    ``length 6.00-12.00 m, width <= 2.50 m``."""
    parts = []
    for name, (target, low, high) in zip(("length", "width", "height"), bounds):
        if low is not None and high is not None:
            parts.append(f"{name} {low:.2f}-{high:.2f} m")
        elif low is not None:
            parts.append(f"{name} >= {low:.2f} m")
        elif high is not None:
            parts.append(f"{name} <= {high:.2f} m")
        elif target is not None:
            parts.append(f"{name} ~{target:.2f} m")
    return ", ".join(parts)


def _spawn_pose(entity: Entity) -> Lanelet2Pose:
    """Return *entity*'s spawn as the Lanelet2 pose it was authored as."""
    spawn = entity.spawn
    return Lanelet2Pose(
        lanelet_id=spawn.lanelet_id,
        s=float(spawn.s.value),
        t=spawn.t,
        heading=spawn.heading,
    )


def _drawn_params_setting(value: Any) -> frozenset[str]:
    """``scenario.route.drawn_params``: the names of the parameters the
    expansion drew for the case (a distribution, the ODD), which its gate
    case does not key by (:class:`~autoware_carla_scenario.gate.record.GateCase`).

    Raises:
        ValueError: When it is not a list, naming the key.
    """
    if value is None:
        return frozenset()
    if isinstance(value, (str, bytes, Mapping)) or not hasattr(value, "__iter__"):
        raise ValueError(
            "scenario.route.drawn_params must be a list of parameter names, got "
            f"{shown(value)}"
        )
    return frozenset(str(name) for name in value)


def _parameters_text(params: Mapping[str, Any], keep: Callable[[str], bool]) -> str:
    """The parameters of *params* that *keep* (a predicate over a name)
    keeps and that hold a value, as a gate case writes them: ``name=value``
    pairs sorted by name, joined by spaces."""
    return " ".join(
        f"{name}={value}"
        for name, value in sorted(params.items())
        if value is not None and keep(name)
    )


def _tags_setting(value: Any) -> list[str]:
    """``scenario.case_tags`` as a list of tags.

    Raises:
        ValueError: When it is not a list, naming the key.
    """
    if value is None:
        return []
    if isinstance(value, (str, bytes, Mapping)) or not hasattr(value, "__iter__"):
        raise ValueError(
            f"scenario.case_tags must be a list of tags, got {shown(value)}"
        )
    return [str(tag) for tag in value]


def _route_exclude_setting(value: Any) -> list[int]:
    """``scenario.route_exclude`` as a list of lanelet ids; null is none.

    Raises:
        ValueError: When it is not a list of whole numbers, naming the key.
    """
    if value is None:
        return []
    if isinstance(value, (str, bytes, Mapping)) or not hasattr(value, "__iter__"):
        raise ValueError(
            "scenario.route_exclude must be a list of lanelet ids, got "
            f"{shown(value)}"
        )
    from .odd.sampler import whole_number_setting  # noqa: PLC0415

    ids: list[int] = []
    for position, item in enumerate(value):
        key = f"scenario.route_exclude[{position}]"
        number = whole_number_setting(key, item)
        if number is None:
            raise ValueError(f"{key} must be a lanelet id, got null")
        ids.append(number)
    return ids


def _params_setting(value: Any) -> dict[str, Any]:
    """``scenario.params`` as a plain mapping.

    Raises:
        ValueError: When it is not a mapping, naming the key.
    """
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(
            f"scenario.params must be a mapping of parameter values, got {shown(value)}"
        )
    return {str(name): raw for name, raw in value.items()}


#: The fields of a ``scenario.spawn_overrides.<entity>`` override: all that
#: :meth:`DeclarativeScenario._apply_spawn_overrides` reads.
SPAWN_OVERRIDE_FIELDS: tuple[str, ...] = ("lanelet_id", "s")


def check_spawn_override_fields(overrides: Any) -> None:
    """Refuse a field of a ``scenario.spawn_overrides.<entity>`` override
    other than ``lanelet_id`` and ``s`` (:data:`SPAWN_OVERRIDE_FIELDS`).

    Only those two are read, so a misspelled one (``lanelet``, ``S``) or one
    no spawn override has (``t``) was dropped, and the entity spawned where
    the document put it (#3879).  Refused whatever entity it names, an
    unknown one included: the fields are the same for every entity.

    Only the field names are read.  An override that is null, or that is no
    mapping, and *overrides* when it is no mapping, are left to what reads
    them (:meth:`DeclarativeScenario._apply_spawn_overrides`, which refuses
    an entity's override that is no mapping, naming its key).

    Raises:
        ValueError: naming the first unknown field's key,
            ``scenario.spawn_overrides.<entity>.<field>``, the closest field
            where there is one, and the fields.
    """
    if not isinstance(overrides, Mapping):
        return
    import difflib  # noqa: PLC0415

    for entity_id, override in overrides.items():
        if not isinstance(override, Mapping):
            continue
        for name, value in override.items():
            if name in SPAWN_OVERRIDE_FIELDS:
                continue
            close = difflib.get_close_matches(
                str(name).lower(), SPAWN_OVERRIDE_FIELDS, n=1, cutoff=0.6
            )
            hint = f" (did you mean {close[0]}?)" if close else ""
            raise ValueError(
                f"scenario.spawn_overrides.{entity_id}.{name!s} is no spawn "
                f"override field, got {shown(value)}{hint}: the fields are "
                f"{', '.join(SPAWN_OVERRIDE_FIELDS)}"
            )


def _check_override_mapping(key: str, override: Any) -> None:
    """Refuse an override under *key* that is not a mapping of fields.

    ``scenario.spawn_overrides.npc1=5`` used to crash on ``5.get`` with an
    ``AttributeError`` that named no key.
    """
    if not isinstance(override, Mapping):
        raise ValueError(
            f"{key} must be a mapping of fields to values, got {shown(override)}"
        )


def _merge_records(
    node_id: str, name: str, records: list[Any], override: Mapping[Any, Any]
) -> None:
    """Merge ``{index: {sub: value}}`` into *records*, a record list's rows.

    An index the list does not have is logged and skipped, as an unknown node
    is: the override is the run's opinion, the document says how many rows
    there are.  A row's override that is not a mapping of fields
    (``...<records>.0=5``, the sub-field left out) is refused, as a node's is
    (:func:`_check_override_mapping`), rather than dropped (#2584); a null one
    is skipped, as a null field is.

    Raises:
        ValueError: When a row's override is not a mapping, naming
            ``scenario.param_overrides.<node>.<records>.<index>``.
    """
    for key, fields in override.items():
        if fields is None:
            continue
        _check_override_mapping(
            f"scenario.param_overrides.{node_id}.{name}.{key}", fields
        )
        text = str(key)
        index = int(text) if text.isascii() and text.isdigit() else -1
        if not 0 <= index < len(records) or not isinstance(records[index], dict):
            logger.warning(
                "param_overrides names no record %r of %s.%s; ignoring.",
                key,
                node_id,
                name,
            )
            continue
        records[index].update(
            {str(sub): value for sub, value in fields.items() if value is not None}
        )
