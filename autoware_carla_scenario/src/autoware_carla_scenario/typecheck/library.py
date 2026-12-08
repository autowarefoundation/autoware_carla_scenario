"""Which framework modules the library check compiles (docs/typecheck.md).

The scenario check compiles a scenario against the hand-written model of the
framework (``codon/``).  The library check (:func:`.check.typecheck_library`,
``scenario-check --library``) compiles the framework's own source instead, a
module at a time, as each is made to compile.  This file says which:

* :data:`CHECKED`: modules compiled from their real source.  Every function
  and every method of every class, protected (``_``) ones included, is
  called with a value of each parameter's annotated type, so their bodies
  are checked.
* :data:`EXCLUDED`: every other module, with the reason it is not compiled.
  "imports X" names what keeps a module out: a package or a standard module
  Codon cannot compile.  :data:`NOT_YET_CHECKED` is the reason to give a new
  module that does not compile yet (no entry has it now): moving such a
  module into :data:`CHECKED` is a matter of making its source compile.

Every module of the package except ``typecheck/`` is in exactly one of the
two (``test_typecheck_library.py``), so a new module needs an entry here.

:data:`UNCALLED` names the few functions and methods of a checked module the
check leaves out, each with its reason: one whose job Codon cannot express (a
dict of mixed value types, a parameter of ``Any``, a standard module Codon has
nothing for, such as ``ctypes``), in a module that otherwise compiles.

To move a module into :data:`CHECKED`, delete its :data:`EXCLUDED` entry, add
it to :data:`CHECKED`, run ``uv run scenario-check --library`` and fix what
that reports, in the module itself: annotations and Codon-friendly rewrites
only, so the module behaves exactly as before.  A framework module a checked
module imports that is not checked itself stands in through the model
(``codon/``); a type the checked module defines is not the same type as its
twin in the model, so move modules bottom-up, before the modules that use
them.
"""

from __future__ import annotations

from pathlib import Path

__all__ = [
    "CHECKED",
    "EXCLUDED",
    "MODELLED_IMPORTS",
    "NOT_YET_CHECKED",
    "REPLACED_MODELS",
    "UNCALLED",
    "package_modules",
]

#: The reason of a module nobody has made compile yet.
NOT_YET_CHECKED = "not yet checked (#45)"

#: Modules compiled from their real source, by dotted name (a package by its
#: own name, for its ``__init__.py``), one per line and sorted, so a module
#: moved here is a line of its own (``test_typecheck_library.py``).
#: docs/typecheck.md lists them with their docstrings' first paragraphs.
CHECKED: tuple[str, ...] = (
    "autoware_carla_scenario.action_state",
    "autoware_carla_scenario.actions",
    "autoware_carla_scenario.actions._adversarial_execution",
    "autoware_carla_scenario.actions._arrival_plan",
    "autoware_carla_scenario.actions._departures",
    "autoware_carla_scenario.actions._path_crossing",
    "autoware_carla_scenario.actions._road_threat",
    "autoware_carla_scenario.actions._route_pacing",
    "autoware_carla_scenario.actions._smart_pedestrian_frames",
    "autoware_carla_scenario.actions._speed_profile",
    "autoware_carla_scenario.actions._trajectory_run",
    "autoware_carla_scenario.actions.adversarial",
    "autoware_carla_scenario.actions.adversarial_traffic",
    "autoware_carla_scenario.actions.arrive_together",
    "autoware_carla_scenario.actions.background_traffic",
    "autoware_carla_scenario.actions.base",
    "autoware_carla_scenario.actions.communication_loss",
    "autoware_carla_scenario.actions.construction_zone",
    "autoware_carla_scenario.actions.despawn",
    "autoware_carla_scenario.actions.emergency",
    "autoware_carla_scenario.actions.environment",
    "autoware_carla_scenario.actions.follow_speed",
    "autoware_carla_scenario.actions.lane_change",
    "autoware_carla_scenario.actions.perception_fault",
    "autoware_carla_scenario.actions.play_motion",
    "autoware_carla_scenario.actions.routing",
    "autoware_carla_scenario.actions.set_speed",
    "autoware_carla_scenario.actions.spawn",
    "autoware_carla_scenario.actions.stalled_object",
    "autoware_carla_scenario.actions.traffic_parameters",
    "autoware_carla_scenario.actions.traffic_signal",
    "autoware_carla_scenario.actions.traffic_signal_controller",
    "autoware_carla_scenario.actions.turn",
    "autoware_carla_scenario.actions.turn_indicator",
    "autoware_carla_scenario.actions.vehicle_lights",
    "autoware_carla_scenario.actions.walk_straight",
    "autoware_carla_scenario.adversity",
    "autoware_carla_scenario.adversity.avoidance",
    "autoware_carla_scenario.adversity.checks",
    "autoware_carla_scenario.adversity.collision",
    "autoware_carla_scenario.adversity.command",
    "autoware_carla_scenario.adversity.construction",
    "autoware_carla_scenario.adversity.geometry",
    "autoware_carla_scenario.adversity.idm",
    "autoware_carla_scenario.adversity.location",
    "autoware_carla_scenario.adversity.nade",
    "autoware_carla_scenario.adversity.observation",
    "autoware_carla_scenario.adversity.prediction",
    "autoware_carla_scenario.adversity.snapshot",
    "autoware_carla_scenario.adversity.triggers",
    "autoware_carla_scenario.adversity_activity",
    "autoware_carla_scenario.adversity_event",
    "autoware_carla_scenario.agent",
    "autoware_carla_scenario.agent.launch",
    "autoware_carla_scenario.atomic_file",
    "autoware_carla_scenario.authoring.codegen_lines",
    "autoware_carla_scenario.authoring.entity_kinds",
    "autoware_carla_scenario.authoring.expression_math",
    "autoware_carla_scenario.authoring.field_bounds",
    "autoware_carla_scenario.authoring.framework_pin",
    "autoware_carla_scenario.authoring.package_names",
    "autoware_carla_scenario.authoring.requirements_pin",
    "autoware_carla_scenario.authoring.route_progress_checks",
    "autoware_carla_scenario.authoring.signal_checks",
    "autoware_carla_scenario.authoring.span_checks",
    "autoware_carla_scenario.authoring.trigger_order",
    "autoware_carla_scenario.authoring.uv_tool",
    "autoware_carla_scenario.autoware_bridge",
    "autoware_carla_scenario.autoware_bridge._proto",
    "autoware_carla_scenario.autoware_bridge._session_state",
    "autoware_carla_scenario.autoware_bridge.base",
    "autoware_carla_scenario.autoware_bridge.fake",
    "autoware_carla_scenario.autoware_bridge.ros_bridge",
    "autoware_carla_scenario.autoware_bridge.ros_bridge._turn_indicators",
    "autoware_carla_scenario.autoware_bridge.ros_bridge.ad_api",
    "autoware_carla_scenario.autoware_stack",
    "autoware_carla_scenario.autoware_stack.bridge_node",
    "autoware_carla_scenario.autoware_stack.devcontainer_text",
    "autoware_carla_scenario.autoware_stack.docker",
    "autoware_carla_scenario.autoware_stack.launcher",
    "autoware_carla_scenario.autoware_stack.topic_rates",
    "autoware_carla_scenario.batch_report",
    "autoware_carla_scenario.batch_resume",
    "autoware_carla_scenario.canvas",
    "autoware_carla_scenario.carla_install_paths",
    "autoware_carla_scenario.carla_release",
    "autoware_carla_scenario.commonroad",
    "autoware_carla_scenario.commonroad.frame",
    "autoware_carla_scenario.commonroad.map",
    "autoware_carla_scenario.commonroad.worker_start",
    "autoware_carla_scenario.conditions",
    "autoware_carla_scenario.conditions.action_state",
    "autoware_carla_scenario.conditions.adversity_active",
    "autoware_carla_scenario.conditions.adversity_feasible",
    "autoware_carla_scenario.conditions.always_true",
    "autoware_carla_scenario.conditions.and_condition",
    "autoware_carla_scenario.conditions.base",
    "autoware_carla_scenario.conditions.collision",
    "autoware_carla_scenario.conditions.comparison",
    "autoware_carla_scenario.conditions.composition",
    "autoware_carla_scenario.conditions.composition.acceleration",
    "autoware_carla_scenario.conditions.composition.base",
    "autoware_carla_scenario.conditions.composition.distance_measure",
    "autoware_carla_scenario.conditions.composition.entity_area_distance",
    "autoware_carla_scenario.conditions.composition.entity_distance",
    "autoware_carla_scenario.conditions.composition.entity_lane_position",
    "autoware_carla_scenario.conditions.composition.entity_position_distance",
    "autoware_carla_scenario.conditions.composition.relative_speed",
    "autoware_carla_scenario.conditions.composition.speed",
    "autoware_carla_scenario.conditions.composition.standstill",
    "autoware_carla_scenario.conditions.composition.temporary_stop",
    "autoware_carla_scenario.conditions.composition.time_headway",
    "autoware_carla_scenario.conditions.composition.time_to_collision",
    "autoware_carla_scenario.conditions.composition.turn_indicator",
    "autoware_carla_scenario.conditions.composition.waypoint",
    "autoware_carla_scenario.conditions.elapsed_time",
    "autoware_carla_scenario.conditions.entity_count",
    "autoware_carla_scenario.conditions.entity_existence",
    "autoware_carla_scenario.conditions.entity_filter",
    "autoware_carla_scenario.conditions.lane_change_settled",
    "autoware_carla_scenario.conditions.map_area",
    "autoware_carla_scenario.conditions.metric",
    "autoware_carla_scenario.conditions.not_condition",
    "autoware_carla_scenario.conditions.off_road_fraction",
    "autoware_carla_scenario.conditions.or_condition",
    "autoware_carla_scenario.conditions.persistent",
    "autoware_carla_scenario.conditions.place_clear",
    "autoware_carla_scenario.conditions.route_progress",
    "autoware_carla_scenario.conditions.sticky",
    "autoware_carla_scenario.conditions.timeout",
    "autoware_carla_scenario.conditions.traffic_signal",
    "autoware_carla_scenario.conditions.traffic_signal_controller",
    "autoware_carla_scenario.conditions.trajectory_time",
    "autoware_carla_scenario.config_flags",
    "autoware_carla_scenario.constants",
    "autoware_carla_scenario.control_domain",
    "autoware_carla_scenario.coordinate",
    "autoware_carla_scenario.coordinate.frames",
    "autoware_carla_scenario.coordinate.lane_distance",
    "autoware_carla_scenario.coordinate.map_manager",
    "autoware_carla_scenario.coordinate.poses",
    "autoware_carla_scenario.coordinate.projection",
    "autoware_carla_scenario.coordinate.snap",
    "autoware_carla_scenario.coordinate.stacked",
    "autoware_carla_scenario.coordinate.stop_line",
    "autoware_carla_scenario.coordinate.traffic_light",
    "autoware_carla_scenario.coordinate.transform",
    "autoware_carla_scenario.coordinate.walk_graph",
    "autoware_carla_scenario.coverage",
    "autoware_carla_scenario.coverage.item_names",
    "autoware_carla_scenario.crash_report_scrub",
    "autoware_carla_scenario.crash_report_settings",
    "autoware_carla_scenario.debug_markers",
    "autoware_carla_scenario.dotenv_file",
    "autoware_carla_scenario.driver",
    "autoware_carla_scenario.driver._autoware_lateral_numerics",
    "autoware_carla_scenario.driver._autoware_lateral_samples",
    "autoware_carla_scenario.driver.autoware_lateral_config",
    "autoware_carla_scenario.driver.base",
    "autoware_carla_scenario.driver.control",
    "autoware_carla_scenario.driver.geometry",
    "autoware_carla_scenario.driver.hdmap_files",
    "autoware_carla_scenario.driver.observation",
    "autoware_carla_scenario.driver.stop_lines",
    "autoware_carla_scenario.editor.form_values",
    "autoware_carla_scenario.editor.gate_fields",
    "autoware_carla_scenario.editor.map_places",
    "autoware_carla_scenario.editor.map_roots",
    "autoware_carla_scenario.editor.map_viewer",
    "autoware_carla_scenario.editor.naming",
    "autoware_carla_scenario.editor.preview_results",
    "autoware_carla_scenario.editor.revisions",
    "autoware_carla_scenario.editor.sweep_cells",
    "autoware_carla_scenario.ego_base_link",
    "autoware_carla_scenario.ego_localization",
    "autoware_carla_scenario.ego_plan",
    "autoware_carla_scenario.entity",
    "autoware_carla_scenario.entity._policy_warmup",
    "autoware_carla_scenario.entity._spawn",
    "autoware_carla_scenario.entity._walker_ai",
    "autoware_carla_scenario.entity.autoware_entity",
    "autoware_carla_scenario.entity.bridged_ego",
    "autoware_carla_scenario.entity.ego",
    "autoware_carla_scenario.entity.externally_driven",
    "autoware_carla_scenario.entity.fit",
    "autoware_carla_scenario.entity.pedestrian_entity",
    "autoware_carla_scenario.entity.registry",
    "autoware_carla_scenario.entity.ros2_entity",
    "autoware_carla_scenario.entity.vehicle_entity",
    "autoware_carla_scenario.entity_role",
    "autoware_carla_scenario.environment",
    "autoware_carla_scenario.environment_pin",
    "autoware_carla_scenario.examples.adversity",
    "autoware_carla_scenario.examples.argv",
    "autoware_carla_scenario.examples.conf",
    "autoware_carla_scenario.examples.configs",
    "autoware_carla_scenario.examples.cut_in",
    "autoware_carla_scenario.examples.intersection_passing",
    "autoware_carla_scenario.examples.lane_change",
    "autoware_carla_scenario.examples.pedestrian_dart_out",
    "autoware_carla_scenario.examples.temporary_stop",
    "autoware_carla_scenario.examples.traffic_light_compliance",
    "autoware_carla_scenario.failure",
    "autoware_carla_scenario.gate",
    "autoware_carla_scenario.gate.criteria",
    "autoware_carla_scenario.gate.errored",
    "autoware_carla_scenario.gate.probe",
    "autoware_carla_scenario.gate.record",
    "autoware_carla_scenario.gate.report",
    "autoware_carla_scenario.gate.sweep_plan",
    "autoware_carla_scenario.gate.unrecorded",
    "autoware_carla_scenario.git_env",
    "autoware_carla_scenario.heavy_metrics",
    "autoware_carla_scenario.hils",
    "autoware_carla_scenario.hils.cuts",
    "autoware_carla_scenario.hils.host_devices",
    "autoware_carla_scenario.hils.lidar_revolution",
    "autoware_carla_scenario.hils.lidar_spin",
    "autoware_carla_scenario.hils.sensor_spec",
    "autoware_carla_scenario.hils.signals",
    "autoware_carla_scenario.hils.wire",
    "autoware_carla_scenario.hils.yaml11",
    "autoware_carla_scenario.impact",
    "autoware_carla_scenario.json_finite",
    "autoware_carla_scenario.kinematics",
    "autoware_carla_scenario.kinematics.acceleration",
    "autoware_carla_scenario.kinematics.angle",
    "autoware_carla_scenario.kinematics.frames",
    "autoware_carla_scenario.kinematics.vector",
    "autoware_carla_scenario.kinematics.velocity",
    "autoware_carla_scenario.kinematics.walker_motion",
    "autoware_carla_scenario.lanelet_junction",
    "autoware_carla_scenario.maps",
    "autoware_carla_scenario.maps.cache",
    "autoware_carla_scenario.maps.catalogue",
    "autoware_carla_scenario.maps.config",
    "autoware_carla_scenario.maps.opencrg",
    "autoware_carla_scenario.maps.opendrive",
    "autoware_carla_scenario.maps.pack_reference",
    "autoware_carla_scenario.maps.resolver",
    "autoware_carla_scenario.maps.source",
    "autoware_carla_scenario.maps.z_offset_cache",
    "autoware_carla_scenario.measures",
    "autoware_carla_scenario.metric_frames",
    "autoware_carla_scenario.metrics",
    "autoware_carla_scenario.npc_collisions",
    "autoware_carla_scenario.number_settings",
    "autoware_carla_scenario.odd.control_diagnostics",
    "autoware_carla_scenario.odd.control_fields",
    "autoware_carla_scenario.odd.probes",
    "autoware_carla_scenario.odd.route_buckets",
    "autoware_carla_scenario.odd.route_plan",
    "autoware_carla_scenario.odd.route_text",
    "autoware_carla_scenario.odd.scenario_measure",
    "autoware_carla_scenario.odd.traffic_ranges",
    "autoware_carla_scenario.odd.unit_names",
    "autoware_carla_scenario.pedestrian",
    "autoware_carla_scenario.pedestrian._proto",
    "autoware_carla_scenario.pedestrian.contract",
    "autoware_carla_scenario.pedestrian.poser",
    "autoware_carla_scenario.pedestrian.skeleton",
    "autoware_carla_scenario.pedestrian.soma",
    "autoware_carla_scenario.perception_fault",
    "autoware_carla_scenario.placement",
    "autoware_carla_scenario.prepare",
    "autoware_carla_scenario.prepare.docker",
    "autoware_carla_scenario.prepare.host",
    "autoware_carla_scenario.rerun_report",
    "autoware_carla_scenario.rerun_sensor_mount",
    "autoware_carla_scenario.ros2",
    "autoware_carla_scenario.ros2.commands",
    "autoware_carla_scenario.ros2.config",
    "autoware_carla_scenario.ros2.transport",
    "autoware_carla_scenario.route",
    "autoware_carla_scenario.route.active",
    "autoware_carla_scenario.route.frame",
    "autoware_carla_scenario.route.geometry",
    "autoware_carla_scenario.route.model",
    "autoware_carla_scenario.route.positions",
    "autoware_carla_scenario.route.search",
    "autoware_carla_scenario.run_dirs",
    "autoware_carla_scenario.run_outputs",
    "autoware_carla_scenario.run_timeout",
    "autoware_carla_scenario.scaffold",
    "autoware_carla_scenario.scaffold.names",
    "autoware_carla_scenario.scaffold.placement",
    "autoware_carla_scenario.scenario_base",
    "autoware_carla_scenario.scenario_config",
    "autoware_carla_scenario.scenario_glob",
    "autoware_carla_scenario.scenario_hash",
    "autoware_carla_scenario.scenario_queue",
    "autoware_carla_scenario.scenario_runner",
    "autoware_carla_scenario.seed",
    "autoware_carla_scenario.sensor",
    "autoware_carla_scenario.sensor.base",
    "autoware_carla_scenario.sensor.carla_camera",
    "autoware_carla_scenario.sensor.carla_lidar",
    "autoware_carla_scenario.sensor.lidar_weather",
    "autoware_carla_scenario.serve_bind",
    "autoware_carla_scenario.serve_cli",
    "autoware_carla_scenario.server",
    "autoware_carla_scenario.signals",
    "autoware_carla_scenario.signals.controller",
    "autoware_carla_scenario.signals.registry",
    "autoware_carla_scenario.slurm",
    "autoware_carla_scenario.slurm.collect",
    "autoware_carla_scenario.slurm.follow",
    "autoware_carla_scenario.slurm.manifest",
    "autoware_carla_scenario.slurm.port_slots",
    "autoware_carla_scenario.slurm.ports",
    "autoware_carla_scenario.slurm.queue",
    "autoware_carla_scenario.slurm.records",
    "autoware_carla_scenario.slurm.same_files",
    "autoware_carla_scenario.slurm.scripts",
    "autoware_carla_scenario.slurm.settings",
    "autoware_carla_scenario.slurm.start_lock",
    "autoware_carla_scenario.slurm.status",
    "autoware_carla_scenario.slurm.stems",
    "autoware_carla_scenario.slurm.task_timing",
    "autoware_carla_scenario.sweeper.bindings",
    "autoware_carla_scenario.sweeper.case_choice",
    "autoware_carla_scenario.sweeper.constraints",
    "autoware_carla_scenario.sweeper.distributions",
    "autoware_carla_scenario.sweeper.grid_text",
    "autoware_carla_scenario.sweeper.isolation",
    "autoware_carla_scenario.sweeper.job_status",
    "autoware_carla_scenario.sweeper.map_loader",
    "autoware_carla_scenario.sweeper.overridden",
    "autoware_carla_scenario.sweeper.route_counts",
    "autoware_carla_scenario.t4_scene",
    "autoware_carla_scenario.t4_scene._live_geometry",
    "autoware_carla_scenario.t4_scene._proto",
    "autoware_carla_scenario.t4_scene._route_geometry",
    "autoware_carla_scenario.t4_scene.codes",
    "autoware_carla_scenario.t4_scene.exporter",
    "autoware_carla_scenario.t4_scene.frames",
    "autoware_carla_scenario.t4_scene.grid",
    "autoware_carla_scenario.t4_scene.osm",
    "autoware_carla_scenario.t4_settings",
    "autoware_carla_scenario.text_escape",
    "autoware_carla_scenario.tools",
    "autoware_carla_scenario.tools.file_writes",
    "autoware_carla_scenario.tools.yaml_text",
    "autoware_carla_scenario.traffic",
    "autoware_carla_scenario.traffic.authoring",
    "autoware_carla_scenario.traffic.base",
    "autoware_carla_scenario.traffic.config",
    "autoware_carla_scenario.traffic.context",
    "autoware_carla_scenario.traffic.driven",
    "autoware_carla_scenario.traffic.fidelity",
    "autoware_carla_scenario.traffic.final_approach",
    "autoware_carla_scenario.traffic.mesoscopic",
    "autoware_carla_scenario.traffic.parameters",
    "autoware_carla_scenario.traffic.route_match",
    "autoware_carla_scenario.traffic.sumo",
    "autoware_carla_scenario.traffic.sumo.config",
    "autoware_carla_scenario.traffic.sumo.geometry",
    "autoware_carla_scenario.traffic.sumo.lane_change",
    "autoware_carla_scenario.traffic.sumo.network",
    "autoware_carla_scenario.traffic.sumo.options",
    "autoware_carla_scenario.traffic.sumo.physics_control",
    "autoware_carla_scenario.traffic.sumo.signal_states",
    "autoware_carla_scenario.traffic.traffic_manager",
    "autoware_carla_scenario.trajectory",
    "autoware_carla_scenario.trajectory.authored",
    "autoware_carla_scenario.trajectory.model",
    "autoware_carla_scenario.trajectory.relative_lane",
    "autoware_carla_scenario.trajectory.resolve",
    "autoware_carla_scenario.trajectory.vertex_text",
    "autoware_carla_scenario.ui.case_paths",
    "autoware_carla_scenario.ui.comparison",
    "autoware_carla_scenario.ui.drive_metrics",
    "autoware_carla_scenario.ui.recording_files",
    "autoware_carla_scenario.ui.request_values",
    "autoware_carla_scenario.ui.runner",
    "autoware_carla_scenario.ui.slurm_case_state",
    "autoware_carla_scenario.ui.slurm_launch",
    "autoware_carla_scenario.ui.slurm_options",
    "autoware_carla_scenario.ui.web_viewer_paths",
    "autoware_carla_scenario.utils",
    "autoware_carla_scenario.utils.cache_dir",
    "autoware_carla_scenario.utils.card_target",
    "autoware_carla_scenario.utils.clearance",
    "autoware_carla_scenario.utils.light_lanes",
    "autoware_carla_scenario.utils.opendrive",
    "autoware_carla_scenario.utils.owner_label",
    "autoware_carla_scenario.utils.polygon",
    "autoware_carla_scenario.utils.powertrain",
    "autoware_carla_scenario.utils.process_group",
    "autoware_carla_scenario.utils.stop_line",
    "autoware_carla_scenario.utils.traffic_light",
    "autoware_carla_scenario.utils.turn_indicator",
    "autoware_carla_scenario.utils.vehicles",
    "autoware_carla_scenario.value_text",
    "autoware_carla_scenario.visibility",
    "autoware_carla_scenario.waypoint_arrival",
    "autoware_carla_scenario.weather_inputs",
    "autoware_carla_scenario.web_origin",
    "autoware_carla_scenario.world_reset",
    "autoware_carla_scenario.wosac._proto",
    "autoware_carla_scenario.wosac.ids",
    "autoware_carla_scenario.wosac.rollout_checks",
)

#: The reason of a method that builds a dict of mixed value types.
_DETAILS = "builds a dict[str, Any] of mixed value types, which Codon cannot express"

#: The reason of what builds traffic parameters from a ``traffic.vehicles``,
#: ``traffic.pedestrians`` or ``traffic.bicycles`` node.
_PARAMETERS_NODE = (
    "takes a traffic.vehicles, traffic.pedestrians or traffic.bicycles node as "
    "`Mapping[str, Any]`, a Hydra node of mixed value types, which Codon "
    "cannot express"
)
_SPREADS_FROM = (
    f"{_PARAMETERS_NODE}, and the parameter class as a value (`cls: type`); "
    "checks the node's keys with utils.config, which reads a dataclass's "
    "fields from its class (`type`) and is imported inside it, and returns a "
    "`dict[str, Any]` of Spreads and the values of the other fields, so it is "
    "not compiled"
)
_PARAMETERS_FROM_MAPPING = (
    f"{_PARAMETERS_NODE}, and builds the parameters with `**` of the "
    "`dict[str, Any]` that _spreads_from, itself uncalled, returns"
)

#: The reason of a function that takes a backend's options node.
_OPTIONS = (
    "takes a backend's options as `Mapping[str, Any]`, a Hydra node of mixed "
    "value types, which Codon cannot express"
)
#: The reason of a driver config built from a Hydra node.
_DRIVER_FROM_MAPPING = (
    "takes a Hydra node (`Mapping[str, Any]`) of mixed value types, which "
    "Codon cannot express, checks its keys with utils.config, which reads a "
    "dataclass's fields from its class (`type`), and builds the config with "
    "`**` of a dict; utils.config is imported inside it, so it is not compiled"
)
#: The reason of a config built from such a node.
_FROM_MAPPING = (
    f"{_OPTIONS}, and checks its keys with utils.config, which reads a "
    "dataclass's fields from its class (`type`); utils.config is imported "
    "inside it, so it is not compiled"
)

#: The reason of what takes the bridge node's ROS parameters.
_ROS_PARAMETERS = (
    "takes the scenario_bridge node's ROS parameters as `Mapping[str, Any]` "
    "(bool, int, float or str values), which Codon cannot express: Codon 0.19 "
    "fails on a Union in a parameter annotation (`union already sealed`), so "
    "the checker drops it and the check has nothing to call with"
)

#: The reason of a background-traffic constructor that takes lanelet constraints.
_CONSTRAINT_SPECS = (
    "takes lanelet constraints as `Constraints = "
    "Union[Sequence[ConstraintSpec], Mapping[str, Any]]`: a sequence of Hydra "
    "nodes (`Mapping[str, Any]`) or parsed constraints "
    "(`ConstraintSpec = Union[Mapping[str, Any], Any]`), or a single "
    "mapping, which Codon cannot express; LaneletRegion.__init__ parses them "
    "(parse_constraints, itself uncalled), and LaneletRegion.lanelet_ids "
    "reads the parsed list in the `else` branch of `if TYPE_CHECKING:`"
)

#: The reason of what reads a value of the ``launcher`` config.
_LAUNCHER_VALUE = (
    "takes a value of the `launcher` config of any type (`Any`: a Hydra "
    "node's), which Codon cannot express; only SlurmSettings.from_mapping, "
    "itself uncalled, calls it (or another of its readers)"
)


#: The reason of what gives a manifest's values as a `dict` gives them.
_MANIFEST_VALUE = (
    "returns a value of a SLURM batch's manifest as `json.loads()` read it, "
    "for the readers the check leaves out (slurm.submit, slurm.worker, "
    "slurm.cli, the viewer), of any type (`Any`), which Codon "
    "cannot express; what the checked readers ask of the manifest is the "
    "checked Manifest's and ManifestCase's"
)

#: The reason of a function that reads a YAML document's values.
_YAML = (
    "reads a YAML mapping of values of any type (`Any`: numbers, strings, "
    "booleans, lists, mappings or None), which Codon cannot express"
)

#: The reason of what reads a value of a backend's block of the run's config.
_BACKEND_VALUE = (
    "takes a value of a backend's block of the run's config of any type "
    "(`Any`: a Hydra node's), which Codon cannot express"
)

_PACKAGE_RECORDS = (
    "the installed distributions as RunEnvironment holds and the environment "
    "file writes them, `dict[str, Any]` records of mixed value types (a name, "
    "a version or None, and a source whose values direct_url.json gives of "
    "any JSON type), which Codon cannot express"
)

_PROBE_LOGS = (
    "reads ros2_pulse's jsonl logs into dicts of mixed value types (`Any`), "
    "which Codon cannot express"
)

#: Functions and methods of checked modules the check does not call,
#: by dotted name (``module.Class.method``), with the reason.  Codon compiles
#: a function only when something calls it, so the body of one listed here is
#: not checked; nor are the imports made inside it, which is where a module
#: imports what Codon has nothing for (``ctypes``, ``tomllib``) and only that
#: function uses.
#: Everything else in the module still is.
UNCALLED: dict[str, str] = {
    "autoware_carla_scenario.actions.background_traffic.constraints_from_text": "reads YAML (yaml, imported inside it) into a list of `dict[str, Any]` constraint mappings of mixed value types, which Codon cannot express",
    "autoware_carla_scenario.actions.background_traffic.LaneletRegion.__init__": _CONSTRAINT_SPECS,
    "autoware_carla_scenario.actions.background_traffic.parse_constraints": "takes lanelet constraints of any type (`Any`: a list or a Hydra ListConfig of mappings or parsed constraints, a single mapping, or a value it refuses) and returns them parsed as `list[Any]`, which Codon cannot express; only the uncalled LaneletRegion.__init__ and constraints_from_text, and the excluded examples.run (the batch check of background_traffic constraints), call it",
    "autoware_carla_scenario.actions.background_traffic.TrafficSinkAction.__init__": _CONSTRAINT_SPECS,
    "autoware_carla_scenario.actions.background_traffic.TrafficSourceAction.__init__": _CONSTRAINT_SPECS,
    "autoware_carla_scenario.authoring.framework_pin.Pin.uv_source": 'builds the `[tool.uv.sources]` entry, a dict[str, Any] of str and bool values (`{"path": ..., "editable": True}`), which Codon cannot express',
    "autoware_carla_scenario.authoring.framework_pin._project_name": "imports tomllib or tomli inside it, which Codon has nothing for, and reads a TOML document of mixed value types; _is_framework_project() calls it in the `else` branch of `if TYPE_CHECKING:`",
    "autoware_carla_scenario.autoware_stack.bridge_node.bridge_ros_args": _ROS_PARAMETERS,
    "autoware_carla_scenario.autoware_stack.topic_rates._hz": _PROBE_LOGS,
    "autoware_carla_scenario.autoware_stack.topic_rates._read_log": _PROBE_LOGS,
    "autoware_carla_scenario.autoware_stack.topic_rates._window_end_s": _PROBE_LOGS,
    "autoware_carla_scenario.autoware_stack.topic_rates._window_rates": _PROBE_LOGS,
    "autoware_carla_scenario.autoware_stack.topic_rates.summarize": _PROBE_LOGS,
    "autoware_carla_scenario.autoware_stack.topic_rates.write_summary": f"{_PROBE_LOGS}; _finish_topic_rates() calls it in the `else` branch of `if TYPE_CHECKING:`",
    "autoware_carla_scenario.autoware_stack.bridge_node.bridge_command": f"{_ROS_PARAMETERS}; CommandAutowareLauncher.start() and DockerAutowareLauncher.start() call it in the `else` branch of `if TYPE_CHECKING:`",
    "autoware_carla_scenario.autoware_stack.bridge_node._seconds_parameter": _ROS_PARAMETERS,
    "autoware_carla_scenario.autoware_stack.bridge_node.liveness_timeout_problem": f"{_ROS_PARAMETERS}; BridgeHandshake.__init__() calls it in the `else` branch of `if TYPE_CHECKING:`; the comparison itself is the checked min_liveness_timeout_s()'s",
    "autoware_carla_scenario.autoware_stack.bridge_node.launcher_bridge_parameters": f"{_ROS_PARAMETERS}, and reads them off any launcher (`object`) with getattr(); BridgeHandshake.__init__() calls it in the `else` branch of `if TYPE_CHECKING:`",
    "autoware_carla_scenario.commonroad.frame._state": "builds a road user's state as a JSON object of mixed value types (`dict[str, Any]`) for the worker, which Codon cannot express; the road user it is made of, its id, kind, geometry and motion, is the checked _road_user()'s (#2266)",
    "autoware_carla_scenario.commonroad.frame.read_frame": "builds the ego's and the other road users' states with _state(), JSON objects of mixed value types (`dict[str, Any]`), which Codon cannot express; the ego and the road users near it, typed, are the checked _read_road_users()'s (#2266)",
    "autoware_carla_scenario.conditions.and_condition.AndCondition.get_details": _DETAILS,
    "autoware_carla_scenario.conditions.base.BaseCondition.__init_subclass__": "wraps check() when a subclass is created (cls.__dict__, functools.wraps), which Codon has no hook for",
    "autoware_carla_scenario.conditions.base.BaseCondition.get_details": _DETAILS,
    "autoware_carla_scenario.conditions.base.BaseCondition.to_summary_dict": _DETAILS,
    "autoware_carla_scenario.conditions.base.ConditionStatus.to_dict": _DETAILS,
    "autoware_carla_scenario.conditions.base.ScenarioResult.to_dict": _DETAILS,
    "autoware_carla_scenario.environment._source": "builds a PinSource of the values a direct_url.json gives, as it gives them (of any JSON type: `vcs`, `commit`, `requested` and `subdirectory` are no str in a malformed one), which PinSource's typed fields cannot hold in Codon; reading the file is the checked _direct_url()'s and _source_members()'s, which holds each value as its JSON text",
    "autoware_carla_scenario.environment._record": "reads a source's members (_source_members()) back into the record the environment file writes, a `dict[str, Any]` of values of any JSON type, which Codon cannot express",
    "autoware_carla_scenario.environment._source_record": "builds the record the environment file writes of a PinSource, a `dict[str, Any]` of mixed value types (str, bool, a dict of hashes), which Codon cannot express; capture() writes the checked _source_members()'s",
    "autoware_carla_scenario.environment._pin_source": "reads a source as the environment file records it (`dict[str, Any]`, of any JSON type), which Codon cannot express; the requirement it pins to is the checked environment_pin.pin()'s",
    "autoware_carla_scenario.environment._package_pin": "reads a distribution as RunEnvironment holds it (`dict[str, Any]`), which Codon cannot express; the requirement it pins to is the checked environment_pin.pin()'s",
    "autoware_carla_scenario.environment._module_file": "reads the module a scenario's class comes from out of `sys.modules`, and its `__file__` with `getattr` on a module object, neither of which the sys shim or Codon has; which checkout holds that file is the checked _deepest_directory()'s",
    "autoware_carla_scenario.environment.RunEnvironment.__init__": f"takes {_PACKAGE_RECORDS}; what Python and the platform are is the checked _interpreter()'s",
    "autoware_carla_scenario.environment.RunEnvironment.pins": f"reads {_PACKAGE_RECORDS} with _package_pin()",
    "autoware_carla_scenario.environment.RunEnvironment.id": f"reads {_PACKAGE_RECORDS} through pins; the hash is the checked _environment_id()'s; the checked scenario_runner reads it through environment.codon (MODELLED_IMPORTS)",
    "autoware_carla_scenario.environment.RunEnvironment.scenario_package": f"takes a scenario of any class (`Any`: its class's module names the package) and returns one of {_PACKAGE_RECORDS}; which distributions provide the package is the checked _distribution_names()'s, and which editable or local checkout holds the module's file (#2226) the checked _deepest_directory()'s",
    "autoware_carla_scenario.environment.RunEnvironment.summary": f"takes a scenario of any class (`Any`) and builds the summary, a `dict[str, Any]` of mixed value types, from {_PACKAGE_RECORDS}",
    "autoware_carla_scenario.environment.RunEnvironment.to_dict": f"takes a scenario of any class (`Any`) and builds the environment file's document, a `dict[str, Any]` of mixed value types, from {_PACKAGE_RECORDS}",
    "autoware_carla_scenario.environment.RunEnvironment.lock": f"takes a scenario of any class (`Any`) and reads {_PACKAGE_RECORDS} with _package_pin(); the lock's text is the checked _lock_text()'s",
    "autoware_carla_scenario.environment.capture": f"builds the RunEnvironment of {_PACKAGE_RECORDS} (with _record()); reading the distributions is the checked _installed()'s; the checked scenario_runner reads it through environment.codon (MODELLED_IMPORTS)",
    "autoware_carla_scenario.environment.write": f"takes a scenario of any class (`Any`) and writes the environment file's document, a `dict[str, Any]` of mixed value types, and the lock, both of {_PACKAGE_RECORDS}",
    "autoware_carla_scenario.failure.Failure.to_dict": _DETAILS,
    "autoware_carla_scenario.failure.Failure.from_dict": "takes the object to_dict() wrote as `Mapping[str, Any]`, of mixed value types (see `_DETAILS`), which Codon cannot express, so the check has nothing to call it with; batch_resume's KeptResult.failure, slurm.collect's RecordedResult.failure and slurm.manifest's readable_result call it with the object json.loads() read, so its body is compiled through them",
    "autoware_carla_scenario.gate.criteria.CaseChange.to_dict": _DETAILS,
    "autoware_carla_scenario.gate.criteria.CriterionChange.to_dict": _DETAILS,
    "autoware_carla_scenario.gate.criteria.CriterionResult.to_dict": "returns the criterion as the report stores it (`dataclasses.asdict()`), a `dict[str, Any]` of mixed value types, which Codon cannot express",
    "autoware_carla_scenario.gate.record.GateCase.to_dict": _DETAILS,
    "autoware_carla_scenario.gate.record.GateCase.from_dict": "reads the dict to_dict() wrote, a `Mapping[str, Any]` of mixed value types (see `_DETAILS`), which Codon cannot express",
    "autoware_carla_scenario.gate.record.GateRecord.__init__": "the generated constructor of a dataclass whose required `gate` field is the gate as the document stores it, a `dict[str, Any]` of mixed value types (see `_DETAILS`), which Codon cannot express; its other methods are called on a value of the class",
    "autoware_carla_scenario.gate.record.GateRecord.to_dict": _DETAILS,
    "autoware_carla_scenario.gate.record.GateRecord.from_dict": "reads the dict to_dict() wrote, a `Mapping[str, Any]` of mixed value types (see `_DETAILS`), which Codon cannot express",
    "autoware_carla_scenario.gate.record._array": "reads an array of a parsed JSON object (`Mapping[str, Any]`, returning `list[Any]`) of mixed value types, which Codon cannot express; only the uncalled from_dict() methods call it",
    "autoware_carla_scenario.gate.record._number": "reads a number of a parsed JSON document (`Any`: a bool, str or anything else is refused), of mixed value types, which Codon cannot express; only the uncalled from_dict() methods and _segment_ends() call it",
    "autoware_carla_scenario.gate.record._object": "reads an object of a parsed JSON object (`Mapping[str, Any]`) of mixed value types, which Codon cannot express; only the uncalled GateRecord.from_dict() calls it",
    "autoware_carla_scenario.gate.record._segment_ends": "reads the segment ends of a parsed JSON object (`Mapping[str, Any]`) of mixed value types, which Codon cannot express; only the uncalled GateCase.from_dict() calls it",
    "autoware_carla_scenario.gate.record._whole": "reads a whole number of a parsed JSON object (`Mapping[str, Any]`) of mixed value types, which Codon cannot express; only the uncalled GateCase.from_dict() calls it",
    "autoware_carla_scenario.gate.record._wholes": "reads an array of whole numbers of a parsed JSON object (`Mapping[str, Any]`) of mixed value types, which Codon cannot express; only the uncalled GateCase.from_dict() calls it",
    "autoware_carla_scenario.gate.record.read_gate_record": "parses a JSON document (`Any`) and reads it with GateRecord.from_dict(), a `Mapping[str, Any]` of mixed value types, which Codon cannot express",
    "autoware_carla_scenario.gate.record.write_gate_record": "serialises GateRecord.to_dict(), a `dict[str, Any]` of mixed value types (see `_DETAILS`), which Codon cannot express",
    "autoware_carla_scenario.gate.unrecorded._recorded_at_stem": "takes a batch summary's entry as json.loads() reads it (`dict[str, Any]`), of mixed value types, which Codon cannot express, so the check has nothing to call it with; _summary_cases() calls it with the entry json.loads() read, so its body is compiled through it",
    "autoware_carla_scenario.sensor.base.drain": "generic over what the queue holds (a TypeVar parameter, a camera's frames or a LiDAR's sweeps), so the check has nothing to call it with; the camera's and the LiDAR's destroy() call it with their queues, so its body is compiled through them",
    "autoware_carla_scenario.sensor.base.put_dropping_oldest": "generic over what the queue holds (a TypeVar parameter, a camera's frames or a LiDAR's sweeps), so the check has nothing to call it with; the camera's and the LiDAR's listeners call it with their queues, so its body is compiled through them",
    "autoware_carla_scenario.conditions.base.ScenarioResult.to_json": "serialises to_dict(), a `dict[str, Any]` of mixed value types (see `_DETAILS`), and forwards `**kwargs: Any`, which Codon cannot express",
    "autoware_carla_scenario.conditions.comparison.ScalarComparisonRule.to_dict": _DETAILS,
    "autoware_carla_scenario.conditions.collision.CollisionCondition.get_details": _DETAILS,
    "autoware_carla_scenario.conditions.composition.acceleration.AccelerationCondition.get_details": _DETAILS,
    "autoware_carla_scenario.conditions.composition.base.CompositionCondition.get_details": _DETAILS,
    "autoware_carla_scenario.conditions.composition.entity_distance.EntityDistanceCondition.get_details": _DETAILS,
    "autoware_carla_scenario.conditions.composition.entity_lane_position.EntityLaneOfCondition.get_details": _DETAILS,
    "autoware_carla_scenario.conditions.composition.entity_lane_position.EntityLanePositionCondition.get_details": _DETAILS,
    "autoware_carla_scenario.conditions.composition.entity_area_distance.EntityAreaDistanceCondition.get_details": _DETAILS,
    "autoware_carla_scenario.conditions.composition.entity_position_distance.EntityPositionDistanceCondition.get_details": _DETAILS,
    "autoware_carla_scenario.conditions.composition.relative_speed.RelativeSpeedCondition.get_details": _DETAILS,
    "autoware_carla_scenario.conditions.composition.speed.SpeedCondition.get_details": _DETAILS,
    "autoware_carla_scenario.conditions.composition.standstill.StandstillCondition.get_details": _DETAILS,
    "autoware_carla_scenario.conditions.composition.temporary_stop.TemporaryStopCondition.get_details": _DETAILS,
    "autoware_carla_scenario.conditions.composition.time_headway.TimeHeadwayCondition.get_details": _DETAILS,
    "autoware_carla_scenario.conditions.composition.time_to_collision.TimeToCollisionCondition.get_details": _DETAILS,
    "autoware_carla_scenario.conditions.composition.turn_indicator.TurnIndicatorCondition.get_details": _DETAILS,
    "autoware_carla_scenario.conditions.composition.waypoint.WaypointCondition.get_details": _DETAILS,
    "autoware_carla_scenario.conditions.elapsed_time.ElapsedTimeCondition.get_details": _DETAILS,
    "autoware_carla_scenario.conditions.metric.MetricCondition.get_details": _DETAILS,
    "autoware_carla_scenario.driver.autoware_lateral_config.LateralChainConfig.from_mapping": _DRIVER_FROM_MAPPING,
    "autoware_carla_scenario.driver.base.DriverCameraConfig.from_mapping": _DRIVER_FROM_MAPPING,
    "autoware_carla_scenario.driver.base.DriverCameraLens.from_mapping": _DRIVER_FROM_MAPPING,
    "autoware_carla_scenario.driver.base.DriverClientConfig.from_mapping": _DRIVER_FROM_MAPPING,
    "autoware_carla_scenario.driver.base.DriverLidarConfig.from_mapping": _DRIVER_FROM_MAPPING,
    "autoware_carla_scenario.driver.control.ControlConfig.from_mapping": "takes a Hydra node (`Mapping[str, Any]`) of mixed value types, which Codon cannot express, reads the dataclass's fields from its class (`dataclasses.fields(cls)`) and builds the config with `**` of a dict",
    "autoware_carla_scenario.driver.control._config_number": "takes a config value of any type (`Any`: a Hydra node's, a bool, a string or an integer too large for a float among them), which Codon cannot express; only ControlConfig.from_mapping, itself uncalled, calls it",
    "autoware_carla_scenario.driver.observation.encode_frame_jpeg": "encodes with cv2 (OpenCV), which Codon cannot compile; cv2 is imported inside it, so it is not compiled",
    "autoware_carla_scenario.hils.host_devices.HostSetup.playbooks": "builds each playbook's variables as a `Dict[str, Any]` of mixed value types (a list of interfaces beside a user and booleans), which Codon cannot express; what it derives them from is the checked host_devices()'s",
    "autoware_carla_scenario.hils.wire.encode": "takes a message of any shape (`Mapping[str, Any]`: JSON values of mixed types), which Codon cannot express",
    "autoware_carla_scenario.json_finite.finite_json": "takes a value of any type (`Any`: a result's `to_dict()`, a `dict[str, Any]` of mixed value types), so the check cannot call it directly; its body is still compiled through the checked batch_report.write_batch_result_json's call, with the type that call gives it (docs/typecheck.md, *A call of another checked module's `UNCALLED` function*)",
    "autoware_carla_scenario.entity.registry.find_entity_by_role_name": "returns the entity of any kind registered under a role (`Optional[Any]`), which Codon cannot express; find_vehicle_entity and find_pedestrian_entity are its typed lookups",
    "autoware_carla_scenario.maps.config.resolve_map_paths": "takes the `map` config node as `Any` (a MapConfig, an OmegaConf node or the editor's MapRef, read with hasattr/getattr and indexing), which Codon cannot express; it only reads the settings, and the checked _resolve() resolves them",
    "autoware_carla_scenario.entity.registry.register_entity": "takes an entity of any kind (`Any`: a vehicle, a pedestrian or a duck-typed object); Codon resolves its isinstance() dispatch by the static type rather than the class, so a subclass of BackendDriven takes the wrong branch; register_vehicle_entity and register_pedestrian_entity are its typed counterparts, which scenario_base and scenario_runner call",
    "autoware_carla_scenario.conditions.not_condition.NotCondition.get_details": _DETAILS,
    "autoware_carla_scenario.conditions.off_road_fraction.OffRoadFractionCondition.get_details": _DETAILS,
    "autoware_carla_scenario.conditions.adversity_active.AdversityActiveCondition.get_details": _DETAILS,
    "autoware_carla_scenario.conditions.entity_count.EntityCountCondition.get_details": _DETAILS,
    "autoware_carla_scenario.conditions.place_clear.PlaceClearCondition.get_details": _DETAILS,
    "autoware_carla_scenario.conditions.or_condition.OrCondition.get_details": _DETAILS,
    "autoware_carla_scenario.conditions.persistent.PersistentCondition.get_details": _DETAILS,
    "autoware_carla_scenario.conditions.route_progress.RouteProgressCondition.get_details": _DETAILS,
    "autoware_carla_scenario.conditions.sticky.StickyCondition.get_details": _DETAILS,
    "autoware_carla_scenario.conditions.traffic_signal.TrafficSignalCondition.get_details": _DETAILS,
    "autoware_carla_scenario.trajectory.model._refusing_vertex_times": "the run-time wrapper of TrajectoryVertex.__init__ that refuses the calls written for a vertex with a time (`*args: Any, **kwargs: Any`, functools.wraps, an inspect.Signature); the check drops the decorator and compiles __init__ as written",
    "autoware_carla_scenario.traffic.build_none": _OPTIONS,
    "autoware_carla_scenario.traffic.build_sumo": _OPTIONS,
    "autoware_carla_scenario.traffic.build_hybrid": _OPTIONS,
    "autoware_carla_scenario.traffic.build_traffic_manager": _OPTIONS,
    "autoware_carla_scenario.traffic.base.TrafficBackend.describe": _DETAILS,
    "autoware_carla_scenario.traffic.config.TrafficConfig.from_mapping": _FROM_MAPPING,
    "autoware_carla_scenario.traffic.fidelity.MesoscopicConfig.from_mapping": _FROM_MAPPING,
    "autoware_carla_scenario.traffic.config.TrafficManagerBackendConfig.from_mapping": _FROM_MAPPING,
    "autoware_carla_scenario.traffic.config.traffic_backend_name": "takes the traffic.backend setting as a value of any type (`Any`: None or a backend's name; a bool, a number, empty text or a list to refuse), which Codon cannot express; only TrafficConfig.from_mapping, itself uncalled, and the unchecked slurm.worker and examples.run call it",
    "autoware_carla_scenario.traffic.parameters._described": "takes and returns a value of any type (`Any`: a Spread's describe() or the value unchanged), which Codon cannot express; only VehicleParameters.describe(), itself uncalled, calls it",
    "autoware_carla_scenario.traffic.parameters._number_of": "takes one config value of any type (`Any`: a number or numeric text, `'1.5'` read as 1.5; a bool, other text, None, a list or a mapping to refuse), which Codon cannot express; only _spread_of, itself uncalled, calls it",
    "autoware_carla_scenario.traffic.parameters._spread_of": "takes one config value of any type (`Any`: None, a Spread, a `{mean, std}` mapping, a number or numeric text; a bool, other text, a list or a mapping with other keys to refuse), which Codon cannot express; only _spreads_from, itself uncalled, calls it",
    "autoware_carla_scenario.traffic.parameters._spreads_from": _SPREADS_FROM,
    "autoware_carla_scenario.traffic.parameters.PedestrianParameters.from_mapping": _PARAMETERS_FROM_MAPPING,
    "autoware_carla_scenario.traffic.parameters.BicycleParameters.from_mapping": _PARAMETERS_FROM_MAPPING,
    "autoware_carla_scenario.traffic.parameters.VehicleParameters.describe": _DETAILS,
    "autoware_carla_scenario.traffic.parameters.VehicleParameters.from_mapping": _PARAMETERS_FROM_MAPPING,
    "autoware_carla_scenario.traffic.sumo.config.AmbientTrafficConfig.from_mapping": _FROM_MAPPING,
    "autoware_carla_scenario.traffic.sumo.config.BicycleConfig.from_mapping": _FROM_MAPPING,
    "autoware_carla_scenario.traffic.sumo.config.PedestrianConfig.from_mapping": _FROM_MAPPING,
    "autoware_carla_scenario.traffic.sumo.config.SumoBackendConfig.from_mapping": _FROM_MAPPING,
    "autoware_carla_scenario.traffic.sumo.network.SignalTable.links": "asks roadgen's trace what a signal became in SUMO (`Trace.translate()`), answers of mixed value types (`dict[str, Any]`), which Codon cannot express, so the roadgen model does not declare it",
    "autoware_carla_scenario.traffic.traffic_manager.TrafficManagerBackend.describe": _DETAILS,
    "autoware_carla_scenario.coordinate.projection._projector_info": f"{_YAML} (map_projector_info.yaml, through read_projector_info); only read_map_origin and read_projector_type call it",
    "autoware_carla_scenario.coordinate.projection.read_projector_info": f"{_YAML} (map_projector_info.yaml, with yaml, imported inside it, which Codon does not have); only _projector_info, itself uncalled, and the excluded trajectory_recorder call it",
    "autoware_carla_scenario.coordinate.projection.read_map_origin": f"{_YAML} (map_projector_info.yaml); map_origin calls it in the `else` branch of `if TYPE_CHECKING:`",
    "autoware_carla_scenario.coordinate.projection.read_projector_type": f"{_YAML} (map_projector_info.yaml); resolve_projector calls it in the `else` branch of `if TYPE_CHECKING:`",
    "autoware_carla_scenario.ros2.config.CommandSourceConfig.from_mapping": _DRIVER_FROM_MAPPING,
    "autoware_carla_scenario.ros2.config.Ros2CameraConfig.from_mapping": _DRIVER_FROM_MAPPING,
    "autoware_carla_scenario.ros2.config.Ros2EgoConfig.from_mapping": _DRIVER_FROM_MAPPING,
    "autoware_carla_scenario.route.model.Range.parse": _YAML,
    "autoware_carla_scenario.route.model.RouteMatch.from_config": _YAML,
    "autoware_carla_scenario.route.model.RouteMatch.to_config": _DETAILS,
    "autoware_carla_scenario.route.model.parse_route_search": _YAML,
    "autoware_carla_scenario.scenario_base.BaseScenario.register_cover": "builds a CoverItem of values of any type (`expression: Callable[[carla.World], Any]`, `values: Iterable[Any]`, `ignore: Callable[[Any], bool]`, `event: SamplingEvent | BaseCondition`), which Codon cannot express; coverage.items is not checked",
    "autoware_carla_scenario.run_timeout.run_timeout_seconds": "takes the run's config (`Mapping[str, Any]`: a Hydra node of mixed value types), which Codon cannot express; the check it applies is check_run_timeout's",
    "autoware_carla_scenario.scenario_queue.ScenarioQueue.as_fixture": "builds a pytest fixture (pytest, imported inside it), a generator function returned as a `Callable[[], Generator[ScenarioQueue, None, None]]`",
    "autoware_carla_scenario.scenario_runner._collect_condition_statuses": "builds ConditionStatus values, which hold a condition's details (`dict[str, Any]`), which Codon cannot express; _condition_statuses calls it in the `else` branch of `if TYPE_CHECKING:`",
    "autoware_carla_scenario.scenario_runner._follow_weather_rules": "follows the scenario's weather rules with weather_rules.use_weather_rules() (imported inside it), which reads rule files with openodd (a Rust extension) and takes `environment.rules` as `Mapping[str, Any]`, which Codon cannot express, and which the weather_rules model does not declare; _run_scenario calls it in the `else` branch of `if TYPE_CHECKING:` (#1936)",
    "autoware_carla_scenario.scenario_runner._judge_metrics": "evaluates the recorded frames with metric_batch (the frames replayed as a world of duck-typed actors, and the CommonRoad workers, processes spoken to in JSON), which is not checked; _run_scenario calls it in the `else` branch of `if TYPE_CHECKING:`. How its verdicts merge into the run's result is checked, in _merge_metric_verdicts",
    "autoware_carla_scenario.scenario_runner._record_metrics": "writes the metric series evaluate_metrics returns into the trajectory log, both held as `Any`, in rows of mixed float and bool values (`dict[str, Optional[Union[float, bool]]]`); only _judge_metrics, itself uncalled, calls it",
    "autoware_carla_scenario.scenario_runner._traffic_record": "reads the traffic backend's describe() and fidelity_census(), dicts of mixed value types, which Codon cannot express; _run_scenario calls it in the `else` branch of `if TYPE_CHECKING:`",
    "autoware_carla_scenario.scenario_runner._write_gate_record": "calls a scenario's gate_record() found with getattr(), a method of no declared type (`make(result, file_stem)` returns `Any`), and writes its GateRecord with gate.record's write_gate_record(), itself uncalled (a `dict[str, Any]` of mixed value types); _run_scenario calls it in the `else` branch of `if TYPE_CHECKING:`",
    "autoware_carla_scenario.scenario_runner._write_result": "merges the traffic record (`Any`) and environment.write()'s record (a `dict[str, Any]` of mixed value types, of the uncalled write()) into the result document, which Codon cannot express; _run_scenario calls it in the `else` branch of `if TYPE_CHECKING:`",
    "autoware_carla_scenario.signals.controller.build_controllers": "reads the authoring package's pydantic specs (MapRef.traffic_signal_controllers and signal_groups), typed `list[Any]` so the runtime does not import authoring",
    "autoware_carla_scenario.sweeper.bindings.parse_binding": _YAML,
    "autoware_carla_scenario.sweeper.bindings._check_offset": "checks a stop-line offset as a YAML document or the editor wrote it (`value: Any`: an int, a float or numpy's numbers), which Codon cannot express; StopLineOffsetBinding's and StopLineApproachBinding's __post_init__ call it with their own field, so its body is compiled through them",
    "autoware_carla_scenario.sweeper.isolation._raise_interrupted": "a signal handler, whose frame is CPython's frame object (`_frame: Any`), which Codon has no type for; _run_in_child installs it with signal.signal(), whose shim calls it as CPython calls a handler, so its body is compiled through that",
    "autoware_carla_scenario.sweeper.isolation._request_pdeathsig": "calls Linux's prctl through ctypes (imported inside it), which Codon has nothing for; _die_with_parent calls it in the `else` branch of `if TYPE_CHECKING:`",
    "autoware_carla_scenario.sweeper.isolation._run_in_child": "takes the signal mask signal.pthread_sigmask() returns, a `set[int | signal.Signals]`, which Codon cannot express (a set of a union); _launch_isolated calls it with the mask it holds, so its body is compiled through it",
    "autoware_carla_scenario.sweeper.constraints.parse_constraint": _YAML,
    "autoware_carla_scenario.sweeper.distributions.parse_distribution": _YAML,
    "autoware_carla_scenario.sweeper.distributions._number": "reads a distribution's field from its YAML mapping (`spec: Mapping[str, Any]` of mixed value types), which Codon cannot express; only the uncalled parse_distribution calls it",
    "autoware_carla_scenario.sweeper.distributions.is_distribution": "reads a `sweep.constraints` entry as a YAML document or the editor wrote it (`Sequence[Any]` of mappings of mixed value types), which Codon cannot express",
    "autoware_carla_scenario.sweeper.distributions._values": "reads a `type: values` list as a YAML document or the editor wrote it (`raw: Any`), which Codon cannot express; only the uncalled parse_distribution calls it",
    "autoware_carla_scenario.sweeper.distributions.draw_case": "takes a mapping of key -> either distribution (`Mapping[str, Any]`), which Codon cannot express (a union); both distributions' draw() and fnv1a() are checked",
    "autoware_carla_scenario.slurm.manifest.Manifest.get": _MANIFEST_VALUE,
    "autoware_carla_scenario.slurm.manifest.Manifest.__getitem__": _MANIFEST_VALUE,
    "autoware_carla_scenario.slurm.manifest.BatchLayout.reserve_submission": "takes the submission record its submitter builds and fills in after sbatch (slurm.submit's submit_cases), a `dict[str, Any]` of mixed value types, which Codon cannot express, and sets its `index` in place; creating the record exclusively is the checked _link_exclusive()'s, and reading it the checked SubmissionRecord's",
    "autoware_carla_scenario.slurm.manifest._create_exclusive": "writes a submission record of any value types (`data: Any`) as JSON, which Codon cannot express; creating the file exclusively from that text is the checked _link_exclusive()'s",
    "autoware_carla_scenario.slurm.manifest.config_files": "walks a resolved config of any shape (`config: Any`: the dicts and lists of an OmegaConf container), which Codon cannot express",
    "autoware_carla_scenario.slurm.manifest.read_json": "returns the JSON document it reads, of any type (`Any`), which Codon cannot express",
    "autoware_carla_scenario.slurm.manifest.verdict_of_document": "takes a case's outcome as `json.loads()` reads it, a document of any type (`Any`: an object of mixed value types when it is one), which Codon cannot express; it writes its result back as JSON text for a JsonMembers, and the verdict is the checked recorded_verdict()'s",
    "autoware_carla_scenario.slurm.manifest.write_json": "writes a JSON document of any value types (`data: Any`: a manifest, a submission, a task's status), which Codon cannot express",
    "autoware_carla_scenario.slurm.records.JsonMembers.from_value": "takes the object as Python holds it, a `dict` of keys and values of any types (`value: Any`), which Codon cannot express; reading the members from an object's text is the checked parse_object()'s",
    "autoware_carla_scenario.slurm.settings.launcher_type": "takes the run's config (`Mapping[str, Any]`: a Hydra node of mixed value types), which Codon cannot express",
    "autoware_carla_scenario.slurm.settings._optional_str": _LAUNCHER_VALUE,
    "autoware_carla_scenario.slurm.settings._optional_int": _LAUNCHER_VALUE,
    "autoware_carla_scenario.slurm.settings._str_list": _LAUNCHER_VALUE,
    "autoware_carla_scenario.slurm.settings._whole_number": _LAUNCHER_VALUE,
    "autoware_carla_scenario.slurm.settings._seconds": _LAUNCHER_VALUE,
    "autoware_carla_scenario.slurm.settings._flag": _LAUNCHER_VALUE,
    "autoware_carla_scenario.slurm.settings._check_time_is_text": _LAUNCHER_VALUE,
    "autoware_carla_scenario.slurm.settings.SlurmSettings.from_mapping": "takes the `launcher` config (`Mapping[str, Any]`: a Hydra node of mixed value types), which Codon cannot express, reads the dataclass's fields from its class (`dataclasses.fields(cls)`) and builds the settings with `**` of a `dict[str, Any]`",
    "autoware_carla_scenario.slurm.settings.SlurmSettings.to_dict": "returns the settings as the manifest stores them (`dataclasses.asdict()`), a `dict[str, Any]` of mixed value types, which Codon cannot express",
    "autoware_carla_scenario.slurm.settings.SlurmSettings.replace": "takes `**changes: Any` and reads them, merged into to_dict()'s `dict[str, Any]`, back with from_mapping, which Codon cannot express",
    "autoware_carla_scenario.ui.slurm_launch.SlurmOptions.from_request": "reads the run panel's fields (`dict[str, Any] | None`: the JSON body of a request, of values of any type), which Codon cannot express, through a helper that returns a number of either type it is given (`number(key, kind: type) -> Any`, an int or a float); the checks of each field are the checked ui.slurm_options'",
    "autoware_carla_scenario.ui.slurm_launch.Submission.to_dict": "returns the submission as the viewer's API sends it, a `dict[str, Any]` of mixed value types (text, an optional directory and an optional exit status), which Codon cannot express",
    "autoware_carla_scenario.ui.slurm_launch.batch_status": "returns the batch's progress as the viewer's API sends it, a `dict[str, Any]` of mixed value types: the values of the batch's records as `json.loads()` read them (the manifest's through the checked slurm.manifest's uncalled Manifest.get(), the submissions' and the tasks' through get(), of any type), which Codon cannot express; each case's state, and the values it shows as their JSON text, are the checked _case_states()'s (CaseState)",
    "autoware_carla_scenario.t4_settings.T4Settings.from_driver": "takes the `t4` config section (`Mapping[str, Any]`: a Hydra node of mixed value types), which Codon cannot express, and builds the settings with `**` of a `dict[str, Any]`",
    "autoware_carla_scenario.utils.stop_line._road_marking_stop_lines": "returns a road marking's `refers` parameters as line strings, and a `refers` parameter may be any of lanelet2's primitives (a polygon, a lanelet, ...), which the lanelet2 model types as what they all have (id, attributes); regulatory_element_stop_lines calls it in the `else` branch of `if TYPE_CHECKING:`",
    "autoware_carla_scenario.maps.config.map_setting": "reads one `map` setting off a config of any shape (`map_config: Any`) with _value, which Codon cannot express; only resolve_map_paths, itself uncalled, and the excluded examples.run (`_map_setting()`, the batch map check) call it, and what it reads is resolved by the checked _resolve()",
    "autoware_carla_scenario.maps.config._value": "reads one `map` setting off a config of any shape (`map_config: Any`: a MapConfig, an OmegaConf node or the editor's MapRef, read with hasattr/getattr and indexing), which Codon cannot express; only map_setting and _flag, both themselves uncalled, call it, and what they read is resolved by the checked _resolve()",
    "autoware_carla_scenario.maps.config._flag": "reads a boolean `map` setting with _value, off a config of any shape (`map_config: Any`), which Codon cannot express; only resolve_map_paths, itself uncalled, calls it, and passes what it reads to the checked _resolve()",
    "autoware_carla_scenario.route.model._tristate": f"{_YAML} (a segment's opposite_lane, stop_line, ... flags); only _parse_segment, itself uncalled, calls it",
    "autoware_carla_scenario.route.model._parse_segment": f"{_YAML} (one segment of a route search); only parse_route_search, itself uncalled, calls it",
    "autoware_carla_scenario.route.model._blank": f"{_YAML} (whether a route search left a value unset); only _whole_number, itself uncalled, calls it",
    "autoware_carla_scenario.route.model._distance": f"{_YAML} (a route search's ego_spawn_s or ego_goal_margin); only parse_route_search, itself uncalled, calls it",
    "autoware_carla_scenario.route.model._search_number": f"{_YAML} (a route search's match_index, max_matches or seed: null, or a value to refuse when blank, #2266); only parse_route_search, itself uncalled, calls it",
    "autoware_carla_scenario.route.model._whole_number": f"{_YAML} (a route search's match_index, max_matches or seed, the ODD sample count, and every whole-number setting a run reads through odd.sampler's whole_number_setting(): the run, ODD sample and background_traffic seeds and the server and background_traffic counts); only parse_route_search and RouteMatch.from_config, themselves uncalled, and the excluded odd.sampler call it",
    "autoware_carla_scenario.route.model._choice": f"{_YAML} (a segment's shape or turn, a path's approach or turn: text, null, or a value of another type to refuse); only _parse_segment and _parse_paths, themselves uncalled, call it",
    "autoware_carla_scenario.route.model._parse_paths": f"{_YAML} (a junction segment's paths); only _parse_segment, itself uncalled, calls it",
    "autoware_carla_scenario.signals.controller._group_members": "reads the authoring package's pydantic signal groups (`list[Any]`, so the runtime does not import authoring); only build_controllers, itself uncalled, calls it",
    "autoware_carla_scenario.signals.controller._phase_states": "reads one of the authoring package's pydantic phases (`Any`, so the runtime does not import authoring), with getattr defaults for fields older documents lack; only build_controllers, itself uncalled, calls it",
    "autoware_carla_scenario.sweeper.constraints._bind_set_level_constraints": "walks a constraint tree of any node (`constraint: Any`: a Constraint, or any object with `constraints` or `constraint`), which Codon cannot express; _matching_lanelets (which find_matching_lanelets calls) calls it with each Constraint, so its body is compiled through it",
    "autoware_carla_scenario.sweeper.constraints._bind_children": "reads the children of a constraint of any kind with hasattr (`constraint: Any`), which Codon cannot express; the constraints' _bind_set_level() call it with themselves, so its body is compiled through them",
    "autoware_carla_scenario.sweeper.constraints._lanelet_id": "reads one lanelet id as a YAML document or the editor wrote it (`value: Any`: an int, a whole float or a string of digits), which Codon cannot express; EqualsConstraint's __post_init__ calls it with its own field, and _lanelet_ids, which InSetConstraint and OnRouteConstraint call, with each of theirs, so its body is compiled through them",
    "autoware_carla_scenario.sweeper.constraints._lanelet_ids": "reads a list of lanelet ids as a YAML document or the editor wrote it (`values: Any`), which Codon cannot express; InSetConstraint's and OnRouteConstraint's __post_init__ call it with their own fields, so its body is compiled through them",
    "autoware_carla_scenario.sweeper.constraints._unresolved": "asks whether a lanelet id, or a list of them, as a YAML document or the editor wrote it (`values: Any`) is still an unresolved `${...}` string, which Codon cannot express; EqualsConstraint's, InSetConstraint's and OnRouteConstraint's __post_init__ call it with their own fields, so its body is compiled through them",
    "autoware_carla_scenario.sweeper.constraints._check_length": "checks a lanelet_length value as a YAML document or the editor wrote it (`value: Any`: an int, a float or numpy's numbers), which Codon cannot express; LaneletLengthConstraint's __post_init__ calls it with its own field, so its body is compiled through it",
    "autoware_carla_scenario.sweeper.constraints._real_number": "reads a number of metres as a YAML document or the editor wrote it (`value: Any`: an int, a float or numpy's numbers), which Codon cannot express; _check_length() and sweeper.bindings._check_offset() call it with the value they check, so its body is compiled through theirs",
    "autoware_carla_scenario.sweeper.constraints._cache_ids": "sets `_cached_ids` on a frozen constraint of any kind with `object.__setattr__` (`constraint: Any`), which Codon cannot express; the set-level constraints' _bind_set_level() call it with themselves, so its body is compiled through them",
    "autoware_carla_scenario.trajectory.model._vertex_advance": "takes a TrajectoryVertex call's `*args` and `**kwargs` as written (`tuple[Any, ...]`, `dict[str, Any]`), which Codon cannot express; only _refusing_vertex_times, itself uncalled, calls it",
    "autoware_carla_scenario.scenario_runner._build_condition_status": "builds a ConditionStatus, which holds the condition's details (`dict[str, Any]`), which Codon cannot express; only _collect_condition_statuses, itself uncalled, calls it",
    "autoware_carla_scenario.prepare.docker.positive_seconds": f"{_BACKEND_VALUE} (a timeout); only read_docker_settings, itself uncalled, and the excluded pedestrian.ardy call it",
    "autoware_carla_scenario.prepare.docker.whole_mib": f"{_BACKEND_VALUE} (an amount of memory); only read_docker_settings, itself uncalled, calls it",
    "autoware_carla_scenario.prepare.docker.string_list": f"{_BACKEND_VALUE} (a list setting, `docker_args`); only read_docker_settings, itself uncalled, calls it",
    "autoware_carla_scenario.prepare.docker.read_docker_settings": "takes a backend's block of the run's config (`Mapping[str, Any]`: a Hydra node of mixed value types), which Codon cannot express; only the excluded pedestrian.ardy calls it",
    "autoware_carla_scenario.pedestrian.soma.load_soma_motion": "reads a SOMA motion's .npz with `numpy.load(..., allow_pickle=False)`: Codon's numpy cannot read an .npz, and its load() has no `allow_pickle`; the checked actions.play_motion, which calls it, imports pedestrian.soma through its model (MODELLED_IMPORTS), so it is not compiled through that call either",
    "autoware_carla_scenario.pedestrian.soma._as_matrices": "returns a motion's poses as they come when they are `(N, J, 3, 3)` matrices, or converts `(N, J, 3)` axis-angle ones with _rotvec_to_matrix: an array of 3 or 4 dimensions (`np.ndarray[Any, ...]`), which Codon, typing an array by its number of dimensions, cannot express; only load_soma_motion, itself uncalled, calls it",
    "autoware_carla_scenario.value_text.shown": "takes a config value of any type (`Any`: the value a validator refuses, an integer too long for repr() among them), which Codon cannot express; validators that take `Any` themselves, uncalled or in excluded modules, call it, and the checked number_settings' number_setting(), finite_number_setting() and check_port() (a number or a port setting, #2398), the checked seed's check_whole_number() and check_seed() (a whole number or a seed setting, #2620), the checked serve_bind's check_port() (a web application's port, #2620), traffic.fidelity._number (the traffic options), traffic.sumo.config's option checks (the SUMO backend's), traffic.authoring._number and _spread (the traffic-parameter form's fields), heavy_metrics._check_period (a heavy metric's period), editor.gate_fields.GateField.shown (a gate threshold as the editor shows it, #2442) and sweeper.bindings.RouteThroughBinding.__post_init__ (its depth) call it with the float or int the check types the value with; how it describes an integer too long for repr() is the checked huge_integer()'s",
    "autoware_carla_scenario.scenario_hash._canonical": "walks a run's config of any shape (`Any`: mappings, lists and scalars of mixed types at any depth) and returns its copy as `Any`, which Codon cannot express; only the uncalled scenario_hash calls it",
    "autoware_carla_scenario.scenario_hash._drop": "removes a setting from a section of a run's config of any shape (`Any`: a mapping of mixed value types at any depth), which Codon cannot express; only the uncalled scenario_hash calls it",
    "autoware_carla_scenario.scenario_hash.scenario_hash": "takes a run's config of any shape (`Mapping[str, Any]`, a mapping of mixed value types at any depth), which Codon cannot express; only the excluded examples.run calls it",
}

#: Every other module, with the reason it is not compiled.
EXCLUDED: dict[str, str] = {
    "autoware_carla_scenario": "loads its public names lazily with importlib (a PEP 562 `__getattr__` returning `object`), and Codon reads its `TYPE_CHECKING` re-exports as imports of every subpackage, two of which are neither checked nor modelled: pytest_fixtures (pytest) and registry (omegaconf)",
    "autoware_carla_scenario.actions.smart_pedestrian": "imports pedestrian.motion_client (grpc), pedestrian.ardy, prepare.declare (`need_prepare()`) and prepare.pool (`running_backend()`), which are neither checked nor modelled; applies `@need_prepare(ArdyBackend)` to its class, a class decorator the check does not support, and hands a class as a value (`running_backend(ArdyBackend)`), which Codon cannot hold; reads a keyframes file with json.loads and uses its values untyped; a keyframe's pose in the contract frame (`_Keyframe`), the frames its waypoints are reached on (`_timed_waypoints()`) and the frame number a time falls on (`_frame_at()`, `_MAX_FRAME`) are the checked actions._smart_pedestrian_frames', which it re-exports",
    "autoware_carla_scenario.agent.cli": "imports agent_skill_installer (inside its functions) and yaml, and hands the process to the agent with `os.execv()`, which are not checked or declared; reads `parse_args()`'s Namespace by attribute (`args.skill`), which Codon cannot type; the agents it starts (`Agent`, `AGENTS`), the prompt that invokes a skill (`first_prompt()`) and the command that starts an agent (`launch_command()`) are the checked agent.launch's, which it re-exports",
    "autoware_carla_scenario.authoring": "re-exports authoring.models (pydantic), authoring.compiler, authoring.hydra_config, authoring.starter and authoring.validator (pydantic, through authoring.models), authoring.persistence (yaml), authoring.package_export and authoring.wheelhouse (jinja2, packaging.specifiers) and authoring.registry (`Any` field defaults), none of which is checked or modelled",
    "autoware_carla_scenario.authoring._builders_generated": "its builders take authoring.compiler's CompiledCondition, CompiledAction and BuildContext, which reach pydantic models through authoring.models",
    "autoware_carla_scenario.authoring.builders": "dispatches to builders by name through vars() and globals() as Callable[..., Any]; its parameters reach pydantic models through authoring.compiler, and it imports authoring._builders_generated and authoring.models (pydantic) inside functions, which are not checked",
    "autoware_carla_scenario.authoring.codegen": "imports importlib, inspect, difflib, and templating (jinja2) and authoring.registry (`Any` field defaults), which are not checked; reads `parse_args()`'s Namespace by attribute (`args.append`), which Codon cannot type; the error it raises (`GenerationError`) and whether its rendered lines fit the formatter's width (`LINE_LENGTH`, `_check_arguments_fit()`, `_raise_line()`) are the checked authoring.codegen_lines's, which it re-exports",
    "autoware_carla_scenario.authoring.compiler": "reaches pydantic models through authoring.models",
    "autoware_carla_scenario.authoring.hydra_config": "reaches pydantic models through authoring.models; imports yaml, authoring.persistence (yaml) and, inside scenario_map_refusal(), _map_group_file() and map_groups_named(), the registry (omegaconf, importlib), which are neither checked nor modelled, and, inside _shown() and _same_source(), the checked maps.source; builds config trees as `dict[str, Any]` of mixed value types (`ROUTE_CONFIG_DEFAULTS`, build_scenario_config()), which Codon cannot express",
    "autoware_carla_scenario.authoring.models": "imports pydantic; the blueprint each entity kind defaults to (`DEFAULT_MODELS`, `AUTO_MODEL`, `PEDESTRIAN_AUTO_MODELS`), the kind an entity performs actions as (`actor_kind()`) and the colours an entity may name and the blueprint attribute each stands for (`NAMED_COLORS`, `COLOR_KINDS`, `color_attribute()`) are the checked authoring.entity_kinds', which it re-exports",
    "autoware_carla_scenario.authoring.package_export": "imports more of importlib.metadata than its shim declares (`metadata()`), annotates a field and a parameter `dict[str, Any]`, which Codon cannot express, and, at module level, authoring.models (pydantic), authoring.persistence (yaml), authoring.hydra_config and authoring.validator (pydantic, through authoring.models), templating (jinja2) and authoring.wheelhouse (jinja2, packaging.specifiers), which are not checked and have no model; its naming rules and the framework pin's README lines are the checked authoring.package_names'",
    "autoware_carla_scenario.authoring.persistence": "imports yaml, and authoring.models (pydantic), which is not checked and has no model",
    "autoware_carla_scenario.authoring.registry": "FieldSpec.default is Any and holds str, int, float, bool, list or None across the spec table, which Codon has no type for; rule_symbol takes object, and searchable_lanelet_fields a union of spec classes; the spec table is built when the module is imported (249 FieldSpec calls), so no UNCALLED entry can leave the Any-typed defaults out, and typing FieldSpec.default would change what the editor, validator and codegen read",
    "autoware_carla_scenario.authoring.starter": "reaches pydantic models through authoring.models",
    "autoware_carla_scenario.authoring.parameters": "imports ast, whose node classes and `ast.unparse()` Codon has nothing for, and, inside resolve_document(), authoring.models (pydantic), which is not checked; substitutes expressions in a document's values of any type (`Any`: numbers, texts, lists and mappings of them), which Codon cannot express; the arithmetic of its operators and functions and what it refuses (`binary_value()`, `divides_by_zero()`, `compare_numbers()`, `finite_value()`, the functions' argument counts `_ARITY` and their text `_arity_text()`, `_sqrt()`, `_round()`, `_inverse()`), how a number is written into a text (`format_number()`) and `ExpressionError` are the checked authoring.expression_math's, which it re-exports",
    "autoware_carla_scenario.authoring.validator": "imports authoring.models (pydantic) and authoring.hydra_config (yaml, and pydantic through authoring.models), which are not checked and have no model; the id rules it reports are the checked authoring.package_names'; the checks of the signal table (a signal group's name, members and conflicts, a controller's name, phases, states and start delay, the references between controllers and `PERMISSIVE_SIGNAL_STATES`) are the checked authoring.signal_checks' (`check_signal_table()`, #2364), over plain copies of the document's models, and a field's numeric bounds, their message and the means of a Traffic/Vehicle Parameters card (`within_bounds()`, `bounds_text()`, `traffic_mean_bounds()`) the checked authoring.field_bounds' (#2364); which bound of the route an anchor is pinned to and the warning of a route-progress target off the route (`route_bound()`, `route_progress_warning()`) are the checked authoring.route_progress_checks', and a construction zone's and a stalled object's spans, a highway zone's length against its tapers and buffer and a trajectory's vertex times (`check_spans()`, `check_highway_zone_length()`, `check_vertex_times()`) the checked authoring.span_checks' (#2386); the cycles of actions whose triggers wait on each other, their messages, and the actions a stored layout draws level with or ahead of what they wait on (`trigger_cycle_findings()`, `cycle_sets()`, `cycle_path()`, `step_order_warnings()`, #2771) are the checked authoring.trigger_order's; what stays reads the pydantic document: it builds those copies and turns the findings back into issues (_check_signal_controllers(), _check_spans(), _check_vertex_times(), _check_route_progress_bounds(), _check_trigger_cycles(), _check_step_order()), walks the triggers' condition trees for the actions they refer to and those that never fire (_blocked()), reads a card's numbers, a route's segment kinds and `FOREVER_S` for them (_node_number(), _route_bound(), _stalled_forever_s()), checks the actions and conditions naming a controller and a phase (_check_signal_uses(), signal_controller_nodes()) and reads a field's bounds off its spec (_check_bounds())",
    "autoware_carla_scenario.authoring.wheelhouse": "imports jinja2, packaging.specifiers (which the packaging model does not declare), tomllib, tomli and, at module level, `ThreadPoolExecutor` from concurrent.futures; its requirements pinning is checked as authoring.requirements_pin",
    "autoware_carla_scenario.autoware_bridge._proto.autoware_bridge_pb2": "imports google.protobuf",
    "autoware_carla_scenario.autoware_bridge._proto.autoware_bridge_pb2_grpc": "imports grpc",
    "autoware_carla_scenario.autoware_bridge.grpc_server": "imports grpc, concurrent.futures; its session, mission and readiness state -- the mission `GetMission` serves and its version, the session each start() draws, the latched readiness with its refusal of another session's report, and the newest turn-indicator command, behind their lock (`BridgeSessionState`) -- is the checked autoware_bridge._session_state's, which it holds and delegates to",
    "autoware_carla_scenario.autoware_bridge.ros_bridge.__main__": "runs the scenario_bridge node: imports autoware_bridge.ros_bridge.node (rclpy), which is neither checked nor modelled",
    "autoware_carla_scenario.autoware_bridge.ros_bridge.client": "imports grpc; which turn-indicator commands TurnIndicatorForwarder reports, and when -- a change at once, the command in force again every `resend_s`, `NO_COMMAND` never, one report at a time -- and the state it keeps for that (`_observe()`, `NO_COMMAND`, `_sent`, `_sent_at`, `_lock`) are the checked autoware_bridge.ros_bridge._turn_indicators' `TurnIndicatorGate`, which TurnIndicatorForwarder derives, handing it the RPC",
    "autoware_carla_scenario.autoware_bridge.ros_bridge.node": "imports rclpy, autoware_adapi_v1_msgs, autoware_vehicle_msgs, geometry_msgs, grpc",
    "autoware_carla_scenario.autoware_stack.devcontainer": "imports yaml; reads a JSONC and a Compose document of values of any type (`Any`), which Codon cannot express. The checked autoware_stack.docker and the package take what they use of it (`DevContainer`, `DevContainerError`, `read_devcontainer()`, `DEFAULT_WORKSPACE_MOUNT`) from its model (autoware_stack/devcontainer.codon); its JSONC, `${VAR}` interpolation and workspaceMount text parsers are the checked autoware_stack.devcontainer_text's",
    "autoware_carla_scenario.carla_install": "imports tqdm, urllib.request, http, email, tarfile, and more of pathlib and shutil than their shims declare (`PurePosixPath`, `shutil.disk_usage()`), reads `parse_args()`'s Namespace by attribute (`args.dir`), which Codon cannot type, and reads the install's stamp from JSON of any value types; its paths, lock file and the opening of it (`_open_lock()`, `_UNWRITABLE_ERRNOS`, #2144), needed room, swap, the decision whether an install is current and the conditional request that asks so, and the error of a run that can check an install but cannot write it (`_cannot_install()`), are the checked carla_install_paths's, which it re-exports, and the errors of a flock the file system does not support (`_NO_FLOCK_ERRNOS`) the checked slurm.start_lock's (#2318); holding the lock (`_locked()`) stays: it is a `contextlib.contextmanager` generator and tells a read-only lock without flock by `errno.EBADF`, neither of which their shims declare",
    "autoware_carla_scenario.commonroad.session": "imports concurrent.futures, and commonroad.worker and, inside a function, metric_batch, which are not checked; holds the workers' settings as values of any type (`dict[str, Any]`); which metrics are heavy, the environment that turns them off and the period checks are the checked heavy_metrics' (#1689), which it re-exports; why a worker's measures or its answer to a frame are refused (`unknown_measures_problem()`, `answer_problem()`, `_UNKNOWN_MEASURE`) are the checked commonroad.worker_start's (#2386), which it re-exports and raises with; commonroad/session.codon declares what the checked commonroad package re-exports of it",
    "autoware_carla_scenario.commonroad.worker": "imports select (`select.poll()`, `select.POLLIN`, `select.POLLOUT`), which Codon has nothing for; starts the worker with a keyword the model's `Popen()` does not declare (`bufsize=1`) and, in close(), tries its write lock with `acquire(blocking=False)`, which the model's Lock (Codon's, whose keyword is `block`) refuses; decodes the bytes it reads off the worker's output (`.decode()`), which the check, reading bytes as `str`, refuses; takes the worker's output stream typed `Any` and speaks to the worker in JSON objects of mixed value types (`dict[str, Any]`), which Codon cannot express; the command that starts the worker, the worker's error and the excerpt an error quotes (`worker_command()`, `CommonRoadWorkerError`, `WORKER_ENV`, `WORKER_SCRIPT`, `_checkout_project()`, `_excerpt()`) are the checked commonroad.worker_start's (#2116), which it re-exports; what is left is CommonRoadWorker, the running worker; commonroad/worker.codon declares it, which the checked commonroad package re-exports, and, for a scenario importing them from commonroad.worker, `WORKER_ENV`, `CommonRoadWorkerError` and `worker_command()`",
    "autoware_carla_scenario.coverage.cod": "re-exports openodd's COD export (a Rust extension)",
    "autoware_carla_scenario.coverage.collector": "derives openodd's collector (a Rust extension); imports `types.SimpleNamespace`, which Codon has nothing for; the names a versioned measure's cover items are written under are the checked coverage.item_names's",
    "autoware_carla_scenario.coverage.items": "re-exports openodd's cover items (a Rust extension)",
    "autoware_carla_scenario.coverage.report": "re-exports openodd's coverage merge and report (a Rust extension)",
    "autoware_carla_scenario.declarative": "imports authoring.builders, authoring.compiler, authoring.models (pydantic) and authoring.persistence (yaml), which are not checked and have no model",
    "autoware_carla_scenario.driver.autoware_lateral": "imports scipy (interpolate.CubicSpline, optimize.least_squares, special.expit), which Codon cannot compile, and yaml inside a function, and reads the parameter files into values of any type (`Dict[str, Any]`, `_ros_parameters()`), which Codon cannot express; holds the TSO's optional temporal-consistency weights and the MPC's diagnostics as `Dict[str, float]` built with `**`; the chain's settings, `driver.lateral`'s config and the controllers and optimizers it names (`LateralChainConfig`, `LATERAL_CONTROLLERS`, `TRAJECTORY_OPTIMIZERS`), the MPC's, its stop handling's and the TSO's parameters (`MpcParams`, `MpcStopParams`, `TsoParams`), the weights the MPC takes at a curvature (`_weights()`) and its short-segment test (`_short_segment()`) are the checked driver.autoware_lateral_config's, which it re-exports; the NumPy maths of its controllers -- the MPC's zero-order-hold table lookup and curvature (`_zoh_interp()`, `_curvature()`) and the TSO's kinematic model, RK4 step and finite-difference Jacobians (`_tso_f()`, `_tso_rk4()`, `_tso_step_jac()`) -- are the checked driver._autoware_lateral_numerics's, which it re-exports too, and the trajectory samples they read -- the TSO's stage poses and its previous solution at this cycle's stages (`_stage_samples()`, `_previous_at()`) and the MPC stop handling's speed and arc length ahead of the nearest point (`_remaining_after_nearest()`) -- are the checked driver._autoware_lateral_samples's, which it re-exports as well",
    "autoware_carla_scenario.driver.egodriver_client": "imports grpc, google.protobuf, numpy.typing (`NDArray`), which Codon's numpy lacks, and carla_driver_interface's contract, policies, server, service, driver, inprocess and protocol, which its model (geometry only) does not declare",
    "autoware_carla_scenario.driver.hdmap_export": "hands the converter's module around as a value (`_import_roadgen()` returns it, typed `Any`, or `None` beside it) and the map it reads as `world_map: Any`, which Codon cannot express (the model of `roadgen`, #2312, declares read_opendrive() and the map's read_warnings(), export_ir() and write_read_trace(), which it calls, but not export_clipgt()); export_map() names its scratch directory `with tempfile.TemporaryDirectory(...) as scratch`, which Codon binds to the manager, not to the directory's name; _can_export() and _export() test for and call the map's exporter by a name held in a variable, through hasattr() and getattr() (`export_{name}`), which Codon does not compile; _file_digest() reads the file in chunks with the two-argument `iter(callable, sentinel)`, and Codon's `iter()` takes one argument; builds the manifest and its format records as `Dict[str, Any]` of mixed value types, and _known() reads them as `Mapping[str, Any]`, which Codon cannot express; the file names of a map set, where each format is written (`MAP_FORMATS`) and map_id_for() are the checked driver.hdmap_files's (#1728), which it re-exports",
    "autoware_carla_scenario.driver.renderer": "imports carla_driver_interface.protocol (the protobuf messages it builds and reads: CarlaRendererData, CarlaActorState, CarlaWeather, TrafficLight, StopPoint, LidarSweep, the TrafficLightState values, and common_pb2's AABB, DynamicState and Vec3), which its model (geometry only) does not declare; and _weather() reads the weather's fields by a name held in a variable, through getattr(), and passes them to CarlaWeather as ** a dict, neither of which Codon compiles; and the velocity it reports for an actor is a measured Vector3 or CARLA's Vector3D in one conditional expression, which Codon cannot type; which light governs the ego and where it stops for it are the checked driver.stop_lines'",
    "autoware_carla_scenario.flyte": "re-exports flyte.settings, which is not checked",
    "autoware_carla_scenario.flyte.cli": "imports flyte.prepare and flyte.settings, which are not checked, and, inside _run_task(), slurm.worker (crash_report, omegaconf, examples.run), which is neither checked nor modelled; reads `parse_args()`'s Namespace by attribute (`args.batch_dir`), which Codon cannot type, and reads the manifest as a `dict` reads it (the checked slurm.manifest's uncalled Manifest.get() and `manifest[key]`, values of any type); what it collects, and which unfinished cases it runs again, are the checked slurm.collect's, and which cases `resubmit --cases` names the checked slurm.status'",
    "autoware_carla_scenario.flyte.prepare": "imports slurm.submit (omegaconf, inside functions), which is not checked, and builds the manifest, the submission record and the task plan as `dict[str, Any]` of mixed value types, and takes a function as `Callable[..., Any]`, which Codon cannot express; reserving the submission's index is the checked slurm.manifest's",
    "autoware_carla_scenario.flyte.settings": "takes the `launcher` config (`Mapping[str, Any]`: a Hydra node of mixed value types), which Codon cannot express, reads the dataclass's fields from its class (`dataclasses.fields(cls)`), builds the settings with `**` of a `dict[str, Any]` and writes them as one (`to_dict()`); the checks of each value are the checked slurm.settings'",
    "autoware_carla_scenario.gate.evaluate": "imports authoring.models (pydantic) and, inside functions, openodd's coverage merge (a Rust extension), and authoring.persistence (yaml), which are neither checked nor modelled, and reads `parse_args()`'s Namespace by attribute (`args.runs`), which Codon cannot type; the batches under a directory, a local batch's summary read for its cases that left no gate record, and the `--multirun` jobs given up or never started are the checked gate.unrecorded's (#2124), which it re-exports, and so are the line _scan_batches() writes for a batch (`_batch_line()`, #2386), a SLURM batch's cases that left no gate record, read through the checked slurm.manifest's typed Manifest.cases() and ManifestCase (`_slurm_cases()`), and the scan of a set of runs that joins them all (`_scan_batches()`, #2394); the criteria it judges, the trajectory consistency, the case coverage, finding the records and the changes from a baseline are the checked gate.criteria's, which it re-exports; a verdict's and a comparison's Markdown, the criteria and cases compared from a baseline, the records grouped by scenario and the records and outputs that could not be read or written, as the JSON and the Markdown list them (`path_failures()`, `unreadable_markdown()`), are the checked gate.report's (#1738)",
    "autoware_carla_scenario.metric_batch": "replays the frames metric_frames records as a world of duck-typed actors (SimpleNamespace transforms, a list subclass for ActorList) through the checked metrics module, and evaluates the CommonRoad metrics with commonroad.session (worker processes), which is not checked",
    "autoware_carla_scenario.editor": "reads `parse_args()`'s Namespace by attribute (`args.host`), which Codon cannot type; imports uvicorn and editor.app (fastapi) inside main(), which are not checked",
    "autoware_carla_scenario.crash_report": "imports sentry_sdk and faulthandler, which are neither checked nor modelled; subclasses a log handler and sentry_sdk's transport, and walks an exception's `__cause__` and `__context__`, which Codon cannot express; reads its settings off the environment into `dict[str, Any]` of mixed value types and builds them with `dataclasses.replace(..., **values)` (`read_settings()`); the command and script that run a crashed case again (`repro_command()`, `repro_script()`) are the checked crash_report_settings's (#2364), the reporter passing its argv, overrides, directory and kept environment, and so are what of that environment repro.sh exports and the case's overrides with the map's source pinned (`repro_environment()`, `pin_map_source()`, #2460); the settings, their environment variables and parsers, the size cut, a file's safe name and the environment variables a report keeps (`Settings`, `ITEMS`, the `*_ENV` names, `_parse_items()`, `_parse_size()`, `_parse_count()`, `_truncate()`, `_safe_name()`, `_ENV_PATTERNS`) are the checked crash_report_settings's (#2354), which it re-exports; and the filtering of secrets out of a `repr()` text, a log line and an argument (`_scrub_text()`, `_scrub_log_text()`, `_scrub_argument()`, `_log_assignments()` and the denylist they read) is the checked crash_report_scrub's, which it re-exports",
    "autoware_carla_scenario.editor.app": "imports fastapi and web_guard (fastapi), and authoring.models (pydantic), authoring.hydra_config, authoring.persistence, authoring._builders_generated and editor.service (pydantic, through authoring.models), authoring.registry, trajectory.authoring and editor.forms, and, inside create_app(), editor.routes (fastapi), which are neither checked nor modelled; where the spawn preview loads the map viewer from (`map_viewer_url()`, `MAP_VIEWER_ENV`, `DEFAULT_MAP_VIEWER_URL`), the viewer layers a lanelet pick may land on (`LANELET_PICK_LAYERS`) and the DOM id of a lanelet field's match readout (`picker_matches_id()`) are the checked editor.map_viewer's, which it re-exports",
    "autoware_carla_scenario.editor.forms": "imports trajectory.authoring, authoring.hydra_config (yaml, pydantic) and authoring.registry, which are not checked, and authoring.registry has no model; parses form values typed Any against a FieldSpec (parse_int_list(), parse_value(), parse_params(), parse_records() and _apply_row_op() stay here, and the bools through authoring.registry's read_bool()); the whole numbers it parses, a list field's items and a record list's row count, are the checked editor.form_values's (_parse_list_int(), the split at _LIST_SEPARATORS and the _MAX_RECORDS bound, #2135)",
    "autoware_carla_scenario.editor.map_preview": "imports authoring.models (pydantic) and authoring.hydra_config (yaml, and pydantic through authoring.models), which are not checked and have no model; the directories a map may be read from and the checks each map file goes through (the sandbox, `_is_file()`, `_file_stamp()`) are the checked editor.map_roots', which it re-exports; what a preview answers (a swept spawn's offset for one pick, `SpawnOffset`; a lanelet search's and an area's matches, `PreviewResult`, `AreaPreview`; what is known about the map without fetching it, `MapStatus`) is the checked editor.preview_results', which it re-exports",
    "autoware_carla_scenario.editor.parameter_fields": "imports authoring.registry (`Any` field defaults), which is not checked and has no model, and, inside sweep_from_rows(), authoring.models (pydantic); turns the inspector's records into a document's sweep and back as `dict[str, Any]` of mixed value types, which Codon cannot express; the numbers of a Values row (`parse_values()`, which _values() hands the cell's text), how a number is shown in one (`number_text()`) and the key each row of a table must name alone (`unique_key()`, #2877) are the checked editor.sweep_cells's, which it re-exports",
    "autoware_carla_scenario.editor.routes": "imports fastapi, starlette (`starlette.types`), pydantic (`ValidationError`) and web_guard (fastapi), which is not checked; whether a row-addressed form still points at its row (`row_is_shown()`) is the checked editor.revisions's",
    "autoware_carla_scenario.editor.scenario_map": "imports authoring.models (pydantic), authoring.hydra_config (yaml, and pydantic through authoring.models) and editor.map_preview, which are not checked and have no model; the places it gathers (a lanelet the document names, `MapPoint`; an area a condition measures to, `MapAreaView`; the drawing with one search pattern bound, `MapView`, its outlined lanelets and its stepping between patterns) are the checked editor.map_places', which it re-exports",
    "autoware_carla_scenario.editor.service": "imports yaml, zipfile, stat and weakref (`WeakValueDictionary`), which Codon has nothing for, and `contextlib.contextmanager`; reaches pydantic models through authoring.models; takes form fields as `Mapping[str, Any]`, which Codon cannot express; the gate fields the inspector edits and how they are shown are the checked editor.gate_fields's, the name a new row gets and the id a new entity gets (`_unique_entity_id()`, over the ids in use, #2364) the checked editor.naming's, and whether a form's revision is current (`form_revision()`, `is_current()`) and who wrote a draft's latest saves (`WriterHistory`) the checked editor.revisions's; its number fields' parsing and messages (`float_field()`, `int_field()`, which _as_float() and as_int() turn into an EditorError) are the checked editor.form_values's (#2386)",
    "autoware_carla_scenario.entity.carla_driver_entity": "imports carla_driver_interface.driver (`TurnIndicator`) and carla_driver_interface.protocol, which its model (geometry only) does not declare, driver.renderer (the protocol's messages) and rerun_lidar (`active_recorder()`; the Rerun SDK; `CameraMount` is the checked rerun_sensor_mount's, #1688), and, inside functions, driver.hdmap_export (itself excluded) and t4_scene.live (t4_scene.convert; also under `TYPE_CHECKING`), which are neither checked nor modelled, and `active_recording()`, `offer_driver_sensors()` and `withdraw_driver_sensors()` from t4, which the t4 model does not declare; builds an EgoDriverGrpcClient (grpc), which its model refuses to build, and encodes camera frames with encode_frame_jpeg (cv2)",
    "autoware_carla_scenario.entity.hils_entity": "imports hils.protocol (socket), which is neither checked nor modelled, for its `LineReader`, whose `read()` returns `List[Dict[str, Any]]`; uses more of socket than its shim declares (`settimeout()`, `sendall()`); takes and sends messages of any shape (`Any`, `Mapping[str, Any]`), and builds its config from a mapping through `cls.__dataclass_fields__` and `cls(**values)`, which Codon cannot express",
    "autoware_carla_scenario.examples": "re-exports examples.run (omegaconf, hydra) and the registry (omegaconf, importlib)",
    "autoware_carla_scenario.examples.compose_errors": "imports difflib, and, inside functions, hydra and omegaconf (their errors), the registry (omegaconf, importlib), examples.run (hydra, omegaconf) and odd.controls (omegaconf, difflib; its `config_keys()`), which are neither checked nor modelled; reads a composed config of any shape (`Any`), which Codon cannot express",
    "autoware_carla_scenario.examples.expand": "imports the registry (omegaconf, importlib) and sweeper.expand (omegaconf), and, inside main(), authoring.hydra_config (pydantic, through authoring.models), odd.controls (omegaconf, difflib) and examples.compose_errors (difflib, and hydra, omegaconf and examples.run inside its functions), map_fit (omegaconf) and, inside _compose_quietly(), examples.run (hydra, omegaconf), which are not checked, and `OddDraws` from odd.sampler, which the odd model does not declare; holds the composed config as `Any`, which Codon cannot express",
    "autoware_carla_scenario.examples.run": "imports omegaconf, hydra, and typecheck and typecheck.mode (the checker, outside the library check), registry (omegaconf, importlib), map_fit (omegaconf), prepare.pool (`BackendPool`) and hydra_compat (argparse, hydra), crash_report (sentry_sdk) and, inside functions, pedestrian.ardy (grpc; `ArdyBackend`, inside _check_backend_settings()), authoring.hydra_config (pydantic, through authoring.models; inside check_scenario_maps()), sweeper.expand (omegaconf), commonroad.session (concurrent.futures), odd.controls (omegaconf, difflib), slurm.submit (omegaconf), utils.config (a dataclass's fields read from its class) and entity.hils_entity (hils.protocol), which are neither checked nor modelled, and, inside _cap_malloc_arenas(), ctypes and ctypes.util, which Codon has nothing for, and more of platform than its shim declares (`platform.libc_ver()`); imports `ScenarioQueue` (and, inside build_ego_entity() and _autoware_bridge_config(), `AutowareBridgeConfig` and `AutowareEgoEntity`) from the package, `PlannedRoute`, `RouteError`, `ODD_CASE_KEY`, `check_sample_settings()`, `decode_case()`, `seed_setting()` and `whole_number_setting()` (and, inside a function, `OddDraws`) from odd.route and odd.sampler, which the package and odd models do not declare, `RerunConversion`, `RerunUnavailableError` and `report()` from rerun, which the rerun model does not declare, `T4Settings` and `T4UnavailableError` from t4, which the t4 model does not declare, and, inside functions, `use_weather_rules()` and `check_weather_rules()` from weather_rules, which the weather_rules model does not declare; imports more of contextlib and threading than their shims declare (`contextlib.contextmanager`, `contextlib.ExitStack`, `threading.main_thread()`, `threading.current_thread()`); reads the fields of `DockerAutowareConfig` from its class (`__dataclass_fields__`), and those of `AutowareBridgeConfig` through utils.config, and builds them, `EnvironmentAction` and `RerunConverter` with `**` of a dict; holds a registered scenario's config class as a value (`config_cls`, from `get_scenario_classes()`) and builds it with `config_cls(**...)` of the settings among its `dataclasses.fields()` in _check_scenario_config(); none of which Codon compiles; takes a launcher setting of any type (`value: object`) in _launcher_str_list() and _launcher_str_mapping(), which Codon cannot express; holds settings as `dict[str, Any]` of mixed value types (a case's settings, the video, sensor and environment settings, `_to_dict()`, `_rules_locations(spec: Any) -> Any`), which Codon cannot express; what it reads off the command line and the environment is the checked examples.argv's, as is the split of a batch's argv at its `hydra.run.dir=` / `hydra.sweep.dir=` and the quotes stripped off the value (`_split_batch_output_dir()`, `_batch_dir_text()`, #2364: _extract_batch_output_dir() keeps the warnings and the `${...}` resolution through omegaconf), and which cases' recordings failed the checked rerun_report's (`rerun_errors()`, #2364, which `rerun_errors()` here calls over the cases' recordings), and what its Hydra argv asks for (whether it selects the lanelet sweeper too, `lanelet_sweeper_requested_in_argv()`) and the run directory it reserves are the checked run_dirs', as are why a directory a batch is told to write to cannot be its own and the removal of a reserved directory left empty (`_batch_output_dir_refusal()` and `_remove_if_empty()`, #2306), and the suffix of a run's result and the line naming it the checked run_outputs's (`RESULT_SUFFIX`, #1704, and `result_json_line()`), and how a `--multirun` lists an errored case and the summary of its failed ones, and the overrides it composes a scenario with to warn of an unexpanded sweep, are the checked examples.argv's (`_errored_case()`, `_sweep_failed_lines()`, `_plain_overrides()`, #2386)",
    "autoware_carla_scenario.hils.bridge": "imports hilspy (a Rust extension) at module level under TYPE_CHECKING, for its `Channel`, `Periodic` and `Clock` annotations, and inside _require_hilspy(), which hands the module on as a `types.ModuleType` value, and typesafe_carla's CPython package inside HilsBridge, which it holds as `_carla: Any`; uses more of threading than its shim declares (`Event`); holds hilspy's messages, CARLA's measurements and the queues that carry them typed `Any`; and builds on hils.link and hils.protocol (socket), hils.measurements (cv2) and hils.config (yaml), which are neither checked nor modelled; a cut, the channel sides each direction stops, why a cut is refused and what a device's cuts stop together on one side (`_Cut`, `Side`, `_SIDES`, `_DIRECTION_SIDES`, `cut_refusal()`, `messages_refusal()`, `stopped_messages()`) are the checked hils.cuts' (#2386), which it re-exports and applies to hilspy's channels",
    "autoware_carla_scenario.hils.cli": "imports importlib.resources, and hils.config (yaml) and, inside main(), hils.bridge (hilspy) and, inside _setup(), hils.host_setup (ansible_runner), which are neither checked nor modelled; reads `parse_args()`'s Namespace by attribute (`args.listen`), which Codon cannot type",
    "autoware_carla_scenario.hils.host_setup": "imports importlib.resources, and, inside AnsibleRunner, ansible_runner, which Codon has nothing for; uses more of getpass than its shim declares (`getpass.getpass()`, the sudo password prompt); AnsibleRunner names its data directory `with tempfile.TemporaryDirectory(...) as data`, which Codon binds to the manager, not to the directory's name; builds on hils.config (yaml), which is neither checked nor modelled; hands the playbooks' variables to a runner as `Dict[str, Any]` of mixed value types, which Codon cannot express; the virtual devices a configuration's devices need, HostSetup and its description are the checked hils.host_devices's (#2124), which it re-exports, and host_setup() hands it each device's name and URL",
    "autoware_carla_scenario.hils.config": "imports yaml inside load_config(), and reads a parsed YAML document of any shape (`Any`), holds a constant field value as `Constant = Union[str, int, float, bool]` and a device's codec options as `Mapping[str, Any]`, none of which Codon can express; imports at module level hils.protocol (socket) and hils.measurements (cv2), which are neither checked nor modelled; what YAML 1.1 makes of a plain scalar is the checked hils.yaml11's, and SensorSpec, the LiDAR attribute checks, the relative files, the check of a field's signal name (`checked_signal()`, its `_signal()`), the decimal text of an integer (`_decimal()`), CLOCKS, PHASES and HilsConfigError the checked hils.sensor_spec's, which it re-exports, as it does the checked value_text's `huge_integer()` (its `_huge()`, #1704); hils/config.codon declares what the checked hils package re-exports of it",
    "autoware_carla_scenario.hils.link": "imports more of socket than its shim declares (`socket.create_server()`, `socket.has_dualstack_ipv6()`, `socket.timeout`, and a socket's `settimeout()`, `accept()`, `sendall()` and `shutdown()`, and `socket.SHUT_RDWR`) and more of threading than its shim declares (`threading.Event`), and builds on hils.protocol (socket), which is neither checked nor modelled",
    "autoware_carla_scenario.hils.measurements": "imports cv2 inside camera_frame(), and takes a buffer that is bytes, a memoryview or a numpy array, which Codon cannot express, and reads it with `np.frombuffer()`, which takes only a str in Codon; declares `FloatPoints` at module level as `np.ndarray[tuple[int, int], np.dtype[np.float32]]`, which is not Codon's `ndarray[dtype, ndim]`; returns a LiDAR scan's fields as a `Dict[str, np.ndarray]` of float32 and uint8 arrays, which Codon cannot express; the gathering of a LiDAR's arcs into revolutions is the checked hils.lidar_revolution's, and the dating of a revolution's rays and its start and the re-observing of its points as a spinning sensor's (`ray_times()`, `steady_revolution_start()`, `spin_lidar_points()`) the checked hils.lidar_spin's (#2116), which it re-exports",
    "autoware_carla_scenario.hils.protocol": "imports selectors, which Codon has nothing for, and more of socket than its shim declares (`socket.timeout`, and LineReader reads the bridge's socket with `recv()`), and reads JSON messages of any shape, which LineReader.read() returns as `List[Dict[str, Any]]` and Codon cannot express; what needs none of these, command_value() and the quote of a refused line in an error (`_preview()`) included, is hils.wire, which it re-exports",
    "autoware_carla_scenario.hydra_compat": "imports hydra (`hydra._internal.utils`), which is neither checked nor modelled, and more of argparse than its shim declares (`argparse.Action`); derives `ArgumentParser` and `types.ModuleType`, and replaces a module global of `hydra._internal.utils` at import",
    "autoware_carla_scenario.map_fit": "imports omegaconf and, inside map_fit_refusal(), authoring.hydra_config (pydantic, through authoring.models), which are neither checked nor modelled, and, inside _swept_lanelet_keys(), the checked sweeper.bindings's `walk_back_sibling()` (#2703), and, inside map_lanelet_ids(), more of xml.etree.ElementTree than its shim declares (`ParseError`, and the `events` its iterparse() is called with); reads a composed config of any shape (`Any`) and takes the callables that compose and resolve it (`Callable[[str], Any]`), which Codon cannot express",
    "autoware_carla_scenario.maps.pack": "hands CARLA content packs to carla-pack-registry (a Rust extension imported inside functions and held as `Any`) and the CARLA client, and reads its releases and map formats, `dict[str, Any]` of mixed value types, which Codon cannot express; maps/pack.codon models what scenario_queue uses of it; the check of a reference and its SHA-256 (`check_reference()`), where packs are installed (`packs_dir()`, `PACKS_DIR_ENV`), the map files a pack carries (`PackFiles`), the errors (`MapPackError`, `PackAccessError`) and what a refusal of access says to do (`access_refusal()`, `denies_access()`, which _failure() hands carla-pack's error code and message, the token's source and, when access was denied, its user) are the checked maps.pack_reference's, which it re-exports",
    "autoware_carla_scenario.maps.road_network_cache": "imports io (`BytesIO`, `BufferedIOBase`), pickle (`Pickler`, `Unpickler`) and weakref (`WeakKeyDictionary`); pickles pyxodr's objects typed `Any`, which Codon cannot express; maps/road_network_cache.codon models what MapManager uses of it",
    "autoware_carla_scenario.odd": "`from . import backend, probes` fails first: Codon reads it as an import of `odd` from the top-level package's `__init__`, which the model does not declare (\"cannot import name 'odd'\"); behind that, it re-exports odd.model, odd.sampler, odd.openodd, odd.sources and odd.backend (openodd, a Rust extension), and odd.route and odd.registry, which are excluded (odd.probes is checked)",
    "autoware_carla_scenario.odd.backend": "derives openodd's Backend (a Rust extension), a dataclass of probe callables and knobs (`Mapping[Any, OddKnob]`)",
    "autoware_carla_scenario.odd.cli": "imports openodd (inside a function), and `odd_builder()` and `odd_names()` from odd.registry, which the odd model does not declare; inside its commands, it imports `combine_route_coverage()` from odd.route, which the odd model does not declare either (it declares only `plan_route_coverage()`), and typecheck (the checker, outside the library check), examples.run (omegaconf, hydra) and registry (omegaconf, importlib), which are neither checked nor modelled; the split of `scenario-odd route`'s arguments into scenario configs and Hydra overrides (`_split_items()`, in _scenario_configs(), which expands the configs' globs) and the metres per bucket it prints (`_format_buckets()`, which it re-exports) are the checked odd.route_text's (#2135), and so are the lines it prints for a route (`format_route_lines()`, which _format_route() feeds openodd's route coverage read into plain values) and the package an ODD spec names (`own_package()`, #2386); it adds subcommands (`add_subparsers()`) and reads `parse_args()`'s Namespace by attribute (`args.command`), which Codon cannot type",
    "autoware_carla_scenario.odd.controls": "imports omegaconf inside `_key_exists()` and `validate_controls()` (the config it checks the keys of is a `DictConfig`), difflib (for its did-you-mean hints), and `controls_from_mapping()` from odd.sampler (openodd, a Rust extension), inside `validate_controls()`; it reads the `controls` of a config as `Any` and `Mapping[Any, Any]` (a control is a key, or a mapping of any values: `isinstance` on `Any`, `spec.get()` of mixed types), which Codon cannot express; the diagnostic it reports and its one-line text are the checked odd.control_diagnostics', and the fields and targets of a control the checked odd.control_fields' (#1733)",
    "autoware_carla_scenario.odd.model": "re-exports openodd's model (a Rust extension)",
    "autoware_carla_scenario.odd.openodd": "re-exports openodd's reader (a Rust extension)",
    "autoware_carla_scenario.odd.registry": "wraps openodd's registry (a Rust extension) and imports odd.model (openodd's model) at module level",
    "autoware_carla_scenario.odd.route": "the route-coverage half of checking a planned route against an ODD (it imports the planning, `PlannedRoute`, `RouteError` and `plan_route()`, from odd.route_plan, which is checked, and re-exports it), built on openodd's model: each lanelet's attribute values are a `dict[str, Any]` (whatever a probe reads, a bool, int, float or str, `None`, or the `UNDECIDED` sentinel, compared by identity) that it hands to openodd's `OddDefinition.complete()` and `evaluate()` (a Rust extension, with no model) and to a cover item's `bucket_of()`, so a typed record of them would be converted back to that mapping at the boundary, which the check cannot see past; a probe's `on_lanelet` reader is an attribute of any callable (`getattr` with a default), which Codon has no attributes of on a function; the `describe()` reports are `dict[str, Any]` of mixed values; and it names what the odd and coverage models do not declare (`coverage.items.value_label()`, and the probe, cover item and derivation of `OddAttribute` and the attributes, `complete()`, `evaluate()`, `situations()` and `outside_buckets()` of `OddDefinition`); the metres a route spends in each bucket -- the pseudo-buckets for a lanelet the map says nothing of or leaves to the run (`MISSING_BUCKET`, `UNDECIDED_BUCKET`), their sum over a batch of routes (`add_buckets()`), their order by a cover item's labels (`in_label_order()`, which `_in_bucket_order()` hands each attribute's labels), the labels no route reaches (`unreached_labels()`) and their rounding in a report (`round_buckets()`) -- are in odd.route_buckets, which is checked and which it re-exports (all but the two pseudo-buckets under a leading underscore)",
    "autoware_carla_scenario.odd.sampler": "wraps openodd's sampler and openodd.flaky's search (a Rust extension), imports base64 and yaml, and reads `Mapping[str, Any]` config nodes (`sampler_from_config()`), which Codon cannot express; the fields of a control and of `sweep.odd_sample` and the keys a sweep sets are the checked odd.control_fields' (#1733), which it re-exports",
    "autoware_carla_scenario.odd.sources": "re-exports openodd's git sources (a Rust extension)",
    "autoware_carla_scenario.odd.traffic_probes": "builds openodd's OddKnob (a Rust extension) for each probe, and each probe reads a traffic parameter by name (`getattr` on the recorded parameters) and is a callable object keyed in a `dict[Callable[..., Any], OddKnob]`, which Codon cannot express; the probes' names, their knob keys and limits and the parameters' ranges are the checked odd.traffic_ranges's",
    "autoware_carla_scenario.odd.units": "re-exports openodd's units (a Rust extension)",
    "autoware_carla_scenario.pedestrian._proto.pedestrian_motion_pb2": "imports google.protobuf",
    "autoware_carla_scenario.pedestrian._proto.pedestrian_motion_pb2_grpc": "imports grpc",
    "autoware_carla_scenario.pedestrian.ardy": "imports grpc and pedestrian.motion_client (grpc), which is neither checked nor modelled; ArdyBackend.from_settings() reads the backend's settings as `Mapping[str, Any]`, which Codon cannot express",
    "autoware_carla_scenario.pedestrian.motion_client": "imports grpc and the generated protobuf modules (google.protobuf); the contract's frame helpers and values it re-exports are the checked pedestrian.contract's",
    "autoware_carla_scenario.prepare.declare": "sets and reads a class attribute by name (setattr, `type.__dict__`, `__mro__`) and imports a module by name (importlib), which Codon cannot",
    "autoware_carla_scenario.prepare.pool": "builds backends from the classes it is handed, by attribute name (`getattr(cls, ...)`), which Codon cannot",
    "autoware_carla_scenario.pytest_fixtures": "imports pytest, and takes the scenario's class (`Type[BaseScenario]`), which Codon cannot hold as a value",
    "autoware_carla_scenario.registry": "imports omegaconf (`DictConfig`) and authoring.models (`ScenarioDocument`; pydantic), both under `TYPE_CHECKING`, which are neither checked nor modelled, and more of importlib.metadata than its shim declares (`entry_points()`); holds scenario classes (`type[BaseScenario]`) and their config classes as values, which Codon cannot hold, and document loaders (`Callable[[], ScenarioDocument]`) that return a pydantic model as values",
    "autoware_carla_scenario.rerun": "imports concurrent.futures and types, and, inside a function, importlib (`importlib.import_module()`, in require_converter(), which its shim does not declare), which are neither checked nor modelled; main() reads `parse_args()`'s Namespace by attribute (`args.jobs`), which Codon cannot type; holds the converter package (imported at run time) as `Any`; the path rule of a log and its recording (`TRAJECTORY_SUFFIX`, `RECORDING_SUFFIX`, `_label()` and `recording_path()`) is the checked run_outputs's (#1678), which it re-exports; how a conversion went, which recordings' conversions count and the run's summary of them (`RerunConversion`, `latest()`, `report()`) and the converter's keyword for a draw radius (`_draw_radius_argument()`) are the checked rerun_report's (#2124), which it re-exports, as is why a strict conversion is refused (`strict_coverage_refusal()`, #2364: check_strict_coverage() keeps reading the converter's `RECORD_TYPES` and `__version__`); rerun.codon models what scenario_runner, scenario_queue and t4_scene.grid use of it",
    "autoware_carla_scenario.rerun_lidar": "imports the Rerun SDK (at run time), which Codon has no model of, and holds it as `Any`; the name and place of a run's sensor recording (`SENSORS_SUFFIX` and `lidar_recording_path()`) are the checked run_outputs's (#1678), which it re-exports; so are a camera's mount, the colours of a sweep, the sensors' entities and the parse of `rerun rrd print` (`CameraMount`, `_height_colours()`, `SENSOR_ENTITIES`, `_is_sensor_entity()`, `_CHUNK_LINE` and `chunk_entities()`) the checked rerun_sensor_mount's (#1688), as is the scan of a recording's bytes for the sensors' entity paths (`_SCAN_BLOCK` and `carries_sensors()`, #1697), which it re-exports too; entity.carla_driver_entity (itself excluded) and rerun use it",
    "autoware_carla_scenario.ros2.cyclone": "imports cyclonedds (its domain participant, readers, writers, topics and QoS policies) and ros2.messages, which imports it too; ros2/cyclone.codon models the CycloneRos2Transport that entity.ros2_entity builds",
    "autoware_carla_scenario.ros2.messages": "imports cyclonedds (the IdlStruct base of every message, and the IDL field types `array[float64, 36]` and `sequence[TrajectoryPoint]`, which Codon cannot express)",
    "autoware_carla_scenario.scaffold.generator": "imports ast, functools, importlib.metadata, templating (jinja2) and, inside functions, packaging.requirements (which the packaging model does not declare), typecheck.transform and authoring.package_export (pydantic, yaml, jinja2, through authoring.models, authoring.persistence and templating), which are not checked, and reads `parse_args()`'s Namespace by attribute (`args.name`), which Codon cannot type; its naming rules, and the framework-name rule it shares with authoring.package_names, are the checked scaffold.names', and so are the refusals of a package name (`check_package_name()`, `_FRAMEWORK_TOP_LEVEL_MODULES`, `_DEPENDENCY_IMPORT_NAMES`, `_DEPENDENCY_DISTRIBUTION_NAMES`, which it re-exports, and the stems of the generated modules outside the import package, `generated_module_names()`, #2711) and of a scenario name (`check_scenario_name()`), the class names a scenario gets (`scenario_class_names()`) and the walk of the file manifest for the names it reserves (`reserved_scenario_names()`, #2364); what stays here reads the names those rules are given: the stdlib's, the installed dependencies' (`_dependency_import_names()`, `_dependency_distribution_names()`, importlib.metadata), the rendered templates' (`_template_globals()`, `_template_imported_modules()`, jinja2 and ast) and the framework's conf tree's (`_builtin_scenario_groups()`), each cached with functools; putting a rendered package in place and the error of a target that exists (`_move_into_place()`, `_occupied()`, `_RENAME_ONTO_OCCUPIED`, `PackageExistsError`) are the checked scaffold.placement's (#2144), which it re-exports; scaffold/generator.codon declares what the checked scaffold package re-exports of it, `PackageExistsError` included, which the package still imports from scaffold.generator, so a scenario importing it from either finds the model's `compile_error`s as before",
    "autoware_carla_scenario.slurm.cli": "imports slurm.submit, which is not checked, and more of argparse than its shim declares (`argparse.Namespace`), reads `parse_args()`'s Namespace by attribute (`args.batch_dir`), which Codon cannot type, and reads the manifest as a `dict` reads it (the checked slurm.manifest's uncalled Manifest.get() and `manifest[key]`, values of any type); what it collects, and which unfinished cases it resubmits, are the checked slurm.collect's, and what `status` prints, whether a batch is busy (the resubmit's check), which cases `resubmit --cases` names and what `cancel` cancels the checked slurm.status'",
    "autoware_carla_scenario.slurm.submit": "imports omegaconf (inside functions), which is not checked, and takes the manifest as it builds it (`dict[str, Any]`) or as it is read back (the checked slurm.manifest's Manifest, through its uncalled get() and `manifest[key]`, values of any type) and a function as `Callable[..., Any]`, which Codon cannot express; the job scripts and sbatch command lines it writes and runs are built, and the scripts written (`_write_script()`, #2124, which it re-exports), by the checked slurm.scripts, and run, as squeue, scancel and scontrol are, by the checked slurm.queue; following a submission until it ends and what a submitter says of it once submitted (follow, after_submit) are the checked slurm.follow's, which it re-exports",
    "autoware_carla_scenario.slurm.worker": "imports crash_report (sentry_sdk), traceback, `contextlib.contextmanager`, more of threading and importlib than their shims declare (`threading.Event`, `importlib.import_module()`), omegaconf (inside functions), and, inside functions, commonroad.session (concurrent.futures) and examples.run (hydra, omegaconf), which are neither checked nor modelled, and, inside run_task(), typecheck.mode (the checker, outside the library check); imports `RerunConverter` (under `TYPE_CHECKING`) from rerun, which is not checked, and whose model does not declare `RerunConverter.close()` (`report()`, which it imports inside a function, is the checked rerun_report's, #2124); compares config values of any type (`Any`); the files of the start lock where the file system has no flock (creating, reading, releasing and removing a stale one, the file server's clock, `_NO_FLOCK_ERRNOS`) are the checked slurm.start_lock's (#2116), and so is taking a stale one over, one waiter at a time (`_take_over()`, `_TAKEOVER_STALE_AFTER`, #2144), which it re-exports; reading a ROS domain id an environment holds and taking a task's domain for one (`_env_domain_id()`, `_take_domain()`) are the checked slurm.ports' (#2124), which it re-exports; the start-turn wait, the reading of a process's status, the sum of a process tree's resident memory, the memory report and the bridges' addresses are the checked slurm.task_timing's, and whether a differing config string names the same file the checked slurm.same_files' (#1720); the overrides a crash report's repro.sh runs a case with are the checked crash_report_settings' (`repro_overrides()`, #2386), which repro_overrides() here calls with the case's scenario and overrides as text and the launcher.type of its composed config (#2616)",
    "autoware_carla_scenario.sweeper": "re-exports, besides the checked sweeper.bindings, sweeper.constraints and sweeper.map_loader, sweeper.expand (omegaconf) and sweeper.lanelet_constraint_sweeper (hydra)",
    "autoware_carla_scenario.sweeper.expand": "imports omegaconf, and openodd inside a function; imports `OddDraws` (under `TYPE_CHECKING`) and `ODD_CASE_KEY`, `QUANTILE_DRAWS`, `case_settings()`, `check_sample_settings()`, `controls_from_mapping()`, `encode_case()`, `key_name()`, `sample_draws()`, `sample_knobs()`, `sample_odd()`, `scenario_backend()`, `search_from_config()`, `seed_setting()` and `whole_number_setting()` from odd.sampler (inside _with_odd_samples(), _refuse_overridden(), _config_seed(), _case_index() and expand_config()), `lanelet_readings()` from odd.route (inside _case_readings()) and `ControlsError` and `validate_controls()` from odd.controls (inside scenario_controls()), which the odd model does not declare; expand_sweep() and expand_route() take the sweep, the route search, the map and the ODD as `Any` and `Mapping[..., Any]`, which Codon cannot express; the lanelet a base case is on, whether a drawn case fits a base case and which base case each drawn case is put on are the checked sweeper.case_choice's, as are the config key an override names and a binding's write of an override (#2279), and the lanelet key a walk-back moves (`_walk_back_lanelet_key()`) is the checked sweeper.bindings's (#1697), and the text refusing the run's arguments that set what a drawn case sets (`_overridden_message()`: what draws each key it sets, and how to hold it instead) is the checked sweeper.overridden's, which it re-exports, and a route sweep's `scenario.route.case_count` -- the route cases the relations keep -- with the document parameters drawn for each case (`DRAWN_PARAMS_KEY`, `with_route_counts()`, `without_case_count()`, #2813) are the checked sweeper.route_counts', which it re-exports (`DRAWN_PARAMS_KEY`, `without_case_count()` as `_without_case_count()`) and which _with_route_counts() hands the key document parameters are under",
    "autoware_carla_scenario.sweeper.grid": "imports sweeper.relations (ast, z3) and, inside case_values(), hydra's override parser, which are not checked; holds a sweep's sections and a case's values as `Mapping[Any, Any]` and `Callable[[str], Any]` of mixed value types, which Codon cannot express; the values it enumerates are the checked sweeper.distributions' (`ValuesDistribution`); how a number is written in a case's override (`number_text()`), the key a case's tags are written to (`CASE_TAGS_KEY`) and what a tag's name looks like (`TAG_PATTERN`) are the checked sweeper.grid_text's, which it re-exports",
    "autoware_carla_scenario.sweeper.relations": "imports z3 (a C++ extension, inside _z3()) and ast, whose node classes and `ast.unparse()` Codon has nothing for; holds an expression's tree and its Z3 terms as `Any` (a number or a condition, a Z3 real or boolean), which Codon cannot express; the distributions it draws from are the checked sweeper.distributions'",
    "autoware_carla_scenario.sweeper.lanelet_constraint_sweeper": "imports omegaconf, hydra, tqdm, sweeper.expand (omegaconf) and hydra_compat (argparse, hydra), and, inside functions, examples.run (hydra, omegaconf) and odd.controls (omegaconf, difflib; `ControlsError` and `format_diagnostics()`), which are neither checked nor modelled; derives hydra's `Sweeper` and `CompactHydraException`; imports `RerunUnavailableError` from rerun, which the rerun model does not declare, and, inside a function, `T4UnavailableError` from t4, which the t4 model does not declare; its cases are forked, stopped and waited for by the checked sweeper.isolation, a case's timeout is checked as a whole number of seconds and its verdict read as an exit status by the checked sweeper.job_status (#1712), as are why a job was given up, the text of `SWEEP_RESUME_FROM` and the job directories no other job shares (#2279), and the stems its case runs left in a directory are worked out by the checked run_outputs, and what a job's directory is cleared of and given (an earlier run's or a failed attempt's outputs, the markers: `_remove_earlier_outputs()`, `_remove_run_stems()`, `_write_unfinished_marker()`, `_write_marker()`, `_remove_marker()`) is the checked sweeper.job_status's (#2306), which it re-exports",
    "autoware_carla_scenario.t4": "hands the world and the sensors to the T4 writer, a Rust extension imported at run time with importlib and held as a module (`Any`), and keeps NumPy arrays, datetime and threading.Condition waits Codon has no model of; t4.codon models what scenario_runner and scenario_queue use of it",
    "autoware_carla_scenario.t4_scene.__main__": "the scenario-t4scene command: imports t4_scene.convert, which is not checked, and reads `parse_args()`'s Namespace by attribute (`args.step`), which Codon cannot type; the logs it converts and the two of one stem it refuses to write into one directory are the checked t4_scene.grid's (`trajectory_logs()`, `stem_collision()`)",
    "autoware_carla_scenario.t4_scene._proto.t4_scene_pb2": "imports google.protobuf",
    "autoware_carla_scenario.t4_scene.convert": "reads JSON-lines records of mixed value types (`dict[str, Any]`, which Codon cannot express) with orjson, imports numpy.typing (`NDArray`), which Codon's numpy lacks, and builds protobuf messages (t4_scene._proto); its frame math (the map frame's positions and angles, the rotations and quaternions) is the checked t4_scene.frames (#1665), and so is the check of a rear-axle offset (`checked_rear_axle_offset()`, #1697), which it re-exports for t4_scene.live and t4_scene.__main__; the suffixes of a T4Scene and its map (`SCENE_SUFFIX`, `MAP_SUFFIX`) are the checked run_outputs's (#1713); the contract's codes it writes (a road user's object category, `_label()`, `_VEHICLE`, `_BICYCLE`, `_PEDESTRIAN`; a bulb's colour, shape and status, `_COLORS`, `_CIRCLE`, `_STATUSES` and the `_STATUS_*` values; the ego's turn indicator, `_TURN_INDICATORS`) and its reading of a logged number that may be null (`_nullable()`, `_xyz()`) are the checked t4_scene.codes', which it re-exports; t4_scene.codon models the write_t4_scene() the checked t4_scene.exporter calls",
    "autoware_carla_scenario.t4_scene.live": "builds the run's scenes with t4_scene.convert, which is not checked, from a subclass of trajectory_recorder's TrajectoryRecorder (excluded), and imports numpy.typing (`NDArray`); entity.carla_driver_entity (excluded) is all that uses it; the level rig's rotations from the ego's poses and a LiDAR sweep in T4's `[N, 5]` layout (`_yaw_rotations()`, `_t4_points()`) are the checked t4_scene._live_geometry's, which it re-exports",
    "autoware_carla_scenario.t4_scene.map_resource": "builds protobuf messages (t4_scene._proto); the OSM bytes it carries and their digest (`local_meters_osm()`, `resource_digest()`, `CENTERLINE_INVERTED_TAG`) are the checked t4_scene.osm's (#2116), which it re-exports",
    "autoware_carla_scenario.t4_scene.route": "Codon crashes compiling RouteGraph.of(), which builds the lane graph with lanelet2's routing graph (a segmentation fault, or an assertion at translate.cpp:193); imports numpy.typing (`NDArray`), which Codon's numpy lacks; holds the lane graph as `Mapping[int, tuple[int, ...]]` attributes; and moves a map's points with `Lanelet.resetCache()` and `LineString3d.__setitem__()`, which the lanelet2 model does not declare; t4_scene.convert and t4_scene.live, which are not checked, are all that use it; the polyline geometry its walk reads (a centreline resampled to its stations, the distance from points to polylines' segments and their unit tangents: `_resample()`, `_segment_distance()`, `_segment_distance_dense()`, `_unit_tangents()`, `_STATIONS`, `_DISTANCE_BLOCK`) is the checked t4_scene._route_geometry's, which it re-exports",
    "autoware_carla_scenario.templating": "imports jinja2; its filters escape with the checked text_escape",
    "autoware_carla_scenario.tools.detect_no_3d_model_lanelets": "imports omegaconf, yaml and tqdm, which are not checked, and more of argparse than its shim declares (`argparse.Namespace`), and reads `parse_args()`'s Namespace by attribute (`args.yaml_path`), which Codon cannot type; writing the map configuration in place or through a temporary file, and describing the error of either (`_write_in_place()`, `_write_atomically()`, `_PartialWriteError`, `_describe_os_error()`), are the checked tools.file_writes' (#2135), which it re-exports, and the YAML text it writes (rendering the key and its list, the comment after the key's `:` without the lookbehind regex, the line's rest from the nodes' indices, the insert after a section's last line: `_format_value()`, `_key_line_tail()`'s index half, `NO_3D_MODEL_KEY`) is the checked tools.yaml_text's (#2364), which it re-exports; finding the nodes and their indices (PyYAML) and the reparse check stay",
    "autoware_carla_scenario.traffic.mesoscopic_engines": "holds engine factories behind the `MesoscopicEngineFactory` alias, `Callable[[MesoscopicEngineRequest], MesoscopicModel]` (\"expected type expression\"), and the structural `MesoscopicModel` it returns stands for models of several classes (the checked traffic.mesoscopic's queue model, the excluded traffic.sumo.mesosim's, a plugin's), which Codon cannot express, and its plugin walk imports autoware_carla_scenario.registry, which is neither checked nor modelled, as traffic.registry's does; the checked traffic.fidelity imports it only inside MesoscopicConfig.from_mapping, which the check does not call",
    "autoware_carla_scenario.traffic.registry": 'holds backend factories behind the `TrafficBackendFactory` alias, `Callable[[Mapping[str, Any]], TrafficBackend]` ("expected type expression"), and takes their options as `Mapping[str, Any]`, which Codon cannot express; load_traffic_backend_plugins and the _walk_traffic_backend_plugins it calls import, inside them, autoware_carla_scenario.registry (`_PLUGIN_LOAD_LOCK`, `load_entry_point_plugins()`), which is neither checked nor modelled and is the first error the check reports (UNCALLED entries for both would skip those imports, but not the alias); traffic.codon models it for the traffic package',
    "autoware_carla_scenario.traffic.sumo.backend": "imports traci, sumolib and libsumo inside its functions, and builds its network and reads its signals and crossings with build_network(), SignalTable and crossing_edges() of the checked traffic.sumo.network, which the check leaves SignalTable.links() uncalled of, for roadgen's trace queries; holds SUMO's connection as `_traci: Any` (traci or libsumo, whichever _load_traci() finds) and sumolib's network as `_net: Any`, and takes CARLA's world, its actors and the scenario's entities typed `Any`, which Codon cannot express; the signal states it sets, SUMO's step per CARLA tick, the links a program lets go together and its junction link matching (each crossing's vehicle links, `crossing_links()`; the links left on SUMO's own program, `unfollowed_links()`; a bicycle ride's first lane per link and its road-to-road vehicle links, `first_lanes()` and `vehicle_links()`; a lane's edge, `lane_edge()`) are the checked traffic.sumo.signal_states' (#2364), which it calls with the controlled links read off TraCI, and its command-line options, mode bits, vehicle types and type files the checked traffic.sumo.options'; its pure helpers (`_sight_cap()`, `_safe_weights_prefix()`, `_sumo_velocity()`, `_lane_step()` and `world_opendrive()`) are the checked traffic.sumo.geometry's (#2306), which it re-exports, as are the choice of the vehicles nearest the ego (`nearest_cut()`, `nearest_by_distance()`, which _nearest() calls with the distances read off TraCI), the angle a person faces back along a crossing (`crossing_back_angle()`, which _person_angle() calls over sumolib's crossing shape) and the turn _runs_along() measures (`_wrap()`, #2386), and the SUMO class and type a scenario's vehicle joins as the checked traffic.sumo.options' (`sumo_class_of()`, #2386, which _sumo_class() calls with the blueprint's attributes); the lane change a vehicle was asked for and the lateral limits a stretched crossing is given (`_LaneChangeRequest`, `_CROSSING_MAX_LATERAL_SPEED_MPS`, `_CROSSING_LATERAL_ACCEL_MPS2`) are the checked traffic.sumo.lane_change's, which it re-exports",
    "autoware_carla_scenario.traffic.sumo.hybrid": "reads SUMO's network with sumolib (imported inside its functions) as `Any` values, which Codon cannot express, and holds the mesoscopic model as the excluded traffic.mesoscopic_engines' `MesoscopicModel` protocol (the checked traffic.mesoscopic's queue model, the excluded traffic.sumo.mesosim's, or a plugin's); the TrafficManager side it extends is the checked traffic.traffic_manager",
    "autoware_carla_scenario.traffic.sumo.mesosim": "starts SUMO as a process of its own (subprocess, socket) and holds a TraCI connection to it as `_conn: Any` (traci, imported inside its functions), which Codon cannot express; the vehicles it holds are the checked traffic.mesoscopic's MesoVehicle and its roads its MesoLink, and its pure helpers (`segment_count()`, `_height_at()` and `_angle_between()`) the checked traffic.sumo.geometry's (#2306), which it re-exports",
    "autoware_carla_scenario.trajectory.authoring": "parses document values of `Any` (YAML rows, editor fields) into `dict[str, Any]`, which Codon cannot express; what it does with the editor's text and with parsed rows is the checked trajectory.vertex_text's, and the typed builders it re-exports (the goal, via lanelets, timing and lanelet path) are the checked trajectory.authored's",
    "autoware_carla_scenario.trajectory_recorder": "writes JSON-lines records of mixed value types (`dict[str, Any]`, which Codon cannot express) serialised with orjson (module level; `orjson.JSONEncodeError`), reads the projector's settings as a YAML mapping of values of any type (`_projector_info`, through coordinate.projection's uncalled read_projector_info), and neither has a Codon model; trajectory_recorder.codon models what scenario_runner uses of it",
    "autoware_carla_scenario.ui": "imports more of argparse than its shim declares (`argparse.REMAINDER`) and reads `parse_args()`'s Namespace by attribute (`args.host`), which Codon cannot type; imports uvicorn, ui.app (fastapi) and the registry (omegaconf, importlib) inside main(), and ui.recordings (tarfile) inside a function",
    "autoware_carla_scenario.ui.app": "imports fastapi, starlette (`starlette.convertors`), web_guard (fastapi), which is not checked, asyncio, more of contextlib than its shim declares (`asynccontextmanager`, for _lifespan()), openodd (a Rust extension) inside _openodd(), and map_fit (omegaconf) inside run_scenarios(); whether a request body is sent as JSON, a session's reference and the ODD attribute a query names (`_is_json_type()`, `_session_ref()`, `_attribute()`) are the checked ui.request_values's (#2135), which it re-exports, and so is whether an error is answered with a page, of the request's path and `Accept` header (`wants_page()`, which _wants_page() reads off the request, #2354); `_parse_ref()` stays, reading the session's directory under this module's `_base_path()`, which tests patch; the scenarios a batch's summary names (`batch_scenarios()`, in _scenarios()) are the checked ui.comparison's and a batch directory's session page (`batch_session_url()`, in _session_of(), under `_base_path()`) the checked ui.case_paths's (#2386)",
    "autoware_carla_scenario.ui.cases": "reads JSON documents, and the verdicts and durations in them, of any type (`Any`), and a run's overrides with yaml (imported inside the functions), and, inside _as_jobs_receive(), imports Hydra's override parser (`hydra.core.override_parser.overrides_parser`), which is neither checked nor modelled; the path guard, the case stems and a batch's stamp (`batch_stamp`, `_summary_is_current`) are the checked ui.case_paths's, the overrides every job of a session shares (`_shared_overrides()`, session_overrides()'s fallback) the checked ui.case_paths's too, and whether a SLURM case's outcome is stale the checked slurm.collect's (`stale_reason()`, and `_stale()`, which reads it without letting an unreadable record break the page, #2285); every function left here reads a batch's JSON documents (`Any`, `dict[str, Any]`), so checking it would leave all but case_files UNCALLED",
    "autoware_carla_scenario.ui.models": "imports pydantic",
    "autoware_carla_scenario.ui.recordings": "imports base64, io, tarfile, urllib.request and zlib, and, inside functions, the converter (autoware_carla_scenario_rerun, a Rust extension), which it holds as a module of any type (`Any`); the web viewer's selection and the path rules of the recordings and of the web viewer's copy are the checked ui.web_viewer_paths's, and whether a recording is fresh, putting a recording in place and swapping a copy of the web viewer into place (`_fresh()`, `_publish()`, `_swap_into_place()`) the checked ui.recording_files' (#2124), which it re-exports, as is the name of a recording kept in the cache (`cached_recording_name()`), which it imports: `_cached_recording()` stays, joining that name to this module's `_cache_root()` so that a patch of `recordings._cache_root` reaches it",
    "autoware_carla_scenario.ui.results": "imports ui.cases, which is not checked and has no model (and whose readers of a JSON document, a verdict, a duration and a run's overrides it re-exports), and openodd (a Rust extension) inside CaseResult.coverage_viewable; reads JSON documents and trajectory log records of any type (`Any`); the comparison of sessions (fed the buckets and key read here), a case's outcome and scenario (also session_scenarios()'s, #2386), and its key by overrides are the checked ui.comparison's, only the key's fallback (the JSON of the ODD values the case was drawn at) is built here, and a session's job indices and a case's `scenario=` override are the checked ui.case_paths's; what is left reads coverage documents and trajectory records of any type, and its typed logic is already checked in ui.comparison, ui.drive_metrics and ui.case_paths",
    "autoware_carla_scenario.ui.scanner": "imports the registry (omegaconf, importlib), which is not checked, ui.models (pydantic), whose model declares none of the view models it builds, and ui.cases, which is not checked and has no model (a verdict, a duration and a run's overrides are read with its readers); reads JSON documents of any type (`Any`); a run's result suffix is the checked run_outputs's (`RESULT_SUFFIX`, #1704), and the `scenario=` override a batch case's label gives the checked ui.case_paths's (`scenario_overrides()`, which _entry_overrides() feeds from the entry it reads, #2354)",
    "autoware_carla_scenario.ui.sweep_resolver": "imports hydra, the registry (omegaconf, importlib) and ui.scanner (the built-in config directory, `BUILTIN_CONF_DIR`), which is not checked, and, inside resolve_sweep() and fitting_scenarios(), authoring.hydra_config (pydantic, through authoring.models), odd.controls, sweeper.expand and map_fit (omegaconf), which are not checked; holds a composed config as `Any`, which Codon cannot express; imports `OddDraws` from odd.sampler (under `TYPE_CHECKING`), which the odd model does not declare",
    "autoware_carla_scenario.utils.config": "reads the fields of a dataclass it is handed as a class (`type`, dataclasses.fields) and, in null_as_default(), their annotations, takes the options as `Mapping[str, Any]` and, in checked_str_list(), checked_section() and checked_mapping_list(), a list setting or a nested options section of any type (`value: Any`), which Codon cannot express",
    "autoware_carla_scenario.utils.yaml12": "imports yaml: a PyYAML loader class (YAML 1.2's booleans), which Codon has no model for; authoring.persistence and autoware_stack.devcontainer, neither of them checked, read YAML with it",
    "autoware_carla_scenario.weather_rules": "imports openodd (a Rust extension), reads rule files and `environment.rules` as `Mapping[str, Any]`, and imports odd.backend inside a function, which Codon cannot express; weather_rules.codon models what visibility and actions.environment use of it; the quantities, the weather inputs, `rule_values()` and which `vehicles` entry a vehicle follows (`vehicle_entry()`) are the checked weather_inputs's (#1732)",
    "autoware_carla_scenario.web_guard": "an ASGI middleware: takes ASGI scopes and messages as `MutableMapping[str, Any]` and calls the application and `send` as async callables, which Codon cannot express; imports fastapi; what it decides of the header values it reads off a scope -- the `Host` names an application answers to (`HostAllowlist`, `is_wildcard()`), how a `Host` header and an `Origin` read (`_split_host()`, `_parse_origin()`, `_origin()`), and what a request from another site or under a foreign `Host` is refused with (`foreign_site()`, `refusal()`, `STATE_CHANGING_METHODS`) -- is the checked web_origin's (#2364), which it re-exports; what stays is reading the headers, scheme and method off the scope (`_headers()`, `_foreign_site()` and `RequestGuard.refusal()`, which hand them to web_origin), answering a refusal, the framing headers and the route dependency",
    "autoware_carla_scenario.wosac": "re-exports wosac.convert and wosac.pack, which are not checked, and the generated protobuf modules (wosac._proto), which import google.protobuf",
    "autoware_carla_scenario.wosac.__main__": "the scenario-wosac command: imports yaml and orjson, and wosac.convert and wosac.pack, which are not checked, and more of argparse than its shim declares (`argparse.Namespace`), and reads `parse_args()`'s Namespace by attribute (`args.paths`), which Codon cannot type; the logs it exports and the two of one stem it refuses to write into one directory are the checked t4_scene.grid's (`trajectory_logs()`, `stem_collision()`)",
    "autoware_carla_scenario.wosac._proto.camera_tokens_pb2": "imports google.protobuf",
    "autoware_carla_scenario.wosac._proto.compressed_lidar_pb2": "imports google.protobuf",
    "autoware_carla_scenario.wosac._proto.dataset_pb2": "imports google.protobuf",
    "autoware_carla_scenario.wosac._proto.keypoint_pb2": "imports google.protobuf",
    "autoware_carla_scenario.wosac._proto.label_pb2": "imports google.protobuf",
    "autoware_carla_scenario.wosac._proto.map_pb2": "imports google.protobuf",
    "autoware_carla_scenario.wosac._proto.scenario_pb2": "imports google.protobuf",
    "autoware_carla_scenario.wosac._proto.sim_agents_submission_pb2": "imports google.protobuf",
    "autoware_carla_scenario.wosac._proto.vector_pb2": "imports google.protobuf",
    "autoware_carla_scenario.wosac.convert": "reads trajectory logs with t4_scene.convert, which is not checked (JSON-lines records of mixed value types, `dict[str, Any]`, which Codon cannot express), with its presence check and box poses (`_Log.present()`, `box_poses()`), writes them with orjson and builds protobuf messages (wosac._proto); the suffixes it writes are the checked run_outputs's, and the blueprints of a cyclist the checked constants's (`CARLA_BICYCLE_BLUEPRINTS`), and the ids and counts it takes the checked wosac.ids's (`object_id_of()`, `scenario_id_of()`, `checked_count()`)",
    "autoware_carla_scenario.wosac.pack": "imports tarfile and google.protobuf (`json_format`, `message.DecodeError`), and builds protobuf messages (wosac._proto); takes the submission's metadata as `Mapping[str, Any]`, which Codon cannot express; the counts it takes are the checked wosac.ids's (`checked_count()`), and what it decides of the plain values it reads off a run's sidecar or a rollout's trajectories -- the tolerances and the initial state an agent starts from (`check_tolerance()`, `check_initial_state()`, `POSITION_TOLERANCE_M`, `HEADING_TOLERANCE_RAD`), one scenario hash and a seed of its own per run (`RunIdentities`), a scenario's rollout count, the agents common to its rollouts and its trajectories' rows (`check_rollout_count()`, `common_object_ids()`, `trajectory_rows()`, `same_rows()`) and the shards' names and shares (`shard_name()`, `shard_bounds()`, `SHARD_PREFIX`) -- are the checked wosac.rollout_checks', which it re-exports",
}

#: Model modules (``codon/autoware_carla_scenario/<name>.codon``) the library
#: check compiles from the checked source they model instead: once all of the
#: modules named are checked, the model module re-exports their definitions,
#: so every module of the check -- checked or model -- has the same types.
#: Without it, a checked module handing its own pose to a model function
#: (``to_opendrive``) would hand the wrong type.
REPLACED_MODELS: dict[str, tuple[str, ...]] = {
    # So the checked BridgedEgoEntity hands the pose the model's to_map_frame
    # returns to the checked AutowareBridge.configure().
    "_bridge_pose": ("autoware_carla_scenario.autoware_bridge.base",),
    # So a scenario hands the GroundProjectionConfig it imports from the
    # top-level package (the model) to the checked VehicleEntityConfig (#99).
    "_ground_projection": ("autoware_carla_scenario.coordinate.snap",),
    # So a checked scenario (examples) hands the FailureCategory it imports
    # from the model to the checked BaseScenario.register_fail_condition().
    "failure": ("autoware_carla_scenario.failure",),
    # So the model GitMapCache (maps/cache.codon) takes and returns the
    # checked MapSource that the checked maps.resolver hands it.
    "_map_source": ("autoware_carla_scenario.maps.source",),
    "_poses": (
        "autoware_carla_scenario.coordinate.frames",
        "autoware_carla_scenario.coordinate.poses",
    ),
    # So the model CycloneRos2Transport (ros2/cyclone.codon), which the checked
    # entity.ros2_entity builds, derives from the checked Ros2EgoTransport and
    # takes the checked Ros2EgoConfig.
    "_ros2": (
        "autoware_carla_scenario.ros2.config",
        "autoware_carla_scenario.ros2.transport",
    ),
    "_vehicle_entity": (
        "autoware_carla_scenario.entity._spawn",
        "autoware_carla_scenario.entity.vehicle_entity",
    ),
}

#: Checked modules that import another checked module through its model
#: rather than its source, by importing module -> the modules so imported.
#: The module keeps the model's types: they never meet the checked module's.
#: It serves two cases:
#:
#: - An import cycle Codon cannot resolve: each module names the other's
#:   types where Codon resolves them when it reads the module (a class-level
#:   attribute, a global, a signature), so neither can be read first.
#: - A call of an ``UNCALLED`` function of the imported module.  Codon
#:   compiles a function when something calls it, so a checked caller would
#:   compile the uncalled function's body through the call; through the model,
#:   the caller is compiled against the model's declaration of it instead
#:   (``actions.play_motion`` calling ``pedestrian.soma.load_soma_motion``,
#:   whose ``numpy.load`` of an .npz Codon cannot compile).
MODELLED_IMPORTS: dict[str, tuple[str, ...]] = {
    # BaseScenario holds Measures (`_measures: dict[str, Measure]`), and
    # measures holds the running BaseScenario (`_MEASURED`).
    "autoware_carla_scenario.measures": ("autoware_carla_scenario.scenario_base",),
    # PlannedRoute.of_scenario() reads a BaseScenario, which holds an
    # EgoVehicle, whose route_to() plans with route_poses().
    "autoware_carla_scenario.odd.route_plan": (
        "autoware_carla_scenario.scenario_base",
    ),
    # _record_run() calls capture() and reads its id, both UNCALLED (the
    # distributions as `dict[str, Any]` records): through environment.codon,
    # which declares them, the calls do not compile their bodies.
    "autoware_carla_scenario.scenario_runner": ("autoware_carla_scenario.environment",),
    # PlayMotionAction.__init__() calls load_soma_motion(), which is UNCALLED
    # (numpy.load of an .npz): through pedestrian/soma.codon, which declares
    # it, the call does not compile its body.
    "autoware_carla_scenario.actions.play_motion": (
        "autoware_carla_scenario.pedestrian.soma",
    ),
}


def package_modules() -> dict[str, Path]:
    """Every module of the package but ``typecheck/``: dotted name -> source file."""
    root = Path(__file__).resolve().parent.parent
    out: dict[str, Path] = {}
    for path in sorted(root.rglob("*.py")):
        parts = list(path.relative_to(root).with_suffix("").parts)
        if parts[0] == "typecheck":
            continue
        if parts[-1] == "__init__":
            parts.pop()
        out[".".join([root.name, *parts])] = path
    return out
