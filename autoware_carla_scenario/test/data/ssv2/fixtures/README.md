# scenario_simulator_v2 fixtures

From [tier4/scenario_simulator_v2](https://github.com/tier4/scenario_simulator_v2)
at `d5f674cade8d315894cd2cedf955f4f2c86a5be8`, under its Apache License 2.0
(Copyright TIER IV, Inc.):

* `sample.yaml`, `all-in-one.yaml`,
  `RoutingAction.FollowTrajectoryAction-straight.yaml` --
  `test_runner/scenario_test_runner/scenario/`;
* `lane_change.xosc` -- `openscenario/openscenario_interpreter/example/`.

Written for these tests:

* `RoutingAction.FollowTrajectoryAction-straight.xosc` -- the YAML of the
  same name, converted to XML by `openscenario_utility`'s rule (a lower-case
  key is an attribute, an upper-case one an element) with Python's
  `yaml` and `xml.etree`, independently of the Rust reader;
* `lane_change.distribution.xosc` -- a deterministic parameter distribution
  over `lane_change.xosc`.
* `cut_in.yaml` (an NPC cuts in ahead of the ego; `ScenarioModifiers`) and
  `pedestrian_crossing.yaml` (a pedestrian crosses on red), each checked
  with scenario_simulator_v2's own `openscenario_utility`: converted to
  XML and validated against its OpenSCENARIO 1.2 XSD. `cut_in.xosc` (the
  first of `cut_in`'s variations) and `pedestrian_crossing.xosc` are that
  converter's output. The NPC's `laneId` was then changed from `34510` to
  `34462` in both `cut_in.yaml` and `cut_in.xosc`, so that on the
  Kashiwanoha map it starts in the lane right of the ego's (`34513`) and
  cuts in to the left (`34510` follows `34513` in the same lane). The
  converter writes an attribute's text as it is, so the XML is still what
  it would write;
* `cut_in.distribution.xosc` -- a deterministic parameter distribution over
  `cut_in.xosc`; `cut_in.repeated.distribution.xosc` varies `npc_offset` in
  two of its distributions.
* `flag.yaml` -- a parameter used as a flag (set by one event, read as
  `true` and as `false` by two others) and a delayed simulation-time
  condition; for the autoware_carla_scenario backend.
* `packages/` -- the catalogs the fixtures name, laid out as the ROS
  packages' share directories they are found in (pass
  `packages={"<name>": "packages/<name>"}`), from the same
  scenario_simulator_v2 commit: `openscenario_experimental_catalog/vehicle/`
  and `scenario_test_runner/scenario/catalog/`.
* `grid3x2_cut_in.yaml` -- a cut-in on `tools/synthetic_t4/samples/maps/grid3x2_signal`,
  a map with an OpenDRIVE twin, so its document runs in CARLA
  (`tools/carla_run`).
* `town10_cut_in.yaml` and `town10_pedestrian_crossing.yaml` -- the cut-in
  and the pedestrian crossing on Town10HD_Opt's lanelets
  (AutowareFoundation/carla-ue5-maps), which ran in CARLA through
  autoware_carla_scenario and in scenario_simulator_v2 25.0.22 (its docker
  image, with no Autoware: the ego's controller removed, the map's projector
  a TransverseMercator at (0, 0)). What ssv2 asks beyond its XSD: a
  pedestrian's `model`, an element of another act named by its path
  (`story::act::group::maneuver::event`), and no `sinusoidal` lane change.
