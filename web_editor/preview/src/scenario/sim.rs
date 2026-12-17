//! The interpreter: a document on mini-carla's world, tick by tick.
//!
//! Each tick: the actions step through their lifecycle (as
//! `actions/base.py`'s `BaseAction.tick`), every road user is given its
//! control (the ego the STL driver's plan, the others pure pursuit along
//! their lanes), the world ticks, and then the verdict is checked as
//! `scenario_runner.py` checks it: the pass conditions in order (the first
//! that fires passes the run), then the fail conditions in order (the first
//! that fires fails it), then the document's `timeout_seconds`.

use super::conditions::{CNode, Compiler, Ctx, Evaluator};
use super::doc::{ActionDef, Document, EntityDef, PreviewInput};
use super::frame::{ActorOut, Frame, LightOut, VerdictOut};
use super::lanes::{wrap_angle, LaneMap, LanePath, Polyline, Stop, P2};
use crate::stl::{DriveInput, StlConfig, StlDriver, WorldActor};
use mini_carla::msg::{AckermannControl, ActorDescription, Transform, Vec3, WalkerControl};
use mini_carla::odr::Approach;
use mini_carla::world::{Kind, World, TL_GREEN, TL_RED, TL_YELLOW};
use std::collections::{BTreeMap, BTreeSet, HashSet};

/// Action types the preview performs.
pub const SUPPORTED_ACTIONS: &[&str] = &[
    "set_speed",
    "follow_speed",
    "lane_change",
    "spawn",
    "despawn",
    "walk_straight",
    "traffic_signal",
    "adversarial_brake",
    "set_relative_speed",
];

/// How hard an NPC brakes for what is ahead of it, and for
/// `adversarial_brake`.
const NPC_COMFORT_DECEL: f64 = 2.5;
/// mini-carla's Ackermann speed loop: acceleration = this x speed error.
const ACKERMANN_SPEED_GAIN: f64 = 1.5;
const ADVERSARIAL_DECEL: f64 = 6.0;
const NPC_MAX_ACCEL: f32 = 3.0;
/// Gap an NPC keeps to what is ahead of it, standing.
const NPC_STANDSTILL_GAP: f64 = 3.0;
/// The STL driver plans every this many seconds of simulated time.
const PLAN_PERIOD_S: f64 = 0.1;
/// The plan's speed is read this far ahead: mini-carla's Ackermann speed
/// loop (gain 1.5 /s) then gives the plan's acceleration.
const SPEED_LEAD_S: f64 = 1.0 / ACKERMANN_SPEED_GAIN;
/// How much route ahead the ego is told about (the runtime's 80 m).
const PUBLISHED_ROUTE_M: f64 = 80.0;

/// An entity as conditions read it: the right-handed frame (x east, y north).
#[derive(Clone, Debug)]
pub struct EntityView {
    pub id: String,
    pub kind: String,
    pub present: bool,
    /// The actor's location (CARLA's `get_location`).
    pub origin: P2,
    /// Its bounding box's centre.
    pub centre: P2,
    pub yaw: f64,
    pub vel: P2,
    pub acc: P2,
    pub half_length: f64,
    pub half_width: f64,
    pub mass: f64,
}

impl EntityView {
    pub fn forward(&self) -> P2 {
        [self.yaw.cos(), self.yaw.sin()]
    }
    pub fn left(&self) -> P2 {
        [-self.yaw.sin(), self.yaw.cos()]
    }
}

/// A contact that began, between entities (`None`: something else).
#[derive(Clone, Debug)]
pub struct Contact {
    pub t: f64,
    pub a: Option<usize>,
    pub b: Option<usize>,
    pub relative_speed: f64,
}

/// An action's lifecycle (OpenSCENARIO's storyboard states), or skipped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActionPhase {
    Standby,
    StartTransition,
    Running,
    EndTransition,
    Complete,
    Skipped,
}

impl ActionPhase {
    pub fn osc_state(&self) -> &'static str {
        match self {
            ActionPhase::Standby | ActionPhase::Skipped => "standbyState",
            ActionPhase::StartTransition => "startTransition",
            ActionPhase::Running => "runningState",
            ActionPhase::EndTransition => "endTransition",
            ActionPhase::Complete => "completeState",
        }
    }
    pub fn frame(&self) -> &'static str {
        match self {
            ActionPhase::Standby => "waiting",
            ActionPhase::StartTransition | ActionPhase::Running | ActionPhase::EndTransition => {
                "running"
            }
            ActionPhase::Complete => "done",
            ActionPhase::Skipped => "skipped",
        }
    }
}

struct ActionRt {
    def: ActionDef,
    trigger: Option<CNode>,
    phase: ActionPhase,
    /// Ran at least once.
    done: bool,
}

/// A lateral move onto the path from `d0` metres off it: none until
/// `start`, then a smooth step over `length`.
#[derive(Clone, Copy, Debug)]
struct Lateral {
    d0: f64,
    start: f64,
    length: f64,
}

impl Lateral {
    fn offset(&self, s: f64) -> f64 {
        let u = ((s - self.start) / self.length.max(1e-3)).clamp(0.0, 1.0);
        self.d0 * (1.0 - u * u * (3.0 - 2.0 * u))
    }
}

struct Plan {
    t: f64,
    line: Polyline,
    speed0: f64,
    speeds: Vec<f64>,
}

struct Entity {
    def: EntityDef,
    is_ego: bool,
    is_walker: bool,
    actor: Option<u32>,
    path: Option<LanePath>,
    path_s: f64,
    lateral: Option<Lateral>,
    /// Which action is driving the lateral move.
    lateral_action: Option<usize>,
    target_speed: f64,
    cmd_speed: f64,
    /// m/s², how fast `cmd_speed` follows `target_speed` (None: at once).
    rate: Option<f64>,
    walk_dir: P2,
    prev_vel: Option<P2>,
    view: EntityView,
}

pub struct Sim {
    pub dt: f64,
    seed: u64,
    map: LaneMap,
    doc: Document,
    entities: Vec<Entity>,
    ego: Option<usize>,
    actions: Vec<ActionRt>,
    pass: Vec<CNode>,
    fail: Vec<CNode>,
    evaluator: Evaluator,
    pub t: f64,
    pub tick: u64,
    verdict: Option<VerdictOut>,
    contacts: Vec<Contact>,
    touching: HashSet<(u32, u32)>,
    unsupported: BTreeSet<String>,
    warnings: Vec<String>,
    driver: Option<StlDriver>,
    plan: Option<Plan>,
    next_plan_t: f64,
    stl: BTreeMap<String, f64>,
    velocity_limit: Option<f64>,
    ego_stops: Vec<(f64, u32)>,
    /// Lanelet2 traffic light regulatory element -> mini-carla lights.
    light_ids: BTreeMap<i64, Vec<u32>>,
    base_next_id: u32,
}

fn carla_tf(p: P2, yaw: f64, z: f64) -> Transform {
    Transform::at(
        Vec3::new(p[0] as f32, -p[1] as f32, z as f32),
        (-yaw.to_degrees()) as f32,
    )
}

/// Puts the world back as the map left it: no actors of ours (those from
/// `base_next_id` on), the lights' cycles restarted, time at zero. Actor ids
/// go on counting up; nothing the preview reports depends on them.
pub fn clean_world(world: &mut World, base_next_id: u32, dt: f64) {
    let ours: Vec<u32> = world
        .actors
        .keys()
        .copied()
        .filter(|id| *id >= base_next_id)
        .collect();
    for id in ours {
        world.destroy(id);
        world.actors.remove(&id);
    }
    world.frame = 0;
    world.elapsed = 0.0;
    world.contacts.clear();
    world.all_frozen = false;
    world.settings.synchronous_mode = true;
    world.settings.fixed_delta_seconds = Some(dt);
    for a in world.actors.values_mut() {
        if let Kind::TrafficLight(t) = &mut a.kind {
            t.frozen = false;
            t.elapsed = 0.0;
        }
    }
    for g in 0..world.groups.len() {
        world.reset_group(g);
    }
    world.take_outbox();
}

fn light_state_name(s: u8) -> &'static str {
    match s {
        TL_RED => "Red",
        TL_YELLOW => "Yellow",
        TL_GREEN => "Green",
        3 => "Off",
        _ => "Unknown",
    }
}

fn light_state(world: &World, id: u32) -> Option<u8> {
    match &world.actors.get(&id)?.kind {
        Kind::TrafficLight(t) => Some(t.state),
        _ => None,
    }
}

impl Sim {
    pub fn new(world: &mut World, base_next_id: u32, input: PreviewInput) -> Result<Sim, String> {
        let dt = input.dt.unwrap_or(0.05);
        if !(dt > 0.0 && dt <= 0.5) {
            return Err(format!("dt must be in (0, 0.5] s, got {dt}"));
        }
        let seed = input.seed.unwrap_or(0);
        let doc = Document::parse(&input.document)?;
        let mut map = LaneMap::new(&input.lanelets)?;
        attach_stops(world, &mut map);
        let mut light_ids: BTreeMap<i64, Vec<u32>> = BTreeMap::new();
        for l in map.lanelets.values() {
            for reg in &l.traffic_light_ids {
                let e = light_ids.entry(*reg).or_default();
                for st in &l.stops {
                    if !e.contains(&st.light) {
                        e.push(st.light);
                    }
                }
            }
        }
        let mut sim = Sim {
            dt,
            seed,
            map,
            entities: vec![],
            ego: None,
            actions: vec![],
            pass: vec![],
            fail: vec![],
            evaluator: Evaluator::default(),
            t: 0.0,
            tick: 0,
            verdict: None,
            contacts: vec![],
            touching: HashSet::new(),
            unsupported: BTreeSet::new(),
            warnings: doc.warnings.clone(),
            driver: None,
            plan: None,
            next_plan_t: 0.0,
            stl: BTreeMap::new(),
            velocity_limit: None,
            ego_stops: vec![],
            light_ids,
            base_next_id,
            doc,
        };
        sim.start(world);
        Ok(sim)
    }

    /// Back to t = 0 with the same input.
    pub fn reset(&mut self, world: &mut World) {
        self.start(world);
    }

    fn start(&mut self, world: &mut World) {
        clean_world(world, self.base_next_id, self.dt);
        self.t = 0.0;
        self.tick = 0;
        self.verdict = None;
        self.contacts.clear();
        self.touching.clear();
        self.unsupported.clear();
        self.warnings = self.doc.warnings.clone();
        self.plan = None;
        self.next_plan_t = 0.0;
        self.stl.clear();
        self.velocity_limit = None;
        self.ego_stops.clear();

        // Conditions.
        let mut c = Compiler {
            map: &self.map,
            count: 0,
            unsupported: BTreeSet::new(),
            warnings: vec![],
        };
        self.pass = self.doc.pass.iter().map(|n| c.compile(n)).collect();
        self.fail = self.doc.fail.iter().map(|n| c.compile(n)).collect();
        self.actions = self
            .doc
            .actions
            .iter()
            .map(|a| ActionRt {
                trigger: a.trigger.as_ref().map(|n| c.compile(n)),
                phase: ActionPhase::Standby,
                done: false,
                def: a.clone(),
            })
            .collect();
        self.evaluator = Evaluator::new(c.count);
        self.unsupported.extend(c.unsupported);
        self.warnings.extend(c.warnings);

        // Entities.
        self.entities = self
            .doc
            .entities
            .iter()
            .filter(|e| e.enabled)
            .map(|e| Entity {
                is_ego: e.kind == "ego",
                is_walker: e.kind == "pedestrian",
                actor: None,
                path: None,
                path_s: 0.0,
                lateral: None,
                lateral_action: None,
                target_speed: e.initial_speed_mps,
                cmd_speed: e.initial_speed_mps,
                rate: None,
                walk_dir: [1.0, 0.0],
                prev_vel: None,
                view: EntityView {
                    id: e.id.clone(),
                    kind: e.kind.clone(),
                    present: false,
                    origin: [0.0, 0.0],
                    centre: [0.0, 0.0],
                    yaw: 0.0,
                    vel: [0.0, 0.0],
                    acc: [0.0, 0.0],
                    half_length: 0.0,
                    half_width: 0.0,
                    mass: 0.0,
                },
                def: e.clone(),
            })
            .collect();
        self.ego = self.entities.iter().position(|e| e.is_ego);
        if self.ego.is_none() {
            self.warnings.push("the document has no ego".into());
        }
        // The ego first, so that the others see it when they spawn.
        let mut order: Vec<usize> = (0..self.entities.len()).collect();
        order.sort_by_key(|i| !self.entities[*i].is_ego);
        for i in order {
            let e = &self.entities[i].def;
            if e.spawn.hidden && !self.entities[i].is_ego {
                continue;
            }
            let (lanelet, s, t, h, v) = (
                e.spawn.lanelet_id,
                e.spawn.s,
                e.spawn.t,
                e.spawn.heading,
                e.initial_speed_mps,
            );
            if let Err(err) = self.spawn_entity(world, i, lanelet, s, t, h, v) {
                let id = self.entities[i].def.id.clone();
                self.warnings.push(format!("{id}: {err}"));
            }
        }
        for a in self.actions.iter_mut() {
            let supported = SUPPORTED_ACTIONS.contains(&a.def.kind.as_str());
            if !supported {
                self.unsupported.insert(a.def.kind.clone());
                a.phase = ActionPhase::Skipped;
            } else if !a.def.enabled {
                a.phase = ActionPhase::Skipped;
            }
            if a.def.has_advance_conditions {
                self.warnings.push(format!(
                    "{}: advance_conditions are not simulated",
                    a.def.id
                ));
            }
            if a.def.kind == "spawn" && a.def.actor.is_none() {
                self.unsupported.insert("spawn:prop".into());
                a.phase = ActionPhase::Skipped;
            }
            if a.def.kind == "spawn" && a.def.params.get("route_pose").is_some() {
                self.unsupported.insert("spawn:route_pose".into());
                a.phase = ActionPhase::Skipped;
            }
            if a.def.kind == "despawn" && a.def.actor.is_none() {
                self.unsupported.insert("despawn:prop".into());
                a.phase = ActionPhase::Skipped;
            }
        }
        for i in 0..self.entities.len() {
            self.measure(world, i);
        }
    }

    fn blueprint(&mut self, world: &World, i: usize) -> String {
        let e = &self.entities[i].def;
        let exists = |id: &str| world.blueprints.iter().any(|b| b.id == id);
        if e.kind == "pedestrian" {
            if let Some(v) = e
                .vehicle_type
                .as_deref()
                .filter(|v| v.starts_with("walker.") && exists(v))
            {
                return v.to_string();
            }
            return world
                .blueprints
                .iter()
                .map(|b| b.id.clone())
                .find(|b| b.starts_with("walker.pedestrian."))
                .unwrap_or_default();
        }
        let default = match e.kind.as_str() {
            "motorcycle" => "vehicle.yamaha.yzf",
            "bicycle" => "vehicle.diamondback.century",
            _ => "vehicle.mini.cooper",
        };
        match e.vehicle_type.as_deref() {
            Some(v) if v.starts_with("vehicle.") && exists(v) => v.to_string(),
            Some("auto") | None => default.to_string(),
            Some(v) => {
                let id = e.id.clone();
                self.warnings.push(format!(
                    "{id}: vehicle_type {v} is not in mini-carla; {default} stands in"
                ));
                default.to_string()
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn spawn_entity(
        &mut self,
        world: &mut World,
        i: usize,
        lanelet: i64,
        s: f64,
        t: f64,
        heading: f64,
        speed: f64,
    ) -> Result<(), String> {
        if self.entities[i].actor.is_some() {
            return Err("already spawned".into());
        }
        let l = self
            .map
            .get(lanelet)
            .ok_or(format!("lanelet {lanelet} is not in the map"))?;
        let s = s.clamp(0.0, l.length());
        let (p, h) = self.map.pose(lanelet, s, t).unwrap();
        let yaw = wrap_angle(h + heading);
        let bp = self.blueprint(world, i);
        let walker = self.entities[i].is_walker;
        let z =
            world.ground_z(p[0] as f32, -p[1] as f32, 0.0) as f64 + if walker { 1.0 } else { 0.1 };
        let id = world
            .spawn(ActorDescription::named(&bp), carla_tf(p, yaw, z), 0)
            .map_err(|e| format!("spawn failed: {e}"))?;
        let size = self.entities[i].def.size;
        let a = world.actor_mut(id)?;
        if let Some((len, wid)) = size {
            a.bbox.extent.x = (len / 2.0) as f32;
            a.bbox.extent.y = (wid / 2.0) as f32;
        }
        let fwd = a.tf.rotation.forward();
        a.vel = fwd.scale(speed as f32);
        match &mut a.kind {
            Kind::Vehicle(v) => v.set_speed(speed as f32),
            Kind::Walker(w) => {
                w.control = WalkerControl {
                    direction: Vec3::new(fwd.x, fwd.y, 0.0),
                    speed: speed as f32,
                    jump: false,
                }
            }
            _ => {}
        }
        let e = &mut self.entities[i];
        e.actor = Some(id);
        e.target_speed = speed;
        e.cmd_speed = speed;
        e.walk_dir = [yaw.cos(), yaw.sin()];
        e.prev_vel = None;
        e.lateral = None;
        if e.is_walker {
            return Ok(());
        }
        if e.is_ego {
            let goal = e.def.goal;
            let path = match goal {
                Some((g, gs)) => match self.map.route(lanelet, g) {
                    Some(r) if !(r.len() == 1 && gs < s) => {
                        LanePath::along(&self.map, &r, s, Some(gs))
                    }
                    _ => {
                        self.warnings.push(format!(
                            "no route from lanelet {lanelet} to the goal on lanelet {g}"
                        ));
                        LanePath::following(&self.map, lanelet, s, 500.0)
                    }
                },
                None => LanePath::following(&self.map, lanelet, s, 500.0),
            };
            self.ego_stops = path.stops(&self.map);
            let e = &mut self.entities[i];
            e.path = Some(path);
            e.path_s = 0.0;
            let a = &world.actors[&id];
            let mut config = StlConfig::default();
            config.optimizer.seed = self.seed;
            if let Kind::Vehicle(v) = &a.kind {
                config.limits.ego_length_m = 2.0 * a.bbox.extent.x as f64;
                config.limits.ego_width_m = 2.0 * a.bbox.extent.y as f64;
                config.limits.ego_rear_axle_to_centre_m = (v.rear_axle + a.bbox.location.x) as f64;
            }
            self.driver = Some(StlDriver::new(config));
        } else {
            e.path = Some(LanePath::following(&self.map, lanelet, s, 300.0));
            e.path_s = 0.0;
        }
        Ok(())
    }

    fn measure(&mut self, world: &World, i: usize) {
        let dt = self.dt;
        let e = &mut self.entities[i];
        let Some(a) = e.actor.and_then(|id| world.actors.get(&id)) else {
            e.view.present = false;
            e.view.vel = [0.0, 0.0];
            e.view.acc = [0.0, 0.0];
            e.actor = None;
            return;
        };
        let yaw = -(a.tf.rotation.yaw as f64).to_radians();
        let origin = [a.tf.location.x as f64, -(a.tf.location.y as f64)];
        let (bx, by) = (a.bbox.location.x as f64, -(a.bbox.location.y as f64));
        let vel = [a.vel.x as f64, -(a.vel.y as f64)];
        let v = &mut e.view;
        v.present = true;
        v.origin = origin;
        v.centre = [
            origin[0] + bx * yaw.cos() - by * yaw.sin(),
            origin[1] + bx * yaw.sin() + by * yaw.cos(),
        ];
        v.yaw = yaw;
        v.acc = match e.prev_vel {
            Some(p) => [(vel[0] - p[0]) / dt, (vel[1] - p[1]) / dt],
            None => [0.0, 0.0],
        };
        v.vel = vel;
        e.prev_vel = Some(vel);
        v.half_length = a.bbox.extent.x as f64;
        v.half_width = a.bbox.extent.y as f64;
        v.mass = match &a.kind {
            Kind::Vehicle(m) => m.mass as f64,
            _ => 80.0,
        };
    }

    fn phases(&self) -> BTreeMap<String, ActionPhase> {
        self.actions
            .iter()
            .map(|a| (a.def.id.clone(), a.phase))
            .collect()
    }

    /// Checks a trigger (None: always).
    fn check_trigger(&mut self, k: usize) -> bool {
        let views: Vec<EntityView> = self.entities.iter().map(|e| e.view.clone()).collect();
        let phases = self.phases();
        let paths: Vec<Option<&LanePath>> = self.entities.iter().map(|e| e.path.as_ref()).collect();
        let ctx = Ctx {
            t: self.t,
            entities: &views,
            paths: &paths,
            ego: self.ego,
            map: &self.map,
            actions: &phases,
            contacts: &self.contacts,
        };
        match &self.actions[k].trigger {
            Some(n) => self.evaluator.check(n, &ctx).is_some(),
            None => true,
        }
    }

    fn entity_of(&self, name: Option<&str>) -> Option<usize> {
        let name = name?;
        self.entities
            .iter()
            .position(|e| e.def.id == name)
            .or_else(|| {
                matches!(name.to_lowercase().as_str(), "ego" | "hero")
                    .then_some(self.ego)
                    .flatten()
            })
    }

    /// Whether an action's run is over (its `until`): a lane change once
    /// settled, a brake once stopped; the others at once.
    fn finished(&self, k: usize) -> bool {
        let a = &self.actions[k];
        let actor = self.entity_of(a.def.actor.as_deref());
        match a.def.kind.as_str() {
            "lane_change" => actor.is_none_or(|i| self.entities[i].lateral_action != Some(k)),
            "adversarial_brake" => actor.is_none_or(|i| {
                let e = &self.entities[i];
                !e.view.present
                    || (e.view.vel[0].hypot(e.view.vel[1]) < 0.1 && e.target_speed == 0.0)
            }),
            "set_relative_speed" => !a.def.params.bool("continuous", false),
            _ => true,
        }
    }

    fn reissues(&self, k: usize) -> bool {
        let a = &self.actions[k];
        a.def.kind == "set_relative_speed" && a.def.params.bool("continuous", false)
    }

    /// `BaseAction.tick`.
    fn tick_action(&mut self, world: &mut World, k: usize) {
        if self.actions[k].phase == ActionPhase::Skipped {
            return;
        }
        let once = self.actions[k].def.once;
        let mut just_started = false;
        if self.actions[k].phase == ActionPhase::StartTransition {
            self.actions[k].phase = ActionPhase::Running;
            just_started = true;
        }
        if self.actions[k].phase == ActionPhase::Running {
            let reissues = self.reissues(k);
            if reissues {
                self.execute(world, k);
            }
            let has_until = matches!(
                self.actions[k].def.kind.as_str(),
                "lane_change" | "adversarial_brake"
            );
            if !self.finished(k) {
                if !once {
                    self.check_trigger(k);
                }
                return;
            }
            self.actions[k].phase = ActionPhase::EndTransition;
            if !just_started || has_until || reissues {
                if !once {
                    self.check_trigger(k);
                }
                return;
            }
        }
        if self.actions[k].phase == ActionPhase::EndTransition {
            self.actions[k].phase = if once {
                ActionPhase::Complete
            } else {
                ActionPhase::Standby
            };
        }
        if self.actions[k].phase != ActionPhase::Standby {
            return;
        }
        if !self.check_trigger(k) {
            return;
        }
        self.execute(world, k);
        self.actions[k].done = true;
        self.actions[k].phase = ActionPhase::StartTransition;
    }

    fn execute(&mut self, world: &mut World, k: usize) {
        let def = self.actions[k].def.clone();
        let p = &def.params;
        let actor = self.entity_of(def.actor.as_deref());
        let warn = |s: &mut Sim, msg: String| {
            let m = format!("{}: {msg}", def.id);
            if !s.warnings.contains(&m) {
                s.warnings.push(m);
            }
        };
        if def.kind != "traffic_signal" && def.kind != "spawn" {
            match actor {
                Some(i) if self.entities[i].view.present => {}
                _ => return warn(self, format!("actor {:?} is not in the scene", def.actor)),
            }
        }
        match def.kind.as_str() {
            "set_speed" | "follow_speed" => {
                let i = actor.unwrap();
                let (target, rate) = if def.kind == "set_speed" {
                    (
                        p.num("target_speed_kmh", 30.0) / 3.6,
                        p.opt_num("rate_kmh_s").map(|r| r / 3.6),
                    )
                } else {
                    (p.num("target_speed_ms", 0.0), Some(p.num("rate_mps2", 4.0)))
                };
                self.set_speed(i, target, rate);
            }
            "set_relative_speed" => {
                let i = actor.unwrap();
                let Some(r) = self.entity_of(p.opt_str("relative_to").as_deref()) else {
                    return warn(self, "relative_to names no entity".into());
                };
                let (factor, delta) = (p.num("factor", 1.0), p.num("delta_kmh", 0.0) / 3.6);
                let rv = &self.entities[r].view.vel;
                let target = (rv[0].hypot(rv[1]) * factor + delta).max(0.0);
                self.set_speed(i, target, p.opt_num("rate_kmh_s").map(|x| x / 3.6));
            }
            "adversarial_brake" => {
                let i = actor.unwrap();
                self.set_speed(i, 0.0, Some(ADVERSARIAL_DECEL));
            }
            "lane_change" => {
                let i = actor.unwrap();
                if self.entities[i].is_ego || self.entities[i].is_walker {
                    return warn(
                        self,
                        "a lane change is only simulated for an NPC vehicle".into(),
                    );
                }
                let e = &self.entities[i];
                let Some((lid, _)) = e.path.as_ref().and_then(|pa| pa.lanelet_at(e.path_s)) else {
                    return;
                };
                let l = self.map.get(lid).unwrap();
                let side = if p.str("direction", "left") == "right" {
                    l.right
                } else {
                    l.left
                };
                let Some(n) = side else {
                    return warn(self, format!("lanelet {lid} has no lane on that side"));
                };
                let nl = self.map.get(n).unwrap();
                let at = nl.center.project(e.view.origin);
                let path = LanePath::following(&self.map, n, at.s, 300.0);
                let pr = path.line.project(e.view.origin);
                let speed = e.view.vel[0].hypot(e.view.vel[1]);
                let mut length = p.num("lane_change_length_m", 0.0);
                if length <= 0.0 {
                    length = (3.0 * speed).max(15.0);
                }
                let e = &mut self.entities[i];
                e.lateral = Some(Lateral {
                    d0: pr.t,
                    start: pr.s + p.num("start_after_m", 0.0),
                    length,
                });
                e.lateral_action = Some(k);
                e.path = Some(path);
                e.path_s = pr.s;
            }
            "spawn" => {
                let Some(i) = actor else {
                    return warn(self, format!("actor {:?} names no entity", def.actor));
                };
                let sp = self.entities[i].def.spawn.clone();
                let lanelet = match p.num("lanelet_id", 0.0) as i64 {
                    0 => sp.lanelet_id,
                    x => x,
                };
                let (s, t, h) = if p.num("lanelet_id", 0.0) as i64 == 0 && p.get("s").is_none() {
                    (sp.s, sp.t, sp.heading)
                } else {
                    (p.num("s", 0.0), p.num("t", 0.0), p.num("heading", 0.0))
                };
                if let Err(e) =
                    self.spawn_entity(world, i, lanelet, s, t, h, p.num("speed_ms", 0.0))
                {
                    warn(self, e);
                }
                self.measure(world, i);
            }
            "despawn" => {
                let i = actor.unwrap();
                if let Some(id) = self.entities[i].actor.take() {
                    world.destroy(id);
                }
                self.entities[i].path = None;
                self.measure(world, i);
            }
            "walk_straight" => {
                let i = actor.unwrap();
                if !self.entities[i].is_walker {
                    return warn(self, "walk_straight needs a pedestrian".into());
                }
                if p.get("turn_back_ttc_s").is_some() || p.get("turn_back_distance_m").is_some() {
                    warn(self, "turning back is not simulated".into());
                }
                let e = &mut self.entities[i];
                e.walk_dir = e.view.forward();
                e.target_speed = p.num("speed_ms", 1.4).max(0.0);
                e.cmd_speed = e.target_speed;
            }
            "traffic_signal" => {
                let state = match p.str("state", "Green").as_str() {
                    "Red" => TL_RED,
                    "Yellow" => TL_YELLOW,
                    "Green" => TL_GREEN,
                    "Off" => 3,
                    _ => 4,
                };
                let lights: Vec<u32> = match p.str("target", "all").as_str() {
                    "ids" => {
                        let mut v = vec![];
                        for reg in p.ints("lanelet2_traffic_light_ids") {
                            match self.light_ids.get(&reg) {
                                Some(ls) => v.extend(ls),
                                None => warn(
                                    self,
                                    format!("traffic light {reg} is not on any lanelet sent"),
                                ),
                            }
                        }
                        v
                    }
                    "route" => {
                        warn(
                            self,
                            "target 'route' sets every light on the ego's route".into(),
                        );
                        self.ego_stops.iter().map(|s| s.1).collect()
                    }
                    _ => world
                        .actors
                        .values()
                        .filter(|a| matches!(a.kind, Kind::TrafficLight(_)))
                        .map(|a| a.id)
                        .collect(),
                };
                let freeze = p.bool("freeze", true);
                for id in lights {
                    let _ = world.set_light_state(id, state);
                    if let Ok(l) = world.light_mut(id) {
                        l.frozen = freeze;
                    }
                }
            }
            _ => {}
        }
    }

    fn set_speed(&mut self, i: usize, target: f64, rate: Option<f64>) {
        if self.entities[i].is_ego {
            self.velocity_limit = Some(target.max(0.0));
            return;
        }
        let e = &mut self.entities[i];
        let current = e.view.vel[0].hypot(e.view.vel[1]);
        e.target_speed = target.max(0.0);
        e.rate = rate.filter(|r| *r > 0.0);
        e.cmd_speed = if e.rate.is_some() {
            current
        } else {
            e.target_speed
        };
    }

    fn rear_axle(world: &World, id: u32, view: &EntityView) -> (P2, f64, f64) {
        match world.actors.get(&id).map(|a| &a.kind) {
            Some(Kind::Vehicle(v)) => {
                let f = view.forward();
                let r = v.rear_axle as f64;
                (
                    [view.origin[0] - f[0] * r, view.origin[1] - f[1] * r],
                    v.wheelbase as f64,
                    r,
                )
            }
            _ => (view.origin, 2.5, 0.0),
        }
    }

    /// Pure pursuit: the steering angle (positive left) towards `target`.
    fn pursue(rear: P2, yaw: f64, wheelbase: f64, target: P2) -> f64 {
        let d = [target[0] - rear[0], target[1] - rear[1]];
        let ld = d[0].hypot(d[1]).max(0.5);
        let alpha = wrap_angle(d[1].atan2(d[0]) - yaw);
        (2.0 * wheelbase * alpha.sin() / ld).atan()
    }

    fn control_npc(&mut self, world: &mut World, i: usize) {
        let Some(id) = self.entities[i].actor else {
            return;
        };
        let dt = self.dt;
        // Speed: the target, reached at the rate given.
        {
            let e = &mut self.entities[i];
            e.cmd_speed = match e.rate {
                Some(rate) => {
                    let step = rate * dt;
                    e.cmd_speed + (e.target_speed - e.cmd_speed).clamp(-step, step)
                }
                None => e.target_speed,
            };
        }
        if self.entities[i].is_walker {
            let e = &self.entities[i];
            let (dir, speed) = (e.walk_dir, e.cmd_speed);
            if let Ok(w) = world.walker_mut(id) {
                w.control = WalkerControl {
                    direction: Vec3::new(dir[0] as f32, -dir[1] as f32, 0.0),
                    speed: speed as f32,
                    jump: false,
                };
            }
            return;
        }
        let view = self.entities[i].view.clone();
        let (rear, wheelbase, rear_to_origin) = Self::rear_axle(world, id, &view);
        // Keep a path ahead.
        {
            let e = &mut self.entities[i];
            let Some(path) = e.path.as_ref() else { return };
            let pr = path
                .line
                .project_within(view.origin, e.path_s - 5.0, e.path_s + 30.0);
            e.path_s = pr.s;
            if path.length() - pr.s < 150.0 && e.lateral.is_none() {
                if let Some((lid, ls)) = path.lanelet_at(pr.s) {
                    let np = LanePath::following(&self.map, lid, ls, 300.0);
                    e.path_s = np.line.project(view.origin).s;
                    e.path = Some(np);
                }
            }
        }
        let e = &self.entities[i];
        let path = e.path.as_ref().unwrap();
        let s_origin = e.path_s;
        let s_rear = s_origin - rear_to_origin;
        let speed = view.vel[0].hypot(view.vel[1]);
        let ld = (0.8 * speed).max(4.0);
        let s_target = s_rear + ld;
        let d = e.lateral.map_or(0.0, |l| l.offset(s_target));
        let target = path.line.frenet(s_target, d);
        let steer = Self::pursue(rear, view.yaw, wheelbase, target);
        // What is ahead: road users on the path, red lights, the path's end.
        let front = s_origin + view.half_length;
        let mut allowed = e.cmd_speed;
        // The speed to command to be at `lead`'s speed `NPC_STANDSTILL_GAP`
        // short of `gap`: the comfortable braking curve, and once above it the
        // speed that makes mini-carla's speed loop (acceleration = gain x
        // speed error) brake as hard as the remaining room needs.
        let stop_at = |gap: f64, lead: f64| {
            let room = gap - NPC_STANDSTILL_GAP;
            if room <= 0.0 {
                return 0.0;
            }
            let curve = (lead * lead + 2.0 * NPC_COMFORT_DECEL * room).sqrt();
            if speed <= curve {
                return curve;
            }
            let needed = (speed * speed - lead * lead) / (2.0 * room);
            (speed - needed / ACKERMANN_SPEED_GAIN).clamp(0.0, curve)
        };
        for (j, o) in self.entities.iter().enumerate() {
            if j == i || !o.view.present {
                continue;
            }
            let pr = path
                .line
                .project_within(o.view.centre, s_origin - 5.0, s_origin + 60.0);
            let lane_t = e.lateral.map_or(0.0, |l| l.offset(pr.s));
            if pr.beyond > 0.0 || (pr.t - lane_t).abs() > o.view.half_width + 1.3 {
                continue;
            }
            let gap = pr.s - o.view.half_length - front;
            if pr.s <= s_origin || gap > 60.0 {
                continue;
            }
            let lead_speed = (o.view.vel[0] * pr_heading(path, pr.s).0
                + o.view.vel[1] * pr_heading(path, pr.s).1)
                .max(0.0);
            allowed = allowed.min(stop_at(gap, lead_speed));
        }
        for (st, light) in path.stops(&self.map) {
            let gap = st - front;
            if !(-2.5..=80.0).contains(&gap) {
                continue;
            }
            match light_state(world, light) {
                Some(TL_RED) => allowed = allowed.min(stop_at(gap + NPC_STANDSTILL_GAP - 1.0, 0.0)),
                Some(TL_YELLOW) if gap > speed * speed / (2.0 * NPC_COMFORT_DECEL) => {
                    allowed = allowed.min(stop_at(gap + NPC_STANDSTILL_GAP - 1.0, 0.0))
                }
                _ => {}
            }
        }
        let end_gap = path.length() - front;
        allowed = allowed.min(stop_at(end_gap + NPC_STANDSTILL_GAP - 1.0, 0.0));
        // A lateral move that has ended.
        let settled = e.lateral.is_some_and(|l| {
            s_origin > l.start + l.length && (path.line.project(view.origin).t).abs() < 0.3
        });
        if let Ok(v) = world.vehicle_mut(id) {
            v.ackermann = Some(AckermannControl {
                steer: steer as f32,
                steer_speed: 0.0,
                speed: allowed as f32,
                acceleration: NPC_MAX_ACCEL,
                jerk: 0.0,
            });
        }
        if settled {
            let e = &mut self.entities[i];
            e.lateral = None;
            e.lateral_action = None;
        }
    }

    fn plan_ego(&mut self, world: &World, i: usize) {
        let Some(id) = self.entities[i].actor else {
            return;
        };
        let view = self.entities[i].view.clone();
        let (rear, _, _) = Self::rear_axle(world, id, &view);
        let Some(path) = self.entities[i].path.as_ref() else {
            return;
        };
        let hint = self.entities[i].path_s;
        let pr = path.line.project_within(rear, hint - 10.0, hint + 40.0);
        let s_rear = pr.s;
        let route = path.line.slice(
            (s_rear - 10.0).max(0.0),
            (s_rear + PUBLISHED_ROUTE_M).min(path.length()),
        );
        let speed = view.vel[0] * view.yaw.cos() + view.vel[1] * view.yaw.sin();
        let accel = view.acc[0] * view.yaw.cos() + view.acc[1] * view.yaw.sin();
        let driver = self.driver.as_ref().unwrap();
        let front = driver.config.limits.ego_length_m / 2.0
            + driver.config.limits.ego_rear_axle_to_centre_m;
        let mut light = None;
        for (st, l) in &self.ego_stops {
            let d = st - s_rear;
            if d - front < -0.5 || d > 120.0 {
                continue;
            }
            let state = light_state(world, *l);
            let stoppable = d - front > speed * speed / (2.0 * NPC_COMFORT_DECEL);
            if state == Some(TL_RED) || (state == Some(TL_YELLOW) && stoppable) {
                light = Some((d, path.line.pose_at(*st).0));
                break;
            }
        }
        let actors: Vec<WorldActor> = self
            .entities
            .iter()
            .enumerate()
            .filter(|(j, o)| *j != i && o.view.present)
            .map(|(_, o)| WorldActor {
                centre: o.view.centre,
                velocity: o.view.vel,
                yaw: o.view.yaw,
                length: 2.0 * o.view.half_length,
                width: 2.0 * o.view.half_width,
            })
            .collect();
        let speed_limit = path
            .lanelet_at(s_rear)
            .and_then(|(l, _)| self.map.get(l)?.speed_limit_mps)
            .unwrap_or(0.0);
        let input = DriveInput {
            time_s: self.t,
            position: rear,
            yaw: view.yaw,
            speed_mps: speed,
            accel_mps2: accel,
            route,
            light,
            actors,
            speed_limit_mps: speed_limit,
            velocity_limit_mps: self.velocity_limit,
        };
        self.entities[i].path_s = s_rear;
        let out = self.driver.as_mut().unwrap().drive(&input);
        self.stl = out
            .per_rule
            .iter()
            .map(|(k, v)| (k.to_string(), *v))
            .collect();
        if out.emergency {
            self.stl.insert("emergency".into(), 1.0);
        }
        let mut pts = vec![rear];
        pts.extend(out.positions.iter().copied());
        self.plan = Some(Plan {
            t: self.t,
            line: Polyline::new(pts),
            speed0: speed.max(0.0),
            speeds: out.speeds,
        });
    }

    fn control_ego(&mut self, world: &mut World, i: usize) {
        let Some(id) = self.entities[i].actor else {
            return;
        };
        if self.t + 1e-9 >= self.next_plan_t {
            self.plan_ego(world, i);
            self.next_plan_t += PLAN_PERIOD_S;
        }
        let Some(plan) = &self.plan else { return };
        let view = &self.entities[i].view;
        let (rear, wheelbase, _) = Self::rear_axle(world, id, view);
        let speed = view.vel[0].hypot(view.vel[1]);
        let tau = self.t - plan.t + SPEED_LEAD_S;
        let k = tau / PLAN_PERIOD_S;
        let cmd = if k <= 1.0 {
            plan.speed0 + (plan.speeds.first().copied().unwrap_or(0.0) - plan.speed0) * k.max(0.0)
        } else {
            let j = (k - 1.0).floor() as usize;
            let u = k - 1.0 - j as f64;
            match (plan.speeds.get(j), plan.speeds.get(j + 1)) {
                (Some(a), Some(b)) => a + (b - a) * u,
                (Some(a), None) => *a,
                _ => plan.speeds.last().copied().unwrap_or(0.0),
            }
        };
        let pr = plan.line.project(rear);
        let ld = (0.9 * speed).max(3.0);
        // Past a short plan's end (slow, stopping) the line runs on straight.
        let target = plan.line.pose_at(pr.s + ld).0;
        let steer = if plan.line.length() < 0.5 {
            0.0
        } else {
            Self::pursue(rear, view.yaw, wheelbase, target)
        };
        if let Ok(v) = world.vehicle_mut(id) {
            v.ackermann = Some(AckermannControl {
                steer: steer as f32,
                steer_speed: 0.0,
                speed: cmd.max(0.0) as f32,
                acceleration: 4.0,
                jerk: 0.0,
            });
        }
    }

    fn record_contacts(&mut self, world: &World, before: &[EntityView]) {
        let index = |id: u32| self.entities.iter().position(|e| e.actor == Some(id));
        let now: HashSet<(u32, u32)> = world.contacts.iter().copied().collect();
        let mut new: Vec<(u32, u32)> = now.difference(&self.touching).copied().collect();
        new.sort_unstable();
        for (a, b) in new {
            let (ia, ib) = (index(a), index(b));
            let vel = |i: Option<usize>| i.map_or([0.0, 0.0], |i| before[i].vel);
            let (va, vb) = (vel(ia), vel(ib));
            self.contacts.push(Contact {
                t: self.t,
                a: ia,
                b: ib,
                relative_speed: (va[0] - vb[0]).hypot(va[1] - vb[1]),
            });
        }
        self.touching = now;
    }

    fn judge(&mut self) {
        let views: Vec<EntityView> = self.entities.iter().map(|e| e.view.clone()).collect();
        let phases = self.phases();
        let paths: Vec<Option<&LanePath>> = self.entities.iter().map(|e| e.path.as_ref()).collect();
        let ctx = Ctx {
            t: self.t,
            entities: &views,
            paths: &paths,
            ego: self.ego,
            map: &self.map,
            actions: &phases,
            contacts: &self.contacts,
        };
        for n in &self.pass {
            if self.evaluator.check(n, &ctx).is_some() {
                self.verdict = Some(VerdictOut {
                    result: "pass".into(),
                    reason: n.id.clone(),
                    t: self.t,
                });
                return;
            }
        }
        for n in &self.fail {
            if self.evaluator.check(n, &ctx).is_some() {
                self.verdict = Some(VerdictOut {
                    result: "fail".into(),
                    reason: n.id.clone(),
                    t: self.t,
                });
                return;
            }
        }
        if self.t >= self.doc.timeout_s - 1e-9 {
            self.verdict = Some(VerdictOut {
                result: "fail".into(),
                reason: "timeout".into(),
                t: self.t,
            });
        }
    }

    /// One tick; nothing once there is a verdict.
    pub fn step(&mut self, world: &mut World) {
        if self.verdict.is_some() {
            return;
        }
        for k in 0..self.actions.len() {
            self.tick_action(world, k);
        }
        for i in 0..self.entities.len() {
            if self.entities[i].is_ego {
                self.control_ego(world, i);
            } else {
                self.control_npc(world, i);
            }
        }
        let before: Vec<EntityView> = self.entities.iter().map(|e| e.view.clone()).collect();
        world.tick();
        world.take_outbox();
        self.tick += 1;
        self.t = self.tick as f64 * self.dt;
        for i in 0..self.entities.len() {
            self.measure(world, i);
        }
        self.record_contacts(world, &before);
        self.judge();
    }

    pub fn frame(&self, world: &World) -> Frame {
        let mut actors = vec![];
        for e in &self.entities {
            let a = e.actor.and_then(|id| world.actors.get(&id));
            let (x, y, z, yaw) = a.map_or((0.0, 0.0, 0.0, 0.0), |a| {
                (
                    a.tf.location.x as f64,
                    a.tf.location.y as f64,
                    a.tf.location.z as f64,
                    a.tf.rotation.yaw as f64,
                )
            });
            let speed = e.view.vel[0].hypot(e.view.vel[1]);
            actors.push(ActorOut {
                id: e.def.id.clone(),
                kind: e.def.kind.clone(),
                x,
                y,
                z,
                yaw,
                speed: if e.view.present { speed } else { 0.0 },
                length: 2.0 * e.view.half_length,
                width: 2.0 * e.view.half_width,
                spawned: e.view.present,
            });
        }
        let lights = world
            .actors
            .values()
            .filter_map(|a| match &a.kind {
                Kind::TrafficLight(t) => Some(LightOut {
                    id: a.id,
                    x: a.tf.location.x as f64,
                    y: a.tf.location.y as f64,
                    state: light_state_name(t.state).into(),
                }),
                _ => None,
            })
            .collect();
        let mut conditions = BTreeMap::new();
        let mut roots: Vec<&CNode> = self.pass.iter().chain(&self.fail).collect();
        roots.extend(self.actions.iter().filter_map(|a| a.trigger.as_ref()));
        self.evaluator.report(&roots, &mut conditions);
        let ego_plan = self
            .plan
            .as_ref()
            .map(|p| p.line.pts.iter().map(|q| [q[0], -q[1]]).collect())
            .unwrap_or_default();
        Frame {
            t: self.t,
            tick: self.tick,
            actors,
            lights,
            actions: self
                .actions
                .iter()
                .map(|a| (a.def.id.clone(), a.phase.frame().to_string()))
                .collect(),
            action_states: self
                .actions
                .iter()
                .map(|a| (a.def.id.clone(), a.phase.osc_state().to_string()))
                .collect(),
            conditions,
            verdict: self.verdict.clone(),
            ego_plan,
            stl: self.stl.clone(),
            unsupported: self.unsupported.iter().cloned().collect(),
            warnings: self.warnings.clone(),
        }
    }

    pub fn has_verdict(&self) -> bool {
        self.verdict.is_some()
    }
}

fn pr_heading(path: &LanePath, s: f64) -> (f64, f64) {
    let (_, h) = path.line.pose_at(s);
    (h.cos(), h.sin())
}

/// Each lanelet's stop lines, from mini-carla's traffic light trigger
/// boxes: a box's lanelet is the road lanelet under its centre running its
/// way; the line is the box's far end (or the lanelet's own stop line, when
/// the editor sent one near it).
fn attach_stops(world: &World, map: &mut LaneMap) {
    let mut found: Vec<(i64, Stop)> = vec![];
    let boxes: Vec<(u32, Approach)> = world
        .actors
        .values()
        .filter_map(|a| match &a.kind {
            Kind::TrafficLight(t) => Some((a.id, world.map.signals.get(t.signal)?)),
            _ => None,
        })
        .flat_map(|(id, sig)| sig.approaches.iter().map(move |b| (id, *b)))
        .collect();
    for (light, b) in &boxes {
        let c = [b.centre.0, -b.centre.1];
        let h = -b.yaw.to_radians();
        let mut best: Option<(f64, i64, f64, f64)> = None;
        for l in map.lanelets.values().filter(|l| l.is_road()) {
            let Some((s, t)) = l.contains(c, 0.5) else {
                continue;
            };
            let (_, lh) = l.center.pose_at(s);
            let along = wrap_angle(h - lh).cos();
            if along.abs() < 0.7 {
                continue;
            }
            // A box whose centre is at a lanelet's very start belongs to the
            // lanelet before it (the box ends at the junction).
            let score = t.abs() + if s < b.half.0 - 0.1 { 100.0 } else { 0.0 };
            if best.is_none_or(|x| score < x.0) {
                best = Some((score, l.id, s, along));
            }
        }
        let Some((_, id, s, _)) = best else { continue };
        let l = map.get(id).unwrap();
        let mut stop_s = (s + b.half.0).min(l.length());
        if let Some(line) = l.stop_line {
            let mid = [
                (line[0][0] + line[1][0]) / 2.0,
                (line[0][1] + line[1][1]) / 2.0,
            ];
            let pr = l.center.project(mid);
            if (pr.s - stop_s).abs() < 10.0 {
                stop_s = pr.s;
            }
        }
        found.push((
            id,
            Stop {
                s: stop_s,
                light: *light,
            },
        ));
    }
    for (id, stop) in found {
        let l = map.lanelets.get_mut(&id).unwrap();
        if !l
            .stops
            .iter()
            .any(|x| x.light == stop.light && (x.s - stop.s).abs() < 1.0)
        {
            l.stops.push(stop);
        }
    }
    for l in map.lanelets.values_mut() {
        l.stops
            .sort_by(|a, b| a.s.total_cmp(&b.s).then(a.light.cmp(&b.light)));
    }
}
