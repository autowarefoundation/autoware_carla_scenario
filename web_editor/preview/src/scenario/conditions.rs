//! Conditions, as the framework evaluates them (`conditions/`): each check
//! answers pending (`None`), pass (`Some(true)`) or fail (`Some(false)`),
//! and a condition "holds" (has fired) when it answers anything but pending.
//! Leaves that compare a measure pass when the comparison holds; `collision`,
//! `timeout` and `entity_existence` fail.

use super::doc::Node;
use super::lanes::{LaneMap, LanePath, P2};
use super::sim::{ActionPhase, Contact, EntityView};
use std::collections::{BTreeMap, BTreeSet};

/// Condition types the preview evaluates.
pub const SUPPORTED: &[&str] = &[
    "all",
    "any",
    "not",
    "sticky",
    "persistent",
    "elapsed_time",
    "timeout",
    "collision",
    "entity_distance",
    "distance",
    "speed",
    "standstill",
    "acceleration",
    "relative_speed",
    "ttc",
    "time_headway",
    "entity_lane_position",
    "entity_lane_of",
    "entity_existence",
    "route_progress",
    "action_state",
    "always_true",
];

const EPS: f64 = 1e-6;
/// Below this a velocity has no direction (`STANDSTILL_SPEED_MPS`).
const STANDSTILL_SPEED_MPS: f64 = 0.1;

/// A node, compiled: an index for its state, what it needs precomputed.
#[derive(Clone, Debug)]
pub struct CNode {
    pub idx: usize,
    pub id: String,
    pub kind: String,
    pub node: Node,
    pub children: Vec<CNode>,
    pub supported: bool,
    /// `entity_lane_of`: the lanelets that count.
    lanes: Vec<i64>,
    /// `distance`: the place.
    point: Option<P2>,
}

#[derive(Clone, Debug, Default)]
struct NodeState {
    latched: bool,
    since: Option<f64>,
    last: Option<Option<bool>>,
}

/// Everything a condition reads.
pub struct Ctx<'a> {
    pub t: f64,
    pub entities: &'a [EntityView],
    pub paths: &'a [Option<&'a LanePath>],
    pub ego: Option<usize>,
    pub map: &'a LaneMap,
    pub actions: &'a BTreeMap<String, ActionPhase>,
    pub contacts: &'a [Contact],
}

impl Ctx<'_> {
    /// The entity a condition names: its id, or the ego by any of its names.
    pub fn entity(&self, name: Option<String>) -> Option<usize> {
        let name = name?;
        if let Some(i) = self.entities.iter().position(|e| e.id == name) {
            return Some(i);
        }
        matches!(name.to_lowercase().as_str(), "ego" | "hero")
            .then_some(self.ego)
            .flatten()
    }

    fn present(&self, name: Option<String>) -> Option<&EntityView> {
        self.entity(name)
            .map(|i| &self.entities[i])
            .filter(|e| e.present)
    }

    /// The path the entity's lane is read along: its own, else the lanes
    /// on from the lanelet under it.
    fn path_of(&self, i: usize) -> Option<LanePath> {
        if let Some(p) = self.paths.get(i).copied().flatten() {
            return Some(p.clone());
        }
        let e = &self.entities[i];
        let (id, s, _) = self.map.locate(e.origin, Some(e.yaw))?;
        Some(LanePath::following(self.map, id, s, 200.0))
    }
}

pub fn compare(rule: &str, v: f64, threshold: f64, tol: f64) -> bool {
    match rule {
        "less_than" => v < threshold,
        "less_than_or_equal" => v <= threshold,
        "greater_than" => v > threshold,
        "greater_than_or_equal" => v >= threshold,
        "equal_to" => (v - threshold).abs() <= tol,
        _ => false,
    }
}

fn dot(a: P2, b: P2) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

fn sub(a: P2, b: P2) -> P2 {
    [a[0] - b[0], a[1] - b[1]]
}

fn norm(a: P2) -> f64 {
    a[0].hypot(a[1])
}

/// Half the entity's box measured along `dir` (a unit vector).
fn half_extent_along(e: &EntityView, dir: P2) -> f64 {
    dot(dir, e.forward()).abs() * e.half_length + dot(dir, e.left()).abs() * e.half_width
}

/// The lanelets `entity_lane_of` accepts (Lanelet2 approximation of the
/// framework's OpenDRIVE lane): `same`, the position's lanelet and those
/// before and after it up to a junction; `left`/`right`, the lanelet beside
/// it and those after that one up to a junction; `any`, all of those.
fn lane_of(map: &LaneMap, id: i64, relation: &str) -> Vec<i64> {
    let run = |start: i64, back: bool| -> Vec<i64> {
        let mut out = vec![start];
        let mut at = start;
        while let Some(l) = map.get(at) {
            let next = if back { &l.predecessors } else { &l.successors };
            match next.as_slice() {
                [n] if map.get(*n).is_some_and(|x| !x.in_junction()) && !out.contains(n) => {
                    out.push(*n);
                    at = *n;
                }
                _ => break,
            }
        }
        out
    };
    let Some(l) = map.get(id) else { return vec![] };
    let same = || {
        let mut v = run(id, false);
        v.extend(run(id, true));
        v
    };
    let side = |n: Option<i64>| n.map(|n| run(n, false)).unwrap_or_default();
    let mut out: Vec<i64> = match relation {
        "same" => same(),
        "left" => side(l.left),
        "right" => side(l.right),
        _ => {
            let mut v = same();
            let mut frontier = v.clone();
            while let Some(x) = frontier.pop() {
                if let Some(lx) = map.get(x) {
                    for n in [lx.left, lx.right].into_iter().flatten() {
                        if !v.contains(&n) {
                            v.push(n);
                            frontier.push(n);
                        }
                    }
                }
            }
            v
        }
    };
    out.sort_unstable();
    out.dedup();
    out
}

pub struct Compiler<'a> {
    pub map: &'a LaneMap,
    pub count: usize,
    pub unsupported: BTreeSet<String>,
    pub warnings: Vec<String>,
}

impl Compiler<'_> {
    pub fn compile(&mut self, node: &Node) -> CNode {
        let idx = self.count;
        self.count += 1;
        let children = node.children.iter().map(|c| self.compile(c)).collect();
        let mut supported = SUPPORTED.contains(&node.kind.as_str());
        let p = &node.params;
        let mut lanes = vec![];
        let mut point = None;
        match node.kind.as_str() {
            "entity_lane_of" => {
                let id = p.num("lanelet_id", 0.0) as i64;
                lanes = lane_of(self.map, id, &p.str("lane", "same"));
            }
            "distance" => {
                if p.get("route_pose").is_some() {
                    supported = false;
                    self.unsupported.insert("distance:route_pose".into());
                } else {
                    let id = p.num("lanelet_id", 0.0) as i64;
                    point = self.map.pose(id, p.num("s", 0.0), 0.0).map(|x| x.0);
                    if point.is_none() {
                        self.warnings.push(format!(
                            "{}: lanelet {id} is not in the map; it never holds",
                            node.id
                        ));
                    }
                }
            }
            "route_progress" => {
                let anchor = p.str("anchor", "start");
                if anchor != "start" && anchor != "end" {
                    supported = false;
                    self.unsupported.insert(format!("route_progress:{anchor}"));
                }
            }
            _ => {}
        }
        if !SUPPORTED.contains(&node.kind.as_str()) {
            self.unsupported.insert(node.kind.clone());
        }
        CNode {
            idx,
            id: node.id.clone(),
            kind: node.kind.clone(),
            node: node.clone(),
            children,
            supported,
            lanes,
            point,
        }
    }
}

/// The state of every compiled node, and what it last answered.
#[derive(Clone, Debug, Default)]
pub struct Evaluator {
    states: Vec<NodeState>,
}

impl Evaluator {
    pub fn new(count: usize) -> Evaluator {
        Evaluator {
            states: vec![NodeState::default(); count],
        }
    }

    /// Whether each node held when last checked (never checked: false).
    pub fn report(&self, nodes: &[&CNode], out: &mut BTreeMap<String, bool>) {
        fn walk(n: &CNode, ev: &Evaluator, out: &mut BTreeMap<String, bool>) {
            let held = ev.states[n.idx].last.flatten().is_some();
            let e = out.entry(n.id.clone()).or_insert(false);
            *e = *e || held;
            for c in &n.children {
                walk(c, ev, out);
            }
        }
        for n in nodes {
            walk(n, self, out);
        }
    }

    pub fn check(&mut self, n: &CNode, ctx: &Ctx) -> Option<bool> {
        let r = self.eval(n, ctx);
        self.states[n.idx].last = Some(r);
        r
    }

    fn eval(&mut self, n: &CNode, ctx: &Ctx) -> Option<bool> {
        if !n.supported {
            return None;
        }
        let p = &n.node.params;
        let tol = p.num("tolerance", 1e-6);
        let rule = p.str("rule", "less_than");
        let pass_if = |b: bool| b.then_some(true);
        match n.kind.as_str() {
            "all" => {
                // Every child is checked, every tick (stateful ones must see it).
                let results: Vec<Option<bool>> =
                    n.children.iter().map(|c| self.check(c, ctx)).collect();
                if results.iter().any(Option::is_none) {
                    None
                } else if results.contains(&Some(false)) {
                    Some(false)
                } else {
                    Some(true)
                }
            }
            "any" => {
                let mut first = None;
                for c in &n.children {
                    let r = self.check(c, ctx);
                    if first.is_none() && r.is_some() {
                        first = r;
                    }
                }
                first
            }
            "not" => {
                let child = n.children.first()?;
                let r = self.check(child, ctx);
                if p.bool("holds_when_pending", false) {
                    match r {
                        None => Some(true),
                        Some(_) => None,
                    }
                } else {
                    r.map(|x| !x)
                }
            }
            "sticky" => {
                let child = n.children.first()?;
                let r = self.check(child, ctx);
                if self.states[n.idx].latched {
                    return Some(true);
                }
                if r == Some(true) {
                    self.states[n.idx].latched = true;
                }
                r
            }
            "persistent" => {
                let child = n.children.first()?;
                let r = self.check(child, ctx);
                let duration = p.num("duration", 1.0);
                if r == Some(true) {
                    let since = *self.states[n.idx].since.get_or_insert(ctx.t);
                    pass_if(ctx.t - since >= duration - 1e-9)
                } else {
                    self.states[n.idx].since = None;
                    None
                }
            }
            "elapsed_time" => pass_if(compare(
                &p.str("rule", "greater_than_or_equal"),
                ctx.t,
                p.num("duration_seconds", 5.0),
                tol,
            )),
            "always_true" => Some(true),
            "timeout" => (ctx.t >= p.num("timeout_seconds", 30.0) - 1e-9).then_some(false),
            "collision" => self.collision(n, ctx),
            "entity_existence" => match ctx.entity(p.opt_str("entity")) {
                Some(i) if ctx.entities[i].present => None,
                _ => Some(false),
            },
            "speed" => {
                let e = ctx.present(p.opt_str("entity"))?;
                let v = match p.str("direction", "MAGNITUDE").as_str() {
                    "LONGITUDINAL" => dot(e.vel, e.forward()),
                    "LATERAL" => dot(e.vel, e.left()),
                    _ => norm(e.vel),
                };
                pass_if(compare(
                    &p.str("rule", "greater_than"),
                    v,
                    p.num("value", 10.0),
                    tol,
                ))
            }
            "acceleration" => {
                let e = ctx.present(p.opt_str("entity"))?;
                let a = match p.str("direction", "LONGITUDINAL").as_str() {
                    "MAGNITUDE" => norm(e.acc),
                    "LATERAL" => dot(e.acc, e.left()),
                    _ => dot(e.acc, e.forward()),
                };
                pass_if(compare(&rule, a, p.num("value", -3.0), tol))
            }
            "standstill" => {
                let e = ctx.present(p.opt_str("entity"));
                let still = e.is_some_and(|e| norm(e.vel) < p.num("speed_threshold", 0.1));
                if still {
                    let since = *self.states[n.idx].since.get_or_insert(ctx.t);
                    pass_if(ctx.t - since >= p.num("duration", 1.0) - 1e-9)
                } else {
                    self.states[n.idx].since = None;
                    None
                }
            }
            "relative_speed" => {
                let e = ctx.present(p.opt_str("entity"))?;
                let r = ctx.present(p.opt_str("reference"))?;
                let d = sub(e.vel, r.vel);
                let v = match p.str("direction", "LONGITUDINAL").as_str() {
                    "MAGNITUDE" => norm(e.vel) - norm(r.vel),
                    "LATERAL" => dot(d, r.left()),
                    _ => dot(d, r.forward()),
                };
                pass_if(compare(&rule, v, p.num("value", -5.0), tol))
            }
            "entity_distance" => {
                let d = self.entity_distance(n, ctx)?;
                pass_if(compare(&rule, d, p.num("distance", 20.0), tol))
            }
            "distance" => {
                let e = ctx.present(p.opt_str("entity"))?;
                let d = norm(sub(n.point?, e.origin));
                pass_if(compare(&rule, d, p.num("distance", 20.0), tol))
            }
            "ttc" => {
                let ttc = self.ttc(n, ctx)?;
                pass_if(compare(&rule, ttc, p.num("seconds", 4.0), tol))
            }
            "time_headway" => {
                let h = self.headway(n, ctx)?;
                pass_if(compare(&rule, h, p.num("seconds", 2.0), tol))
            }
            "entity_lane_position" => {
                let e = ctx.present(p.opt_str("entity"))?;
                let l = ctx.map.get(p.num("lanelet_id", 0.0) as i64)?;
                let (s, t) = l.contains(e.origin, 0.0)?;
                let within = |v: f64, lo: Option<f64>, hi: Option<f64>| {
                    lo.is_none_or(|lo| v >= lo) && hi.is_none_or(|hi| v <= hi)
                };
                pass_if(
                    within(s, p.opt_num("s_min"), p.opt_num("s_max"))
                        && within(t, p.opt_num("t_min"), p.opt_num("t_max")),
                )
            }
            "entity_lane_of" => {
                let e = ctx.present(p.opt_str("entity"))?;
                pass_if(n.lanes.iter().any(|id| {
                    ctx.map
                        .get(*id)
                        .is_some_and(|l| l.contains(e.origin, 0.0).is_some())
                }))
            }
            "route_progress" => {
                let e = ctx.present(p.opt_str("entity"))?;
                let path = ctx.paths.get(ctx.ego?).copied().flatten()?;
                let s = path.line.project(e.origin).s;
                let anchor = if p.str("anchor", "start") == "end" {
                    path.length()
                } else {
                    0.0
                };
                pass_if(compare(
                    &p.str("rule", "greater_than_or_equal"),
                    s - anchor,
                    p.num("value", 0.0),
                    tol,
                ))
            }
            "action_state" => {
                let want = p.str("state", "completeState");
                let phase = ctx.actions.get(&p.opt_str("action")?)?;
                pass_if(phase.osc_state() == want)
            }
            _ => None,
        }
    }

    fn collision(&mut self, n: &CNode, ctx: &Ctx) -> Option<bool> {
        if self.states[n.idx].latched {
            return Some(false);
        }
        let p = &n.node.params;
        let ego = ctx.ego?;
        let target = p.opt_str("target").and_then(|t| ctx.entity(Some(t)));
        let kind = p.str("target_type", "ANY");
        let min_rel = p.num("min_relative_speed_kmh", 0.0) / 3.6;
        let min_impulse = p.num("min_impulse", 0.0);
        let ego_mass = ctx.entities[ego].mass;
        let hit = ctx.contacts.iter().any(|c| {
            let other = if c.a == Some(ego) {
                c.b
            } else if c.b == Some(ego) {
                c.a
            } else {
                return false;
            };
            let kind_ok = match (kind.as_str(), other) {
                ("ANY", _) => true,
                (_, None) => kind == "STATIC",
                (k, Some(o)) => {
                    let ek = ctx.entities[o].kind.as_str();
                    match k {
                        "VEHICLE" => matches!(ek, "vehicle" | "motorcycle" | "ego"),
                        "PEDESTRIAN" => ek == "pedestrian",
                        "BICYCLE" => ek == "bicycle",
                        _ => false,
                    }
                }
            };
            let target_ok = target.is_none_or(|t| other == Some(t));
            kind_ok
                && target_ok
                && c.relative_speed >= min_rel
                && c.relative_speed * ego_mass >= min_impulse
        });
        if hit {
            self.states[n.idx].latched = true;
            Some(false)
        } else {
            None
        }
    }

    /// Positions to measure between: origins, or box centres edge to edge.
    fn pair<'c>(
        &self,
        ctx: &'c Ctx,
        a: Option<String>,
        b: Option<String>,
    ) -> Option<(usize, &'c EntityView, &'c EntityView)> {
        let ia = ctx.entity(a)?;
        let ea = &ctx.entities[ia];
        let eb = ctx.present(b)?;
        ea.present.then_some((ia, ea, eb))
    }

    /// Along the source's path: (gap from source to target, signed by the
    /// path's direction; the path's direction at the source).
    fn lane_gap(&self, ctx: &Ctx, i: usize, s: &EntityView, t: &EntityView) -> Option<(f64, P2)> {
        let path = ctx.path_of(i)?;
        let ps = path.line.project(s.origin);
        let pt = path.line.project(t.origin);
        if ps.beyond > 5.0 || pt.beyond > 5.0 || pt.t.abs() > 15.0 {
            return None;
        }
        let (_, h) = path.line.pose_at(ps.s);
        Some((pt.s - ps.s, [h.cos(), h.sin()]))
    }

    fn entity_distance(&self, n: &CNode, ctx: &Ctx) -> Option<f64> {
        let p = &n.node.params;
        let (i, s, t) = self.pair(ctx, p.opt_str("source"), p.opt_str("target"))?;
        let edge = p.bool("edge_to_edge", false);
        let kind = p.str("distance_type", "EUCLIDEAN");
        if p.str("measure", "entity") == "lane" {
            if let Some((gap, dir)) = self.lane_gap(ctx, i, s, t) {
                if kind == "LATERAL" {
                    let left = [-dir[1], dir[0]];
                    let mut d = dot(sub(t.origin, s.origin), left).abs();
                    if edge {
                        d = (d - half_extent_along(s, left) - half_extent_along(t, left)).max(0.0);
                    }
                    return Some(d);
                }
                let mut d = gap;
                if edge {
                    let reach = half_extent_along(s, dir) + half_extent_along(t, dir);
                    d = d.signum() * (d.abs() - reach).max(0.0);
                }
                return Some(if p.bool("signed", false) { d } else { d.abs() });
            }
        }
        let (a, b) = if edge {
            (s.centre, t.centre)
        } else {
            (s.origin, t.origin)
        };
        let off = sub(b, a);
        let axis = match kind.as_str() {
            "LONGITUDINAL" => Some(s.forward()),
            "LATERAL" => Some(s.left()),
            _ => None,
        };
        Some(match axis {
            Some(ax) => {
                let d = dot(off, ax);
                let m = if edge {
                    (d.abs() - half_extent_along(s, ax) - half_extent_along(t, ax)).max(0.0)
                } else {
                    d.abs()
                };
                if p.bool("signed", false) {
                    m * d.signum()
                } else {
                    m
                }
            }
            None => {
                let d = norm(off);
                if edge && d > EPS {
                    let dir = [off[0] / d, off[1] / d];
                    (d - half_extent_along(s, dir) - half_extent_along(t, dir)).max(0.0)
                } else {
                    d
                }
            }
        })
    }

    fn ttc(&self, n: &CNode, ctx: &Ctx) -> Option<f64> {
        let p = &n.node.params;
        let (i, s, t) = self.pair(ctx, p.opt_str("source"), p.opt_str("target"))?;
        let edge = p.bool("edge_to_edge", false);
        if p.str("measure", "entity") == "lane" {
            let (gap, dir) = self.lane_gap(ctx, i, s, t)?;
            let mut d = gap.abs();
            if edge {
                d = (d - half_extent_along(s, dir) - half_extent_along(t, dir)).max(0.0);
            }
            let closing = dot(sub(s.vel, t.vel), dir) * gap.signum();
            return (closing > EPS).then(|| d / closing);
        }
        let (a, b) = if edge {
            (s.centre, t.centre)
        } else {
            (s.origin, t.origin)
        };
        let off = sub(b, a);
        let mut d = norm(off);
        if d < EPS {
            return None;
        }
        let dir = [off[0] / d, off[1] / d];
        if edge {
            d = (d - half_extent_along(s, dir) - half_extent_along(t, dir)).max(0.0);
        }
        let closing = dot(sub(s.vel, t.vel), dir);
        (closing > EPS).then(|| d / closing)
    }

    fn headway(&self, n: &CNode, ctx: &Ctx) -> Option<f64> {
        let p = &n.node.params;
        let (i, s, t) = self.pair(ctx, p.opt_str("entity"), p.opt_str("target"))?;
        let speed = norm(s.vel);
        if speed <= STANDSTILL_SPEED_MPS {
            return None;
        }
        let ahead = if p.str("measure", "entity") == "lane" {
            let (gap, dir) = self.lane_gap(ctx, i, s, t)?;
            // Which way along the path the follower goes.
            if dot(s.vel, dir) >= 0.0 {
                gap
            } else {
                -gap
            }
        } else {
            dot(
                sub(t.origin, s.origin),
                [s.vel[0] / speed, s.vel[1] / speed],
            )
        };
        (ahead > 1e-3).then(|| ahead / speed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scenario::doc::{parse_node, LaneletIn};
    use serde_json::json;

    fn view(id: &str, x: f64, vx: f64) -> EntityView {
        EntityView {
            id: id.into(),
            kind: "vehicle".into(),
            present: true,
            origin: [x, 0.0],
            centre: [x, 0.0],
            yaw: 0.0,
            vel: [vx, 0.0],
            acc: [0.0, 0.0],
            half_length: 2.0,
            half_width: 0.9,
            mass: 1000.0,
        }
    }

    fn run(node: serde_json::Value, entities: &[EntityView], ts: &[f64]) -> Vec<Option<bool>> {
        let map = LaneMap::new(&BTreeMap::<String, LaneletIn>::new()).unwrap();
        let node = parse_node(&node).unwrap();
        let mut c = Compiler {
            map: &map,
            count: 0,
            unsupported: BTreeSet::new(),
            warnings: vec![],
        };
        let cn = c.compile(&node);
        let mut ev = Evaluator::new(c.count);
        let actions = BTreeMap::new();
        let paths = vec![None; entities.len()];
        ts.iter()
            .map(|t| {
                let ctx = Ctx {
                    t: *t,
                    entities,
                    paths: &paths,
                    ego: Some(0),
                    map: &map,
                    actions: &actions,
                    contacts: &[],
                };
                ev.check(&cn, &ctx)
            })
            .collect()
    }

    #[test]
    fn ttc_and_distance_compare_as_the_framework_does() {
        let es = [view("ego", 0.0, 10.0), view("npc", 30.0, 5.0)];
        let ttc = json!({"id": "a", "type": "ttc", "params": {"source": "ego", "target": "npc", "rule": "less_than", "seconds": 7.0}});
        assert_eq!(run(ttc, &es, &[0.0]), vec![Some(true)]); // 30 / 5 = 6 s
                                                             // The gap closes whichever is the source.
        let ttc = json!({"id": "a", "type": "ttc", "params": {"source": "npc", "target": "ego", "rule": "less_than", "seconds": 7.0}});
        assert_eq!(run(ttc.clone(), &es, &[0.0]), vec![Some(true)]);
        let receding = [view("ego", 0.0, 10.0), view("npc", 30.0, 15.0)];
        assert_eq!(run(ttc, &receding, &[0.0]), vec![None]);
        let d = json!({"id": "d", "type": "entity_distance", "params": {"source": "ego", "target": "npc", "rule": "less_than", "distance": 27.0, "edge_to_edge": true}});
        assert_eq!(run(d, &es, &[0.0]), vec![Some(true)]); // 30 - 4
        let h = json!({"id": "h", "type": "time_headway", "params": {"entity": "ego", "target": "npc", "rule": "less_than", "seconds": 3.5}});
        assert_eq!(run(h, &es, &[0.0]), vec![Some(true)]); // 30 / 10
    }

    #[test]
    fn composites_follow_the_framework() {
        let es = [view("ego", 0.0, 10.0)];
        let fast = json!({"id": "s", "type": "speed", "params": {"entity": "ego", "rule": "greater_than", "value": 5.0}});
        let slow = json!({"id": "s2", "type": "speed", "params": {"entity": "ego", "rule": "less_than", "value": 5.0}});
        let timeout = json!({"id": "to", "type": "timeout", "params": {"timeout_seconds": 1.0}});
        let all = json!({"id": "a", "type": "all", "children": [fast, slow]});
        assert_eq!(run(all, &es, &[0.0]), vec![None]);
        let any = json!({"id": "o", "type": "any", "children": [slow, timeout]});
        assert_eq!(run(any, &es, &[0.0, 1.0]), vec![None, Some(false)]);
        let not = json!({"id": "n", "type": "not", "children": [slow]});
        assert_eq!(run(not, &es, &[0.0]), vec![None]);
        let not = json!({"id": "n", "type": "not", "params": {"holds_when_pending": true}, "children": [slow]});
        assert_eq!(run(not, &es, &[0.0]), vec![Some(true)]);
        let persistent = json!({"id": "p", "type": "persistent", "params": {"duration": 0.5}, "children": [fast]});
        assert_eq!(
            run(persistent, &es, &[0.0, 0.25, 0.5]),
            vec![None, None, Some(true)]
        );
        let el = json!({"id": "e", "type": "elapsed_time", "params": {"rule": "greater_than_or_equal", "duration_seconds": 0.5}});
        let sticky = json!({"id": "k", "type": "sticky", "children": [el]});
        assert_eq!(run(sticky, &es, &[0.0, 0.6]), vec![None, Some(true)]);
        let unknown = json!({"id": "u", "type": "traffic_signal", "params": {}});
        assert_eq!(run(unknown, &es, &[0.0]), vec![None]);
        let gone = json!({"id": "x", "type": "entity_existence", "params": {"entity": "nobody"}});
        assert_eq!(run(gone, &es, &[0.0]), vec![Some(false)]);
    }
}
