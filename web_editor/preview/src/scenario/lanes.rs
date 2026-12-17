//! The Lanelet2 map the editor sends, in a right-handed frame (x east,
//! y north: CARLA's x and -y), and paths along it.

use super::doc::LaneletIn;
use std::collections::{BTreeMap, BinaryHeap};

pub type P2 = [f64; 2];

/// CARLA (left-handed) to the right-handed frame, and back: y flips.
pub fn enu(p: [f64; 2]) -> P2 {
    [p[0], -p[1]]
}

pub fn wrap_angle(a: f64) -> f64 {
    let t = std::f64::consts::TAU;
    let mut a = a.rem_euclid(t);
    if a > std::f64::consts::PI {
        a -= t;
    }
    a
}

/// A polyline with its arc length.
#[derive(Clone, Debug, Default)]
pub struct Polyline {
    pub pts: Vec<P2>,
    pub cum: Vec<f64>,
}

/// Where a point projects on a polyline.
#[derive(Clone, Copy, Debug)]
pub struct Projection {
    /// Arc length, clamped to the polyline.
    pub s: f64,
    /// Signed offset, positive to the left.
    pub t: f64,
    /// How far past either end the point lies, along the line.
    pub beyond: f64,
}

impl Polyline {
    pub fn new(pts: Vec<P2>) -> Polyline {
        let mut cum = Vec::with_capacity(pts.len());
        let mut acc = 0.0;
        for (i, p) in pts.iter().enumerate() {
            if i > 0 {
                acc += (p[0] - pts[i - 1][0]).hypot(p[1] - pts[i - 1][1]);
            }
            cum.push(acc);
        }
        Polyline { pts, cum }
    }

    pub fn length(&self) -> f64 {
        self.cum.last().copied().unwrap_or(0.0)
    }

    fn segment_at(&self, s: f64) -> usize {
        if self.pts.len() < 2 {
            return 0;
        }
        let i = self.cum.partition_point(|c| *c <= s);
        i.clamp(1, self.pts.len() - 1) - 1
    }

    /// Point and heading at `s` (extrapolated along the end segments).
    pub fn pose_at(&self, s: f64) -> (P2, f64) {
        if self.pts.len() < 2 {
            return (self.pts.first().copied().unwrap_or([0.0, 0.0]), 0.0);
        }
        let i = self.segment_at(s);
        let (a, b) = (self.pts[i], self.pts[i + 1]);
        let len = (self.cum[i + 1] - self.cum[i]).max(1e-9);
        let u = (s - self.cum[i]) / len;
        let heading = (b[1] - a[1]).atan2(b[0] - a[0]);
        (
            [a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u],
            heading,
        )
    }

    /// The point `t` to the left of `s`.
    pub fn frenet(&self, s: f64, t: f64) -> P2 {
        let (p, h) = self.pose_at(s);
        [p[0] - h.sin() * t, p[1] + h.cos() * t]
    }

    /// Projects `p` on the segments whose arc length overlaps `[lo, hi]`.
    pub fn project_within(&self, p: P2, lo: f64, hi: f64) -> Projection {
        let n = self.pts.len();
        if n < 2 {
            let q = self.pts.first().copied().unwrap_or([0.0, 0.0]);
            return Projection {
                s: 0.0,
                t: 0.0,
                beyond: (p[0] - q[0]).hypot(p[1] - q[1]),
            };
        }
        let first = self.segment_at(lo);
        let last = self.segment_at(hi);
        let mut best = (f64::INFINITY, 0.0, 0.0, 0.0);
        for i in first..=last {
            let (a, b) = (self.pts[i], self.pts[i + 1]);
            let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
            let len2 = (dx * dx + dy * dy).max(1e-12);
            let raw = ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / len2;
            // The end segments reach on past the polyline's ends.
            let lo_u = if i == 0 { f64::NEG_INFINITY } else { 0.0 };
            let hi_u = if i == n - 2 { f64::INFINITY } else { 1.0 };
            let u = raw.clamp(lo_u, hi_u);
            let q = [a[0] + dx * u, a[1] + dy * u];
            let d = (p[0] - q[0]).hypot(p[1] - q[1]);
            if d < best.0 {
                let len = len2.sqrt();
                let t = (dx * (p[1] - a[1]) - dy * (p[0] - a[0])) / len;
                best = (d, self.cum[i] + u * len, t, 0.0);
            }
        }
        let (_, s, t, _) = best;
        let total = self.length();
        let beyond = if s < 0.0 {
            -s
        } else if s > total {
            s - total
        } else {
            0.0
        };
        Projection {
            s: s.clamp(0.0, total),
            t,
            beyond,
        }
    }

    pub fn project(&self, p: P2) -> Projection {
        self.project_within(p, f64::NEG_INFINITY, f64::INFINITY)
    }

    /// The part between `from` and `to`, sampled at its vertices.
    pub fn slice(&self, from: f64, to: f64) -> Vec<P2> {
        let mut out = vec![self.pose_at(from).0];
        for (i, c) in self.cum.iter().enumerate() {
            if *c > from && *c < to {
                out.push(self.pts[i]);
            }
        }
        out.push(self.pose_at(to).0);
        out
    }
}

/// A traffic light's stop line on a lanelet.
#[derive(Clone, Copy, Debug)]
pub struct Stop {
    pub s: f64,
    /// mini-carla's light actor.
    pub light: u32,
}

#[derive(Clone, Debug)]
pub struct Lanelet {
    pub id: i64,
    pub center: Polyline,
    /// Half widths left and right of the centre line at its vertices.
    pub half_left: Vec<f64>,
    pub half_right: Vec<f64>,
    pub successors: Vec<i64>,
    pub predecessors: Vec<i64>,
    pub left: Option<i64>,
    pub right: Option<i64>,
    pub speed_limit_mps: Option<f64>,
    pub subtype: String,
    pub turn_direction: Option<String>,
    pub traffic_light_ids: Vec<i64>,
    pub stop_line: Option<[P2; 2]>,
    pub stops: Vec<Stop>,
    aabb: [f64; 4],
}

impl Lanelet {
    pub fn length(&self) -> f64 {
        self.center.length()
    }

    /// Half widths at `s`.
    pub fn half_widths(&self, s: f64) -> (f64, f64) {
        let c = &self.center.cum;
        if c.len() < 2 {
            return (1.75, 1.75);
        }
        let i = c.partition_point(|x| *x <= s).clamp(1, c.len() - 1) - 1;
        let u = ((s - c[i]) / (c[i + 1] - c[i]).max(1e-9)).clamp(0.0, 1.0);
        let lerp = |v: &[f64]| v[i] + (v[i + 1] - v[i]) * u;
        (lerp(&self.half_left), lerp(&self.half_right))
    }

    /// Whether a junction lanelet: it has a turn direction.
    pub fn in_junction(&self) -> bool {
        self.turn_direction.is_some()
    }

    pub fn is_road(&self) -> bool {
        !matches!(self.subtype.as_str(), "crosswalk" | "walkway" | "stop_line")
    }

    /// `(s, t)` of `p` if `p` is on the lanelet (`slack` metres of slack).
    pub fn contains(&self, p: P2, slack: f64) -> Option<(f64, f64)> {
        let b = self.aabb;
        if p[0] < b[0] - slack || p[0] > b[2] + slack || p[1] < b[1] - slack || p[1] > b[3] + slack
        {
            return None;
        }
        let pr = self.center.project(p);
        if pr.beyond > slack {
            return None;
        }
        let (hl, hr) = self.half_widths(pr.s);
        (pr.t <= hl + slack && pr.t >= -hr - slack).then_some((pr.s, pr.t))
    }
}

fn half_width_to(bound: &[P2], p: P2, fallback: f64) -> f64 {
    if bound.len() < 2 {
        return fallback;
    }
    let pr = Polyline::new(bound.to_vec()).project(p);
    pr.t.abs().hypot(pr.beyond).clamp(0.3, 10.0)
}

/// One step of a route between lanelets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    Start,
    Successor,
    Lateral,
}

#[derive(Clone, Debug, Default)]
pub struct LaneMap {
    pub lanelets: BTreeMap<i64, Lanelet>,
}

impl LaneMap {
    pub fn new(input: &BTreeMap<String, LaneletIn>) -> Result<LaneMap, String> {
        let mut lanelets = BTreeMap::new();
        for (key, l) in input {
            let id: i64 = key
                .parse()
                .map_err(|_| format!("lanelet id '{key}' is not a number"))?;
            if l.centerline.len() < 2 {
                continue;
            }
            let center = Polyline::new(l.centerline.iter().map(|p| enu(*p)).collect());
            let left: Vec<P2> = l.left.iter().map(|p| enu(*p)).collect();
            let right: Vec<P2> = l.right.iter().map(|p| enu(*p)).collect();
            let half_left = center
                .pts
                .iter()
                .map(|p| half_width_to(&left, *p, 1.75))
                .collect();
            let half_right = center
                .pts
                .iter()
                .map(|p| half_width_to(&right, *p, 1.75))
                .collect();
            let mut aabb = [
                f64::INFINITY,
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::NEG_INFINITY,
            ];
            for p in center.pts.iter().chain(&left).chain(&right) {
                aabb = [
                    aabb[0].min(p[0]),
                    aabb[1].min(p[1]),
                    aabb[2].max(p[0]),
                    aabb[3].max(p[1]),
                ];
            }
            let stop_line = l
                .stop_line
                .as_ref()
                .filter(|s| s.len() >= 2)
                .map(|s| [enu(s[0]), enu(s[s.len() - 1])]);
            lanelets.insert(
                id,
                Lanelet {
                    id,
                    center,
                    half_left,
                    half_right,
                    successors: l.successors.clone(),
                    predecessors: vec![],
                    left: l.left_lanelet,
                    right: l.right_lanelet,
                    speed_limit_mps: l.speed_limit_mps,
                    subtype: l.subtype.clone().unwrap_or_else(|| "road".into()),
                    turn_direction: l.turn_direction.clone(),
                    traffic_light_ids: l.traffic_light_ids.clone(),
                    stop_line,
                    stops: vec![],
                    aabb,
                },
            );
        }
        let ids: Vec<i64> = lanelets.keys().copied().collect();
        for id in ids {
            let succ = lanelets[&id].successors.clone();
            for s in succ {
                if let Some(l) = lanelets.get_mut(&s) {
                    l.predecessors.push(id);
                }
            }
        }
        // Successors and neighbours that are not in the map are dropped.
        let known: std::collections::BTreeSet<i64> = lanelets.keys().copied().collect();
        for l in lanelets.values_mut() {
            l.successors.retain(|s| known.contains(s));
            l.left = l.left.filter(|x| known.contains(x));
            l.right = l.right.filter(|x| known.contains(x));
        }
        Ok(LaneMap { lanelets })
    }

    pub fn get(&self, id: i64) -> Option<&Lanelet> {
        self.lanelets.get(&id)
    }

    /// The road lanelet under `p`, preferring one whose direction agrees
    /// with `heading` and then the one whose centre line is nearest.
    pub fn locate(&self, p: P2, heading: Option<f64>) -> Option<(i64, f64, f64)> {
        let mut best: Option<(f64, i64, f64, f64)> = None;
        for l in self.lanelets.values().filter(|l| l.is_road()) {
            let Some((s, t)) = l.contains(p, 0.2) else {
                continue;
            };
            let mut score = t.abs();
            if let Some(h) = heading {
                let (_, lh) = l.center.pose_at(s);
                if wrap_angle(h - lh).abs() > std::f64::consts::FRAC_PI_2 {
                    score += 100.0;
                }
            }
            if best.is_none_or(|b| score < b.0) {
                best = Some((score, l.id, s, t));
            }
        }
        best.map(|(_, id, s, t)| (id, s, t))
    }

    /// The pose at `(s, t)` of a lanelet, heading along it.
    pub fn pose(&self, id: i64, s: f64, t: f64) -> Option<(P2, f64)> {
        let l = self.get(id)?;
        let (_, h) = l.center.pose_at(s);
        Some((l.center.frenet(s, t), h))
    }

    /// The cheapest chain of lanelets from `from` to `to`: successors cost
    /// their length, a move to a same-direction neighbour 10 m.
    pub fn route(&self, from: i64, to: i64) -> Option<Vec<(i64, Step)>> {
        #[derive(PartialEq)]
        struct Item(f64, i64);
        impl Eq for Item {}
        impl PartialOrd for Item {
            fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
                Some(self.cmp(o))
            }
        }
        impl Ord for Item {
            fn cmp(&self, o: &Self) -> std::cmp::Ordering {
                o.0.total_cmp(&self.0).then(o.1.cmp(&self.1))
            }
        }
        self.get(from)?;
        self.get(to)?;
        let mut dist: BTreeMap<i64, f64> = BTreeMap::new();
        let mut prev: BTreeMap<i64, (i64, Step)> = BTreeMap::new();
        let mut heap = BinaryHeap::new();
        dist.insert(from, 0.0);
        heap.push(Item(0.0, from));
        while let Some(Item(d, id)) = heap.pop() {
            if id == to {
                break;
            }
            if d > dist[&id] {
                continue;
            }
            let l = &self.lanelets[&id];
            let mut next: Vec<(i64, f64, Step)> = l
                .successors
                .iter()
                .map(|s| (*s, l.length(), Step::Successor))
                .collect();
            for n in [l.left, l.right].into_iter().flatten() {
                next.push((n, 10.0, Step::Lateral));
            }
            for (n, c, step) in next {
                let nd = d + c;
                if dist.get(&n).is_none_or(|x| nd < *x) {
                    dist.insert(n, nd);
                    prev.insert(n, (id, step));
                    heap.push(Item(nd, n));
                }
            }
        }
        if !dist.contains_key(&to) {
            return None;
        }
        let mut out = vec![];
        let mut at = to;
        while at != from {
            let (p, step) = prev[&at];
            out.push((at, step));
            at = p;
        }
        out.push((from, Step::Start));
        out.reverse();
        Some(out)
    }

    /// The lanelets on from `id` along first successors, up to `ahead_m`.
    pub fn follow(&self, id: i64, ahead_m: f64) -> Vec<i64> {
        let mut out = vec![id];
        let mut left = ahead_m - self.get(id).map_or(0.0, Lanelet::length);
        while left > 0.0 && out.len() < 64 {
            let last = self.lanelets[out.last().unwrap()]
                .successors
                .first()
                .copied();
            match last {
                Some(n) if !out.contains(&n) => {
                    left -= self.lanelets[&n].length();
                    out.push(n);
                }
                _ => break,
            }
        }
        out
    }
}

/// A piece of a path: lanelet `id` from its `from` to its `to`, starting at
/// path station `start`.
#[derive(Clone, Copy, Debug)]
pub struct Piece {
    pub id: i64,
    pub from: f64,
    pub to: f64,
    pub start: f64,
}

/// A drivable path over lanelets: a polyline and the pieces it is made of.
#[derive(Clone, Debug, Default)]
pub struct LanePath {
    pub line: Polyline,
    pub pieces: Vec<Piece>,
}

impl LanePath {
    /// A path along `ids` (each a successor of the one before, or beside
    /// it), starting at `s0` on the first. A move beside starts 10 m on from
    /// where the path left the lanelet before, so the line crosses over.
    pub fn along(map: &LaneMap, ids: &[(i64, Step)], s0: f64, end: Option<f64>) -> LanePath {
        let mut path = LanePath::default();
        let mut pts: Vec<P2> = vec![];
        let mut entry = s0;
        let n = ids.len();
        for (k, (id, _)) in ids.iter().enumerate() {
            let Some(l) = map.get(*id) else { break };
            let next_lateral = ids.get(k + 1).is_some_and(|x| x.1 == Step::Lateral);
            let mut to = l.length();
            if next_lateral {
                to = (entry + 5.0).min(l.length());
            }
            if k == n - 1 {
                if let Some(e) = end {
                    to = e.clamp(entry, l.length());
                }
            }
            let start = path_len(&pts);
            let piece_pts = l.center.slice(entry, to);
            for p in piece_pts {
                if pts
                    .last()
                    .is_none_or(|q: &P2| (q[0] - p[0]).hypot(q[1] - p[1]) > 0.05)
                {
                    pts.push(p);
                }
            }
            path.pieces.push(Piece {
                id: *id,
                from: entry,
                to,
                start,
            });
            entry = 0.0;
            if next_lateral {
                let last = *pts.last().unwrap();
                if let Some(nl) = map.get(ids[k + 1].0) {
                    entry = (nl.center.project(last).s + 10.0).min(nl.length());
                }
            }
        }
        path.line = Polyline::new(pts);
        // Pieces' starts as arc length of the deduplicated line.
        for p in path.pieces.iter_mut() {
            if let Some(l) = map.get(p.id) {
                let at = l.center.pose_at(p.from).0;
                p.start = path.line.project(at).s;
            }
        }
        path
    }

    /// From lanelet `id` at `s0`, on along first successors for `ahead_m`.
    pub fn following(map: &LaneMap, id: i64, s0: f64, ahead_m: f64) -> LanePath {
        let ids: Vec<(i64, Step)> = map
            .follow(id, ahead_m + s0)
            .into_iter()
            .enumerate()
            .map(|(k, i)| (i, if k == 0 { Step::Start } else { Step::Successor }))
            .collect();
        LanePath::along(map, &ids, s0, None)
    }

    pub fn length(&self) -> f64 {
        self.line.length()
    }

    /// The lanelet and its `s` at path station `s`.
    pub fn lanelet_at(&self, s: f64) -> Option<(i64, f64)> {
        let p = self
            .pieces
            .iter()
            .rev()
            .find(|p| p.start <= s + 1e-6)
            .or(self.pieces.first())?;
        Some((p.id, (p.from + s - p.start).clamp(p.from, p.to)))
    }

    /// Stop lines along the path: (station, light).
    pub fn stops(&self, map: &LaneMap) -> Vec<(f64, u32)> {
        let mut out = vec![];
        for p in &self.pieces {
            if let Some(l) = map.get(p.id) {
                for st in &l.stops {
                    if st.s >= p.from - 1e-6 && st.s <= p.to + 1e-6 {
                        out.push((p.start + st.s - p.from, st.light));
                    }
                }
            }
        }
        out
    }
}

fn path_len(pts: &[P2]) -> f64 {
    pts.windows(2)
        .map(|w| (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]))
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn straight(
        id: i64,
        x0: f64,
        succ: Vec<i64>,
        left: Option<i64>,
        y: f64,
    ) -> (String, LaneletIn) {
        (
            id.to_string(),
            LaneletIn {
                centerline: vec![[x0, -y], [x0 + 50.0, -y]],
                left: vec![[x0, -(y + 1.75)], [x0 + 50.0, -(y + 1.75)]],
                right: vec![[x0, -(y - 1.75)], [x0 + 50.0, -(y - 1.75)]],
                successors: succ,
                left_lanelet: left,
                right_lanelet: None,
                speed_limit_mps: None,
                subtype: None,
                turn_direction: None,
                traffic_light_ids: vec![],
                stop_line: None,
            },
        )
    }

    #[test]
    fn it_routes_over_successors_and_neighbours() {
        let input: BTreeMap<String, LaneletIn> = [
            straight(1, 0.0, vec![2], Some(3), 0.0),
            straight(2, 50.0, vec![], None, 0.0),
            straight(3, 0.0, vec![4], None, 3.5),
            straight(4, 50.0, vec![], None, 3.5),
        ]
        .into_iter()
        .collect();
        let map = LaneMap::new(&input).unwrap();
        let r = map.route(1, 4).unwrap();
        assert_eq!(r.iter().map(|x| x.0).collect::<Vec<_>>(), vec![1, 3, 4]);
        let path = LanePath::along(&map, &r, 0.0, None);
        // 5 m on lanelet 1, across to 15 m on lanelet 3, on to the end of 4.
        assert!(
            (path.length() - (5.0 + 10f64.hypot(3.5) + 35.0 + 50.0)).abs() < 1e-6,
            "{}",
            path.length()
        );
        let (id, s, t) = map.locate([60.0, 3.4], Some(0.0)).unwrap();
        assert_eq!(id, 4);
        assert!((s - 10.0).abs() < 1e-9 && (t + 0.1).abs() < 1e-9);
        let pr = path.line.project([30.0, 3.5]);
        assert_eq!(path.lanelet_at(pr.s).unwrap().0, 3);
        assert!(map.locate([20.0, 20.0], None).is_none());
    }
}
