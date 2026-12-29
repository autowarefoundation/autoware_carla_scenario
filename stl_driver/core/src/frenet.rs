//! The route as a coordinate system: station along it, offset across it,
//! positive to the **left** (`frenet.py`, and the arc-length primitives of
//! `carla_driver_interface.polyline` it uses).
//!
//! Planning in `(s, d)` is what makes the specification expressible: "stay in
//! the lane" is a bound on `d`, "stop before the line" a bound on `s`. The
//! table is resampled onto a uniform station grid, which turns the station
//! lookup into index arithmetic with an exact piecewise-linear derivative.

use serde::{Deserialize, Serialize};

use crate::Error;

pub type P2 = [f64; 2];

/// How far behind the route's start a point may lie before the table is
/// extended to cover it.
const LEVEL_M: f64 = 1e-6;

/// A route resampled onto a uniform station grid (`RouteTable`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RouteTable {
    /// Station spacing, m.
    pub ds: f64,
    /// `(M, 2)` centreline positions in the rig frame.
    pub xy: Vec<P2>,
    /// `(M, 2)` unit tangents.
    pub tangent: Vec<P2>,
    /// `(M,)` signed curvature, positive for a left turn.
    pub curvature: Vec<f64>,
    /// Station where the route as published ends, before extrapolation.
    pub published_length_m: f64,
    /// Station of the route's first published point: zero unless the table
    /// was extended behind it.
    pub route_start_m: f64,
}

#[inline]
fn sub(a: P2, b: P2) -> P2 {
    [a[0] - b[0], a[1] - b[1]]
}

#[inline]
fn norm(a: P2) -> f64 {
    (a[0] * a[0] + a[1] * a[1]).sqrt()
}

/// How far apart `a` and `b` are, m.
#[inline]
pub(crate) fn dist(a: P2, b: P2) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

#[inline]
pub(crate) fn unit(a: P2) -> P2 {
    let n = norm(a).max(1e-9);
    [a[0] / n, a[1] / n]
}

/// numpy's `unwrap` of a sequence of angles, in place.
pub(crate) fn unwrap(angles: &mut [f64]) {
    use std::f64::consts::PI;
    let mut correction = 0.0;
    for i in 1..angles.len() {
        let raw = angles[i];
        let d = raw - (angles[i - 1] - correction);
        let mut dd = (d + PI).rem_euclid(2.0 * PI) - PI;
        if dd == -PI && d > 0.0 {
            dd = PI;
        }
        let corr = if d.abs() < PI { 0.0 } else { dd - d };
        correction += corr;
        angles[i] = raw + correction;
    }
}

/// `numpy.gradient` along a sequence of points (unit spacing).
fn gradient(xy: &[P2], edge_order: usize) -> Vec<P2> {
    let n = xy.len();
    let mut out = vec![[0.0, 0.0]; n];
    if n < 2 {
        return out;
    }
    for i in 1..n - 1 {
        out[i] = [
            (xy[i + 1][0] - xy[i - 1][0]) / 2.0,
            (xy[i + 1][1] - xy[i - 1][1]) / 2.0,
        ];
    }
    if edge_order == 2 && n >= 3 {
        for k in 0..2 {
            out[0][k] = -1.5 * xy[0][k] + 2.0 * xy[1][k] - 0.5 * xy[2][k];
            out[n - 1][k] = 0.5 * xy[n - 3][k] - 2.0 * xy[n - 2][k] + 1.5 * xy[n - 1][k];
        }
    } else {
        out[0] = sub(xy[1], xy[0]);
        out[n - 1] = sub(xy[n - 1], xy[n - 2]);
    }
    out
}

fn gradient1(v: &[f64], edge_order: usize) -> Vec<f64> {
    let pts: Vec<P2> = v.iter().map(|&x| [x, 0.0]).collect();
    gradient(&pts, edge_order)
        .into_iter()
        .map(|p| p[0])
        .collect()
}

/// The unit direction a polyline leaves its first point in; `None` when it
/// never moves.
fn start_heading(route: &[P2]) -> Option<P2> {
    route
        .iter()
        .skip(1)
        .map(|p| sub(*p, route[0]))
        .find(|d| norm(*d) > 1e-9)
        .map(|d| {
            let l = norm(d);
            [d[0] / l, d[1] / l]
        })
}

/// How far `point` lies behind the route's first point, along its first
/// segment; zero when level with it or ahead (`distance_behind_start`).
pub fn distance_behind_start(route: &[P2], point: P2) -> f64 {
    if route.len() < 2 {
        return 0.0;
    }
    match start_heading(route) {
        None => 0.0,
        Some(h) => {
            let o = sub(point, route[0]);
            (-(o[0] * h[0] + o[1] * h[1])).max(0.0)
        }
    }
}

/// Cumulative xy arc length along `points`, starting at 0
/// (`polyline.arc_lengths`).
pub fn arc_lengths(points: &[P2]) -> Vec<f64> {
    let mut out = Vec::with_capacity(points.len());
    if points.is_empty() {
        return out;
    }
    out.push(0.0);
    let mut total = 0.0;
    for w in points.windows(2) {
        total += norm(sub(w[1], w[0]));
        out.push(total);
    }
    out
}

/// `numpy.interp(x, xp, fp)`.
fn interp(x: f64, xp: &[f64], fp: &[f64]) -> f64 {
    let n = xp.len();
    if x > xp[n - 1] {
        return fp[n - 1];
    }
    if x < xp[0] {
        return fp[0];
    }
    let j = xp.partition_point(|a| *a <= x) - 1;
    if j == n - 1 || xp[j] == x {
        return fp[j];
    }
    let slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
    slope * (x - xp[j]) + fp[j]
}

/// Points of a polyline at arc lengths `distances`, clamped before the start
/// and extrapolated along the final segment's heading past the end
/// (`polyline.sample(..., extrapolate=True)`).
pub fn sample_polyline(points: &[P2], arc: &[f64], distances: &[f64]) -> Vec<P2> {
    let n = points.len();
    let total = arc[n - 1];
    let xs: Vec<f64> = points.iter().map(|p| p[0]).collect();
    let ys: Vec<f64> = points.iter().map(|p| p[1]).collect();
    let last = sub(points[n - 1], points[n - 2]);
    let heading = last[1].atan2(last[0]);
    let direction = [heading.cos(), heading.sin()];
    distances
        .iter()
        .map(|&s| {
            if s > total {
                let over = s - total;
                [
                    points[n - 1][0] + over * direction[0],
                    points[n - 1][1] + over * direction[1],
                ]
            } else {
                [interp(s, arc, &xs), interp(s, arc, &ys)]
            }
        })
        .collect()
}

/// The route moved `offsets` sideways, positive to the left, one offset per
/// waypoint (`shift_route`): each waypoint along the polyline's left normal
/// there. `z` is kept; a route of fewer than two distinct points is returned
/// as it is.
pub fn shift_route(route: &[[f64; 3]], offsets: &[f64]) -> Vec<[f64; 3]> {
    let n = route.len();
    if !offsets.iter().any(|o| *o != 0.0) || n < 2 {
        return route.to_vec();
    }
    let xy: Vec<P2> = route.iter().map(|p| [p[0], p[1]]).collect();
    let mut tangent = vec![[0.0; 2]; n];
    for i in 1..n - 1 {
        tangent[i] = sub(xy[i + 1], xy[i - 1]);
    }
    tangent[0] = sub(xy[1], xy[0]);
    tangent[n - 1] = sub(xy[n - 1], xy[n - 2]);
    if !tangent.iter().all(|t| norm(*t) > 0.0) {
        return route.to_vec();
    }
    route
        .iter()
        .zip(&tangent)
        .zip(offsets)
        .map(|((p, t), o)| {
            let l = norm(*t);
            let left = [-t[1] / l, t[0] / l];
            [p[0] + o * left[0], p[1] + o * left[1], p[2]]
        })
        .collect()
}

impl RouteTable {
    /// Resample a route polyline onto a uniform station grid
    /// (`build_route_table`), `length_m` past its first point and reaching
    /// `behind_m` back over the ego -- one spacing further, rounded to the
    /// grid, continuing the first segment's heading.
    pub fn build(route: &[P2], ds: f64, length_m: f64, behind_m: f64) -> Result<RouteTable, Error> {
        if route.len() < 2 {
            return Err(Error::new(format!(
                "a route needs at least two points, got {}",
                route.len()
            )));
        }
        let arc = arc_lengths(route);
        let published = arc[arc.len() - 1];
        if published < 1e-6 {
            return Err(Error::new("route has zero length"));
        }
        // numpy's `arange(0, length_m + ds, ds)`.
        let count = ((length_m + ds) / ds).ceil().max(0.0) as usize;
        let stations: Vec<f64> = (0..count).map(|i| i as f64 * ds).collect();
        let mut sampled = sample_polyline(route, &arc, &stations);

        let n_back = if behind_m > LEVEL_M {
            (behind_m / ds).ceil() as usize + 1
        } else {
            0
        };
        let route_start = n_back as f64 * ds;
        if n_back > 0 {
            let h = start_heading(route).expect("the route has a nonzero length");
            let mut back: Vec<P2> = (1..=n_back)
                .rev()
                .map(|k| {
                    let d = -ds * k as f64;
                    [route[0][0] + d * h[0], route[0][1] + d * h[1]]
                })
                .collect();
            back.append(&mut sampled);
            sampled = back;
        }

        // Central differences give a tangent continuous across vertices.
        let tangent: Vec<P2> = gradient(&sampled, 1).into_iter().map(unit).collect();
        // Curvature tabulated here, from the heading differentiated once on
        // the uniform grid, second order at both ends: differencing planned
        // positions twice aliased the polyline's vertices into the answer.
        let edge = if sampled.len() >= 3 { 2 } else { 1 };
        let ends = gradient(&sampled, edge);
        let mut heading: Vec<f64> = ends.iter().map(|d| d[1].atan2(d[0])).collect();
        unwrap(&mut heading);
        let curvature = gradient1(&heading, edge)
            .into_iter()
            .map(|k| k / ds)
            .collect();
        Ok(RouteTable {
            ds,
            xy: sampled,
            tangent,
            curvature,
            published_length_m: route_start + published,
            route_start_m: route_start,
        })
    }

    pub fn len(&self) -> usize {
        self.xy.len()
    }

    pub fn is_empty(&self) -> bool {
        self.xy.is_empty()
    }

    pub fn table_length_m(&self) -> f64 {
        (self.xy.len() - 1) as f64 * self.ds
    }

    /// The segment a station falls on and its (unclamped) weight.
    #[inline]
    pub(crate) fn segment(&self, station: f64) -> (usize, f64) {
        let index = station / self.ds;
        let lower = (index.floor().max(0.0) as usize).min(self.xy.len() - 2);
        (lower, index - lower as f64)
    }

    /// Point, unit tangent and curvature at a station: the point
    /// extrapolated past either end, the tangent and curvature held there.
    pub fn lookup(&self, station: f64) -> (P2, P2, f64) {
        let (lower, w) = self.segment(station);
        let held = w.clamp(0.0, 1.0);
        let (a, b) = (self.xy[lower], self.xy[lower + 1]);
        let point = [a[0] * (1.0 - w) + b[0] * w, a[1] * (1.0 - w) + b[1] * w];
        let (ta, tb) = (self.tangent[lower], self.tangent[lower + 1]);
        let tangent = unit([
            ta[0] * (1.0 - held) + tb[0] * held,
            ta[1] * (1.0 - held) + tb[1] * held,
        ]);
        let curvature = self.curvature[lower] * (1.0 - held) + self.curvature[lower + 1] * held;
        (point, tangent, curvature)
    }

    /// The point at `(station, offset)` and the unit tangent there
    /// (`frenet_to_xy_many`, one at a time).
    pub fn frenet_to_xy(&self, station: f64, offset: f64) -> (P2, P2) {
        let (p, t, _) = self.lookup(station);
        ([p[0] - offset * t[1], p[1] + offset * t[0]], t)
    }

    /// Station and signed offset (left positive) of a point
    /// (`project_to_frenet`, one at a time).
    pub fn project(&self, point: P2) -> (f64, f64) {
        let n = self.xy.len();
        let mut nearest = 0;
        let mut best = f64::INFINITY;
        for (i, q) in self.xy.iter().enumerate() {
            let d = sub(point, *q);
            let d2 = d[0] * d[0] + d[1] * d[1];
            if d2 < best {
                best = d2;
                nearest = i;
            }
        }
        let last = n - 2;
        let candidates = [nearest.saturating_sub(1).min(last), nearest.min(last)];
        let mut picked = (f64::INFINITY, 0usize, 0.0f64, [0.0, 0.0]);
        for &c in &candidates {
            let base = self.xy[c];
            let seg = sub(self.xy[c + 1], base);
            let l2 = seg[0] * seg[0] + seg[1] * seg[1];
            let ov = sub(point, base);
            let mut f = if l2 > 1e-12 {
                (ov[0] * seg[0] + ov[1] * seg[1]) / l2.max(1e-12)
            } else {
                0.0
            };
            // Past the table's two ends the end segments are extended.
            let lo = if c == 0 { f64::NEG_INFINITY } else { 0.0 };
            let hi = if c == last { f64::INFINITY } else { 1.0 };
            f = f.clamp(lo, hi);
            let foot = [base[0] + f * seg[0], base[1] + f * seg[1]];
            let r = sub(point, foot);
            let d2 = r[0] * r[0] + r[1] * r[1];
            // Ties go to the segment ahead.
            if d2 <= picked.0 {
                picked = (d2, c, f, r);
            }
        }
        let (_, index, weight, residual) = picked;
        let station = (index as f64 + weight) * self.ds;
        let held = weight.clamp(0.0, 1.0);
        let (ta, tb) = (self.tangent[index], self.tangent[index + 1]);
        let t = unit([
            ta[0] * (1.0 - held) + tb[0] * held,
            ta[1] * (1.0 - held) + tb[1] * held,
        ]);
        (station, t[0] * residual[1] - t[1] * residual[0])
    }
}

/// How far a path may be shifted off the route at `station`, to the left and
/// to the right, and still turn no tighter than `max_curvature_per_m`, m:
/// riding `d` inside a bend of curvature `k` tightens it to `k / (1 - k d)`,
/// so inside, `d <= (1 - |k| / kmax) / |k|`; outside it eases, and there is
/// no bound. Where the route alone turns as tight as the ego may, or
/// tighter, the bend is the route's: no bound either way. `k` is the
/// table's at the station.
pub fn turnable_room(table: &RouteTable, station: f64, max_curvature_per_m: f64) -> (f64, f64) {
    let (_, _, k) = table.lookup(station);
    let bound = |k: f64| {
        if k.abs() < 1e-12 || k.abs() >= max_curvature_per_m {
            f64::INFINITY
        } else {
            (1.0 - k.abs() / max_curvature_per_m) / k.abs()
        }
    };
    if k > 0.0 {
        (bound(k), f64::INFINITY)
    } else {
        (f64::INFINITY, bound(k))
    }
}

/// [`turnable_room`]'s least over the table from `from_m` to its end: how far
/// a shift held the same all along may go either way, m.
pub fn turnable_shift(table: &RouteTable, from_m: f64, max_curvature_per_m: f64) -> (f64, f64) {
    (0..table.xy.len())
        .map(|i| i as f64 * table.ds)
        .filter(|s| *s >= from_m)
        .map(|s| turnable_room(table, s, max_curvature_per_m))
        .fold((f64::INFINITY, f64::INFINITY), |(l, r), (a, b)| {
            (l.min(a), r.min(b))
        })
}
