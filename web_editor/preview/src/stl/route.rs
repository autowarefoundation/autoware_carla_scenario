//! The route as a coordinate system: `stl_driver/src/stl_driver/frenet.py`.
//! Station along it, offset across it, positive to the left. Everything is
//! in the rig frame (right-handed, x forward, y left).

pub type P2 = [f64; 2];

/// A route resampled onto a uniform station grid (`RouteTable`).
#[derive(Clone, Debug)]
pub struct RouteTable {
    pub ds: f64,
    pub xy: Vec<P2>,
    pub tangent: Vec<P2>,
    pub curvature: Vec<f64>,
    pub published_length_m: f64,
    pub route_start_m: f64,
}

fn sub(a: P2, b: P2) -> P2 {
    [a[0] - b[0], a[1] - b[1]]
}

fn norm(a: P2) -> f64 {
    (a[0] * a[0] + a[1] * a[1]).sqrt()
}

fn unit(a: P2) -> P2 {
    let n = norm(a).max(1e-9);
    [a[0] / n, a[1] / n]
}

/// `numpy.gradient` of a sequence of points (spacing 1), one-sided
/// (`edge_order` 1 or 2) at the ends.
fn gradient(xy: &[P2], edge_order: usize) -> Vec<P2> {
    let n = xy.len();
    let mut out = vec![[0.0, 0.0]; n];
    if n < 2 {
        return out;
    }
    for i in 1..n - 1 {
        out[i] = [
            (xy[i + 1][0] - xy[i - 1][0]) * 0.5,
            (xy[i + 1][1] - xy[i - 1][1]) * 0.5,
        ];
    }
    if edge_order == 2 && n >= 3 {
        for k in 0..2 {
            out[0][k] = -1.5 * xy[0][k] + 2.0 * xy[1][k] - 0.5 * xy[2][k];
            out[n - 1][k] = 1.5 * xy[n - 1][k] - 2.0 * xy[n - 2][k] + 0.5 * xy[n - 3][k];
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

/// The unit direction a polyline leaves its first point in.
fn start_heading(route: &[P2]) -> Option<P2> {
    route
        .iter()
        .skip(1)
        .map(|p| sub(*p, route[0]))
        .find(|d| norm(*d) > 1e-9)
        .map(unit)
}

/// How far `point` lies behind the route's first point, along its first
/// segment (`distance_behind_start`).
pub fn distance_behind_start(route: &[P2], point: P2) -> f64 {
    match start_heading(route) {
        None => 0.0,
        Some(h) => {
            let o = sub(point, route[0]);
            (-(o[0] * h[0] + o[1] * h[1])).max(0.0)
        }
    }
}

/// Points of a polyline at the given arc lengths, extrapolated along the end
/// segments beyond either end (`carla_driver_interface.polyline.sample`).
pub fn sample_polyline(route: &[P2], stations: &[f64]) -> Vec<P2> {
    let mut arc = Vec::with_capacity(route.len());
    let mut total = 0.0;
    arc.push(0.0);
    for w in route.windows(2) {
        total += norm(sub(w[1], w[0]));
        arc.push(total);
    }
    let n = route.len();
    let mut out = Vec::with_capacity(stations.len());
    let mut seg = 0usize;
    for &s in stations {
        while seg + 2 < n && arc[seg + 1] < s {
            seg += 1;
        }
        // Skip zero-length segments at the cursor.
        let mut k = seg;
        while k + 2 < n && arc[k + 1] - arc[k] < 1e-12 {
            k += 1;
        }
        let len = (arc[k + 1] - arc[k]).max(1e-12);
        let w = (s - arc[k]) / len;
        out.push([
            route[k][0] + (route[k + 1][0] - route[k][0]) * w,
            route[k][1] + (route[k + 1][1] - route[k][1]) * w,
        ]);
    }
    out
}

impl RouteTable {
    /// `build_route_table`: resample `route` every `ds` up to `length_m`
    /// past its first point, reaching `behind_m` back over the ego.
    pub fn build(
        route: &[P2],
        ds: f64,
        length_m: f64,
        behind_m: f64,
    ) -> Result<RouteTable, String> {
        if route.len() < 2 {
            return Err(format!(
                "a route needs at least two points, got {}",
                route.len()
            ));
        }
        let published: f64 = route.windows(2).map(|w| norm(sub(w[1], w[0]))).sum();
        if published < 1e-6 {
            return Err("route has zero length".into());
        }
        let count = (length_m / ds).floor() as usize + 1;
        let stations: Vec<f64> = (0..=count).map(|i| i as f64 * ds).collect();
        let mut sampled = sample_polyline(route, &stations);
        let n_back = if behind_m > 1e-6 {
            (behind_m / ds).ceil() as usize + 1
        } else {
            0
        };
        let route_start = n_back as f64 * ds;
        if n_back > 0 {
            let h = start_heading(route).unwrap_or([1.0, 0.0]);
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
        let tangent: Vec<P2> = gradient(&sampled, 1).into_iter().map(unit).collect();
        let edge = if sampled.len() >= 3 { 2 } else { 1 };
        let ends = gradient(&sampled, edge);
        let mut heading: Vec<f64> = ends.iter().map(|d| d[1].atan2(d[0])).collect();
        for i in 1..heading.len() {
            let mut d = heading[i] - heading[i - 1];
            while d > std::f64::consts::PI {
                d -= 2.0 * std::f64::consts::PI;
            }
            while d < -std::f64::consts::PI {
                d += 2.0 * std::f64::consts::PI;
            }
            heading[i] = heading[i - 1] + d;
        }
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

    /// Point, unit tangent and curvature at a station: the point
    /// extrapolated past either end, the tangent and curvature held
    /// (`rollout._lookup_centreline`, `RouteTable.frenet_to_xy_many`).
    pub fn lookup(&self, station: f64) -> (P2, P2, f64) {
        let index = station / self.ds;
        let lower = (index.floor().max(0.0) as usize).min(self.xy.len() - 2);
        let w = index - lower as f64;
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

    /// The point at `(station, offset)` and the tangent there.
    pub fn frenet_to_xy(&self, station: f64, offset: f64) -> (P2, P2) {
        let (p, t, _) = self.lookup(station);
        ([p[0] - offset * t[1], p[1] + offset * t[0]], t)
    }

    /// Station and signed offset (left positive) of a point
    /// (`project_to_frenet`).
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
        let mut pick = (f64::INFINITY, 0usize, 0.0f64, [0.0, 0.0]);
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
            let lo = if c == 0 { f64::NEG_INFINITY } else { 0.0 };
            let hi = if c == last { f64::INFINITY } else { 1.0 };
            f = f.clamp(lo, hi);
            let foot = [base[0] + f * seg[0], base[1] + f * seg[1]];
            let r = sub(point, foot);
            let d2 = r[0] * r[0] + r[1] * r[1];
            // Ties go to the later candidate, as upstream's `<=`.
            if d2 <= pick.0 {
                pick = (d2, c, f, r);
            }
        }
        let (_, index, weight, residual) = pick;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offset_is_positive_to_the_left() {
        let t = RouteTable::build(&[[0.0, 0.0], [50.0, 0.0]], 1.0, 60.0, 0.0).unwrap();
        let (s, d) = t.project([10.0, 2.0]);
        assert!((s - 10.0).abs() < 1e-9);
        assert!((d - 2.0).abs() < 1e-9);
        let (p, _) = t.frenet_to_xy(10.0, 2.0);
        assert!((p[0] - 10.0).abs() < 1e-9 && (p[1] - 2.0).abs() < 1e-9);
        // Extrapolated past the published end.
        let (p, _) = t.frenet_to_xy(70.0, 0.0);
        assert!((p[0] - 70.0).abs() < 1e-6);
    }

    #[test]
    fn behind_reaches_back_over_the_ego() {
        let t = RouteTable::build(&[[0.0, 0.0], [50.0, 0.0]], 1.0, 60.0, 2.5).unwrap();
        assert_eq!(t.route_start_m, 4.0);
        let (s, _) = t.project([0.0, 0.0]);
        assert!((s - 4.0).abs() < 1e-9);
    }

    #[test]
    fn curvature_of_a_circle() {
        let r = 20.0;
        let pts: Vec<P2> = (0..=60)
            .map(|i| {
                let a = i as f64 * 0.02;
                [r * a.sin(), r * (1.0 - a.cos())]
            })
            .collect();
        let t = RouteTable::build(&pts, 1.0, 20.0, 0.0).unwrap();
        assert!(
            (t.curvature[10] - 1.0 / r).abs() < 1e-3,
            "{}",
            t.curvature[10]
        );
    }
}
