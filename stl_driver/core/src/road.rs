//! Keeping a requested lateral offset on the road (`road.py`).
//!
//! The runtime may ask the ego to drive off its route by a lateral offset.
//! With the map, at each route waypoint the offset is cut back to what keeps
//! the vehicle's side `road_edge_margin_m` inside the road there. The map
//! itself is the caller's: [`RoadMap`] is the one question asked of it.

use crate::geometry::Pose;
use crate::Error;

/// What [`offsets_on_road`] asks of a map (`MapFiles.drivable_extent`):
/// how far the road reaches to the left and to the right of each point,
/// given in the map's (`local`) frame with the heading there. An error means
/// the map cannot say (the policy then drives offsets as asked for the rest
/// of the session).
pub trait RoadMap {
    fn drivable_extent(
        &mut self,
        points: &[[f64; 2]],
        headings: &[f64],
        reach_m: f64,
    ) -> Result<(Vec<f64>, Vec<f64>), Error>;
}

/// Extents computed ahead of time, one per route waypoint, as a step's input
/// may carry them.
pub struct PrecomputedExtents<'a> {
    pub left: &'a [f64],
    pub right: &'a [f64],
}

impl RoadMap for PrecomputedExtents<'_> {
    fn drivable_extent(
        &mut self,
        points: &[[f64; 2]],
        _headings: &[f64],
        _reach_m: f64,
    ) -> Result<(Vec<f64>, Vec<f64>), Error> {
        if self.left.len() != points.len() || self.right.len() != points.len() {
            return Err(Error::new(format!(
                "road extents for {} waypoints, the route has {}",
                self.left.len().min(self.right.len()),
                points.len()
            )));
        }
        Ok((self.left.to_vec(), self.right.to_vec()))
    }
}

/// Each waypoint's heading along the polyline, central where it can be.
fn headings(route_xy: &[[f64; 2]]) -> Vec<f64> {
    let n = route_xy.len();
    (0..n)
        .map(|i| {
            let (a, b) = if i == 0 {
                (0, 1)
            } else if i == n - 1 {
                (n - 2, n - 1)
            } else {
                (i - 1, i + 1)
            };
            (route_xy[b][1] - route_xy[a][1]).atan2(route_xy[b][0] - route_xy[a][0])
        })
        .collect()
}

/// The lateral offset at each waypoint of the route, kept on the road
/// (`offsets_on_road`): `offsets` where the road leaves room for them, else
/// as far as the room goes, never past the route itself. Where the route is
/// on no road the map knows (both extents 0), as asked.
///
/// The road on a side goes on across a strip no lanelet covers, up to
/// `bridge_m` wide, to the road beyond it ([`bridge_gaps`]): a map made from
/// OpenDRIVE leaves such strips where lanes that run side by side part or
/// meet, and the road a vehicle in this lane would go round a parked one on
/// -- the oncoming lane -- can lie across one.
#[allow(clippy::too_many_arguments)]
pub fn offsets_on_road(
    route: &[[f64; 3]],
    anchor: &Pose,
    offsets: &[f64],
    road: &mut dyn RoadMap,
    half_width_m: f64,
    margin_m: f64,
    reach_m: f64,
    bridge_m: f64,
) -> Result<Vec<f64>, Error> {
    let asked = offsets.to_vec();
    if !asked.iter().any(|o| *o != 0.0) || route.len() < 2 {
        return Ok(asked);
    }
    let xy: Vec<[f64; 2]> = route.iter().map(|p| [p[0], p[1]]).collect();
    let points_local: Vec<[f64; 2]> = route
        .iter()
        .map(|p| {
            let q = anchor.transform_point(*p);
            [q[0], q[1]]
        })
        .collect();
    let yaw = anchor.yaw();
    let headings_local: Vec<f64> = headings(&xy).into_iter().map(|h| h + yaw).collect();
    let (mut left, mut right) = road.drivable_extent(&points_local, &headings_local, reach_m)?;
    let room = half_width_m + margin_m;
    // Only where the road as read cuts an offset back is the map asked again.
    let short: Vec<(usize, f64)> = asked
        .iter()
        .enumerate()
        .filter(|(i, _)| left[*i] > 0.0 || right[*i] > 0.0)
        .filter_map(|(i, a)| {
            if *a > (left[i] - room).max(0.0) {
                Some((i, 1.0))
            } else if *a < (-(right[i] - room)).min(0.0) {
                Some((i, -1.0))
            } else {
                None
            }
        })
        .collect();
    let (points, headings): (Vec<[f64; 2]>, Vec<f64>) = short
        .iter()
        .map(|(i, _)| (points_local[*i], headings_local[*i]))
        .unzip();
    let sides: Vec<f64> = short.iter().map(|(_, side)| *side).collect();
    let edges: Vec<f64> = short
        .iter()
        .map(|(i, side)| if *side > 0.0 { left[*i] } else { right[*i] })
        .collect();
    let bridged = bridge_gaps(road, &points, &headings, &sides, &edges, reach_m, bridge_m);
    for ((i, side), edge) in short.iter().zip(bridged) {
        if *side > 0.0 {
            left[*i] = edge;
        } else {
            right[*i] = edge;
        }
    }
    Ok(asked
        .iter()
        .enumerate()
        .map(|(i, a)| {
            let upper = (left[i] - room).max(0.0);
            let lower = (-(right[i] - room)).min(0.0);
            if left[i] <= 0.0 && right[i] <= 0.0 {
                *a
            } else {
                a.max(lower).min(upper)
            }
        })
        .collect())
}

/// How far apart across a strip [`bridge_gaps`] looks for road beyond it, m:
/// less than any lane is wide, so none between two looks is missed.
pub const BRIDGE_PROBE_STEP_M: f64 = 1.0;

/// Each road edge `edges[k]` (m from `points[k]`, to the left for `sides[k]`
/// +1, to the right for -1), carried across a strip no lanelet covers to
/// the far side of the road beyond it, when that road begins no more than
/// `bridge_m` past the edge (`bridge_gaps`). The map is asked once, at
/// points `BRIDGE_PROBE_STEP_M` apart past each edge, the farthest
/// `bridge_m` past it. An edge with no road so near beyond it, and every
/// edge when the map cannot answer, is kept.
pub fn bridge_gaps(
    road: &mut dyn RoadMap,
    points: &[[f64; 2]],
    headings: &[f64],
    sides: &[f64],
    edges: &[f64],
    reach_m: f64,
    bridge_m: f64,
) -> Vec<f64> {
    let mut out = edges.to_vec();
    if points.is_empty() || bridge_m.is_nan() || bridge_m <= 0.0 {
        return out;
    }
    let n_probes = (bridge_m / BRIDGE_PROBE_STEP_M - 0.5).ceil().max(0.0) as usize + 1;
    let gaps: Vec<f64> = (0..n_probes)
        .map(|j| ((j as f64 + 0.5) * BRIDGE_PROBE_STEP_M).min(bridge_m))
        .collect();
    let mut probes = Vec::with_capacity(points.len() * gaps.len());
    let mut probe_headings = Vec::with_capacity(probes.capacity());
    for k in 0..points.len() {
        let normal = [-headings[k].sin(), headings[k].cos()];
        for gap in &gaps {
            let d = sides[k] * (edges[k] + gap);
            probes.push([points[k][0] + d * normal[0], points[k][1] + d * normal[1]]);
            probe_headings.push(headings[k]);
        }
    }
    // A map that cannot answer the second question leaves the first answer.
    let Ok((left, right)) = road.drivable_extent(&probes, &probe_headings, reach_m) else {
        return out;
    };
    if left.len() != probes.len() || right.len() != probes.len() {
        return out;
    }
    for k in 0..points.len() {
        for (j, gap) in gaps.iter().enumerate() {
            let q = k * gaps.len() + j;
            // Back towards the route, and on away from it.
            let (back, on) = if sides[k] > 0.0 {
                (right[q], left[q])
            } else {
                (left[q], right[q])
            };
            // On no road, or on road that reaches back to the edge: the
            // map's own stretch, which the first answer would have held.
            if (back <= 0.0 && on <= 0.0) || back >= *gap {
                continue;
            }
            out[k] = out[k].max((edges[k] + gap + on).min(reach_m));
        }
    }
    out
}
