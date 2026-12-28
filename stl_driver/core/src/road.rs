//! Keeping a requested lateral offset on the road (`road.py`).
//!
//! The runtime may ask the ego to drive off its route by a lateral offset.
//! With the map, at each route waypoint the offset is cut back to what keeps
//! the vehicle's side inside the road there by how far its box strays
//! outside the box its plan put it in (`limits.ego_tracking_error_m`,
//! measured per vehicle): the box as driven stays on the road. The map
//! itself is the caller's: [`RoadMap`] is what is asked of it.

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

    /// Whether the map can be asked about points off the route and says
    /// where barriers lie ([`RoadMap::barriers_across`]): only then is the
    /// road carried across an unmapped painted area ([`bridge_gaps`]).
    fn can_bridge(&self) -> bool {
        false
    }

    /// Whether a line that parts a road from what is beyond it -- a road
    /// border, a kerb, a fence, a guard rail or a wall -- crosses each
    /// segment from `from[k]` to `to[k]` (the map's frame). A map that
    /// cannot tell has one across every segment.
    fn barriers_across(&mut self, from: &[[f64; 2]], _to: &[[f64; 2]]) -> Result<Vec<bool>, Error> {
        Ok(vec![true; from.len()])
    }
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
/// The road on a side goes on across an unmapped painted area between
/// lanelets, up to `bridge_m` wide and with no barrier across it, to the
/// road beyond ([`bridge_gaps`]): a map can leave such an area between two
/// solid lines where a painted median widens towards a junction, and the
/// road a vehicle in this lane would go round a parked one on -- the
/// oncoming lane -- can lie across one.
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
    let points: Vec<[f64; 2]> = route
        .iter()
        .map(|p| {
            let q = anchor.transform_point(*p);
            [q[0], q[1]]
        })
        .collect();
    let yaw = anchor.yaw();
    let headings: Vec<f64> = headings(&xy).into_iter().map(|h| h + yaw).collect();
    let (mut left, mut right) = road.drivable_extent(&points, &headings, reach_m)?;
    let room = half_width_m + margin_m;
    let bounds = |left: f64, right: f64| ((-(right - room)).min(0.0), (left - room).max(0.0));
    // Only where the road as read cuts an offset back is the map asked again.
    let short: Vec<(usize, f64)> = asked
        .iter()
        .enumerate()
        .filter(|(i, _)| left[*i] > 0.0 || right[*i] > 0.0)
        .filter_map(|(i, a)| {
            let (lower, upper) = bounds(left[i], right[i]);
            if *a > upper {
                Some((i, 1.0))
            } else if *a < lower {
                Some((i, -1.0))
            } else {
                None
            }
        })
        .collect();
    if road.can_bridge() {
        bridge_gaps(
            road, &points, &headings, &short, &mut left, &mut right, reach_m, bridge_m,
        );
    }
    Ok(asked
        .iter()
        .enumerate()
        .map(|(i, a)| {
            if left[i] <= 0.0 && right[i] <= 0.0 {
                *a
            } else {
                let (lower, upper) = bounds(left[i], right[i]);
                a.max(lower).min(upper)
            }
        })
        .collect())
}

/// How far apart across an unmapped area [`bridge_gaps`] looks for road
/// beyond it, m: less than any lane is wide, so none between two looks is
/// missed.
pub const BRIDGE_PROBE_STEP_M: f64 = 1.0;

/// Of the waypoints where the road cuts an offset back, one in this many is
/// probed across ([`bridge_gaps`]); one between two probed neighbours on
/// the same side, at least one of them bridged, takes the nearer of their
/// edges.
pub const BRIDGE_PROBE_EVERY: usize = 2;

/// How far past each end of a bridged gap a barrier is looked for, m: a
/// barrier drawn as the bound of the lanelet on either side is across it.
pub const BRIDGE_BARRIER_OVERLAP_M: f64 = 0.1;

/// The road edges at the `short` waypoints (`(index, side)`, side +1 for
/// `left`, -1 for `right`), carried across an unmapped painted area to the
/// far side of the road beyond it, when that road begins no more than
/// `bridge_m` past the edge and no barrier lies across the area
/// ([`RoadMap::barriers_across`]) (`bridge_gaps`). The map is asked for
/// extents once, at points `BRIDGE_PROBE_STEP_M` apart past each probed
/// edge, the farthest `bridge_m` past it, and for barriers once, across
/// each gap found. An edge with no road so near beyond it, or with a
/// barrier across, and every edge when the map cannot answer, is kept.
#[allow(clippy::too_many_arguments)]
pub fn bridge_gaps(
    road: &mut dyn RoadMap,
    points: &[[f64; 2]],
    headings: &[f64],
    short: &[(usize, f64)],
    left: &mut [f64],
    right: &mut [f64],
    reach_m: f64,
    bridge_m: f64,
) {
    if short.is_empty() || bridge_m.is_nan() || bridge_m <= 0.0 {
        return;
    }
    let edge_of = |left: &[f64], right: &[f64], i: usize, side: f64| {
        if side > 0.0 {
            left[i]
        } else {
            right[i]
        }
    };
    let probed: Vec<usize> = (0..short.len())
        .filter(|p| p % BRIDGE_PROBE_EVERY == 0 || *p == short.len() - 1)
        .collect();
    let n_probes = (bridge_m / BRIDGE_PROBE_STEP_M - 0.5).ceil().max(0.0) as usize + 1;
    let gaps: Vec<f64> = (0..n_probes)
        .map(|j| ((j as f64 + 0.5) * BRIDGE_PROBE_STEP_M).min(bridge_m))
        .collect();
    let normal = |i: usize| [-headings[i].sin(), headings[i].cos()];
    let at = |i: usize, d: f64| {
        let n = normal(i);
        [points[i][0] + d * n[0], points[i][1] + d * n[1]]
    };
    let mut probes = Vec::with_capacity(probed.len() * gaps.len());
    let mut probe_headings = Vec::with_capacity(probes.capacity());
    for p in &probed {
        let (i, side) = short[*p];
        let edge = edge_of(left, right, i, side);
        for gap in &gaps {
            probes.push(at(i, side * (edge + gap)));
            probe_headings.push(headings[i]);
        }
    }
    // A map that cannot answer the second question leaves the first answer.
    let Ok((beyond_left, beyond_right)) = road.drivable_extent(&probes, &probe_headings, reach_m)
    else {
        return;
    };
    if beyond_left.len() != probes.len() || beyond_right.len() != probes.len() {
        return;
    }
    // Each road found beyond an edge: (which probed edge, the edge it would
    // give), and the gap to it, from the edge to its near side.
    let mut found: Vec<(usize, f64)> = Vec::new();
    let (mut from, mut to) = (Vec::new(), Vec::new());
    for (k, p) in probed.iter().enumerate() {
        let (i, side) = short[*p];
        let edge = edge_of(left, right, i, side);
        for (j, gap) in gaps.iter().enumerate() {
            let q = k * gaps.len() + j;
            // Back towards the route, and on away from it.
            let (back, on) = if side > 0.0 {
                (beyond_right[q], beyond_left[q])
            } else {
                (beyond_left[q], beyond_right[q])
            };
            // On no road, or on road that reaches back to the edge: the
            // map's own stretch, which the first answer would have held.
            if (back <= 0.0 && on <= 0.0) || back >= *gap {
                continue;
            }
            found.push((k, (edge + gap + on).min(reach_m)));
            from.push(at(i, side * (edge - BRIDGE_BARRIER_OVERLAP_M)));
            to.push(at(i, side * (edge + gap - back + BRIDGE_BARRIER_OVERLAP_M)));
        }
    }
    if found.is_empty() {
        return;
    }
    let Ok(barred) = road.barriers_across(&from, &to) else {
        return;
    };
    if barred.len() != found.len() {
        return;
    }
    let mut bridged: Vec<Option<f64>> = vec![None; probed.len()];
    for ((k, edge), barred) in found.into_iter().zip(barred) {
        if !barred {
            bridged[k] = Some(bridged[k].map_or(edge, |e: f64| e.max(edge)));
        }
    }
    // One left out between two probed neighbours on the same side, next to
    // it on the route, at least one of them bridged, takes the nearer of
    // their edges: a bridged one's, and the other's as the map gives it.
    // Where the road parts -- the waypoint before still on one wide
    // stretch, which needs no bridge -- the first waypoint on the parted
    // road may be the one left out; holding it to its own lane cut a pass
    // round a vehicle parked there back to nothing, or not, by where the
    // route's waypoints happened to fall.
    let probed_edge = |k: usize, bridged: Option<f64>| {
        let (i, side) = short[probed[k]];
        bridged.unwrap_or_else(|| edge_of(left, right, i, side))
    };
    let mut fills = Vec::new();
    for (k, w) in probed.windows(2).zip(bridged.windows(2)).enumerate() {
        let ([a, b], [ba, bb]) = w else {
            continue;
        };
        if ba.is_none() && bb.is_none() {
            continue;
        }
        let (ea, eb) = (probed_edge(k, *ba), probed_edge(k + 1, *bb));
        if b - a == 2 {
            let (ia, sa) = short[*a];
            let (im, sm) = short[a + 1];
            let (ib, sb) = short[*b];
            if sa == sm && sm == sb && im == ia + 1 && ib == im + 1 {
                fills.push((im, sm, ea.min(eb)));
            }
        }
    }
    let mut set = |i: usize, side: f64, edge: f64| {
        let slot = if side > 0.0 {
            &mut left[i]
        } else {
            &mut right[i]
        };
        *slot = slot.max(edge);
    };
    for (i, side, edge) in fills {
        set(i, side, edge);
    }
    for (p, edge) in probed.iter().zip(&bridged) {
        if let Some(edge) = edge {
            let (i, side) = short[*p];
            set(i, side, *edge);
        }
    }
}
