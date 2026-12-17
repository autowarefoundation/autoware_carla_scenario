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
#[allow(clippy::too_many_arguments)]
pub fn offsets_on_road(
    route: &[[f64; 3]],
    anchor: &Pose,
    offsets: &[f64],
    road: &mut dyn RoadMap,
    half_width_m: f64,
    margin_m: f64,
    reach_m: f64,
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
    let (left, right) = road.drivable_extent(&points_local, &headings_local, reach_m)?;
    let room = half_width_m + margin_m;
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
