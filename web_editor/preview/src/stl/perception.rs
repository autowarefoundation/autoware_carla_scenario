//! From what is around the ego to the rollout's frozen inputs
//! (`stl_driver/src/stl_driver/perception.py`): the actor forecast, the lead
//! vehicle and the light ahead. Everything here is in the rig frame
//! (origin at the ego's rear axle, x forward, y left).

use super::config::{footprint_discs, StlConfig};
use super::route::{RouteTable, P2};

/// Where a far-off or dropped disc is put (`_PADDING_DISTANCE_M`).
const PADDING_DISTANCE_M: f64 = 1.0e4;

/// Another road user, in the rig frame.
#[derive(Clone, Debug)]
pub struct ActorObs {
    /// Centre of its bounding box.
    pub centre: P2,
    pub velocity: P2,
    /// Heading (rad, rig frame).
    pub yaw: f64,
    pub length: f64,
    pub width: f64,
}

/// Where every other actor is expected to be (`ActorForecast`).
#[derive(Clone, Debug)]
pub struct ActorForecast {
    /// `T x A` disc centres, row-major by time.
    pub centres: Vec<P2>,
    pub radii: Vec<f64>,
    pub lead_station_m: Vec<f64>,
    pub lead_speed_mps: Vec<f64>,
    pub n_actors: usize,
}

struct Boxes {
    /// `T x N` predicted centres and headings.
    centres: Vec<P2>,
    headings: Vec<P2>,
    lengths: Vec<f64>,
    widths: Vec<f64>,
    centres_now: Vec<P2>,
    headings_now: Vec<P2>,
    /// `N x n_discs` offsets along the length.
    disc_offsets: Vec<Vec<f64>>,
}

/// Where each actor's centre will be and which way it will point
/// (`_predict_centres`): along the route where the route describes it, in a
/// straight line otherwise. Returns `T x N` centres and headings.
fn predict_centres(
    actors: &[ActorObs],
    table: &RouteTable,
    times: &[f64],
    config: &StlConfig,
) -> (Vec<P2>, Vec<P2>) {
    let l = &config.limits;
    let n = actors.len();
    let mut centres = vec![[0.0; 2]; times.len() * n];
    let mut headings = vec![[0.0; 2]; times.len() * n];
    for (a, actor) in actors.iter().enumerate() {
        let heading_now = [actor.yaw.cos(), actor.yaw.sin()];
        let (station, offset) = table.project(actor.centre);
        let describable = l.frenet_prediction
            && station > 1e-3
            && station < table.table_length_m() - 1e-3
            && offset.abs() <= l.frenet_prediction_half_width_m;
        if !describable {
            for (t, time) in times.iter().enumerate() {
                centres[t * n + a] = [
                    actor.centre[0] + actor.velocity[0] * time,
                    actor.centre[1] + actor.velocity[1] * time,
                ];
                headings[t * n + a] = heading_now;
            }
            continue;
        }
        let (_, tangent) = table.frenet_to_xy(station, offset);
        let normal = [-tangent[1], tangent[0]];
        let along = actor.velocity[0] * tangent[0] + actor.velocity[1] * tangent[1];
        let across = actor.velocity[0] * normal[0] + actor.velocity[1] * normal[1];
        let decay = l.prediction_lateral_decay_s;
        let moving = along.hypot(across) > 0.1;
        for (t, time) in times.iter().enumerate() {
            let lateral = if decay > 0.0 {
                across * decay * (1.0 - (-time / decay).exp())
            } else {
                across * time
            };
            let (p, road_t) = table.frenet_to_xy(station + along * time, offset + lateral);
            centres[t * n + a] = p;
            let road_n = [-road_t[1], road_t[0]];
            let d = [
                road_t[0] * along + road_n[0] * across,
                road_t[1] * along + road_n[1] * across,
            ];
            let norm = d[0].hypot(d[1]).max(1e-9);
            headings[t * n + a] = if moving {
                [d[0] / norm, d[1] / norm]
            } else {
                heading_now
            };
        }
    }
    (centres, headings)
}

/// The nearest and farthest station each box reaches along the route.
fn box_stations(
    table: &RouteTable,
    centre: P2,
    heading: P2,
    length: f64,
    width: f64,
) -> (f64, f64) {
    let along = [heading[0] * length / 2.0, heading[1] * length / 2.0];
    let across = [-heading[1] * width / 2.0, heading[0] * width / 2.0];
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for (sa, sc) in [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)] {
        let p = [
            centre[0] + sa * along[0] + sc * across[0],
            centre[1] + sa * along[1] + sc * across[1],
        ];
        let (s, _) = table.project(p);
        lo = lo.min(s);
        hi = hi.max(s);
    }
    (lo, hi)
}

/// Predict other actors over the horizon (`forecast_actors`).
pub fn forecast_actors(
    actors: &[ActorObs],
    table: &RouteTable,
    station0_m: f64,
    config: &StlConfig,
    velocity_limit_mps: Option<f64>,
) -> ActorForecast {
    let h = config.horizon;
    let l = &config.limits;
    let n_steps = h.n_steps;
    if actors.is_empty() {
        return ActorForecast {
            centres: vec![],
            radii: vec![],
            lead_station_m: vec![f64::INFINITY; n_steps],
            lead_speed_mps: vec![0.0; n_steps],
            n_actors: 0,
        };
    }
    let times: Vec<f64> = (1..=n_steps).map(|k| k as f64 * h.step_s).collect();
    let lengths: Vec<f64> = actors.iter().map(|a| a.length.max(0.5)).collect();
    let widths: Vec<f64> = actors.iter().map(|a| a.width.max(0.5)).collect();
    let n_discs = lengths
        .iter()
        .zip(&widths)
        .map(|(l_, w)| {
            footprint_discs(*l_, *w, l.footprint_max_inflation_m)
                .0
                .len()
        })
        .max()
        .unwrap_or(1);
    let n = actors.len();
    let disc_offsets: Vec<Vec<f64>> = lengths
        .iter()
        .map(|len| {
            let spacing = len / n_discs as f64;
            (0..n_discs)
                .map(|i| (i as f64 + 0.5) * spacing - len / 2.0)
                .collect()
        })
        .collect();
    let radii_per: Vec<f64> = lengths
        .iter()
        .zip(&widths)
        .map(|(len, w)| (len / n_discs as f64 / 2.0).hypot(w / 2.0))
        .collect();
    let (pc, ph) = predict_centres(actors, table, &times, config);
    let boxes = Boxes {
        centres: pc,
        headings: ph,
        lengths: lengths.clone(),
        widths: widths.clone(),
        centres_now: actors.iter().map(|a| a.centre).collect(),
        headings_now: actors.iter().map(|a| [a.yaw.cos(), a.yaw.sin()]).collect(),
        disc_offsets,
    };
    let n_all = n * n_discs;
    let mut centres = vec![[0.0; 2]; n_steps * n_all];
    let mut radii = Vec::with_capacity(n_all);
    for r in radii_per.iter().take(n) {
        for _ in 0..n_discs {
            radii.push(*r);
        }
    }
    let mut offsets = vec![0.0; n_steps * n_all];
    for t in 0..n_steps {
        for a in 0..n {
            let c = boxes.centres[t * n + a];
            let hd = boxes.headings[t * n + a];
            for d in 0..n_discs {
                let o = boxes.disc_offsets[a][d];
                let p = [c[0] + o * hd[0], c[1] + o * hd[1]];
                centres[t * n_all + a * n_discs + d] = p;
                offsets[t * n_all + a * n_discs + d] = table.project(p).1;
            }
        }
    }
    // Speeds along the route.
    let along: Vec<f64> = actors
        .iter()
        .map(|a| {
            let (s, d) = table.project(a.centre);
            let (_, tg) = table.frenet_to_xy(s, d);
            a.velocity[0] * tg[0] + a.velocity[1] * tg[1]
        })
        .collect();
    let in_lane: Vec<bool> = (0..n_steps * n)
        .map(|i| {
            let (t, a) = (i / n, i % n);
            (0..n_discs)
                .any(|d| offsets[t * n_all + a * n_discs + d].abs() < l.lead_capture_half_width_m)
        })
        .collect();
    let (lead_station, lead_speed) =
        lead_station(&boxes, &in_lane, &along, table, station0_m, config);

    // Drop traffic out of our lane, move what is behind far away, drop what
    // is out of reach (`_drop_traffic_*`).
    let (_, ego_radius) = config.ego_footprint();
    let keep: Vec<bool> = (0..n_all)
        .map(|k| {
            let reach = l.lane_half_width_m + ego_radius + l.collision_margin_m + radii[k];
            let min_offset = (0..n_steps)
                .map(|t| offsets[t * n_all + k].abs())
                .fold(f64::INFINITY, f64::min);
            min_offset <= reach
        })
        .collect();
    let rear_extent = l.ego_rear_axle_to_centre_m - l.ego_length_m / 2.0;
    let threshold = rear_extent - l.collision_margin_m;
    for c in centres.iter_mut() {
        if c[0] < threshold {
            *c = [PADDING_DISTANCE_M, PADDING_DISTANCE_M];
        }
    }
    let reach_limit = config.actor_reach_m(velocity_limit_mps);
    let keep: Vec<bool> = keep
        .iter()
        .enumerate()
        .map(|(k, kept)| {
            *kept
                && (0..n_steps)
                    .map(|t| {
                        let c = centres[t * n_all + k];
                        c[0].hypot(c[1])
                    })
                    .fold(f64::INFINITY, f64::min)
                    <= reach_limit
        })
        .collect();
    let kept: Vec<usize> = (0..n_all).filter(|k| keep[*k]).collect();
    let mut out_centres = Vec::with_capacity(n_steps * kept.len());
    for t in 0..n_steps {
        for &k in &kept {
            out_centres.push(centres[t * n_all + k]);
        }
    }
    ActorForecast {
        centres: out_centres,
        radii: kept.iter().map(|k| radii[*k]).collect(),
        lead_station_m: lead_station,
        lead_speed_mps: lead_speed,
        n_actors: n,
    }
}

/// Rear of the nearest in-lane actor ahead, and its speed, per timestep
/// (`_lead_station`).
fn lead_station(
    boxes: &Boxes,
    in_lane: &[bool],
    along: &[f64],
    table: &RouteTable,
    station0_m: f64,
    config: &StlConfig,
) -> (Vec<f64>, Vec<f64>) {
    let l = &config.limits;
    let n_steps = config.horizon.n_steps;
    let n = boxes.lengths.len();
    let none = (vec![f64::INFINITY; n_steps], vec![0.0; n_steps]);
    let mut followed: Option<(usize, f64)> = None;
    for a in 0..n {
        let (rear, front) = box_stations(
            table,
            boxes.centres_now[a],
            boxes.headings_now[a],
            boxes.lengths[a],
            boxes.widths[a],
        );
        let in_lane_now = boxes.disc_offsets[a].iter().any(|o| {
            let c = boxes.centres_now[a];
            let h = boxes.headings_now[a];
            table.project([c[0] + o * h[0], c[1] + o * h[1]]).1.abs() < l.lead_capture_half_width_m
        });
        let ahead = front > station0_m + l.ego_rear_axle_to_centre_m && in_lane_now;
        if ahead && followed.is_none_or(|(_, r)| rear < r) {
            followed = Some((a, rear));
        }
    }
    let Some((a, _)) = followed else {
        return none;
    };
    let mut lead = Vec::with_capacity(n_steps);
    let mut speed = Vec::with_capacity(n_steps);
    for t in 0..n_steps {
        if in_lane[t * n + a] {
            let (rear, _) = box_stations(
                table,
                boxes.centres[t * n + a],
                boxes.headings[t * n + a],
                boxes.lengths[a],
                boxes.widths[a],
            );
            lead.push(rear);
            speed.push(along[a]);
        } else {
            lead.push(f64::INFINITY);
            speed.push(0.0);
        }
    }
    (lead, speed)
}

/// The light governing the ego, reduced to a station and a gate
/// (`TrafficLight`).
#[derive(Clone, Debug)]
pub struct TrafficLight {
    pub stop_station_m: f64,
    pub active: bool,
    pub margin_m: f64,
    /// Where the line is, in the world frame, to recognise it next step.
    pub line_xy: Option<P2>,
}

impl TrafficLight {
    pub fn inactive() -> TrafficLight {
        TrafficLight {
            stop_station_m: f64::INFINITY,
            active: false,
            margin_m: f64::INFINITY,
            line_xy: None,
        }
    }
}

/// Two sightings this close are the same stop line (`SAME_STOP_LINE_M`).
const SAME_STOP_LINE_M: f64 = 3.0;

/// Where to stop for a red or amber light `distance_m` ahead of the rig
/// origin (`read_traffic_light`).
pub fn read_traffic_light(
    distance_m: Option<f64>,
    line_world: Option<P2>,
    station0_m: f64,
    config: &StlConfig,
    speed_mps: f64,
    accel_mps2: f64,
    previous: Option<&TrafficLight>,
) -> TrafficLight {
    let Some(distance) = distance_m.filter(|d| *d >= 0.0) else {
        return TrafficLight::inactive();
    };
    let l = &config.limits;
    let stoppable = (distance - l.stop_room_m(speed_mps, accel_mps2)).max(0.0);
    let mut margin = l.stop_line_margin_m.min(stoppable);
    if let (Some(p), Some(line)) = (previous, line_world) {
        if p.active
            && p.line_xy
                .is_some_and(|q| (q[0] - line[0]).hypot(q[1] - line[1]) <= SAME_STOP_LINE_M)
        {
            margin = margin.min(p.margin_m);
        }
    }
    TrafficLight {
        stop_station_m: station0_m + (distance - margin).max(0.0),
        active: true,
        margin_m: margin,
        line_xy: line_world,
    }
}

/// `1` for a disc of something standing still off our path (`_standing_aside`).
pub fn standing_aside(
    forecast: &ActorForecast,
    table: &RouteTable,
    station0: f64,
    config: &StlConfig,
) -> Vec<bool> {
    let l = &config.limits;
    let n = forecast.radii.len();
    if n == 0 {
        return vec![];
    }
    let t_last = config.horizon.n_steps - 1;
    (0..n)
        .map(|k| {
            let first = forecast.centres[k];
            let last = forecast.centres[t_last * n + k];
            let still = (last[0] - first[0]).hypot(last[1] - first[1]) < 0.5;
            let (s, d) = table.project(first);
            let clear = d.abs() - forecast.radii[k] > l.ego_width_m / 2.0 + 0.3;
            let behind = s < station0 - l.ego_rear_m();
            still && (clear || behind)
        })
        .collect()
}
