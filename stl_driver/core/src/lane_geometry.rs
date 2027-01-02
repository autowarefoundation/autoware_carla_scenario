//! The map lookups the Python side asks of every route point each step --
//! which lanelets hold a point, where it is along and across one, which
//! posted-speed lanelet it is in -- done here instead of in numpy, one
//! small array per point.
//!
//! The arithmetic is numpy's, operation for operation and in the same order
//! (`stl_driver.stop_lines._Ring`, `stl_driver.lane_paths._Lane.project`
//! and `_signed_distance`, `stl_driver.policy._EvenOdd` and `_NearestOn`):
//! IEEE-754 doubles give the same results for the same operations, and
//! `hypot`, `sqrt` and `atan2` are the same C library's, so the answers are
//! the same numbers bit for bit (`tests/test_lane_geometry.py` checks them
//! against the numpy code). None of it is on the decision path of
//! [`crate::StlDriver`].

use std::collections::HashMap;

/// The side of a [`BoxGrid`] cell, m (`stop_lines._GRID_CELL_M`).
pub const GRID_CELL_M: f64 = 32.0;
/// A box over more cells than this is tested for every point instead
/// (`stop_lines._GRID_MAX_CELLS`).
pub const GRID_MAX_CELLS: i128 = 4096;

/// `np.clip(x, 0.0, 1.0)`: NaN stays NaN, `-0.0` stays `-0.0`.
#[inline]
fn clip01(x: f64) -> f64 {
    x.clamp(0.0, 1.0)
}

/// `np.argmin`: the first least value, or the first NaN if there is one.
fn argmin(values: impl Iterator<Item = f64>) -> usize {
    let mut best = 0;
    let mut least = f64::INFINITY;
    let mut first = true;
    for (i, v) in values.enumerate() {
        if v.is_nan() {
            return i;
        }
        if first || v < least {
            best = i;
            least = v;
            first = false;
        }
    }
    best
}

/// `a % b` as numpy (and Python) take it for floats: the sign of `b`.
#[inline]
fn floor_mod(a: f64, b: f64) -> f64 {
    let m = a % b;
    if b == 0.0 {
        return m;
    }
    if m != 0.0 {
        if (b < 0.0) != (m < 0.0) {
            m + b
        } else {
            m
        }
    } else {
        0.0_f64.copysign(b)
    }
}

/// Which of a set of boxes (`x0, y0, x1, y1`) hold a point, closed:
/// `stop_lines._BoxGrid`, found the same way, in the same (ascending) order.
#[derive(Clone, Debug, Default)]
pub struct BoxGrid {
    boxes: Vec<[f64; 4]>,
    cells: HashMap<(i64, i64), Vec<usize>>,
    always: Vec<usize>,
}

impl BoxGrid {
    pub fn new(boxes: Vec<[f64; 4]>) -> BoxGrid {
        let mut cells: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
        let mut always = Vec::new();
        for (k, &[x0, y0, x1, y1]) in boxes.iter().enumerate() {
            if ![x0, y0, x1, y1].iter().all(|c| c.is_finite()) {
                always.push(k);
                continue;
            }
            let cell = |v: f64| (v / GRID_CELL_M).floor() as i64;
            let (i0, i1, j0, j1) = (cell(x0), cell(x1), cell(y0), cell(y1));
            let count = (i1 as i128 - i0 as i128 + 1) * (j1 as i128 - j0 as i128 + 1);
            if count > GRID_MAX_CELLS {
                always.push(k);
                continue;
            }
            for i in i0..=i1 {
                for j in j0..=j1 {
                    cells.entry((i, j)).or_default().push(k);
                }
            }
        }
        BoxGrid {
            boxes,
            cells,
            always,
        }
    }

    fn holds(&self, k: usize, x: f64, y: f64) -> bool {
        let [x0, y0, x1, y1] = self.boxes[k];
        x0 <= x && x <= x1 && y0 <= y && y <= y1
    }

    /// The boxes holding `(x, y)`, ascending.
    pub fn holding(&self, x: f64, y: f64) -> Vec<usize> {
        if !(x.is_finite() && y.is_finite()) {
            return (0..self.boxes.len())
                .filter(|&k| self.holds(k, x, y))
                .collect();
        }
        let key = (
            (x / GRID_CELL_M).floor() as i64,
            (y / GRID_CELL_M).floor() as i64,
        );
        let mut found: Vec<usize> = self
            .cells
            .get(&key)
            .map(|cell| {
                cell.iter()
                    .copied()
                    .filter(|&k| self.holds(k, x, y))
                    .collect()
            })
            .unwrap_or_default();
        if !self.always.is_empty() {
            found.extend(self.always.iter().copied().filter(|&k| self.holds(k, x, y)));
            found.sort_unstable();
        }
        found
    }
}

/// A ring (`(N, 2)`), to ask whether a point is strictly inside it:
/// `stop_lines._Ring`.
#[derive(Clone, Debug)]
pub struct Ring {
    ax: Vec<f64>,
    ay: Vec<f64>,
    bx: Vec<f64>,
    by: Vec<f64>,
    vx: Vec<f64>,
    vy: Vec<f64>,
    c2: Vec<f64>,
    e1y: Vec<f64>,
    ex: Vec<f64>,
    ey: Vec<f64>,
}

impl Ring {
    pub fn new(ring: &[[f64; 2]]) -> Ring {
        let n = ring.len();
        let next = |i: usize| ring[(i + 1) % n];
        let prev = |i: usize| ring[(i + n - 1) % n];
        let ax: Vec<f64> = ring.iter().map(|p| p[0]).collect();
        let ay: Vec<f64> = ring.iter().map(|p| p[1]).collect();
        let bx: Vec<f64> = (0..n).map(|i| next(i)[0]).collect();
        let by: Vec<f64> = (0..n).map(|i| next(i)[1]).collect();
        let vx: Vec<f64> = (0..n).map(|i| bx[i] - ax[i]).collect();
        let vy: Vec<f64> = (0..n).map(|i| by[i] - ay[i]).collect();
        let c2 = (0..n).map(|i| vx[i] * vx[i] + vy[i] * vy[i]).collect();
        let e1y = (0..n).map(|i| prev(i)[1]).collect();
        let ex = (0..n).map(|i| prev(i)[0] - ax[i]).collect();
        let ey = (0..n).map(|i| prev(i)[1] - ay[i]).collect();
        Ring {
            ax,
            ay,
            bx,
            by,
            vx,
            vy,
            c2,
            e1y,
            ex,
            ey,
        }
    }

    /// Whether `(x, y)` is inside the ring and not on its boundary.
    pub fn strictly_contains(&self, x: f64, y: f64) -> bool {
        let n = self.ax.len();
        let crosses = |i: usize| (self.ay[i] > y) != (self.e1y[i] > y);
        if !(0..n).any(crosses) {
            return false;
        }
        let count = (0..n)
            .filter(|&i| crosses(i) && x < self.ex[i] * (y - self.ay[i]) / self.ey[i] + self.ax[i])
            .count();
        if count % 2 != 1 {
            return false;
        }
        for i in 0..n {
            let (ax, ay, vx, vy, c2) = (self.ax[i], self.ay[i], self.vx[i], self.vy[i], self.c2[i]);
            let c1 = (x - ax) * vx + (y - ay) * vy;
            let before = c1 <= 0.0;
            let past = c2 <= c1;
            let t = if before || past { 0.0 } else { c1 / c2 };
            let (px, py) = if before {
                (ax, ay)
            } else if past {
                (self.bx[i], self.by[i])
            } else {
                (ax + t * vx, ay + t * vy)
            };
            if (x - px).hypot(y - py) < 1e-12 {
                return false;
            }
        }
        true
    }
}

/// A polyline's segments: where each starts, the vector to where it ends
/// and that vector's squared length (`lane_paths._Segments`).
#[derive(Clone, Debug)]
pub struct Segments {
    starts: Vec<[f64; 2]>,
    steps: Vec<[f64; 2]>,
    length2: Vec<f64>,
}

impl Segments {
    pub fn of(line: &[[f64; 2]]) -> Segments {
        let starts: Vec<[f64; 2]> = line
            .iter()
            .take(line.len().saturating_sub(1))
            .copied()
            .collect();
        let steps: Vec<[f64; 2]> = line
            .windows(2)
            .map(|w| [w[1][0] - w[0][0], w[1][1] - w[0][1]])
            .collect();
        let length2 = steps.iter().map(|d| d[0] * d[0] + d[1] * d[1]).collect();
        Segments {
            starts,
            steps,
            length2,
        }
    }

    /// `einsum("ij,ij->i", p - a, d)[i]`.
    #[inline]
    fn dot(&self, i: usize, p: [f64; 2]) -> f64 {
        let (a, d) = (self.starts[i], self.steps[i]);
        (p[0] - a[0]) * d[0] + (p[1] - a[1]) * d[1]
    }

    /// The distance from `p` to the foot at parameter `t` of segment `i`:
    /// `hypot(*(a + t * d - p).T)[i]`.
    #[inline]
    fn foot_distance(&self, i: usize, t: f64, p: [f64; 2]) -> f64 {
        let (a, d) = (self.starts[i], self.steps[i]);
        (a[0] + t * d[0] - p[0]).hypot(a[1] + t * d[1] - p[1])
    }
}

/// How far `p` is from the polyline `line`, positive to its left
/// (`lane_paths._signed_distance`).
pub fn signed_distance(line_len: usize, segments: &Segments, p: [f64; 2]) -> f64 {
    if line_len < 2 {
        return 0.0;
    }
    let l2 = &segments.length2;
    let t: Vec<f64> = (0..l2.len())
        .map(|i| {
            if l2[i] > 0.0 {
                clip01(segments.dot(i, p) / l2[i])
            } else {
                clip01(0.0)
            }
        })
        .collect();
    let i = argmin((0..l2.len()).map(|i| segments.foot_distance(i, t[i], p)));
    let length = l2[i].sqrt();
    if length <= 0.0 {
        return 0.0;
    }
    let (a, d) = (segments.starts[i], segments.steps[i]);
    let away = [p[0] - a[0], p[1] - a[1]];
    (d[0] * away[1] - d[1] * away[0]) / length
}

/// A lanelet's centreline and bounds, as the Python side computed them
/// (`lane_paths._Lane`).
#[derive(Clone, Debug)]
pub struct LaneLines {
    /// The centreline's points, the station of each, and each segment's way.
    points: usize,
    stations: Vec<f64>,
    heading: Vec<f64>,
    centre: Segments,
    left_len: usize,
    left: Segments,
    right_len: usize,
    right: Segments,
}

impl LaneLines {
    pub fn new(
        points: &[[f64; 2]],
        stations: Vec<f64>,
        heading: Vec<f64>,
        left: &[[f64; 2]],
        right: &[[f64; 2]],
    ) -> LaneLines {
        LaneLines {
            points: points.len(),
            stations,
            heading,
            centre: Segments::of(points),
            left_len: left.len(),
            left: Segments::of(left),
            right_len: right.len(),
            right: Segments::of(right),
        }
    }

    /// The centreline's segment nearest `p` and the station of its foot
    /// (`_Lane.project`).
    pub fn project(&self, p: [f64; 2]) -> (usize, f64) {
        let c = &self.centre;
        let l2 = &c.length2;
        let t: Vec<f64> = (0..l2.len())
            .map(|i| {
                let t = clip01(c.dot(i, p) / l2[i]);
                if l2[i] > 0.0 {
                    t
                } else {
                    0.0
                }
            })
            .collect();
        let i = argmin((0..l2.len()).map(|i| c.foot_distance(i, t[i], p)));
        (i, self.stations[i] + t[i] * l2[i].sqrt())
    }

    /// The station of `p`'s foot on the centreline, and how far left of the
    /// middle between the bounds it is (`LanePaths._lateral`).
    pub fn lateral(&self, p: [f64; 2]) -> (f64, f64) {
        let (_, station) = self.project(p);
        let left = signed_distance(self.left_len, &self.left, p);
        let right = signed_distance(self.right_len, &self.right, p);
        (station, 0.5 * (left + right))
    }
}

/// What a point asks of a lane it may be on: answered, or not until the
/// lane's lines are given ([`LaneGeometry::set_lines`]).
#[derive(Clone, Debug, PartialEq)]
pub enum Along {
    /// The lanes holding the point that run its way, each with the station
    /// of its foot.
    Found(Vec<(usize, f64)>),
    /// Lanes strictly holding the point whose lines are not given yet.
    Missing(Vec<usize>),
}

/// The lanelets of a map (`lane_paths.LanePaths`): their outlines up front,
/// their lines as the Python side computes them, on first use.
#[derive(Clone, Debug)]
pub struct LaneGeometry {
    grid: BoxGrid,
    rings: Vec<Ring>,
    lines: Vec<Option<LaneLines>>,
}

impl LaneGeometry {
    /// `outlines[k]` and `boxes[k]` are lane `k`'s.
    pub fn new(outlines: &[Vec<[f64; 2]>], boxes: Vec<[f64; 4]>) -> LaneGeometry {
        LaneGeometry {
            grid: BoxGrid::new(boxes),
            rings: outlines.iter().map(|o| Ring::new(o)).collect(),
            lines: vec![None; outlines.len()],
        }
    }

    pub fn len(&self) -> usize {
        self.rings.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rings.is_empty()
    }

    pub fn set_lines(&mut self, k: usize, lines: LaneLines) {
        self.lines[k] = Some(lines);
    }

    pub fn has_lines(&self, k: usize) -> bool {
        self.lines.get(k).is_some_and(|l| l.is_some())
    }

    /// The lanes `p` is strictly in that run its way, within `tolerance_rad`
    /// of `heading_rad`, each with the station of its foot
    /// (`LanePaths._along`).
    pub fn along(&self, p: [f64; 2], heading_rad: f64, tolerance_rad: f64) -> Along {
        let (x, y) = (p[0], p[1]);
        let mut found = Vec::new();
        let mut missing = Vec::new();
        for k in self.grid.holding(x, y) {
            if !self.rings[k].strictly_contains(x, y) {
                continue;
            }
            let Some(lines) = &self.lines[k] else {
                missing.push(k);
                continue;
            };
            if lines.points < 2 {
                continue;
            }
            let (i, station) = lines.project(p);
            let pi = std::f64::consts::PI;
            let off = (floor_mod(lines.heading[i] - heading_rad + pi, 2.0 * pi) - pi).abs();
            if off <= tolerance_rad {
                found.push((k, station));
            }
        }
        if missing.is_empty() {
            Along::Found(found)
        } else {
            Along::Missing(missing)
        }
    }

    /// [`LaneLines::lateral`] of lane `k`; `None` when its lines are not given.
    pub fn lateral(&self, k: usize, p: [f64; 2]) -> Option<(f64, f64)> {
        self.lines.get(k)?.as_ref().map(|l| l.lateral(p))
    }
}

/// An outline for the even-odd rule, with what it asks worked out once
/// (`policy._EvenOdd`).
#[derive(Clone, Debug)]
pub struct EvenOdd {
    xs: Vec<f64>,
    ys: Vec<f64>,
    yj: Vec<f64>,
    dx: Vec<f64>,
    dy: Vec<f64>,
}

impl EvenOdd {
    /// `previous[i]` is the vertex before `outline[i]` (the outline rolled by one).
    pub fn new(outline: &[[f64; 2]], previous: &[[f64; 2]]) -> EvenOdd {
        EvenOdd {
            xs: outline.iter().map(|p| p[0]).collect(),
            ys: outline.iter().map(|p| p[1]).collect(),
            yj: previous.iter().map(|p| p[1]).collect(),
            dx: outline
                .iter()
                .zip(previous)
                .map(|(p, q)| q[0] - p[0])
                .collect(),
            dy: outline
                .iter()
                .zip(previous)
                .map(|(p, q)| q[1] - p[1])
                .collect(),
        }
    }

    pub fn contains(&self, x: f64, y: f64) -> bool {
        let n = self.xs.len();
        let crosses = |i: usize| (self.ys[i] > y) != (self.yj[i] > y);
        if !(0..n).any(crosses) {
            return false;
        }
        let count = (0..n)
            .filter(|&i| crosses(i) && x < self.dx[i] * (y - self.ys[i]) / self.dy[i] + self.xs[i])
            .count();
        count % 2 == 1
    }
}

/// A polyline to find the nearest point on, and the way each segment runs
/// (`policy._NearestOn`).
#[derive(Clone, Debug)]
pub struct NearestOn {
    segments: Segments,
    ways: Vec<f64>,
}

impl NearestOn {
    /// `ways[i]` is segment `i`'s way, rad, as the Python side reads it.
    pub fn new(line: &[[f64; 2]], ways: Vec<f64>) -> NearestOn {
        NearestOn {
            segments: Segments::of(line),
            ways,
        }
    }

    /// How far `p` is from the line, and the way it runs where it is nearest.
    pub fn nearest(&self, p: [f64; 2]) -> (f64, f64) {
        let c = &self.segments;
        let l2 = &c.length2;
        let distances: Vec<f64> = (0..l2.len())
            .map(|i| {
                let s = clip01(c.dot(i, p) / l2[i]);
                let s = if l2[i] > 0.0 { s } else { 0.0 };
                let (a, d) = (c.starts[i], c.steps[i]);
                let (ex, ey) = (a[0] + s * d[0] - p[0], a[1] + s * d[1] - p[1]);
                (ex * ex + ey * ey).sqrt()
            })
            .collect();
        let k = argmin(distances.iter().copied());
        (distances[k], self.ways[k])
    }
}

/// Outlines to find the ones holding a point in, by the even-odd rule
/// (`policy._Junctions.inside`'s test, and `_SpeedLimits.limit_at`'s).
#[derive(Clone, Debug)]
pub struct EvenOddIndex {
    grid: BoxGrid,
    outlines: Vec<EvenOdd>,
}

impl EvenOddIndex {
    /// `boxes[k]` is `outlines[k]`'s.
    pub fn new(outlines: Vec<EvenOdd>, boxes: Vec<[f64; 4]>) -> EvenOddIndex {
        EvenOddIndex {
            grid: BoxGrid::new(boxes),
            outlines,
        }
    }

    /// The outlines holding `p`, ascending.
    pub fn holding(&self, p: [f64; 2]) -> Vec<usize> {
        let (x, y) = (p[0], p[1]);
        self.grid
            .holding(x, y)
            .into_iter()
            .filter(|&k| self.outlines[k].contains(x, y))
            .collect()
    }

    /// Whether any outline holds `p`.
    pub fn inside(&self, p: [f64; 2]) -> bool {
        let (x, y) = (p[0], p[1]);
        self.grid
            .holding(x, y)
            .into_iter()
            .any(|k| self.outlines[k].contains(x, y))
    }
}

/// The lanelets with a posted speed (`policy._SpeedLimits`).
#[derive(Clone, Debug)]
pub struct SpeedLimitGeometry {
    outlines: EvenOddIndex,
    centres: Vec<NearestOn>,
}

impl SpeedLimitGeometry {
    pub fn new(outlines: Vec<EvenOdd>, centres: Vec<NearestOn>, boxes: Vec<[f64; 4]>) -> Self {
        SpeedLimitGeometry {
            outlines: EvenOddIndex::new(outlines, boxes),
            centres,
        }
    }

    /// The lanelets whose outline holds `p` (even-odd), ascending, each with
    /// `p`'s distance from its centreline and the way that runs there.
    pub fn holding(&self, p: [f64; 2]) -> Vec<(usize, f64, f64)> {
        self.outlines
            .holding(p)
            .into_iter()
            .map(|k| {
                let (distance, way) = self.centres[k].nearest(p);
                (k, distance, way)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clip_keeps_nan_and_negative_zero() {
        assert!(clip01(f64::NAN).is_nan());
        assert!(clip01(-0.0).is_sign_negative());
        assert_eq!(clip01(-1.0), 0.0);
        assert_eq!(clip01(2.0), 1.0);
    }

    #[test]
    fn argmin_takes_the_first_least_or_the_first_nan() {
        assert_eq!(argmin([3.0, 1.0, 1.0].into_iter()), 1);
        assert_eq!(argmin([3.0, f64::NAN, 0.0, f64::NAN].into_iter()), 1);
    }

    #[test]
    fn floor_mod_has_the_divisor_sign() {
        assert_eq!(floor_mod(-1.0, 3.0), 2.0);
        assert_eq!(floor_mod(4.0, 3.0), 1.0);
        assert!(floor_mod(-3.0, 3.0).is_sign_positive());
    }

    #[test]
    fn grid_finds_what_testing_every_box_finds() {
        let boxes = vec![
            [0.0, 0.0, 10.0, 10.0],
            [5.0, 5.0, 100.0, 40.0],
            [f64::NAN, 0.0, 1.0, 1.0],
            [-1e9, -1e9, 1e9, 1e9],
        ];
        let grid = BoxGrid::new(boxes.clone());
        for &(x, y) in &[
            (1.0, 1.0),
            (7.0, 7.0),
            (50.0, 20.0),
            (-5.0, -5.0),
            (10.0, 10.0),
        ] {
            let every: Vec<usize> = (0..boxes.len())
                .filter(|&k| {
                    let [x0, y0, x1, y1] = boxes[k];
                    x0 <= x && x <= x1 && y0 <= y && y <= y1
                })
                .collect();
            assert_eq!(grid.holding(x, y), every, "at {x}, {y}");
        }
    }

    #[test]
    fn a_square_holds_its_inside_not_its_edge() {
        let ring = Ring::new(&[[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]]);
        assert!(ring.strictly_contains(1.0, 1.0));
        assert!(!ring.strictly_contains(2.0, 1.0));
        assert!(!ring.strictly_contains(3.0, 1.0));
        let even_odd = EvenOdd::new(
            &[[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]],
            &[[0.0, 2.0], [0.0, 0.0], [2.0, 0.0], [2.0, 2.0]],
        );
        assert!(even_odd.contains(1.0, 1.0));
        assert!(!even_odd.contains(3.0, 1.0));
    }

    #[test]
    fn a_lane_reads_a_point_along_and_across_it() {
        let centre = [[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]];
        let lines = LaneLines::new(
            &centre,
            vec![0.0, 10.0, 20.0],
            vec![0.0, 0.0],
            &[[0.0, 1.5], [20.0, 1.5]],
            &[[0.0, -1.5], [20.0, -1.5]],
        );
        assert_eq!(lines.project([12.0, 0.5]), (1, 12.0));
        assert_eq!(lines.lateral([12.0, 0.5]), (12.0, 0.5));
        let mut geometry = LaneGeometry::new(
            &[vec![[0.0, 1.5], [20.0, 1.5], [20.0, -1.5], [0.0, -1.5]]],
            vec![[0.0, -1.5, 20.0, 1.5]],
        );
        assert_eq!(
            geometry.along([5.0, 0.0], 0.0, 0.5),
            Along::Missing(vec![0])
        );
        geometry.set_lines(0, lines);
        assert_eq!(
            geometry.along([5.0, 0.0], 0.0, 0.5),
            Along::Found(vec![(0, 5.0)])
        );
        assert_eq!(geometry.along([5.0, 0.0], 3.0, 0.5), Along::Found(vec![]));
        assert_eq!(geometry.along([25.0, 0.0], 0.0, 0.5), Along::Found(vec![]));
    }
}
