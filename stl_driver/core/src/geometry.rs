//! Rigid transforms (`carla_driver_interface.geometry.Pose`): a translation
//! and a unit quaternion, `(x, y, z, w)`.

use serde::{Deserialize, Serialize};

/// Below this norm a quaternion is the identity, as a default-constructed
/// protobuf message must round-trip to.
const QUAT_NORM_EPSILON: f64 = 1e-12;

/// A rigid transform. Deserialized quaternions are normalised on use; all
/// zeros means the identity.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Pose {
    pub position: [f64; 3],
    pub quat_xyzw: [f64; 4],
}

impl Default for Pose {
    fn default() -> Self {
        Pose::identity()
    }
}

impl Pose {
    pub fn identity() -> Pose {
        Pose {
            position: [0.0; 3],
            quat_xyzw: [0.0, 0.0, 0.0, 1.0],
        }
    }

    /// A pose with a yaw-only rotation (radians, counter-clockwise).
    pub fn from_xyz_yaw(x: f64, y: f64, z: f64, yaw: f64) -> Pose {
        let (s, c) = (yaw / 2.0).sin_cos();
        Pose {
            position: [x, y, z],
            quat_xyzw: [0.0, 0.0, s, c],
        }
    }

    /// The quaternion, normalised (identity when zero).
    fn quat(&self) -> [f64; 4] {
        let q = self.quat_xyzw;
        let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
        if n < QUAT_NORM_EPSILON {
            return [0.0, 0.0, 0.0, 1.0];
        }
        [q[0] / n, q[1] / n, q[2] / n, q[3] / n]
    }

    /// The `3 x 3` rotation matrix, row-major.
    pub fn rotation_matrix(&self) -> [[f64; 3]; 3] {
        let [x, y, z, w] = self.quat();
        [
            [
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y - z * w),
                2.0 * (x * z + y * w),
            ],
            [
                2.0 * (x * y + z * w),
                1.0 - 2.0 * (x * x + z * z),
                2.0 * (y * z - x * w),
            ],
            [
                2.0 * (x * z - y * w),
                2.0 * (y * z + x * w),
                1.0 - 2.0 * (x * x + y * y),
            ],
        ]
    }

    /// The rotation about the z axis, radians (scipy's `as_euler("ZYX")[0]`).
    pub fn yaw(&self) -> f64 {
        let r = self.rotation_matrix();
        r[1][0].atan2(r[0][0])
    }

    /// The rotation applied to a free vector.
    pub fn rotate(&self, v: [f64; 3]) -> [f64; 3] {
        let r = self.rotation_matrix();
        [
            r[0][0] * v[0] + r[0][1] * v[1] + r[0][2] * v[2],
            r[1][0] * v[0] + r[1][1] * v[1] + r[1][2] * v[2],
            r[2][0] * v[0] + r[2][1] * v[1] + r[2][2] * v[2],
        ]
    }

    /// This transform applied to a point.
    pub fn transform_point(&self, p: [f64; 3]) -> [f64; 3] {
        let r = self.rotate(p);
        [
            r[0] + self.position[0],
            r[1] + self.position[1],
            r[2] + self.position[2],
        ]
    }

    /// `self @ other`: `self` applied after `other`.
    pub fn compose(&self, other: &Pose) -> Pose {
        let [x1, y1, z1, w1] = self.quat();
        let [x2, y2, z2, w2] = other.quat();
        let q = [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ];
        Pose {
            position: self.transform_point(other.position),
            quat_xyzw: q,
        }
    }

    pub fn inverse(&self) -> Pose {
        let [x, y, z, w] = self.quat();
        let inverse = Pose {
            position: [0.0; 3],
            quat_xyzw: [-x, -y, -z, w],
        };
        let p = inverse.rotate(self.position);
        Pose {
            position: [-p[0], -p[1], -p[2]],
            quat_xyzw: inverse.quat_xyzw,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pose_and_its_inverse_cancel() {
        let pose = Pose {
            position: [3.0, -2.0, 0.5],
            quat_xyzw: [0.1, -0.2, 0.3, 0.9],
        };
        let p = [1.0, 2.0, 3.0];
        let back = pose.inverse().transform_point(pose.transform_point(p));
        for k in 0..3 {
            assert!((back[k] - p[k]).abs() < 1e-12);
        }
        let yawed = Pose::from_xyz_yaw(0.0, 0.0, 0.0, 0.7);
        assert!((yawed.yaw() - 0.7).abs() < 1e-12);
        assert!((yawed.compose(&yawed).yaw() - 1.4).abs() < 1e-12);
    }
}
