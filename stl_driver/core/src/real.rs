//! Numbers that may carry a gradient.
//!
//! The search differentiates with respect to one thing only: a plan's
//! [`N_PARAMS`](crate::rollout::N_PARAMS) parameters. That is what makes a
//! tensor framework unnecessary. Forward-mode dual numbers carry the six
//! partial derivatives alongside every value, so one evaluation of the
//! rollout, the signal and the smoothed objective at a [`Dual<6>`] gives the
//! objective and its exact gradient together -- what torch's autograd gave
//! the Python policy, without a graph, a tape or a backward pass.
//!
//! The rollout, the signal construction, the robustness semantics and the
//! objective are written once, generic over [`Real`], and run at `f64` where
//! no gradient is wanted (sampling, exact scoring, reporting).
//!
//! The derivative conventions follow torch's where they differ from a
//! textbook's, so that the gradient Adam follows is the one the Python policy
//! followed: a clamp passes the gradient strictly inside its bounds and not
//! on them (as the pinned torch's `clamp` backward does), and `abs` has
//! derivative 0 at 0.

use core::fmt::Debug;
use core::ops::{Add, AddAssign, Div, Mul, Neg, Sub};

/// A scalar the generic code computes with: `f64`, or a dual number.
pub trait Real:
    Copy
    + Debug
    + PartialEq
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + AddAssign
    + Add<f64, Output = Self>
    + Sub<f64, Output = Self>
    + Mul<f64, Output = Self>
    + Div<f64, Output = Self>
    + 'static
{
    /// A constant: no derivative.
    fn cst(value: f64) -> Self;
    /// The value, without its derivative.
    fn v(self) -> f64;
    fn exp(self) -> Self;
    fn tanh(self) -> Self;
    fn sqrt(self) -> Self;
    fn abs(self) -> Self;
    /// `max(self, lo)`. The derivative passes strictly inside only: on the
    /// boundary it is zero, as torch's `clamp` backward gives it (measured
    /// on the pinned torch: `x.clamp(0, 1)` at `x = 0` has gradient 0). It
    /// matters where a station lands exactly on a route-table grid point.
    #[inline]
    fn clamp_min(self, lo: f64) -> Self {
        if self.v() > lo {
            self
        } else {
            Self::cst(self.v().max(lo))
        }
    }
    /// `min(self, hi)`; zero derivative on the boundary, as
    /// [`Real::clamp_min`].
    #[inline]
    fn clamp_max(self, hi: f64) -> Self {
        if self.v() < hi {
            self
        } else {
            Self::cst(self.v().min(hi))
        }
    }
    #[inline]
    fn clamp(self, lo: f64, hi: f64) -> Self {
        self.clamp_min(lo).clamp_max(hi)
    }
    #[inline]
    fn square(self) -> Self {
        self * self
    }
}

impl Real for f64 {
    #[inline]
    fn cst(value: f64) -> Self {
        value
    }
    #[inline]
    fn v(self) -> f64 {
        self
    }
    #[inline]
    fn exp(self) -> Self {
        f64::exp(self)
    }
    #[inline]
    fn tanh(self) -> Self {
        f64::tanh(self)
    }
    #[inline]
    fn sqrt(self) -> Self {
        f64::sqrt(self)
    }
    #[inline]
    fn abs(self) -> Self {
        f64::abs(self)
    }
}

/// A value and its `N` partial derivatives (forward-mode automatic
/// differentiation).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dual<const N: usize> {
    pub v: f64,
    pub d: [f64; N],
}

impl<const N: usize> Dual<N> {
    /// The `index`-th independent variable, at `value`.
    pub fn var(value: f64, index: usize) -> Self {
        let mut d = [0.0; N];
        d[index] = 1.0;
        Dual { v: value, d }
    }

    /// `f(self)` given `f(v)` and `f'(v)`.
    #[inline]
    fn chain(self, value: f64, slope: f64) -> Self {
        let mut d = self.d;
        for x in d.iter_mut() {
            *x *= slope;
        }
        Dual { v: value, d }
    }
}

impl<const N: usize> Add for Dual<N> {
    type Output = Self;
    #[inline]
    fn add(self, o: Self) -> Self {
        let mut d = self.d;
        for (x, y) in d.iter_mut().zip(o.d) {
            *x += y;
        }
        Dual { v: self.v + o.v, d }
    }
}

impl<const N: usize> AddAssign for Dual<N> {
    #[inline]
    fn add_assign(&mut self, o: Self) {
        *self = *self + o;
    }
}

impl<const N: usize> Sub for Dual<N> {
    type Output = Self;
    #[inline]
    fn sub(self, o: Self) -> Self {
        let mut d = self.d;
        for (x, y) in d.iter_mut().zip(o.d) {
            *x -= y;
        }
        Dual { v: self.v - o.v, d }
    }
}

impl<const N: usize> Mul for Dual<N> {
    type Output = Self;
    #[inline]
    fn mul(self, o: Self) -> Self {
        let mut d = [0.0; N];
        for (k, x) in d.iter_mut().enumerate() {
            *x = self.d[k] * o.v + self.v * o.d[k];
        }
        Dual { v: self.v * o.v, d }
    }
}

impl<const N: usize> Div for Dual<N> {
    type Output = Self;
    #[inline]
    fn div(self, o: Self) -> Self {
        let value = self.v / o.v;
        let mut d = [0.0; N];
        for (k, x) in d.iter_mut().enumerate() {
            *x = (self.d[k] - value * o.d[k]) / o.v;
        }
        Dual { v: value, d }
    }
}

impl<const N: usize> Neg for Dual<N> {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        let mut d = self.d;
        for x in d.iter_mut() {
            *x = -*x;
        }
        Dual { v: -self.v, d }
    }
}

impl<const N: usize> Add<f64> for Dual<N> {
    type Output = Self;
    #[inline]
    fn add(self, o: f64) -> Self {
        Dual {
            v: self.v + o,
            d: self.d,
        }
    }
}

impl<const N: usize> Sub<f64> for Dual<N> {
    type Output = Self;
    #[inline]
    fn sub(self, o: f64) -> Self {
        Dual {
            v: self.v - o,
            d: self.d,
        }
    }
}

impl<const N: usize> Mul<f64> for Dual<N> {
    type Output = Self;
    #[inline]
    fn mul(self, o: f64) -> Self {
        self.chain(self.v * o, o)
    }
}

impl<const N: usize> Div<f64> for Dual<N> {
    type Output = Self;
    #[inline]
    fn div(self, o: f64) -> Self {
        self.chain(self.v / o, 1.0 / o)
    }
}

impl<const N: usize> Real for Dual<N> {
    #[inline]
    fn cst(value: f64) -> Self {
        Dual {
            v: value,
            d: [0.0; N],
        }
    }
    #[inline]
    fn v(self) -> f64 {
        self.v
    }
    #[inline]
    fn exp(self) -> Self {
        let e = self.v.exp();
        self.chain(e, e)
    }
    #[inline]
    fn tanh(self) -> Self {
        let t = self.v.tanh();
        self.chain(t, 1.0 - t * t)
    }
    #[inline]
    fn sqrt(self) -> Self {
        let s = self.v.sqrt();
        // The derivative at 0 is infinite; torch reports inf too, and nothing
        // here takes a square root of an exact zero that carries a gradient.
        self.chain(s, 0.5 / s)
    }
    #[inline]
    fn abs(self) -> Self {
        let slope = if self.v > 0.0 {
            1.0
        } else if self.v < 0.0 {
            -1.0
        } else {
            0.0
        };
        self.chain(self.v.abs(), slope)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn numeric(f: impl Fn(f64) -> f64, x: f64) -> f64 {
        let h = 1e-6;
        (f(x + h) - f(x - h)) / (2.0 * h)
    }

    #[test]
    fn derivatives_match_finite_differences() {
        let x = 0.7;
        let d = Dual::<1>::var(x, 0);
        let cases: Vec<(Dual<1>, f64)> = vec![
            (
                d.exp() * d.tanh() / (d + 2.0),
                numeric(|x| x.exp() * x.tanh() / (x + 2.0), x),
            ),
            (d.sqrt() - d * 3.0, numeric(|x| x.sqrt() - 3.0 * x, x)),
            ((-d).abs().square(), numeric(|x| x * x, x)),
        ];
        for (dual, expected) in cases {
            assert!(
                (dual.d[0] - expected).abs() < 1e-6,
                "{dual:?} vs {expected}"
            );
        }
    }

    #[test]
    fn clamps_stop_the_gradient_on_the_boundary_as_torch_does() {
        let d = Dual::<1>::var(1.0, 0);
        assert_eq!(d.clamp_min(1.0).d[0], 0.0);
        assert_eq!(d.clamp_max(1.0).d[0], 0.0);
        assert_eq!(d.clamp(0.0, 1.0).d[0], 0.0);
        assert_eq!(d.clamp(0.0, 2.0).d[0], 1.0);
        assert_eq!(d.clamp_min(1.5).d[0], 0.0);
        assert_eq!(d.clamp_min(1.5).v, 1.5);
        assert_eq!(Dual::<1>::var(0.0, 0).abs().d[0], 0.0);
    }
}
