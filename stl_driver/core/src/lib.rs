//! The STL driver's decision core, in Rust.
//!
//! A port of the `stl_driver` Python package's decision path -- its
//! configuration, rules, rollout, perception, optimizer and policy step --
//! that needs neither torch nor STLCG++: plain `f64` arithmetic for sampling
//! and scoring, and forward-mode dual numbers ([`real::Dual`]) for the
//! gradient the optimizer's refinement stage needs. The same code serves a
//! Python binding (PyO3) and the browser (WebAssembly): no threads, no
//! filesystem and no wall clock on the decision path.
//!
//! The entry point is [`policy::StlDriver`]: one [`policy::StepInput`] in,
//! one [`policy::StepOutput`] out, the driver's memory between steps kept
//! inside it. See `README.md` for the module map and what differs from the
//! Python implementation.

// Ported from array code that indexes several arrays by the same step or
// actor; iterator chains over three of them at once read worse than that.
#![allow(clippy::needless_range_loop)]

pub mod config;
pub mod crosswalk;
pub mod fallback;
pub mod frenet;
pub mod geometry;
pub mod hook;
pub mod jsonf;
pub mod keep_lateral;
pub mod lane_geometry;
pub mod oncoming;
pub mod optimizer;
pub mod passing;
pub mod perception;
pub mod policy;
pub mod real;
pub mod road;
pub mod road_users;
pub mod rollout;
pub mod rules;
pub mod ruleset;
pub mod signalling;
pub mod signals;
pub mod sobol;
pub mod speed_limit;
pub mod steering;
pub mod stl;
pub mod stop_sign;
pub mod turning;

use std::fmt;

pub use config::{config_from_value, StlDriverConfig};
pub use policy::{StepInput, StepOutput, StlDriver};
pub use real::{Dual, Real};

/// Every error this crate reports: a message, worded as the Python
/// implementation words the same refusal wherever there is one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error(pub String);

impl Error {
    pub fn new(message: impl Into<String>) -> Error {
        Error(message.into())
    }

    pub fn message(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}
