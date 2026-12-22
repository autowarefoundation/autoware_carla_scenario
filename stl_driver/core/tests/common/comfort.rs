//! The plan functions within the comfort envelope, as most tests use them.

use stl_driver_core::frenet::P2;
use stl_driver_core::optimizer;
use stl_driver_core::real::Real;
use stl_driver_core::rollout::{self, Envelope, Params, RolloutInputs, N_PARAMS};
use stl_driver_core::signals::Signal;
use stl_driver_core::StlDriverConfig;

pub fn rollout<R: Real>(
    params: &[R; N_PARAMS],
    inputs: &RolloutInputs,
    config: &StlDriverConfig,
) -> Signal<R> {
    rollout::rollout(params, inputs, config, &Envelope::Comfort.bounds(config))
}

pub fn plan_xy(
    params: &Params,
    inputs: &RolloutInputs,
    config: &StlDriverConfig,
) -> (Vec<P2>, Vec<f64>) {
    rollout::plan_xy(params, inputs, config, &Envelope::Comfort.bounds(config))
}

pub fn plan_xy_paced(
    params: &Params,
    inputs: &RolloutInputs,
    config: &StlDriverConfig,
) -> (Vec<P2>, Vec<f64>) {
    rollout::plan_xy_paced(params, inputs, config, &Envelope::Comfort.bounds(config))
}

pub fn accel_params(accel_mps2: f64, config: &StlDriverConfig, accel0_mps2: f64) -> Params {
    optimizer::accel_params(accel_mps2, &Envelope::Comfort.bounds(config), accel0_mps2)
}
