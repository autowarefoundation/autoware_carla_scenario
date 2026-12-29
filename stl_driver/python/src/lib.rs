//! `stl_driver._core`: the Python binding of `stl-driver-core`.
//!
//! JSON text crosses the boundary in both directions: a step's input and
//! output, configs, rules and formulas are the core's serde types, so the
//! Python side builds dictionaries and `json.dumps` them. Measured, that
//! costs a few hundred microseconds a step against the step's few
//! milliseconds (`tests/test_latency.py`), and it keeps this crate free of
//! a second description of every type.
//!
//! A step releases the GIL: the driver service steps sessions from
//! concurrent gRPC threads, and one session's search must not stall the
//! others. Errors the core reports (a refused config or rule, input that
//! does not parse) are raised as `ValueError`.

use std::sync::Mutex;
use std::time::Instant;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use serde_json::Value;
use stl_driver_core::optimizer::Clock;
use stl_driver_core::passing::PASSING_COLUMNS;
use stl_driver_core::road::RoadMap;
use stl_driver_core::rules::{build_passing_rules, build_rules, build_signalling_rules};
use stl_driver_core::ruleset::{validate_rules as core_validate_rules, Rule};
use stl_driver_core::signalling::SIGNALLING_COLUMNS;
use stl_driver_core::signals::{Signal, DRIVING_COLUMNS};
use stl_driver_core::stl::{smooth, Eval, Formula};
use stl_driver_core::{config_from_value, Error, StepInput, StlDriver, StlDriverConfig};

fn value_error(error: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(error.to_string())
}

fn parse<T: serde::de::DeserializeOwned>(text: &str, what: &str) -> PyResult<T> {
    serde_json::from_str(text).map_err(|e| PyValueError::new_err(format!("{what}: {e}")))
}

fn to_json<T: serde::Serialize>(value: &T) -> PyResult<String> {
    serde_json::to_string(value).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

fn config_of(text: Option<&str>) -> PyResult<StlDriverConfig> {
    match text {
        None => Ok(StlDriverConfig::default()),
        Some(text) => {
            let config: StlDriverConfig = parse(text, "config")?;
            config.validate().map_err(value_error)?;
            Ok(config)
        }
    }
}

fn rules_of(text: Option<&str>, what: &str) -> PyResult<Option<Vec<Rule>>> {
    text.map(|t| parse(t, what)).transpose()
}

/// The column names of a signal: `driving`, `signalling` or `passing`.
fn schema(kind: &str) -> PyResult<&'static [&'static str]> {
    match kind {
        "driving" => Ok(&DRIVING_COLUMNS),
        "signalling" => Ok(&SIGNALLING_COLUMNS),
        "passing" => Ok(&PASSING_COLUMNS),
        other => Err(PyValueError::new_err(format!(
            "no signal {other:?}; one of 'driving', 'signalling', 'passing'"
        ))),
    }
}

// -- configuration -------------------------------------------------------------

/// The default config, as JSON: the single source of every default.
#[pyfunction]
fn config_defaults() -> PyResult<String> {
    to_json(&StlDriverConfig::default())
}

/// `base` (the defaults when `None`) with the settings `mapping` names
/// changed, as JSON; refused with Python's wording (`config_from_mapping`).
#[pyfunction]
#[pyo3(signature = (mapping, base = None))]
fn config_from_mapping(mapping: &str, base: Option<&str>) -> PyResult<String> {
    let mapping: Value = parse(mapping, "mapping")?;
    let base = base.map(|b| config_of(Some(b))).transpose()?;
    let config = config_from_value(&mapping, base.as_ref()).map_err(value_error)?;
    to_json(&config)
}

/// Raise `ValueError` unless `config` (JSON) is a valid config.
#[pyfunction]
fn validate_config(config: &str) -> PyResult<()> {
    config_of(Some(config)).map(|_| ())
}

// -- prediction ----------------------------------------------------------------

/// Where the driver predicts each actor's box over the horizon, as JSON
/// `{"centres": (T, A, 2), "headings": (T, A, 2)}` in the rig frame: the
/// actors (`Actor`s, JSON) as a step reads them, the route (rig frame) and
/// the anchor (`Pose`) as a step's input carries them, under `config`. For
/// measuring the prediction against where the actors went
/// (`tools/measure_errors.py prediction`); a step predicts the same way.
#[pyfunction]
#[pyo3(signature = (config, route, anchor, actors))]
fn predict_actor_boxes(config: &str, route: &str, anchor: &str, actors: &str) -> PyResult<String> {
    let config = config_of(Some(config))?;
    let route: Vec<[f64; 3]> = parse(route, "route")?;
    let anchor: stl_driver_core::geometry::Pose = parse(anchor, "anchor")?;
    let actors: Vec<stl_driver_core::perception::Actor> = parse(actors, "actors")?;
    let (table, _, _) =
        stl_driver_core::policy::locate_ego(&config, &route, None).map_err(value_error)?;
    let (centres, headings) =
        stl_driver_core::perception::predict_actor_boxes(&actors, &anchor, &table, &config);
    to_json(&serde_json::json!({"centres": centres, "headings": headings}))
}

// -- rules ---------------------------------------------------------------------

/// The built-in driving rules for `config` (JSON in, JSON out).
#[pyfunction(name = "build_rules")]
fn py_build_rules(config: &str) -> PyResult<String> {
    to_json(&build_rules(&config_of(Some(config))?).map_err(value_error)?)
}

/// The built-in signalling rules for `config`.
#[pyfunction(name = "build_signalling_rules")]
fn py_build_signalling_rules(config: &str) -> PyResult<String> {
    to_json(&build_signalling_rules(&config_of(Some(config))?).map_err(value_error)?)
}

/// The built-in passing rules for `config`.
#[pyfunction(name = "build_passing_rules")]
fn py_build_passing_rules(config: &str) -> PyResult<String> {
    to_json(&build_passing_rules(&config_of(Some(config))?).map_err(value_error)?)
}

/// The column names of the `driving`, `signalling` or `passing` signal.
#[pyfunction]
fn columns(kind: &str) -> PyResult<Vec<String>> {
    Ok(schema(kind)?.iter().map(|s| s.to_string()).collect())
}

/// Raise `ValueError` for rules (JSON) that do not fit an `n_steps` signal
/// (`validate_rules`).
#[pyfunction]
fn validate_rules(rules: &str, n_steps: usize) -> PyResult<()> {
    let rules: Vec<Rule> = parse(rules, "rules")?;
    core_validate_rules(&rules, n_steps).map_err(value_error)
}

fn resolved(formula: &str, n_cols: usize, kind: Option<&str>) -> PyResult<Formula> {
    let formula: Formula = parse(formula, "formula")?;
    let names: Vec<String> = match kind {
        Some(kind) => schema(kind)?.iter().map(|s| s.to_string()).collect(),
        None => (0..n_cols).map(|i| format!("#{i}")).collect(),
    };
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    formula.resolved(&names).map_err(value_error)
}

fn signal_of(rows: Vec<Vec<f64>>) -> PyResult<Signal<f64>> {
    let n_cols = rows.first().map_or(0, Vec::len);
    if rows.is_empty() || n_cols == 0 || rows.iter().any(|r| r.len() != n_cols) {
        return Err(PyValueError::new_err(
            "a signal is a non-empty [T, D] list of rows of equal length",
        ));
    }
    Ok(Signal::from_rows(&rows))
}

fn eval_of(temperature: Option<f64>) -> PyResult<Eval> {
    match temperature {
        None => Ok(Eval::Exact),
        Some(t) => smooth(t).map_err(value_error),
    }
}

/// A formula's robustness (its trace at `t = 0`) on a `[T, D]` signal;
/// exact, or softmax-smoothed at the inverse `temperature`. `signal_kind`
/// names the schema a formula's named columns are read against.
#[pyfunction]
#[pyo3(signature = (formula, signal, temperature = None, signal_kind = None))]
fn robustness(
    formula: &str,
    signal: Vec<Vec<f64>>,
    temperature: Option<f64>,
    signal_kind: Option<&str>,
) -> PyResult<f64> {
    let signal = signal_of(signal)?;
    let formula = resolved(formula, signal.n_cols, signal_kind)?;
    Ok(formula.robustness(&signal, eval_of(temperature)?))
}

/// A formula's robustness trace, one value per row of the signal.
#[pyfunction]
#[pyo3(signature = (formula, signal, temperature = None, signal_kind = None))]
fn trace(
    formula: &str,
    signal: Vec<Vec<f64>>,
    temperature: Option<f64>,
    signal_kind: Option<&str>,
) -> PyResult<Vec<f64>> {
    let signal = signal_of(signal)?;
    let formula = resolved(formula, signal.n_cols, signal_kind)?;
    Ok(formula.trace(&signal, eval_of(temperature)?))
}

// -- the driver ----------------------------------------------------------------

/// Wall-clock time, so the solve is timed and a time budget can apply.
struct WallClock(Instant);

impl Clock for WallClock {
    fn now_s(&mut self) -> f64 {
        self.0.elapsed().as_secs_f64()
    }
}

/// The map, asked through a Python callable `road(points, headings,
/// reach_m) -> (left, right)`. A `ValueError` from it is the map saying it
/// cannot tell (the core then drives offsets as asked for the rest of the
/// session); any other exception is kept and raised once the step is over.
struct PyRoad {
    callable: Py<PyAny>,
    /// Whether `callable` has a true `can_bridge` and a
    /// `barriers_across(from, to)`: only then is the road carried across an
    /// unmapped painted area.
    bridges: bool,
    raised: Option<PyErr>,
}

impl PyRoad {
    /// The answer of a call to the map, `Ok` or an error the core can carry;
    /// an exception other than `ValueError` is kept to be raised after the
    /// step.
    fn answer<T>(&mut self, py: Python<'_>, answer: PyResult<T>) -> Result<T, Error> {
        match answer {
            Ok(value) => Ok(value),
            Err(error) if error.is_instance_of::<PyValueError>(py) => {
                Err(Error::new(error.to_string()))
            }
            Err(error) => {
                let message = error.to_string();
                self.raised = Some(error);
                Err(Error::new(message))
            }
        }
    }
}

impl RoadMap for PyRoad {
    fn drivable_extent(
        &mut self,
        points: &[[f64; 2]],
        headings: &[f64],
        reach_m: f64,
    ) -> Result<(Vec<f64>, Vec<f64>), Error> {
        Python::attach(|py| {
            let answer = self
                .callable
                .call1(py, (points.to_vec(), headings.to_vec(), reach_m))
                .and_then(|v| v.extract::<(Vec<f64>, Vec<f64>)>(py));
            let (left, right) = self.answer(py, answer)?;
            if left.len() != points.len() || right.len() != points.len() {
                return Err(Error::new(format!(
                    "the map answered {} and {} extents for {} points",
                    left.len(),
                    right.len(),
                    points.len()
                )));
            }
            Ok((left, right))
        })
    }

    fn can_bridge(&self) -> bool {
        self.bridges
    }

    fn barriers_across(&mut self, from: &[[f64; 2]], to: &[[f64; 2]]) -> Result<Vec<bool>, Error> {
        Python::attach(|py| {
            let answer = self
                .callable
                .call_method1(py, "barriers_across", (from.to_vec(), to.to_vec()))
                .and_then(|v| v.extract::<Vec<bool>>(py));
            let barred = self.answer(py, answer)?;
            if barred.len() != from.len() {
                return Err(Error::new(format!(
                    "the map answered {} barriers for {} segments",
                    barred.len(),
                    from.len()
                )));
            }
            Ok(barred)
        })
    }
}

/// One session's driver: the core's `StlDriver`, its memory carried between
/// steps. Thread-safe; a step holds it, and releases the GIL, for the step.
#[pyclass(frozen, module = "stl_driver._core")]
struct Driver {
    inner: Mutex<StlDriver>,
}

impl Driver {
    fn lock(&self) -> PyResult<std::sync::MutexGuard<'_, StlDriver>> {
        self.inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("a step of this driver panicked"))
    }
}

#[pymethods]
impl Driver {
    /// A driver for `config` (JSON; the defaults when `None`), with the
    /// built-in rules unless `rules`, `signalling_rules` or `passing_rules`
    /// (JSON lists of rules) replace them. Rules are validated against the
    /// config's horizons.
    #[new]
    #[pyo3(signature = (config = None, rules = None, signalling_rules = None, passing_rules = None))]
    fn new(
        config: Option<&str>,
        rules: Option<&str>,
        signalling_rules: Option<&str>,
        passing_rules: Option<&str>,
    ) -> PyResult<Driver> {
        let mut driver = StlDriver::with_rules(
            config_of(config)?,
            rules_of(rules, "rules")?,
            rules_of(signalling_rules, "signalling_rules")?,
            rules_of(passing_rules, "passing_rules")?,
        )
        .map_err(value_error)?;
        driver.set_clock(Some(Box::new(WallClock(Instant::now()))));
        Ok(Driver {
            inner: Mutex::new(driver),
        })
    }

    /// Raise `ValueError` for what `Driver(...)` refuses but the ego (a
    /// config with no steering or turning bound is let through): a config
    /// that is not one, or rules that do not fit its horizons.
    #[staticmethod]
    #[pyo3(signature = (config = None, rules = None, signalling_rules = None, passing_rules = None))]
    fn check(
        config: Option<&str>,
        rules: Option<&str>,
        signalling_rules: Option<&str>,
        passing_rules: Option<&str>,
    ) -> PyResult<()> {
        StlDriver::check_rules(
            config_of(config)?,
            rules_of(rules, "rules")?,
            rules_of(signalling_rules, "signalling_rules")?,
            rules_of(passing_rules, "passing_rules")?,
        )
        .map_err(value_error)
    }

    /// One policy step: a `StepInput` in, a `StepOutput` out (JSON). With
    /// `road`, a lateral offset is kept on the road it describes; without,
    /// the input's `road_extents` (or nothing) does. The road goes on across
    /// an unmapped painted area only when `road` has a true `can_bridge` and a
    /// `barriers_across(from, to)` that says no barrier lies across it.
    #[pyo3(signature = (input, road = None))]
    fn step(&self, py: Python<'_>, input: &str, road: Option<Py<PyAny>>) -> PyResult<String> {
        let input: StepInput = parse(input, "step input")?;
        let bridges = match &road {
            Some(callable) => {
                let callable = callable.bind(py);
                callable.hasattr("barriers_across")?
                    && callable.hasattr("can_bridge")?
                    && callable.getattr("can_bridge")?.is_truthy()?
            }
            None => false,
        };
        let (output, raised) = py.detach(|| -> PyResult<_> {
            let mut driver = self.lock()?;
            Ok(match road {
                Some(callable) => {
                    let mut map = PyRoad {
                        callable,
                        bridges,
                        raised: None,
                    };
                    let output = driver.step_with_road(&input, Some(&mut map));
                    (output, map.raised)
                }
                None => (driver.step(&input), None),
            })
        })?;
        if let Some(error) = raised {
            return Err(error);
        }
        to_json(&output)
    }

    /// Forget everything carried between steps, as at a session's start.
    fn reset(&self) -> PyResult<()> {
        self.lock()?.reset();
        Ok(())
    }

    /// What is carried between steps (JSON).
    fn memory(&self) -> PyResult<String> {
        to_json(self.lock()?.memory())
    }

    /// Replace what is carried between steps (JSON, as `memory` gives it).
    fn set_memory(&self, memory: &str) -> PyResult<()> {
        let memory = parse(memory, "memory")?;
        *self.lock()?.memory_mut() = memory;
        Ok(())
    }

    /// Whether this session's map has failed to say where the road is.
    #[getter]
    fn road_unreadable(&self) -> PyResult<bool> {
        Ok(self.lock()?.memory().road_unreadable)
    }

    /// The config the driver runs (JSON).
    fn config(&self) -> PyResult<String> {
        to_json(self.lock()?.config())
    }

    /// The driving, signalling or passing rules the driver runs (JSON).
    #[pyo3(signature = (kind = "driving"))]
    fn rules(&self, kind: &str) -> PyResult<String> {
        let driver = self.lock()?;
        let set = match kind {
            "driving" => driver.rules(),
            "signalling" => driver.signalling_rules(),
            "passing" => driver.passing_rules(),
            other => {
                return Err(PyValueError::new_err(format!(
                    "no rules {other:?}; one of 'driving', 'signalling', 'passing'"
                )))
            }
        };
        to_json(&set.rules())
    }
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_class::<Driver>()?;
    m.add_function(wrap_pyfunction!(config_defaults, m)?)?;
    m.add_function(wrap_pyfunction!(config_from_mapping, m)?)?;
    m.add_function(wrap_pyfunction!(validate_config, m)?)?;
    m.add_function(wrap_pyfunction!(predict_actor_boxes, m)?)?;
    m.add_function(wrap_pyfunction!(py_build_rules, m)?)?;
    m.add_function(wrap_pyfunction!(py_build_signalling_rules, m)?)?;
    m.add_function(wrap_pyfunction!(py_build_passing_rules, m)?)?;
    m.add_function(wrap_pyfunction!(columns, m)?)?;
    m.add_function(wrap_pyfunction!(validate_rules, m)?)?;
    m.add_function(wrap_pyfunction!(robustness, m)?)?;
    m.add_function(wrap_pyfunction!(trace, m)?)?;
    Ok(())
}
