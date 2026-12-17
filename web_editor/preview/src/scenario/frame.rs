//! The Frame JSON (web_editor/DESIGN.md), CARLA coordinates.

use serde::Serialize;
use std::collections::BTreeMap;

#[derive(Clone, Debug, Serialize)]
pub struct ActorOut {
    pub id: String,
    pub kind: String,
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub yaw: f64,
    pub speed: f64,
    pub length: f64,
    pub width: f64,
    pub spawned: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct LightOut {
    pub id: u32,
    pub x: f64,
    pub y: f64,
    pub state: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct VerdictOut {
    pub result: String,
    pub reason: String,
    pub t: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct Frame {
    pub t: f64,
    pub tick: u64,
    pub actors: Vec<ActorOut>,
    pub lights: Vec<LightOut>,
    pub actions: BTreeMap<String, String>,
    /// Addition: each action's OpenSCENARIO state, as `action_state` reads it.
    pub action_states: BTreeMap<String, String>,
    pub conditions: BTreeMap<String, bool>,
    pub verdict: Option<VerdictOut>,
    pub ego_plan: Vec<[f64; 2]>,
    pub stl: BTreeMap<String, f64>,
    pub unsupported: Vec<String>,
    pub warnings: Vec<String>,
}
