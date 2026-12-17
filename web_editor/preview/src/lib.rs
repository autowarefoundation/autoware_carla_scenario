//! `acs-preview`: the Scenario Editor's in-browser preview
//! (web_editor/DESIGN.md). mini-carla's world (the `mini-carla` library), the
//! STL driver as the ego (`stl`), and a ScenarioDocument interpreter
//! (`scenario`), behind the wasm-bindgen class `Preview`.

pub mod scenario;
pub mod stl;

pub use mini_carla;
use mini_carla::stream::Streams;
use mini_carla::world::{Kind, World};
use scenario::{PreviewInput, Sim};
use serde::Serialize;
use std::sync::Arc;
use wasm_bindgen::prelude::*;

/// MapGeometry (DESIGN.md): every OpenDRIVE lane and traffic light, CARLA
/// coordinates rounded to the centimetre.
#[derive(Serialize)]
pub struct MapGeometry {
    pub bounds: Bounds,
    pub lanes: Vec<LaneGeometry>,
    pub lights: Vec<LightGeometry>,
}

#[derive(Serialize)]
pub struct Bounds {
    pub min_x: f64,
    pub min_y: f64,
    pub max_x: f64,
    pub max_y: f64,
}

#[derive(Serialize)]
pub struct LaneGeometry {
    /// The lane's index in the network.
    pub id: usize,
    /// Its road's OpenDRIVE id.
    pub road: String,
    /// OpenDRIVE lane type, lower case: "driving", "sidewalk", ...
    pub kind: String,
    /// The junction its road belongs to, if any.
    pub junction: Option<String>,
    /// The centre line and the edges left and right of the direction of
    /// travel, sampled every `OUTLINE_STEP_M`.
    pub center: Vec<[f64; 2]>,
    pub left: Vec<[f64; 2]>,
    pub right: Vec<[f64; 2]>,
}

#[derive(Serialize)]
pub struct LightGeometry {
    pub id: u32,
    pub x: f64,
    pub y: f64,
    pub yaw: f64,
}

/// How far apart `map_geometry` samples a lane.
pub const OUTLINE_STEP_M: f32 = 2.0;

fn cm(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

/// The preview: one map, one loaded scenario at a time.
#[wasm_bindgen]
pub struct Preview {
    world: World,
    /// The first actor id after the map's own (the lights, the signs).
    base_next_id: u32,
    sim: Option<Sim>,
}

impl Preview {
    /// The native constructor (the wasm one throws a JS error instead).
    pub fn from_xodr(xodr_text: &str) -> Result<Preview, String> {
        let mut world = World::new(Arc::new(Streams::default()), 0, None, 1);
        world.load_opendrive(xodr_text, true)?;
        world.settings.synchronous_mode = true;
        world.settings.fixed_delta_seconds = Some(0.05);
        world.take_outbox();
        if world.map.road_count() == 0 {
            return Err("the OpenDRIVE map has no roads".into());
        }
        let base_next_id = world.actors.keys().max().map_or(1, |id| id + 1);
        Ok(Preview {
            world,
            base_next_id,
            sim: None,
        })
    }

    pub fn geometry(&self) -> MapGeometry {
        let mut b = Bounds {
            min_x: f64::INFINITY,
            min_y: f64::INFINITY,
            max_x: f64::NEG_INFINITY,
            max_y: f64::NEG_INFINITY,
        };
        let conv = |v: &[(f64, f64, f64)]| v.iter().map(|p| [cm(p.0), cm(p.1)]).collect::<Vec<_>>();
        let mut lanes = vec![];
        for l in self.world.map.lane_outlines(OUTLINE_STEP_M) {
            for p in l.left.iter().chain(&l.right) {
                b.min_x = b.min_x.min(p.0);
                b.min_y = b.min_y.min(p.1);
                b.max_x = b.max_x.max(p.0);
                b.max_y = b.max_y.max(p.1);
            }
            lanes.push(LaneGeometry {
                id: l.lane,
                road: l.road,
                kind: l.kind.to_lowercase(),
                junction: l.junction,
                center: conv(&l.center),
                left: conv(&l.left),
                right: conv(&l.right),
            });
        }
        let lights = self
            .world
            .actors
            .values()
            .filter(|a| matches!(a.kind, Kind::TrafficLight(_)))
            .map(|a| LightGeometry {
                id: a.id,
                x: cm(a.tf.location.x as f64),
                y: cm(a.tf.location.y as f64),
                yaw: cm(a.tf.rotation.yaw as f64),
            })
            .collect();
        MapGeometry {
            bounds: Bounds {
                min_x: cm(b.min_x),
                min_y: cm(b.min_y),
                max_x: cm(b.max_x),
                max_y: cm(b.max_y),
            },
            lanes,
            lights,
        }
    }

    /// Loads a PreviewInput (JSON); the simulation is at t = 0.
    pub fn load_input(&mut self, input_json: &str) -> Result<(), String> {
        let input: PreviewInput =
            serde_json::from_str(input_json).map_err(|e| format!("invalid PreviewInput: {e}"))?;
        self.sim = None;
        self.sim = Some(Sim::new(&mut self.world, self.base_next_id, input)?);
        Ok(())
    }

    /// Advances `n` ticks (fewer once there is a verdict); the last Frame.
    pub fn step_frame(&mut self, n: u32) -> Result<scenario::Frame, String> {
        let sim = self.sim.as_mut().ok_or("no scenario loaded")?;
        for _ in 0..n {
            if sim.has_verdict() {
                break;
            }
            sim.step(&mut self.world);
        }
        Ok(sim.frame(&self.world))
    }

    /// The current Frame, without advancing.
    pub fn current_frame(&self) -> Result<scenario::Frame, String> {
        let sim = self.sim.as_ref().ok_or("no scenario loaded")?;
        Ok(sim.frame(&self.world))
    }

    pub fn reset_sim(&mut self) {
        if let Some(sim) = self.sim.as_mut() {
            sim.reset(&mut self.world);
        }
    }
}

#[wasm_bindgen]
impl Preview {
    /// Parse an OpenDRIVE map (mini-carla's reader). Throws on a bad map.
    #[wasm_bindgen(constructor)]
    pub fn new(xodr_text: &str) -> Result<Preview, JsError> {
        Preview::from_xodr(xodr_text).map_err(|e| JsError::new(&e))
    }

    /// Road geometry for drawing: JSON MapGeometry.
    pub fn map_geometry(&self) -> String {
        serde_json::to_string(&self.geometry()).unwrap_or_default()
    }

    /// Load a scenario: JSON PreviewInput. Throws a message on error.
    /// Resets the simulation to t=0.
    pub fn load(&mut self, input_json: &str) -> Result<(), JsError> {
        self.load_input(input_json).map_err(|e| JsError::new(&e))
    }

    /// Advance `n` ticks; returns the last Frame as JSON. Stops advancing
    /// once a verdict is reached.
    pub fn step(&mut self, n: u32) -> Result<String, JsError> {
        let f = self.step_frame(n).map_err(|e| JsError::new(&e))?;
        serde_json::to_string(&f).map_err(|e| JsError::new(&e.to_string()))
    }

    /// Back to t=0 with the same input.
    pub fn reset(&mut self) {
        self.reset_sim();
    }
}
