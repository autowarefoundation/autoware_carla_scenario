//! The input: `PreviewInput` (web_editor/DESIGN.md) and the parts of the
//! `ScenarioDocument` the interpreter reads, taken from its JSON as the
//! framework dumps it (`model_dump(mode="json")`). Unknown fields are ignored;
//! `${...}` expressions are evaluated over the document's parameters first.

use super::expr;
use serde::Deserialize;
use serde_json::{Map, Value};
use std::collections::BTreeMap;

/// One lanelet as the editor sends it: CARLA coordinates.
#[derive(Clone, Debug, Deserialize)]
pub struct LaneletIn {
    pub centerline: Vec<[f64; 2]>,
    #[serde(default)]
    pub left: Vec<[f64; 2]>,
    #[serde(default)]
    pub right: Vec<[f64; 2]>,
    #[serde(default)]
    pub successors: Vec<i64>,
    #[serde(default)]
    pub left_lanelet: Option<i64>,
    #[serde(default)]
    pub right_lanelet: Option<i64>,
    #[serde(default)]
    pub speed_limit_mps: Option<f64>,
    #[serde(default)]
    pub subtype: Option<String>,
    #[serde(default)]
    pub turn_direction: Option<String>,
    /// Optional (an addition to DESIGN.md's shape): the Lanelet2 traffic
    /// light regulatory elements of the lanelet, which `traffic_signal`'s
    /// `lanelet2_traffic_light_ids` name.
    #[serde(default)]
    pub traffic_light_ids: Vec<i64>,
    /// Optional: the stop line of those lights, two points.
    #[serde(default)]
    pub stop_line: Option<Vec<[f64; 2]>>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct PreviewInput {
    pub document: Value,
    pub lanelets: BTreeMap<String, LaneletIn>,
    #[serde(default)]
    pub dt: Option<f64>,
    #[serde(default)]
    pub seed: Option<u64>,
}

/// A condition node (a trigger, an assertion), as the document has it.
#[derive(Clone, Debug)]
pub struct Node {
    pub id: String,
    pub kind: String,
    pub params: Params,
    pub children: Vec<Node>,
}

/// A node's `params`.
#[derive(Clone, Debug, Default)]
pub struct Params(pub Map<String, Value>);

impl Params {
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.0.get(key).filter(|v| !v.is_null())
    }
    pub fn num(&self, key: &str, default: f64) -> f64 {
        self.opt_num(key).unwrap_or(default)
    }
    pub fn opt_num(&self, key: &str) -> Option<f64> {
        self.get(key).and_then(Value::as_f64)
    }
    pub fn str(&self, key: &str, default: &str) -> String {
        self.opt_str(key).unwrap_or_else(|| default.to_string())
    }
    pub fn opt_str(&self, key: &str) -> Option<String> {
        match self.get(key)? {
            Value::String(s) if !s.is_empty() => Some(s.clone()),
            _ => None,
        }
    }
    pub fn bool(&self, key: &str, default: bool) -> bool {
        self.get(key).and_then(Value::as_bool).unwrap_or(default)
    }
    pub fn ints(&self, key: &str) -> Vec<i64> {
        match self.get(key) {
            Some(Value::Array(a)) => a.iter().filter_map(Value::as_i64).collect(),
            Some(v) => v.as_i64().into_iter().collect(),
            None => vec![],
        }
    }
}

#[derive(Clone, Debug)]
pub struct ActionDef {
    pub id: String,
    pub kind: String,
    pub actor: Option<String>,
    pub params: Params,
    pub trigger: Option<Node>,
    pub once: bool,
    pub enabled: bool,
    pub has_advance_conditions: bool,
}

#[derive(Clone, Debug)]
pub struct SpawnDef {
    pub lanelet_id: i64,
    pub s: f64,
    /// Off the centre line, positive to the left.
    pub t: f64,
    /// Radians, anticlockwise from the lane's direction.
    pub heading: f64,
    pub hidden: bool,
}

#[derive(Clone, Debug)]
pub struct EntityDef {
    pub id: String,
    pub kind: String,
    pub vehicle_type: Option<String>,
    /// (length, width), metres.
    pub size: Option<(f64, f64)>,
    pub initial_speed_mps: f64,
    pub spawn: SpawnDef,
    pub goal: Option<(i64, f64)>,
    pub enabled: bool,
}

#[derive(Clone, Debug)]
pub struct Document {
    pub timeout_s: f64,
    pub entities: Vec<EntityDef>,
    pub actions: Vec<ActionDef>,
    pub pass: Vec<Node>,
    pub fail: Vec<Node>,
    pub warnings: Vec<String>,
}

fn as_f64(v: Option<&Value>, default: f64) -> f64 {
    v.and_then(Value::as_f64).unwrap_or(default)
}

fn as_str(v: Option<&Value>) -> Option<String> {
    v.and_then(Value::as_str).map(str::to_string)
}

/// Replaces every `${...}` string that evaluates over `names` by its number;
/// one that does not is left, and named in `unresolved`.
fn resolve_expressions(v: &mut Value, names: &BTreeMap<String, f64>, unresolved: &mut Vec<String>) {
    match v {
        Value::String(s) if expr::is_expression(s) => match expr::evaluate(s, names) {
            Some(x) => {
                if let Some(n) = serde_json::Number::from_f64(x) {
                    *v = Value::Number(n);
                }
            }
            None => unresolved.push(s.clone()),
        },
        Value::Array(a) => a
            .iter_mut()
            .for_each(|x| resolve_expressions(x, names, unresolved)),
        Value::Object(o) => {
            for (k, x) in o.iter_mut() {
                // The lanelet constraints of a search are not simulated.
                if k != "constraints" {
                    resolve_expressions(x, names, unresolved);
                }
            }
        }
        _ => {}
    }
}

pub fn parse_node(v: &Value) -> Result<Node, String> {
    let o = v.as_object().ok_or("a condition node is not an object")?;
    let kind = as_str(o.get("type")).ok_or("a condition node has no type")?;
    let id = as_str(o.get("id")).unwrap_or_else(|| kind.clone());
    let params = Params(
        o.get("params")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default(),
    );
    let children = match o.get("children") {
        Some(Value::Array(a)) => a.iter().map(parse_node).collect::<Result<_, _>>()?,
        _ => vec![],
    };
    Ok(Node {
        id,
        kind,
        params,
        children,
    })
}

fn parse_nodes(v: Option<&Value>) -> Result<Vec<Node>, String> {
    match v {
        Some(Value::Array(a)) => a.iter().map(parse_node).collect(),
        _ => Ok(vec![]),
    }
}

fn parse_entity(v: &Value) -> Result<EntityDef, String> {
    let o = v.as_object().ok_or("an entity is not an object")?;
    let id = as_str(o.get("id")).ok_or("an entity has no id")?;
    let spawn = o.get("spawn").and_then(Value::as_object);
    let sp = |k: &str| spawn.and_then(|s| s.get(k));
    let s = match sp("s") {
        Some(Value::Object(s)) => as_f64(s.get("value"), 0.0),
        other => as_f64(other, 0.0),
    };
    let goal = o
        .get("goal")
        .and_then(Value::as_object)
        .and_then(|g| Some((g.get("lanelet_id")?.as_i64()?, as_f64(g.get("s"), 0.0))));
    let size = o
        .get("size")
        .and_then(Value::as_object)
        .and_then(|s| Some((s.get("length")?.as_f64()?, s.get("width")?.as_f64()?)));
    Ok(EntityDef {
        kind: as_str(o.get("kind")).unwrap_or_else(|| "vehicle".into()),
        vehicle_type: as_str(o.get("vehicle_type")),
        size,
        initial_speed_mps: as_f64(o.get("initial_speed_kmh"), 0.0) / 3.6,
        spawn: SpawnDef {
            lanelet_id: sp("lanelet_id").and_then(Value::as_i64).unwrap_or(0),
            s,
            t: as_f64(sp("t"), 0.0),
            heading: as_f64(sp("heading"), 0.0),
            hidden: sp("hidden").and_then(Value::as_bool).unwrap_or(false),
        },
        goal,
        enabled: o.get("enabled").and_then(Value::as_bool).unwrap_or(true),
        id,
    })
}

fn parse_action(v: &Value) -> Result<ActionDef, String> {
    let o = v.as_object().ok_or("an action is not an object")?;
    let kind = as_str(o.get("type")).ok_or("an action has no type")?;
    Ok(ActionDef {
        id: as_str(o.get("id")).unwrap_or_else(|| kind.clone()),
        actor: as_str(o.get("actor")).filter(|a| !a.is_empty()),
        params: Params(
            o.get("params")
                .and_then(Value::as_object)
                .cloned()
                .unwrap_or_default(),
        ),
        trigger: match o.get("trigger") {
            Some(t) if !t.is_null() => Some(parse_node(t)?),
            _ => None,
        },
        once: o.get("once").and_then(Value::as_bool).unwrap_or(true),
        enabled: o.get("enabled").and_then(Value::as_bool).unwrap_or(true),
        has_advance_conditions: o
            .get("advance_conditions")
            .and_then(Value::as_array)
            .is_some_and(|a| !a.is_empty()),
        kind,
    })
}

impl Document {
    pub fn parse(raw: &Value) -> Result<Document, String> {
        let mut doc = raw.clone();
        let o = doc.as_object().ok_or("the document is not an object")?;
        let mut names = BTreeMap::new();
        if let Some(Value::Array(ps)) = o.get("parameters") {
            for p in ps {
                if let (Some(n), Some(d)) =
                    (p.get("name").and_then(Value::as_str), p.get("default"))
                {
                    names.insert(n.to_string(), d.as_f64().unwrap_or(0.0));
                }
            }
        }
        let mut unresolved = vec![];
        resolve_expressions(&mut doc, &names, &mut unresolved);
        let mut warnings: Vec<String> = unresolved
            .into_iter()
            .map(|e| format!("expression {e} does not evaluate; its field reads as its default"))
            .collect();
        let o = doc.as_object().expect("still an object");
        let entities = match o.get("entities") {
            Some(Value::Array(a)) => a.iter().map(parse_entity).collect::<Result<_, _>>()?,
            _ => vec![],
        };
        let actions = match o.get("actions") {
            Some(Value::Array(a)) => a.iter().map(parse_action).collect::<Result<_, _>>()?,
            _ => vec![],
        };
        let assertions = o.get("assertions").and_then(Value::as_object);
        let pick = |a: &str, b: &str| assertions.and_then(|x| x.get(a).or_else(|| x.get(b)));
        let pass = parse_nodes(pick("pass_conditions", "pass"))?;
        let fail = parse_nodes(pick("fail_conditions", "fail"))?;
        if o.get("route").is_some_and(|r| !r.is_null()) {
            warnings.push(
                "the document's route is not simulated: the ego drives from its spawn to its goal"
                    .into(),
            );
        }
        Ok(Document {
            timeout_s: as_f64(o.get("timeout_seconds"), 30.0),
            entities,
            actions,
            pass,
            fail,
            warnings,
        })
    }
}
