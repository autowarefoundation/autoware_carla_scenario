//! JSON for numbers that may be infinite.
//!
//! JSON has no infinity, and the driver's data does: no stop line is a stop
//! station of `+inf`, no lead vehicle a lead station of `+inf`. Such a number
//! is written as the string `"inf"` (or `"-inf"`, `"nan"`), and read back from
//! that string or from a plain number. Use with `#[serde(with = "...")]`.

use serde::de::{self, Deserializer, Visitor};
use serde::ser::Serializer;
use serde::{Deserialize, Serialize};

/// The JSON value of one number.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(untagged)]
enum Repr {
    Number(f64),
    Text(&'static str),
}

fn to_repr(value: f64) -> Repr {
    if value.is_finite() {
        Repr::Number(value)
    } else if value.is_nan() {
        Repr::Text("nan")
    } else if value > 0.0 {
        Repr::Text("inf")
    } else {
        Repr::Text("-inf")
    }
}

fn parse<E: de::Error>(text: &str) -> Result<f64, E> {
    match text.to_ascii_lowercase().as_str() {
        "inf" | "+inf" | "infinity" | "+infinity" => Ok(f64::INFINITY),
        "-inf" | "-infinity" => Ok(f64::NEG_INFINITY),
        "nan" => Ok(f64::NAN),
        other => Err(E::custom(format!(
            "expected a number, \"inf\", \"-inf\" or \"nan\", got {other:?}"
        ))),
    }
}

struct NumberVisitor;

impl Visitor<'_> for NumberVisitor {
    type Value = f64;

    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("a number or one of \"inf\", \"-inf\", \"nan\"")
    }

    fn visit_f64<E: de::Error>(self, v: f64) -> Result<f64, E> {
        Ok(v)
    }

    fn visit_i64<E: de::Error>(self, v: i64) -> Result<f64, E> {
        Ok(v as f64)
    }

    fn visit_u64<E: de::Error>(self, v: u64) -> Result<f64, E> {
        Ok(v as f64)
    }

    fn visit_str<E: de::Error>(self, v: &str) -> Result<f64, E> {
        parse(v)
    }
}

/// One number.
pub mod num {
    use super::*;

    pub fn serialize<S: Serializer>(value: &f64, s: S) -> Result<S::Ok, S::Error> {
        to_repr(*value).serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<f64, D::Error> {
        d.deserialize_any(NumberVisitor)
    }
}

/// A number wrapper usable inside containers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct F(pub f64);

impl Serialize for F {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        num::serialize(&self.0, s)
    }
}

impl<'de> Deserialize<'de> for F {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<F, D::Error> {
        num::deserialize(d).map(F)
    }
}

/// A list of numbers.
pub mod vec {
    use super::*;

    pub fn serialize<S: Serializer>(value: &[f64], s: S) -> Result<S::Ok, S::Error> {
        let wrapped: Vec<F> = value.iter().map(|v| F(*v)).collect();
        wrapped.serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<f64>, D::Error> {
        let wrapped: Vec<F> = Vec::deserialize(d)?;
        Ok(wrapped.into_iter().map(|f| f.0).collect())
    }
}

/// An optional number: `null` for none.
pub mod opt {
    use super::*;

    pub fn serialize<S: Serializer>(value: &Option<f64>, s: S) -> Result<S::Ok, S::Error> {
        value.map(F).serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Option<f64>, D::Error> {
        let wrapped: Option<F> = Option::deserialize(d)?;
        Ok(wrapped.map(|f| f.0))
    }
}

/// A map from names to numbers, in order.
pub mod map {
    use super::*;

    pub fn serialize<S: Serializer>(value: &[(String, f64)], s: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let mut m = s.serialize_map(Some(value.len()))?;
        for (k, v) in value {
            m.serialize_entry(k, &F(*v))?;
        }
        m.end()
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<(String, f64)>, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = Vec<(String, f64)>;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a map of names to numbers")
            }
            fn visit_map<A: de::MapAccess<'de>>(self, mut a: A) -> Result<Self::Value, A::Error> {
                let mut out = Vec::new();
                while let Some((k, v)) = a.next_entry::<String, F>()? {
                    out.push((k, v.0));
                }
                Ok(out)
            }
        }
        d.deserialize_map(V)
    }
}

#[cfg(test)]
mod tests {
    use serde::{Deserialize, Serialize};

    #[derive(Debug, PartialEq, Serialize, Deserialize)]
    struct Probe {
        #[serde(with = "super::num")]
        a: f64,
        #[serde(with = "super::vec")]
        b: Vec<f64>,
        #[serde(with = "super::opt")]
        c: Option<f64>,
    }

    #[test]
    fn infinities_round_trip() {
        let probe = Probe {
            a: f64::INFINITY,
            b: vec![1.5, f64::NEG_INFINITY],
            c: None,
        };
        let text = serde_json::to_string(&probe).unwrap();
        assert_eq!(text, r#"{"a":"inf","b":[1.5,"-inf"],"c":null}"#);
        assert_eq!(serde_json::from_str::<Probe>(&text).unwrap(), probe);
        let read: Probe = serde_json::from_str(r#"{"a":3,"b":[],"c":"Infinity"}"#).unwrap();
        assert_eq!(read.a, 3.0);
        assert_eq!(read.c, Some(f64::INFINITY));
    }
}
