//! The `${...}` expressions a document may hold where a number goes
//! (`initial_speed_kmh: "${vut_speed}"`), over its `parameters`' defaults:
//! numbers, names, `+ - * /`, `**`, parentheses, unary minus and
//! `min`/`max`/`abs`. Anything else does not evaluate, and the caller warns.

use std::collections::BTreeMap;

/// The value of `text` if it is a whole `${...}` expression that evaluates.
pub fn evaluate(text: &str, names: &BTreeMap<String, f64>) -> Option<f64> {
    let inner = text.trim().strip_prefix("${")?.strip_suffix('}')?;
    let tokens = tokenize(inner)?;
    let mut p = Parser {
        tokens: &tokens,
        at: 0,
        names,
    };
    let v = p.sum()?;
    (p.at == tokens.len() && v.is_finite()).then_some(v)
}

/// Whether `text` is written as an expression at all.
pub fn is_expression(text: &str) -> bool {
    let t = text.trim();
    t.starts_with("${") && t.ends_with('}')
}

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Num(f64),
    Name(String),
    Op(char),
    Pow,
    Comma,
}

fn tokenize(s: &str) -> Option<Vec<Tok>> {
    let chars: Vec<char> = s.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c.is_whitespace() {
            i += 1;
        } else if c.is_ascii_digit() || c == '.' {
            let start = i;
            while i < chars.len()
                && (chars[i].is_ascii_digit()
                    || chars[i] == '.'
                    || chars[i] == 'e'
                    || chars[i] == 'E'
                    || ((chars[i] == '-' || chars[i] == '+')
                        && i > start
                        && (chars[i - 1] == 'e' || chars[i - 1] == 'E')))
            {
                i += 1;
            }
            let text: String = chars[start..i].iter().collect();
            out.push(Tok::Num(text.parse().ok()?));
        } else if c.is_alphabetic() || c == '_' {
            let start = i;
            while i < chars.len()
                && (chars[i].is_alphanumeric() || chars[i] == '_' || chars[i] == '.')
            {
                i += 1;
            }
            out.push(Tok::Name(chars[start..i].iter().collect()));
        } else if c == '*' && chars.get(i + 1) == Some(&'*') {
            out.push(Tok::Pow);
            i += 2;
        } else if "+-*/()".contains(c) {
            out.push(Tok::Op(c));
            i += 1;
        } else if c == ',' {
            out.push(Tok::Comma);
            i += 1;
        } else {
            return None;
        }
    }
    Some(out)
}

struct Parser<'a> {
    tokens: &'a [Tok],
    at: usize,
    names: &'a BTreeMap<String, f64>,
}

impl Parser<'_> {
    fn peek(&self) -> Option<&Tok> {
        self.tokens.get(self.at)
    }

    fn eat(&mut self, t: &Tok) -> bool {
        if self.peek() == Some(t) {
            self.at += 1;
            true
        } else {
            false
        }
    }

    fn sum(&mut self) -> Option<f64> {
        let mut v = self.product()?;
        loop {
            if self.eat(&Tok::Op('+')) {
                v += self.product()?;
            } else if self.eat(&Tok::Op('-')) {
                v -= self.product()?;
            } else {
                return Some(v);
            }
        }
    }

    fn product(&mut self) -> Option<f64> {
        let mut v = self.unary()?;
        loop {
            if self.eat(&Tok::Op('*')) {
                v *= self.unary()?;
            } else if self.eat(&Tok::Op('/')) {
                v /= self.unary()?;
            } else {
                return Some(v);
            }
        }
    }

    fn unary(&mut self) -> Option<f64> {
        if self.eat(&Tok::Op('-')) {
            return Some(-self.unary()?);
        }
        if self.eat(&Tok::Op('+')) {
            return self.unary();
        }
        let base = self.atom()?;
        if self.eat(&Tok::Pow) {
            return Some(base.powf(self.unary()?));
        }
        Some(base)
    }

    fn atom(&mut self) -> Option<f64> {
        match self.peek()?.clone() {
            Tok::Num(v) => {
                self.at += 1;
                Some(v)
            }
            Tok::Op('(') => {
                self.at += 1;
                let v = self.sum()?;
                self.eat(&Tok::Op(')')).then_some(v)
            }
            Tok::Name(name) => {
                self.at += 1;
                if self.eat(&Tok::Op('(')) {
                    let mut args = vec![self.sum()?];
                    while self.eat(&Tok::Comma) {
                        args.push(self.sum()?);
                    }
                    if !self.eat(&Tok::Op(')')) {
                        return None;
                    }
                    return match (name.as_str(), args.as_slice()) {
                        ("abs", [x]) => Some(x.abs()),
                        ("min", [_, ..]) => args.iter().copied().reduce(f64::min),
                        ("max", [_, ..]) => args.iter().copied().reduce(f64::max),
                        _ => None,
                    };
                }
                let key = name.strip_prefix("parameters.").unwrap_or(&name);
                self.names.get(key).copied()
            }
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_evaluates_arithmetic_over_parameters() {
        let mut names = BTreeMap::new();
        names.insert("vut_speed".to_string(), 30.0);
        assert_eq!(evaluate("${vut_speed}", &names), Some(30.0));
        assert_eq!(
            evaluate("${ vut_speed / 3.6 * 2 - 1 }", &names),
            Some(30.0 / 3.6 * 2.0 - 1.0)
        );
        assert_eq!(evaluate("${-(1 + 2) ** 2}", &names), Some(-9.0));
        assert_eq!(evaluate("${max(1, vut_speed, 4)}", &names), Some(30.0));
        assert_eq!(evaluate("${map.no_3d_model_lanelet_ids}", &names), None);
        assert_eq!(evaluate("12", &names), None);
    }
}
