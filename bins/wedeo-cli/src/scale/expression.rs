//! Init-time arithmetic used by scale width/height expressions.
use super::bad;
use wedeo::core::Result;

pub(super) fn eval(text: &str, variable: &impl Fn(&str) -> Option<f64>) -> Result<f64> {
    let mut p = Parser {
        s: text.trim().trim_matches('\''),
        variable,
    };
    let v = p.expr(0, 0)?;
    if !p.s.trim().is_empty() {
        return Err(bad("trailing scale expression"));
    }
    Ok(v)
}
struct Parser<'a, F> {
    s: &'a str,
    variable: &'a F,
}
impl<F: Fn(&str) -> Option<f64>> Parser<'_, F> {
    fn take(&mut self, ch: char) -> bool {
        self.s = self.s.trim_start();
        if let Some(rest) = self.s.strip_prefix(ch) {
            self.s = rest;
            true
        } else {
            false
        }
    }
    fn expr(&mut self, min: u8, depth: u8) -> Result<f64> {
        if depth > 32 {
            return Err(bad("scale expression nesting exceeds 32"));
        }
        let mut lhs = if self.take('-') {
            -self.expr(3, depth + 1)?
        } else if self.take('+') {
            self.expr(3, depth + 1)?
        } else if self.take('(') {
            let v = self.expr(0, depth + 1)?;
            if !self.take(')') {
                return Err(bad("missing ')'"));
            }
            v
        } else {
            self.atom(depth)?
        };
        loop {
            self.s = self.s.trim_start();
            let op = self.s.as_bytes().first().copied();
            let priority = match op {
                Some(b'+' | b'-') => 1,
                Some(b'*' | b'/') => 2,
                Some(b'^') => 3,
                _ => break,
            };
            if priority < min {
                break;
            }
            self.s = &self.s[1..];
            let rhs = self.expr(priority + 1, depth + 1)?;
            lhs = match op {
                Some(b'+') => lhs + rhs,
                Some(b'-') => lhs - rhs,
                Some(b'*') => lhs * rhs,
                Some(b'/') => lhs / rhs,
                _ => lhs.powf(rhs),
            };
        }
        Ok(lhs)
    }
    fn atom(&mut self, depth: u8) -> Result<f64> {
        let bytes = self.s.as_bytes();
        if bytes
            .first()
            .is_some_and(|b| b.is_ascii_digit() || *b == b'.')
        {
            let mut end = bytes
                .iter()
                .take_while(|b| b.is_ascii_digit() || **b == b'.')
                .count();
            if matches!(bytes.get(end), Some(b'e' | b'E')) {
                end += 1;
                if matches!(bytes.get(end), Some(b'+' | b'-')) {
                    end += 1;
                }
                end += bytes[end..]
                    .iter()
                    .take_while(|b| b.is_ascii_digit())
                    .count();
            }
            let val = self.s[..end].parse().map_err(|_| bad("invalid number"))?;
            self.s = &self.s[end..];
            return Ok(val);
        }
        let end = bytes
            .iter()
            .take_while(|b| b.is_ascii_alphanumeric() || **b == b'_')
            .count();
        if end == 0 {
            return Err(bad("missing scale expression operand"));
        }
        let (id, rest) = self.s.split_at(end);
        self.s = rest;
        if !self.take('(') {
            return (self.variable)(id)
                .ok_or_else(|| bad(format!("unknown scale variable '{id}'")));
        }
        let mut args = Vec::with_capacity(3);
        loop {
            args.push(self.expr(0, depth + 1)?);
            if self.take(')') {
                break;
            }
            if args.len() == 3 || !self.take(',') {
                return Err(bad("invalid scale function arguments"));
            }
        }
        match (id, args.as_slice()) {
            ("min", [a, b]) => Ok(a.min(*b)),
            ("max", [a, b]) => Ok(a.max(*b)),
            ("floor", [v]) => Ok(v.floor()),
            ("ceil", [v]) => Ok(v.ceil()),
            ("trunc", [v]) => Ok(v.trunc()),
            ("round", [v]) => Ok(v.round()),
            ("abs", [v]) => Ok(v.abs()),
            ("sin", [v]) => Ok(v.sin()),
            ("cos", [v]) => Ok(v.cos()),
            ("isnan", [v]) => Ok(u8::from(v.is_nan()).into()),
            ("sqrt", [v]) => Ok(v.sqrt()),
            ("tan", [v]) => Ok(v.tan()),
            ("exp", [v]) => Ok(v.exp()),
            ("log", [v]) => Ok(v.ln()),
            ("pow", [a, b]) => Ok(a.powf(*b)),
            ("hypot", [a, b]) => Ok(a.hypot(*b)),
            ("between", [v, a, b]) => Ok(f64::from(v >= a && v <= b)),
            ("not", [v]) => Ok(f64::from(*v == 0.0)),
            ("if", [c, a]) => Ok(if *c != 0.0 { *a } else { 0.0 }),
            ("ifnot", [c, a, b]) => Ok(if *c == 0.0 { *a } else { *b }),
            ("mod", [a, b]) => Ok(a - b * (a / b).floor()),
            ("if", [c, a, b]) => Ok(if *c != 0.0 { *a } else { *b }),
            ("lt", [a, b]) => Ok(f64::from(a < b)),
            ("gt", [a, b]) => Ok(f64::from(a > b)),
            ("lte", [a, b]) => Ok(f64::from(a <= b)),
            ("gte", [a, b]) => Ok(f64::from(a >= b)),
            ("eq", [a, b]) => Ok(f64::from(a == b)),
            ("clip", [v, a, b]) if a <= b => Ok(v.clamp(*a, *b)),
            _ => Err(bad(format!("unsupported scale function or arity '{id}'"))),
        }
    }
}
