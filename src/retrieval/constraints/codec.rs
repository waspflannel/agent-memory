use std::fmt;
use super::{
    ComparisonOp, ConstraintRecord, ConstraintSource, Direction, NumericConstraint, Polarity,
};

// ---------------------------------------------------------------------------
// Compact deterministic JSON serialization & parsing (zero external deps)
// ---------------------------------------------------------------------------

pub(super) fn format_number(v: f64) -> String {
    if v == 0.0 {
        return "0".to_owned();
    }
    if v.fract() == 0.0 && v.abs() < 1e15 {
        format!("{}", v as i64)
    } else {
        format!("{v}")
    }
}

fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use fmt::Write;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

pub fn serialize_constraint_json(rec: &ConstraintRecord) -> String {
    let mut out = String::from("{");
    let mut first = true;

    let mut push_key = |out: &mut String, key: &str| {
        if !first {
            out.push(',');
        }
        first = false;
        push_json_str(out, key);
        out.push(':');
    };

    push_key(&mut out, "source");
    push_json_str(&mut out, rec.source.as_str());

    if let Some(op) = rec.operation.as_deref() {
        push_key(&mut out, "operation");
        push_json_str(&mut out, op);
    }
    if let Some(prop) = rec.property.as_deref() {
        push_key(&mut out, "property");
        push_json_str(&mut out, prop);
    }
    if let Some(dir) = rec.direction.as_ref().filter(|d| !d.is_empty()) {
        push_key(&mut out, "direction");
        out.push('{');
        let mut d_first = true;
        if let Some(src) = dir.source.as_deref() {
            push_json_str(&mut out, "from");
            out.push(':');
            push_json_str(&mut out, src);
            d_first = false;
        }
        if let Some(tgt) = dir.target.as_deref() {
            if !d_first {
                out.push(',');
            }
            push_json_str(&mut out, "to");
            out.push(':');
            push_json_str(&mut out, tgt);
        }
        out.push('}');
    }
    if let Some(pol) = rec.polarity {
        push_key(&mut out, "polarity");
        push_json_str(&mut out, pol.as_str());
    }
    if !rec.numeric.is_empty() {
        push_key(&mut out, "numeric");
        out.push('[');
        for (i, item) in rec.numeric.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push('{');
            let mut n_first = true;
            if let Some(op) = item.op {
                push_json_str(&mut out, "op");
                out.push(':');
                push_json_str(&mut out, op.as_str());
                n_first = false;
            }
            if !n_first {
                out.push(',');
            }
            push_json_str(&mut out, "value");
            out.push(':');
            out.push_str(&format_number(item.value));
            if let Some(unit) = item.unit.as_deref() {
                out.push(',');
                push_json_str(&mut out, "unit");
                out.push(':');
                push_json_str(&mut out, unit);
            }
            out.push('}');
        }
        out.push(']');
    }

    out.push('}');
    out
}

struct JsonCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonCursor<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn consume(&mut self, expected: u8) -> bool {
        self.skip_ws();
        if self.bytes.get(self.pos) == Some(&expected) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn parse_string(&mut self) -> Option<String> {
        if !self.consume(b'"') {
            return None;
        }
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            if b == b'"' {
                return Some(out);
            }
            if b == b'\\' {
                if self.pos >= self.bytes.len() {
                    return None;
                }
                let esc = self.bytes[self.pos];
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        if self.pos + 4 > self.bytes.len() {
                            return None;
                        }
                        let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4]).ok()?;
                        let code = u32::from_str_radix(hex, 16).ok()?;
                        out.push(char::from_u32(code)?);
                        self.pos += 4;
                    }
                    _ => return None,
                }
                continue;
            }
            // UTF-8 safe slice decode.
            let start = self.pos - 1;
            let rest = std::str::from_utf8(&self.bytes[start..]).ok()?;
            let ch = rest.chars().next()?;
            out.push(ch);
            self.pos = start + ch.len_utf8();
        }
        None
    }

    fn parse_optional_string(&mut self) -> Option<Option<String>> {
        if self.peek() == Some(b'n') {
            if self.bytes.get(self.pos..self.pos + 4) == Some(b"null") {
                self.pos += 4;
                return Some(None);
            }
            return None;
        }
        self.parse_string().map(Some)
    }

    fn parse_f64(&mut self) -> Option<f64> {
        self.skip_ws();
        let start = self.pos;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b.is_ascii_digit() || matches!(b, b'-' | b'+' | b'.' | b'e' | b'E') {
                self.pos += 1;
            } else {
                break;
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos]).ok()?;
        let val = s.parse::<f64>().ok()?;
        if val.is_finite() { Some(val) } else { None }
    }

    fn skip_value(&mut self) -> Option<()> {
        match self.peek()? {
            b'"' => {
                self.parse_string()?;
                Some(())
            }
            b'{' => {
                self.pos += 1;
                if self.consume(b'}') {
                    return Some(());
                }
                loop {
                    self.parse_string()?;
                    if !self.consume(b':') {
                        return None;
                    }
                    self.skip_value()?;
                    if self.consume(b',') {
                        continue;
                    }
                    return self.consume(b'}').then_some(());
                }
            }
            b'[' => {
                self.pos += 1;
                if self.consume(b']') {
                    return Some(());
                }
                loop {
                    self.skip_value()?;
                    if self.consume(b',') {
                        continue;
                    }
                    return self.consume(b']').then_some(());
                }
            }
            b't' if self.bytes.get(self.pos..self.pos + 4) == Some(b"true") => {
                self.pos += 4;
                Some(())
            }
            b'f' if self.bytes.get(self.pos..self.pos + 5) == Some(b"false") => {
                self.pos += 5;
                Some(())
            }
            b'n' if self.bytes.get(self.pos..self.pos + 4) == Some(b"null") => {
                self.pos += 4;
                Some(())
            }
            _ => {
                self.parse_f64()?;
                Some(())
            }
        }
    }

    fn parse_direction(&mut self) -> Option<Option<Direction>> {
        if self.peek() == Some(b'n') {
            if self.bytes.get(self.pos..self.pos + 4) == Some(b"null") {
                self.pos += 4;
                return Some(None);
            }
            return None;
        }
        if !self.consume(b'{') {
            return None;
        }
        let mut dir = Direction::default();
        if self.consume(b'}') {
            return Some(None);
        }
        loop {
            let key = self.parse_string()?;
            if !self.consume(b':') {
                return None;
            }
            match key.as_str() {
                "from" | "source" => dir.source = self.parse_optional_string()?,
                "to" | "target" => dir.target = self.parse_optional_string()?,
                _ => self.skip_value()?,
            }
            if self.consume(b',') {
                continue;
            }
            if !self.consume(b'}') {
                return None;
            }
            break;
        }
        Some((!dir.is_empty()).then_some(dir))
    }

    fn parse_numeric_item(&mut self) -> Option<NumericConstraint> {
        if !self.consume(b'{') {
            return None;
        }
        let mut op: Option<ComparisonOp> = None;
        let mut value: Option<f64> = None;
        let mut unit: Option<String> = None;
        if self.consume(b'}') {
            return None;
        }
        loop {
            let key = self.parse_string()?;
            if !self.consume(b':') {
                return None;
            }
            match key.as_str() {
                "op" => {
                    if let Some(raw) = self.parse_optional_string()? {
                        op = ComparisonOp::from_str_name(&raw).ok()?;
                    }
                }
                "value" => value = Some(self.parse_f64()?),
                "unit" => unit = self.parse_optional_string()?,
                _ => self.skip_value()?,
            }
            if self.consume(b',') {
                continue;
            }
            if !self.consume(b'}') {
                return None;
            }
            break;
        }
        Some(NumericConstraint {
            op,
            value: value?,
            unit,
        })
    }

    fn parse_numeric_list(&mut self) -> Option<Vec<NumericConstraint>> {
        if self.peek() == Some(b'n') {
            if self.bytes.get(self.pos..self.pos + 4) == Some(b"null") {
                self.pos += 4;
                return Some(Vec::new());
            }
            return None;
        }
        if !self.consume(b'[') {
            return None;
        }
        let mut out = Vec::new();
        if self.consume(b']') {
            return Some(out);
        }
        loop {
            out.push(self.parse_numeric_item()?);
            if self.consume(b',') {
                continue;
            }
            if !self.consume(b']') {
                return None;
            }
            break;
        }
        Some(out)
    }
}

pub fn parse_constraint_operation_json(raw: &str) -> Option<String> {
    if raw.trim().is_empty() {
        return None;
    }
    let mut cur = JsonCursor::new(raw);
    if !cur.consume(b'{') {
        return None;
    }
    if cur.consume(b'}') {
        return None;
    }
    loop {
        let key = cur.parse_string()?;
        if !cur.consume(b':') {
            return None;
        }
        if key == "operation" {
            return cur.parse_optional_string()?;
        }
        cur.skip_value()?;
        if cur.consume(b',') {
            continue;
        }
        if !cur.consume(b'}') {
            return None;
        }
        break;
    }
    None
}

pub fn parse_constraint_json(raw: &str) -> Option<ConstraintRecord> {
    if raw.trim().is_empty() {
        return None;
    }
    let mut cur = JsonCursor::new(raw);
    if !cur.consume(b'{') {
        return None;
    }
    let mut rec = ConstraintRecord::default();
    if cur.consume(b'}') {
        return Some(rec);
    }
    loop {
        let key = cur.parse_string()?;
        if !cur.consume(b':') {
            return None;
        }
        match key.as_str() {
            "source" => {
                if let Some(s) = cur.parse_optional_string()? {
                    rec.source = ConstraintSource::from_str_name(&s)?;
                }
            }
            "operation" => rec.operation = cur.parse_optional_string()?,
            "property" => rec.property = cur.parse_optional_string()?,
            "direction" => rec.direction = cur.parse_direction()?,
            "polarity" => {
                if let Some(s) = cur.parse_optional_string()? {
                    rec.polarity = Polarity::from_str_name(&s).ok()?;
                }
            }
            "numeric" => rec.numeric = cur.parse_numeric_list()?,
            _ => cur.skip_value()?,
        }
        if cur.consume(b',') {
            continue;
        }
        if !cur.consume(b'}') {
            return None;
        }
        break;
    }
    Some(rec)
}
