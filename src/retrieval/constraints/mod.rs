//! Structured constraint records, deterministic fallback extraction, and the
//! single unified retrieval verification gate.
//!
//! Zero external dependencies and strictly domain-agnostic. Every field in a
//! [`ConstraintRecord`] stays explicitly unknown (`None` / empty) unless supplied
//! by the host or deterministically extracted from text.

use self::codec::format_number;
use self::extract::{canonicalize_operation_phrase, canonicalize_unit};

pub(super) const MAX_FIELD_LEN: usize = 128;
pub(super) const MAX_OP_LEN: usize = 64;
pub(super) const MAX_UNIT_LEN: usize = 32;
pub(super) const MAX_NUMERIC_ITEMS: usize = 16;

const FNV64_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV64_PRIME: u64 = 0x0000_0100_0000_01b3;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Polarity {
    Do,
    DoNot,
}

impl Polarity {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Do => "do",
            Self::DoNot => "do_not",
        }
    }

    pub fn from_str_name(raw: &str) -> Result<Option<Self>, String> {
        let s = raw.trim().to_ascii_lowercase();
        match s.as_str() {
            "" | "unknown" => Ok(None),
            "do" | "allow" | "positive" | "affirmative" => Ok(Some(Self::Do)),
            "do_not" | "do not" | "don't" | "dont" | "not" | "forbid" | "negative" => {
                Ok(Some(Self::DoNot))
            }
            _ => Err(format!(
                "invalid polarity {raw:?}: expected 'do', 'do_not', or None"
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ComparisonOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

impl ComparisonOp {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Eq => "=",
            Self::Ne => "!=",
            Self::Lt => "<",
            Self::Le => "<=",
            Self::Gt => ">",
            Self::Ge => ">=",
        }
    }

    pub fn from_str_name(raw: &str) -> Result<Option<Self>, String> {
        let s = raw.trim().to_ascii_lowercase();
        match s.as_str() {
            "" | "unknown" => Ok(None),
            "=" | "==" | "eq" => Ok(Some(Self::Eq)),
            "!=" | "<>" | "ne" => Ok(Some(Self::Ne)),
            "<" | "lt" => Ok(Some(Self::Lt)),
            "<=" | "le" | "lte" => Ok(Some(Self::Le)),
            ">" | "gt" => Ok(Some(Self::Gt)),
            ">=" | "ge" | "gte" => Ok(Some(Self::Ge)),
            _ => Err(format!(
                "invalid comparison operator {raw:?}: expected '=', '!=', '<', '<=', '>', '>=', or None"
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ConstraintSource {
    Host,
    #[default]
    Extracted,
}

impl ConstraintSource {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Host => "host",
            Self::Extracted => "extracted",
        }
    }

    pub fn from_str_name(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "host" => Some(Self::Host),
            "extracted" => Some(Self::Extracted),
            _ => None,
        }
    }
}

#[cfg_attr(
    feature = "python",
    pyo3::pyclass(frozen, from_py_object, module = "cortex_memory")
)]
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
pub struct Direction {
    pub source: Option<String>,
    pub target: Option<String>,
}

impl Direction {
    pub fn is_empty(&self) -> bool {
        self.source.is_none() && self.target.is_none()
    }
}

#[cfg_attr(
    feature = "python",
    pyo3::pyclass(frozen, from_py_object, module = "cortex_memory")
)]
#[derive(Debug, Clone, PartialEq)]
pub struct NumericConstraint {
    pub op: Option<ComparisonOp>,
    pub value: f64,
    pub unit: Option<String>,
}

impl NumericConstraint {
    pub fn sign_str(&self) -> &'static str {
        if self.value < 0.0 {
            "negative"
        } else if self.value > 0.0 {
            "positive"
        } else {
            "zero"
        }
    }

    pub fn format_short(&self) -> String {
        let val = format_number(self.value);
        let unit = self.unit.as_deref().unwrap_or("");
        match self.op {
            Some(op) => format!("{} {}{}", op.as_str(), val, unit),
            None => format!("{}{}", val, unit),
        }
    }
}

#[cfg_attr(
    feature = "python",
    pyo3::pyclass(frozen, from_py_object, module = "cortex_memory")
)]
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ConstraintRecord {
    pub operation: Option<String>,
    pub property: Option<String>,
    pub direction: Option<Direction>,
    pub polarity: Option<Polarity>,
    pub numeric: Vec<NumericConstraint>,
    pub source: ConstraintSource,
}

impl ConstraintRecord {
    pub fn is_empty(&self) -> bool {
        self.operation.is_none()
            && self.property.is_none()
            && self.direction.as_ref().is_none_or(Direction::is_empty)
            && self.polarity.is_none()
            && self.numeric.is_empty()
    }

    pub fn is_host_supplied(&self) -> bool {
        self.source == ConstraintSource::Host
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerifyStatus {
    Verified,
    Unverified,
    Mismatch,
}

impl VerifyStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Verified => "verified",
            Self::Unverified => "unverified",
            Self::Mismatch => "mismatch",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifyDecision {
    pub status: VerifyStatus,
    pub reason: Option<String>,
}

impl VerifyDecision {
    pub fn verified() -> Self {
        Self {
            status: VerifyStatus::Verified,
            reason: None,
        }
    }

    pub fn unverified() -> Self {
        Self {
            status: VerifyStatus::Unverified,
            reason: None,
        }
    }

    pub fn mismatch(reason: String) -> Self {
        Self {
            status: VerifyStatus::Mismatch,
            reason: Some(reason),
        }
    }

    pub fn is_mismatch(&self) -> bool {
        self.status == VerifyStatus::Mismatch
    }
}

pub fn hash_constraint_json(raw: &str) -> u64 {
    if raw.is_empty() {
        return 0;
    }
    let mut hash = FNV64_OFFSET_BASIS;
    for &b in raw.as_bytes() {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV64_PRIME);
    }
    if hash == 0 { 1 } else { hash }
}

/// Normalize claim text for empty-result dedup identity:
/// lowercase, collapse whitespace, strip trailing sentence punctuation.
pub fn normalize_claim_text(text: &str) -> String {
    let mut collapsed = collapse_ws_lower(text);
    while collapsed.ends_with(['.', ';', '!', '?', ',']) {
        collapsed.pop();
    }
    collapsed.trim().to_owned()
}

/// Deterministic claim identity fingerprint stored in `ScopeIndex` for dedup.
///
/// When `result` is non-empty, the `result` band already distinguishes competing
/// values, so only `constraint_json` is hashed. When `result` is empty/neutral,
/// the normalized claim text is mixed in so distinct claim values stay separate
/// hits with separate support counts while identical re-observations still merge.
pub fn hash_claim_identity(constraint_json: &str, result: &str, text: &str) -> u64 {
    if !result.trim().is_empty() {
        return hash_constraint_json(constraint_json);
    }
    let norm_text = normalize_claim_text(text);
    if constraint_json.is_empty() && norm_text.is_empty() {
        return 0;
    }
    let mut hash = FNV64_OFFSET_BASIS;
    for &b in constraint_json.as_bytes() {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV64_PRIME);
    }
    hash ^= 0x1f;
    hash = hash.wrapping_mul(FNV64_PRIME);
    for &b in norm_text.as_bytes() {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV64_PRIME);
    }
    if hash == 0 { 1 } else { hash }
}

fn validate_short_text(field: &str, raw: &str, max_len: usize) -> Result<Option<String>, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    if trimmed.len() > max_len {
        return Err(format!(
            "constraint {field} exceeds maximum length of {max_len} bytes"
        ));
    }
    if trimmed.chars().any(char::is_control) {
        return Err(format!(
            "constraint {field} must not contain control characters"
        ));
    }
    let collapsed = collapse_ws_lower(trimmed);
    if collapsed.is_empty() {
        Ok(None)
    } else {
        Ok(Some(collapsed))
    }
}

pub(super) fn collapse_ws_lower(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_space = false;
    for ch in s.trim().chars() {
        if ch.is_whitespace() {
            if !prev_space && !out.is_empty() {
                out.push(' ');
                prev_space = true;
            }
        } else {
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
            prev_space = false;
        }
    }
    out
}

/// Validate and normalize a host-supplied [`ConstraintRecord`]. Unknown (`None`) fields
/// remain explicitly unknown.
pub fn validate_and_normalize_constraint(
    rec: &ConstraintRecord,
) -> Result<ConstraintRecord, String> {
    let operation = match rec.operation.as_deref() {
        Some(raw) => match validate_short_text("operation", raw, MAX_OP_LEN)? {
            Some(clean) => {
                if clean == "unknown" {
                    None
                } else {
                    Some(canonicalize_operation_phrase(&clean).unwrap_or(clean))
                }
            }
            None => None,
        },
        None => None,
    };

    let property = match rec.property.as_deref() {
        Some(raw) => match validate_short_text("property", raw, MAX_FIELD_LEN)? {
            Some(clean) if clean == "unknown" => None,
            other => other,
        },
        None => None,
    };

    let direction = match rec.direction.as_ref() {
        Some(dir) => {
            let source = match dir.source.as_deref() {
                Some(raw) => match validate_short_text("direction.from", raw, MAX_FIELD_LEN)? {
                    Some(clean) if clean == "unknown" => None,
                    other => other,
                },
                None => None,
            };
            let target = match dir.target.as_deref() {
                Some(raw) => match validate_short_text("direction.to", raw, MAX_FIELD_LEN)? {
                    Some(clean) if clean == "unknown" => None,
                    other => other,
                },
                None => None,
            };
            if source.is_none() && target.is_none() {
                None
            } else {
                Some(Direction { source, target })
            }
        }
        None => None,
    };

    if rec.numeric.len() > MAX_NUMERIC_ITEMS {
        return Err(format!(
            "constraint numeric list exceeds maximum of {MAX_NUMERIC_ITEMS} entries"
        ));
    }

    let mut numeric = Vec::with_capacity(rec.numeric.len());
    for item in &rec.numeric {
        if !item.value.is_finite() {
            return Err("constraint numeric value must be finite".to_owned());
        }
        let unit = match item.unit.as_deref() {
            Some(raw) => match validate_short_text("numeric.unit", raw, MAX_UNIT_LEN)? {
                Some(clean) if clean == "unknown" => None,
                Some(clean) => Some(
                    canonicalize_unit(&clean)
                        .map(str::to_owned)
                        .unwrap_or(clean),
                ),
                None => None,
            },
            None => None,
        };
        let value = if item.value == 0.0 { 0.0 } else { item.value };
        numeric.push(NumericConstraint {
            op: item.op,
            value,
            unit,
        });
    }

    Ok(ConstraintRecord {
        operation,
        property,
        direction,
        polarity: rec.polarity,
        numeric,
        source: ConstraintSource::Host,
    })
}

// ---------------------------------------------------------------------------
// Strict negation & operation canonicalization / antonym tables
// ---------------------------------------------------------------------------

mod claims;
mod codec;
mod extract;
mod verify;

pub use claims::{claims_disagree_on_value, structured_empty_result_claims_conflict};
pub use codec::{
    parse_constraint_json, parse_constraint_operation_json, serialize_constraint_json,
};
pub use extract::{
    canonical_opposite_operation_key, extract_constraint, extract_operation_from_text,
    has_strict_negation, indexed_operations_from_constraint, is_strict_negation_word,
    operations_are_opposite, opposite_operation_context_supported, opposite_operations,
    query_opposite_operations, query_same_operations, resolve_indexed_operations,
};
pub use verify::{verify_constraints, verify_hit_gate};
