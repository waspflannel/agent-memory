//! Python argument parsing and locked session dispatch helpers.

use super::{session_closed_err, storage_err, validation_err};
use crate::core::atom::{MemoryKind, Outcome, ProofLevel};
use crate::core::compiler::WriteRequest;
use crate::retrieval::constraints::{
    ComparisonOp, ConstraintRecord, ConstraintSource, Direction, NumericConstraint, Polarity,
};
use crate::retrieval::semantic::SemanticScoreMode;
use crate::retrieval::terms::{RetrievalAttribution, TermEvidenceSource};
use crate::write::admission::CaptureReason;
use crate::write::feedback::FeedbackVerdict;
use crate::{Error, Session};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::sync::Mutex;

pub(super) fn parse_kind(value: Option<&str>) -> PyResult<Option<MemoryKind>> {
    value
        .map(|s| {
            MemoryKind::from_str_name(s)
                .ok_or_else(|| validation_err(format!("invalid kind: {s:?}")))
        })
        .transpose()
}

pub(super) fn parse_outcome(value: Option<&str>) -> PyResult<Option<Outcome>> {
    value
        .map(|s| {
            Outcome::from_str_name(s)
                .ok_or_else(|| validation_err(format!("invalid outcome: {s:?}")))
        })
        .transpose()
}

pub(super) fn parse_proof(value: Option<&str>) -> PyResult<Option<ProofLevel>> {
    value
        .map(|s| {
            ProofLevel::from_str_name(s)
                .ok_or_else(|| validation_err(format!("invalid proof: {s:?}")))
        })
        .transpose()
}

pub(super) fn parse_semantic_scoring(value: Option<&str>) -> PyResult<Option<SemanticScoreMode>> {
    value
        .map(|s| {
            SemanticScoreMode::from_str_name(s).ok_or_else(|| {
                validation_err(format!(
                    "invalid semantic_scoring: {s:?} (expected 'hamming' or 'asymmetric')"
                ))
            })
        })
        .transpose()
}

pub(super) fn parse_term_source(value: &str) -> PyResult<TermEvidenceSource> {
    TermEvidenceSource::from_str_name(value).map_err(validation_err)
}

pub(super) fn parse_capture_reason(value: &str) -> PyResult<CaptureReason> {
    CaptureReason::from_str_name(value).map_err(|err| validation_err(err.to_string()))
}

pub(super) fn parse_feedback_verdict(value: &str) -> PyResult<FeedbackVerdict> {
    FeedbackVerdict::from_str_name(value).map_err(|err| validation_err(err.to_string()))
}

pub(super) fn parse_direction_any(obj: &Bound<'_, PyAny>) -> PyResult<Option<Direction>> {
    if obj.is_none() {
        return Ok(None);
    }
    if let Ok(dir) = obj.extract::<Direction>() {
        return Ok((!dir.is_empty()).then_some(dir));
    }
    let dict = obj.cast::<PyDict>().map_err(|_| {
        validation_err("constraint.direction must be a Direction or dict with 'from'/'to'")
    })?;
    let mut source: Option<String> = None;
    let mut target: Option<String> = None;
    for (k, v) in dict.iter() {
        let key: String = k.extract()?;
        match key.as_str() {
            "from" | "source" => {
                if !v.is_none() {
                    source = Some(v.extract::<String>()?);
                }
            }
            "to" | "target" => {
                if !v.is_none() {
                    target = Some(v.extract::<String>()?);
                }
            }
            other => {
                return Err(validation_err(format!(
                    "unknown key {other:?} in constraint.direction (expected 'from'/'source' or 'to'/'target')"
                )));
            }
        }
    }
    let dir = Direction { source, target };
    Ok((!dir.is_empty()).then_some(dir))
}

pub(super) fn parse_numeric_item_any(obj: &Bound<'_, PyAny>) -> PyResult<NumericConstraint> {
    if let Ok(item) = obj.extract::<NumericConstraint>() {
        return Ok(item);
    }
    let dict = obj.cast::<PyDict>().map_err(|_| {
        validation_err(
            "constraint.numeric items must be NumericConstraint or dict with 'value'",
        )
    })?;
    let mut op: Option<ComparisonOp> = None;
    let mut value: Option<f64> = None;
    let mut unit: Option<String> = None;
    for (k, v) in dict.iter() {
        let key: String = k.extract()?;
        match key.as_str() {
            "op" | "operator" => {
                if !v.is_none() {
                    let raw: String = v.extract()?;
                    op = ComparisonOp::from_str_name(&raw).map_err(validation_err)?;
                }
            }
            "value" => {
                value = Some(v.extract::<f64>()?);
            }
            "unit" => {
                if !v.is_none() {
                    unit = Some(v.extract::<String>()?);
                }
            }
            other => {
                return Err(validation_err(format!(
                    "unknown key {other:?} in constraint.numeric item (expected 'op', 'value', 'unit')"
                )));
            }
        }
    }
    let val = value.ok_or_else(|| {
        validation_err("constraint.numeric item requires a numeric 'value'")
    })?;
    if !val.is_finite() {
        return Err(validation_err(
            "constraint.numeric value must be finite",
        ));
    }
    Ok(NumericConstraint {
        op,
        value: val,
        unit,
    })
}

pub(super) fn parse_numeric_list_any(obj: &Bound<'_, PyAny>) -> PyResult<Vec<NumericConstraint>> {
    if obj.is_none() {
        return Ok(Vec::new());
    }
    if let Ok(single) = obj.extract::<NumericConstraint>() {
        return Ok(vec![single]);
    }
    if obj.cast::<PyDict>().is_ok() {
        return Ok(vec![parse_numeric_item_any(obj)?]);
    }
    let list = obj.cast::<PyList>().map_err(|_| {
        validation_err("constraint.numeric must be a list of NumericConstraint/dict items")
    })?;
    let mut out = Vec::with_capacity(list.len());
    for item in list.iter() {
        out.push(parse_numeric_item_any(&item)?);
    }
    Ok(out)
}

pub(super) fn parse_constraint_any(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Option<ConstraintRecord>> {
    let Some(raw) = obj else {
        return Ok(None);
    };
    if raw.is_none() {
        return Ok(None);
    }
    if let Ok(rec) = raw.extract::<ConstraintRecord>() {
        return Ok(Some(rec));
    }
    let dict = raw.cast::<PyDict>().map_err(|_| {
        validation_err("constraint must be a ConstraintRecord or dict")
    })?;

    let mut operation: Option<String> = None;
    let mut property: Option<String> = None;
    let mut direction: Option<Direction> = None;
    let mut polarity: Option<Polarity> = None;
    let mut numeric: Vec<NumericConstraint> = Vec::new();

    for (k, v) in dict.iter() {
        let key: String = k.extract()?;
        match key.as_str() {
            "operation" => {
                if !v.is_none() {
                    operation = Some(v.extract::<String>()?);
                }
            }
            "property" => {
                if !v.is_none() {
                    property = Some(v.extract::<String>()?);
                }
            }
            "direction" => {
                direction = parse_direction_any(&v)?;
            }
            "polarity" => {
                if !v.is_none() {
                    let s: String = v.extract()?;
                    polarity = Polarity::from_str_name(&s).map_err(validation_err)?;
                }
            }
            "numeric" => {
                numeric = parse_numeric_list_any(&v)?;
            }
            other => {
                return Err(validation_err(format!(
                    "unknown key {other:?} in constraint (expected 'operation', 'property', 'direction', 'polarity', 'numeric')"
                )));
            }
        }
    }

    Ok(Some(ConstraintRecord {
        operation,
        property,
        direction,
        polarity,
        numeric,
        source: ConstraintSource::Host,
    }))
}

pub(super) fn parse_applied_terms_any(obj: &Bound<'_, PyAny>) -> PyResult<Vec<(String, String)>> {
    if obj.is_none() {
        return Ok(Vec::new());
    }
    let iter = obj.try_iter().map_err(|_| {
        validation_err(
            "attribution.applied_terms must be a sequence of (term_a, term_b) string pairs",
        )
    })?;
    let mut out = Vec::new();
    for item in iter {
        let pair: (String, String) = item?.extract().map_err(|_| {
            validation_err(
                "each entry in attribution.applied_terms must be a (term_a, term_b) string pair",
            )
        })?;
        out.push(pair);
    }
    Ok(out)
}

pub(super) fn parse_attribution_any(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Option<RetrievalAttribution>> {
    let Some(raw) = obj else {
        return Ok(None);
    };
    if raw.is_none() {
        return Ok(None);
    }
    if let Ok(attr) = raw.extract::<RetrievalAttribution>() {
        return Ok(Some(attr));
    }
    let dict = raw.cast::<PyDict>().map_err(|_| {
        validation_err("attribution must be a RetrievalAttribution or dict")
    })?;

    let mut attr = RetrievalAttribution::default();
    for (k, v) in dict.iter() {
        let key: String = k.extract()?;
        match key.as_str() {
            "query_text" => {
                if !v.is_none() {
                    attr.query_text = v.extract()?;
                }
            }
            "query_topic" => attr.query_topic = v.extract()?,
            "query_subject" => attr.query_subject = v.extract()?,
            "query_situation" => {
                if !v.is_none() {
                    attr.query_situation = v.extract()?;
                }
            }
            "query_action" => {
                if !v.is_none() {
                    attr.query_action = v.extract()?;
                }
            }
            "memory_event_id" => attr.memory_event_id = v.extract()?,
            "memory_topic" => attr.memory_topic = v.extract()?,
            "memory_subject" => attr.memory_subject = v.extract()?,
            "memory_situation" => {
                if !v.is_none() {
                    attr.memory_situation = v.extract()?;
                }
            }
            "memory_action" => {
                if !v.is_none() {
                    attr.memory_action = v.extract()?;
                }
            }
            "match_kind" => attr.match_kind = v.extract()?,
            "applied_terms" => attr.applied_terms = parse_applied_terms_any(&v)?,
            "query_constraint" => attr.query_constraint = parse_constraint_any(Some(&v))?,
            "memory_constraint" => attr.memory_constraint = parse_constraint_any(Some(&v))?,
            other => {
                return Err(validation_err(format!(
                    "unknown key {other:?} in attribution"
                )));
            }
        }
    }
    Ok(Some(attr))
}

pub(super) fn run_locked<T: Send>(
    lock: &Mutex<Option<Session>>,
    py: Python<'_>,
    call: impl FnOnce(&mut Session) -> Result<T, Error> + Send,
) -> PyResult<T> {
    py.detach(|| {
        let mut guard = lock
            .lock()
            .map_err(|_| storage_err("session lock poisoned"))?;
        let session = guard
            .as_mut()
            .ok_or_else(|| session_closed_err("Session is closed"))?;
        Ok(call(session)?)
    })
}

pub(super) struct OwnedWriteItem {
    event_id: String,
    text: String,
    payload: Option<Vec<u8>>,
    topic: Option<String>,
    subject: Option<String>,
    situation: Option<String>,
    action: Option<String>,
    result: Option<String>,
    kind: Option<MemoryKind>,
    outcome: Option<Outcome>,
    proof: Option<ProofLevel>,
    supersedes: Vec<String>,
    valid_from: Option<i64>,
    valid_until: Option<i64>,
    constraint: Option<ConstraintRecord>,
}

pub(super) fn parse_write_batch_items(
    items: &Bound<'_, PyAny>,
    allow_host_fields: bool,
) -> PyResult<Vec<OwnedWriteItem>> {
    let iter = items.try_iter()?;
    let mut parsed = Vec::new();

    for (idx, item_res) in iter.enumerate() {
        let item = item_res?;
        let dict = item.cast::<PyDict>().map_err(|_| {
            validation_err(format!("write_batch item {idx} must be a dict"))
        })?;

        let mut event_id: Option<String> = None;
        let mut text: Option<String> = None;
        let mut payload: Option<Vec<u8>> = None;
        let mut topic: Option<String> = None;
        let mut subject: Option<String> = None;
        let mut situation: Option<String> = None;
        let mut action: Option<String> = None;
        let mut result: Option<String> = None;
        let mut kind: Option<MemoryKind> = None;
        let mut outcome: Option<Outcome> = None;
        let mut proof: Option<ProofLevel> = None;
        let mut supersedes: Vec<String> = Vec::new();
        let mut valid_from: Option<i64> = None;
        let mut valid_until: Option<i64> = None;
        let mut constraint: Option<ConstraintRecord> = None;

        for (k_any, v_any) in dict.iter() {
            let key: String = k_any.extract().map_err(|_| {
                validation_err(format!("write_batch item {idx} keys must be strings"))
            })?;
            match key.as_str() {
                "event_id" => event_id = Some(v_any.extract()?),
                "text" => text = Some(v_any.extract()?),
                "topic" => topic = v_any.extract()?,
                "subject" => subject = v_any.extract()?,
                "situation" => situation = v_any.extract()?,
                "action" => action = v_any.extract()?,
                "result" => result = v_any.extract()?,
                "kind" | "outcome" | "proof" | "supersedes" | "payload" | "valid_from"
                | "valid_until" | "constraint"
                    if !allow_host_fields =>
                {
                    if !v_any.is_none() {
                        return Err(validation_err(format!(
                            "LlmSession.write_batch does not allow field {key:?}"
                        )));
                    }
                }
                "kind" => {
                    let raw: Option<String> = v_any.extract()?;
                    kind = parse_kind(raw.as_deref())?;
                }
                "outcome" => {
                    let raw: Option<String> = v_any.extract()?;
                    outcome = parse_outcome(raw.as_deref())?;
                }
                "proof" => {
                    let raw: Option<String> = v_any.extract()?;
                    proof = parse_proof(raw.as_deref())?;
                }
                "supersedes" => {
                    let raw: Option<Vec<String>> = v_any.extract()?;
                    supersedes = raw.unwrap_or_default();
                }
                "payload" => payload = v_any.extract()?,
                "valid_from" => valid_from = v_any.extract()?,
                "valid_until" => valid_until = v_any.extract()?,
                "constraint" => constraint = parse_constraint_any(Some(&v_any))?,
                _ => {
                    return Err(validation_err(format!(
                        "unknown write_batch field in item {idx}: {key:?}"
                    )));
                }
            }
        }

        let event_id = event_id.ok_or_else(|| {
            validation_err(format!("write_batch item {idx} missing required 'event_id'"))
        })?;
        let text = text.ok_or_else(|| {
            validation_err(format!("write_batch item {idx} missing required 'text'"))
        })?;

        parsed.push(OwnedWriteItem {
            event_id,
            text,
            payload,
            topic,
            subject,
            situation,
            action,
            result,
            kind,
            outcome,
            proof,
            supersedes,
            valid_from,
            valid_until,
            constraint,
        });
    }

    Ok(parsed)
}

pub(super) fn execute_owned_write_batch(
    session: &mut Session,
    items: &[OwnedWriteItem],
) -> Result<Vec<i64>, Error> {
    let sup_refs: Vec<Vec<&str>> = items
        .iter()
        .map(|it| it.supersedes.iter().map(String::as_str).collect())
        .collect();
    let reqs: Vec<WriteRequest<'_>> = items
        .iter()
        .zip(&sup_refs)
        .map(|(it, sups)| WriteRequest {
            event_id: &it.event_id,
            text: &it.text,
            payload: it.payload.as_deref(),
            topic: it.topic.as_deref(),
            subject: it.subject.as_deref(),
            situation: it.situation.as_deref(),
            action: it.action.as_deref(),
            result: it.result.as_deref(),
            kind: it.kind,
            outcome: it.outcome,
            proof: it.proof,
            flags: 0,
            supersedes: sups.as_slice(),
            valid_from: it.valid_from,
            valid_until: it.valid_until,
            constraint: it.constraint.as_ref(),
        })
        .collect();
    session.write_batch(&reqs)
}
