//! PyO3 methods for exposed Cortex data record types.

use super::parse::{
    parse_applied_terms_any, parse_constraint_any, parse_direction_any, parse_numeric_list_any,
};
use super::validation_err;
use crate::retrieval::constraints::{
    ComparisonOp, ConstraintRecord, ConstraintSource, Direction, NumericConstraint, Polarity,
};
use crate::retrieval::terms::{AutoTermOutcome, RetrievalAttribution};
use crate::write::admission::RememberDecision;
use crate::write::feedback::{FeedbackRecord, FeedbackSummary};
use crate::{
    FetchHit, FetchResponse, PartBreakdown, PublicationDiagnostics, TermEvidence, TermException,
    TermRelationship,
};
use pyo3::prelude::*;
use pyo3::types::PyDict;

#[pymethods]
impl RememberDecision {
    #[getter]
    fn saved(&self) -> bool {
        self.is_saved()
    }

    #[getter]
    fn suppressed(&self) -> bool {
        self.is_suppressed()
    }

    #[getter]
    fn skipped(&self) -> bool {
        self.is_skipped()
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        dict.set_item("disposition", &self.disposition)?;
        dict.set_item("reason", &self.reason)?;
        dict.set_item("event_id", self.event_id.as_deref())?;
        dict.set_item("position", self.position)?;
        dict.set_item("episode_id", &self.episode_id)?;
        dict.set_item("capture_reason", &self.capture_reason)?;
        dict.set_item("commit_status", &self.commit_status)?;
        Ok(dict)
    }

    fn __repr__(&self) -> String {
        format!(
            "RememberDecision(disposition={:?}, reason={:?}, event_id={:?}, position={:?}, episode_id={:?}, capture_reason={:?}, commit_status={:?})",
            self.disposition,
            self.reason,
            self.event_id,
            self.position,
            self.episode_id,
            self.capture_reason,
            self.commit_status
        )
    }
}

#[pymethods]
impl PublicationDiagnostics {
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        dict.set_item("scope", &self.scope)?;
        dict.set_item("publication_pending", self.publication_pending)?;
        dict.set_item("pending_through", self.pending_through)?;
        dict.set_item("indexed_through", self.indexed_through)?;
        dict.set_item("publication_failures", self.publication_failures)?;
        dict.set_item("recovery_attempts", self.recovery_attempts)?;
        dict.set_item("recovery_successes", self.recovery_successes)?;
        dict.set_item("recovery_failures", self.recovery_failures)?;
        dict.set_item("retry_reconciliations", self.retry_reconciliations)?;
        dict.set_item("last_error", self.last_error.as_deref())?;
        dict.set_item("last_pending_positions", self.last_pending_positions.clone())?;
        dict.set_item("last_pending_event_ids", self.last_pending_event_ids.clone())?;
        Ok(dict)
    }

    fn __repr__(&self) -> String {
        format!(
            "PublicationDiagnostics(scope={:?}, publication_pending={}, pending_through={}, indexed_through={}, publication_failures={}, recovery_attempts={}, recovery_successes={}, recovery_failures={}, retry_reconciliations={}, last_error={:?})",
            self.scope,
            self.publication_pending,
            self.pending_through,
            self.indexed_through,
            self.publication_failures,
            self.recovery_attempts,
            self.recovery_successes,
            self.recovery_failures,
            self.retry_reconciliations,
            self.last_error
        )
    }
}

#[pymethods]
impl FeedbackRecord {
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        dict.set_item("id", self.id)?;
        dict.set_item("scope", &self.scope)?;
        dict.set_item("decision_id", &self.decision_id)?;
        dict.set_item("memory_event_id", &self.memory_event_id)?;
        dict.set_item("memory_position", self.memory_position)?;
        dict.set_item("outcome_event_id", &self.outcome_event_id)?;
        dict.set_item("outcome_position", self.outcome_position)?;
        dict.set_item("verdict", &self.verdict)?;
        dict.set_item("origin_id", &self.origin_id)?;
        dict.set_item("lineage_id", self.lineage_id.as_deref())?;
        dict.set_item("effective_origin", &self.effective_origin)?;
        dict.set_item("note", self.note.as_deref())?;
        match self.term_learning.as_ref() {
            Some(tl) => dict.set_item("term_learning", tl.to_dict(py)?)?,
            None => dict.set_item("term_learning", py.None())?,
        }
        Ok(dict)
    }

    fn __repr__(&self) -> String {
        format!(
            "FeedbackRecord(id={}, scope={:?}, decision_id={:?}, memory_event_id={:?}, outcome_event_id={:?}, verdict={:?}, origin_id={:?}, lineage_id={:?}, effective_origin={:?}, term_learning={:?})",
            self.id,
            self.scope,
            self.decision_id,
            self.memory_event_id,
            self.outcome_event_id,
            self.verdict,
            self.origin_id,
            self.lineage_id,
            self.effective_origin,
            self.term_learning
        )
    }
}

#[pymethods]
impl RetrievalAttribution {
    #[allow(clippy::too_many_arguments)]
    #[new]
    #[pyo3(signature = (
        *,
        query_text="",
        query_topic=None,
        query_subject=None,
        query_situation="",
        query_action="",
        memory_event_id=None,
        memory_topic=None,
        memory_subject=None,
        memory_situation="",
        memory_action="",
        match_kind=None,
        applied_terms=None,
        query_constraint=None,
        memory_constraint=None
    ))]
    fn py_new(
        query_text: &str,
        query_topic: Option<String>,
        query_subject: Option<String>,
        query_situation: &str,
        query_action: &str,
        memory_event_id: Option<String>,
        memory_topic: Option<String>,
        memory_subject: Option<String>,
        memory_situation: &str,
        memory_action: &str,
        match_kind: Option<String>,
        applied_terms: Option<&Bound<'_, PyAny>>,
        query_constraint: Option<&Bound<'_, PyAny>>,
        memory_constraint: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let parsed_applied = match applied_terms {
            Some(obj) => parse_applied_terms_any(obj)?,
            None => Vec::new(),
        };
        let parsed_qc = parse_constraint_any(query_constraint)?;
        let parsed_mc = parse_constraint_any(memory_constraint)?;
        Ok(Self {
            query_text: query_text.to_owned(),
            query_topic,
            query_subject,
            query_situation: query_situation.to_owned(),
            query_action: query_action.to_owned(),
            memory_event_id,
            memory_topic,
            memory_subject,
            memory_situation: memory_situation.to_owned(),
            memory_action: memory_action.to_owned(),
            match_kind,
            applied_terms: parsed_applied,
            query_constraint: parsed_qc,
            memory_constraint: parsed_mc,
        })
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        dict.set_item("query_text", &self.query_text)?;
        dict.set_item("query_topic", self.query_topic.as_deref())?;
        dict.set_item("query_subject", self.query_subject.as_deref())?;
        dict.set_item("query_situation", &self.query_situation)?;
        dict.set_item("query_action", &self.query_action)?;
        dict.set_item("memory_event_id", self.memory_event_id.as_deref())?;
        dict.set_item("memory_topic", self.memory_topic.as_deref())?;
        dict.set_item("memory_subject", self.memory_subject.as_deref())?;
        dict.set_item("memory_situation", &self.memory_situation)?;
        dict.set_item("memory_action", &self.memory_action)?;
        dict.set_item("match_kind", self.match_kind.as_deref())?;
        dict.set_item("applied_terms", &self.applied_terms)?;
        match self.query_constraint.as_ref() {
            Some(c) => dict.set_item("query_constraint", c.to_dict(py)?)?,
            None => dict.set_item("query_constraint", py.None())?,
        }
        match self.memory_constraint.as_ref() {
            Some(c) => dict.set_item("memory_constraint", c.to_dict(py)?)?,
            None => dict.set_item("memory_constraint", py.None())?,
        }
        Ok(dict)
    }

    fn __repr__(&self) -> String {
        format!(
            "RetrievalAttribution(query_subject={:?}, query_situation={:?}, query_action={:?}, memory_event_id={:?}, memory_subject={:?}, memory_situation={:?}, memory_action={:?}, applied_terms={:?})",
            self.query_subject,
            self.query_situation,
            self.query_action,
            self.memory_event_id,
            self.memory_subject,
            self.memory_situation,
            self.memory_action,
            self.applied_terms
        )
    }
}

#[pymethods]
impl AutoTermOutcome {
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        dict.set_item("action", &self.action)?;
        dict.set_item("term_a", self.term_a.as_deref())?;
        dict.set_item("term_b", self.term_b.as_deref())?;
        dict.set_item("reason", self.reason.as_deref())?;
        dict.set_item("support", self.support)?;
        dict.set_item("flagged_terms", &self.flagged_terms)?;
        Ok(dict)
    }

    fn __repr__(&self) -> String {
        format!(
            "AutoTermOutcome(action={:?}, term_a={:?}, term_b={:?}, reason={:?}, support={:?}, flagged_terms={:?})",
            self.action,
            self.term_a,
            self.term_b,
            self.reason,
            self.support,
            self.flagged_terms
        )
    }
}

#[pymethods]
impl FeedbackSummary {
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        dict.set_item("scope", &self.scope)?;
        dict.set_item("memory_event_id", self.memory_event_id.as_deref())?;
        dict.set_item("helped", self.helped)?;
        dict.set_item("hurt", self.hurt)?;
        dict.set_item("irrelevant", self.irrelevant)?;
        dict.set_item("inconclusive", self.inconclusive)?;
        dict.set_item("total", self.total)?;
        dict.set_item("helped_origins", self.helped_origins)?;
        dict.set_item("hurt_origins", self.hurt_origins)?;
        dict.set_item("distinct_origins", self.distinct_origins)?;
        Ok(dict)
    }

    fn __repr__(&self) -> String {
        format!(
            "FeedbackSummary(scope={:?}, memory_event_id={:?}, helped={}, hurt={}, irrelevant={}, inconclusive={}, total={}, helped_origins={}, hurt_origins={}, distinct_origins={})",
            self.scope,
            self.memory_event_id,
            self.helped,
            self.hurt,
            self.irrelevant,
            self.inconclusive,
            self.total,
            self.helped_origins,
            self.hurt_origins,
            self.distinct_origins
        )
    }
}

#[pymethods]
impl PartBreakdown {
    fn __repr__(&self) -> String {
        format!(
            "PartBreakdown(eff_dist={}, situation_bits={}, action_bits={:?}, topic_matched={}, subject_matched={}, widened={})",
            self.eff_dist,
            self.situation_bits,
            self.action_bits,
            self.topic_matched,
            self.subject_matched,
            self.widened
        )
    }
}

#[pymethods]
impl Direction {
    #[new]
    #[pyo3(signature = (*, source=None, target=None))]
    fn py_new(source: Option<String>, target: Option<String>) -> Self {
        Self { source, target }
    }

    #[getter]
    fn source(&self) -> Option<String> {
        self.source.clone()
    }

    #[getter]
    fn target(&self) -> Option<String> {
        self.target.clone()
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        dict.set_item("from", self.source.as_deref())?;
        dict.set_item("to", self.target.as_deref())?;
        Ok(dict)
    }

    fn __repr__(&self) -> String {
        format!(
            "Direction(source={:?}, target={:?})",
            self.source, self.target
        )
    }
}

#[pymethods]
impl NumericConstraint {
    #[new]
    #[pyo3(signature = (value, *, op=None, unit=None))]
    fn py_new(value: f64, op: Option<&str>, unit: Option<String>) -> PyResult<Self> {
        if !value.is_finite() {
            return Err(validation_err(
                "NumericConstraint value must be finite",
            ));
        }
        let parsed_op = match op {
            Some(raw) => ComparisonOp::from_str_name(raw).map_err(validation_err)?,
            None => None,
        };
        Ok(Self {
            op: parsed_op,
            value,
            unit,
        })
    }

    #[getter]
    fn op(&self) -> Option<&'static str> {
        self.op.map(ComparisonOp::as_str)
    }

    #[getter]
    fn value(&self) -> f64 {
        self.value
    }

    #[getter]
    fn unit(&self) -> Option<String> {
        self.unit.clone()
    }

    #[getter]
    fn sign(&self) -> &'static str {
        self.sign_str()
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        dict.set_item("op", self.op.map(ComparisonOp::as_str))?;
        dict.set_item("value", self.value)?;
        dict.set_item("sign", self.sign_str())?;
        dict.set_item("unit", self.unit.as_deref())?;
        Ok(dict)
    }

    fn __repr__(&self) -> String {
        format!(
            "NumericConstraint(op={:?}, value={}, unit={:?})",
            self.op.map(ComparisonOp::as_str),
            self.value,
            self.unit
        )
    }
}

#[pymethods]
impl ConstraintRecord {
    #[new]
    #[pyo3(signature = (*, operation=None, property=None, direction=None, polarity=None, numeric=None))]
    fn py_new(
        operation: Option<String>,
        property: Option<String>,
        direction: Option<&Bound<'_, PyAny>>,
        polarity: Option<&str>,
        numeric: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let parsed_dir = match direction {
            Some(d) => parse_direction_any(d)?,
            None => None,
        };
        let parsed_pol = match polarity {
            Some(raw) => Polarity::from_str_name(raw).map_err(validation_err)?,
            None => None,
        };
        let parsed_num = match numeric {
            Some(n) => parse_numeric_list_any(n)?,
            None => Vec::new(),
        };
        Ok(Self {
            operation,
            property,
            direction: parsed_dir,
            polarity: parsed_pol,
            numeric: parsed_num,
            source: ConstraintSource::Host,
        })
    }

    #[getter]
    fn operation(&self) -> Option<String> {
        self.operation.clone()
    }

    #[getter]
    fn property(&self) -> Option<String> {
        self.property.clone()
    }

    #[getter]
    fn direction(&self) -> Option<Direction> {
        self.direction.clone()
    }

    #[getter]
    fn polarity(&self) -> Option<&'static str> {
        self.polarity.map(Polarity::as_str)
    }

    #[getter]
    fn numeric(&self) -> Vec<NumericConstraint> {
        self.numeric.clone()
    }

    #[getter]
    fn source(&self) -> &'static str {
        self.source.as_str()
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        dict.set_item("operation", self.operation.as_deref())?;
        dict.set_item("property", self.property.as_deref())?;
        match self.direction.as_ref() {
            Some(dir) => dict.set_item("direction", dir.to_dict(py)?)?,
            None => dict.set_item("direction", py.None())?,
        }
        dict.set_item("polarity", self.polarity.map(Polarity::as_str))?;
        let mut nums = Vec::with_capacity(self.numeric.len());
        for item in &self.numeric {
            nums.push(item.to_dict(py)?);
        }
        dict.set_item("numeric", nums)?;
        dict.set_item("source", self.source.as_str())?;
        Ok(dict)
    }

    fn __repr__(&self) -> String {
        format!(
            "ConstraintRecord(operation={:?}, property={:?}, direction={:?}, polarity={:?}, numeric={:?}, source={:?})",
            self.operation,
            self.property,
            self.direction,
            self.polarity.map(Polarity::as_str),
            self.numeric,
            self.source.as_str()
        )
    }
}

#[pymethods]
impl FetchHit {
    fn __repr__(&self) -> String {
        format!(
            "FetchHit(event_id={:?}, tier={:?}, match_kind={:?}, similarity_pct={}, kind={:?}, outcome={:?}, proof={:?}, support={}, paired_with={:?}, warning={:?}, verify_status={:?}, verify_reason={:?})",
            self.event_id,
            self.tier,
            self.match_kind,
            self.similarity_pct,
            self.kind,
            self.outcome,
            self.proof,
            self.support,
            self.paired_with,
            self.warning,
            self.verify_status,
            self.verify_reason
        )
    }
}

#[pymethods]
impl FetchResponse {
    #[pyo3(name = "attribution_for")]
    fn py_attribution_for(&self, event_id: &str) -> Option<RetrievalAttribution> {
        self.attribution_for(event_id)
    }

    fn __repr__(&self) -> String {
        format!(
            "FetchResponse(status={:?}, hits={}, widened={}, truncated={}, indexed_through={}, omitted_conflict_ids={:?})",
            self.status,
            self.hits.len(),
            self.widened,
            self.truncated,
            self.indexed_through,
            self.omitted_conflict_ids
        )
    }
}

#[pymethods]
impl TermEvidence {
    fn __repr__(&self) -> String {
        format!(
            "TermEvidence(source={:?}, event_id={:?}, position={:?}, origin_id={:?}, lineage_id={:?})",
            self.source, self.event_id, self.position, self.origin_id, self.lineage_id
        )
    }
}

#[pymethods]
impl TermException {
    fn __repr__(&self) -> String {
        format!(
            "TermException(context={:?}, reason={:?}, evidence_event_id={:?}, origin_id={:?})",
            self.context, self.reason, self.evidence_event_id, self.origin_id
        )
    }
}

#[pymethods]
impl TermRelationship {
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        dict.set_item("scope", &self.scope)?;
        dict.set_item("term_a", &self.term_a)?;
        dict.set_item("term_b", &self.term_b)?;
        dict.set_item("status", &self.status)?;
        dict.set_item("support", self.support)?;
        dict.set_item("confirmed_by_correction", self.confirmed_by_correction)?;
        dict.set_item("withdrawn", self.withdrawn)?;
        dict.set_item("withdrawn_by", self.withdrawn_by.as_deref())?;
        dict.set_item("withdrawn_reason", self.withdrawn_reason.as_deref())?;
        dict.set_item("needs_inspection", self.needs_inspection)?;
        dict.set_item("inspection_reason", self.inspection_reason.as_deref())?;
        dict.set_item("hurt_count", self.hurt_count)?;
        dict.set_item("hurt_origins", self.hurt_origins)?;
        Ok(dict)
    }

    fn __repr__(&self) -> String {
        format!(
            "TermRelationship(scope={:?}, term_a={:?}, term_b={:?}, status={:?}, support={}, confirmed_by_correction={}, evidence={}, exceptions={}, withdrawn={}, needs_inspection={}, hurt_count={})",
            self.scope,
            self.term_a,
            self.term_b,
            self.status,
            self.support,
            self.confirmed_by_correction,
            self.evidence.len(),
            self.exceptions.len(),
            self.withdrawn,
            self.needs_inspection,
            self.hurt_count
        )
    }
}

