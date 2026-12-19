//! PyO3 bindings for host `Session` and untrusted `LlmSession`.

use super::parse::{
    execute_owned_write_batch, parse_attribution_any, parse_capture_reason, parse_constraint_any,
    parse_feedback_verdict, parse_kind, parse_outcome, parse_proof, parse_semantic_scoring,
    parse_term_source, parse_write_batch_items, run_locked,
};
use super::{session_closed_err, storage_err};
use crate::core::compiler::{FetchQuery, ReadQuery, WriteRequest};
use crate::write::admission::{RememberDecision, RememberRequest};
use crate::write::feedback::{FeedbackRecord, FeedbackRequest, FeedbackSummary};
use crate::core::session::{MemoryDumpRow, MemoryInventory};
use crate::{
    Event, FetchResponse, PublicationDiagnostics, SearchHit, Session, TermRelationship,
};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::path::PathBuf;
use std::sync::Mutex;

#[pyclass(name = "Session", module = "cortex_memory", frozen)]
pub(super) struct PySession(Mutex<Option<Session>>);

#[pymethods]
impl PySession {
    #[new]
    #[pyo3(signature = (path, *, scope, identity, origin_id=None, lineage_id=None, writer_endpoint=None))]
    fn new(
        py: Python<'_>,
        path: PathBuf,
        scope: &str,
        identity: &str,
        origin_id: Option<&str>,
        lineage_id: Option<&str>,
        writer_endpoint: Option<&str>,
    ) -> PyResult<Self> {
        let mut session =
            py.detach(|| Session::open_with_origin(path, scope, identity, origin_id, lineage_id))?;
        if let Some(ep) = writer_endpoint {
            py.detach(|| session.set_writer_endpoint(Some(ep)))?;
        }
        Ok(Self(Mutex::new(Some(session))))
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        event_id,
        text,
        *,
        topic=None,
        subject=None,
        situation=None,
        action=None,
        result=None,
        kind=None,
        outcome=None,
        proof=None,
        supersedes=None,
        payload=None,
        valid_from=None,
        valid_until=None,
        constraint=None
    ))]
    fn write(
        &self,
        py: Python<'_>,
        event_id: &str,
        text: &str,
        topic: Option<&str>,
        subject: Option<&str>,
        situation: Option<&str>,
        action: Option<&str>,
        result: Option<&str>,
        kind: Option<&str>,
        outcome: Option<&str>,
        proof: Option<&str>,
        supersedes: Option<Vec<String>>,
        payload: Option<&[u8]>,
        valid_from: Option<i64>,
        valid_until: Option<i64>,
        constraint: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<i64> {
        let parsed_kind = parse_kind(kind)?;
        let parsed_outcome = parse_outcome(outcome)?;
        let parsed_proof = parse_proof(proof)?;
        let parsed_constraint = parse_constraint_any(constraint)?;
        let supersedes_owned = supersedes.unwrap_or_default();

        run_locked(&self.0, py, |s| {
            let sup_refs: Vec<&str> = supersedes_owned.iter().map(String::as_str).collect();
            s.write(WriteRequest {
                event_id,
                text,
                payload,
                topic,
                subject,
                situation,
                action,
                result,
                kind: parsed_kind,
                outcome: parsed_outcome,
                proof: parsed_proof,
                flags: 0,
                supersedes: &sup_refs,
                valid_from,
                valid_until,
                constraint: parsed_constraint.as_ref(),
            })
        })
    }

    fn write_batch(&self, py: Python<'_>, items: &Bound<'_, PyAny>) -> PyResult<Vec<i64>> {
        let owned = parse_write_batch_items(items, true)?;
        run_locked(&self.0, py, |s| execute_owned_write_batch(s, &owned))
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        event_id,
        text,
        *,
        episode_id,
        capture_reason,
        topic=None,
        subject=None,
        situation=None,
        action=None,
        result=None,
        kind=None,
        outcome=None,
        proof=None,
        supersedes=None,
        payload=None,
        valid_from=None,
        valid_until=None,
        constraint=None
    ))]
    fn remember(
        &self,
        py: Python<'_>,
        event_id: &str,
        text: &str,
        episode_id: &str,
        capture_reason: &str,
        topic: Option<&str>,
        subject: Option<&str>,
        situation: Option<&str>,
        action: Option<&str>,
        result: Option<&str>,
        kind: Option<&str>,
        outcome: Option<&str>,
        proof: Option<&str>,
        supersedes: Option<Vec<String>>,
        payload: Option<&[u8]>,
        valid_from: Option<i64>,
        valid_until: Option<i64>,
        constraint: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<RememberDecision> {
        let parsed_reason = parse_capture_reason(capture_reason)?;
        let parsed_kind = parse_kind(kind)?;
        let parsed_outcome = parse_outcome(outcome)?;
        let parsed_proof = parse_proof(proof)?;
        let parsed_constraint = parse_constraint_any(constraint)?;
        let supersedes_owned = supersedes.unwrap_or_default();

        run_locked(&self.0, py, |s| {
            let sup_refs: Vec<&str> = supersedes_owned.iter().map(String::as_str).collect();
            s.remember(RememberRequest {
                write: WriteRequest {
                    event_id,
                    text,
                    payload,
                    topic,
                    subject,
                    situation,
                    action,
                    result,
                    kind: parsed_kind,
                    outcome: parsed_outcome,
                    proof: parsed_proof,
                    flags: 0,
                    supersedes: &sup_refs,
                    valid_from,
                    valid_until,
                    constraint: parsed_constraint.as_ref(),
                },
                episode_id,
                capture_reason: parsed_reason,
            })
        })
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        text,
        *,
        topic=None,
        subject=None,
        situation=None,
        action=None,
        result=None,
        mask_result=true,
        limit=8,
        as_of=None,
        min_proof=None,
        kind=None,
        include_retired=false
    ))]
    fn read(
        &self,
        py: Python<'_>,
        text: &str,
        topic: Option<&str>,
        subject: Option<&str>,
        situation: Option<&str>,
        action: Option<&str>,
        result: Option<&str>,
        mask_result: bool,
        limit: usize,
        as_of: Option<i64>,
        min_proof: Option<&str>,
        kind: Option<&str>,
        include_retired: bool,
    ) -> PyResult<Vec<SearchHit>> {
        let parsed_min_proof = parse_proof(min_proof)?;
        let parsed_kind = parse_kind(kind)?;

        run_locked(&self.0, py, |s| {
            s.read(ReadQuery {
                text,
                topic,
                subject,
                situation,
                action,
                result,
                mask_result,
                limit,
                as_of,
                kind_filter: parsed_kind,
                min_proof: parsed_min_proof,
                include_retired,
            })
        })
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        text="",
        *,
        topic=None,
        subject=None,
        situation=None,
        action=None,
        max_results=10,
        max_chars=2800,
        snippet_chars=240,
        as_of=None,
        min_proof=None,
        kind=None,
        include_retired=false,
        semantic_scoring=None,
        constraint=None
    ))]
    fn fetch(
        &self,
        py: Python<'_>,
        text: &str,
        topic: Option<&str>,
        subject: Option<&str>,
        situation: Option<&str>,
        action: Option<&str>,
        max_results: usize,
        max_chars: usize,
        snippet_chars: usize,
        as_of: Option<i64>,
        min_proof: Option<&str>,
        kind: Option<&str>,
        include_retired: bool,
        semantic_scoring: Option<&str>,
        constraint: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<FetchResponse> {
        let parsed_min_proof = parse_proof(min_proof)?;
        let parsed_kind = parse_kind(kind)?;
        let parsed_scoring = parse_semantic_scoring(semantic_scoring)?;
        let parsed_constraint = parse_constraint_any(constraint)?;

        run_locked(&self.0, py, |s| {
            s.fetch(FetchQuery {
                text,
                topic,
                subject,
                situation,
                action,
                max_results,
                max_chars,
                snippet_chars,
                as_of,
                kind_filter: parsed_kind,
                min_proof: parsed_min_proof,
                include_retired,
                semantic_score_mode: parsed_scoring,
                constraint: parsed_constraint.as_ref(),
            })
        })
    }

    fn get(&self, py: Python<'_>, event_id: &str) -> PyResult<Option<Event>> {
        run_locked(&self.0, py, |s| s.get(event_id))
    }

    #[pyo3(signature = (subject, *, as_of=None))]
    fn recall(&self, py: Python<'_>, subject: &str, as_of: Option<i64>) -> PyResult<Vec<Event>> {
        run_locked(&self.0, py, |s| s.recall(subject, as_of))
    }

    #[pyo3(signature = (subject, *, as_of=None))]
    fn history(&self, py: Python<'_>, subject: &str, as_of: Option<i64>) -> PyResult<Vec<Event>> {
        run_locked(&self.0, py, |s| s.history(subject, as_of))
    }

    fn rebuild_index(&self, py: Python<'_>) -> PyResult<usize> {
        run_locked(&self.0, py, |s| s.rebuild_index())
    }

    fn operation_index_stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let stats = run_locked(&self.0, py, |s| s.operation_index_stats())?;
        let d = PyDict::new(py);
        d.set_item("distinct_operations", stats.distinct_operations)?;
        d.set_item("postings", stats.postings)?;
        d.set_item("ram_bytes", stats.ram_bytes)?;
        Ok(d)
    }

    #[pyo3(signature = (term_a, term_b, *, source="outcome", evidence_event_id=None, note=None))]
    fn learn_term_equivalence(
        &self,
        py: Python<'_>,
        term_a: &str,
        term_b: &str,
        source: &str,
        evidence_event_id: Option<&str>,
        note: Option<&str>,
    ) -> PyResult<TermRelationship> {
        let parsed_source = parse_term_source(source)?;
        run_locked(&self.0, py, |s| {
            s.learn_term_equivalence(term_a, term_b, parsed_source, evidence_event_id, note)
        })
    }

    #[pyo3(signature = (term_a, term_b, context, *, reason=None, evidence_event_id=None))]
    fn add_term_exception(
        &self,
        py: Python<'_>,
        term_a: &str,
        term_b: &str,
        context: &str,
        reason: Option<&str>,
        evidence_event_id: Option<&str>,
    ) -> PyResult<TermRelationship> {
        run_locked(&self.0, py, |s| {
            s.add_term_exception(term_a, term_b, context, reason, evidence_event_id)
        })
    }

    fn remove_term_exception(
        &self,
        py: Python<'_>,
        term_a: &str,
        term_b: &str,
        context: &str,
    ) -> PyResult<TermRelationship> {
        run_locked(&self.0, py, |s| s.remove_term_exception(term_a, term_b, context))
    }

    #[pyo3(signature = (term_a, term_b, *, reason=None))]
    fn withdraw_term_equivalence(
        &self,
        py: Python<'_>,
        term_a: &str,
        term_b: &str,
        reason: Option<&str>,
    ) -> PyResult<TermRelationship> {
        run_locked(&self.0, py, |s| {
            s.withdraw_term_equivalence(term_a, term_b, reason)
        })
    }

    fn get_term_equivalence(
        &self,
        py: Python<'_>,
        term_a: &str,
        term_b: &str,
    ) -> PyResult<Option<TermRelationship>> {
        run_locked(&self.0, py, |s| s.get_term_equivalence(term_a, term_b))
    }

    #[pyo3(signature = (*, include_candidates=false, include_withdrawn=false, flagged_only=false))]
    fn list_term_equivalences(
        &self,
        py: Python<'_>,
        include_candidates: bool,
        include_withdrawn: bool,
        flagged_only: bool,
    ) -> PyResult<Vec<TermRelationship>> {
        run_locked(&self.0, py, |s| {
            s.list_term_equivalences_filtered(include_candidates, include_withdrawn, flagged_only)
        })
    }

    #[pyo3(signature = (decision_id, memory_event_id, outcome_event_id, verdict, *, note=None, attribution=None))]
    fn record_feedback(
        &self,
        py: Python<'_>,
        decision_id: &str,
        memory_event_id: &str,
        outcome_event_id: &str,
        verdict: &str,
        note: Option<&str>,
        attribution: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<FeedbackRecord> {
        let parsed_verdict = parse_feedback_verdict(verdict)?;
        let parsed_attribution = parse_attribution_any(attribution)?;
        run_locked(&self.0, py, |s| {
            s.record_feedback(FeedbackRequest {
                decision_id,
                memory_event_id,
                outcome_event_id,
                verdict: parsed_verdict,
                note,
                attribution: parsed_attribution.as_ref(),
            })
        })
    }

    #[pyo3(signature = (*, memory_event_id=None, decision_id=None, outcome_event_id=None, verdict=None))]
    fn list_feedback(
        &self,
        py: Python<'_>,
        memory_event_id: Option<&str>,
        decision_id: Option<&str>,
        outcome_event_id: Option<&str>,
        verdict: Option<&str>,
    ) -> PyResult<Vec<FeedbackRecord>> {
        let parsed_verdict = verdict.map(parse_feedback_verdict).transpose()?;
        run_locked(&self.0, py, |s| {
            s.list_feedback(memory_event_id, decision_id, outcome_event_id, parsed_verdict)
        })
    }

    #[pyo3(signature = (memory_event_id=None))]
    fn feedback_summary(
        &self,
        py: Python<'_>,
        memory_event_id: Option<&str>,
    ) -> PyResult<FeedbackSummary> {
        run_locked(&self.0, py, |s| s.feedback_summary(memory_event_id))
    }

    #[getter]
    fn origin_id(&self, py: Python<'_>) -> PyResult<String> {
        run_locked(&self.0, py, |s| Ok(s.origin_id().to_owned()))
    }

    #[getter]
    fn lineage_id(&self, py: Python<'_>) -> PyResult<Option<String>> {
        run_locked(&self.0, py, |s| Ok(s.lineage_id().map(str::to_owned)))
    }

    #[getter]
    fn sidecar_path(&self, py: Python<'_>) -> PyResult<Option<String>> {
        run_locked(&self.0, py, |s| {
            Ok(s.sidecar_path().map(|p| p.to_string_lossy().into_owned()))
        })
    }

    #[getter]
    fn semantic_sidecar_path(&self, py: Python<'_>) -> PyResult<Option<String>> {
        run_locked(&self.0, py, |s| {
            Ok(s.semantic_sidecar_path()
                .map(|p| p.to_string_lossy().into_owned()))
        })
    }

    #[getter]
    fn semantic_model_id(&self, py: Python<'_>) -> PyResult<Option<String>> {
        run_locked(&self.0, py, |s| {
            Ok(s.semantic_model_id().map(str::to_owned))
        })
    }

    #[getter]
    fn writer_endpoint(&self, py: Python<'_>) -> PyResult<Option<String>> {
        run_locked(&self.0, py, |s| {
            Ok(s.writer_endpoint().map(str::to_owned))
        })
    }

    fn set_writer_endpoint(&self, py: Python<'_>, endpoint: Option<&str>) -> PyResult<()> {
        run_locked(&self.0, py, |s| s.set_writer_endpoint(endpoint))
    }

    fn publication_diagnostics(&self, py: Python<'_>) -> PyResult<PublicationDiagnostics> {
        run_locked(&self.0, py, |s| Ok(s.publication_diagnostics()))
    }

    fn reconcile_publication(&self, py: Python<'_>) -> PyResult<PublicationDiagnostics> {
        run_locked(&self.0, py, |s| s.reconcile_publication())
    }

    fn reset_publication_diagnostics(&self, py: Python<'_>) -> PyResult<()> {
        run_locked(&self.0, py, |s| {
            s.reset_publication_diagnostics();
            Ok(())
        })
    }

    fn _inspect_inventory<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let inv = run_locked(&self.0, py, |s| s.inspect_inventory())?;
        inventory_to_pydict(py, &inv)
    }

    #[pyo3(signature = (*, limit=None, topic=None, subject=None, include_retired=false))]
    fn _dump_memories<'py>(
        &self,
        py: Python<'py>,
        limit: Option<usize>,
        topic: Option<&str>,
        subject: Option<&str>,
        include_retired: bool,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let rows = run_locked(&self.0, py, |s| {
            s.dump_memories(limit, topic, subject, include_retired)
        })?;
        rows.iter().map(|row| dump_row_to_pydict(py, row)).collect()
    }

    #[getter]
    fn closed(&self) -> PyResult<bool> {
        let guard = self
            .0
            .lock()
            .map_err(|_| storage_err("session lock poisoned"))?;
        Ok(guard.is_none())
    }

    fn close(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| {
            let mut guard = self
                .0
                .lock()
                .map_err(|_| storage_err("session lock poisoned"))?;
            guard.take();
            Ok(())
        })
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyResult<Py<Self>> {
        let is_closed = {
            let guard = slf
                .0
                .lock()
                .map_err(|_| storage_err("session lock poisoned"))?;
            guard.is_none()
        };
        if is_closed {
            return Err(session_closed_err("Session is closed"));
        }
        Ok(slf.into())
    }

    #[pyo3(signature = (_exc_type=None, _exc_val=None, _exc_tb=None))]
    fn __exit__(
        &self,
        py: Python<'_>,
        _exc_type: Option<&Bound<'_, PyAny>>,
        _exc_val: Option<&Bound<'_, PyAny>>,
        _exc_tb: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<bool> {
        self.close(py)?;
        Ok(false)
    }
}

#[pyclass(name = "LlmSession", module = "cortex_memory", frozen)]
pub(super) struct PyLlmSession(Mutex<Option<Session>>);

#[pymethods]
impl PyLlmSession {
    #[new]
    #[pyo3(signature = (path, *, scope, identity, origin_id=None, lineage_id=None, writer_endpoint=None))]
    fn new(
        py: Python<'_>,
        path: PathBuf,
        scope: &str,
        identity: &str,
        origin_id: Option<&str>,
        lineage_id: Option<&str>,
        writer_endpoint: Option<&str>,
    ) -> PyResult<Self> {
        let mut session = py.detach(|| {
            Session::open_llm_with_origin(path, scope, identity, origin_id, lineage_id)
        })?;
        if let Some(ep) = writer_endpoint {
            py.detach(|| session.set_writer_endpoint(Some(ep)))?;
        }
        Ok(Self(Mutex::new(Some(session))))
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        event_id,
        text,
        *,
        topic=None,
        subject=None,
        situation=None,
        action=None,
        result=None
    ))]
    fn write(
        &self,
        py: Python<'_>,
        event_id: &str,
        text: &str,
        topic: Option<&str>,
        subject: Option<&str>,
        situation: Option<&str>,
        action: Option<&str>,
        result: Option<&str>,
    ) -> PyResult<i64> {
        run_locked(&self.0, py, |s| {
            s.write(WriteRequest {
                event_id,
                text,
                payload: None,
                topic,
                subject,
                situation,
                action,
                result,
                kind: None,
                outcome: None,
                proof: None,
                flags: 0,
                supersedes: &[],
                valid_from: None,
                valid_until: None,
                constraint: None,
            })
        })
    }

    fn write_batch(&self, py: Python<'_>, items: &Bound<'_, PyAny>) -> PyResult<Vec<i64>> {
        let owned = parse_write_batch_items(items, false)?;
        run_locked(&self.0, py, |s| execute_owned_write_batch(s, &owned))
    }

    #[pyo3(signature = (text, *, topic=None, subject=None, limit=8))]
    fn read(
        &self,
        py: Python<'_>,
        text: &str,
        topic: Option<&str>,
        subject: Option<&str>,
        limit: usize,
    ) -> PyResult<Vec<SearchHit>> {
        run_locked(&self.0, py, |s| {
            s.read(ReadQuery {
                text,
                topic,
                subject,
                situation: None,
                action: None,
                result: None,
                mask_result: true,
                limit,
                as_of: None,
                kind_filter: None,
                min_proof: None,
                include_retired: false,
            })
        })
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        text="",
        *,
        topic=None,
        subject=None,
        situation=None,
        action=None,
        max_results=10,
        max_chars=2800,
        snippet_chars=240,
        semantic_scoring=None,
        constraint=None
    ))]
    fn fetch(
        &self,
        py: Python<'_>,
        text: &str,
        topic: Option<&str>,
        subject: Option<&str>,
        situation: Option<&str>,
        action: Option<&str>,
        max_results: usize,
        max_chars: usize,
        snippet_chars: usize,
        semantic_scoring: Option<&str>,
        constraint: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<FetchResponse> {
        let parsed_scoring = parse_semantic_scoring(semantic_scoring)?;
        let parsed_constraint = parse_constraint_any(constraint)?;
        run_locked(&self.0, py, |s| {
            s.fetch(FetchQuery {
                text,
                topic,
                subject,
                situation,
                action,
                max_results,
                max_chars,
                snippet_chars,
                as_of: None,
                kind_filter: None,
                min_proof: None,
                include_retired: false,
                semantic_score_mode: parsed_scoring,
                constraint: parsed_constraint.as_ref(),
            })
        })
    }

    fn get(&self, py: Python<'_>, event_id: &str) -> PyResult<Option<Event>> {
        run_locked(&self.0, py, |s| s.get(event_id))
    }

    fn get_term_equivalence(
        &self,
        py: Python<'_>,
        term_a: &str,
        term_b: &str,
    ) -> PyResult<Option<TermRelationship>> {
        run_locked(&self.0, py, |s| s.get_term_equivalence(term_a, term_b))
    }

    #[pyo3(signature = (*, include_candidates=false, include_withdrawn=false, flagged_only=false))]
    fn list_term_equivalences(
        &self,
        py: Python<'_>,
        include_candidates: bool,
        include_withdrawn: bool,
        flagged_only: bool,
    ) -> PyResult<Vec<TermRelationship>> {
        run_locked(&self.0, py, |s| {
            s.list_term_equivalences_filtered(include_candidates, include_withdrawn, flagged_only)
        })
    }

    #[getter]
    fn origin_id(&self, py: Python<'_>) -> PyResult<String> {
        run_locked(&self.0, py, |s| Ok(s.origin_id().to_owned()))
    }

    #[getter]
    fn lineage_id(&self, py: Python<'_>) -> PyResult<Option<String>> {
        run_locked(&self.0, py, |s| Ok(s.lineage_id().map(str::to_owned)))
    }

    #[getter]
    fn writer_endpoint(&self, py: Python<'_>) -> PyResult<Option<String>> {
        run_locked(&self.0, py, |s| {
            Ok(s.writer_endpoint().map(str::to_owned))
        })
    }

    fn set_writer_endpoint(&self, py: Python<'_>, endpoint: Option<&str>) -> PyResult<()> {
        run_locked(&self.0, py, |s| s.set_writer_endpoint(endpoint))
    }

    fn publication_diagnostics(&self, py: Python<'_>) -> PyResult<PublicationDiagnostics> {
        run_locked(&self.0, py, |s| Ok(s.publication_diagnostics()))
    }

    fn reconcile_publication(&self, py: Python<'_>) -> PyResult<PublicationDiagnostics> {
        run_locked(&self.0, py, |s| s.reconcile_publication())
    }

    fn reset_publication_diagnostics(&self, py: Python<'_>) -> PyResult<()> {
        run_locked(&self.0, py, |s| {
            s.reset_publication_diagnostics();
            Ok(())
        })
    }

    #[getter]
    fn closed(&self) -> PyResult<bool> {
        let guard = self
            .0
            .lock()
            .map_err(|_| storage_err("session lock poisoned"))?;
        Ok(guard.is_none())
    }

    fn close(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| {
            let mut guard = self
                .0
                .lock()
                .map_err(|_| storage_err("session lock poisoned"))?;
            guard.take();
            Ok(())
        })
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyResult<Py<Self>> {
        let is_closed = {
            let guard = slf
                .0
                .lock()
                .map_err(|_| storage_err("session lock poisoned"))?;
            guard.is_none()
        };
        if is_closed {
            return Err(session_closed_err("Session is closed"));
        }
        Ok(slf.into())
    }

    #[pyo3(signature = (_exc_type=None, _exc_val=None, _exc_tb=None))]
    fn __exit__(
        &self,
        py: Python<'_>,
        _exc_type: Option<&Bound<'_, PyAny>>,
        _exc_val: Option<&Bound<'_, PyAny>>,
        _exc_tb: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<bool> {
        self.close(py)?;
        Ok(false)
    }
}

pub(super) fn inventory_to_pydict<'py>(
    py: Python<'py>,
    inv: &MemoryInventory,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("total_memories", inv.total_memories)?;
    dict.set_item("active_memories", inv.active_memories)?;
    dict.set_item("retired_memories", inv.retired_memories)?;
    dict.set_item("max_position", inv.max_position)?;
    dict.set_item("by_topic", &inv.by_topic)?;
    dict.set_item("by_subject", &inv.by_subject)?;
    dict.set_item("by_kind", &inv.by_kind)?;
    dict.set_item("by_outcome", &inv.by_outcome)?;
    dict.set_item("by_proof", &inv.by_proof)?;
    Ok(dict)
}

pub(super) fn dump_row_to_pydict<'py>(
    py: Python<'py>,
    row: &MemoryDumpRow,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("position", row.position)?;
    dict.set_item("event_id", &row.event_id)?;
    dict.set_item("topic", &row.topic)?;
    dict.set_item("subject", &row.subject)?;
    dict.set_item("situation", &row.situation)?;
    dict.set_item("action", &row.action)?;
    dict.set_item("result", &row.result)?;
    dict.set_item("kind", &row.kind)?;
    dict.set_item("outcome", &row.outcome)?;
    dict.set_item("proof", &row.proof)?;
    dict.set_item("retired", row.retired)?;
    dict.set_item("superseded_by", row.superseded_by.as_deref())?;
    dict.set_item("author", &row.author)?;
    dict.set_item("origin_id", &row.origin_id)?;
    dict.set_item("lineage_id", row.lineage_id.as_deref())?;
    dict.set_item("episode_id", row.episode_id.as_deref())?;
    dict.set_item("capture_reason", row.capture_reason.as_deref())?;
    dict.set_item("valid_from", row.valid_from)?;
    dict.set_item("valid_until", row.valid_until)?;
    dict.set_item("text", &row.text)?;
    dict.set_item("constraint", row.constraint.clone())?;
    Ok(dict)
}
