//! PyO3 native extension module (`cortex_memory._native`).

mod parse;
mod server;
mod session;
mod types;

use self::parse::parse_semantic_scoring;
use self::server::PyWriterServer;
use self::session::{PyLlmSession, PySession, dump_row_to_pydict, inventory_to_pydict};
use crate::core::session::{dump_memories_readonly, inspect_store_readonly};
use std::path::PathBuf;
use crate::retrieval::constraints::{ConstraintRecord, Direction, NumericConstraint};
use crate::retrieval::terms::{AutoTermOutcome, RetrievalAttribution};
use crate::write::admission::RememberDecision;
use crate::write::feedback::{FeedbackRecord, FeedbackSummary};
use crate::{
    CommitOutcomeStatus, Error, Event, FetchHit, FetchResponse, PartBreakdown,
    PublicationDiagnostics, PublicationFaultStage, SearchHit, TermEvidence, TermException,
    TermRelationship,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyType};

pyo3::create_exception!(
    cortex_memory,
    PublicationPendingError,
    PyRuntimeError,
    "Raised when a write durably committed to SQLite, but post-commit index publication and immediate reconciliation failed. Carries committed .positions, .event_ids, .scope, .detail, .status, .committed, and .published attributes."
);

struct RegisteredExceptions {
    validation: Py<PyType>,
    storage: Py<PyType>,
    publication_pending: Py<PyType>,
    session_closed: Py<PyType>,
}

static REGISTERED_EXCEPTIONS: PyOnceLock<RegisteredExceptions> = PyOnceLock::new();

#[pyfunction]
fn _register_exceptions(
    validation: &Bound<'_, PyType>,
    storage: &Bound<'_, PyType>,
    publication_pending: &Bound<'_, PyType>,
    session_closed: &Bound<'_, PyType>,
) {
    let _ = REGISTERED_EXCEPTIONS.set(
        validation.py(),
        RegisteredExceptions {
            validation: validation.clone().unbind(),
            storage: storage.clone().unbind(),
            publication_pending: publication_pending.clone().unbind(),
            session_closed: session_closed.clone().unbind(),
        },
    );
}

pub(super) fn validation_err(message: impl Into<String>) -> PyErr {
    let msg = message.into();
    Python::attach(|py| {
        if let Some(reg) = REGISTERED_EXCEPTIONS.get(py) {
            if let Ok(obj) = reg.validation.bind(py).call1((msg.clone(),)) {
                return PyErr::from_value(obj);
            }
        }
        PyValueError::new_err(msg)
    })
}

pub(super) fn storage_err(message: impl Into<String>) -> PyErr {
    let msg = message.into();
    Python::attach(|py| {
        if let Some(reg) = REGISTERED_EXCEPTIONS.get(py) {
            if let Ok(obj) = reg.storage.bind(py).call1((msg.clone(),)) {
                return PyErr::from_value(obj);
            }
        }
        PyRuntimeError::new_err(msg)
    })
}

pub(super) fn session_closed_err(message: impl Into<String>) -> PyErr {
    let msg = message.into();
    Python::attach(|py| {
        if let Some(reg) = REGISTERED_EXCEPTIONS.get(py) {
            if let Ok(obj) = reg.session_closed.bind(py).call1((msg.clone(),)) {
                return PyErr::from_value(obj);
            }
        }
        PyRuntimeError::new_err(msg)
    })
}

impl From<Error> for PyErr {
    fn from(error: Error) -> Self {
        match error {
            Error::Storage(_) => storage_err(error.to_string()),
            Error::ReusedId
            | Error::UnknownTarget { .. }
            | Error::AlreadySuperseded { .. }
            | Error::FeedbackConflict { .. }
            | Error::Validation(_) => validation_err(error.to_string()),
            Error::PublicationPending(pending) => Python::attach(|py| {
                let message = Error::PublicationPending(pending.clone()).to_string();
                let exc_obj = if let Some(reg) = REGISTERED_EXCEPTIONS.get(py) {
                    reg.publication_pending.bind(py).call1((message.clone(),))
                } else {
                    py.get_type::<PublicationPendingError>()
                        .call1((message.clone(),))
                };
                match exc_obj {
                    Ok(obj) => {
                        let _ = obj.setattr("scope", &pending.scope);
                        let _ = obj.setattr("positions", pending.positions.clone());
                        let _ = obj.setattr("event_ids", pending.event_ids.clone());
                        let _ = obj.setattr("detail", &pending.detail);
                        let _ = obj.setattr(
                            "status",
                            CommitOutcomeStatus::CommittedPublicationPending.as_str(),
                        );
                        let _ = obj.setattr("committed", true);
                        let _ = obj.setattr("published", false);
                        PyErr::from_value(obj)
                    }
                    Err(_) => PublicationPendingError::new_err(message),
                }
            }),
        }
    }
}

#[pyfunction]
#[pyo3(signature = (count=100_000, queries=100))]
fn benchmark_gear1<'py>(
    py: Python<'py>,
    count: usize,
    queries: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let result = py.detach(|| crate::retrieval::index::benchmark_gear1(count, queries));
    let dict = PyDict::new(py);
    dict.set_item("count", result.count)?;
    dict.set_item("build_ms", result.build_ms)?;
    dict.set_item("fast_lane_p95_ms", result.fast_lane_p95_ms)?;
    dict.set_item("fuzzy_scan_p95_ms", result.fuzzy_scan_p95_ms)?;
    dict.set_item("fast_lane_hits", result.fast_lane_hits)?;
    dict.set_item("fuzzy_hits", result.fuzzy_hits)?;
    Ok(dict)
}

fn mode_metrics_to_pydict<'py>(
    py: Python<'py>,
    m: &crate::retrieval::index::FetchModeMetrics,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item(
        "paraphrase_anchored_recall_pct",
        m.paraphrase_anchored_recall_pct,
    )?;
    dict.set_item(
        "paraphrase_widened_recall_pct",
        m.paraphrase_widened_recall_pct,
    )?;
    dict.set_item("paraphrase_recall_pct", m.paraphrase_recall_pct)?;
    dict.set_item("paraphrase_top1_pct", m.paraphrase_top1_pct)?;
    dict.set_item("synonym_anchored_recall_pct", m.synonym_anchored_recall_pct)?;
    dict.set_item("synonym_widened_recall_pct", m.synonym_widened_recall_pct)?;
    dict.set_item("synonym_recall_pct", m.synonym_recall_pct)?;
    dict.set_item("synonym_top1_pct", m.synonym_top1_pct)?;
    dict.set_item(
        "combined_paraphrase_recall_pct",
        m.combined_paraphrase_recall_pct,
    )?;
    dict.set_item("combined_paraphrase_top1_pct", m.combined_paraphrase_top1_pct)?;
    dict.set_item("negative_fp_rate_pct", m.negative_fp_rate_pct)?;
    dict.set_item("negative_no_match_pct", m.negative_no_match_pct)?;
    dict.set_item("wrong_action_top1_pct", m.wrong_action_top1_pct)?;
    dict.set_item(
        "actionless_fact_retention_pct",
        m.actionless_fact_retention_pct,
    )?;
    dict.set_item(
        "exception_pair_retention_pct",
        m.exception_pair_retention_pct,
    )?;
    dict.set_item("copied_support_exact_pct", m.copied_support_exact_pct)?;
    dict.set_item("conflict_detected_pct", m.conflict_detected_pct)?;
    dict.set_item("busy_subject_mean_hits", m.busy_subject_mean_hits)?;
    dict.set_item("llm_shadow_error_pct", m.llm_shadow_error_pct)?;
    dict.set_item("llm_fake_conflict_pct", m.llm_fake_conflict_pct)?;
    dict.set_item("top_hit_precision_pct", m.top_hit_precision_pct)?;
    dict.set_item("mean_hits_all", m.mean_hits_all)?;
    dict.set_item("mean_hits_matched", m.mean_hits_matched)?;
    dict.set_item("fast_lane_p95_ms", m.fast_lane_p95_ms)?;
    dict.set_item("fuzzy_scan_p95_ms", m.fuzzy_scan_p95_ms)?;
    dict.set_item("fallback_anchored_p95_ms", m.fallback_anchored_p95_ms)?;
    dict.set_item("fallback_widened_p95_ms", m.fallback_widened_p95_ms)?;
    dict.set_item("oov_miss_p95_ms", m.oov_miss_p95_ms)?;
    dict.set_item("query_embed_p95_ms", m.query_embed_p95_ms)?;
    dict.set_item("table_build_mean_us", m.table_build_mean_us)?;
    dict.set_item("table_build_p95_us", m.table_build_p95_us)?;
    Ok(dict)
}

#[pyfunction]
#[pyo3(signature = (count=100_000, slice_queries=100, seed=None, semantic_scoring=None, rerank=None))]
fn benchmark_fetch<'py>(
    py: Python<'py>,
    count: usize,
    slice_queries: usize,
    seed: Option<u64>,
    semantic_scoring: Option<&str>,
    rerank: Option<bool>,
) -> PyResult<Bound<'py, PyDict>> {
    let resolved_seed = seed.unwrap_or(crate::retrieval::index::CANONICAL_BENCH_SEED);
    let mut cfg = crate::retrieval::index::FetchConfig::DEFAULT;
    if let Some(mode) = parse_semantic_scoring(semantic_scoring)? {
        cfg.semantic_score_mode = mode;
    }
    if let Some(enabled) = rerank {
        cfg.sem_rerank_enabled = enabled;
    }
    let result = py.detach(|| {
        crate::retrieval::index::benchmark_fetch_with_seed_and_config(count, slice_queries, resolved_seed, &cfg)
    });
    let dict = PyDict::new(py);
    dict.set_item("count", result.count)?;
    dict.set_item("build_ms", result.build_ms)?;
    dict.set_item("atom_build_ms", result.atom_build_ms)?;
    dict.set_item("semantic_build_ms", result.semantic_build_ms)?;
    dict.set_item("write_embed_mean_us", result.write_embed_mean_us)?;
    dict.set_item("write_embed_p95_us", result.write_embed_p95_us)?;
    dict.set_item("batch_embed_us_per_memory", result.batch_embed_us_per_memory)?;
    dict.set_item("atoms_ram_bytes", result.atoms_ram_bytes)?;
    dict.set_item("atoms_disk_bytes", result.atoms_disk_bytes)?;
    dict.set_item("semantic_ram_bytes", result.semantic_ram_bytes)?;
    dict.set_item("semantic_disk_bytes", result.semantic_disk_bytes)?;
    dict.set_item("model_ram_bytes", result.model_ram_bytes)?;
    dict.set_item("model_id", result.model_id)?;
    dict.set_item("semantic_scoring", result.semantic_scoring)?;
    dict.set_item("fast_lane_p95_ms", result.fast_lane_p95_ms)?;
    dict.set_item("fuzzy_scan_p95_ms", result.fuzzy_scan_p95_ms)?;
    dict.set_item("fallback_anchored_p95_ms", result.fallback_anchored_p95_ms)?;
    dict.set_item("fallback_widened_p95_ms", result.fallback_widened_p95_ms)?;
    dict.set_item("oov_miss_p95_ms", result.oov_miss_p95_ms)?;
    dict.set_item("query_embed_p95_ms", result.query_embed_p95_ms)?;
    dict.set_item("table_build_mean_us", result.table_build_mean_us)?;
    dict.set_item("table_build_p95_us", result.table_build_p95_us)?;
    dict.set_item(
        "paraphrase_anchored_recall_pct",
        result.paraphrase_anchored_recall_pct,
    )?;
    dict.set_item(
        "paraphrase_widened_recall_pct",
        result.paraphrase_widened_recall_pct,
    )?;
    dict.set_item("paraphrase_recall_pct", result.paraphrase_recall_pct)?;
    dict.set_item("paraphrase_top1_pct", result.paraphrase_top1_pct)?;
    dict.set_item(
        "synonym_anchored_recall_pct",
        result.synonym_anchored_recall_pct,
    )?;
    dict.set_item(
        "synonym_widened_recall_pct",
        result.synonym_widened_recall_pct,
    )?;
    dict.set_item("synonym_recall_pct", result.synonym_recall_pct)?;
    dict.set_item("synonym_top1_pct", result.synonym_top1_pct)?;
    dict.set_item(
        "combined_paraphrase_recall_pct",
        result.combined_paraphrase_recall_pct,
    )?;
    dict.set_item(
        "combined_paraphrase_top1_pct",
        result.combined_paraphrase_top1_pct,
    )?;
    dict.set_item("negative_fp_rate_pct", result.negative_fp_rate_pct)?;
    dict.set_item("negative_no_match_pct", result.negative_no_match_pct)?;
    dict.set_item("wrong_action_top1_pct", result.wrong_action_top1_pct)?;
    dict.set_item(
        "actionless_fact_retention_pct",
        result.actionless_fact_retention_pct,
    )?;
    dict.set_item(
        "exception_pair_retention_pct",
        result.exception_pair_retention_pct,
    )?;
    dict.set_item("copied_support_exact_pct", result.copied_support_exact_pct)?;
    dict.set_item("conflict_detected_pct", result.conflict_detected_pct)?;
    dict.set_item("busy_subject_mean_hits", result.busy_subject_mean_hits)?;
    dict.set_item("llm_shadow_error_pct", result.llm_shadow_error_pct)?;
    dict.set_item("llm_fake_conflict_pct", result.llm_fake_conflict_pct)?;
    dict.set_item("top_hit_precision_pct", result.top_hit_precision_pct)?;
    dict.set_item("mean_hits_all", result.mean_hits_all)?;
    dict.set_item("mean_hits_matched", result.mean_hits_matched)?;
    Ok(dict)
}

#[pyfunction]
#[pyo3(signature = (count=100_000, slice_queries=100, seed=None, semantic_scoring=None, rerank=None))]
fn benchmark_fetch_modes<'py>(
    py: Python<'py>,
    count: usize,
    slice_queries: usize,
    seed: Option<u64>,
    semantic_scoring: Option<&str>,
    rerank: Option<bool>,
) -> PyResult<Bound<'py, PyDict>> {
    let resolved_seed = seed.unwrap_or(crate::retrieval::index::CANONICAL_BENCH_SEED);
    let resolved_scoring = parse_semantic_scoring(semantic_scoring)?
        .unwrap_or(crate::retrieval::index::FetchConfig::DEFAULT.semantic_score_mode);
    let resolved_rerank = rerank.unwrap_or(crate::retrieval::index::FetchConfig::DEFAULT.sem_rerank_enabled);
    let result = py.detach(|| {
        crate::retrieval::index::benchmark_fetch_modes_with_seed_and_options(
            count,
            slice_queries,
            resolved_seed,
            resolved_scoring,
            resolved_rerank,
        )
    });
    let dict = PyDict::new(py);
    dict.set_item("count", result.count)?;
    dict.set_item("seed", result.seed)?;
    dict.set_item("atom_build_ms", result.atom_build_ms)?;
    dict.set_item("semantic_build_ms", result.semantic_build_ms)?;
    dict.set_item("write_embed_mean_us", result.write_embed_mean_us)?;
    dict.set_item("write_embed_p95_us", result.write_embed_p95_us)?;
    dict.set_item("batch_embed_us_per_memory", result.batch_embed_us_per_memory)?;
    dict.set_item("atoms_ram_bytes", result.atoms_ram_bytes)?;
    dict.set_item("atoms_disk_bytes", result.atoms_disk_bytes)?;
    dict.set_item("semantic_ram_bytes", result.semantic_ram_bytes)?;
    dict.set_item("semantic_disk_bytes", result.semantic_disk_bytes)?;
    dict.set_item("model_ram_bytes", result.model_ram_bytes)?;
    dict.set_item("model_id", result.model_id)?;
    dict.set_item("semantic_scoring", result.semantic_scoring)?;
    dict.set_item(
        "lexical_only",
        mode_metrics_to_pydict(py, &result.lexical_only)?,
    )?;
    dict.set_item(
        "hybrid_fallback",
        mode_metrics_to_pydict(py, &result.hybrid_fallback)?,
    )?;
    dict.set_item(
        "semantic_only",
        mode_metrics_to_pydict(py, &result.semantic_only)?,
    )?;

    let mut curve = Vec::with_capacity(result.cutoff_curve.len());
    for pt in &result.cutoff_curve {
        let pdict = mode_metrics_to_pydict(py, &pt.metrics)?;
        pdict.set_item("delta", pt.delta)?;
        pdict.set_item("sem_fixed_max_subject", pt.sem_fixed_max_subject)?;
        pdict.set_item("sem_fixed_max_topic_single", pt.sem_fixed_max_topic_single)?;
        pdict.set_item("sem_fixed_max_topic_dual", pt.sem_fixed_max_topic_dual)?;
        pdict.set_item("sem_fixed_max_fuzzy_single", pt.sem_fixed_max_fuzzy_single)?;
        pdict.set_item("sem_fixed_max_fuzzy_dual", pt.sem_fixed_max_fuzzy_dual)?;
        curve.push(pdict);
    }
    dict.set_item("cutoff_curve", curve)?;
    Ok(dict)
}

#[pyfunction]
fn set_write_profiling(enabled: bool) {
    crate::set_write_profiling_enabled(enabled);
}

#[pyfunction]
fn reset_write_profile() {
    crate::reset_write_profile();
}

#[pyfunction]
fn write_profile_snapshot<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let s = crate::write_profile_snapshot();
    let d = PyDict::new(py);
    d.set_item("calls", s.calls)?;
    d.set_item("memories_submitted", s.memories_submitted)?;
    d.set_item("memories_committed", s.memories_committed)?;
    d.set_item("group_commits", s.group_commits)?;
    d.set_item("validate_compile_ms", s.validate_compile_ns as f64 / 1e6)?;
    d.set_item("embed_ms", s.embed_ns as f64 / 1e6)?;
    d.set_item("coordinator_queue_ms", s.coordinator_queue_ns as f64 / 1e6)?;
    d.set_item("sqlite_mutex_wait_ms", s.sqlite_mutex_wait_ns as f64 / 1e6)?;
    d.set_item(
        "sqlite_begin_immediate_ms",
        s.sqlite_begin_immediate_ns as f64 / 1e6,
    )?;
    d.set_item("journal_insert_ms", s.journal_insert_ns as f64 / 1e6)?;
    d.set_item("journal_commit_ms", s.journal_commit_ns as f64 / 1e6)?;
    d.set_item("xproc_catchup_ms", s.xproc_catchup_ns as f64 / 1e6)?;
    d.set_item("xproc_catchup_calls", s.xproc_catchup_calls)?;
    d.set_item("xproc_catchup_events", s.xproc_catchup_events)?;
    d.set_item("sync_lock_wait_ms", s.sync_lock_wait_ns as f64 / 1e6)?;
    d.set_item("sidecar_lock_acq_ms", s.sidecar_lock_acq_ns as f64 / 1e6)?;
    d.set_item("in_memory_pub_ms", s.in_memory_pub_ns as f64 / 1e6)?;
    d.set_item(
        "sidecar_atoms_persist_ms",
        s.sidecar_atoms_persist_ns as f64 / 1e6,
    )?;
    d.set_item(
        "sidecar_sem_persist_ms",
        s.sidecar_sem_persist_ns as f64 / 1e6,
    )?;
    d.set_item("sidecar_atoms_appends", s.sidecar_atoms_appends)?;
    d.set_item("sidecar_atoms_compactions", s.sidecar_atoms_compactions)?;
    d.set_item("sidecar_atoms_tail_inspects", s.sidecar_atoms_tail_inspects)?;
    d.set_item("sidecar_atoms_append_bytes", s.sidecar_atoms_append_bytes)?;
    d.set_item(
        "sidecar_atoms_compact_bytes",
        s.sidecar_atoms_compact_bytes,
    )?;
    d.set_item("sidecar_sem_appends", s.sidecar_sem_appends)?;
    d.set_item("sidecar_sem_compactions", s.sidecar_sem_compactions)?;
    d.set_item("sidecar_sem_rebuilds", s.sidecar_sem_rebuilds)?;
    d.set_item("sidecar_sem_tail_inspects", s.sidecar_sem_tail_inspects)?;
    d.set_item("sidecar_sem_append_bytes", s.sidecar_sem_append_bytes)?;
    d.set_item("sidecar_sem_compact_bytes", s.sidecar_sem_compact_bytes)?;
    d.set_item("ipc_calls", s.ipc_calls)?;
    d.set_item("ipc_roundtrip_ms", s.ipc_roundtrip_ns as f64 / 1e6)?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (publish_failures=0, reconcile_failures=0, *, stage="before_ram", scope=None))]
fn _set_publication_fault_injection(
    publish_failures: u64,
    reconcile_failures: u64,
    stage: &str,
    scope: Option<String>,
) -> PyResult<()> {
    let parsed_stage =
        PublicationFaultStage::from_str_name(stage).map_err(validation_err)?;
    crate::set_publication_fault_injection(publish_failures, reconcile_failures, parsed_stage, scope);
    Ok(())
}

#[pyfunction]
fn _clear_publication_fault_injection() {
    crate::clear_publication_fault_injection();
}

#[pyfunction]
fn _inspect_store_readonly<'py>(
    py: Python<'py>,
    path: PathBuf,
    scope: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let inspected = py.detach(|| inspect_store_readonly(&path, scope))?;
    let dict = PyDict::new(py);
    dict.set_item("inventory", inventory_to_pydict(py, &inspected.inventory)?)?;
    dict.set_item("synonyms", inspected.synonyms)?;
    dict.set_item("feedback", inspected.feedback)?;
    dict.set_item("publication", inspected.publication)?;
    dict.set_item(
        "atoms_sidecar_path",
        inspected
            .atoms_sidecar_path
            .map(|p| p.to_string_lossy().into_owned()),
    )?;
    dict.set_item(
        "semantic_sidecar_path",
        inspected
            .semantic_sidecar_path
            .map(|p| p.to_string_lossy().into_owned()),
    )?;
    Ok(dict)
}

#[pyfunction]
#[pyo3(signature = (path, scope, *, limit=None, topic=None, subject=None, include_retired=false))]
fn _dump_memories_readonly<'py>(
    py: Python<'py>,
    path: PathBuf,
    scope: &str,
    limit: Option<usize>,
    topic: Option<&str>,
    subject: Option<&str>,
    include_retired: bool,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    let rows = py.detach(|| dump_memories_readonly(&path, scope, limit, topic, subject, include_retired))?;
    rows.iter().map(|row| dump_row_to_pydict(py, row)).collect()
}


#[pymodule(name = "_native")]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add(
        "PublicationPendingError",
        module.py().get_type::<PublicationPendingError>(),
    )?;
    module.add_function(wrap_pyfunction!(_register_exceptions, module)?)?;
    module.add_class::<PySession>()?;
    module.add_class::<PyLlmSession>()?;
    module.add_class::<PyWriterServer>()?;
    module.add_class::<Event>()?;
    module.add_class::<RememberDecision>()?;
    module.add_class::<PublicationDiagnostics>()?;
    module.add_class::<FeedbackRecord>()?;
    module.add_class::<FeedbackSummary>()?;
    module.add_class::<SearchHit>()?;
    module.add_class::<FetchResponse>()?;
    module.add_class::<FetchHit>()?;
    module.add_class::<PartBreakdown>()?;
    module.add_class::<ConstraintRecord>()?;
    module.add_class::<Direction>()?;
    module.add_class::<NumericConstraint>()?;
    module.add_class::<TermRelationship>()?;
    module.add_class::<TermEvidence>()?;
    module.add_class::<TermException>()?;
    module.add_class::<RetrievalAttribution>()?;
    module.add_class::<AutoTermOutcome>()?;
    module.add_function(wrap_pyfunction!(benchmark_gear1, module)?)?;
    module.add_function(wrap_pyfunction!(benchmark_fetch, module)?)?;
    module.add_function(wrap_pyfunction!(benchmark_fetch_modes, module)?)?;
    module.add_function(wrap_pyfunction!(set_write_profiling, module)?)?;
    module.add_function(wrap_pyfunction!(reset_write_profile, module)?)?;
    module.add_function(wrap_pyfunction!(write_profile_snapshot, module)?)?;
    module.add_function(wrap_pyfunction!(_set_publication_fault_injection, module)?)?;
    module.add_function(wrap_pyfunction!(_clear_publication_fault_injection, module)?)?;
    module.add_function(wrap_pyfunction!(_inspect_store_readonly, module)?)?;
    module.add_function(wrap_pyfunction!(_dump_memories_readonly, module)?)?;
    Ok(())
}
