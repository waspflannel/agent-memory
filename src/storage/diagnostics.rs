//! Write-path profiling counters, publication diagnostics, and fault-injection hooks.

use crate::Error;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

#[derive(Debug, Default, Clone, Copy)]
pub struct WriteProfileSnapshot {
    pub calls: u64,
    pub memories_submitted: u64,
    pub memories_committed: u64,
    pub group_commits: u64,
    pub validate_compile_ns: u64,
    pub embed_ns: u64,
    pub coordinator_queue_ns: u64,
    pub sqlite_mutex_wait_ns: u64,
    pub sqlite_begin_immediate_ns: u64,
    pub journal_insert_ns: u64,
    pub journal_commit_ns: u64,
    pub xproc_catchup_ns: u64,
    pub xproc_catchup_calls: u64,
    pub xproc_catchup_events: u64,
    pub sync_lock_wait_ns: u64,
    pub sidecar_lock_acq_ns: u64,
    pub in_memory_pub_ns: u64,
    pub sidecar_atoms_persist_ns: u64,
    pub sidecar_sem_persist_ns: u64,
    pub sidecar_atoms_appends: u64,
    pub sidecar_atoms_compactions: u64,
    pub sidecar_atoms_tail_inspects: u64,
    pub sidecar_atoms_append_bytes: u64,
    pub sidecar_atoms_compact_bytes: u64,
    pub sidecar_sem_appends: u64,
    pub sidecar_sem_compactions: u64,
    pub sidecar_sem_rebuilds: u64,
    pub sidecar_sem_tail_inspects: u64,
    pub sidecar_sem_append_bytes: u64,
    pub sidecar_sem_compact_bytes: u64,
    pub ipc_calls: u64,
    pub ipc_roundtrip_ns: u64,
}

pub(crate) struct WriteProfileCounters {
    pub(crate) calls: AtomicU64,
    pub(crate) memories_submitted: AtomicU64,
    pub(crate) memories_committed: AtomicU64,
    pub(crate) group_commits: AtomicU64,
    pub(crate) validate_compile_ns: AtomicU64,
    pub(crate) embed_ns: AtomicU64,
    pub(crate) coordinator_queue_ns: AtomicU64,
    pub(crate) sqlite_mutex_wait_ns: AtomicU64,
    pub(crate) sqlite_begin_immediate_ns: AtomicU64,
    pub(crate) journal_insert_ns: AtomicU64,
    pub(crate) journal_commit_ns: AtomicU64,
    pub(crate) xproc_catchup_ns: AtomicU64,
    pub(crate) xproc_catchup_calls: AtomicU64,
    pub(crate) xproc_catchup_events: AtomicU64,
    pub(crate) sync_lock_wait_ns: AtomicU64,
    pub(crate) sidecar_lock_acq_ns: AtomicU64,
    pub(crate) in_memory_pub_ns: AtomicU64,
    pub(crate) sidecar_atoms_persist_ns: AtomicU64,
    pub(crate) sidecar_sem_persist_ns: AtomicU64,
    pub(crate) sidecar_atoms_appends: AtomicU64,
    pub(crate) sidecar_atoms_compactions: AtomicU64,
    pub(crate) sidecar_atoms_tail_inspects: AtomicU64,
    pub(crate) sidecar_atoms_append_bytes: AtomicU64,
    pub(crate) sidecar_atoms_compact_bytes: AtomicU64,
    pub(crate) sidecar_sem_appends: AtomicU64,
    pub(crate) sidecar_sem_compactions: AtomicU64,
    pub(crate) sidecar_sem_rebuilds: AtomicU64,
    pub(crate) sidecar_sem_tail_inspects: AtomicU64,
    pub(crate) sidecar_sem_append_bytes: AtomicU64,
    pub(crate) sidecar_sem_compact_bytes: AtomicU64,
    pub(crate) ipc_calls: AtomicU64,
    pub(crate) ipc_roundtrip_ns: AtomicU64,
}

impl WriteProfileCounters {
    const fn new() -> Self {
        Self {
            calls: AtomicU64::new(0),
            memories_submitted: AtomicU64::new(0),
            memories_committed: AtomicU64::new(0),
            group_commits: AtomicU64::new(0),
            validate_compile_ns: AtomicU64::new(0),
            embed_ns: AtomicU64::new(0),
            coordinator_queue_ns: AtomicU64::new(0),
            sqlite_mutex_wait_ns: AtomicU64::new(0),
            sqlite_begin_immediate_ns: AtomicU64::new(0),
            journal_insert_ns: AtomicU64::new(0),
            journal_commit_ns: AtomicU64::new(0),
            xproc_catchup_ns: AtomicU64::new(0),
            xproc_catchup_calls: AtomicU64::new(0),
            xproc_catchup_events: AtomicU64::new(0),
            sync_lock_wait_ns: AtomicU64::new(0),
            sidecar_lock_acq_ns: AtomicU64::new(0),
            in_memory_pub_ns: AtomicU64::new(0),
            sidecar_atoms_persist_ns: AtomicU64::new(0),
            sidecar_sem_persist_ns: AtomicU64::new(0),
            sidecar_atoms_appends: AtomicU64::new(0),
            sidecar_atoms_compactions: AtomicU64::new(0),
            sidecar_atoms_tail_inspects: AtomicU64::new(0),
            sidecar_atoms_append_bytes: AtomicU64::new(0),
            sidecar_atoms_compact_bytes: AtomicU64::new(0),
            sidecar_sem_appends: AtomicU64::new(0),
            sidecar_sem_compactions: AtomicU64::new(0),
            sidecar_sem_rebuilds: AtomicU64::new(0),
            sidecar_sem_tail_inspects: AtomicU64::new(0),
            sidecar_sem_append_bytes: AtomicU64::new(0),
            sidecar_sem_compact_bytes: AtomicU64::new(0),
            ipc_calls: AtomicU64::new(0),
            ipc_roundtrip_ns: AtomicU64::new(0),
        }
    }
}

static WRITE_PROFILE_ENABLED: AtomicBool = AtomicBool::new(false);
static WRITE_PROFILE_ENV_INIT: OnceLock<()> = OnceLock::new();
pub(crate) static WRITE_PROFILE: WriteProfileCounters = WriteProfileCounters::new();

#[inline]
pub(crate) fn write_profiling_enabled() -> bool {
    WRITE_PROFILE_ENV_INIT.get_or_init(|| {
        if std::env::var("CORTEX_WRITE_PROFILE")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        {
            WRITE_PROFILE_ENABLED.store(true, Ordering::Relaxed);
        }
    });
    WRITE_PROFILE_ENABLED.load(Ordering::Relaxed)
}

pub fn set_write_profiling_enabled(enabled: bool) {
    WRITE_PROFILE_ENV_INIT.get_or_init(|| {});
    WRITE_PROFILE_ENABLED.store(enabled, Ordering::Relaxed);
}

pub fn reset_write_profile() {
    let c = &WRITE_PROFILE;
    c.calls.store(0, Ordering::Relaxed);
    c.memories_submitted.store(0, Ordering::Relaxed);
    c.memories_committed.store(0, Ordering::Relaxed);
    c.group_commits.store(0, Ordering::Relaxed);
    c.validate_compile_ns.store(0, Ordering::Relaxed);
    c.embed_ns.store(0, Ordering::Relaxed);
    c.coordinator_queue_ns.store(0, Ordering::Relaxed);
    c.sqlite_mutex_wait_ns.store(0, Ordering::Relaxed);
    c.sqlite_begin_immediate_ns.store(0, Ordering::Relaxed);
    c.journal_insert_ns.store(0, Ordering::Relaxed);
    c.journal_commit_ns.store(0, Ordering::Relaxed);
    c.xproc_catchup_ns.store(0, Ordering::Relaxed);
    c.xproc_catchup_calls.store(0, Ordering::Relaxed);
    c.xproc_catchup_events.store(0, Ordering::Relaxed);
    c.sync_lock_wait_ns.store(0, Ordering::Relaxed);
    c.sidecar_lock_acq_ns.store(0, Ordering::Relaxed);
    c.in_memory_pub_ns.store(0, Ordering::Relaxed);
    c.sidecar_atoms_persist_ns.store(0, Ordering::Relaxed);
    c.sidecar_sem_persist_ns.store(0, Ordering::Relaxed);
    c.sidecar_atoms_appends.store(0, Ordering::Relaxed);
    c.sidecar_atoms_compactions.store(0, Ordering::Relaxed);
    c.sidecar_atoms_tail_inspects.store(0, Ordering::Relaxed);
    c.sidecar_atoms_append_bytes.store(0, Ordering::Relaxed);
    c.sidecar_atoms_compact_bytes.store(0, Ordering::Relaxed);
    c.sidecar_sem_appends.store(0, Ordering::Relaxed);
    c.sidecar_sem_compactions.store(0, Ordering::Relaxed);
    c.sidecar_sem_rebuilds.store(0, Ordering::Relaxed);
    c.sidecar_sem_tail_inspects.store(0, Ordering::Relaxed);
    c.sidecar_sem_append_bytes.store(0, Ordering::Relaxed);
    c.sidecar_sem_compact_bytes.store(0, Ordering::Relaxed);
    c.ipc_calls.store(0, Ordering::Relaxed);
    c.ipc_roundtrip_ns.store(0, Ordering::Relaxed);
}

pub fn write_profile_snapshot() -> WriteProfileSnapshot {
    let c = &WRITE_PROFILE;
    WriteProfileSnapshot {
        calls: c.calls.load(Ordering::Relaxed),
        memories_submitted: c.memories_submitted.load(Ordering::Relaxed),
        memories_committed: c.memories_committed.load(Ordering::Relaxed),
        group_commits: c.group_commits.load(Ordering::Relaxed),
        validate_compile_ns: c.validate_compile_ns.load(Ordering::Relaxed),
        embed_ns: c.embed_ns.load(Ordering::Relaxed),
        coordinator_queue_ns: c.coordinator_queue_ns.load(Ordering::Relaxed),
        sqlite_mutex_wait_ns: c.sqlite_mutex_wait_ns.load(Ordering::Relaxed),
        sqlite_begin_immediate_ns: c.sqlite_begin_immediate_ns.load(Ordering::Relaxed),
        journal_insert_ns: c.journal_insert_ns.load(Ordering::Relaxed),
        journal_commit_ns: c.journal_commit_ns.load(Ordering::Relaxed),
        xproc_catchup_ns: c.xproc_catchup_ns.load(Ordering::Relaxed),
        xproc_catchup_calls: c.xproc_catchup_calls.load(Ordering::Relaxed),
        xproc_catchup_events: c.xproc_catchup_events.load(Ordering::Relaxed),
        sync_lock_wait_ns: c.sync_lock_wait_ns.load(Ordering::Relaxed),
        sidecar_lock_acq_ns: c.sidecar_lock_acq_ns.load(Ordering::Relaxed),
        in_memory_pub_ns: c.in_memory_pub_ns.load(Ordering::Relaxed),
        sidecar_atoms_persist_ns: c.sidecar_atoms_persist_ns.load(Ordering::Relaxed),
        sidecar_sem_persist_ns: c.sidecar_sem_persist_ns.load(Ordering::Relaxed),
        sidecar_atoms_appends: c.sidecar_atoms_appends.load(Ordering::Relaxed),
        sidecar_atoms_compactions: c.sidecar_atoms_compactions.load(Ordering::Relaxed),
        sidecar_atoms_tail_inspects: c.sidecar_atoms_tail_inspects.load(Ordering::Relaxed),
        sidecar_atoms_append_bytes: c.sidecar_atoms_append_bytes.load(Ordering::Relaxed),
        sidecar_atoms_compact_bytes: c.sidecar_atoms_compact_bytes.load(Ordering::Relaxed),
        sidecar_sem_appends: c.sidecar_sem_appends.load(Ordering::Relaxed),
        sidecar_sem_compactions: c.sidecar_sem_compactions.load(Ordering::Relaxed),
        sidecar_sem_rebuilds: c.sidecar_sem_rebuilds.load(Ordering::Relaxed),
        sidecar_sem_tail_inspects: c.sidecar_sem_tail_inspects.load(Ordering::Relaxed),
        sidecar_sem_append_bytes: c.sidecar_sem_append_bytes.load(Ordering::Relaxed),
        sidecar_sem_compact_bytes: c.sidecar_sem_compact_bytes.load(Ordering::Relaxed),
        ipc_calls: c.ipc_calls.load(Ordering::Relaxed),
        ipc_roundtrip_ns: c.ipc_roundtrip_ns.load(Ordering::Relaxed),
    }
}

#[inline]
pub(crate) fn record_ipc_roundtrip_ns(ns: u64) {
    WRITE_PROFILE.ipc_calls.fetch_add(1, Ordering::Relaxed);
    WRITE_PROFILE.ipc_roundtrip_ns.fetch_add(ns, Ordering::Relaxed);
}

#[inline]
pub(crate) fn record_validate_compile_ns(ns: u64) {
    WRITE_PROFILE.validate_compile_ns.fetch_add(ns, Ordering::Relaxed);
}

#[inline]
pub(crate) fn record_embed_ns(ns: u64) {
    WRITE_PROFILE.embed_ns.fetch_add(ns, Ordering::Relaxed);
}

#[inline]
pub(crate) fn record_write_call(memories: usize) {
    WRITE_PROFILE.calls.fetch_add(1, Ordering::Relaxed);
    WRITE_PROFILE
        .memories_submitted
        .fetch_add(memories as u64, Ordering::Relaxed);
}

#[inline]
pub(crate) fn elapsed_ns(start: Option<Instant>) -> u64 {
    start.map_or(0, |t| t.elapsed().as_nanos().min(u64::MAX as u128) as u64)
}

pub(crate) fn io_storage_err(msg: impl Into<String>) -> Error {
    Error::Storage(rusqlite::Error::SqliteFailure(
        rusqlite::ffi::Error::new(rusqlite::ffi::SQLITE_IOERR),
        Some(msg.into()),
    ))
}

/// Lightweight per-scope publication and recovery diagnostics.
/// Stored strictly in memory outside the SQLite journal and retrieval indexes so
/// diagnostics never appear as memories.
#[cfg_attr(
    feature = "python",
    pyo3::pyclass(frozen, get_all, module = "cortex_memory")
)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PublicationDiagnostics {
    pub scope: String,
    pub publication_pending: bool,
    pub pending_through: i64,
    pub indexed_through: i64,
    pub publication_failures: u64,
    pub recovery_attempts: u64,
    pub recovery_successes: u64,
    pub recovery_failures: u64,
    pub retry_reconciliations: u64,
    pub last_error: Option<String>,
    pub last_pending_positions: Vec<i64>,
    pub last_pending_event_ids: Vec<String>,
}

#[derive(Debug, Default)]
pub(crate) struct PublicationDiagnosticsState {
    pub(crate) publication_failures: u64,
    pub(crate) recovery_attempts: u64,
    pub(crate) recovery_successes: u64,
    pub(crate) recovery_failures: u64,
    pub(crate) retry_reconciliations: u64,
    pub(crate) last_error: Option<String>,
    pub(crate) last_pending_positions: Vec<i64>,
    pub(crate) last_pending_event_ids: Vec<String>,
}

/// Stage at which an opt-in post-commit publication fault is injected (for verification probes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PublicationFaultStage {
    /// Fail immediately after SQLite commit, before updating the in-memory index.
    BeforeRam,
    /// Fail after updating the in-memory index, before sidecar persistence completes.
    AfterRam,
}

impl PublicationFaultStage {
    pub fn from_str_name(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "before_ram" | "before-ram" => Ok(Self::BeforeRam),
            "after_ram" | "after-ram" => Ok(Self::AfterRam),
            other => Err(format!(
                "invalid fault stage {other:?} (expected 'before_ram' or 'after_ram')"
            )),
        }
    }
}

struct PublicationFaultConfig {
    publish_failures: u64,
    reconcile_failures: u64,
    stage: PublicationFaultStage,
    scope_filter: Option<String>,
}

impl Default for PublicationFaultConfig {
    fn default() -> Self {
        Self {
            publish_failures: 0,
            reconcile_failures: 0,
            stage: PublicationFaultStage::BeforeRam,
            scope_filter: None,
        }
    }
}

static FAULT_PUBLISH_ARMED: AtomicU64 = AtomicU64::new(0);
static FAULT_RECONCILE_ARMED: AtomicU64 = AtomicU64::new(0);
static FAULT_ENV_INIT: OnceLock<()> = OnceLock::new();
static FAULT_CONFIG: OnceLock<Mutex<PublicationFaultConfig>> = OnceLock::new();

fn apply_publication_fault_injection(
    publish_failures: u64,
    reconcile_failures: u64,
    stage: PublicationFaultStage,
    scope_filter: Option<String>,
) {
    let lock = FAULT_CONFIG.get_or_init(|| Mutex::new(PublicationFaultConfig::default()));
    let mut cfg = lock.lock().unwrap();
    cfg.publish_failures = publish_failures;
    cfg.reconcile_failures = reconcile_failures;
    cfg.stage = stage;
    cfg.scope_filter = scope_filter.filter(|s| !s.is_empty());
    FAULT_PUBLISH_ARMED.store(publish_failures, Ordering::Release);
    FAULT_RECONCILE_ARMED.store(reconcile_failures, Ordering::Release);
}

fn init_fault_injection_from_env() {
    FAULT_ENV_INIT.get_or_init(|| {
        let pub_n = std::env::var("CORTEX_INJECT_PUBLISH_FAILURES")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(0);
        let rec_n = std::env::var("CORTEX_INJECT_RECONCILE_FAILURES")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(0);
        if pub_n > 0 || rec_n > 0 {
            let stage = std::env::var("CORTEX_INJECT_FAULT_STAGE")
                .ok()
                .and_then(|v| PublicationFaultStage::from_str_name(&v).ok())
                .unwrap_or(PublicationFaultStage::BeforeRam);
            let scope = std::env::var("CORTEX_INJECT_FAULT_SCOPE")
                .ok()
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty());
            apply_publication_fault_injection(pub_n, rec_n, stage, scope);
        }
    });
}

/// Arm deterministic post-commit publication / reconciliation fault injection for verification
/// probes. Inert (zero lock overhead) when both counters are 0.
pub fn set_publication_fault_injection(
    publish_failures: u64,
    reconcile_failures: u64,
    stage: PublicationFaultStage,
    scope_filter: Option<String>,
) {
    FAULT_ENV_INIT.get_or_init(|| {});
    apply_publication_fault_injection(publish_failures, reconcile_failures, stage, scope_filter);
}

/// Disarm any active publication fault injection.
pub fn clear_publication_fault_injection() {
    set_publication_fault_injection(0, 0, PublicationFaultStage::BeforeRam, None);
}

#[inline]
pub(crate) fn take_injected_publish_failure(scope: &str, stage: PublicationFaultStage) -> Option<&'static str> {
    init_fault_injection_from_env();
    if FAULT_PUBLISH_ARMED.load(Ordering::Relaxed) == 0 {
        return None;
    }
    let lock = FAULT_CONFIG.get_or_init(|| Mutex::new(PublicationFaultConfig::default()));
    let mut cfg = lock.lock().unwrap();
    if cfg.publish_failures == 0 || cfg.stage != stage {
        return None;
    }
    if cfg
        .scope_filter
        .as_deref()
        .is_some_and(|target| target != scope)
    {
        return None;
    }
    cfg.publish_failures -= 1;
    FAULT_PUBLISH_ARMED.store(cfg.publish_failures, Ordering::Release);
    Some(match stage {
        PublicationFaultStage::BeforeRam => {
            "injected post-commit publication failure (before_ram)"
        }
        PublicationFaultStage::AfterRam => "injected post-commit publication failure (after_ram)",
    })
}

#[inline]
pub(crate) fn take_injected_reconcile_failure(scope: &str) -> Option<&'static str> {
    init_fault_injection_from_env();
    if FAULT_RECONCILE_ARMED.load(Ordering::Relaxed) == 0 {
        return None;
    }
    let lock = FAULT_CONFIG.get_or_init(|| Mutex::new(PublicationFaultConfig::default()));
    let mut cfg = lock.lock().unwrap();
    if cfg.reconcile_failures == 0 {
        return None;
    }
    if cfg
        .scope_filter
        .as_deref()
        .is_some_and(|target| target != scope)
    {
        return None;
    }
    cfg.reconcile_failures -= 1;
    FAULT_RECONCILE_ARMED.store(cfg.reconcile_failures, Ordering::Release);
    Some("injected journal-tail reconciliation failure")
}
