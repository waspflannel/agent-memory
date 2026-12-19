//! Scoped host and untrusted-LLM memory sessions.

mod fetch;
mod inspect;

pub use inspect::{
    MemoryDumpRow, MemoryInventory, ReadonlyStoreInspection, dump_memories_readonly,
    inspect_store_readonly,
};

use crate::core::atom::{MemoryKind, Outcome, ProofLevel};
use crate::core::compiler::{
    DeterministicSplitter, MemorySplitter, ReadQuery, SessionRole, ValidationError, WriteRequest,
    validate_and_compile_query, validate_and_compile_write, validate_episode_id,
    validate_event_id, validate_lineage_id, validate_origin_id, validate_text_shape,
    validate_validity_interval,
};
use crate::core::error::{CommitOutcomeStatus, Error, PublicationPendingError};
use crate::core::types::{Event, SearchHit};
use crate::retrieval::index::{OperationIndexStats, SearchParams};
use crate::retrieval::semantic::SemanticBands;
use crate::retrieval::terms::{
    TermEvidenceSource, TermRelationship, add_term_exception_in_db, get_term_equivalence_in_db,
    learn_term_equivalence_in_db, list_term_equivalences_in_db, remove_term_exception_in_db,
    withdraw_term_equivalence_in_db,
};
use crate::storage::writer_ipc::WriterClient;
use crate::storage::{
    DbCoordinator, PreparedWrite, PublicationDiagnostics, SharedScope, WriteCommitStatus,
    WriteOutcome, check_existing_event_id, commit_direct_on_connection,
    find_exact_episode_duplicate, load_supersedes, read_event_row, record_embed_ns,
    record_validate_compile_ns, record_write_call, write_profiling_enabled,
};
use crate::write::admission::{
    AdmissionAction, CaptureReason, RememberDecision, RememberDisposition, RememberRequest,
};
use crate::write::feedback::{
    FeedbackRecord, FeedbackRequest, FeedbackSummary, FeedbackVerdict, list_feedback_in_db,
    record_feedback_in_db, summarize_feedback_in_db,
};
use rusqlite::{Connection, OptionalExtension, params};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

fn lookup_event(db: &Connection, scope: &str, event_id: &str) -> rusqlite::Result<Option<Event>> {
    let event = db
        .prepare_cached(
            "SELECT position, event_id, topic, subject, author, origin_id, lineage_id,
                    episode_id, capture_reason, valid_from, valid_until, constraint_json,
                    text, payload
             FROM events
             WHERE scope = ?1 AND event_id = ?2",
        )?
        .query_row(params![scope, event_id], read_event_row)
        .optional()?;
    match event {
        Some(mut ev) => {
            ev.supersedes = load_supersedes(db, scope, ev.position)?;
            Ok(Some(ev))
        }
        None => Ok(None),
    }
}

fn dedup_sorted_supersedes(raw: &[&str]) -> Vec<String> {
    let mut unique: Vec<String> = Vec::with_capacity(raw.len());
    for &target in raw {
        if !unique.iter().any(|existing| existing == target) {
            unique.push(target.to_owned());
        }
    }
    unique.sort();
    unique
}

/// Each worker opens a session on the same local database. The host assigns
/// scope, identity, and role. These are namespaces and trust boundaries.
/// Sessions in the same process on the same `(db_path, scope)` share one
/// in-memory `SharedScope` index and commit through a shared durable group committer.
pub struct Session {
    pub(super) db: Connection,
    pub(super) scope: String,
    identity: String,
    origin_id: String,
    lineage_id: Option<String>,
    pub(super) role: SessionRole,
    pub(super) shared: Arc<SharedScope>,
    pub(super) splitter: Box<dyn MemorySplitter>,
    allowed_topics: Option<HashSet<String>>,
    db_path: PathBuf,
    writer_client: Option<WriterClient>,
}

impl Session {
    pub fn open(path: impl AsRef<Path>, scope: &str, identity: &str) -> Result<Self, Error> {
        Self::open_with_origin(path, scope, identity, None, None)
    }

    pub fn open_llm(path: impl AsRef<Path>, scope: &str, identity: &str) -> Result<Self, Error> {
        Self::open_llm_with_origin(path, scope, identity, None, None)
    }

    pub fn open_with_origin(
        path: impl AsRef<Path>,
        scope: &str,
        identity: &str,
        origin_id: Option<&str>,
        lineage_id: Option<&str>,
    ) -> Result<Self, Error> {
        Self::open_with_role(path, scope, identity, origin_id, lineage_id, SessionRole::Host)
    }

    pub fn open_llm_with_origin(
        path: impl AsRef<Path>,
        scope: &str,
        identity: &str,
        origin_id: Option<&str>,
        lineage_id: Option<&str>,
    ) -> Result<Self, Error> {
        Self::open_with_role(path, scope, identity, origin_id, lineage_id, SessionRole::Llm)
    }

    fn open_with_role(
        path: impl AsRef<Path>,
        scope: &str,
        identity: &str,
        origin_id: Option<&str>,
        lineage_id: Option<&str>,
        role: SessionRole,
    ) -> Result<Self, Error> {
        let resolved_origin = match origin_id {
            Some(raw) if !raw.is_empty() => validate_origin_id(raw)?,
            _ => identity.to_owned(),
        };
        let resolved_lineage = match lineage_id {
            Some(raw) if !raw.is_empty() => Some(validate_lineage_id(raw)?),
            _ => None,
        };

        let db_path = path.as_ref().to_path_buf();
        let (coord, db) = DbCoordinator::for_path(&db_path)?;
        let shared = coord.get_or_open_scope(&db, &db_path, scope)?;

        Ok(Self {
            db,
            scope: scope.into(),
            identity: identity.into(),
            origin_id: resolved_origin,
            lineage_id: resolved_lineage,
            role,
            shared,
            splitter: Box::new(DeterministicSplitter),
            allowed_topics: None,
            db_path,
            writer_client: None,
        })
    }

    /// Route durable writes for this session through an optional local `WriterServer`
    /// over loopback IPC (`"127.0.0.1:<port>#<token>"`), or pass `None` to restore
    /// direct embedded writes. Reads continue using local SQLite journal-tail sync.
    pub fn set_writer_endpoint(&mut self, endpoint: Option<&str>) -> Result<(), Error> {
        match endpoint {
            Some(ep) => {
                if self.shared.db.is_memory {
                    return Err(Error::Storage(rusqlite::Error::SqliteFailure(
                        rusqlite::ffi::Error::new(rusqlite::ffi::SQLITE_MISUSE),
                        Some("writer_endpoint is not supported for :memory: databases".into()),
                    )));
                }
                let model_id = self.shared.encoder.as_ref().map(|e| e.model_id());
                let client = WriterClient::connect(ep, model_id)?;
                self.writer_client = Some(client);
                Ok(())
            }
            None => {
                self.writer_client = None;
                Ok(())
            }
        }
    }

    pub fn writer_endpoint(&self) -> Option<&str> {
        self.writer_client.as_ref().map(WriterClient::endpoint)
    }

    pub fn scope(&self) -> &str {
        &self.scope
    }

    pub fn identity(&self) -> &str {
        &self.identity
    }

    pub fn origin_id(&self) -> &str {
        &self.origin_id
    }

    pub fn lineage_id(&self) -> Option<&str> {
        self.lineage_id.as_deref()
    }

    pub fn effective_origin(&self) -> &str {
        self.lineage_id.as_deref().unwrap_or(&self.origin_id)
    }

    pub fn role(&self) -> SessionRole {
        self.role
    }

    pub fn db_path(&self) -> &Path {
        &self.db_path
    }

    pub fn sidecar_path(&self) -> Option<&Path> {
        self.shared.sidecar_path.as_deref()
    }

    pub fn semantic_sidecar_path(&self) -> Option<&Path> {
        self.shared.semantic_sidecar_path.as_deref()
    }

    pub fn semantic_model_id(&self) -> Option<&str> {
        self.shared.encoder.as_ref().map(|enc| enc.model_id())
    }

    pub fn set_splitter(&mut self, splitter: Box<dyn MemorySplitter>) {
        self.splitter = splitter;
    }

    pub fn set_allowed_topics(&mut self, allowed_topics: Option<HashSet<String>>) {
        self.allowed_topics = allowed_topics;
    }

    fn prepare_single_write(&self, req: &WriteRequest<'_>) -> Result<PreparedWrite, Error> {
        self.prepare_single_write_with_admission(req, "", "", false, true)
    }

    fn prepare_single_write_with_admission(
        &self,
        req: &WriteRequest<'_>,
        episode_id: &str,
        capture_reason: &str,
        dedup_in_episode: bool,
        embed_semantic: bool,
    ) -> Result<PreparedWrite, Error> {
        let prof = write_profiling_enabled();
        let t_vc = prof.then(std::time::Instant::now);
        let effective_origin = self.effective_origin();
        let compiled = validate_and_compile_write(
            self.role,
            effective_origin,
            req,
            self.splitter.as_ref(),
            self.allowed_topics.as_ref(),
        )?;
        if let Some(t) = t_vc {
            record_validate_compile_ns(t.elapsed().as_nanos().min(u64::MAX as u128) as u64);
        }

        let t_emb = prof.then(std::time::Instant::now);
        let sem_entry = if embed_semantic {
            self.shared.encoder.as_ref().map(|enc| {
                let sit_src = if !compiled.situation.is_empty() {
                    compiled.situation.as_str()
                } else {
                    req.text.trim()
                };
                enc.embed_bands(sit_src, &compiled.action)
            })
        } else {
            None
        };
        if let Some(t) = t_emb {
            record_embed_ns(t.elapsed().as_nanos().min(u64::MAX as u128) as u64);
        }

        let payload = req
            .payload
            .map(<[u8]>::to_vec)
            .unwrap_or_else(|| req.text.as_bytes().to_vec());

        Ok(PreparedWrite {
            event_id: req.event_id.to_owned(),
            text: req.text.to_owned(),
            payload,
            topic: compiled.topic,
            subject: compiled.subject,
            situation: compiled.situation,
            action: compiled.action,
            result: compiled.result,
            meta: compiled.meta,
            atom_template: compiled.atom,
            author: self.identity.clone(),
            origin_id: self.origin_id.clone(),
            lineage_id: self.lineage_id.clone(),
            episode_id: episode_id.to_owned(),
            capture_reason: capture_reason.to_owned(),
            dedup_in_episode,
            valid_from: req.valid_from,
            valid_until: req.valid_until,
            constraint_json: compiled.constraint_json,
            operations: compiled.operations,
            unique_supersedes: dedup_sorted_supersedes(req.supersedes),
            sem_entry,
        })
    }

    fn prepare_batch_writes(
        &self,
        requests: &[WriteRequest<'_>],
    ) -> Result<Vec<PreparedWrite>, Error> {
        let prof = write_profiling_enabled();
        let t_vc = prof.then(std::time::Instant::now);
        let effective_origin = self.effective_origin();
        let mut compiled_list = Vec::with_capacity(requests.len());
        for req in requests {
            let compiled = validate_and_compile_write(
                self.role,
                effective_origin,
                req,
                self.splitter.as_ref(),
                self.allowed_topics.as_ref(),
            )?;
            compiled_list.push(compiled);
        }
        if let Some(t) = t_vc {
            record_validate_compile_ns(t.elapsed().as_nanos().min(u64::MAX as u128) as u64);
        }

        let t_emb = prof.then(std::time::Instant::now);
        let sem_entries: Vec<Option<(SemanticBands, u8)>> =
            if let Some(enc) = self.shared.encoder.as_ref() {
                let pairs: Vec<(&str, &str)> = requests
                    .iter()
                    .zip(&compiled_list)
                    .map(|(req, compiled)| {
                        let sit_src = if !compiled.situation.is_empty() {
                            compiled.situation.as_str()
                        } else {
                            req.text.trim()
                        };
                        (sit_src, compiled.action.as_str())
                    })
                    .collect();
                enc.embed_batch(&pairs).into_iter().map(Some).collect()
            } else {
                vec![None; requests.len()]
            };
        if let Some(t) = t_emb {
            record_embed_ns(t.elapsed().as_nanos().min(u64::MAX as u128) as u64);
        }

        let mut prepared = Vec::with_capacity(requests.len());
        for ((req, compiled), sem_entry) in requests.iter().zip(compiled_list).zip(sem_entries) {
            let payload = req
                .payload
                .map(<[u8]>::to_vec)
                .unwrap_or_else(|| req.text.as_bytes().to_vec());
            prepared.push(PreparedWrite {
                event_id: req.event_id.to_owned(),
                text: req.text.to_owned(),
                payload,
                topic: compiled.topic,
                subject: compiled.subject,
                situation: compiled.situation,
                action: compiled.action,
                result: compiled.result,
                meta: compiled.meta,
                atom_template: compiled.atom,
                author: self.identity.clone(),
                origin_id: self.origin_id.clone(),
                lineage_id: self.lineage_id.clone(),
                episode_id: String::new(),
                capture_reason: String::new(),
                dedup_in_episode: false,
                valid_from: req.valid_from,
                valid_until: req.valid_until,
                constraint_json: compiled.constraint_json,
                operations: compiled.operations,
                unique_supersedes: dedup_sorted_supersedes(req.supersedes),
                sem_entry,
            });
        }
        Ok(prepared)
    }

    fn submit_prepared_writes(
        &mut self,
        prepared: Vec<PreparedWrite>,
        atomic_batch: bool,
    ) -> Result<Vec<WriteOutcome>, Error> {
        if let Some(ref mut client) = self.writer_client {
            match client.submit_writes(&self.scope, &prepared, atomic_batch) {
                Ok(outcomes) => {
                    let max_pos = outcomes.iter().map(|o| o.position).max().unwrap_or(0);
                    self.shared.on_remote_write_published(&self.db, max_pos);
                    Ok(outcomes)
                }
                Err(Error::PublicationPending(pending)) => {
                    self.shared.mark_remote_publication_pending(&pending);
                    Err(Error::PublicationPending(pending))
                }
                Err(err) => Err(err),
            }
        } else if self.shared.db.is_memory {
            commit_direct_on_connection(&mut self.db, &self.shared, &prepared, atomic_batch)
        } else {
            self.shared
                .db
                .submit_writes(Arc::clone(&self.shared), prepared, atomic_batch)
        }
    }

    pub(super) fn sync_for_read(&mut self) -> Result<(), Error> {
        if let Some(ref mut client) = self.writer_client {
            if self.shared.is_publication_pending() {
                if let Ok(remote) = client.reconcile_scope(&self.scope) {
                    self.shared
                        .on_remote_write_published(&self.db, remote.indexed_through);
                }
            }
            return self.shared.ensure_synced_for_read_ram_only(&self.db);
        }
        self.shared.ensure_synced_for_read(&self.db)
    }

    fn ensure_existing_event_visible(
        &mut self,
        position: i64,
        event_id: &str,
    ) -> Result<(), Error> {
        if let Some(ref mut client) = self.writer_client {
            if self.shared.needs_retry_reconcile(position) {
                if let Err(err) = client.reconcile_scope(&self.scope) {
                    let pending = PublicationPendingError {
                        scope: self.scope.clone(),
                        event_ids: vec![event_id.to_owned()],
                        positions: vec![position],
                        detail: err.to_string(),
                    };
                    self.shared.mark_remote_publication_pending(&pending);
                    return Err(Error::PublicationPending(pending));
                }
                self.shared.on_remote_write_published(&self.db, position);
            }
            return Ok(());
        }
        if self.shared.needs_retry_reconcile(position) {
            if let Err(detail) = self.shared.reconcile_for_retry(&self.db, position) {
                let pending = PublicationPendingError {
                    scope: self.scope.clone(),
                    event_ids: vec![event_id.to_owned()],
                    positions: vec![position],
                    detail,
                };
                self.shared
                    .record_pending_items(&pending.positions, &pending.event_ids);
                return Err(Error::PublicationPending(pending));
            }
        }
        Ok(())
    }

    /// Append a new observation or an atomic superseding event.
    /// Validation runs before any write transaction so invalid writes touch 0 bytes.
    /// Concurrent writers in the same process automatically batch into shared durable
    /// SQLite transactions (`PRAGMA synchronous = FULL`) and immediately update the
    /// process-wide shared scope index.
    pub fn write(&mut self, req: WriteRequest<'_>) -> Result<i64, Error> {
        if write_profiling_enabled() {
            record_write_call(1);
        }
        let prepared = self.prepare_single_write(&req)?;
        let outcomes = self.submit_prepared_writes(vec![prepared], false)?;
        Ok(outcomes[0].position)
    }

    /// Evaluate the deterministic write admission policy for a host-supplied observation
    /// and either persist it, persist it as unverified, suppress an exact episode/event
    /// duplicate, or skip routine/speculative noise.
    ///
    /// Leaves `write()` unchanged as the explicit evidence-storage primitive.
    pub fn remember(&mut self, req: RememberRequest<'_>) -> Result<RememberDecision, Error> {
        if self.role != SessionRole::Host {
            return Err(ValidationError::UnauthorizedRemember.into());
        }
        let episode_id = validate_episode_id(req.episode_id)?;
        let reason_name = req.capture_reason.as_str();

        match req.capture_reason.default_action() {
            AdmissionAction::Skip => {
                validate_event_id(req.write.event_id)?;
                validate_validity_interval(req.write.valid_from, req.write.valid_until)?;
                validate_text_shape(req.write.text)?;
                if !req.write.supersedes.is_empty() {
                    return Err(ValidationError::SupersedeNotAllowedForCaptureReason {
                        capture_reason: reason_name,
                    }
                    .into());
                }
                Ok(RememberDecision {
                    disposition: RememberDisposition::Skipped.as_str().to_owned(),
                    reason: reason_name.to_owned(),
                    event_id: None,
                    position: None,
                    episode_id,
                    capture_reason: reason_name.to_owned(),
                    commit_status: "not_committed".to_owned(),
                })
            }
            AdmissionAction::SuppressRepeated => {
                if !req.write.supersedes.is_empty() {
                    return Err(ValidationError::SupersedeNotAllowedForCaptureReason {
                        capture_reason: reason_name,
                    }
                    .into());
                }
                let prepared = self.prepare_single_write_with_admission(
                    &req.write,
                    &episode_id,
                    reason_name,
                    true,
                    false,
                )?;
                if let Some((pos, existing_id)) =
                    check_existing_event_id(&self.db, &self.scope, &prepared)?
                {
                    self.ensure_existing_event_visible(pos, &existing_id)?;
                    return Ok(RememberDecision {
                        disposition: RememberDisposition::Suppressed.as_str().to_owned(),
                        reason: "duplicate_event_id".to_owned(),
                        event_id: Some(existing_id),
                        position: Some(pos),
                        episode_id,
                        capture_reason: reason_name.to_owned(),
                        commit_status: CommitOutcomeStatus::CommittedAndPublished
                            .as_str()
                            .to_owned(),
                    });
                }
                let matched = find_exact_episode_duplicate(&self.db, &self.scope, &prepared)?;
                let commit_status = if let Some((pos, ref existing_id)) = matched {
                    self.ensure_existing_event_visible(pos, existing_id)?;
                    CommitOutcomeStatus::CommittedAndPublished
                        .as_str()
                        .to_owned()
                } else {
                    "not_committed".to_owned()
                };
                Ok(RememberDecision {
                    disposition: RememberDisposition::Suppressed.as_str().to_owned(),
                    reason: reason_name.to_owned(),
                    event_id: matched.as_ref().map(|(_, id)| id.clone()),
                    position: matched.map(|(pos, _)| pos),
                    episode_id,
                    capture_reason: reason_name.to_owned(),
                    commit_status,
                })
            }
            AdmissionAction::Save | AdmissionAction::SaveUnverified => {
                match (req.capture_reason, req.write.outcome) {
                    (CaptureReason::FailedAction, Some(Outcome::Worked)) => {
                        return Err(ValidationError::ContradictoryCaptureReason {
                            capture_reason: reason_name,
                            detail: "outcome=\"worked\" contradicts capture_reason=\"failed_action\"",
                        }
                        .into());
                    }
                    (CaptureReason::SuccessfulProcedure, Some(Outcome::Failed)) => {
                        return Err(ValidationError::ContradictoryCaptureReason {
                            capture_reason: reason_name,
                            detail: "outcome=\"failed\" contradicts capture_reason=\"successful_procedure\"",
                        }
                        .into());
                    }
                    _ => {}
                }
                let mut effective_write = req.write.clone();
                if matches!(
                    req.capture_reason.default_action(),
                    AdmissionAction::SaveUnverified
                ) {
                    if !effective_write.supersedes.is_empty() {
                        return Err(ValidationError::SupersedeNotAllowedForCaptureReason {
                            capture_reason: reason_name,
                        }
                        .into());
                    }
                    effective_write.proof = Some(ProofLevel::Unverified);
                    if effective_write.kind.is_none() {
                        effective_write.kind = Some(MemoryKind::Note);
                    }
                }

                let prepared = self.prepare_single_write_with_admission(
                    &effective_write,
                    &episode_id,
                    reason_name,
                    true,
                    true,
                )?;
                let saved_proof = prepared.meta.proof;
                let outcomes = self.submit_prepared_writes(vec![prepared], false)?;
                let outcome = outcomes
                    .into_iter()
                    .next()
                    .expect("single write returns one outcome");

                let (disposition, reason) = match outcome.status {
                    WriteCommitStatus::Inserted => {
                        let disp = if saved_proof == ProofLevel::Unverified {
                            RememberDisposition::SavedUnverified
                        } else {
                            RememberDisposition::Saved
                        };
                        (disp, reason_name)
                    }
                    WriteCommitStatus::DuplicateEventId => {
                        (RememberDisposition::Suppressed, "duplicate_event_id")
                    }
                    WriteCommitStatus::DuplicateInEpisode => {
                        (RememberDisposition::Suppressed, "duplicate_in_episode")
                    }
                };

                Ok(RememberDecision {
                    disposition: disposition.as_str().to_owned(),
                    reason: reason.to_owned(),
                    event_id: Some(outcome.event_id),
                    position: Some(outcome.position),
                    episode_id,
                    capture_reason: reason_name.to_owned(),
                    commit_status: CommitOutcomeStatus::CommittedAndPublished
                        .as_str()
                        .to_owned(),
                })
            }
        }
    }

    /// Validate, batch-embed, and atomically commit a slice of write requests in a single
    /// durable SQLite transaction (`PRAGMA synchronous = FULL`), returning each request's
    /// assigned journal position in input order.
    ///
    /// If any request fails validation, target checks, or `ReusedId` / `AlreadySuperseded`,
    /// the entire batch rolls back with zero persisted rows and returns that error.
    pub fn write_batch(&mut self, requests: &[WriteRequest<'_>]) -> Result<Vec<i64>, Error> {
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        if write_profiling_enabled() {
            record_write_call(requests.len());
        }
        let prepared = self.prepare_batch_writes(requests)?;
        let outcomes = self.submit_prepared_writes(prepared, true)?;
        Ok(outcomes.into_iter().map(|o| o.position).collect())
    }

    /// Return lightweight post-commit publication & recovery diagnostics for this scope.
    /// Diagnostics live strictly outside the retrieval corpus and never appear as memories.
    pub fn publication_diagnostics(&mut self) -> PublicationDiagnostics {
        if let Some(ref mut client) = self.writer_client {
            if let Ok(remote) = client.publication_diagnostics(&self.scope) {
                return remote;
            }
        }
        self.shared.publication_diagnostics()
    }

    /// Explicitly invalidate and reconcile the journal tail into the in-memory and sidecar
    /// indexes for this scope, clearing any pending publication state on success.
    pub fn reconcile_publication(&mut self) -> Result<PublicationDiagnostics, Error> {
        if let Some(ref mut client) = self.writer_client {
            let remote = client.reconcile_scope(&self.scope)?;
            self.shared
                .on_remote_write_published(&self.db, remote.indexed_through);
            return Ok(remote);
        }
        self.shared.reconcile_publication(&self.db)?;
        Ok(self.shared.publication_diagnostics())
    }

    /// Reset diagnostic counters and `last_error` for this scope without clearing an active
    /// pending-publication state.
    pub fn reset_publication_diagnostics(&mut self) {
        self.shared.reset_publication_diagnostics();
    }

    /// Return all active (non-retired) events for a subject at or before `as_of`.
    pub fn recall(&self, subject: &str, as_of: Option<i64>) -> Result<Vec<Event>, Error> {
        let subject = subject.trim().to_ascii_lowercase();
        if subject.is_empty() {
            return Ok(Vec::new());
        }
        let cutoff = as_of.unwrap_or(i64::MAX);
        let mut stmt = self.db.prepare_cached(
            "SELECT position, event_id, topic, subject, author, origin_id, lineage_id,
                    episode_id, capture_reason, valid_from, valid_until, constraint_json,
                    text, payload
             FROM events e
             WHERE e.scope = ?1
               AND e.subject = ?2
               AND e.position <= ?3
               AND NOT EXISTS (
                   SELECT 1
                   FROM event_supersedes s
                   WHERE s.scope = e.scope
                     AND s.target_event_id = e.event_id
                     AND s.by_position <= ?3
               )
             ORDER BY e.position ASC",
        )?;
        let mut events = stmt
            .query_map(params![self.scope, subject, cutoff], read_event_row)?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        for event in &mut events {
            event.supersedes = load_supersedes(&self.db, &self.scope, event.position)?;
        }
        Ok(events)
    }

    /// Search the shared per-scope 48-byte atom index and dereference only top-K rows from SQLite.
    pub fn read(&mut self, query: ReadQuery<'_>) -> Result<Vec<SearchHit>, Error> {
        self.sync_for_read()?;
        let compiled = match validate_and_compile_query(&query, self.splitter.as_ref()) {
            Ok(compiled) => compiled,
            Err(ValidationError::EmptyText) => return Ok(Vec::new()),
            Err(err) => return Err(err.into()),
        };
        if query.limit == 0 {
            return Ok(Vec::new());
        }
        let limit = query.limit;
        let as_of = query.as_of.map(|v| v.max(0) as u64);

        let hits = {
            let state = self.shared.state.read().unwrap();
            state.index.search(&SearchParams {
                query: &compiled.query_atom,
                mask: &compiled.mask,
                topic_filter: compiled.topic_hash,
                subject_filter: compiled.subject_hash,
                include_retired: query.include_retired,
                as_of,
                kind_filter: query.kind_filter,
                min_proof: query.min_proof,
                limit,
            })
        };

        let mut results = Vec::with_capacity(hits.len());
        for hit in hits {
            let pos = hit.journal_id as i64;
            let row_data = self
                .db
                .prepare_cached(
                    "SELECT position, event_id, topic, subject, author, origin_id, lineage_id,
                            episode_id, capture_reason, valid_from, valid_until, constraint_json,
                            text, payload
                     FROM events
                     WHERE scope = ?1 AND position = ?2",
                )?
                .query_row(params![self.scope, pos], read_event_row)
                .optional()?;

            if let Some(mut event) = row_data {
                event.supersedes = load_supersedes(&self.db, &self.scope, event.position)?;
                results.push(SearchHit {
                    event,
                    distance: hit.distance,
                    widened: hit.widened,
                    kind: hit.meta.kind.as_str().to_owned(),
                    outcome: hit.meta.outcome.as_str().to_owned(),
                    proof: hit.meta.proof.as_str().to_owned(),
                    atom_hex: hit.atom.to_hex(),
                });
            }
        }

        Ok(results)
    }
}


impl Session {
    pub fn get(&self, event_id: &str) -> Result<Option<Event>, Error> {
        Ok(lookup_event(&self.db, &self.scope, event_id)?)
    }

    pub fn history(&self, subject: &str, as_of: Option<i64>) -> Result<Vec<Event>, Error> {
        let subject = subject.trim().to_ascii_lowercase();
        if subject.is_empty() {
            return Ok(Vec::new());
        }
        let cutoff = as_of.unwrap_or(i64::MAX);
        let mut stmt = self.db.prepare_cached(
            "SELECT position, event_id, topic, subject, author, origin_id, lineage_id,
                    episode_id, capture_reason, valid_from, valid_until, constraint_json,
                    text, payload
             FROM events
             WHERE scope = ?1 AND subject = ?2 AND position <= ?3
             ORDER BY position ASC",
        )?;
        let mut events = stmt
            .query_map(params![self.scope, subject, cutoff], read_event_row)?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        for event in &mut events {
            event.supersedes = load_supersedes(&self.db, &self.scope, event.position)?;
        }
        Ok(events)
    }

    /// Wipe the disposable derived shared index and rebuild it purely from SQLite rows.
    pub fn rebuild_index(&mut self) -> Result<usize, Error> {
        self.shared.rebuild_index(&self.db)
    }

    /// Return in-memory size and posting counts for this scope's derived operation index.
    pub fn operation_index_stats(&mut self) -> Result<OperationIndexStats, Error> {
        self.sync_for_read()?;
        let state = self.shared.state.read().unwrap();
        Ok(state.index.operation_index_stats())
    }

    fn require_host_for_terms(&self) -> Result<(), Error> {
        if self.role != SessionRole::Host {
            return Err(ValidationError::UnauthorizedTermMutation.into());
        }
        Ok(())
    }

    /// Learn or corroborate a scoped term equivalence (`term_a == term_b`) from a
    /// successful outcome (`TermEvidenceSource::Outcome`) or an explicit host correction
    /// (`TermEvidenceSource::Correction`). Support is counted by distinct effective origin
    /// (collapsing shared `lineage_id`s). Confirmed equivalences expand queries in this scope.
    pub fn learn_term_equivalence(
        &mut self,
        term_a: &str,
        term_b: &str,
        source: TermEvidenceSource,
        evidence_event_id: Option<&str>,
        note: Option<&str>,
    ) -> Result<TermRelationship, Error> {
        self.require_host_for_terms()?;
        let scope = &self.scope;
        let origin_id = &self.origin_id;
        let lineage_id = self.lineage_id.as_deref();
        let (rel, new_ver) = if let Some(res) = self.shared.db.run_on_writer_db(|conn| {
            learn_term_equivalence_in_db(
                conn,
                scope,
                term_a,
                term_b,
                source,
                evidence_event_id,
                note,
                origin_id,
                lineage_id,
            )
        }) {
            res?
        } else {
            learn_term_equivalence_in_db(
                &mut self.db,
                scope,
                term_a,
                term_b,
                source,
                evidence_event_id,
                note,
                origin_id,
                lineage_id,
            )?
        };
        self.shared.refresh_term_rules(&self.db, new_ver)?;
        Ok(rel)
    }

    /// Record a scoped exception context under which `term_a == term_b` must NOT expand queries.
    pub fn add_term_exception(
        &mut self,
        term_a: &str,
        term_b: &str,
        context: &str,
        reason: Option<&str>,
        evidence_event_id: Option<&str>,
    ) -> Result<TermRelationship, Error> {
        self.require_host_for_terms()?;
        let scope = &self.scope;
        let origin_id = &self.origin_id;
        let lineage_id = self.lineage_id.as_deref();
        let (rel, new_ver) = if let Some(res) = self.shared.db.run_on_writer_db(|conn| {
            add_term_exception_in_db(
                conn,
                scope,
                term_a,
                term_b,
                context,
                reason,
                evidence_event_id,
                origin_id,
                lineage_id,
            )
        }) {
            res?
        } else {
            add_term_exception_in_db(
                &mut self.db,
                scope,
                term_a,
                term_b,
                context,
                reason,
                evidence_event_id,
                origin_id,
                lineage_id,
            )?
        };
        self.shared.refresh_term_rules(&self.db, new_ver)?;
        Ok(rel)
    }

    /// Remove a previously added exception context from a learned term equivalence.
    pub fn remove_term_exception(
        &mut self,
        term_a: &str,
        term_b: &str,
        context: &str,
    ) -> Result<TermRelationship, Error> {
        self.require_host_for_terms()?;
        let scope = &self.scope;
        let (rel, new_ver) = if let Some(res) = self
            .shared
            .db
            .run_on_writer_db(|conn| remove_term_exception_in_db(conn, scope, term_a, term_b, context))
        {
            res?
        } else {
            remove_term_exception_in_db(&mut self.db, scope, term_a, term_b, context)?
        };
        self.shared.refresh_term_rules(&self.db, new_ver)?;
        Ok(rel)
    }

    /// Withdraw (reverse) a learned term equivalence in this scope so it no longer expands queries.
    pub fn withdraw_term_equivalence(
        &mut self,
        term_a: &str,
        term_b: &str,
        reason: Option<&str>,
    ) -> Result<TermRelationship, Error> {
        self.require_host_for_terms()?;
        let scope = &self.scope;
        let by = self.effective_origin().to_owned();
        let (rel, new_ver) = if let Some(res) = self.shared.db.run_on_writer_db(|conn| {
            withdraw_term_equivalence_in_db(conn, scope, term_a, term_b, reason, &by)
        }) {
            res?
        } else {
            withdraw_term_equivalence_in_db(&mut self.db, scope, term_a, term_b, reason, &by)?
        };
        self.shared.refresh_term_rules(&self.db, new_ver)?;
        Ok(rel)
    }

    /// Inspect a single learned term equivalence in this scope (regardless of status).
    pub fn get_term_equivalence(
        &self,
        term_a: &str,
        term_b: &str,
    ) -> Result<Option<TermRelationship>, Error> {
        get_term_equivalence_in_db(&self.db, &self.scope, term_a, term_b)
    }

    fn require_host_for_feedback(&self) -> Result<(), Error> {
        if self.role != SessionRole::Host {
            return Err(ValidationError::UnauthorizedFeedback.into());
        }
        Ok(())
    }

    /// Durably record append-only outcome feedback linking a decision, a retrieved
    /// memory event, and a subsequent observed outcome event in this scope.
    ///
    /// Captures `origin_id`, `lineage_id`, and `effective_origin` from the observed
    /// outcome event. Idempotent for repeated identical `(decision_id, memory_event_id)`
    /// submissions; conflicting resubmissions return `Error::FeedbackConflict`.
    /// When `req.attribution` is provided, `Helped` evaluates automatic scoped synonym
    /// learning (activating confirmed relationships via `terms_version`) and `Hurt` flags
    /// involved relationships for host inspection. Does not modify retrieval ranking or
    /// the 48-byte atom.
    pub fn record_feedback(&mut self, req: FeedbackRequest<'_>) -> Result<FeedbackRecord, Error> {
        self.require_host_for_feedback()?;
        let scope = &self.scope;
        let (record, new_terms_ver) = if let Some(res) = self
            .shared
            .db
            .run_on_writer_db(|conn| record_feedback_in_db(conn, scope, &req))
        {
            res?
        } else {
            record_feedback_in_db(&mut self.db, scope, &req)?
        };
        if let Some(ver) = new_terms_ver {
            self.shared.refresh_term_rules(&self.db, ver)?;
        }
        Ok(record)
    }

    /// List durable append-only feedback records in this scope, optionally filtered
    /// by `memory_event_id`, `decision_id`, `outcome_event_id`, and/or `verdict`.
    pub fn list_feedback(
        &self,
        memory_event_id: Option<&str>,
        decision_id: Option<&str>,
        outcome_event_id: Option<&str>,
        verdict: Option<FeedbackVerdict>,
    ) -> Result<Vec<FeedbackRecord>, Error> {
        self.require_host_for_feedback()?;
        list_feedback_in_db(
            &self.db,
            &self.scope,
            memory_event_id,
            decision_id,
            outcome_event_id,
            verdict,
        )
    }

    /// Reconstruct verdict and independent-origin feedback counts purely from
    /// append-only feedback rows for one memory (`Some(id)`) or the full scope (`None`).
    pub fn feedback_summary(
        &self,
        memory_event_id: Option<&str>,
    ) -> Result<FeedbackSummary, Error> {
        self.require_host_for_feedback()?;
        summarize_feedback_in_db(&self.db, &self.scope, memory_event_id)
    }

    /// List learned term equivalences in this scope (default: confirmed only).
    pub fn list_term_equivalences(
        &self,
        include_candidates: bool,
        include_withdrawn: bool,
    ) -> Result<Vec<TermRelationship>, Error> {
        list_term_equivalences_in_db(
            &self.db,
            &self.scope,
            include_candidates,
            include_withdrawn,
            false,
        )
    }

    /// List learned term equivalences in this scope, optionally filtering to only
    /// relationships currently flagged for host inspection (`flagged_only = true`).
    pub fn list_term_equivalences_filtered(
        &self,
        include_candidates: bool,
        include_withdrawn: bool,
        flagged_only: bool,
    ) -> Result<Vec<TermRelationship>, Error> {
        list_term_equivalences_in_db(
            &self.db,
            &self.scope,
            include_candidates,
            include_withdrawn,
            flagged_only,
        )
    }
}
