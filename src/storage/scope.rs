//! Process-shared per-scope index state, sidecar file locking, live publication,
//! and post-commit recovery.

use super::coordinator::DbCoordinator;
use super::diagnostics::{
    PublicationDiagnostics, PublicationDiagnosticsState, PublicationFaultStage, WRITE_PROFILE,
    elapsed_ns, io_storage_err, take_injected_publish_failure, take_injected_reconcile_failure,
    write_profiling_enabled,
};
use super::journal::CommittedItem;
use super::reconcile::{
    StoredEventForIndex, TailAtomFrame, atoms_match_journal, load_events_for_index_in_range,
    load_index_metadata_from_journal, load_semantic_rows_in_range, load_supersedes_in_range,
    open_sidecar_lock_file, pair_events_and_retires, persist_dirty_flags, query_scope_max_pos,
    read_dirty_flags, read_journal_scope_stats, rebuild_atoms_ram_into_state,
    rebuild_both_into_state, rebuild_semantic_into_state, reconcile_atoms_on_open,
    reconcile_semantic_on_open, refresh_sidecar_state_from_disk, save_atoms_sidecar,
    save_semantic_sidecar, semantic_matches_journal, semantic_needs_rebuild,
};
use crate::core::atom::Atom;
use crate::retrieval::index::{ScopeIndex, sidecar_compact_threshold};
use crate::retrieval::semantic::{
    SemanticBands, SemanticEncoder, SemanticIndex, sem_compact_threshold,
};
use crate::retrieval::terms::{
    ActiveTermRule, load_active_term_rules, query_scope_terms_version,
};
use crate::{Error, PublicationPendingError};
use rusqlite::Connection;
use std::fs::{File, OpenOptions};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Instant;

struct SidecarLockGuard<'a> {
    file: &'a File,
}

impl<'a> SidecarLockGuard<'a> {
    fn acquire(file: &'a File) -> std::io::Result<Self> {
        file.lock()?;
        Ok(Self { file })
    }
}

impl Drop for SidecarLockGuard<'_> {
    fn drop(&mut self) {
        let _ = self.file.unlock();
    }
}

pub(crate) struct ScopeState {
    pub(crate) index: ScopeIndex,
    pub(crate) semantic: SemanticIndex,
    pub(crate) active_term_rules: Vec<ActiveTermRule>,
    pub(crate) atoms_dirty: bool,
    pub(crate) semantic_dirty: bool,
    pub(super) atoms_file_len: Option<u64>,
    pub(super) atoms_persisted_through: i64,
    pub(super) sem_file_len: Option<u64>,
    pub(super) sem_persisted_through: i64,
}

struct SidecarCursor {
    atoms_dirty: bool,
    semantic_dirty: bool,
    atoms_file_len: Option<u64>,
    atoms_persisted_through: i64,
    atoms_appended: usize,
    atoms_total: usize,
    sem_file_len: Option<u64>,
    sem_persisted_through: i64,
    sem_appended: usize,
    sem_total: usize,
}

const LOCK_CURSOR_MAGIC: &[u8; 8] = b"CLCK0001";
const LOCK_CURSOR_BYTES: usize = 80;

fn fnv1a_64_bytes(data: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in data {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

impl SidecarCursor {
    fn from_state(state: &ScopeState) -> Self {
        Self {
            atoms_dirty: state.atoms_dirty,
            semantic_dirty: state.semantic_dirty,
            atoms_file_len: state.atoms_file_len,
            atoms_persisted_through: state.atoms_persisted_through,
            atoms_appended: state.index.appended_records(),
            atoms_total: state.index.len(),
            sem_file_len: state.sem_file_len,
            sem_persisted_through: state.sem_persisted_through,
            sem_appended: state.semantic.appended_records(),
            sem_total: state.semantic.len(),
        }
    }

    fn sync_from_state(&mut self, state: &ScopeState) {
        self.atoms_dirty = state.atoms_dirty;
        self.semantic_dirty = state.semantic_dirty;
        self.atoms_file_len = state.atoms_file_len;
        self.atoms_persisted_through = state.atoms_persisted_through;
        self.atoms_appended = state.index.appended_records();
        self.atoms_total = state.index.len();
        self.sem_file_len = state.sem_file_len;
        self.sem_persisted_through = state.sem_persisted_through;
        self.sem_appended = state.semantic.appended_records();
        self.sem_total = state.semantic.len();
    }

    /// Read shared cross-process sidecar cursor metadata from the already-locked `.lock` file.
    /// Avoids opening `.atoms`/`.sem` for reading when another process just appended or compacted.
    fn load_from_lock_file(&mut self, mut file: &File) {
        use std::io::{Read, Seek, SeekFrom};
        let mut buf = [0u8; LOCK_CURSOR_BYTES];
        if file.seek(SeekFrom::Start(0)).is_err() || file.read_exact(&mut buf).is_err() {
            return;
        }
        if &buf[0..8] != LOCK_CURSOR_MAGIC {
            return;
        }
        let expected_cksum = u64::from_le_bytes(buf[72..80].try_into().unwrap());
        if fnv1a_64_bytes(&buf[0..72]) != expected_cksum {
            return;
        }
        let atoms_len = u64::from_le_bytes(buf[8..16].try_into().unwrap());
        let atoms_through = i64::from_le_bytes(buf[16..24].try_into().unwrap());
        let atoms_appended = u64::from_le_bytes(buf[24..32].try_into().unwrap()) as usize;
        let atoms_total = u64::from_le_bytes(buf[32..40].try_into().unwrap()) as usize;
        let sem_len = u64::from_le_bytes(buf[40..48].try_into().unwrap());
        let sem_through = i64::from_le_bytes(buf[48..56].try_into().unwrap());
        let sem_appended = u64::from_le_bytes(buf[56..64].try_into().unwrap()) as usize;
        let sem_total = u64::from_le_bytes(buf[64..72].try_into().unwrap()) as usize;

        if atoms_len > 0 {
            self.atoms_file_len = Some(atoms_len);
            self.atoms_persisted_through = atoms_through;
            self.atoms_appended = atoms_appended;
            self.atoms_total = atoms_total;
        }
        if sem_len > 0 {
            self.sem_file_len = Some(sem_len);
            self.sem_persisted_through = sem_through;
            self.sem_appended = sem_appended;
            self.sem_total = sem_total;
        }
    }

    /// Persist updated sidecar cursor metadata into the already-locked `.lock` file.
    fn store_to_lock_file(&self, mut file: &File) {
        use std::io::{Seek, SeekFrom, Write};
        let mut buf = [0u8; LOCK_CURSOR_BYTES];
        buf[0..8].copy_from_slice(LOCK_CURSOR_MAGIC);
        buf[8..16].copy_from_slice(&self.atoms_file_len.unwrap_or(0).to_le_bytes());
        buf[16..24].copy_from_slice(&self.atoms_persisted_through.to_le_bytes());
        buf[24..32].copy_from_slice(&(self.atoms_appended as u64).to_le_bytes());
        buf[32..40].copy_from_slice(&(self.atoms_total as u64).to_le_bytes());
        buf[40..48].copy_from_slice(&self.sem_file_len.unwrap_or(0).to_le_bytes());
        buf[48..56].copy_from_slice(&self.sem_persisted_through.to_le_bytes());
        buf[56..64].copy_from_slice(&(self.sem_appended as u64).to_le_bytes());
        buf[64..72].copy_from_slice(&(self.sem_total as u64).to_le_bytes());
        let cksum = fnv1a_64_bytes(&buf[0..72]);
        buf[72..80].copy_from_slice(&cksum.to_le_bytes());
        if file.seek(SeekFrom::Start(0)).is_ok() {
            let _ = file.write_all(&buf);
        }
    }
}

pub(crate) struct SharedScope {
    pub(crate) db: Arc<DbCoordinator>,
    pub(crate) scope: String,
    pub(crate) encoder: Option<Arc<SemanticEncoder>>,
    pub(crate) sidecar_path: Option<PathBuf>,
    pub(crate) semantic_sidecar_path: Option<PathBuf>,
    lock_file: Option<File>,
    pub(crate) state: RwLock<ScopeState>,
    sync_lock: Mutex<SidecarCursor>,
    indexed_through_atomic: AtomicI64,
    semantic_lagging_atomic: AtomicBool,
    terms_version_atomic: AtomicI64,
    publication_pending_atomic: AtomicBool,
    pending_through_atomic: AtomicI64,
    ram_sync_invalidated_atomic: AtomicBool,
    diagnostics: Mutex<PublicationDiagnosticsState>,
}


impl SharedScope {
    pub(super) fn open_cold(
        db_coord: Arc<DbCoordinator>,
        db: &Connection,
        db_path: &Path,
        scope: &str,
    ) -> Result<Arc<Self>, Error> {
        let encoder = SemanticEncoder::default_global().ok().cloned();
        let (sidecar_path, semantic_sidecar_path, lock_file) = if db_coord.is_memory {
            (None, None, None)
        } else {
            let atoms_path = ScopeIndex::sidecar_path_for(db_path, scope);
            let sem_path = encoder
                .as_ref()
                .map(|_| SemanticIndex::sidecar_path_for(db_path, scope));
            let lock_path = ScopeIndex::sidecar_lock_path_for(db_path, scope);
            (Some(atoms_path), sem_path, open_sidecar_lock_file(&lock_path))
        };

        let lock_guard = lock_file
            .as_ref()
            .and_then(|f| SidecarLockGuard::acquire(f).ok());

        let (index, loaded) = ScopeIndex::load_or_new(sidecar_path.clone());
        let (semantic, sem_loaded) = match encoder.as_ref() {
            Some(enc) => SemanticIndex::load_or_new(semantic_sidecar_path.clone(), enc.model_id()),
            None => (SemanticIndex::new(None, ""), false),
        };

        let (atoms_dirty, semantic_dirty) = read_dirty_flags(db, scope)?;
        let terms_version = query_scope_terms_version(db, scope)?;
        let active_term_rules = load_active_term_rules(db, scope)?;
        let mut state = ScopeState {
            index,
            semantic,
            active_term_rules,
            atoms_dirty,
            semantic_dirty,
            atoms_file_len: None,
            atoms_persisted_through: 0,
            sem_file_len: None,
            sem_persisted_through: 0,
        };

        let stats = read_journal_scope_stats(db, scope)?;
        if !loaded && (encoder.is_none() || !sem_loaded) {
            rebuild_both_into_state(db, scope, encoder.as_ref(), &mut state)?;
        } else {
            let atoms_repaired =
                reconcile_atoms_on_open(db, scope, &mut state, loaded, &stats)?;
            load_index_metadata_from_journal(db, scope, &mut state.index)?;
            if encoder.is_some() {
                reconcile_semantic_on_open(
                    db,
                    scope,
                    encoder.as_ref(),
                    &mut state,
                    sem_loaded,
                    &stats,
                    &atoms_repaired,
                )?;
            }
        }

        refresh_sidecar_state_from_disk(&mut state, encoder.as_ref());
        let cursor = SidecarCursor::from_state(&state);
        if let Some(ref lf) = lock_file {
            cursor.store_to_lock_file(lf);
        }
        drop(lock_guard);

        let indexed_through = state.index.indexed_through();
        let sem_lagging = semantic_needs_rebuild(&state, encoder.is_some());

        Ok(Arc::new(Self {
            db: db_coord,
            scope: scope.to_owned(),
            encoder,
            sidecar_path,
            semantic_sidecar_path,
            lock_file,
            state: RwLock::new(state),
            sync_lock: Mutex::new(cursor),
            indexed_through_atomic: AtomicI64::new(indexed_through),
            semantic_lagging_atomic: AtomicBool::new(sem_lagging),
            terms_version_atomic: AtomicI64::new(terms_version),
            publication_pending_atomic: AtomicBool::new(false),
            pending_through_atomic: AtomicI64::new(0),
            ram_sync_invalidated_atomic: AtomicBool::new(false),
            diagnostics: Mutex::new(PublicationDiagnosticsState::default()),
        }))
    }

    fn update_atomics(&self, state: &ScopeState) {
        self.indexed_through_atomic
            .store(state.index.indexed_through(), Ordering::Release);
        self.semantic_lagging_atomic.store(
            semantic_needs_rebuild(state, self.encoder.is_some()),
            Ordering::Release,
        );
    }

    /// Warm-open check when reusing an existing in-process `SharedScope`:
    /// catches up any cross-process journal tail and repairs missing or corrupted
    /// sidecar files on disk (e.g., deleted or model_id-corrupted `.sem`).
    pub(crate) fn ensure_open_health(&self, db: &Connection) -> Result<(), Error> {
        self.ensure_synced_for_read(db)?;

        let atoms_ok = self
            .sidecar_path
            .as_deref()
            .is_none_or(|p| ScopeIndex::sidecar_header_valid(p).is_some());
        let sem_ok = match (self.semantic_sidecar_path.as_deref(), self.encoder.as_ref()) {
            (Some(p), Some(enc)) => SemanticIndex::sidecar_header_valid(p, enc.model_id()).is_some(),
            _ => true,
        };
        if atoms_ok && sem_ok {
            return Ok(());
        }

        let mut cursor = self.sync_lock.lock().unwrap();
        let _lock_guard = self
            .lock_file
            .as_ref()
            .and_then(|f| SidecarLockGuard::acquire(f).ok());
        let mut state = self.state.write().unwrap();

        if let Some(ref p) = self.sidecar_path {
            if ScopeIndex::sidecar_header_valid(p).is_none() {
                let _ = save_atoms_sidecar(db, &self.scope, &mut state);
            }
        }
        if let (Some(p), Some(enc)) = (&self.semantic_sidecar_path, &self.encoder) {
            if SemanticIndex::sidecar_header_valid(p, enc.model_id()).is_none() {
                if semantic_needs_rebuild(&state, true) {
                    rebuild_semantic_into_state(
                        db,
                        &self.scope,
                        self.encoder.as_ref(),
                        &mut state,
                        true,
                    )?;
                } else {
                    let _ = save_semantic_sidecar(db, &self.scope, &mut state);
                }
            }
        }
        cursor.sync_from_state(&state);
        if let Some(ref lf) = self.lock_file {
            cursor.store_to_lock_file(lf);
        }
        self.update_atomics(&state);
        Ok(())
    }

    /// Fast, race-free check for cross-process commits before `read()` or `fetch()`.
    /// When publication is pending, attempts to finish publication (repairing sidecars and
    /// clearing pending state) before falling back to RAM-only journal tail catch-up so reads
    /// remain available from authoritative SQLite even if a sidecar file is still obstructed.
    pub(crate) fn ensure_synced_for_read(&self, db: &Connection) -> Result<(), Error> {
        if self.publication_pending_atomic.load(Ordering::Acquire) {
            let required = self.pending_through_atomic.load(Ordering::Acquire);
            if self.run_recovery_reconcile(db, required, false).is_ok() {
                return Ok(());
            }
        }
        self.ensure_synced_for_read_ram_only(db)
    }

    /// Fast, race-free check for cross-process commits before `read()` or `fetch()`.
    /// Applies ONLY the SQLite journal tail to RAM and never rewrites sidecar files.
    pub(crate) fn ensure_synced_for_read_ram_only(&self, db: &Connection) -> Result<(), Error> {
        let local_through = self.indexed_through_atomic.load(Ordering::Acquire);
        let db_max_pos = query_scope_max_pos(db, &self.scope)?;
        let local_terms_ver = self.terms_version_atomic.load(Ordering::Acquire);
        let db_terms_ver = query_scope_terms_version(db, &self.scope)?;
        if db_max_pos == local_through
            && db_terms_ver == local_terms_ver
            && !self.semantic_lagging_atomic.load(Ordering::Acquire)
            && !self.ram_sync_invalidated_atomic.load(Ordering::Acquire)
        {
            return Ok(());
        }

        let _cursor = self.sync_lock.lock().unwrap();
        let cur_through = self.indexed_through_atomic.load(Ordering::Acquire);
        let cur_db_max = query_scope_max_pos(db, &self.scope)?;
        let ram_invalidated = self.ram_sync_invalidated_atomic.load(Ordering::Acquire);

        if cur_through > cur_db_max {
            let mut state = self.state.write().unwrap();
            rebuild_atoms_ram_into_state(db, &self.scope, &mut state)?;
            if self.encoder.is_some() {
                rebuild_semantic_into_state(
                    db,
                    &self.scope,
                    self.encoder.as_ref(),
                    &mut state,
                    false,
                )?;
            }
            self.update_atomics(&state);
            self.ram_sync_invalidated_atomic
                .store(false, Ordering::Release);
        } else {
            if cur_db_max > cur_through {
                self.catch_up_tail_in_ram_locked(db, cur_through, cur_db_max)?;
            }
            if ram_invalidated {
                let stats = read_journal_scope_stats(db, &self.scope)?;
                let mut state = self.state.write().unwrap();
                if !atoms_match_journal(&state.index, &stats) {
                    rebuild_atoms_ram_into_state(db, &self.scope, &mut state)?;
                }
                if self.encoder.is_some() && !semantic_matches_journal(&state.semantic, &stats) {
                    rebuild_semantic_into_state(
                        db,
                        &self.scope,
                        self.encoder.as_ref(),
                        &mut state,
                        false,
                    )?;
                }
                self.update_atomics(&state);
                self.ram_sync_invalidated_atomic
                    .store(false, Ordering::Release);
            } else if self.semantic_lagging_atomic.load(Ordering::Acquire) {
                let mut state = self.state.write().unwrap();
                rebuild_semantic_into_state(
                    db,
                    &self.scope,
                    self.encoder.as_ref(),
                    &mut state,
                    false,
                )?;
                self.update_atomics(&state);
            }
        }

        let cur_terms_ver = self.terms_version_atomic.load(Ordering::Acquire);
        let latest_terms_ver = query_scope_terms_version(db, &self.scope)?;
        if latest_terms_ver != cur_terms_ver {
            let rules = load_active_term_rules(db, &self.scope)?;
            let mut state = self.state.write().unwrap();
            state.active_term_rules = rules;
            self.terms_version_atomic
                .store(latest_terms_ver, Ordering::Release);
        }
        Ok(())
    }

    pub(crate) fn refresh_term_rules(&self, db: &Connection, new_version: i64) -> Result<(), Error> {
        let _sync_guard = self.sync_lock.lock().unwrap();
        let rules = load_active_term_rules(db, &self.scope)?;
        let mut state = self.state.write().unwrap();
        state.active_term_rules = rules;
        self.terms_version_atomic
            .store(new_version, Ordering::Release);
        Ok(())
    }

    fn catch_up_tail_in_ram_locked(
        &self,
        db: &Connection,
        after: i64,
        max_pos_inclusive: i64,
    ) -> Result<(), Error> {
        let tail_events = load_events_for_index_in_range(db, &self.scope, after, max_pos_inclusive)?;
        let tail_retires = load_supersedes_in_range(db, &self.scope, after, max_pos_inclusive)?;

        let need_sem = self.encoder.is_some()
            && !self.semantic_lagging_atomic.load(Ordering::Acquire)
            && !tail_events.is_empty();
        let embedded_sem: Vec<(u64, SemanticBands, u8, i64)> = if need_sem {
            let enc = self.encoder.as_ref().expect("encoder checked");
            let pairs: Vec<(&str, &str)> = tail_events
                .iter()
                .map(|e| (e.situation_src.as_str(), e.action.as_str()))
                .collect();
            let embedded = enc.embed_batch(&pairs);
            tail_events
                .iter()
                .zip(embedded)
                .map(|(ev, (bands, flags))| (ev.position as u64, bands, flags, ev.position))
                .collect()
        } else {
            Vec::new()
        };

        let mut state = self.state.write().unwrap();
        let mut max_seen = state.index.indexed_through();
        let sem_in_sync = !semantic_needs_rebuild(&state, self.encoder.is_some());

        for item in &tail_events {
            if item.position > state.index.indexed_through() {
                state.index.push(item.atom, item.position);
                state
                    .index
                    .set_validity(item.position as u64, item.valid_from, item.valid_until);
                state
                    .index
                    .set_constraint_hash(item.position as u64, item.constraint_hash);
                if item.operations[0].is_some() {
                    state.index.set_operations(
                        item.position as u64,
                        item.atom.topic(),
                        item.atom.subject(),
                        item.operations,
                    );
                }
                state
                    .index
                    .index_bm25_doc(item.position as u64, &item.bm25_tokens);
                max_seen = max_seen.max(item.position);
            }
        }
        if sem_in_sync && !embedded_sem.is_empty() {
            state.semantic.reserve(embedded_sem.len());
            for &(jid, bands, flags, pos) in &embedded_sem {
                if pos > state.semantic.indexed_through() {
                    state.semantic.push(jid, bands, flags, pos);
                }
            }
        }
        for &(target_pos, by_pos) in &tail_retires {
            state.index.retire(target_pos as u64, by_pos as u64);
            max_seen = max_seen.max(by_pos);
        }
        if max_seen > state.index.indexed_through() {
            state.index.set_indexed_through(max_seen);
        }
        if sem_in_sync && max_seen > state.semantic.indexed_through() {
            state.semantic.set_indexed_through(max_seen);
        }
        self.update_atomics(&state);
        Ok(())
    }

    pub(crate) fn rebuild_index(&self, db: &Connection) -> Result<usize, Error> {
        let mut cursor = self.sync_lock.lock().unwrap();
        self.rebuild_locked(db, &mut cursor)
    }

    fn rebuild_locked(&self, db: &Connection, cursor: &mut SidecarCursor) -> Result<usize, Error> {
        let _lock_guard = self
            .lock_file
            .as_ref()
            .and_then(|f| SidecarLockGuard::acquire(f).ok());
        let mut state = self.state.write().unwrap();
        let count = rebuild_both_into_state(db, &self.scope, self.encoder.as_ref(), &mut state)?;
        cursor.sync_from_state(&state);
        if let Some(ref lf) = self.lock_file {
            cursor.store_to_lock_file(lf);
        }
        self.update_atomics(&state);
        Ok(count)
    }

    /// Ensure in-process RAM `ScopeState` has caught up through `target_pos` before writing a
    /// compacted base snapshot sidecar. Caller must hold `self.sync_lock`.
    fn ensure_ram_caught_up_for_compaction(
        &self,
        db: &Connection,
        target_pos: i64,
    ) -> Result<(), Error> {
        let cur_through = self.indexed_through_atomic.load(Ordering::Acquire);
        if cur_through < target_pos {
            self.catch_up_tail_in_ram_locked(db, cur_through, target_pos)?;
        }
        Ok(())
    }

    /// Publish one or more newly committed writes (in strict ascending `position` order)
    /// into this shared scope index and append only the missing delta tail to sidecars.
    pub(crate) fn publish_committed(
        &self,
        db: &Connection,
        items: &[CommittedItem],
    ) -> Result<(), Error> {
        if items.is_empty() {
            return Ok(());
        }
        let prof = write_profiling_enabled();
        let t_sync = prof.then(Instant::now);
        let mut cursor = self.sync_lock.lock().unwrap();
        if prof {
            WRITE_PROFILE
                .sync_lock_wait_ns
                .fetch_add(elapsed_ns(t_sync), Ordering::Relaxed);
        }

        if let Some(msg) =
            take_injected_publish_failure(&self.scope, PublicationFaultStage::BeforeRam)
        {
            return Err(io_storage_err(msg));
        }

        let first_new_pos = items[0].position;
        let last_new_pos = items[items.len() - 1].position;
        let cur_through = self.indexed_through_atomic.load(Ordering::Acquire);

        // Fast contiguous RAM publication: when no other process committed rows in
        // `(cur_through, first_new_pos - 1]`, publish straight to RAM and release `state.write()`
        // BEFORE acquiring the cross-process sidecar file lock so in-process readers are never
        // blocked by disk I/O.
        //
        // When another process committed rows before `first_new_pos`, skip eager RAM catch-up and
        // re-embedding here; `ensure_synced_for_read()` catches up lazily on the next read/fetch
        // in this process, avoiding `(P - 1) * N` redundant SQLite reads and embeddings across
        // concurrent writer processes.
        if first_new_pos == cur_through + 1 {
            let t_mem = prof.then(Instant::now);
            let mut state = self.state.write().unwrap();
            let sem_was_in_sync = !semantic_needs_rebuild(&state, self.encoder.is_some());
            let mut max_seen = state.index.indexed_through();
            if sem_was_in_sync && self.encoder.is_some() {
                state.semantic.reserve(items.len());
            }
            for item in items {
                if item.position > state.index.indexed_through() {
                    state.index.push(item.atom, item.position);
                    state
                        .index
                        .set_validity(item.position as u64, item.valid_from, item.valid_until);
                    state
                        .index
                        .set_constraint_hash(item.position as u64, item.constraint_hash);
                    if item.operations[0].is_some() {
                        state.index.set_operations(
                            item.position as u64,
                            item.atom.topic(),
                            item.atom.subject(),
                            item.operations,
                        );
                    }
                    state
                        .index
                        .index_bm25_doc(item.position as u64, &item.bm25_tokens);
                    if sem_was_in_sync {
                        if let Some((bands, flags)) = item.sem_entry {
                            state.semantic.push(
                                item.position as u64,
                                bands,
                                flags,
                                item.position,
                            );
                        }
                    }
                }
                for &(target_jid, by_pos) in &item.retire_pairs {
                    state.index.retire(target_jid, by_pos);
                }
                max_seen = max_seen.max(item.position);
            }
            if max_seen > state.index.indexed_through() {
                state.index.set_indexed_through(max_seen);
            }
            if sem_was_in_sync && max_seen > state.semantic.indexed_through() {
                state.semantic.set_indexed_through(max_seen);
            }
            self.update_atomics(&state);
            drop(state);
            if prof {
                WRITE_PROFILE
                    .in_memory_pub_ns
                    .fetch_add(elapsed_ns(t_mem), Ordering::Relaxed);
            }
        }

        if let Some(msg) =
            take_injected_publish_failure(&self.scope, PublicationFaultStage::AfterRam)
        {
            return Err(io_storage_err(msg));
        }

        if self.sidecar_path.is_none() && self.semantic_sidecar_path.is_none() {
            return Ok(());
        }

        let t_lock = prof.then(Instant::now);
        let mut lock_guard = self
            .lock_file
            .as_ref()
            .and_then(|f| SidecarLockGuard::acquire(f).ok());
        if prof {
            WRITE_PROFILE
                .sidecar_lock_acq_ns
                .fetch_add(elapsed_ns(t_lock), Ordering::Relaxed);
        }

        // Pull the latest cross-process sidecar cursor from the already-open `.lock` file (~3 µs)
        // so we can open `.atoms`/`.sem` append-only (`FILE_APPEND_DATA`) without triggering
        // Windows `GENERIC_READ | GENERIC_WRITE` minifilter scan overhead or extra tail reads.
        if let Some(ref lf) = self.lock_file {
            cursor.load_from_lock_file(lf);
        }
        let mut cursor_dirty = false;

        // Cached rare lock-race gap events `(after_pos, events, retires)` loaded only if a
        // writer reaches the sidecar lock ahead of an earlier SQLite committer.
        let mut cached_gap: Option<(i64, Vec<StoredEventForIndex>, Vec<(i64, i64)>)> = None;

        // 1. Persist `.atoms` delta tail (or compact).
        //    IMPORTANT on Windows: open append-only (`OpenOptions::new().append(true)`) for the
        //    common length-verified append path; opening with read+write triggers ~5-12 ms
        //    Windows Defender minifilter scans on CloseHandle. Fall back to a read-only
        //    `File::open` ONLY when `actual_len != expected_len`.
        if let Some(ref atoms_path) = self.sidecar_path {
            let t_atoms = prof.then(Instant::now);
            let mut need_compact = cursor.atoms_dirty;
            if !need_compact {
                let append_handle = OpenOptions::new().append(true).open(atoms_path).ok();
                let mut disk_opt = None;
                let mut opened_append = None;

                if let Some(app_file) = append_handle {
                    let actual_len = app_file.metadata().map(|m| m.len()).unwrap_or(0);
                    let matched = cursor
                        .atoms_file_len
                        .is_some_and(|exp_len| actual_len == exp_len && actual_len >= 32);
                    if matched {
                        disk_opt = Some(crate::retrieval::index::SidecarDiskState {
                            disk_through: cursor.atoms_persisted_through,
                            appended_records: cursor.atoms_appended,
                            total_records: cursor.atoms_total,
                            file_len: actual_len,
                            header_reloaded: false,
                        });
                        opened_append = Some(app_file);
                    } else {
                        drop(app_file);
                        if let Ok(mut ro_file) = File::open(atoms_path) {
                            if let Some(disk) = ScopeIndex::inspect_open_file(
                                &mut ro_file,
                                cursor.atoms_file_len,
                                cursor.atoms_persisted_through,
                                cursor.atoms_appended,
                                cursor.atoms_total,
                            ) {
                                if prof {
                                    WRITE_PROFILE
                                        .sidecar_atoms_tail_inspects
                                        .fetch_add(1, Ordering::Relaxed);
                                }
                                disk_opt = Some(disk);
                            }
                        }
                    }
                }

                if let Some(disk) = disk_opt {
                    cursor.atoms_file_len = Some(disk.file_len);
                    cursor.atoms_persisted_through = disk.disk_through;
                    cursor.atoms_appended = disk.appended_records;
                    cursor.atoms_total = disk.total_records;

                    if disk.disk_through < last_new_pos {
                        let mut gap_frames: Vec<TailAtomFrame> = Vec::new();
                        if disk.disk_through < first_new_pos - 1 {
                            let t_xproc = prof.then(Instant::now);
                            let upper = first_new_pos - 1;
                            let gap_ev = load_events_for_index_in_range(
                                db,
                                &self.scope,
                                disk.disk_through,
                                upper,
                            )?;
                            let gap_ret = load_supersedes_in_range(
                                db,
                                &self.scope,
                                disk.disk_through,
                                upper,
                            )?;
                            if prof {
                                WRITE_PROFILE
                                    .xproc_catchup_ns
                                    .fetch_add(elapsed_ns(t_xproc), Ordering::Relaxed);
                                WRITE_PROFILE
                                    .xproc_catchup_calls
                                    .fetch_add(1, Ordering::Relaxed);
                                WRITE_PROFILE
                                    .xproc_catchup_events
                                    .fetch_add(gap_ev.len() as u64, Ordering::Relaxed);
                            }
                            gap_frames = pair_events_and_retires(&gap_ev, &gap_ret);
                            cached_gap = Some((disk.disk_through, gap_ev, gap_ret));
                        }

                        let mut frame_refs: Vec<(i64, Option<&Atom>, &[(u64, u64)])> =
                            Vec::with_capacity(gap_frames.len() + items.len());
                        for f in &gap_frames {
                            if f.position > disk.disk_through {
                                frame_refs.push((
                                    f.position,
                                    f.atom.as_ref(),
                                    f.retires.as_slice(),
                                ));
                            }
                        }
                        for item in items {
                            if item.position > disk.disk_through {
                                frame_refs.push((
                                    item.position,
                                    Some(&item.atom),
                                    item.retire_pairs.as_slice(),
                                ));
                            }
                        }

                        if !frame_refs.is_empty() {
                            let threshold = sidecar_compact_threshold(disk.total_records);
                            if disk.appended_records.saturating_add(frame_refs.len()) < threshold {
                                let target_file = match opened_append {
                                    Some(f) => Ok(f),
                                    None => OpenOptions::new().append(true).open(atoms_path),
                                };
                                match target_file.and_then(|mut f| {
                                    ScopeIndex::append_deltas_to_open_file(&mut f, &frame_refs)
                                }) {
                                    Ok(Some(written)) => {
                                        if prof {
                                            WRITE_PROFILE
                                                .sidecar_atoms_appends
                                                .fetch_add(1, Ordering::Relaxed);
                                            WRITE_PROFILE
                                                .sidecar_atoms_append_bytes
                                                .fetch_add(written, Ordering::Relaxed);
                                        }
                                        cursor.atoms_file_len = Some(disk.file_len + written);
                                        cursor.atoms_persisted_through = last_new_pos;
                                        cursor.atoms_appended =
                                            disk.appended_records.saturating_add(frame_refs.len());
                                        cursor.atoms_total =
                                            disk.total_records.saturating_add(frame_refs.len());
                                        cursor_dirty = true;
                                    }
                                    _ => {
                                        need_compact = true;
                                    }
                                }
                            } else {
                                drop(opened_append);
                                need_compact = true;
                            }
                        }
                    }
                } else {
                    need_compact = true;
                }
            }

            if need_compact {
                // Release the cross-process sidecar lock while catching up RAM from SQLite
                // so other writer processes are not blocked during catch-up/re-embedding.
                let mut still_need_compact = true;
                if self.indexed_through_atomic.load(Ordering::Acquire) < last_new_pos {
                    drop(lock_guard);
                    self.ensure_ram_caught_up_for_compaction(db, last_new_pos)?;
                    let t_relock = prof.then(Instant::now);
                    lock_guard = self
                        .lock_file
                        .as_ref()
                        .and_then(|f| SidecarLockGuard::acquire(f).ok());
                    if prof {
                        WRITE_PROFILE
                            .sidecar_lock_acq_ns
                            .fetch_add(elapsed_ns(t_relock), Ordering::Relaxed);
                    }
                    if let Some(ref lf) = self.lock_file {
                        cursor.load_from_lock_file(lf);
                        if !cursor.atoms_dirty
                            && cursor.atoms_persisted_through >= last_new_pos
                            && cursor.atoms_appended < sidecar_compact_threshold(cursor.atoms_total)
                        {
                            still_need_compact = false;
                        }
                    }
                }
                if still_need_compact {
                    self.ensure_ram_caught_up_for_compaction(db, last_new_pos)?;
                    let mut state = self.state.write().unwrap();
                    state.atoms_dirty = cursor.atoms_dirty;
                    state.semantic_dirty = cursor.semantic_dirty;
                    let save_res = save_atoms_sidecar(db, &self.scope, &mut state);
                    cursor.atoms_dirty = state.atoms_dirty;
                    cursor.atoms_file_len = state.atoms_file_len;
                    cursor.atoms_persisted_through = state.atoms_persisted_through;
                    cursor.atoms_appended = state.index.appended_records();
                    cursor.atoms_total = state.index.len();
                    cursor_dirty = true;
                    self.update_atomics(&state);
                    drop(state);
                    if let Err(err) = save_res {
                        return Err(io_storage_err(format!(
                            "atoms sidecar publication failed: {err}"
                        )));
                    }
                }
            }
            if prof {
                WRITE_PROFILE
                    .sidecar_atoms_persist_ns
                    .fetch_add(elapsed_ns(t_atoms), Ordering::Relaxed);
            }
        }

        // 2. Persist `.sem` delta tail (or compact) using the same append-only fast path.
        if let (Some(sem_path), Some(enc)) = (&self.semantic_sidecar_path, &self.encoder) {
            let t_sem = prof.then(Instant::now);
            let mut need_compact = cursor.semantic_dirty
                || self.semantic_lagging_atomic.load(Ordering::Acquire);
            if !need_compact {
                let append_handle = OpenOptions::new().append(true).open(sem_path).ok();
                let mut disk_opt = None;
                let mut opened_append = None;

                if let Some(app_file) = append_handle {
                    let actual_len = app_file.metadata().map(|m| m.len()).unwrap_or(0);
                    let min_hdr = (26 + enc.model_id().len()) as u64;
                    let matched = cursor
                        .sem_file_len
                        .is_some_and(|exp_len| actual_len == exp_len && actual_len >= min_hdr);
                    if matched {
                        disk_opt = Some(crate::retrieval::index::SidecarDiskState {
                            disk_through: cursor.sem_persisted_through,
                            appended_records: cursor.sem_appended,
                            total_records: cursor.sem_total,
                            file_len: actual_len,
                            header_reloaded: false,
                        });
                        opened_append = Some(app_file);
                    } else {
                        drop(app_file);
                        if let Ok(mut ro_file) = File::open(sem_path) {
                            if let Some(disk) = SemanticIndex::inspect_open_file(
                                &mut ro_file,
                                enc.model_id(),
                                cursor.sem_file_len,
                                cursor.sem_persisted_through,
                                cursor.sem_appended,
                                cursor.sem_total,
                            ) {
                                if prof {
                                    WRITE_PROFILE
                                        .sidecar_sem_tail_inspects
                                        .fetch_add(1, Ordering::Relaxed);
                                }
                                disk_opt = Some(disk);
                            }
                        }
                    }
                }

                if let Some(disk) = disk_opt {
                    cursor.sem_file_len = Some(disk.file_len);
                    cursor.sem_persisted_through = disk.disk_through;
                    cursor.sem_appended = disk.appended_records;
                    cursor.sem_total = disk.total_records;

                    if disk.disk_through < last_new_pos {
                        let mut records: Vec<(u64, SemanticBands, u8, i64)> =
                            Vec::with_capacity(items.len());
                        if disk.disk_through < first_new_pos - 1 {
                            let t_xproc = prof.then(Instant::now);
                            if let Some((gap_after, ref gap_ev, _)) = cached_gap {
                                if gap_after <= disk.disk_through {
                                    let filtered: Vec<&StoredEventForIndex> = gap_ev
                                        .iter()
                                        .filter(|e| e.position > disk.disk_through)
                                        .collect();
                                    if !filtered.is_empty() {
                                        let pairs: Vec<(&str, &str)> = filtered
                                            .iter()
                                            .map(|e| (e.situation_src.as_str(), e.action.as_str()))
                                            .collect();
                                        let embedded = enc.embed_batch(&pairs);
                                        for (ev, (bands, flags)) in filtered.iter().zip(embedded) {
                                            records.push((
                                                ev.position as u64,
                                                bands,
                                                flags,
                                                ev.position,
                                            ));
                                        }
                                    }
                                } else {
                                    let rows = load_semantic_rows_in_range(
                                        db,
                                        &self.scope,
                                        disk.disk_through,
                                        first_new_pos - 1,
                                    )?;
                                    if !rows.is_empty() {
                                        let pairs: Vec<(&str, &str)> = rows
                                            .iter()
                                            .map(|(_, sit, act)| (sit.as_str(), act.as_str()))
                                            .collect();
                                        let embedded = enc.embed_batch(&pairs);
                                        for ((pos, _, _), (bands, flags)) in
                                            rows.iter().zip(embedded)
                                        {
                                            records.push((*pos as u64, bands, flags, *pos));
                                        }
                                    }
                                }
                            } else {
                                let rows = load_semantic_rows_in_range(
                                    db,
                                    &self.scope,
                                    disk.disk_through,
                                    first_new_pos - 1,
                                )?;
                                if !rows.is_empty() {
                                    let pairs: Vec<(&str, &str)> = rows
                                        .iter()
                                        .map(|(_, sit, act)| (sit.as_str(), act.as_str()))
                                        .collect();
                                    let embedded = enc.embed_batch(&pairs);
                                    for ((pos, _, _), (bands, flags)) in rows.iter().zip(embedded) {
                                        records.push((*pos as u64, bands, flags, *pos));
                                    }
                                }
                            }
                            if prof {
                                WRITE_PROFILE
                                    .xproc_catchup_ns
                                    .fetch_add(elapsed_ns(t_xproc), Ordering::Relaxed);
                            }
                        }

                        for item in items {
                            if item.position > disk.disk_through {
                                if let Some((bands, flags)) = item.sem_entry {
                                    records.push((
                                        item.position as u64,
                                        bands,
                                        flags,
                                        item.position,
                                    ));
                                }
                            }
                        }

                        if !records.is_empty() {
                            let threshold = sem_compact_threshold(disk.total_records);
                            if disk.appended_records.saturating_add(records.len()) < threshold {
                                let target_file = match opened_append {
                                    Some(f) => Ok(f),
                                    None => OpenOptions::new().append(true).open(sem_path),
                                };
                                match target_file.and_then(|mut f| {
                                    SemanticIndex::append_records_to_open_file(&mut f, &records)
                                }) {
                                    Ok(written) => {
                                        if prof {
                                            WRITE_PROFILE
                                                .sidecar_sem_appends
                                                .fetch_add(1, Ordering::Relaxed);
                                            WRITE_PROFILE
                                                .sidecar_sem_append_bytes
                                                .fetch_add(written, Ordering::Relaxed);
                                        }
                                        cursor.sem_file_len = Some(disk.file_len + written);
                                        cursor.sem_persisted_through = last_new_pos;
                                        cursor.sem_appended =
                                            disk.appended_records.saturating_add(records.len());
                                        cursor.sem_total =
                                            disk.total_records.saturating_add(records.len());
                                        cursor_dirty = true;
                                    }
                                    Err(_) => {
                                        need_compact = true;
                                    }
                                }
                            } else {
                                drop(opened_append);
                                need_compact = true;
                            }
                        }
                    }
                } else {
                    need_compact = true;
                }
            }

            if need_compact {
                let mut still_need_compact = true;
                if self.indexed_through_atomic.load(Ordering::Acquire) < last_new_pos {
                    drop(lock_guard);
                    self.ensure_ram_caught_up_for_compaction(db, last_new_pos)?;
                    let t_relock = prof.then(Instant::now);
                    lock_guard = self
                        .lock_file
                        .as_ref()
                        .and_then(|f| SidecarLockGuard::acquire(f).ok());
                    if prof {
                        WRITE_PROFILE
                            .sidecar_lock_acq_ns
                            .fetch_add(elapsed_ns(t_relock), Ordering::Relaxed);
                    }
                    if let Some(ref lf) = self.lock_file {
                        cursor.load_from_lock_file(lf);
                        if !cursor.semantic_dirty
                            && !self.semantic_lagging_atomic.load(Ordering::Acquire)
                            && cursor.sem_persisted_through >= last_new_pos
                            && cursor.sem_appended < sem_compact_threshold(cursor.sem_total)
                        {
                            still_need_compact = false;
                        }
                    }
                }
                if still_need_compact {
                    self.ensure_ram_caught_up_for_compaction(db, last_new_pos)?;
                    let mut state = self.state.write().unwrap();
                    state.atoms_dirty = cursor.atoms_dirty;
                    state.semantic_dirty = cursor.semantic_dirty;
                    if semantic_needs_rebuild(&state, true) {
                        if prof {
                            WRITE_PROFILE
                                .sidecar_sem_rebuilds
                                .fetch_add(1, Ordering::Relaxed);
                        }
                        rebuild_semantic_into_state(
                            db,
                            &self.scope,
                            self.encoder.as_ref(),
                            &mut state,
                            false,
                        )?;
                    }
                    let save_res = save_semantic_sidecar(db, &self.scope, &mut state);
                    cursor.semantic_dirty = state.semantic_dirty;
                    cursor.sem_file_len = state.sem_file_len;
                    cursor.sem_persisted_through = state.sem_persisted_through;
                    cursor.sem_appended = state.semantic.appended_records();
                    cursor.sem_total = state.semantic.len();
                    cursor_dirty = true;
                    self.update_atomics(&state);
                    drop(state);
                    if let Err(err) = save_res {
                        return Err(io_storage_err(format!(
                            "semantic sidecar publication failed: {err}"
                        )));
                    }
                }
            }
            if prof {
                WRITE_PROFILE
                    .sidecar_sem_persist_ns
                    .fetch_add(elapsed_ns(t_sem), Ordering::Relaxed);
            }
        }

        if cursor_dirty {
            if let Some(ref lf) = self.lock_file {
                cursor.store_to_lock_file(lf);
            }
        }
        drop(lock_guard);

        Ok(())
    }

    /// Snapshot lightweight publication & recovery diagnostics for this scope.
    pub(crate) fn publication_diagnostics(&self) -> PublicationDiagnostics {
        let diag = self.diagnostics.lock().unwrap();
        let publication_pending = self.publication_pending_atomic.load(Ordering::Acquire);
        let pending_through = if publication_pending {
            self.pending_through_atomic.load(Ordering::Acquire)
        } else {
            0
        };
        PublicationDiagnostics {
            scope: self.scope.clone(),
            publication_pending,
            pending_through,
            indexed_through: self.indexed_through_atomic.load(Ordering::Acquire),
            publication_failures: diag.publication_failures,
            recovery_attempts: diag.recovery_attempts,
            recovery_successes: diag.recovery_successes,
            recovery_failures: diag.recovery_failures,
            retry_reconciliations: diag.retry_reconciliations,
            last_error: diag.last_error.clone(),
            last_pending_positions: diag.last_pending_positions.clone(),
            last_pending_event_ids: diag.last_pending_event_ids.clone(),
        }
    }

    /// Reset diagnostic counters and `last_error` without clearing an active pending state.
    pub(crate) fn reset_publication_diagnostics(&self) {
        let mut diag = self.diagnostics.lock().unwrap();
        diag.publication_failures = 0;
        diag.recovery_attempts = 0;
        diag.recovery_successes = 0;
        diag.recovery_failures = 0;
        diag.retry_reconciliations = 0;
        diag.last_error = None;
    }

    pub(crate) fn record_pending_items(&self, positions: &[i64], event_ids: &[String]) {
        let mut diag = self.diagnostics.lock().unwrap();
        diag.last_pending_positions = positions.to_vec();
        diag.last_pending_event_ids = event_ids.to_vec();
    }

    pub(crate) fn mark_remote_publication_pending(&self, pending: &PublicationPendingError) {
        let max_pos = pending.positions.iter().copied().max().unwrap_or(0);
        self.ram_sync_invalidated_atomic
            .store(true, Ordering::Release);
        let already_pending = self
            .publication_pending_atomic
            .swap(true, Ordering::AcqRel);
        self.pending_through_atomic
            .fetch_max(max_pos, Ordering::AcqRel);
        let mut diag = self.diagnostics.lock().unwrap();
        if !already_pending {
            diag.publication_failures += 1;
        }
        diag.last_error = Some(pending.detail.clone());
        diag.last_pending_positions = pending.positions.clone();
        diag.last_pending_event_ids = pending.event_ids.clone();
    }

    pub(crate) fn is_publication_pending(&self) -> bool {
        self.publication_pending_atomic.load(Ordering::Acquire)
    }

    pub(crate) fn on_remote_write_published(&self, db: &Connection, max_pos: i64) {
        if !self.publication_pending_atomic.load(Ordering::Acquire) {
            return;
        }
        let _ = self.ensure_synced_for_read_ram_only(db);
        if self.indexed_through_atomic.load(Ordering::Acquire) >= max_pos {
            self.pending_through_atomic.store(0, Ordering::Release);
            self.publication_pending_atomic
                .store(false, Ordering::Release);
            let mut diag = self.diagnostics.lock().unwrap();
            diag.last_pending_positions.clear();
            diag.last_pending_event_ids.clear();
        }
    }

    /// Returns `true` when an idempotent retry referencing `required_through` must
    /// reconcile visibility before returning success to the caller.
    pub(crate) fn needs_retry_reconcile(&self, required_through: i64) -> bool {
        self.publication_pending_atomic.load(Ordering::Acquire)
            || self.ram_sync_invalidated_atomic.load(Ordering::Acquire)
            || self.semantic_lagging_atomic.load(Ordering::Acquire)
            || self.indexed_through_atomic.load(Ordering::Acquire) < required_through
    }

    fn invalidate_sync_state(&self, db: &Connection, target_pos: i64, err_msg: &str) {
        self.ram_sync_invalidated_atomic
            .store(true, Ordering::Release);
        self.publication_pending_atomic
            .store(true, Ordering::Release);
        self.pending_through_atomic
            .fetch_max(target_pos, Ordering::AcqRel);
        {
            let mut diag = self.diagnostics.lock().unwrap();
            diag.publication_failures += 1;
            diag.last_error = Some(err_msg.to_owned());
        }

        let mut cursor = self.sync_lock.lock().unwrap();
        cursor.atoms_file_len = None;
        cursor.atoms_persisted_through = 0;
        cursor.sem_file_len = None;
        cursor.sem_persisted_through = 0;
        cursor.atoms_dirty = self.sidecar_path.is_some();
        cursor.semantic_dirty = self.semantic_sidecar_path.is_some() && self.encoder.is_some();

        let mut state = self.state.write().unwrap();
        state.atoms_file_len = None;
        state.atoms_persisted_through = 0;
        state.sem_file_len = None;
        state.sem_persisted_through = 0;
        state.atoms_dirty = cursor.atoms_dirty;
        state.semantic_dirty = cursor.semantic_dirty;
        let atoms_dirty = state.atoms_dirty;
        let sem_dirty = state.semantic_dirty;
        drop(state);
        drop(cursor);

        if !self.db.is_memory && (atoms_dirty || sem_dirty) {
            let _ = persist_dirty_flags(db, &self.scope, atoms_dirty, sem_dirty);
        }
    }

    fn reconcile_journal_tail_locked(
        &self,
        db: &Connection,
        cursor: &mut SidecarCursor,
        required_through: i64,
    ) -> Result<(), Error> {
        if let Some(msg) = take_injected_reconcile_failure(&self.scope) {
            return Err(io_storage_err(msg));
        }

        let stats = read_journal_scope_stats(db, &self.scope)?;
        if stats.max_pos < required_through {
            return Err(io_storage_err(format!(
                "committed position {required_through} not visible in journal for scope {:?} (max_pos={})",
                self.scope, stats.max_pos
            )));
        }

        let cur_through = self.indexed_through_atomic.load(Ordering::Acquire);
        if cur_through > stats.max_pos {
            let mut state = self.state.write().unwrap();
            rebuild_atoms_ram_into_state(db, &self.scope, &mut state)?;
            if self.encoder.is_some() {
                rebuild_semantic_into_state(
                    db,
                    &self.scope,
                    self.encoder.as_ref(),
                    &mut state,
                    false,
                )?;
            }
            self.update_atomics(&state);
        } else {
            if cur_through < stats.max_pos {
                self.catch_up_tail_in_ram_locked(db, cur_through, stats.max_pos)?;
            }
            let mut state = self.state.write().unwrap();
            if !atoms_match_journal(&state.index, &stats) {
                rebuild_atoms_ram_into_state(db, &self.scope, &mut state)?;
            }
            if self.encoder.is_some() && !semantic_matches_journal(&state.semantic, &stats) {
                rebuild_semantic_into_state(
                    db,
                    &self.scope,
                    self.encoder.as_ref(),
                    &mut state,
                    false,
                )?;
            }
            self.update_atomics(&state);
        }
        self.ram_sync_invalidated_atomic
            .store(false, Ordering::Release);

        let cur_terms_ver = self.terms_version_atomic.load(Ordering::Acquire);
        let latest_terms_ver = query_scope_terms_version(db, &self.scope)?;
        if latest_terms_ver != cur_terms_ver {
            let rules = load_active_term_rules(db, &self.scope)?;
            let mut state = self.state.write().unwrap();
            state.active_term_rules = rules;
            self.terms_version_atomic
                .store(latest_terms_ver, Ordering::Release);
        }

        if self.sidecar_path.is_some() || self.semantic_sidecar_path.is_some() {
            let _lock_guard = self
                .lock_file
                .as_ref()
                .and_then(|f| SidecarLockGuard::acquire(f).ok());
            let mut state = self.state.write().unwrap();
            state.atoms_dirty |= cursor.atoms_dirty;
            state.semantic_dirty |= cursor.semantic_dirty;

            if self.sidecar_path.is_some() {
                let need_atoms = cursor.atoms_dirty
                    || state.atoms_dirty
                    || cursor.atoms_persisted_through < stats.max_pos
                    || state.atoms_file_len.is_none();
                if need_atoms {
                    let res = save_atoms_sidecar(db, &self.scope, &mut state);
                    cursor.atoms_dirty = state.atoms_dirty;
                    cursor.atoms_file_len = state.atoms_file_len;
                    cursor.atoms_persisted_through = state.atoms_persisted_through;
                    cursor.atoms_appended = state.index.appended_records();
                    cursor.atoms_total = state.index.len();
                    if let Err(err) = res {
                        self.update_atomics(&state);
                        return Err(io_storage_err(format!(
                            "atoms sidecar reconciliation failed: {err}"
                        )));
                    }
                }
            }

            if self.semantic_sidecar_path.is_some() && self.encoder.is_some() {
                let need_sem = cursor.semantic_dirty
                    || state.semantic_dirty
                    || cursor.sem_persisted_through < stats.max_pos
                    || state.sem_file_len.is_none();
                if need_sem {
                    let res = save_semantic_sidecar(db, &self.scope, &mut state);
                    cursor.semantic_dirty = state.semantic_dirty;
                    cursor.sem_file_len = state.sem_file_len;
                    cursor.sem_persisted_through = state.sem_persisted_through;
                    cursor.sem_appended = state.semantic.appended_records();
                    cursor.sem_total = state.semantic.len();
                    if let Err(err) = res {
                        self.update_atomics(&state);
                        return Err(io_storage_err(format!(
                            "semantic sidecar reconciliation failed: {err}"
                        )));
                    }
                }
            }

            cursor.sync_from_state(&state);
            if let Some(ref lf) = self.lock_file {
                cursor.store_to_lock_file(lf);
            }
            self.update_atomics(&state);
        }

        self.pending_through_atomic.store(0, Ordering::Release);
        self.publication_pending_atomic
            .store(false, Ordering::Release);
        Ok(())
    }

    fn run_recovery_reconcile(
        &self,
        db: &Connection,
        required_through: i64,
        is_retry: bool,
    ) -> Result<(), String> {
        {
            let mut diag = self.diagnostics.lock().unwrap();
            diag.recovery_attempts += 1;
        }
        let mut cursor = self.sync_lock.lock().unwrap();
        match self.reconcile_journal_tail_locked(db, &mut cursor, required_through) {
            Ok(()) => {
                drop(cursor);
                let mut diag = self.diagnostics.lock().unwrap();
                diag.recovery_successes += 1;
                if is_retry {
                    diag.retry_reconciliations += 1;
                }
                diag.last_pending_positions.clear();
                diag.last_pending_event_ids.clear();
                Ok(())
            }
            Err(rec_err) => {
                drop(cursor);
                let rec_msg = rec_err.to_string();
                self.publication_pending_atomic
                    .store(true, Ordering::Release);
                self.pending_through_atomic
                    .fetch_max(required_through, Ordering::AcqRel);
                let mut diag = self.diagnostics.lock().unwrap();
                diag.recovery_failures += 1;
                diag.last_error = Some(rec_msg.clone());
                Err(rec_msg)
            }
        }
    }

    /// Publish committed items and, if publication fails (or a previous write left
    /// publication pending), invalidate sync state and reconcile the journal tail.
    pub(crate) fn publish_committed_with_recovery(
        &self,
        db: &Connection,
        items: &[CommittedItem],
    ) -> Result<(), String> {
        if items.is_empty() {
            return Ok(());
        }
        let last_new_pos = items[items.len() - 1].position;
        match self.publish_committed(db, items) {
            Ok(()) => {
                if !self.publication_pending_atomic.load(Ordering::Acquire) {
                    return Ok(());
                }
                self.run_recovery_reconcile(db, last_new_pos, false)
            }
            Err(pub_err) => {
                let pub_msg = pub_err.to_string();
                self.invalidate_sync_state(db, last_new_pos, &pub_msg);
                self.run_recovery_reconcile(db, last_new_pos, false)
            }
        }
    }

    /// Reconcile visibility before returning success on an idempotent retry.
    pub(crate) fn reconcile_for_retry(
        &self,
        db: &Connection,
        required_through: i64,
    ) -> Result<(), String> {
        self.run_recovery_reconcile(db, required_through, true)
    }

    /// Explicitly reconcile the scope's journal tail into RAM and sidecar indexes.
    pub(crate) fn reconcile_publication(&self, db: &Connection) -> Result<(), Error> {
        let required = self.pending_through_atomic.load(Ordering::Acquire);
        self.run_recovery_reconcile(db, required, false)
            .map_err(io_storage_err)
    }
}

