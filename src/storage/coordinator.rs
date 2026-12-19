//! Database-level coordinator and leader-follower SQLite group committer.

use super::diagnostics::{WRITE_PROFILE, elapsed_ns, write_profiling_enabled};
use super::journal::{
    CommittedItem, PreparedWrite, WriteCommitStatus, WriteOutcome, apply_atomic_batch_in_tx,
    apply_batch_direct_in_tx, apply_single_write_in_tx, ensure_wal_mode, init_db_schema,
    install_busy_handler, is_memory_db, query_global_next_pos,
};
use super::scope::SharedScope;
use crate::{Error, PublicationPendingError};
use rusqlite::{Connection, TransactionBehavior};
use std::collections::{HashMap, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, Weak};
use std::time::Instant;

/// Upper bound on queued submissions drained into one group-commit SQLite transaction.
const MAX_GROUP_COMMIT_ENTRIES: usize = 256;

static NEXT_MEMORY_DB_ID: AtomicU64 = AtomicU64::new(1);
static DB_REGISTRY: OnceLock<Mutex<HashMap<DbKey, Weak<DbCoordinator>>>> = OnceLock::new();
static DB_INIT_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum DbKey {
    File(PathBuf),
    Memory(u64),
}


struct WaitSlot {
    done: bool,
    become_leader: bool,
    result: Option<Result<Vec<WriteOutcome>, Error>>,
}

struct CommitEntry {
    scope: Arc<SharedScope>,
    writes: Vec<PreparedWrite>,
    atomic_batch: bool,
    waiter: Arc<(Mutex<WaitSlot>, Condvar)>,
}

struct GroupQueue {
    committing: bool,
    pending: VecDeque<CommitEntry>,
}

pub(crate) struct DbCoordinator {
    key: DbKey,
    pub(crate) is_memory: bool,
    writer_db: Option<Mutex<Connection>>,
    queue: Mutex<GroupQueue>,
    scopes: Mutex<HashMap<String, Weak<SharedScope>>>,
    scope_init_lock: Mutex<()>,
}

struct LeaderHandOffGuard<'a> {
    queue: &'a Mutex<GroupQueue>,
    armed: bool,
}

impl Drop for LeaderHandOffGuard<'_> {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        if let Ok(mut q) = self.queue.lock() {
            if let Some(next) = q.pending.front() {
                let (lock, cvar) = &*next.waiter;
                if let Ok(mut slot) = lock.lock() {
                    slot.become_leader = true;
                    cvar.notify_one();
                    return;
                }
            }
            q.committing = false;
        }
    }
}

impl DbCoordinator {
    pub(crate) fn for_path(db_path: &Path) -> Result<(Arc<Self>, Connection), Error> {
        if is_memory_db(db_path) {
            let mut db = Connection::open(db_path)?;
            init_db_schema(&mut db)?;
            let coord = Arc::new(Self {
                key: DbKey::Memory(NEXT_MEMORY_DB_ID.fetch_add(1, Ordering::Relaxed)),
                is_memory: true,
                writer_db: None,
                queue: Mutex::new(GroupQueue {
                    committing: false,
                    pending: VecDeque::new(),
                }),
                scopes: Mutex::new(HashMap::new()),
                scope_init_lock: Mutex::new(()),
            });
            return Ok((coord, db));
        }

        // Open the session's read connection first so the file exists for canonicalization.
        let mut session_db = Connection::open(db_path)?;
        install_busy_handler(&mut session_db)?;
        let canon = fs::canonicalize(db_path).unwrap_or_else(|_| db_path.to_path_buf());
        let key = DbKey::File(canon.clone());

        let registry = DB_REGISTRY.get_or_init(|| Mutex::new(HashMap::new()));
        {
            let map = registry.lock().unwrap();
            if let Some(weak) = map.get(&key) {
                if let Some(existing) = weak.upgrade() {
                    return Ok((existing, session_db));
                }
            }
        }

        // Serialize cold DB coordinator creation so concurrent opens on a new DB run DDL once.
        let init_lock = DB_INIT_LOCK.get_or_init(|| Mutex::new(()));
        let _init_guard = init_lock.lock().unwrap();
        {
            let map = registry.lock().unwrap();
            if let Some(weak) = map.get(&key) {
                if let Some(existing) = weak.upgrade() {
                    return Ok((existing, session_db));
                }
            }
        }

        // Initialize schema once on the coordinator's dedicated durable writer connection.
        let mut writer_conn = Connection::open(&canon)?;
        init_db_schema(&mut writer_conn)?;

        let mut map = registry.lock().unwrap();
        map.retain(|_, w| w.strong_count() > 0);

        let coord = Arc::new(Self {
            key: key.clone(),
            is_memory: false,
            writer_db: Some(Mutex::new(writer_conn)),
            queue: Mutex::new(GroupQueue {
                committing: false,
                pending: VecDeque::new(),
            }),
            scopes: Mutex::new(HashMap::new()),
            scope_init_lock: Mutex::new(()),
        });
        map.insert(key, Arc::downgrade(&coord));
        drop(map);

        // Ensure the session connection sees WAL mode cleanly.
        let _ = ensure_wal_mode(&session_db);
        Ok((coord, session_db))
    }

    pub(crate) fn get_or_open_scope(
        self: &Arc<Self>,
        db: &Connection,
        db_path: &Path,
        scope: &str,
    ) -> Result<Arc<SharedScope>, Error> {
        {
            let map = self.scopes.lock().unwrap();
            if let Some(weak) = map.get(scope) {
                if let Some(existing) = weak.upgrade() {
                    drop(map);
                    existing.ensure_open_health(db)?;
                    return Ok(existing);
                }
            }
        }

        let _init_guard = self.scope_init_lock.lock().unwrap();
        {
            let map = self.scopes.lock().unwrap();
            if let Some(weak) = map.get(scope) {
                if let Some(existing) = weak.upgrade() {
                    drop(map);
                    drop(_init_guard);
                    existing.ensure_open_health(db)?;
                    return Ok(existing);
                }
            }
        }

        let created = SharedScope::open_cold(Arc::clone(self), db, db_path, scope)?;
        let mut map = self.scopes.lock().unwrap();
        map.retain(|_, w| w.strong_count() > 0);
        map.insert(scope.to_owned(), Arc::downgrade(&created));
        Ok(created)
    }

    /// Look up live `PublicationDiagnostics` if a coordinator and scope are already
    /// open in this process, without creating or modifying any state.
    pub(crate) fn existing_publication_diagnostics(
        db_path: &Path,
        scope: &str,
    ) -> Option<crate::PublicationDiagnostics> {
        if is_memory_db(db_path) {
            return None;
        }
        let canon = fs::canonicalize(db_path).unwrap_or_else(|_| db_path.to_path_buf());
        let key = DbKey::File(canon);
        let registry = DB_REGISTRY.get()?;
        let coord = {
            let map = registry.lock().ok()?;
            map.get(&key)?.upgrade()?
        };
        let shared = {
            let scopes = coord.scopes.lock().ok()?;
            scopes.get(scope)?.upgrade()?
        };
        Some(shared.publication_diagnostics())
    }

    /// Run a durable mutation closure on the coordinator's serialized writer connection
    /// (for file-backed DBs) or return `None` for `:memory:` DBs so the caller uses its own handle.
    pub(crate) fn run_on_writer_db<T>(
        &self,
        f: impl FnOnce(&mut Connection) -> Result<T, Error>,
    ) -> Option<Result<T, Error>> {
        let writer_mutex = self.writer_db.as_ref()?;
        let mut conn = writer_mutex.lock().unwrap();
        Some(f(&mut conn))
    }

    /// Submit one write or an atomic batch of writes through the leader-follower
    /// durable group-commit coordinator (`PRAGMA synchronous = FULL`).
    pub(crate) fn submit_writes(
        &self,
        scope: Arc<SharedScope>,
        writes: Vec<PreparedWrite>,
        atomic_batch: bool,
    ) -> Result<Vec<WriteOutcome>, Error> {
        if writes.is_empty() {
            return Ok(Vec::new());
        }

        let waiter = Arc::new((
            Mutex::new(WaitSlot {
                done: false,
                become_leader: false,
                result: None,
            }),
            Condvar::new(),
        ));
        let entry = CommitEntry {
            scope,
            writes,
            atomic_batch,
            waiter: Arc::clone(&waiter),
        };

        let prof = write_profiling_enabled();
        let t_queue = prof.then(Instant::now);

        let mut is_leader = false;
        {
            let mut q = self.queue.lock().unwrap();
            q.pending.push_back(entry);
            if !q.committing {
                q.committing = true;
                is_leader = true;
            }
        }

        if !is_leader {
            let (lock, cvar) = &*waiter;
            let mut slot = lock.lock().unwrap();
            while !slot.done && !slot.become_leader {
                slot = cvar.wait(slot).unwrap();
            }
            if slot.done {
                if prof {
                    WRITE_PROFILE
                        .coordinator_queue_ns
                        .fetch_add(elapsed_ns(t_queue), Ordering::Relaxed);
                }
                return slot.result.take().expect("result set before done");
            }
            is_leader = true;
        }

        if prof {
            WRITE_PROFILE
                .coordinator_queue_ns
                .fetch_add(elapsed_ns(t_queue), Ordering::Relaxed);
        }

        if is_leader {
            let mut guard = LeaderHandOffGuard {
                queue: &self.queue,
                armed: true,
            };

            let batch: Vec<CommitEntry> = {
                let mut q = self.queue.lock().unwrap();
                let take = q.pending.len().min(MAX_GROUP_COMMIT_ENTRIES);
                q.pending.drain(..take).collect()
            };

            self.execute_and_publish_group(batch);

            // Hand off leadership to the next waiting entry, or mark idle.
            {
                let mut q = self.queue.lock().unwrap();
                if let Some(next) = q.pending.front() {
                    let (lock, cvar) = &*next.waiter;
                    let mut slot = lock.lock().unwrap();
                    slot.become_leader = true;
                    cvar.notify_one();
                } else {
                    q.committing = false;
                }
            }
            guard.armed = false;
        }

        let (lock, _) = &*waiter;
        let mut slot = lock.lock().unwrap();
        slot.result
            .take()
            .expect("leader always fulfills its own entry")
    }

    fn execute_and_publish_group(&self, batch: Vec<CommitEntry>) {
        let Some(ref writer_mutex) = self.writer_db else {
            return;
        };
        let prof = write_profiling_enabled();
        if prof {
            WRITE_PROFILE.group_commits.fetch_add(1, Ordering::Relaxed);
        }

        let t_mutex = prof.then(Instant::now);
        let mut db = writer_mutex.lock().unwrap();
        if prof {
            WRITE_PROFILE
                .sqlite_mutex_wait_ns
                .fetch_add(elapsed_ns(t_mutex), Ordering::Relaxed);
        }

        let t_begin = prof.then(Instant::now);
        let mut tx = match db.transaction_with_behavior(TransactionBehavior::Immediate) {
            Ok(tx) => tx,
            Err(err) => {
                if prof {
                    WRITE_PROFILE
                        .sqlite_begin_immediate_ns
                        .fetch_add(elapsed_ns(t_begin), Ordering::Relaxed);
                }
                let msg = err.to_string();
                fail_all_entries(&batch, &msg);
                return;
            }
        };
        if prof {
            WRITE_PROFILE
                .sqlite_begin_immediate_ns
                .fetch_add(elapsed_ns(t_begin), Ordering::Relaxed);
        }

        let t_insert = prof.then(Instant::now);
        let mut next_pos = match query_global_next_pos(&tx) {
            Ok(pos) => pos,
            Err(err) => {
                drop(tx);
                fail_all_entries(&batch, &err.to_string());
                return;
            }
        };
        let mut results: Vec<Option<Result<Vec<WriteOutcome>, Error>>> =
            (0..batch.len()).map(|_| None).collect();
        let mut committed_by_scope: Vec<(Arc<SharedScope>, Vec<CommittedItem>)> = Vec::new();
        let mut fatal_storage_err: Option<String> = None;
        let need_savepoint = batch.len() > 1;

        for (idx, entry) in batch.iter().enumerate() {
            let res = if entry.atomic_batch && entry.writes.len() > 1 {
                if need_savepoint {
                    apply_atomic_batch_in_tx(
                        &mut tx,
                        &entry.scope.scope,
                        &entry.writes,
                        &mut next_pos,
                    )
                } else {
                    apply_batch_direct_in_tx(
                        &tx,
                        &entry.scope.scope,
                        &entry.writes,
                        &mut next_pos,
                    )
                }
            } else {
                apply_single_write_in_tx(&tx, &entry.scope.scope, &entry.writes[0], &mut next_pos)
                    .map(|(outcome, committed)| {
                        let items = committed.into_iter().collect::<Vec<_>>();
                        (vec![outcome], items)
                    })
            };

            match res {
                Ok((outcomes, committed)) => {
                    results[idx] = Some(Ok(outcomes));
                    if !committed.is_empty() {
                        if let Some((_, existing)) = committed_by_scope
                            .iter_mut()
                            .find(|(s, _)| Arc::ptr_eq(s, &entry.scope))
                        {
                            existing.extend(committed);
                        } else {
                            committed_by_scope.push((Arc::clone(&entry.scope), committed));
                        }
                    }
                }
                Err(Error::Storage(err)) => {
                    fatal_storage_err = Some(err.to_string());
                    break;
                }
                Err(domain_err) => {
                    results[idx] = Some(Err(domain_err));
                }
            }
        }
        if prof {
            WRITE_PROFILE
                .journal_insert_ns
                .fetch_add(elapsed_ns(t_insert), Ordering::Relaxed);
        }

        if let Some(err_msg) = fatal_storage_err {
            drop(tx);
            fail_all_entries(&batch, &err_msg);
            return;
        }

        if !committed_by_scope.is_empty() {
            let t_commit = prof.then(Instant::now);
            if let Err(err) = tx.commit() {
                if prof {
                    WRITE_PROFILE
                        .journal_commit_ns
                        .fetch_add(elapsed_ns(t_commit), Ordering::Relaxed);
                }
                let msg = err.to_string();
                fail_all_entries(&batch, &msg);
                return;
            }
            if prof {
                WRITE_PROFILE
                    .journal_commit_ns
                    .fetch_add(elapsed_ns(t_commit), Ordering::Relaxed);
                let total_committed: u64 = committed_by_scope
                    .iter()
                    .map(|(_, items)| items.len() as u64)
                    .sum();
                WRITE_PROFILE
                    .memories_committed
                    .fetch_add(total_committed, Ordering::Relaxed);
            }
        } else {
            drop(tx);
        }

        // Publish committed items to each shared scope BEFORE waking callers so every
        // acknowledged write is immediately visible to all in-process readers.
        // If publication fails after the SQLite commit, invalidate that scope's sync state
        // and reconcile the journal tail; if reconciliation also fails, report a distinct
        // `PublicationPending` error carrying each caller's committed positions and IDs
        // without clobbering unrelated scopes or pre-commit domain rejections.
        let mut scope_pub_results: Vec<(Arc<SharedScope>, Result<(), String>)> =
            Vec::with_capacity(committed_by_scope.len());
        for (shared_scope, items) in &committed_by_scope {
            let res = shared_scope.publish_committed_with_recovery(&db, items);
            scope_pub_results.push((Arc::clone(shared_scope), res));
        }

        // For idempotent retries (entries that matched existing committed rows rather than
        // inserting new rows in this transaction), reconcile visibility before returning
        // success so retried writes are guaranteed visible. Brand-new `Inserted` writes whose
        // `publish_committed_with_recovery()` succeeded must NOT trigger retry reconciliation.
        let mut retry_scopes: Vec<(Arc<SharedScope>, i64)> = Vec::new();
        for (entry, res) in batch.iter().zip(results.iter()) {
            if let Some(Ok(outcomes)) = res {
                let max_retry_pos = outcomes
                    .iter()
                    .filter(|o| o.status != WriteCommitStatus::Inserted)
                    .map(|o| o.position)
                    .max()
                    .unwrap_or(0);
                if max_retry_pos > 0 {
                    if let Some((_, existing_max)) = retry_scopes
                        .iter_mut()
                        .find(|(s, _)| Arc::ptr_eq(s, &entry.scope))
                    {
                        *existing_max = (*existing_max).max(max_retry_pos);
                    } else {
                        retry_scopes.push((Arc::clone(&entry.scope), max_retry_pos));
                    }
                }
            }
        }
        for (shared_scope, required_through) in retry_scopes {
            let already_failed = scope_pub_results
                .iter()
                .any(|(s, r)| Arc::ptr_eq(s, &shared_scope) && r.is_err());
            if already_failed {
                continue;
            }
            if shared_scope.needs_retry_reconcile(required_through) {
                let rec_res = shared_scope.reconcile_for_retry(&db, required_through);
                if let Some((_, slot)) = scope_pub_results
                    .iter_mut()
                    .find(|(s, _)| Arc::ptr_eq(s, &shared_scope))
                {
                    *slot = rec_res;
                } else {
                    scope_pub_results.push((shared_scope, rec_res));
                }
            }
        }

        for (entry, res) in batch.into_iter().zip(results) {
            let outcome = match res.unwrap_or_else(|| Ok(Vec::new())) {
                Ok(outcomes) => {
                    let pub_err = scope_pub_results
                        .iter()
                        .find(|(s, _)| Arc::ptr_eq(s, &entry.scope))
                        .and_then(|(_, r)| r.as_ref().err())
                        .cloned();
                    match pub_err {
                        Some(detail) => {
                            Err(make_publication_pending_error(&entry.scope, &outcomes, detail))
                        }
                        None => Ok(outcomes),
                    }
                }
                Err(domain_err) => Err(domain_err),
            };
            let (lock, cvar) = &*entry.waiter;
            let mut slot = lock.lock().unwrap();
            slot.result = Some(outcome);
            slot.done = true;
            cvar.notify_one();
        }
    }
}

impl Drop for DbCoordinator {
    fn drop(&mut self) {
        if let DbKey::File(_) = self.key {
            if let Some(registry) = DB_REGISTRY.get() {
                if let Ok(mut map) = registry.lock() {
                    if map
                        .get(&self.key)
                        .is_some_and(|w| w.strong_count() == 0)
                    {
                        map.remove(&self.key);
                    }
                }
            }
        }
    }
}

fn fail_all_entries(batch: &[CommitEntry], msg: &str) {
    for entry in batch {
        let (lock, cvar) = &*entry.waiter;
        let mut slot = lock.lock().unwrap();
        slot.result = Some(Err(Error::Storage(rusqlite::Error::SqliteFailure(
            rusqlite::ffi::Error::new(rusqlite::ffi::SQLITE_IOERR),
            Some(msg.to_owned()),
        ))));
        slot.done = true;
        cvar.notify_one();
    }
}

pub(super) fn make_publication_pending_error(
    shared: &SharedScope,
    outcomes: &[WriteOutcome],
    detail: String,
) -> Error {
    let positions: Vec<i64> = outcomes.iter().map(|o| o.position).collect();
    let event_ids: Vec<String> = outcomes.iter().map(|o| o.event_id.clone()).collect();
    shared.record_pending_items(&positions, &event_ids);
    Error::PublicationPending(PublicationPendingError {
        scope: shared.scope.clone(),
        event_ids,
        positions,
        detail,
    })
}
