//! SQLite journal schema, row mapping, and transactional write commit primitives.

use super::coordinator::make_publication_pending_error;
use super::scope::SharedScope;
use crate::core::atom::{ATOM_VERSION, Atom, MemoryKind, Meta, Outcome, ProofLevel};
use crate::core::compiler::resolve_effective_origin;
use crate::retrieval::constraints::{hash_claim_identity, parse_constraint_json};
use crate::retrieval::index::{Bm25DocTokens, extract_bm25_doc_tokens};
use crate::retrieval::semantic::SemanticBands;
use crate::retrieval::terms::init_term_tables;
use crate::write::feedback::init_feedback_tables;
use crate::{Error, Event};
use rusqlite::{Connection, OptionalExtension, Transaction, TransactionBehavior, params};
use std::cell::Cell;
use std::collections::HashSet;
use std::path::Path;
use std::time::{Duration, Instant};

pub(crate) struct PreparedWrite {
    pub(crate) event_id: String,
    pub(crate) text: String,
    pub(crate) payload: Vec<u8>,
    pub(crate) topic: String,
    pub(crate) subject: String,
    pub(crate) situation: String,
    pub(crate) action: String,
    pub(crate) result: String,
    pub(crate) meta: Meta,
    pub(crate) atom_template: Atom,
    pub(crate) author: String,
    pub(crate) origin_id: String,
    pub(crate) lineage_id: Option<String>,
    pub(crate) episode_id: String,
    pub(crate) capture_reason: String,
    pub(crate) dedup_in_episode: bool,
    pub(crate) valid_from: Option<i64>,
    pub(crate) valid_until: Option<i64>,
    pub(crate) constraint_json: String,
    pub(crate) operations: [Option<&'static str>; 2],
    pub(crate) unique_supersedes: Vec<String>,
    pub(crate) sem_entry: Option<(SemanticBands, u8)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WriteCommitStatus {
    Inserted,
    DuplicateEventId,
    DuplicateInEpisode,
}

#[derive(Debug, Clone)]
pub(crate) struct WriteOutcome {
    pub(crate) position: i64,
    pub(crate) event_id: String,
    pub(crate) status: WriteCommitStatus,
}

pub(crate) struct CommittedItem {
    pub(crate) position: i64,
    pub(crate) atom: Atom,
    pub(crate) valid_from: Option<i64>,
    pub(crate) valid_until: Option<i64>,
    pub(crate) constraint_hash: u64,
    pub(crate) operations: [Option<&'static str>; 2],
    pub(crate) bm25_tokens: Bm25DocTokens,
    pub(crate) sem_entry: Option<(SemanticBands, u8)>,
    pub(crate) retire_pairs: Vec<(u64, u64)>,
}


pub(crate) fn is_memory_db(path: &Path) -> bool {
    path.to_str().is_some_and(|s| {
        s == ":memory:" || s.starts_with("file::memory:") || s.contains("mode=memory")
    })
}

pub(crate) fn unpack_meta(raw: i64) -> Meta {
    Meta::unpack(raw as u16).unwrap_or(Meta {
        version: ATOM_VERSION,
        kind: MemoryKind::Observation,
        outcome: Outcome::Unknown,
        proof: ProofLevel::DirectObservation,
        flags: 0,
    })
}

pub(crate) fn normalize_stored_origin(
    author: &str,
    stored_origin: String,
    stored_lineage: String,
) -> (String, Option<String>) {
    let origin_id = if stored_origin.is_empty() {
        author.to_owned()
    } else {
        stored_origin
    };
    let lineage_id = if stored_lineage.is_empty() {
        None
    } else {
        Some(stored_lineage)
    };
    (origin_id, lineage_id)
}

pub(crate) fn read_event_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<Event> {
    let author: String = row.get("author")?;
    let stored_origin: String = row.get("origin_id")?;
    let stored_lineage: String = row.get("lineage_id")?;
    let stored_episode: String = row.get("episode_id")?;
    let stored_capture_reason: String = row.get("capture_reason")?;
    let constraint_json: String = row.get("constraint_json")?;
    let (origin_id, lineage_id) = normalize_stored_origin(&author, stored_origin, stored_lineage);
    let episode_id = (!stored_episode.is_empty()).then_some(stored_episode);
    let capture_reason = (!stored_capture_reason.is_empty()).then_some(stored_capture_reason);
    let constraint = parse_constraint_json(&constraint_json).filter(|c| !c.is_empty());
    Ok(Event {
        position: row.get("position")?,
        event_id: row.get("event_id")?,
        topic: row.get("topic")?,
        subject: row.get("subject")?,
        author,
        origin_id,
        lineage_id,
        episode_id,
        capture_reason,
        valid_from: row.get("valid_from")?,
        valid_until: row.get("valid_until")?,
        text: row.get("text")?,
        payload: row.get("payload")?,
        supersedes: Vec::new(),
        constraint,
    })
}

pub(crate) fn load_supersedes(
    db: &Connection,
    scope: &str,
    by_position: i64,
) -> rusqlite::Result<Vec<String>> {
    let mut stmt = db.prepare_cached(
        "SELECT target_event_id FROM event_supersedes
         WHERE scope = ?1 AND by_position = ?2
         ORDER BY target_event_id ASC",
    )?;
    let rows = stmt.query_map(params![scope, by_position], |row| row.get(0))?;
    rows.collect()
}

pub(crate) fn situation_source(situation: String, text: &str) -> String {
    if !situation.is_empty() {
        situation
    } else {
        text.trim().to_owned()
    }
}


fn existing_event_columns(conn: &Connection) -> rusqlite::Result<HashSet<String>> {
    let mut stmt = conn.prepare("PRAGMA table_info(events)")?;
    let rows = stmt.query_map([], |row| row.get::<_, String>(1))?;
    rows.collect()
}

pub(super) fn ensure_wal_mode(db: &Connection) -> rusqlite::Result<()> {
    let mode: String = db.query_row("PRAGMA journal_mode", [], |row| row.get(0))?;
    if mode.eq_ignore_ascii_case("wal") {
        return Ok(());
    }
    for attempt in 0..20u64 {
        match db.query_row("PRAGMA journal_mode = WAL", [], |row| row.get::<_, String>(0)) {
            Ok(_) => return Ok(()),
            Err(rusqlite::Error::SqliteFailure(err, _))
                if matches!(
                    err.code,
                    rusqlite::ErrorCode::DatabaseBusy | rusqlite::ErrorCode::DatabaseLocked
                ) && attempt + 1 < 20 =>
            {
                std::thread::sleep(Duration::from_millis(10 + attempt * 5));
            }
            Err(err) => return Err(err),
        }
    }
    Ok(())
}

fn migrate_events_schema(db: &mut Connection) -> rusqlite::Result<()> {
    let existing = existing_event_columns(db)?;
    if existing.contains("origin_id")
        && existing.contains("lineage_id")
        && existing.contains("episode_id")
        && existing.contains("capture_reason")
        && existing.contains("valid_from")
        && existing.contains("valid_until")
        && existing.contains("constraint_json")
    {
        return Ok(());
    }

    let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
    let cols = existing_event_columns(&tx)?;
    if !cols.contains("origin_id") {
        tx.execute(
            "ALTER TABLE events ADD COLUMN origin_id TEXT NOT NULL DEFAULT ''",
            [],
        )?;
    }
    if !cols.contains("lineage_id") {
        tx.execute(
            "ALTER TABLE events ADD COLUMN lineage_id TEXT NOT NULL DEFAULT ''",
            [],
        )?;
    }
    if !cols.contains("episode_id") {
        tx.execute(
            "ALTER TABLE events ADD COLUMN episode_id TEXT NOT NULL DEFAULT ''",
            [],
        )?;
    }
    if !cols.contains("capture_reason") {
        tx.execute(
            "ALTER TABLE events ADD COLUMN capture_reason TEXT NOT NULL DEFAULT ''",
            [],
        )?;
    }
    if !cols.contains("valid_from") {
        tx.execute("ALTER TABLE events ADD COLUMN valid_from INTEGER", [])?;
    }
    if !cols.contains("valid_until") {
        tx.execute("ALTER TABLE events ADD COLUMN valid_until INTEGER", [])?;
    }
    if !cols.contains("constraint_json") {
        tx.execute(
            "ALTER TABLE events ADD COLUMN constraint_json TEXT NOT NULL DEFAULT ''",
            [],
        )?;
    }
    tx.commit()
}

fn migrate_scope_index_state_schema(db: &mut Connection) -> rusqlite::Result<()> {
    let mut stmt = db.prepare("PRAGMA table_info(scope_index_state)")?;
    let cols: HashSet<String> = stmt
        .query_map([], |row| row.get::<_, String>(1))?
        .collect::<rusqlite::Result<_>>()?;
    drop(stmt);
    if cols.contains("terms_version") {
        return Ok(());
    }
    let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
    tx.execute(
        "ALTER TABLE scope_index_state ADD COLUMN terms_version INTEGER NOT NULL DEFAULT 0",
        [],
    )?;
    tx.commit()
}

/// Install a yield-first SQLite busy handler with a 5-second total budget.
/// On Windows, SQLite's default `busy_timeout` calls `Sleep(1..15)` which rounds up to
/// the 15.6 ms system timer tick even when a competing WAL commit finishes in ~0.3 ms.
/// Yielding briefly for the first 2 ms catches short lock handoffs without burning CPU
/// on sustained contention.
pub(crate) fn install_busy_handler(db: &mut Connection) -> rusqlite::Result<()> {
    let start = Cell::new(Instant::now());
    db.busy_handler(Some(move |attempts: i32| {
        if attempts == 0 {
            start.set(Instant::now());
        }
        let elapsed = start.get().elapsed();
        if elapsed >= Duration::from_millis(5000) {
            return false;
        }
        if elapsed < Duration::from_millis(2) {
            if attempts < 8 {
                for _ in 0..32 {
                    std::hint::spin_loop();
                }
            }
            std::thread::yield_now();
        } else {
            std::thread::sleep(Duration::from_millis(1));
        }
        true
    }))
}

pub(crate) fn init_db_schema(db: &mut Connection) -> rusqlite::Result<()> {
    install_busy_handler(db)?;
    ensure_wal_mode(db)?;
    db.execute_batch(
        "PRAGMA synchronous = FULL;
         CREATE TABLE IF NOT EXISTS events (
            position        INTEGER PRIMARY KEY,
            scope           TEXT NOT NULL,
            event_id        TEXT NOT NULL,
            topic           TEXT NOT NULL DEFAULT '',
            subject         TEXT NOT NULL DEFAULT '',
            situation       TEXT NOT NULL DEFAULT '',
            action          TEXT NOT NULL DEFAULT '',
            result          TEXT NOT NULL DEFAULT '',
            meta            INTEGER NOT NULL DEFAULT 0,
            author          TEXT NOT NULL,
            origin_id       TEXT NOT NULL DEFAULT '',
            lineage_id      TEXT NOT NULL DEFAULT '',
            episode_id      TEXT NOT NULL DEFAULT '',
            capture_reason  TEXT NOT NULL DEFAULT '',
            valid_from      INTEGER,
            valid_until     INTEGER,
            constraint_json TEXT NOT NULL DEFAULT '',
            text            TEXT NOT NULL DEFAULT '',
            payload         BLOB NOT NULL,
            atom            BLOB,
            UNIQUE(scope, event_id)
         ) STRICT;
         CREATE TABLE IF NOT EXISTS event_supersedes (
            scope           TEXT NOT NULL,
            target_event_id TEXT NOT NULL,
            by_event_id     TEXT NOT NULL,
            by_position     INTEGER NOT NULL,
            PRIMARY KEY (scope, target_event_id)
         ) STRICT;
         CREATE TABLE IF NOT EXISTS scope_index_state (
            scope          TEXT PRIMARY KEY,
            atoms_dirty    INTEGER NOT NULL DEFAULT 0,
            semantic_dirty INTEGER NOT NULL DEFAULT 0,
            terms_version  INTEGER NOT NULL DEFAULT 0
         ) STRICT;
         CREATE INDEX IF NOT EXISTS scope_position  ON events(scope, position);
         CREATE INDEX IF NOT EXISTS subject_history ON events(scope, subject, position);
         CREATE INDEX IF NOT EXISTS supersedes_by   ON event_supersedes(scope, by_position);",
    )?;
    migrate_events_schema(db)?;
    migrate_scope_index_state_schema(db)?;
    init_term_tables(db)?;
    init_feedback_tables(db)?;
    db.execute_batch(
        "CREATE INDEX IF NOT EXISTS scope_validity
             ON events(scope, position)
             WHERE valid_from IS NOT NULL OR valid_until IS NOT NULL;
         CREATE INDEX IF NOT EXISTS scope_episode_dedup
             ON events(scope, episode_id, topic, subject)
             WHERE episode_id != '';",
    )?;
    Ok(())
}

pub(crate) fn commit_direct_on_connection(
    db: &mut Connection,
    shared: &SharedScope,
    writes: &[PreparedWrite],
    atomic_batch: bool,
) -> Result<Vec<WriteOutcome>, Error> {
    if writes.is_empty() {
        return Ok(Vec::new());
    }
    let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
    let mut next_pos = query_global_next_pos(&tx)?;
    let (outcomes, committed) = if atomic_batch && writes.len() > 1 {
        apply_batch_direct_in_tx(&tx, &shared.scope, writes, &mut next_pos)?
    } else {
        let (outcome, item) = apply_single_write_in_tx(&tx, &shared.scope, &writes[0], &mut next_pos)?;
        (vec![outcome], item.into_iter().collect())
    };
    if !committed.is_empty() {
        tx.commit()?;
        if let Err(detail) = shared.publish_committed_with_recovery(db, &committed) {
            return Err(make_publication_pending_error(shared, &outcomes, detail));
        }
    } else {
        drop(tx);
        let max_retry_pos = outcomes
            .iter()
            .filter(|o| o.status != WriteCommitStatus::Inserted)
            .map(|o| o.position)
            .max()
            .unwrap_or(0);
        if max_retry_pos > 0 && shared.needs_retry_reconcile(max_retry_pos) {
            if let Err(detail) = shared.reconcile_for_retry(db, max_retry_pos) {
                return Err(make_publication_pending_error(shared, &outcomes, detail));
            }
        }
    }
    Ok(outcomes)
}

pub(crate) fn query_global_next_pos(conn: &Connection) -> Result<i64, Error> {
    let max_pos: i64 = conn
        .prepare_cached("SELECT COALESCE(MAX(position), 0) FROM events")?
        .query_row([], |row| row.get(0))?;
    Ok(max_pos + 1)
}

pub(crate) fn apply_batch_direct_in_tx(
    conn: &Connection,
    scope: &str,
    writes: &[PreparedWrite],
    next_pos: &mut i64,
) -> Result<(Vec<WriteOutcome>, Vec<CommittedItem>), Error> {
    let mut outcomes = Vec::with_capacity(writes.len());
    let mut committed = Vec::with_capacity(writes.len());

    for write in writes {
        let (outcome, item) = apply_single_write_in_tx(conn, scope, write, next_pos)?;
        outcomes.push(outcome);
        if let Some(c) = item {
            committed.push(c);
        }
    }

    Ok((outcomes, committed))
}

pub(crate) fn apply_atomic_batch_in_tx(
    tx: &mut Transaction<'_>,
    scope: &str,
    writes: &[PreparedWrite],
    next_pos: &mut i64,
) -> Result<(Vec<WriteOutcome>, Vec<CommittedItem>), Error> {
    let sp = tx.savepoint()?;
    let mut local_next_pos = *next_pos;
    let mut outcomes = Vec::with_capacity(writes.len());
    let mut committed = Vec::with_capacity(writes.len());

    for write in writes {
        let (outcome, item) = apply_single_write_in_tx(&sp, scope, write, &mut local_next_pos)?;
        outcomes.push(outcome);
        if let Some(c) = item {
            committed.push(c);
        }
    }

    sp.commit()?;
    *next_pos = local_next_pos;
    Ok((outcomes, committed))
}

pub(crate) fn check_existing_event_id(
    conn: &Connection,
    scope: &str,
    w: &PreparedWrite,
) -> Result<Option<(i64, String)>, Error> {
    let existing: Option<(Event, String, String, String, i64, String)> = conn
        .prepare_cached(
            "SELECT position, event_id, topic, subject, situation, action, result,
                    meta, author, origin_id, lineage_id, episode_id, capture_reason,
                    valid_from, valid_until, constraint_json, text, payload
             FROM events
             WHERE scope = ?1 AND event_id = ?2",
        )?
        .query_row(params![scope, w.event_id], |row| {
            let event = read_event_row(row)?;
            let situation: String = row.get("situation")?;
            let action: String = row.get("action")?;
            let result: String = row.get("result")?;
            let meta_raw: i64 = row.get("meta")?;
            let constraint_json: String = row.get("constraint_json")?;
            Ok((event, situation, action, result, meta_raw, constraint_json))
        })
        .optional()?;

    if let Some((old, old_situation, old_action, old_result, old_meta, old_constraint_json)) =
        existing
    {
        let mut old_supersedes = load_supersedes(conn, scope, old.position)?;
        old_supersedes.sort();
        if old.topic == w.topic
            && old.subject == w.subject
            && old_situation == w.situation
            && old_action == w.action
            && old_result == w.result
            && old_meta == i64::from(w.meta.pack())
            && old.author == w.author
            && old.origin_id == w.origin_id
            && old.lineage_id == w.lineage_id
            && old.episode_id.as_deref().unwrap_or("") == w.episode_id
            && old.capture_reason.as_deref().unwrap_or("") == w.capture_reason
            && old.valid_from == w.valid_from
            && old.valid_until == w.valid_until
            && old_constraint_json == w.constraint_json
            && old.text == w.text
            && old.payload == w.payload
            && old_supersedes == w.unique_supersedes
        {
            return Ok(Some((old.position, old.event_id)));
        }
        return Err(Error::ReusedId);
    }

    Ok(None)
}

/// Find an active (non-retired) exact duplicate within the same `(scope, effective_origin, episode_id)`.
/// Compares structured content, raw evidence (`text` and `payload`), classification/outcome/proof/flags (`meta`),
/// constraints (`constraint_json`), and validity (`valid_from`, `valid_until`).
/// Never uses approximate SimHash or semantic similarity.
pub(crate) fn find_exact_episode_duplicate(
    conn: &Connection,
    scope: &str,
    w: &PreparedWrite,
) -> Result<Option<(i64, String)>, Error> {
    if w.episode_id.is_empty() {
        return Ok(None);
    }

    let w_effective_origin = resolve_effective_origin(
        &w.author,
        &w.origin_id,
        w.lineage_id.as_deref().unwrap_or(""),
    );
    let w_meta_packed = i64::from(w.meta.pack());

    let mut stmt = conn.prepare_cached(
        "SELECT e.position, e.event_id, e.topic, e.subject, e.situation, e.action, e.result,
                e.meta, e.author, e.origin_id, e.lineage_id, e.episode_id, e.capture_reason,
                e.valid_from, e.valid_until, e.constraint_json, e.text, e.payload
         FROM events e
         WHERE e.scope = ?1
           AND e.episode_id = ?2
           AND e.topic = ?3
           AND e.subject = ?4
           AND e.meta = ?5
           AND NOT EXISTS (
               SELECT 1
               FROM event_supersedes s
               WHERE s.scope = e.scope
                 AND s.target_event_id = e.event_id
           )
         ORDER BY e.position DESC",
    )?;

    let mut rows = stmt.query(params![
        scope,
        w.episode_id,
        w.topic,
        w.subject,
        w_meta_packed
    ])?;

    while let Some(row) = rows.next()? {
        let old = read_event_row(row)?;
        let old_effective_origin = resolve_effective_origin(
            &old.author,
            &old.origin_id,
            old.lineage_id.as_deref().unwrap_or(""),
        );
        if old_effective_origin != w_effective_origin {
            continue;
        }
        let old_situation: String = row.get("situation")?;
        let old_action: String = row.get("action")?;
        let old_result: String = row.get("result")?;
        let old_meta: i64 = row.get("meta")?;
        let old_constraint_json: String = row.get("constraint_json")?;

        if old.topic == w.topic
            && old.subject == w.subject
            && old_situation == w.situation
            && old_action == w.action
            && old_result == w.result
            && old_meta == w_meta_packed
            && old.valid_from == w.valid_from
            && old.valid_until == w.valid_until
            && old_constraint_json == w.constraint_json
            && old.text == w.text
            && old.payload == w.payload
        {
            return Ok(Some((old.position, old.event_id)));
        }
    }

    Ok(None)
}

pub(crate) fn apply_single_write_in_tx(
    conn: &Connection,
    scope: &str,
    w: &PreparedWrite,
    next_pos: &mut i64,
) -> Result<(WriteOutcome, Option<CommittedItem>), Error> {
    let needs_episode_dedup =
        w.dedup_in_episode && !w.episode_id.is_empty() && w.unique_supersedes.is_empty();
    let has_supersedes = !w.unique_supersedes.is_empty();

    // Fast path for ordinary writes & batches (no supersedes, no episode dedup):
    // pre-stamp the exact `position` and 48-byte `atom` and execute a SINGLE `INSERT OR IGNORE`
    // instead of SELECT + INSERT + UPDATE. Only hit `check_existing_event_id` on a UNIQUE clash.
    if !has_supersedes && !needs_episode_dedup {
        let position = *next_pos;
        let atom = w.atom_template.with_journal_id(position as u64);
        let meta_packed = i64::from(w.meta.pack());
        let lineage_str = w.lineage_id.as_deref().unwrap_or("");
        let inserted = conn
            .prepare_cached(
                "INSERT OR IGNORE INTO events(
                    position, scope, event_id, topic, subject, situation, action, result,
                    meta, author, origin_id, lineage_id, episode_id, capture_reason,
                    valid_from, valid_until, constraint_json, text, payload, atom
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18, ?19, ?20)",
            )?
            .execute(params![
                position,
                scope,
                w.event_id,
                w.topic,
                w.subject,
                w.situation,
                w.action,
                w.result,
                meta_packed,
                w.author,
                w.origin_id,
                lineage_str,
                w.episode_id,
                w.capture_reason,
                w.valid_from,
                w.valid_until,
                w.constraint_json,
                w.text,
                w.payload,
                atom.as_bytes().as_slice(),
            ])?;
        if inserted == 0 {
            if let Some((pos, event_id)) = check_existing_event_id(conn, scope, w)? {
                return Ok((
                    WriteOutcome {
                        position: pos,
                        event_id,
                        status: WriteCommitStatus::DuplicateEventId,
                    },
                    None,
                ));
            }
            return Err(Error::ReusedId);
        }
        *next_pos = position + 1;
        return Ok((
            WriteOutcome {
                position,
                event_id: w.event_id.clone(),
                status: WriteCommitStatus::Inserted,
            },
            Some(CommittedItem {
                position,
                atom,
                valid_from: w.valid_from,
                valid_until: w.valid_until,
                constraint_hash: hash_claim_identity(&w.constraint_json, &w.result, &w.text),
                operations: w.operations,
                bm25_tokens: extract_bm25_doc_tokens(
                    &w.topic,
                    &w.subject,
                    &w.situation,
                    &w.action,
                    &w.result,
                    &w.text,
                ),
                sem_entry: w.sem_entry,
                retire_pairs: Vec::new(),
            }),
        ));
    }

    if let Some((pos, event_id)) = check_existing_event_id(conn, scope, w)? {
        return Ok((
            WriteOutcome {
                position: pos,
                event_id,
                status: WriteCommitStatus::DuplicateEventId,
            },
            None,
        ));
    }

    if needs_episode_dedup {
        if let Some((pos, event_id)) = find_exact_episode_duplicate(conn, scope, w)? {
            return Ok((
                WriteOutcome {
                    position: pos,
                    event_id,
                    status: WriteCommitStatus::DuplicateInEpisode,
                },
                None,
            ));
        }
    }

    let mut target_positions: Vec<i64> = Vec::with_capacity(w.unique_supersedes.len());
    for target in &w.unique_supersedes {
        let target_pos: Option<i64> = conn
            .prepare_cached("SELECT position FROM events WHERE scope = ?1 AND event_id = ?2")?
            .query_row(params![scope, target], |row| row.get(0))
            .optional()?;
        let Some(target_pos) = target_pos else {
            return Err(Error::UnknownTarget {
                target: target.clone(),
            });
        };

        let existing_by: Option<String> = conn
            .prepare_cached(
                "SELECT by_event_id FROM event_supersedes
                 WHERE scope = ?1 AND target_event_id = ?2",
            )?
            .query_row(params![scope, target], |row| row.get(0))
            .optional()?;
        if let Some(by) = existing_by {
            return Err(Error::AlreadySuperseded {
                target: target.clone(),
                by,
            });
        }
        target_positions.push(target_pos);
    }

    let position = *next_pos;
    let atom = w.atom_template.with_journal_id(position as u64);
    let meta_packed = i64::from(w.meta.pack());
    let lineage_str = w.lineage_id.as_deref().unwrap_or("");
    conn.prepare_cached(
        "INSERT INTO events(
            position, scope, event_id, topic, subject, situation, action, result,
            meta, author, origin_id, lineage_id, episode_id, capture_reason,
            valid_from, valid_until, constraint_json, text, payload, atom
         ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18, ?19, ?20)",
    )?
    .execute(params![
        position,
        scope,
        w.event_id,
        w.topic,
        w.subject,
        w.situation,
        w.action,
        w.result,
        meta_packed,
        w.author,
        w.origin_id,
        lineage_str,
        w.episode_id,
        w.capture_reason,
        w.valid_from,
        w.valid_until,
        w.constraint_json,
        w.text,
        w.payload,
        atom.as_bytes().as_slice(),
    ])?;
    *next_pos = position + 1;

    if !w.unique_supersedes.is_empty() {
        let mut sup_stmt = conn.prepare_cached(
            "INSERT INTO event_supersedes(scope, target_event_id, by_event_id, by_position)
             VALUES (?1, ?2, ?3, ?4)",
        )?;
        for target in &w.unique_supersedes {
            sup_stmt.execute(params![scope, target, w.event_id, position])?;
        }
    }

    let retire_pairs: Vec<(u64, u64)> = target_positions
        .into_iter()
        .map(|target_pos| (target_pos as u64, position as u64))
        .collect();

    Ok((
        WriteOutcome {
            position,
            event_id: w.event_id.clone(),
            status: WriteCommitStatus::Inserted,
        },
        Some(CommittedItem {
            position,
            atom,
            valid_from: w.valid_from,
            valid_until: w.valid_until,
            constraint_hash: hash_claim_identity(&w.constraint_json, &w.result, &w.text),
            operations: w.operations,
            bm25_tokens: extract_bm25_doc_tokens(
                &w.topic,
                &w.subject,
                &w.situation,
                &w.action,
                &w.result,
                &w.text,
            ),
            sem_entry: w.sem_entry,
            retire_pairs,
        }),
    ))
}
