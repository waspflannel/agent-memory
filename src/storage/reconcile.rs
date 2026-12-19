//! Sidecar reconciliation, incremental journal-tail repair, and full scope index rebuilds.

use super::diagnostics::{WRITE_PROFILE, write_profiling_enabled};
use super::journal::{situation_source, unpack_meta};
use super::scope::ScopeState;
use crate::core::atom::{Atom, hash_key_32};
use crate::core::compiler::{compile_atom_from_stored, resolve_effective_origin};
use crate::retrieval::constraints::{hash_claim_identity, resolve_indexed_operations};
use crate::retrieval::index::{Bm25DocTokens, ScopeIndex, SidecarAppendOutcome, extract_bm25_doc_tokens};
use crate::retrieval::semantic::{SemanticBands, SemanticEncoder, SemanticIndex};
use crate::Error;
use rusqlite::{Connection, OptionalExtension, params};
use std::fs::{self, File, OpenOptions};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::Ordering;

/// Incremental open-time repair thresholds before falling back to a full scope rebuild.
const INCREMENTAL_REPAIR_MAX_EVENTS: usize = 4096;
const INCREMENTAL_REPAIR_MAX_FRACTION_DENOM: usize = 4;
const INCREMENTAL_REPAIR_SMALL_FLOOR: usize = 64;
pub(super) const OPEN_DELTA_APPEND_MAX: usize = 256;


#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct JournalScopeStats {
    pub(crate) event_count: usize,
    pub(crate) min_pos: i64,
    pub(crate) max_pos: i64,
    pub(crate) supersede_count: usize,
    pub(crate) max_supersede_by_pos: i64,
}

pub(crate) struct StoredEventForIndex {
    pub(crate) position: i64,
    pub(crate) atom: Atom,
    pub(crate) valid_from: Option<i64>,
    pub(crate) valid_until: Option<i64>,
    pub(crate) constraint_hash: u64,
    pub(crate) operations: [Option<&'static str>; 2],
    pub(crate) bm25_tokens: Bm25DocTokens,
    pub(crate) situation_src: String,
    pub(crate) action: String,
}


pub(super) struct TailAtomFrame {
    pub(super) position: i64,
    pub(super) atom: Option<Atom>,
    pub(super) retires: Vec<(u64, u64)>,
}


fn should_repair_incrementally(missing: usize, total: usize) -> bool {
    if missing == 0 {
        return true;
    }
    if total == 0 || missing >= total {
        return false;
    }
    if missing <= INCREMENTAL_REPAIR_SMALL_FLOOR {
        return true;
    }
    missing <= INCREMENTAL_REPAIR_MAX_EVENTS
        && missing.saturating_mul(INCREMENTAL_REPAIR_MAX_FRACTION_DENOM) <= total
}


pub(super) fn open_sidecar_lock_file(path: &Path) -> Option<File> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
    OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)
        .ok()
}

pub(super) fn query_scope_max_pos(db: &Connection, scope: &str) -> Result<i64, Error> {
    let max_pos: i64 = db
        .prepare_cached("SELECT COALESCE(MAX(position), 0) FROM events WHERE scope = ?1")?
        .query_row(params![scope], |row| row.get(0))?;
    Ok(max_pos)
}

pub(super) fn read_dirty_flags(db: &Connection, scope: &str) -> Result<(bool, bool), Error> {
    let row: Option<(i64, i64)> = db
        .prepare_cached(
            "SELECT atoms_dirty, semantic_dirty FROM scope_index_state WHERE scope = ?1",
        )?
        .query_row(params![scope], |row| Ok((row.get(0)?, row.get(1)?)))
        .optional()?;
    Ok(match row {
        Some((atoms, sem)) => (atoms != 0, sem != 0),
        None => (false, false),
    })
}

pub(super) fn persist_dirty_flags(
    db: &Connection,
    scope: &str,
    atoms_dirty: bool,
    semantic_dirty: bool,
) -> Result<(), Error> {
    db.execute(
        "INSERT INTO scope_index_state(scope, atoms_dirty, semantic_dirty)
         VALUES (?1, ?2, ?3)
         ON CONFLICT(scope) DO UPDATE SET
             atoms_dirty = excluded.atoms_dirty,
             semantic_dirty = excluded.semantic_dirty",
        params![scope, i64::from(atoms_dirty), i64::from(semantic_dirty)],
    )?;
    Ok(())
}

pub(super) fn read_journal_scope_stats(db: &Connection, scope: &str) -> Result<JournalScopeStats, Error> {
    let event_count: i64 = db
        .prepare_cached("SELECT COUNT(*) FROM events WHERE scope = ?1")?
        .query_row(params![scope], |row| row.get(0))?;
    if event_count <= 0 {
        return Ok(JournalScopeStats {
            event_count: 0,
            min_pos: 0,
            max_pos: 0,
            supersede_count: 0,
            max_supersede_by_pos: 0,
        });
    }

    let min_pos: i64 = db
        .prepare_cached("SELECT COALESCE(MIN(position), 0) FROM events WHERE scope = ?1")?
        .query_row(params![scope], |row| row.get(0))?;
    let max_pos: i64 = db
        .prepare_cached("SELECT COALESCE(MAX(position), 0) FROM events WHERE scope = ?1")?
        .query_row(params![scope], |row| row.get(0))?;
    let supersede_count: i64 = db
        .prepare_cached("SELECT COUNT(*) FROM event_supersedes WHERE scope = ?1")?
        .query_row(params![scope], |row| row.get(0))?;
    let max_supersede_by_pos: i64 = if supersede_count > 0 {
        db.prepare_cached(
            "SELECT COALESCE(MAX(by_position), 0) FROM event_supersedes WHERE scope = ?1",
        )?
        .query_row(params![scope], |row| row.get(0))?
    } else {
        0
    };

    Ok(JournalScopeStats {
        event_count: event_count as usize,
        min_pos,
        max_pos,
        supersede_count: supersede_count.max(0) as usize,
        max_supersede_by_pos,
    })
}

fn count_events_in_range(
    db: &Connection,
    scope: &str,
    after: i64,
    max_pos: i64,
) -> Result<usize, Error> {
    let count: i64 = db
        .prepare_cached(
            "SELECT COUNT(*) FROM events WHERE scope = ?1 AND position > ?2 AND position <= ?3",
        )?
        .query_row(params![scope, after, max_pos], |row| row.get(0))?;
    Ok(count.max(0) as usize)
}

fn count_supersedes_in_range(
    db: &Connection,
    scope: &str,
    after: i64,
    max_pos: i64,
) -> Result<usize, Error> {
    let count: i64 = db
        .prepare_cached(
            "SELECT COUNT(*) FROM event_supersedes
             WHERE scope = ?1 AND by_position > ?2 AND by_position <= ?3",
        )?
        .query_row(params![scope, after, max_pos], |row| row.get(0))?;
    Ok(count.max(0) as usize)
}

fn read_stored_event_for_index(row: &rusqlite::Row<'_>) -> rusqlite::Result<StoredEventForIndex> {
    let position: i64 = row.get(0)?;
    let author: String = row.get(1)?;
    let origin_id: String = row.get(2)?;
    let lineage_id: String = row.get(3)?;
    let valid_from: Option<i64> = row.get(4)?;
    let valid_until: Option<i64> = row.get(5)?;
    let constraint_json: String = row.get(6)?;
    let text: String = row.get(7)?;
    let topic: String = row.get(8)?;
    let subject: String = row.get(9)?;
    let situation: String = row.get(10)?;
    let action: String = row.get(11)?;
    let result: String = row.get(12)?;
    let meta_raw: i64 = row.get(13)?;
    let atom_blob: Option<Vec<u8>> = row.get(14)?;

    let atom = atom_blob
        .as_deref()
        .and_then(Atom::from_bytes)
        .filter(|a| a.journal_id() == position as u64)
        .unwrap_or_else(|| {
            let effective_origin = resolve_effective_origin(&author, &origin_id, &lineage_id);
            compile_atom_from_stored(
                effective_origin,
                &text,
                &topic,
                &subject,
                &situation,
                &action,
                &result,
                unpack_meta(meta_raw),
                position as u64,
            )
        });
    let constraint_hash = hash_claim_identity(&constraint_json, &result, &text);
    let operations = resolve_indexed_operations(&constraint_json, &situation, &action, &text);
    let bm25_tokens = extract_bm25_doc_tokens(&topic, &subject, &situation, &action, &result, &text);
    let situation_src = situation_source(situation, &text);
    Ok(StoredEventForIndex {
        position,
        atom,
        valid_from,
        valid_until,
        constraint_hash,
        operations,
        bm25_tokens,
        situation_src,
        action,
    })
}

pub(super) fn load_events_for_index_in_range(
    db: &Connection,
    scope: &str,
    after: i64,
    max_pos: i64,
) -> Result<Vec<StoredEventForIndex>, Error> {
    let mut stmt = db.prepare_cached(
        "SELECT position, author, origin_id, lineage_id, valid_from, valid_until,
                constraint_json, text, topic, subject, situation, action, result, meta, atom
         FROM events
         WHERE scope = ?1 AND position > ?2 AND position <= ?3
         ORDER BY position ASC",
    )?;
    let rows = stmt.query_map(params![scope, after, max_pos], read_stored_event_for_index)?;
    Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
}

fn load_events_for_index_by_positions(
    db: &Connection,
    scope: &str,
    positions: &[i64],
) -> Result<Vec<StoredEventForIndex>, Error> {
    let mut stmt = db.prepare_cached(
        "SELECT position, author, origin_id, lineage_id, valid_from, valid_until,
                constraint_json, text, topic, subject, situation, action, result, meta, atom
         FROM events
         WHERE scope = ?1 AND position = ?2",
    )?;
    let mut out = Vec::with_capacity(positions.len());
    for &pos in positions {
        if let Some(item) = stmt
            .query_row(params![scope, pos], read_stored_event_for_index)
            .optional()?
        {
            out.push(item);
        }
    }
    Ok(out)
}

pub(super) fn load_supersedes_in_range(
    db: &Connection,
    scope: &str,
    after: i64,
    max_pos: i64,
) -> Result<Vec<(i64, i64)>, Error> {
    let mut stmt = db.prepare_cached(
        "SELECT t.position, s.by_position
         FROM event_supersedes s
         JOIN events t ON t.scope = s.scope AND t.event_id = s.target_event_id
         WHERE s.scope = ?1 AND s.by_position > ?2 AND s.by_position <= ?3
         ORDER BY s.by_position ASC, t.position ASC",
    )?;
    let rows = stmt.query_map(params![scope, after, max_pos], |row| {
        Ok((row.get(0)?, row.get(1)?))
    })?;
    Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
}

pub(super) fn load_semantic_rows_in_range(
    db: &Connection,
    scope: &str,
    after: i64,
    max_pos: i64,
) -> Result<Vec<(i64, String, String)>, Error> {
    let mut stmt = db.prepare_cached(
        "SELECT position, text, situation, action
         FROM events
         WHERE scope = ?1 AND position > ?2 AND position <= ?3
         ORDER BY position ASC",
    )?;
    let rows = stmt.query_map(params![scope, after, max_pos], |row| {
        let position: i64 = row.get(0)?;
        let text: String = row.get(1)?;
        let situation: String = row.get(2)?;
        let action: String = row.get(3)?;
        Ok((position, situation_source(situation, &text), action))
    })?;
    Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
}

fn load_semantic_rows_by_positions(
    db: &Connection,
    scope: &str,
    positions: &[i64],
) -> Result<Vec<(i64, String, String)>, Error> {
    let mut stmt = db.prepare_cached(
        "SELECT position, text, situation, action
         FROM events
         WHERE scope = ?1 AND position = ?2",
    )?;
    let mut out = Vec::with_capacity(positions.len());
    for &pos in positions {
        let loaded = stmt
            .query_row(params![scope, pos], |row| {
                let position: i64 = row.get(0)?;
                let text: String = row.get(1)?;
                let situation: String = row.get(2)?;
                let action: String = row.get(3)?;
                Ok((position, situation_source(situation, &text), action))
            })
            .optional()?;
        if let Some(item) = loaded {
            out.push(item);
        }
    }
    Ok(out)
}

fn find_missing_event_positions(
    db: &Connection,
    scope: &str,
    existing_sorted_jids: &[u64],
    max_pos: i64,
    max_missing: usize,
) -> Result<Option<Vec<i64>>, Error> {
    let mut stmt = db.prepare_cached(
        "SELECT position FROM events
         WHERE scope = ?1 AND position <= ?2
         ORDER BY position ASC",
    )?;
    let mut rows = stmt.query(params![scope, max_pos])?;
    let mut missing = Vec::new();
    let mut existing_idx = 0usize;

    while let Some(row) = rows.next()? {
        let db_pos: i64 = row.get(0)?;
        let db_jid = db_pos as u64;
        if existing_idx < existing_sorted_jids.len() {
            let existing_jid = existing_sorted_jids[existing_idx];
            if db_jid == existing_jid {
                existing_idx += 1;
                continue;
            }
            if db_jid > existing_jid {
                return Ok(None);
            }
        }
        missing.push(db_pos);
        if missing.len() > max_missing {
            return Ok(None);
        }
    }
    drop(rows);

    if existing_idx != existing_sorted_jids.len() {
        return Ok(None);
    }
    Ok(Some(missing))
}

pub(super) fn load_index_metadata_from_journal(
    db: &Connection,
    scope: &str,
    index: &mut ScopeIndex,
) -> Result<(), Error> {
    index.clear_validity();
    index.clear_constraint_hashes();
    index.clear_operations();
    index.clear_bm25();
    let through = index.indexed_through();
    let mut stmt = db.prepare_cached(
        "SELECT position, valid_from, valid_until, constraint_json,
                topic, subject, situation, action, result, text
         FROM events
         WHERE scope = ?1
           AND position <= ?2
         ORDER BY position ASC",
    )?;
    let mut rows = stmt.query(params![scope, through])?;
    while let Some(row) = rows.next()? {
        let position: i64 = row.get(0)?;
        let valid_from: Option<i64> = row.get(1)?;
        let valid_until: Option<i64> = row.get(2)?;
        let constraint_json: String = row.get(3)?;
        let topic: String = row.get(4)?;
        let subject: String = row.get(5)?;
        let situation: String = row.get(6)?;
        let action: String = row.get(7)?;
        let result: String = row.get(8)?;
        let text: String = row.get(9)?;
        let jid = position as u64;
        if valid_from.is_some() || valid_until.is_some() {
            index.set_validity(jid, valid_from, valid_until);
        }
        let claim_hash = hash_claim_identity(&constraint_json, &result, &text);
        if claim_hash != 0 {
            index.set_constraint_hash(jid, claim_hash);
        }
        let ops = resolve_indexed_operations(&constraint_json, &situation, &action, &text);
        if ops[0].is_some() {
            index.set_operations(jid, hash_key_32(&topic), hash_key_32(&subject), ops);
        }
        let bm25_tokens =
            extract_bm25_doc_tokens(&topic, &subject, &situation, &action, &result, &text);
        index.index_bm25_doc(jid, &bm25_tokens);
    }
    Ok(())
}

pub(super) fn atoms_match_journal(index: &ScopeIndex, stats: &JournalScopeStats) -> bool {
    if stats.event_count == 0 {
        return index.is_empty() && index.retired_count() == 0 && index.indexed_through() == 0;
    }
    index.len() == stats.event_count
        && index.min_journal_id() == Some(stats.min_pos as u64)
        && index.max_journal_id() == Some(stats.max_pos as u64)
        && index.indexed_through() == stats.max_pos
        && index.retired_count() == stats.supersede_count
        && index.max_retired_by_position() == stats.max_supersede_by_pos as u64
}

pub(super) fn semantic_matches_journal(semantic: &SemanticIndex, stats: &JournalScopeStats) -> bool {
    if stats.event_count == 0 {
        return semantic.is_empty() && semantic.indexed_through() == 0;
    }
    semantic.len() == stats.event_count
        && semantic.min_journal_id() == Some(stats.min_pos as u64)
        && semantic.max_journal_id() == Some(stats.max_pos as u64)
        && semantic.indexed_through() == stats.max_pos
}

fn atoms_can_reconcile_incrementally(index: &ScopeIndex, stats: &JournalScopeStats) -> bool {
    if stats.event_count == 0 || index.is_empty() {
        return false;
    }
    if index.len() > stats.event_count
        || index.indexed_through() > stats.max_pos
        || index.retired_count() > stats.supersede_count
        || index.max_retired_by_position() > stats.max_supersede_by_pos as u64
    {
        return false;
    }
    if index
        .min_journal_id()
        .is_some_and(|min_jid| min_jid < stats.min_pos as u64)
        || index
            .max_journal_id()
            .is_some_and(|max_jid| max_jid > stats.max_pos as u64)
    {
        return false;
    }
    let missing_events = stats.event_count - index.len();
    should_repair_incrementally(missing_events, stats.event_count)
}

fn semantic_can_reconcile_incrementally(
    semantic: &SemanticIndex,
    stats: &JournalScopeStats,
) -> bool {
    if stats.event_count == 0 || semantic.is_empty() {
        return false;
    }
    if semantic.len() > stats.event_count || semantic.indexed_through() > stats.max_pos {
        return false;
    }
    if semantic
        .min_journal_id()
        .is_some_and(|min_jid| min_jid < stats.min_pos as u64)
        || semantic
            .max_journal_id()
            .is_some_and(|max_jid| max_jid > stats.max_pos as u64)
    {
        return false;
    }
    let missing = stats.event_count - semantic.len();
    should_repair_incrementally(missing, stats.event_count)
}

pub(super) fn semantic_needs_rebuild(state: &ScopeState, has_encoder: bool) -> bool {
    has_encoder
        && (state.semantic.indexed_through() != state.index.indexed_through()
            || state.semantic.len() != state.index.len())
}

pub(super) fn pair_events_and_retires(
    events: &[StoredEventForIndex],
    retires: &[(i64, i64)],
) -> Vec<TailAtomFrame> {
    let mut frames = Vec::with_capacity(events.len());
    let mut retire_idx = 0usize;

    for item in events {
        while retire_idx < retires.len() && retires[retire_idx].1 < item.position {
            let by_pos = retires[retire_idx].1;
            let mut orphan_retires = Vec::new();
            while retire_idx < retires.len() && retires[retire_idx].1 == by_pos {
                orphan_retires.push((retires[retire_idx].0 as u64, by_pos as u64));
                retire_idx += 1;
            }
            frames.push(TailAtomFrame {
                position: by_pos,
                atom: None,
                retires: orphan_retires,
            });
        }

        let mut row_retires = Vec::new();
        while retire_idx < retires.len() && retires[retire_idx].1 == item.position {
            row_retires.push((retires[retire_idx].0 as u64, item.position as u64));
            retire_idx += 1;
        }
        frames.push(TailAtomFrame {
            position: item.position,
            atom: Some(item.atom),
            retires: row_retires,
        });
    }

    while retire_idx < retires.len() {
        let by_pos = retires[retire_idx].1;
        let mut orphan_retires = Vec::new();
        while retire_idx < retires.len() && retires[retire_idx].1 == by_pos {
            orphan_retires.push((retires[retire_idx].0 as u64, by_pos as u64));
            retire_idx += 1;
        }
        frames.push(TailAtomFrame {
            position: by_pos,
            atom: None,
            retires: orphan_retires,
        });
    }

    frames
}

pub(super) fn save_atoms_sidecar(
    db: &Connection,
    scope: &str,
    state: &mut ScopeState,
) -> std::io::Result<()> {
    match state.index.save_sidecar_with_meta() {
        Ok(Some((file_len, _))) => {
            if write_profiling_enabled() {
                WRITE_PROFILE.sidecar_atoms_compactions.fetch_add(1, Ordering::Relaxed);
                WRITE_PROFILE
                    .sidecar_atoms_compact_bytes
                    .fetch_add(file_len, Ordering::Relaxed);
            }
            state.atoms_file_len = Some(file_len);
            state.atoms_persisted_through = state.index.indexed_through();
            if state.atoms_dirty {
                state.atoms_dirty = false;
                let _ = persist_dirty_flags(db, scope, state.atoms_dirty, state.semantic_dirty);
            }
            Ok(())
        }
        Ok(None) => Ok(()),
        Err(err) => {
            state.atoms_file_len = None;
            if !state.atoms_dirty {
                state.atoms_dirty = true;
                let _ = persist_dirty_flags(db, scope, state.atoms_dirty, state.semantic_dirty);
            }
            Err(err)
        }
    }
}

pub(super) fn save_semantic_sidecar(
    db: &Connection,
    scope: &str,
    state: &mut ScopeState,
) -> std::io::Result<()> {
    match state.semantic.save_sidecar_with_meta() {
        Ok(Some((file_len, _))) => {
            if write_profiling_enabled() {
                WRITE_PROFILE.sidecar_sem_compactions.fetch_add(1, Ordering::Relaxed);
                WRITE_PROFILE
                    .sidecar_sem_compact_bytes
                    .fetch_add(file_len, Ordering::Relaxed);
            }
            state.sem_file_len = Some(file_len);
            state.sem_persisted_through = state.semantic.indexed_through();
            if state.semantic_dirty {
                state.semantic_dirty = false;
                let _ = persist_dirty_flags(db, scope, state.atoms_dirty, state.semantic_dirty);
            }
            Ok(())
        }
        Ok(None) => Ok(()),
        Err(err) => {
            state.sem_file_len = None;
            if !state.semantic_dirty {
                state.semantic_dirty = true;
                let _ = persist_dirty_flags(db, scope, state.atoms_dirty, state.semantic_dirty);
            }
            Err(err)
        }
    }
}

pub(super) fn refresh_sidecar_state_from_disk(state: &mut ScopeState, encoder: Option<&Arc<SemanticEncoder>>) {
    if let Some(path) = state.index.sidecar_path() {
        if let Some((file_len, _)) = ScopeIndex::sidecar_header_valid(path) {
            state.atoms_file_len = Some(file_len);
            state.atoms_persisted_through = state.index.indexed_through();
        } else {
            state.atoms_file_len = None;
        }
    }
    if let (Some(path), Some(enc)) = (state.semantic.sidecar_path(), encoder) {
        if let Some((file_len, _)) = SemanticIndex::sidecar_header_valid(path, enc.model_id()) {
            state.sem_file_len = Some(file_len);
            state.sem_persisted_through = state.semantic.indexed_through();
        } else {
            state.sem_file_len = None;
        }
    }
}

pub(super) fn rebuild_both_into_state(
    db: &Connection,
    scope: &str,
    encoder: Option<&Arc<SemanticEncoder>>,
    state: &mut ScopeState,
) -> Result<usize, Error> {
    state.index.clear();
    state.semantic.clear();
    state.atoms_file_len = None;
    state.atoms_persisted_through = 0;
    state.sem_file_len = None;
    state.sem_persisted_through = 0;

    let mut stmt = db.prepare_cached(
        "SELECT position, author, origin_id, lineage_id, valid_from, valid_until,
                constraint_json, text, topic, subject, situation, action, result, meta
         FROM events
         WHERE scope = ?1
         ORDER BY position ASC",
    )?;

    let collect_sem = encoder.is_some();
    let mut sem_rows: Vec<(i64, String, String)> = Vec::new();
    let mut count = 0usize;
    let mut max_pos = 0i64;
    let mut rows = stmt.query(params![scope])?;
    while let Some(row) = rows.next()? {
        let position: i64 = row.get(0)?;
        let author: String = row.get(1)?;
        let origin_id: String = row.get(2)?;
        let lineage_id: String = row.get(3)?;
        let valid_from: Option<i64> = row.get(4)?;
        let valid_until: Option<i64> = row.get(5)?;
        let constraint_json: String = row.get(6)?;
        let text: String = row.get(7)?;
        let topic: String = row.get(8)?;
        let subject: String = row.get(9)?;
        let situation: String = row.get(10)?;
        let action: String = row.get(11)?;
        let result: String = row.get(12)?;
        let meta_raw: i64 = row.get(13)?;

        let effective_origin = resolve_effective_origin(&author, &origin_id, &lineage_id);
        let atom = compile_atom_from_stored(
            effective_origin,
            &text,
            &topic,
            &subject,
            &situation,
            &action,
            &result,
            unpack_meta(meta_raw),
            position as u64,
        );
        state.index.push(atom, position);
        state.index.set_validity(position as u64, valid_from, valid_until);
        state
            .index
            .set_constraint_hash(
                position as u64,
                hash_claim_identity(&constraint_json, &result, &text),
            );
        let ops = resolve_indexed_operations(&constraint_json, &situation, &action, &text);
        if ops[0].is_some() {
            state
                .index
                .set_operations(position as u64, atom.topic(), atom.subject(), ops);
        }
        let bm25_tokens =
            extract_bm25_doc_tokens(&topic, &subject, &situation, &action, &result, &text);
        state.index.index_bm25_doc(position as u64, &bm25_tokens);
        if collect_sem {
            sem_rows.push((position, situation_source(situation, &text), action));
        }
        count += 1;
        max_pos = max_pos.max(position);
    }
    drop(rows);
    drop(stmt);

    if let Some(enc) = encoder {
        if !sem_rows.is_empty() {
            state.semantic.reserve(sem_rows.len());
            let pairs: Vec<(&str, &str)> = sem_rows
                .iter()
                .map(|(_, sit, act)| (sit.as_str(), act.as_str()))
                .collect();
            let embedded = enc.embed_batch(&pairs);
            for ((position, _, _), (bands, flags)) in sem_rows.iter().zip(embedded) {
                state.semantic.push(*position as u64, bands, flags, *position);
            }
        }
    }

    let mut sup_stmt = db.prepare_cached(
        "SELECT t.position, s.by_position
         FROM event_supersedes s
         JOIN events t ON t.scope = s.scope AND t.event_id = s.target_event_id
         WHERE s.scope = ?1
         ORDER BY s.by_position ASC",
    )?;
    let mut sup_rows = sup_stmt.query(params![scope])?;
    while let Some(row) = sup_rows.next()? {
        let target_pos: i64 = row.get(0)?;
        let by_pos: i64 = row.get(1)?;
        state.index.retire(target_pos as u64, by_pos as u64);
        max_pos = max_pos.max(by_pos);
    }
    drop(sup_rows);
    drop(sup_stmt);

    state.index.set_indexed_through(max_pos);
    state.index.flush();
    let _ = save_atoms_sidecar(db, scope, state);
    if encoder.is_some() {
        state.semantic.set_indexed_through(max_pos);
        let _ = save_semantic_sidecar(db, scope, state);
    }
    Ok(count)
}

pub(super) fn rebuild_atoms_ram_into_state(
    db: &Connection,
    scope: &str,
    state: &mut ScopeState,
) -> Result<usize, Error> {
    state.index.clear();
    state.atoms_file_len = None;
    state.atoms_persisted_through = 0;

    let mut stmt = db.prepare_cached(
        "SELECT position, author, origin_id, lineage_id, valid_from, valid_until,
                constraint_json, text, topic, subject, situation, action, result, meta
         FROM events
         WHERE scope = ?1
         ORDER BY position ASC",
    )?;

    let mut count = 0usize;
    let mut max_pos = 0i64;
    let mut rows = stmt.query(params![scope])?;
    while let Some(row) = rows.next()? {
        let position: i64 = row.get(0)?;
        let author: String = row.get(1)?;
        let origin_id: String = row.get(2)?;
        let lineage_id: String = row.get(3)?;
        let valid_from: Option<i64> = row.get(4)?;
        let valid_until: Option<i64> = row.get(5)?;
        let constraint_json: String = row.get(6)?;
        let text: String = row.get(7)?;
        let topic: String = row.get(8)?;
        let subject: String = row.get(9)?;
        let situation: String = row.get(10)?;
        let action: String = row.get(11)?;
        let result: String = row.get(12)?;
        let meta_raw: i64 = row.get(13)?;

        let effective_origin = resolve_effective_origin(&author, &origin_id, &lineage_id);
        let atom = compile_atom_from_stored(
            effective_origin,
            &text,
            &topic,
            &subject,
            &situation,
            &action,
            &result,
            unpack_meta(meta_raw),
            position as u64,
        );
        state.index.push(atom, position);
        state.index.set_validity(position as u64, valid_from, valid_until);
        state
            .index
            .set_constraint_hash(
                position as u64,
                hash_claim_identity(&constraint_json, &result, &text),
            );
        let ops = resolve_indexed_operations(&constraint_json, &situation, &action, &text);
        if ops[0].is_some() {
            state
                .index
                .set_operations(position as u64, atom.topic(), atom.subject(), ops);
        }
        let bm25_tokens =
            extract_bm25_doc_tokens(&topic, &subject, &situation, &action, &result, &text);
        state.index.index_bm25_doc(position as u64, &bm25_tokens);
        count += 1;
        max_pos = max_pos.max(position);
    }
    drop(rows);
    drop(stmt);

    let mut sup_stmt = db.prepare_cached(
        "SELECT t.position, s.by_position
         FROM event_supersedes s
         JOIN events t ON t.scope = s.scope AND t.event_id = s.target_event_id
         WHERE s.scope = ?1
         ORDER BY s.by_position ASC",
    )?;
    let mut sup_rows = sup_stmt.query(params![scope])?;
    while let Some(row) = sup_rows.next()? {
        let target_pos: i64 = row.get(0)?;
        let by_pos: i64 = row.get(1)?;
        state.index.retire(target_pos as u64, by_pos as u64);
        max_pos = max_pos.max(by_pos);
    }
    drop(sup_rows);
    drop(sup_stmt);

    state.index.set_indexed_through(max_pos);
    state.index.flush();
    Ok(count)
}

pub(super) fn rebuild_atoms_only_into_state(
    db: &Connection,
    scope: &str,
    state: &mut ScopeState,
) -> Result<usize, Error> {
    let count = rebuild_atoms_ram_into_state(db, scope, state)?;
    let _ = save_atoms_sidecar(db, scope, state);
    Ok(count)
}

pub(super) fn rebuild_semantic_into_state(
    db: &Connection,
    scope: &str,
    encoder: Option<&Arc<SemanticEncoder>>,
    state: &mut ScopeState,
    persist: bool,
) -> Result<usize, Error> {
    let Some(enc) = encoder else {
        return Ok(0);
    };
    state.semantic.clear();
    state.sem_file_len = None;
    state.sem_persisted_through = 0;
    let target_through = state.index.indexed_through();

    let mut stmt = db.prepare_cached(
        "SELECT position, text, situation, action
         FROM events
         WHERE scope = ?1 AND position <= ?2
         ORDER BY position ASC",
    )?;

    let mut sem_rows: Vec<(i64, String, String)> = Vec::new();
    let mut max_pos = 0i64;
    let mut rows = stmt.query(params![scope, target_through])?;
    while let Some(row) = rows.next()? {
        let position: i64 = row.get(0)?;
        let text: String = row.get(1)?;
        let situation: String = row.get(2)?;
        let action: String = row.get(3)?;
        sem_rows.push((position, situation_source(situation, &text), action));
        max_pos = max_pos.max(position);
    }
    drop(rows);
    drop(stmt);

    let count = sem_rows.len();
    if !sem_rows.is_empty() {
        state.semantic.reserve(count);
        let pairs: Vec<(&str, &str)> = sem_rows
            .iter()
            .map(|(_, sit, act)| (sit.as_str(), act.as_str()))
            .collect();
        let embedded = enc.embed_batch(&pairs);
        for ((position, _, _), (bands, flags)) in sem_rows.iter().zip(embedded) {
            state.semantic.push(*position as u64, bands, flags, *position);
        }
    }

    state.semantic.set_indexed_through(target_through.max(max_pos));
    if persist {
        let _ = save_semantic_sidecar(db, scope, state);
    }
    Ok(count)
}

fn apply_tail_atoms_on_open(
    db: &Connection,
    scope: &str,
    state: &mut ScopeState,
    repaired_rows: &[StoredEventForIndex],
    tail_retires: &[(i64, i64)],
    old_through: i64,
    target_max_pos: i64,
) {
    let mut retire_by_pos_covered = true;
    if !tail_retires.is_empty() {
        let mut row_idx = 0usize;
        for &(_, by_pos) in tail_retires {
            while row_idx < repaired_rows.len() && repaired_rows[row_idx].position < by_pos {
                row_idx += 1;
            }
            if row_idx >= repaired_rows.len() || repaired_rows[row_idx].position != by_pos {
                retire_by_pos_covered = false;
                break;
            }
        }
    }

    let can_append = !state.atoms_dirty
        && !state.index.needs_compaction()
        && !repaired_rows.is_empty()
        && repaired_rows.len() <= OPEN_DELTA_APPEND_MAX
        && retire_by_pos_covered
        && repaired_rows[0].position > old_through
        && state
            .index
            .can_append_deltas(repaired_rows.len(), repaired_rows.len());

    if !can_append {
        for item in repaired_rows {
            state.index.push(item.atom, item.position);
        }
        for &(target_pos, by_pos) in tail_retires {
            state.index.retire(target_pos as u64, by_pos as u64);
        }
        if target_max_pos > state.index.indexed_through() {
            state.index.set_indexed_through(target_max_pos);
        }
        let _ = save_atoms_sidecar(db, scope, state);
        return;
    }

    let frames = pair_events_and_retires(repaired_rows, tail_retires);
    for item in repaired_rows {
        state.index.push(item.atom, item.position);
    }
    for &(target_pos, by_pos) in tail_retires {
        state.index.retire(target_pos as u64, by_pos as u64);
    }
    if target_max_pos > state.index.indexed_through() {
        state.index.set_indexed_through(target_max_pos);
    }

    let frame_refs: Vec<(i64, Option<&Atom>, &[(u64, u64)])> = frames
        .iter()
        .map(|f| (f.position, f.atom.as_ref(), f.retires.as_slice()))
        .collect();
    match state.index.append_deltas_batch(&frame_refs, None) {
        Ok(SidecarAppendOutcome::Appended(new_len)) => {
            state.atoms_file_len = Some(new_len);
            state.atoms_persisted_through = state.index.indexed_through();
        }
        Ok(SidecarAppendOutcome::LengthChanged(_))
        | Ok(SidecarAppendOutcome::NeedsSnapshot)
        | Err(_) => {
            let _ = save_atoms_sidecar(db, scope, state);
        }
    }
}

fn apply_missing_supersessions(
    db: &Connection,
    scope: &str,
    index: &mut ScopeIndex,
    max_pos: i64,
) -> Result<bool, Error> {
    let all_retires = load_supersedes_in_range(db, scope, 0, max_pos)?;
    for (target_pos, by_pos) in all_retires {
        let target_jid = target_pos as u64;
        let by_u64 = by_pos as u64;
        match index.retired_by_position(target_jid) {
            Some(existing) if existing == by_u64 => {}
            Some(_) => return Ok(false),
            None => index.retire(target_jid, by_u64),
        }
    }
    Ok(true)
}

pub(super) fn reconcile_atoms_on_open(
    db: &Connection,
    scope: &str,
    state: &mut ScopeState,
    loaded: bool,
    stats: &JournalScopeStats,
) -> Result<Vec<StoredEventForIndex>, Error> {
    if loaded && atoms_match_journal(&state.index, stats) {
        if state.atoms_dirty || state.index.needs_compaction() {
            let _ = save_atoms_sidecar(db, scope, state);
        }
        return Ok(Vec::new());
    }

    if !loaded || !atoms_can_reconcile_incrementally(&state.index, stats) {
        rebuild_atoms_only_into_state(db, scope, state)?;
        return Ok(Vec::new());
    }

    let through = state.index.indexed_through();
    let missing_events = stats.event_count - state.index.len();
    let missing_retires = stats.supersede_count - state.index.retired_count();

    if missing_events == 0 && missing_retires == 0 {
        let bounds_match = state.index.min_journal_id() == Some(stats.min_pos as u64)
            && state.index.max_journal_id() == Some(stats.max_pos as u64)
            && state.index.max_retired_by_position() == stats.max_supersede_by_pos as u64;
        if bounds_match {
            state.index.set_indexed_through(stats.max_pos);
            let _ = save_atoms_sidecar(db, scope, state);
        } else {
            rebuild_atoms_only_into_state(db, scope, state)?;
        }
        return Ok(Vec::new());
    }

    if through < stats.max_pos
        && state.index.min_journal_id() == Some(stats.min_pos as u64)
        && (missing_events > 0 || state.index.max_journal_id() == Some(stats.max_pos as u64))
        && (missing_retires > 0
            || state.index.max_retired_by_position() == stats.max_supersede_by_pos as u64)
    {
        let tail_events = if missing_events > 0 {
            count_events_in_range(db, scope, through, stats.max_pos)?
        } else {
            0
        };
        let tail_supersedes = if missing_retires > 0 {
            count_supersedes_in_range(db, scope, through, stats.max_pos)?
        } else {
            0
        };
        if tail_events == missing_events && tail_supersedes == missing_retires {
            let repaired_rows = if missing_events > 0 {
                load_events_for_index_in_range(db, scope, through, stats.max_pos)?
            } else {
                Vec::new()
            };
            let tail_retires = if missing_retires > 0 {
                load_supersedes_in_range(db, scope, through, stats.max_pos)?
            } else {
                Vec::new()
            };
            let max_tail_event_ok = missing_events == 0
                || repaired_rows.last().map(|r| r.position) == Some(stats.max_pos);
            let max_tail_sup_ok = missing_retires == 0
                || tail_retires
                    .last()
                    .map(|&(_, by_pos)| by_pos as u64)
                    .unwrap_or(0)
                    .max(state.index.max_retired_by_position())
                    == stats.max_supersede_by_pos as u64;

            if repaired_rows.len() == missing_events
                && tail_retires.len() == missing_retires
                && max_tail_event_ok
                && max_tail_sup_ok
            {
                apply_tail_atoms_on_open(
                    db,
                    scope,
                    state,
                    &repaired_rows,
                    &tail_retires,
                    through,
                    stats.max_pos,
                );
                if atoms_match_journal(&state.index, stats) {
                    return Ok(repaired_rows);
                }
                rebuild_atoms_only_into_state(db, scope, state)?;
                return Ok(Vec::new());
            }
        }
    }

    let mut repaired_rows = Vec::new();
    if missing_events > 0 {
        let (existing_jids, has_dups) = state.index.collect_sorted_journal_ids();
        if has_dups {
            rebuild_atoms_only_into_state(db, scope, state)?;
            return Ok(Vec::new());
        }
        let Some(missing_positions) = find_missing_event_positions(
            db,
            scope,
            &existing_jids,
            stats.max_pos,
            INCREMENTAL_REPAIR_MAX_EVENTS,
        )?
        else {
            rebuild_atoms_only_into_state(db, scope, state)?;
            return Ok(Vec::new());
        };
        if !should_repair_incrementally(missing_positions.len(), stats.event_count) {
            rebuild_atoms_only_into_state(db, scope, state)?;
            return Ok(Vec::new());
        }
        repaired_rows = load_events_for_index_by_positions(db, scope, &missing_positions)?;
        for item in &repaired_rows {
            state.index.push(item.atom, item.position);
        }
    }

    let need_retires = missing_retires > 0
        || state.index.max_retired_by_position() != stats.max_supersede_by_pos as u64;
    if need_retires && !apply_missing_supersessions(db, scope, &mut state.index, stats.max_pos)? {
        rebuild_atoms_only_into_state(db, scope, state)?;
        return Ok(Vec::new());
    }

    if stats.max_pos > state.index.indexed_through() {
        state.index.set_indexed_through(stats.max_pos);
    }
    if !atoms_match_journal(&state.index, stats) {
        rebuild_atoms_only_into_state(db, scope, state)?;
        return Ok(Vec::new());
    }

    let _ = save_atoms_sidecar(db, scope, state);
    Ok(repaired_rows)
}

fn apply_semantic_rows_on_open(
    db: &Connection,
    scope: &str,
    encoder: Option<&Arc<SemanticEncoder>>,
    state: &mut ScopeState,
    rows: &[(i64, &str, &str)],
    stats: &JournalScopeStats,
    allow_delta_append: bool,
) -> Result<(), Error> {
    let Some(enc) = encoder else {
        return Ok(());
    };
    let pairs: Vec<(&str, &str)> = rows.iter().map(|&(_, sit, act)| (sit, act)).collect();
    let embedded = enc.embed_batch(&pairs);
    let entries: Vec<(u64, SemanticBands, u8)> = rows
        .iter()
        .zip(embedded)
        .map(|(&(pos, _, _), (bands, flags))| (pos as u64, bands, flags))
        .collect();

    let is_pure_tail = entries.first().is_some_and(|&(first_jid, _, _)| {
        state
            .semantic
            .max_journal_id()
            .is_none_or(|max_jid| first_jid > max_jid)
    });
    let can_append = allow_delta_append
        && is_pure_tail
        && !state.semantic_dirty
        && !state.semantic.needs_compaction()
        && !entries.is_empty()
        && entries.len() <= OPEN_DELTA_APPEND_MAX
        && state.semantic.can_append_records(entries.len());

    if can_append {
        state.semantic.reserve(entries.len());
        let mut records = Vec::with_capacity(entries.len());
        for &(jid, bands, flags) in &entries {
            state.semantic.push(jid, bands, flags, jid as i64);
            records.push((jid, bands, flags, jid as i64));
        }
        if stats.max_pos > state.semantic.indexed_through() {
            state.semantic.set_indexed_through(stats.max_pos);
        }
        if !semantic_matches_journal(&state.semantic, stats) {
            rebuild_semantic_into_state(db, scope, encoder, state, true)?;
            return Ok(());
        }
        match state.semantic.append_records_batch(&records, None) {
            Ok(SidecarAppendOutcome::Appended(new_len)) => {
                state.sem_file_len = Some(new_len);
                state.sem_persisted_through = state.semantic.indexed_through();
            }
            Ok(SidecarAppendOutcome::LengthChanged(_))
            | Ok(SidecarAppendOutcome::NeedsSnapshot)
            | Err(_) => {
                let _ = save_semantic_sidecar(db, scope, state);
            }
        }
        return Ok(());
    }

    state.semantic.insert_sorted_batch(&entries);
    if stats.max_pos > state.semantic.indexed_through() {
        state.semantic.set_indexed_through(stats.max_pos);
    }
    if !semantic_matches_journal(&state.semantic, stats) {
        rebuild_semantic_into_state(db, scope, encoder, state, true)?;
        return Ok(());
    }
    let _ = save_semantic_sidecar(db, scope, state);
    Ok(())
}

pub(super) fn reconcile_semantic_on_open(
    db: &Connection,
    scope: &str,
    encoder: Option<&Arc<SemanticEncoder>>,
    state: &mut ScopeState,
    sem_loaded: bool,
    stats: &JournalScopeStats,
    atoms_repaired_rows: &[StoredEventForIndex],
) -> Result<(), Error> {
    if encoder.is_none() {
        return Ok(());
    }

    if sem_loaded && semantic_matches_journal(&state.semantic, stats) {
        if state.semantic_dirty || state.semantic.needs_compaction() {
            let _ = save_semantic_sidecar(db, scope, state);
        }
        return Ok(());
    }

    if stats.event_count == 0 {
        state.semantic.clear();
        let _ = save_semantic_sidecar(db, scope, state);
        return Ok(());
    }

    if !sem_loaded || !semantic_can_reconcile_incrementally(&state.semantic, stats) {
        rebuild_semantic_into_state(db, scope, encoder, state, true)?;
        return Ok(());
    }

    let missing = stats.event_count - state.semantic.len();
    if missing == 0 {
        let bounds_match = state.semantic.min_journal_id() == Some(stats.min_pos as u64)
            && state.semantic.max_journal_id() == Some(stats.max_pos as u64);
        if bounds_match {
            state.semantic.set_indexed_through(stats.max_pos);
            let _ = save_semantic_sidecar(db, scope, state);
        } else {
            rebuild_semantic_into_state(db, scope, encoder, state, true)?;
        }
        return Ok(());
    }

    if atoms_repaired_rows.len() == missing
        && atoms_repaired_rows
            .iter()
            .all(|item| state.semantic.get(item.position as u64).is_none())
    {
        let rows: Vec<(i64, &str, &str)> = atoms_repaired_rows
            .iter()
            .map(|item| (item.position, item.situation_src.as_str(), item.action.as_str()))
            .collect();
        let tail_max_ok = rows.last().map(|r| r.0) == Some(stats.max_pos)
            || state.semantic.max_journal_id() == Some(stats.max_pos as u64);
        let min_ok = rows.first().map(|r| r.0) == Some(stats.min_pos)
            || state.semantic.min_journal_id() == Some(stats.min_pos as u64);
        if tail_max_ok && min_ok {
            return apply_semantic_rows_on_open(db, scope, encoder, state, &rows, stats, true);
        }
    }

    let sem_through = state.semantic.indexed_through();
    if sem_through < stats.max_pos
        && state.semantic.min_journal_id() == Some(stats.min_pos as u64)
        && count_events_in_range(db, scope, sem_through, stats.max_pos)? == missing
    {
        let tail_rows = load_semantic_rows_in_range(db, scope, sem_through, stats.max_pos)?;
        if tail_rows.len() == missing && tail_rows.last().map(|r| r.0) == Some(stats.max_pos) {
            let row_refs: Vec<(i64, &str, &str)> = tail_rows
                .iter()
                .map(|(pos, sit, act)| (*pos, sit.as_str(), act.as_str()))
                .collect();
            return apply_semantic_rows_on_open(db, scope, encoder, state, &row_refs, stats, true);
        }
    }

    let Some(missing_positions) = find_missing_event_positions(
        db,
        scope,
        state.semantic.journal_ids(),
        stats.max_pos,
        INCREMENTAL_REPAIR_MAX_EVENTS,
    )?
    else {
        rebuild_semantic_into_state(db, scope, encoder, state, true)?;
        return Ok(());
    };
    if !should_repair_incrementally(missing_positions.len(), stats.event_count) {
        rebuild_semantic_into_state(db, scope, encoder, state, true)?;
        return Ok(());
    }

    let loaded_rows = load_semantic_rows_by_positions(db, scope, &missing_positions)?;
    let row_refs: Vec<(i64, &str, &str)> = loaded_rows
        .iter()
        .map(|(pos, sit, act)| (*pos, sit.as_str(), act.as_str()))
        .collect();
    apply_semantic_rows_on_open(db, scope, encoder, state, &row_refs, stats, false)
}

