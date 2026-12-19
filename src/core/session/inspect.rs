//! Read-only store inventory and memory dump helpers for debugging and inspection.
//!
//! All queries here execute strictly read-only `SELECT` statements without syncing,
//! rebuilding, or modifying the in-memory index, sidecar files, or publication state.

use super::Session;
use crate::core::error::Error;
use crate::retrieval::constraints::{ConstraintRecord, parse_constraint_json};
use crate::retrieval::index::ScopeIndex;
use crate::retrieval::semantic::SemanticIndex;
use crate::retrieval::terms::{TermRelationship, list_term_equivalences_in_db};
use crate::storage::{
    DbCoordinator, PublicationDiagnostics, normalize_stored_origin, unpack_meta,
};
use crate::write::feedback::{FeedbackSummary, summarize_feedback_in_db};
use rusqlite::{Connection, OpenFlags, params};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Read-only aggregate breakdown of memories stored in a single scope.
#[derive(Debug, Clone, Default)]
pub struct MemoryInventory {
    pub total_memories: usize,
    pub active_memories: usize,
    pub retired_memories: usize,
    pub max_position: i64,
    pub by_topic: BTreeMap<String, usize>,
    pub by_subject: BTreeMap<String, usize>,
    pub by_kind: BTreeMap<String, usize>,
    pub by_outcome: BTreeMap<String, usize>,
    pub by_proof: BTreeMap<String, usize>,
}

/// Read-only snapshot of a single stored memory row for debugging dumps.
#[derive(Debug, Clone)]
pub struct MemoryDumpRow {
    pub position: i64,
    pub event_id: String,
    pub topic: String,
    pub subject: String,
    pub situation: String,
    pub action: String,
    pub result: String,
    pub kind: String,
    pub outcome: String,
    pub proof: String,
    pub retired: bool,
    pub superseded_by: Option<String>,
    pub author: String,
    pub origin_id: String,
    pub lineage_id: Option<String>,
    pub episode_id: Option<String>,
    pub capture_reason: Option<String>,
    pub valid_from: Option<i64>,
    pub valid_until: Option<i64>,
    pub text: String,
    pub constraint: Option<ConstraintRecord>,
}

/// Read-only inspection bundle produced without opening a live session.
#[derive(Debug, Clone)]
pub struct ReadonlyStoreInspection {
    pub inventory: MemoryInventory,
    pub synonyms: Vec<TermRelationship>,
    pub feedback: FeedbackSummary,
    pub publication: Option<PublicationDiagnostics>,
    pub atoms_sidecar_path: Option<PathBuf>,
    pub semantic_sidecar_path: Option<PathBuf>,
}

fn table_exists(db: &Connection, table: &str) -> rusqlite::Result<bool> {
    let found: Option<String> = db
        .prepare_cached("SELECT name FROM sqlite_master WHERE type = 'table' AND name = ?1")?
        .query_row(params![table], |row| row.get(0))
        .ok();
    Ok(found.is_some())
}

pub(crate) fn inspect_inventory_in_db(
    db: &Connection,
    scope: &str,
) -> Result<MemoryInventory, Error> {
    if !table_exists(db, "events")? {
        return Ok(MemoryInventory::default());
    }
    let has_supersedes = table_exists(db, "event_supersedes")?;
    let sql = if has_supersedes {
        "SELECT e.position, e.topic, e.subject, e.meta,
                (s.target_event_id IS NOT NULL) AS retired
         FROM events e
         LEFT JOIN event_supersedes s
           ON s.scope = e.scope AND s.target_event_id = e.event_id
         WHERE e.scope = ?1"
    } else {
        "SELECT e.position, e.topic, e.subject, e.meta, 0 AS retired
         FROM events e
         WHERE e.scope = ?1"
    };

    let mut inv = MemoryInventory::default();
    let mut stmt = db.prepare(sql)?;
    let mut rows = stmt.query(params![scope])?;
    while let Some(row) = rows.next()? {
        let pos: i64 = row.get(0)?;
        let topic: String = row.get(1)?;
        let subject: String = row.get(2)?;
        let raw_meta: i64 = row.get(3)?;
        let retired_flag: i64 = row.get(4)?;
        let retired = retired_flag != 0;

        inv.total_memories += 1;
        if pos > inv.max_position {
            inv.max_position = pos;
        }
        if retired {
            inv.retired_memories += 1;
            continue;
        }

        inv.active_memories += 1;
        let meta = unpack_meta(raw_meta);
        *inv.by_topic.entry(topic).or_insert(0) += 1;
        *inv.by_subject.entry(subject).or_insert(0) += 1;
        *inv.by_kind.entry(meta.kind.as_str().to_owned()).or_insert(0) += 1;
        *inv.by_outcome
            .entry(meta.outcome.as_str().to_owned())
            .or_insert(0) += 1;
        *inv.by_proof
            .entry(meta.proof.as_str().to_owned())
            .or_insert(0) += 1;
    }
    Ok(inv)
}

pub(crate) fn dump_memories_in_db(
    db: &Connection,
    scope: &str,
    limit: Option<usize>,
    topic: Option<&str>,
    subject: Option<&str>,
    include_retired: bool,
) -> Result<Vec<MemoryDumpRow>, Error> {
    if !table_exists(db, "events")? {
        return Ok(Vec::new());
    }
    let has_supersedes = table_exists(db, "event_supersedes")?;
    let topic_filter = topic.map(str::trim).filter(|s| !s.is_empty());
    let subject_filter = subject.map(str::trim).filter(|s| !s.is_empty());

    let mut sql = if has_supersedes {
        String::from(
            "SELECT e.position, e.event_id, e.topic, e.subject, e.situation, e.action, e.result,
                    e.meta, e.author, e.origin_id, e.lineage_id, e.episode_id, e.capture_reason,
                    e.valid_from, e.valid_until, e.constraint_json, e.text, s.by_event_id
             FROM events e
             LEFT JOIN event_supersedes s
               ON s.scope = e.scope AND s.target_event_id = e.event_id
             WHERE e.scope = ?1",
        )
    } else {
        String::from(
            "SELECT e.position, e.event_id, e.topic, e.subject, e.situation, e.action, e.result,
                    e.meta, e.author, e.origin_id, e.lineage_id, e.episode_id, e.capture_reason,
                    e.valid_from, e.valid_until, e.constraint_json, e.text, NULL AS by_event_id
             FROM events e
             WHERE e.scope = ?1",
        )
    };

    if has_supersedes && !include_retired {
        sql.push_str(" AND s.target_event_id IS NULL");
    }
    if topic_filter.is_some() {
        sql.push_str(" AND e.topic = ?2");
    }
    if subject_filter.is_some() {
        if topic_filter.is_some() {
            sql.push_str(" AND e.subject = ?3");
        } else {
            sql.push_str(" AND e.subject = ?2");
        }
    }
    sql.push_str(" ORDER BY e.position DESC");

    let effective_limit = limit.map(|n| n.min(i64::MAX as usize) as i64);
    if effective_limit.is_some() {
        let next_idx = 2 + usize::from(topic_filter.is_some()) + usize::from(subject_filter.is_some());
        sql.push_str(&format!(" LIMIT ?{next_idx}"));
    }

    let mut bind_values: Vec<rusqlite::types::Value> = Vec::with_capacity(4);
    bind_values.push(scope.to_owned().into());
    if let Some(t) = topic_filter {
        bind_values.push(t.to_owned().into());
    }
    if let Some(s) = subject_filter {
        bind_values.push(s.to_owned().into());
    }
    if let Some(lim) = effective_limit {
        bind_values.push(lim.into());
    }

    let mut stmt = db.prepare(&sql)?;
    let mut rows = stmt.query(rusqlite::params_from_iter(bind_values))?;
    let mut out = Vec::new();
    while let Some(row) = rows.next()? {
        let raw_meta: i64 = row.get(7)?;
        let meta = unpack_meta(raw_meta);
        let author: String = row.get(8)?;
        let stored_origin: String = row.get(9)?;
        let stored_lineage: String = row.get(10)?;
        let stored_episode: String = row.get(11)?;
        let stored_capture_reason: String = row.get(12)?;
        let constraint_json: String = row.get(15)?;
        let superseded_by: Option<String> = row.get(17)?;
        let (origin_id, lineage_id) =
            normalize_stored_origin(&author, stored_origin, stored_lineage);

        out.push(MemoryDumpRow {
            position: row.get(0)?,
            event_id: row.get(1)?,
            topic: row.get(2)?,
            subject: row.get(3)?,
            situation: row.get(4)?,
            action: row.get(5)?,
            result: row.get(6)?,
            kind: meta.kind.as_str().to_owned(),
            outcome: meta.outcome.as_str().to_owned(),
            proof: meta.proof.as_str().to_owned(),
            retired: superseded_by.is_some(),
            superseded_by,
            author,
            origin_id,
            lineage_id,
            episode_id: (!stored_episode.is_empty()).then_some(stored_episode),
            capture_reason: (!stored_capture_reason.is_empty()).then_some(stored_capture_reason),
            valid_from: row.get(13)?,
            valid_until: row.get(14)?,
            text: row.get(16)?,
            constraint: parse_constraint_json(&constraint_json).filter(|c| !c.is_empty()),
        });
    }
    Ok(out)
}

fn open_readonly_connection(path: &Path) -> Result<Option<Connection>, Error> {
    if !path.exists() {
        return Ok(None);
    }
    let flags = OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX;
    let conn = Connection::open_with_flags(path, flags)?;
    let _ = conn.busy_timeout(std::time::Duration::from_millis(2000));
    Ok(Some(conn))
}

/// Inspect a file-backed Cortex store strictly read-only without opening a live session
/// or disturbing any existing coordinator, index, or sidecar state.
pub fn inspect_store_readonly(
    path: &Path,
    scope: &str,
) -> Result<ReadonlyStoreInspection, Error> {
    let publication = DbCoordinator::existing_publication_diagnostics(path, scope);
    let atoms_sidecar_path = Some(ScopeIndex::sidecar_path_for(path, scope));
    let semantic_sidecar_path = Some(SemanticIndex::sidecar_path_for(path, scope));

    let Some(conn) = open_readonly_connection(path)? else {
        return Ok(ReadonlyStoreInspection {
            inventory: MemoryInventory::default(),
            synonyms: Vec::new(),
            feedback: FeedbackSummary::from_records(scope, None, &[]),
            publication,
            atoms_sidecar_path,
            semantic_sidecar_path,
        });
    };

    let inventory = inspect_inventory_in_db(&conn, scope)?;
    let synonyms = if table_exists(&conn, "term_relationships")? {
        list_term_equivalences_in_db(&conn, scope, true, true, false)?
    } else {
        Vec::new()
    };
    let feedback = if table_exists(&conn, "outcome_feedback")? {
        summarize_feedback_in_db(&conn, scope, None)?
    } else {
        FeedbackSummary::from_records(scope, None, &[])
    };

    Ok(ReadonlyStoreInspection {
        inventory,
        synonyms,
        feedback,
        publication,
        atoms_sidecar_path,
        semantic_sidecar_path,
    })
}

/// Dump memories from a file-backed Cortex store strictly read-only without opening a session.
pub fn dump_memories_readonly(
    path: &Path,
    scope: &str,
    limit: Option<usize>,
    topic: Option<&str>,
    subject: Option<&str>,
    include_retired: bool,
) -> Result<Vec<MemoryDumpRow>, Error> {
    let Some(conn) = open_readonly_connection(path)? else {
        return Ok(Vec::new());
    };
    dump_memories_in_db(&conn, scope, limit, topic, subject, include_retired)
}

impl Session {
    /// Return a strictly read-only aggregate inventory of memories in this session's scope.
    pub fn inspect_inventory(&self) -> Result<MemoryInventory, Error> {
        inspect_inventory_in_db(&self.db, &self.scope)
    }

    /// Dump recent/matching memories in this session's scope strictly read-only.
    pub fn dump_memories(
        &self,
        limit: Option<usize>,
        topic: Option<&str>,
        subject: Option<&str>,
        include_retired: bool,
    ) -> Result<Vec<MemoryDumpRow>, Error> {
        dump_memories_in_db(&self.db, &self.scope, limit, topic, subject, include_retired)
    }
}
