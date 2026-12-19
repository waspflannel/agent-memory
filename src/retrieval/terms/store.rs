use super::{
    ActiveTermRule, ExceptionMatcher, MIN_OUTCOME_SUPPORT_ORIGINS, TermEvidence,
    TermEvidenceSource, TermException, TermRelationship, TermRelationshipStatus,
    canonical_term_pair, normalize_optional_note, normalize_term_phrase, split_match_words,
};
use crate::core::atom::{ATOM_VERSION, MemoryKind, Meta, Outcome, ProofLevel};
use crate::core::compiler::{ValidationError, resolve_effective_origin};
use crate::Error;
use rusqlite::{Connection, OptionalExtension, TransactionBehavior, params};
use std::collections::{HashMap, HashSet};

// ---------------------------------------------------------------------------
// SQLite persistence & authoritative source-of-truth operations
// ---------------------------------------------------------------------------

fn migrate_term_relationships_schema(db: &Connection) -> rusqlite::Result<()> {
    let mut stmt = db.prepare("PRAGMA table_info(term_relationships)")?;
    let cols: HashSet<String> = stmt
        .query_map([], |row| row.get::<_, String>(1))?
        .collect::<rusqlite::Result<_>>()?;
    drop(stmt);
    if !cols.contains("needs_inspection") {
        db.execute(
            "ALTER TABLE term_relationships ADD COLUMN needs_inspection INTEGER NOT NULL DEFAULT 0",
            [],
        )?;
    }
    if !cols.contains("inspection_reason") {
        db.execute(
            "ALTER TABLE term_relationships ADD COLUMN inspection_reason TEXT NOT NULL DEFAULT ''",
            [],
        )?;
    }
    Ok(())
}

pub(crate) fn init_term_tables(db: &Connection) -> rusqlite::Result<()> {
    db.execute_batch(
        "CREATE TABLE IF NOT EXISTS term_relationships (
            scope                   TEXT NOT NULL,
            term_a                  TEXT NOT NULL,
            term_b                  TEXT NOT NULL,
            confirmed_by_correction INTEGER NOT NULL DEFAULT 0,
            withdrawn               INTEGER NOT NULL DEFAULT 0,
            withdrawn_by            TEXT NOT NULL DEFAULT '',
            withdrawn_reason        TEXT NOT NULL DEFAULT '',
            needs_inspection        INTEGER NOT NULL DEFAULT 0,
            inspection_reason       TEXT NOT NULL DEFAULT '',
            updated_seq             INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (scope, term_a, term_b)
         ) STRICT;
         CREATE TABLE IF NOT EXISTS term_relationship_evidence (
            id               INTEGER PRIMARY KEY,
            scope            TEXT NOT NULL,
            term_a           TEXT NOT NULL,
            term_b           TEXT NOT NULL,
            source           TEXT NOT NULL,
            event_id         TEXT NOT NULL DEFAULT '',
            event_position   INTEGER,
            origin_id        TEXT NOT NULL,
            lineage_id       TEXT NOT NULL DEFAULT '',
            effective_origin TEXT NOT NULL,
            note             TEXT NOT NULL DEFAULT ''
         ) STRICT;
         CREATE TABLE IF NOT EXISTS term_relationship_exceptions (
            scope             TEXT NOT NULL,
            term_a            TEXT NOT NULL,
            term_b            TEXT NOT NULL,
            context           TEXT NOT NULL,
            reason            TEXT NOT NULL DEFAULT '',
            evidence_event_id TEXT NOT NULL DEFAULT '',
            origin_id         TEXT NOT NULL,
            lineage_id        TEXT NOT NULL DEFAULT '',
            PRIMARY KEY (scope, term_a, term_b, context)
         ) STRICT;
         CREATE TABLE IF NOT EXISTS term_relationship_flags (
            id               INTEGER PRIMARY KEY,
            scope            TEXT NOT NULL,
            term_a           TEXT NOT NULL,
            term_b           TEXT NOT NULL,
            decision_id      TEXT NOT NULL,
            memory_event_id  TEXT NOT NULL,
            outcome_event_id TEXT NOT NULL,
            origin_id        TEXT NOT NULL,
            lineage_id       TEXT NOT NULL DEFAULT '',
            effective_origin TEXT NOT NULL,
            reason           TEXT NOT NULL DEFAULT '',
            UNIQUE(scope, term_a, term_b, decision_id, memory_event_id)
         ) STRICT;
         CREATE INDEX IF NOT EXISTS term_rel_scope_active
             ON term_relationships(scope, withdrawn);
         CREATE INDEX IF NOT EXISTS term_rel_evidence_pair
             ON term_relationship_evidence(scope, term_a, term_b);
         CREATE INDEX IF NOT EXISTS term_rel_exceptions_pair
             ON term_relationship_exceptions(scope, term_a, term_b);
         CREATE INDEX IF NOT EXISTS term_rel_flags_pair
             ON term_relationship_flags(scope, term_a, term_b);",
    )?;
    migrate_term_relationships_schema(db)?;
    Ok(())
}

pub(crate) fn bump_scope_terms_version(conn: &Connection, scope: &str) -> rusqlite::Result<i64> {
    conn.execute(
        "INSERT INTO scope_index_state(scope, atoms_dirty, semantic_dirty, terms_version)
         VALUES (?1, 0, 0, 1)
         ON CONFLICT(scope) DO UPDATE SET terms_version = terms_version + 1",
        params![scope],
    )?;
    conn.query_row(
        "SELECT terms_version FROM scope_index_state WHERE scope = ?1",
        params![scope],
        |row| row.get(0),
    )
}

pub(crate) fn query_scope_terms_version(conn: &Connection, scope: &str) -> rusqlite::Result<i64> {
    let ver: Option<i64> = conn
        .prepare_cached("SELECT terms_version FROM scope_index_state WHERE scope = ?1")?
        .query_row(params![scope], |row| row.get(0))
        .optional()?;
    Ok(ver.unwrap_or(0))
}

fn resolve_evidence_event(
    conn: &Connection,
    scope: &str,
    event_id: &str,
    source: TermEvidenceSource,
) -> Result<(i64, String, Option<String>, String), Error> {
    let row: Option<(i64, String, String, String, i64)> = conn
        .prepare_cached(
            "SELECT position, author, origin_id, lineage_id, meta
             FROM events
             WHERE scope = ?1 AND event_id = ?2",
        )?
        .query_row(params![scope, event_id], |r| {
            Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?))
        })
        .optional()?;
    let Some((position, author, stored_origin, stored_lineage, meta_raw)) = row else {
        return Err(Error::UnknownTarget {
            target: event_id.to_owned(),
        });
    };

    if source == TermEvidenceSource::Outcome {
        let meta = Meta::unpack(meta_raw as u16).unwrap_or(Meta {
            version: ATOM_VERSION,
            kind: MemoryKind::Observation,
            outcome: Outcome::Unknown,
            proof: ProofLevel::Unverified,
            flags: 0,
        });
        if meta.outcome != Outcome::Worked {
            return Err(ValidationError::InvalidTermRelationship(format!(
                "evidence event {event_id:?} has outcome {:?} and cannot support positive outcome equivalence; expected 'worked'",
                meta.outcome.as_str()
            ))
            .into());
        }
        if meta.proof < ProofLevel::DirectObservation {
            return Err(ValidationError::InvalidTermRelationship(format!(
                "evidence event {event_id:?} has proof {:?} and cannot support positive outcome equivalence; expected 'direct_observation' or stronger",
                meta.proof.as_str()
            ))
            .into());
        }
    }

    let origin_id = if stored_origin.is_empty() {
        author.clone()
    } else {
        stored_origin
    };
    let effective = resolve_effective_origin(&author, &origin_id, &stored_lineage).to_owned();
    let lineage_opt = if stored_lineage.is_empty() {
        None
    } else {
        Some(stored_lineage)
    };
    Ok((position, origin_id, lineage_opt, effective))
}

fn load_relationship_in_conn(
    conn: &Connection,
    scope: &str,
    term_a: &str,
    term_b: &str,
) -> Result<Option<TermRelationship>, Error> {
    let base: Option<(i64, i64, String, String, i64, String)> = conn
        .prepare_cached(
            "SELECT confirmed_by_correction, withdrawn, withdrawn_by, withdrawn_reason,
                    needs_inspection, inspection_reason
             FROM term_relationships
             WHERE scope = ?1 AND term_a = ?2 AND term_b = ?3",
        )?
        .query_row(params![scope, term_a, term_b], |r| {
            Ok((
                r.get(0)?,
                r.get(1)?,
                r.get(2)?,
                r.get(3)?,
                r.get(4)?,
                r.get(5)?,
            ))
        })
        .optional()?;
    let Some((
        confirmed_by_corr_i,
        withdrawn_i,
        withdrawn_by_s,
        withdrawn_reason_s,
        needs_inspection_i,
        inspection_reason_s,
    )) = base
    else {
        return Ok(None);
    };

    let mut ev_stmt = conn.prepare_cached(
        "SELECT event_id, event_position, source, origin_id, lineage_id, effective_origin, note
         FROM term_relationship_evidence
         WHERE scope = ?1 AND term_a = ?2 AND term_b = ?3
         ORDER BY id ASC",
    )?;
    let mut distinct_origins: HashSet<String> = HashSet::new();
    let mut evidence = Vec::new();
    let mut ev_rows = ev_stmt.query(params![scope, term_a, term_b])?;
    while let Some(r) = ev_rows.next()? {
        let ev_id: String = r.get(0)?;
        let pos: Option<i64> = r.get(1)?;
        let src: String = r.get(2)?;
        let origin_id: String = r.get(3)?;
        let lineage_id: String = r.get(4)?;
        let eff_origin: String = r.get(5)?;
        let note: String = r.get(6)?;
        distinct_origins.insert(eff_origin);
        evidence.push(TermEvidence {
            event_id: (!ev_id.is_empty()).then_some(ev_id),
            position: pos,
            source: src,
            origin_id,
            lineage_id: (!lineage_id.is_empty()).then_some(lineage_id),
            note: (!note.is_empty()).then_some(note),
        });
    }
    drop(ev_rows);
    drop(ev_stmt);

    let mut ex_stmt = conn.prepare_cached(
        "SELECT context, reason, evidence_event_id, origin_id, lineage_id
         FROM term_relationship_exceptions
         WHERE scope = ?1 AND term_a = ?2 AND term_b = ?3
         ORDER BY context ASC",
    )?;
    let mut exceptions = Vec::new();
    let mut ex_rows = ex_stmt.query(params![scope, term_a, term_b])?;
    while let Some(r) = ex_rows.next()? {
        let context: String = r.get(0)?;
        let reason: String = r.get(1)?;
        let ev_id: String = r.get(2)?;
        let origin_id: String = r.get(3)?;
        let lineage_id: String = r.get(4)?;
        exceptions.push(TermException {
            context,
            reason: (!reason.is_empty()).then_some(reason),
            evidence_event_id: (!ev_id.is_empty()).then_some(ev_id),
            origin_id,
            lineage_id: (!lineage_id.is_empty()).then_some(lineage_id),
        });
    }
    drop(ex_rows);
    drop(ex_stmt);

    let (hurt_count, hurt_origins): (u32, u32) = conn
        .prepare_cached(
            "SELECT COUNT(*), COUNT(DISTINCT effective_origin)
             FROM term_relationship_flags
             WHERE scope = ?1 AND term_a = ?2 AND term_b = ?3",
        )?
        .query_row(params![scope, term_a, term_b], |r| {
            let total: i64 = r.get(0)?;
            let distinct: i64 = r.get(1)?;
            Ok((total.max(0) as u32, distinct.max(0) as u32))
        })?;

    let confirmed_by_correction = confirmed_by_corr_i != 0;
    let withdrawn = withdrawn_i != 0;
    let needs_inspection = needs_inspection_i != 0;
    let support = distinct_origins.len() as u32;
    let status = if withdrawn {
        TermRelationshipStatus::Withdrawn
    } else if confirmed_by_correction || support >= MIN_OUTCOME_SUPPORT_ORIGINS {
        TermRelationshipStatus::Confirmed
    } else {
        TermRelationshipStatus::Candidate
    };

    Ok(Some(TermRelationship {
        scope: scope.to_owned(),
        term_a: term_a.to_owned(),
        term_b: term_b.to_owned(),
        status: status.as_str().to_owned(),
        support,
        confirmed_by_correction,
        evidence,
        exceptions,
        withdrawn,
        withdrawn_by: (!withdrawn_by_s.is_empty()).then_some(withdrawn_by_s),
        withdrawn_reason: (!withdrawn_reason_s.is_empty()).then_some(withdrawn_reason_s),
        needs_inspection,
        inspection_reason: (!inspection_reason_s.is_empty()).then_some(inspection_reason_s),
        hurt_count,
        hurt_origins,
    }))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn learn_term_equivalence_in_db(
    db: &mut Connection,
    scope: &str,
    raw_a: &str,
    raw_b: &str,
    source: TermEvidenceSource,
    evidence_event_id: Option<&str>,
    note: Option<&str>,
    session_origin_id: &str,
    session_lineage_id: Option<&str>,
) -> Result<(TermRelationship, i64), Error> {
    let (term_a, term_b) = canonical_term_pair(raw_a, raw_b)?;
    let clean_note = normalize_optional_note("note", note)?;

    let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
    let (ev_id_str, ev_pos, origin_id, lineage_str, effective_origin) = match evidence_event_id {
        Some(raw_ev) if !raw_ev.trim().is_empty() => {
            let trimmed = raw_ev.trim();
            let (pos, orig, lin, eff) = resolve_evidence_event(&tx, scope, trimmed, source)?;
            (trimmed.to_owned(), Some(pos), orig, lin.unwrap_or_default(), eff)
        }
        _ => {
            if source == TermEvidenceSource::Outcome {
                return Err(ValidationError::InvalidTermRelationship(
                    "positive outcome term equivalence requires a linked evidence_event_id with a directly observed or stronger worked outcome".to_owned(),
                )
                .into());
            }
            let lin = session_lineage_id.unwrap_or("").to_owned();
            let eff = resolve_effective_origin(session_origin_id, session_origin_id, &lin).to_owned();
            (String::new(), None, session_origin_id.to_owned(), lin, eff)
        }
    };

    let new_ver = bump_scope_terms_version(&tx, scope)?;
    let is_correction = source == TermEvidenceSource::Correction;

    let existing: Option<(i64, i64)> = tx
        .prepare_cached(
            "SELECT confirmed_by_correction, withdrawn
             FROM term_relationships
             WHERE scope = ?1 AND term_a = ?2 AND term_b = ?3",
        )?
        .query_row(params![scope, term_a, term_b], |r| Ok((r.get(0)?, r.get(1)?)))
        .optional()?;

    match existing {
        None => {
            tx.execute(
                "INSERT INTO term_relationships(
                    scope, term_a, term_b, confirmed_by_correction, withdrawn,
                    withdrawn_by, withdrawn_reason, needs_inspection, inspection_reason, updated_seq
                 ) VALUES (?1, ?2, ?3, ?4, 0, '', '', 0, '', ?5)",
                params![scope, term_a, term_b, i64::from(is_correction), new_ver],
            )?;
        }
        Some((prev_corr, prev_withdrawn)) => {
            if is_correction {
                // Explicit host correction confirms, restores even a previously withdrawn pair,
                // and resolves any prior inspection flag.
                tx.execute(
                    "UPDATE term_relationships
                     SET confirmed_by_correction = 1,
                         withdrawn = 0,
                         withdrawn_by = '',
                         withdrawn_reason = '',
                         needs_inspection = 0,
                         inspection_reason = '',
                         updated_seq = ?4
                     WHERE scope = ?1 AND term_a = ?2 AND term_b = ?3",
                    params![scope, term_a, term_b, new_ver],
                )?;
            } else {
                // Passive outcome evidence updates updated_seq but never silently un-withdraws.
                tx.execute(
                    "UPDATE term_relationships
                     SET confirmed_by_correction = ?4,
                         withdrawn = ?5,
                         updated_seq = ?6
                     WHERE scope = ?1 AND term_a = ?2 AND term_b = ?3",
                    params![scope, term_a, term_b, prev_corr, prev_withdrawn, new_ver],
                )?;
            }
        }
    }

    // Deduplicate identical `(scope, term_a, term_b, source, event_id, effective_origin)` rows.
    let dup_exists: Option<i64> = tx
        .prepare_cached(
            "SELECT id FROM term_relationship_evidence
             WHERE scope = ?1 AND term_a = ?2 AND term_b = ?3
               AND source = ?4 AND event_id = ?5 AND effective_origin = ?6
             LIMIT 1",
        )?
        .query_row(
            params![scope, term_a, term_b, source.as_str(), ev_id_str, effective_origin],
            |r| r.get(0),
        )
        .optional()?;

    if dup_exists.is_none() {
        tx.execute(
            "INSERT INTO term_relationship_evidence(
                scope, term_a, term_b, source, event_id, event_position,
                origin_id, lineage_id, effective_origin, note
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
            params![
                scope,
                term_a,
                term_b,
                source.as_str(),
                ev_id_str,
                ev_pos,
                origin_id,
                lineage_str,
                effective_origin,
                clean_note
            ],
        )?;
    }

    let rel = load_relationship_in_conn(&tx, scope, &term_a, &term_b)?
        .expect("relationship inserted above");
    tx.commit()?;
    Ok((rel, new_ver))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn add_term_exception_in_db(
    db: &mut Connection,
    scope: &str,
    raw_a: &str,
    raw_b: &str,
    raw_context: &str,
    reason: Option<&str>,
    evidence_event_id: Option<&str>,
    session_origin_id: &str,
    session_lineage_id: Option<&str>,
) -> Result<(TermRelationship, i64), Error> {
    let (term_a, term_b) = canonical_term_pair(raw_a, raw_b)?;
    let context = normalize_term_phrase("exception context", raw_context)?;
    let clean_reason = normalize_optional_note("exception reason", reason)?;

    let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
    let exists: Option<i64> = tx
        .prepare_cached(
            "SELECT 1 FROM term_relationships
             WHERE scope = ?1 AND term_a = ?2 AND term_b = ?3",
        )?
        .query_row(params![scope, term_a, term_b], |r| r.get(0))
        .optional()?;
    if exists.is_none() {
        return Err(Error::UnknownTarget {
            target: format!("{term_a} == {term_b}"),
        });
    }

    let (ev_id_str, origin_id, lineage_str) = match evidence_event_id {
        Some(raw_ev) if !raw_ev.trim().is_empty() => {
            let trimmed = raw_ev.trim();
            let (_, orig, lin, _) =
                resolve_evidence_event(&tx, scope, trimmed, TermEvidenceSource::Correction)?;
            (trimmed.to_owned(), orig, lin.unwrap_or_default())
        }
        _ => (
            String::new(),
            session_origin_id.to_owned(),
            session_lineage_id.unwrap_or("").to_owned(),
        ),
    };

    let new_ver = bump_scope_terms_version(&tx, scope)?;
    tx.execute(
        "INSERT INTO term_relationship_exceptions(
            scope, term_a, term_b, context, reason, evidence_event_id, origin_id, lineage_id
         ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
         ON CONFLICT(scope, term_a, term_b, context) DO UPDATE SET
            reason = excluded.reason,
            evidence_event_id = excluded.evidence_event_id,
            origin_id = excluded.origin_id,
            lineage_id = excluded.lineage_id",
        params![
            scope,
            term_a,
            term_b,
            context,
            clean_reason,
            ev_id_str,
            origin_id,
            lineage_str
        ],
    )?;
    tx.execute(
        "UPDATE term_relationships SET updated_seq = ?4
         WHERE scope = ?1 AND term_a = ?2 AND term_b = ?3",
        params![scope, term_a, term_b, new_ver],
    )?;

    let rel = load_relationship_in_conn(&tx, scope, &term_a, &term_b)?
        .expect("relationship existence verified above");
    tx.commit()?;
    Ok((rel, new_ver))
}

pub(crate) fn remove_term_exception_in_db(
    db: &mut Connection,
    scope: &str,
    raw_a: &str,
    raw_b: &str,
    raw_context: &str,
) -> Result<(TermRelationship, i64), Error> {
    let (term_a, term_b) = canonical_term_pair(raw_a, raw_b)?;
    let context = normalize_term_phrase("exception context", raw_context)?;

    let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
    let exists: Option<i64> = tx
        .prepare_cached(
            "SELECT 1 FROM term_relationships
             WHERE scope = ?1 AND term_a = ?2 AND term_b = ?3",
        )?
        .query_row(params![scope, term_a, term_b], |r| r.get(0))
        .optional()?;
    if exists.is_none() {
        return Err(Error::UnknownTarget {
            target: format!("{term_a} == {term_b}"),
        });
    }

    let new_ver = bump_scope_terms_version(&tx, scope)?;
    tx.execute(
        "DELETE FROM term_relationship_exceptions
         WHERE scope = ?1 AND term_a = ?2 AND term_b = ?3 AND context = ?4",
        params![scope, term_a, term_b, context],
    )?;
    tx.execute(
        "UPDATE term_relationships SET updated_seq = ?4
         WHERE scope = ?1 AND term_a = ?2 AND term_b = ?3",
        params![scope, term_a, term_b, new_ver],
    )?;

    let rel = load_relationship_in_conn(&tx, scope, &term_a, &term_b)?
        .expect("relationship existence verified above");
    tx.commit()?;
    Ok((rel, new_ver))
}

pub(crate) fn withdraw_term_equivalence_in_db(
    db: &mut Connection,
    scope: &str,
    raw_a: &str,
    raw_b: &str,
    reason: Option<&str>,
    withdrawn_by: &str,
) -> Result<(TermRelationship, i64), Error> {
    let (term_a, term_b) = canonical_term_pair(raw_a, raw_b)?;
    let clean_reason = normalize_optional_note("withdraw reason", reason)?;

    let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
    let exists: Option<i64> = tx
        .prepare_cached(
            "SELECT 1 FROM term_relationships
             WHERE scope = ?1 AND term_a = ?2 AND term_b = ?3",
        )?
        .query_row(params![scope, term_a, term_b], |r| r.get(0))
        .optional()?;
    if exists.is_none() {
        return Err(Error::UnknownTarget {
            target: format!("{term_a} == {term_b}"),
        });
    }

    let new_ver = bump_scope_terms_version(&tx, scope)?;
    tx.execute(
        "UPDATE term_relationships
         SET withdrawn = 1,
             withdrawn_by = ?4,
             withdrawn_reason = ?5,
             needs_inspection = 0,
             inspection_reason = '',
             updated_seq = ?6
         WHERE scope = ?1 AND term_a = ?2 AND term_b = ?3",
        params![scope, term_a, term_b, withdrawn_by, clean_reason, new_ver],
    )?;

    let rel = load_relationship_in_conn(&tx, scope, &term_a, &term_b)?
        .expect("relationship existence verified above");
    tx.commit()?;
    Ok((rel, new_ver))
}

pub(crate) fn get_term_equivalence_in_db(
    db: &Connection,
    scope: &str,
    raw_a: &str,
    raw_b: &str,
) -> Result<Option<TermRelationship>, Error> {
    let (term_a, term_b) = canonical_term_pair(raw_a, raw_b)?;
    load_relationship_in_conn(db, scope, &term_a, &term_b)
}

pub(crate) fn list_term_equivalences_in_db(
    db: &Connection,
    scope: &str,
    include_candidates: bool,
    include_withdrawn: bool,
    flagged_only: bool,
) -> Result<Vec<TermRelationship>, Error> {
    let mut stmt = db.prepare_cached(
        "SELECT term_a, term_b
         FROM term_relationships
         WHERE scope = ?1
         ORDER BY term_a ASC, term_b ASC",
    )?;
    let pairs: Vec<(String, String)> = stmt
        .query_map(params![scope], |r| Ok((r.get(0)?, r.get(1)?)))?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    drop(stmt);

    let mut out = Vec::with_capacity(pairs.len());
    for (term_a, term_b) in pairs {
        if let Some(rel) = load_relationship_in_conn(db, scope, &term_a, &term_b)? {
            let keep_status = match rel.status.as_str() {
                "confirmed" => true,
                "candidate" => include_candidates,
                "withdrawn" => include_withdrawn,
                _ => false,
            };
            if keep_status && (!flagged_only || rel.needs_inspection) {
                out.push(rel);
            }
        }
    }
    Ok(out)
}

/// Load only the active, non-withdrawn, confirmed term relationships for a scope
/// into compact in-memory `ActiveTermRule`s for query expansion.
pub(crate) fn load_active_term_rules(
    db: &Connection,
    scope: &str,
) -> Result<Vec<ActiveTermRule>, Error> {
    let mut rel_stmt = db.prepare_cached(
        "SELECT term_a, term_b, confirmed_by_correction
         FROM term_relationships
         WHERE scope = ?1 AND withdrawn = 0
         ORDER BY term_a ASC, term_b ASC",
    )?;
    let active_pairs: Vec<(String, String, bool)> = rel_stmt
        .query_map(params![scope], |r| {
            let a: String = r.get(0)?;
            let b: String = r.get(1)?;
            let corr: i64 = r.get(2)?;
            Ok((a, b, corr != 0))
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    drop(rel_stmt);

    if active_pairs.is_empty() {
        return Ok(Vec::new());
    }

    // Count distinct effective origins per pair in one scope query.
    let mut sup_stmt = db.prepare_cached(
        "SELECT term_a, term_b, COUNT(DISTINCT effective_origin)
         FROM term_relationship_evidence
         WHERE scope = ?1
         GROUP BY term_a, term_b",
    )?;
    let mut support_map: HashMap<(String, String), u32> = HashMap::new();
    let mut sup_rows = sup_stmt.query(params![scope])?;
    while let Some(r) = sup_rows.next()? {
        let a: String = r.get(0)?;
        let b: String = r.get(1)?;
        let cnt: i64 = r.get(2)?;
        support_map.insert((a, b), cnt.max(0) as u32);
    }
    drop(sup_rows);
    drop(sup_stmt);

    // Load all exceptions for the scope in one query.
    let mut ex_stmt = db.prepare_cached(
        "SELECT term_a, term_b, context
         FROM term_relationship_exceptions
         WHERE scope = ?1",
    )?;
    let mut exc_map: HashMap<(String, String), Vec<ExceptionMatcher>> = HashMap::new();
    let mut ex_rows = ex_stmt.query(params![scope])?;
    while let Some(r) = ex_rows.next()? {
        let a: String = r.get(0)?;
        let b: String = r.get(1)?;
        let ctx: String = r.get(2)?;
        let words = split_match_words(&ctx);
        exc_map
            .entry((a, b))
            .or_default()
            .push(ExceptionMatcher { raw: ctx, words });
    }
    drop(ex_rows);
    drop(ex_stmt);

    let mut rules = Vec::new();
    for (term_a, term_b, confirmed_by_correction) in active_pairs {
        let support = support_map
            .get(&(term_a.clone(), term_b.clone()))
            .copied()
            .unwrap_or(0);
        if !confirmed_by_correction && support < MIN_OUTCOME_SUPPORT_ORIGINS {
            continue;
        }
        let exceptions = exc_map
            .remove(&(term_a.clone(), term_b.clone()))
            .unwrap_or_default();
        let term_a_words = split_match_words(&term_a);
        let term_b_words = split_match_words(&term_b);
        if term_a_words.is_empty() || term_b_words.is_empty() {
            continue;
        }
        rules.push(ActiveTermRule {
            term_a_words,
            term_b_words,
            term_a,
            term_b,
            exception_contexts: exceptions,
        });
    }
    Ok(rules)
}

