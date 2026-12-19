//! Append-only, scoped outcome feedback recording whether a retrieved memory
//! helped, hurt, was irrelevant, or was inconclusive for a subsequent decision.
//!
//! Strictly domain-agnostic and offline. SQLite is the sole source of truth for
//! feedback records, and usefulness aggregates are reconstructed directly from
//! feedback rows without modifying the 48-byte atom or retrieval ranking.

use crate::Error;
use crate::core::atom::Meta;
use crate::core::compiler::{
    ValidationError, resolve_effective_origin, validate_decision_id, validate_event_id,
    validate_slug,
};
use crate::retrieval::constraints::{
    extract_constraint, parse_constraint_json, serialize_constraint_json,
    validate_and_normalize_constraint,
};
use crate::storage::{normalize_stored_origin, unpack_meta};
use crate::retrieval::terms::{
    AutoTermOutcome, RetrievalAttribution, StoredEventForLearning, auto_learn_from_helped_in_tx,
    flag_terms_from_hurt_in_tx,
};
use rusqlite::{Connection, OptionalExtension, TransactionBehavior, params};
use std::collections::HashSet;

pub const MAX_FEEDBACK_NOTE_LEN: usize = 512;

/// Minimum number of independent effective origins required by the future
/// bounded usefulness tie-breaker (designed for later opt-in, not enabled).
pub const MIN_USEFULNESS_TIEBREAK_ORIGINS: u32 = 2;

/// Host-supplied verdict recording how a retrieved memory affected a later decision.
///
/// Kept intentionally distinct from the original event's `Outcome` (`worked` / `failed`):
/// a historically successful procedure can be irrelevant or harmful in a different decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FeedbackVerdict {
    /// The memory contributed to a successful decision.
    Helped,
    /// Applying the memory contributed to a failure.
    Hurt,
    /// The agent evaluated the memory and found it inapplicable.
    Irrelevant,
    /// The observed outcome could not establish usefulness.
    Inconclusive,
}

impl FeedbackVerdict {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Helped => "helped",
            Self::Hurt => "hurt",
            Self::Irrelevant => "irrelevant",
            Self::Inconclusive => "inconclusive",
        }
    }

    pub fn from_str_name(raw: &str) -> Result<Self, ValidationError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "helped" => Ok(Self::Helped),
            "hurt" => Ok(Self::Hurt),
            "irrelevant" => Ok(Self::Irrelevant),
            "inconclusive" => Ok(Self::Inconclusive),
            _ => Err(ValidationError::InvalidFeedbackVerdict {
                value: raw.to_owned(),
            }),
        }
    }
}

/// Host-facing request for `Session::record_feedback(...)`.
#[derive(Debug, Clone)]
pub struct FeedbackRequest<'a> {
    pub decision_id: &'a str,
    pub memory_event_id: &'a str,
    pub outcome_event_id: &'a str,
    pub verdict: FeedbackVerdict,
    pub note: Option<&'a str>,
    pub attribution: Option<&'a RetrievalAttribution>,
}

/// Durable append-only outcome feedback record linking a decision, the retrieved
/// memory event, the subsequent observed outcome event, and the outcome's origin/lineage.
#[cfg_attr(
    feature = "python",
    pyo3::pyclass(frozen, get_all, module = "cortex_memory")
)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FeedbackRecord {
    pub id: i64,
    pub scope: String,
    pub decision_id: String,
    pub memory_event_id: String,
    pub memory_position: i64,
    pub outcome_event_id: String,
    pub outcome_position: i64,
    pub verdict: String,
    pub origin_id: String,
    pub lineage_id: Option<String>,
    pub effective_origin: String,
    pub note: Option<String>,
    pub term_learning: Option<AutoTermOutcome>,
}

/// Reconstructed feedback counts and independent-origin counts derived purely
/// from append-only `outcome_feedback` rows in SQLite.
#[cfg_attr(
    feature = "python",
    pyo3::pyclass(frozen, get_all, module = "cortex_memory")
)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FeedbackSummary {
    pub scope: String,
    pub memory_event_id: Option<String>,
    pub helped: u32,
    pub hurt: u32,
    pub irrelevant: u32,
    pub inconclusive: u32,
    pub total: u32,
    pub helped_origins: u32,
    pub hurt_origins: u32,
    pub distinct_origins: u32,
}

impl FeedbackSummary {
    /// Reconstruct a `FeedbackSummary` entirely from append-only `FeedbackRecord`s.
    pub fn from_records(
        scope: &str,
        memory_event_id: Option<&str>,
        records: &[FeedbackRecord],
    ) -> Self {
        let mut helped = 0u32;
        let mut hurt = 0u32;
        let mut irrelevant = 0u32;
        let mut inconclusive = 0u32;
        let mut helped_origin_set: HashSet<&str> = HashSet::new();
        let mut hurt_origin_set: HashSet<&str> = HashSet::new();
        let mut all_origin_set: HashSet<&str> = HashSet::new();

        for rec in records {
            all_origin_set.insert(rec.effective_origin.as_str());
            match rec.verdict.as_str() {
                "helped" => {
                    helped += 1;
                    helped_origin_set.insert(rec.effective_origin.as_str());
                }
                "hurt" => {
                    hurt += 1;
                    hurt_origin_set.insert(rec.effective_origin.as_str());
                }
                "irrelevant" => {
                    irrelevant += 1;
                }
                "inconclusive" => {
                    inconclusive += 1;
                }
                _ => {}
            }
        }

        Self {
            scope: scope.to_owned(),
            memory_event_id: memory_event_id.map(str::to_owned),
            helped,
            hurt,
            irrelevant,
            inconclusive,
            total: records.len() as u32,
            helped_origins: helped_origin_set.len() as u32,
            hurt_origins: hurt_origin_set.len() as u32,
            distinct_origins: all_origin_set.len() as u32,
        }
    }
}

fn normalize_feedback_note(raw: Option<&str>) -> Result<String, ValidationError> {
    let Some(s) = raw else {
        return Ok(String::new());
    };
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Ok(String::new());
    }
    if trimmed.len() > MAX_FEEDBACK_NOTE_LEN {
        return Err(ValidationError::InvalidFeedback(format!(
            "note exceeds maximum length of {MAX_FEEDBACK_NOTE_LEN} bytes"
        )));
    }
    if trimmed.chars().any(char::is_control) {
        return Err(ValidationError::InvalidFeedback(
            "note must not contain control characters".to_owned(),
        ));
    }
    Ok(trimmed.to_owned())
}

fn read_feedback_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<FeedbackRecord> {
    let lineage_raw: String = row.get("lineage_id")?;
    let note_raw: String = row.get("note")?;
    Ok(FeedbackRecord {
        id: row.get("id")?,
        scope: row.get("scope")?,
        decision_id: row.get("decision_id")?,
        memory_event_id: row.get("memory_event_id")?,
        memory_position: row.get("memory_position")?,
        outcome_event_id: row.get("outcome_event_id")?,
        outcome_position: row.get("outcome_position")?,
        verdict: row.get("verdict")?,
        origin_id: row.get("origin_id")?,
        lineage_id: (!lineage_raw.is_empty()).then_some(lineage_raw),
        effective_origin: row.get("effective_origin")?,
        note: (!note_raw.is_empty()).then_some(note_raw),
        term_learning: None,
    })
}

/// Initialize or migrate the append-only `outcome_feedback` table and its indexes in place.
pub(crate) fn init_feedback_tables(db: &Connection) -> rusqlite::Result<()> {
    db.execute_batch(
        "CREATE TABLE IF NOT EXISTS outcome_feedback (
            id               INTEGER PRIMARY KEY,
            scope            TEXT NOT NULL,
            decision_id      TEXT NOT NULL,
            memory_event_id  TEXT NOT NULL,
            memory_position  INTEGER NOT NULL,
            outcome_event_id TEXT NOT NULL,
            outcome_position INTEGER NOT NULL,
            verdict          TEXT NOT NULL
                CHECK(verdict IN ('helped', 'hurt', 'irrelevant', 'inconclusive')),
            origin_id        TEXT NOT NULL,
            lineage_id       TEXT NOT NULL DEFAULT '',
            effective_origin TEXT NOT NULL,
            note             TEXT NOT NULL DEFAULT '',
            UNIQUE(scope, decision_id, memory_event_id)
         ) STRICT;
         CREATE INDEX IF NOT EXISTS outcome_feedback_memory
             ON outcome_feedback(scope, memory_event_id, id);
         CREATE INDEX IF NOT EXISTS outcome_feedback_outcome
             ON outcome_feedback(scope, outcome_event_id, id);
         CREATE INDEX IF NOT EXISTS outcome_feedback_decision
             ON outcome_feedback(scope, decision_id, id);
         CREATE INDEX IF NOT EXISTS outcome_feedback_verdict
             ON outcome_feedback(scope, verdict, id);
         CREATE TABLE IF NOT EXISTS outcome_feedback_attributions (
             feedback_id      INTEGER PRIMARY KEY,
             scope            TEXT NOT NULL,
             decision_id      TEXT NOT NULL,
             memory_event_id  TEXT NOT NULL,
             attribution_json TEXT NOT NULL,
             UNIQUE(scope, decision_id, memory_event_id)
         ) STRICT;",
    )?;
    Ok(())
}

fn lookup_memory_event_for_feedback(
    conn: &Connection,
    scope: &str,
    event_id: &str,
) -> Result<(i64, StoredEventForLearning), Error> {
    let row: Option<(i64, i64, String, String, String, String, String, String)> = conn
        .prepare_cached(
            "SELECT position, meta, topic, subject, situation, action, text, constraint_json
             FROM events
             WHERE scope = ?1 AND event_id = ?2",
        )?
        .query_row(params![scope, event_id], |r| {
            Ok((
                r.get(0)?,
                r.get(1)?,
                r.get(2)?,
                r.get(3)?,
                r.get(4)?,
                r.get(5)?,
                r.get(6)?,
                r.get(7)?,
            ))
        })
        .optional()?;
    let Some((position, meta_raw, topic, subject, situation, action, text, constraint_json)) = row
    else {
        return Err(Error::UnknownTarget {
            target: event_id.to_owned(),
        });
    };
    let constraint = if !constraint_json.is_empty() {
        parse_constraint_json(&constraint_json)
            .unwrap_or_else(|| extract_constraint(&situation, &action, &text))
    } else {
        extract_constraint(&situation, &action, &text)
    };
    Ok((
        position,
        StoredEventForLearning {
            meta: unpack_meta(meta_raw),
            topic,
            subject,
            situation,
            action,
            text,
            constraint,
        },
    ))
}

fn lookup_outcome_event_origin(
    conn: &Connection,
    scope: &str,
    event_id: &str,
) -> Result<(i64, String, Option<String>, String, Meta), Error> {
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
    let (origin_id, lineage_id) = normalize_stored_origin(&author, stored_origin, stored_lineage);
    let effective_origin = resolve_effective_origin(
        &author,
        &origin_id,
        lineage_id.as_deref().unwrap_or(""),
    )
    .to_owned();
    Ok((
        position,
        origin_id,
        lineage_id,
        effective_origin,
        unpack_meta(meta_raw),
    ))
}

fn validate_attribution_against_memory(
    attr: &RetrievalAttribution,
    mem: &StoredEventForLearning,
) -> Result<(), ValidationError> {
    if let Some(raw_topic) = attr
        .memory_topic
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let norm = validate_slug("topic", raw_topic).map_err(|_| {
            ValidationError::InvalidFeedback(format!(
                "attribution.memory_topic {raw_topic:?} is invalid"
            ))
        })?;
        if mem.topic.is_empty() || norm != mem.topic {
            return Err(ValidationError::InvalidFeedback(format!(
                "attribution.memory_topic {raw_topic:?} does not match stored memory topic {:?}",
                mem.topic
            )));
        }
    }

    if let Some(raw_subject) = attr
        .memory_subject
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let norm = validate_slug("subject", raw_subject).map_err(|_| {
            ValidationError::InvalidFeedback(format!(
                "attribution.memory_subject {raw_subject:?} is invalid"
            ))
        })?;
        if mem.subject.is_empty() || norm != mem.subject {
            return Err(ValidationError::InvalidFeedback(format!(
                "attribution.memory_subject {raw_subject:?} does not match stored memory subject {:?}",
                mem.subject
            )));
        }
    }

    let attr_sit = attr.memory_situation.trim();
    if !attr_sit.is_empty() {
        let stored_sit = if !mem.situation.trim().is_empty() {
            mem.situation.trim()
        } else {
            mem.text.trim()
        };
        if attr_sit != stored_sit {
            return Err(ValidationError::InvalidFeedback(format!(
                "attribution.memory_situation {attr_sit:?} does not match stored memory wording {stored_sit:?}"
            )));
        }
    }

    let attr_act = attr.memory_action.trim();
    if !attr_act.is_empty() {
        let stored_act = mem.action.trim();
        if attr_act != stored_act {
            return Err(ValidationError::InvalidFeedback(format!(
                "attribution.memory_action {attr_act:?} does not match stored memory action {stored_act:?}"
            )));
        }
    }

    if let Some(c) = attr.memory_constraint.as_ref().filter(|c| !c.is_empty()) {
        let norm = validate_and_normalize_constraint(c).map_err(ValidationError::InvalidFeedback)?;
        if norm.operation != mem.constraint.operation
            || norm.property != mem.constraint.property
            || norm.direction != mem.constraint.direction
            || norm.polarity != mem.constraint.polarity
            || norm.numeric != mem.constraint.numeric
        {
            return Err(ValidationError::InvalidFeedback(
                "attribution.memory_constraint does not match stored memory constraint".to_owned(),
            ));
        }
    }

    Ok(())
}

fn push_json_escaped(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => {
                use std::fmt::Write;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn canonical_attribution_json(attr: &RetrievalAttribution) -> String {
    let mut out = String::with_capacity(256);
    out.push('{');
    out.push_str("\"qt\":");
    push_json_escaped(&mut out, attr.query_text.trim());
    out.push_str(",\"qtop\":");
    push_json_escaped(
        &mut out,
        attr.query_topic.as_deref().map(str::trim).unwrap_or(""),
    );
    out.push_str(",\"qsub\":");
    push_json_escaped(
        &mut out,
        attr.query_subject.as_deref().map(str::trim).unwrap_or(""),
    );
    out.push_str(",\"qsit\":");
    push_json_escaped(&mut out, attr.query_situation.trim());
    out.push_str(",\"qact\":");
    push_json_escaped(&mut out, attr.query_action.trim());
    out.push_str(",\"mk\":");
    push_json_escaped(
        &mut out,
        attr.match_kind.as_deref().map(str::trim).unwrap_or(""),
    );
    out.push_str(",\"terms\":[");
    for (idx, (a, b)) in attr.applied_terms.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push('[');
        push_json_escaped(&mut out, a.trim());
        out.push(',');
        push_json_escaped(&mut out, b.trim());
        out.push(']');
    }
    out.push_str("],\"qc\":");
    let qc = attr
        .query_constraint
        .as_ref()
        .filter(|c| !c.is_empty())
        .map(serialize_constraint_json)
        .unwrap_or_default();
    push_json_escaped(&mut out, &qc);
    out.push('}');
    out
}

#[allow(clippy::too_many_arguments)]
fn apply_feedback_attribution_in_tx(
    tx: &rusqlite::Transaction<'_>,
    scope: &str,
    decision_id: &str,
    memory_event_id: &str,
    outcome_event_id: &str,
    outcome_position: i64,
    outcome_meta: Meta,
    verdict: FeedbackVerdict,
    origin_id: &str,
    lineage_id: Option<&str>,
    effective_origin: &str,
    clean_note: &str,
    mem_for_learning: &StoredEventForLearning,
    attr: &RetrievalAttribution,
) -> Result<(AutoTermOutcome, Option<i64>), Error> {
    match verdict {
        FeedbackVerdict::Helped => {
            let (outcome, ver) = auto_learn_from_helped_in_tx(
                tx,
                scope,
                decision_id,
                memory_event_id,
                outcome_event_id,
                outcome_position,
                outcome_meta,
                origin_id,
                lineage_id,
                effective_origin,
                mem_for_learning,
                attr,
            )?;
            Ok((outcome, ver))
        }
        FeedbackVerdict::Hurt => {
            let outcome = flag_terms_from_hurt_in_tx(
                tx,
                scope,
                decision_id,
                memory_event_id,
                outcome_event_id,
                origin_id,
                lineage_id,
                effective_origin,
                clean_note,
                mem_for_learning,
                attr,
            )?;
            Ok((outcome, None))
        }
        FeedbackVerdict::Irrelevant | FeedbackVerdict::Inconclusive => {
            Ok((AutoTermOutcome::none("verdict_not_learning"), None))
        }
    }
}

/// Durably append an outcome feedback record inside an `IMMEDIATE` transaction.
///
/// Repeated submissions for the same `(scope, decision_id, memory_event_id)` with
/// identical `(outcome_event_id, verdict, note)` return the existing record
/// idempotently without writing a duplicate row. Conflicting resubmissions fail
/// with `Error::FeedbackConflict` to preserve append-only integrity.
///
/// When `req.attribution` is provided:
/// - `Helped` evaluates automatic scoped synonym learning against the linked
///   outcome and memory events and returns `Some(new_terms_version)` whenever
///   a confirmed relationship was activated/updated.
/// - `Hurt` flags any existing non-withdrawn term relationships involved in
///   the retrieval for host inspection.
pub(crate) fn record_feedback_in_db(
    db: &mut Connection,
    scope: &str,
    req: &FeedbackRequest<'_>,
) -> Result<(FeedbackRecord, Option<i64>), Error> {
    let decision_id = validate_decision_id(req.decision_id)?;
    validate_event_id(req.memory_event_id)?;
    validate_event_id(req.outcome_event_id)?;
    let clean_note = normalize_feedback_note(req.note)?;
    if req.memory_event_id == req.outcome_event_id {
        return Err(ValidationError::InvalidFeedback(
            "memory_event_id and outcome_event_id must be distinct".to_owned(),
        )
        .into());
    }
    if let Some(attr) = req.attribution {
        if let Some(attr_mem_id) = attr
            .memory_event_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            if attr_mem_id != req.memory_event_id {
                return Err(ValidationError::InvalidFeedback(format!(
                    "attribution.memory_event_id {attr_mem_id:?} does not match memory_event_id {:?}",
                    req.memory_event_id
                ))
                .into());
            }
        }
    }

    let verdict_str = req.verdict.as_str();
    let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;

    let (memory_position, mem_for_learning) =
        lookup_memory_event_for_feedback(&tx, scope, req.memory_event_id)?;
    if let Some(attr) = req.attribution {
        validate_attribution_against_memory(attr, &mem_for_learning)?;
    }
    let (outcome_position, origin_id, lineage_id, effective_origin, outcome_meta) =
        lookup_outcome_event_origin(&tx, scope, req.outcome_event_id)?;

    if outcome_position <= memory_position {
        return Err(ValidationError::InvalidFeedback(format!(
            "outcome_event_id {:?} (position {outcome_position}) must be committed after memory_event_id {:?} (position {memory_position})",
            req.outcome_event_id, req.memory_event_id
        ))
        .into());
    }

    let existing: Option<FeedbackRecord> = tx
        .prepare_cached(
            "SELECT id, scope, decision_id, memory_event_id, memory_position,
                    outcome_event_id, outcome_position, verdict,
                    origin_id, lineage_id, effective_origin, note
             FROM outcome_feedback
             WHERE scope = ?1 AND decision_id = ?2 AND memory_event_id = ?3",
        )?
        .query_row(
            params![scope, decision_id, req.memory_event_id],
            read_feedback_row,
        )
        .optional()?;

    if let Some(mut record) = existing {
        let same_note = record.note.as_deref().unwrap_or("") == clean_note;
        if record.outcome_event_id == req.outcome_event_id
            && record.verdict == verdict_str
            && same_note
        {
            if let Some(attr) = req.attribution {
                let attr_json = canonical_attribution_json(attr);
                let existing_attr: Option<String> = tx
                    .prepare_cached(
                        "SELECT attribution_json
                         FROM outcome_feedback_attributions
                         WHERE feedback_id = ?1",
                    )?
                    .query_row(params![record.id], |r| r.get(0))
                    .optional()?;
                match existing_attr {
                    Some(prev_json) if prev_json == attr_json => {
                        tx.commit()?;
                        return Ok((record, None));
                    }
                    Some(_) => {
                        return Err(Error::FeedbackConflict {
                            decision_id,
                            memory_event_id: req.memory_event_id.to_owned(),
                        });
                    }
                    None => {
                        tx.prepare_cached(
                            "INSERT INTO outcome_feedback_attributions(
                                feedback_id, scope, decision_id, memory_event_id, attribution_json
                             ) VALUES (?1, ?2, ?3, ?4, ?5)",
                        )?
                        .execute(params![
                            record.id,
                            scope,
                            decision_id,
                            req.memory_event_id,
                            attr_json,
                        ])?;
                        let (outcome, ver) = apply_feedback_attribution_in_tx(
                            &tx,
                            scope,
                            &decision_id,
                            req.memory_event_id,
                            req.outcome_event_id,
                            outcome_position,
                            outcome_meta,
                            req.verdict,
                            &origin_id,
                            lineage_id.as_deref(),
                            &effective_origin,
                            &clean_note,
                            &mem_for_learning,
                            attr,
                        )?;
                        record.term_learning = Some(outcome);
                        tx.commit()?;
                        return Ok((record, ver));
                    }
                }
            }
            tx.commit()?;
            return Ok((record, None));
        }
        return Err(Error::FeedbackConflict {
            decision_id,
            memory_event_id: req.memory_event_id.to_owned(),
        });
    }

    let lineage_str = lineage_id.as_deref().unwrap_or("");
    tx.prepare_cached(
        "INSERT INTO outcome_feedback(
            scope, decision_id, memory_event_id, memory_position,
            outcome_event_id, outcome_position, verdict,
            origin_id, lineage_id, effective_origin, note
         ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
    )?
    .execute(params![
        scope,
        decision_id,
        req.memory_event_id,
        memory_position,
        req.outcome_event_id,
        outcome_position,
        verdict_str,
        origin_id,
        lineage_str,
        effective_origin,
        clean_note,
    ])?;
    let id = tx.last_insert_rowid();

    let (term_learning, new_terms_ver) = if let Some(attr) = req.attribution {
        let attr_json = canonical_attribution_json(attr);
        tx.prepare_cached(
            "INSERT INTO outcome_feedback_attributions(
                feedback_id, scope, decision_id, memory_event_id, attribution_json
             ) VALUES (?1, ?2, ?3, ?4, ?5)",
        )?
        .execute(params![
            id,
            scope,
            decision_id,
            req.memory_event_id,
            attr_json,
        ])?;
        let (outcome, ver) = apply_feedback_attribution_in_tx(
            &tx,
            scope,
            &decision_id,
            req.memory_event_id,
            req.outcome_event_id,
            outcome_position,
            outcome_meta,
            req.verdict,
            &origin_id,
            lineage_id.as_deref(),
            &effective_origin,
            &clean_note,
            &mem_for_learning,
            attr,
        )?;
        (Some(outcome), ver)
    } else {
        (None, None)
    };

    tx.commit()?;

    Ok((
        FeedbackRecord {
            id,
            scope: scope.to_owned(),
            decision_id,
            memory_event_id: req.memory_event_id.to_owned(),
            memory_position,
            outcome_event_id: req.outcome_event_id.to_owned(),
            outcome_position,
            verdict: verdict_str.to_owned(),
            origin_id,
            lineage_id,
            effective_origin,
            note: (!clean_note.is_empty()).then_some(clean_note),
            term_learning,
        },
        new_terms_ver,
    ))
}

/// Query append-only feedback records in `scope`, optionally filtered by
/// `memory_event_id`, `decision_id`, `outcome_event_id`, and/or `verdict`.
pub(crate) fn list_feedback_in_db(
    db: &Connection,
    scope: &str,
    memory_event_id: Option<&str>,
    decision_id: Option<&str>,
    outcome_event_id: Option<&str>,
    verdict: Option<FeedbackVerdict>,
) -> Result<Vec<FeedbackRecord>, Error> {
    if let Some(mid) = memory_event_id {
        validate_event_id(mid)?;
    }
    if let Some(did) = decision_id {
        validate_decision_id(did)?;
    }
    if let Some(oid) = outcome_event_id {
        validate_event_id(oid)?;
    }

    let verdict_str = verdict.map(FeedbackVerdict::as_str);
    let mut stmt = db.prepare_cached(
        "SELECT id, scope, decision_id, memory_event_id, memory_position,
                outcome_event_id, outcome_position, verdict,
                origin_id, lineage_id, effective_origin, note
         FROM outcome_feedback
         WHERE scope = ?1
           AND (?2 IS NULL OR memory_event_id = ?2)
           AND (?3 IS NULL OR decision_id = ?3)
           AND (?4 IS NULL OR outcome_event_id = ?4)
           AND (?5 IS NULL OR verdict = ?5)
         ORDER BY id ASC",
    )?;
    let rows = stmt.query_map(
        params![scope, memory_event_id, decision_id, outcome_event_id, verdict_str],
        read_feedback_row,
    )?;
    Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
}

/// Reconstruct verdict and independent-origin counts for either one memory
/// (`memory_event_id = Some(...)`) or the entire scope (`memory_event_id = None`).
pub(crate) fn summarize_feedback_in_db(
    db: &Connection,
    scope: &str,
    memory_event_id: Option<&str>,
) -> Result<FeedbackSummary, Error> {
    let records = list_feedback_in_db(db, scope, memory_event_id, None, None, None)?;
    Ok(FeedbackSummary::from_records(
        scope,
        memory_event_id,
        &records,
    ))
}
