//! Scoped, reversible learned term relationships (equivalences / synonyms)
//! with independent-origin support counting, evidence references, exceptions,
//! withdrawal, and safe whole-phrase query expansion.
//!
//! Strictly domain-agnostic and zero external dependencies. The SQLite journal DB
//! is the sole source of truth for all term relationships, evidence, and exceptions.

use crate::core::atom::Meta;
use crate::core::compiler::ValidationError;
use crate::retrieval::constraints::ConstraintRecord;
use std::collections::HashSet;

pub const MIN_OUTCOME_SUPPORT_ORIGINS: u32 = 2;
pub const MAX_TERM_LEN: usize = 128;
pub const MAX_NOTE_LEN: usize = 512;
pub const MAX_EXPANDED_VARIANTS: usize = 4;
pub const MAX_CANDIDATE_PHRASE_WORDS: usize = 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TermEvidenceSource {
    Outcome,
    Correction,
}

impl TermEvidenceSource {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Outcome => "outcome",
            Self::Correction => "correction",
        }
    }

    pub fn from_str_name(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "outcome" | "success" | "worked" => Ok(Self::Outcome),
            "correction" | "explicit" | "explicit_correction" => Ok(Self::Correction),
            _ => Err(format!(
                "invalid term evidence source {raw:?}: expected 'outcome' or 'correction'"
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TermRelationshipStatus {
    Candidate,
    Confirmed,
    Withdrawn,
}

impl TermRelationshipStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Candidate => "candidate",
            Self::Confirmed => "confirmed",
            Self::Withdrawn => "withdrawn",
        }
    }
}

#[cfg_attr(
    feature = "python",
    pyo3::pyclass(frozen, get_all, module = "cortex_memory")
)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TermEvidence {
    pub event_id: Option<String>,
    pub position: Option<i64>,
    pub source: String,
    pub origin_id: String,
    pub lineage_id: Option<String>,
    pub note: Option<String>,
}

#[cfg_attr(
    feature = "python",
    pyo3::pyclass(frozen, get_all, module = "cortex_memory")
)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TermException {
    pub context: String,
    pub reason: Option<String>,
    pub evidence_event_id: Option<String>,
    pub origin_id: String,
    pub lineage_id: Option<String>,
}

#[cfg_attr(
    feature = "python",
    pyo3::pyclass(frozen, get_all, module = "cortex_memory")
)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TermRelationship {
    pub scope: String,
    pub term_a: String,
    pub term_b: String,
    pub status: String,
    pub support: u32,
    pub confirmed_by_correction: bool,
    pub evidence: Vec<TermEvidence>,
    pub exceptions: Vec<TermException>,
    pub withdrawn: bool,
    pub withdrawn_by: Option<String>,
    pub withdrawn_reason: Option<String>,
    pub needs_inspection: bool,
    pub inspection_reason: Option<String>,
    pub hurt_count: u32,
    pub hurt_origins: u32,
}

/// Optional retrieval attribution preserving the original pre-expansion query wording,
/// matched memory wording, constraints, and any confirmed term equivalences that expanded
/// the query. Passed back to `Session::record_feedback(...)` to drive automatic scoped
/// synonym learning and harmful-expansion inspection flags.
#[cfg_attr(
    feature = "python",
    pyo3::pyclass(frozen, from_py_object, get_all, module = "cortex_memory")
)]
#[derive(Debug, Clone, PartialEq, Default)]
pub struct RetrievalAttribution {
    pub query_text: String,
    pub query_topic: Option<String>,
    pub query_subject: Option<String>,
    pub query_situation: String,
    pub query_action: String,
    pub memory_event_id: Option<String>,
    pub memory_topic: Option<String>,
    pub memory_subject: Option<String>,
    pub memory_situation: String,
    pub memory_action: String,
    pub match_kind: Option<String>,
    pub applied_terms: Vec<(String, String)>,
    pub query_constraint: Option<ConstraintRecord>,
    pub memory_constraint: Option<ConstraintRecord>,
}

/// Structured summary of what automatic synonym learning / inspection flagging did
/// during `Session::record_feedback(...)`.
#[cfg_attr(
    feature = "python",
    pyo3::pyclass(frozen, get_all, module = "cortex_memory")
)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AutoTermOutcome {
    /// One of `"none"`, `"candidate"`, `"confirmed"`, `"rejected"`, or `"flagged"`.
    pub action: String,
    pub term_a: Option<String>,
    pub term_b: Option<String>,
    pub reason: Option<String>,
    pub support: Option<u32>,
    pub flagged_terms: Vec<(String, String)>,
}

impl AutoTermOutcome {
    pub(crate) fn none(reason: &'static str) -> Self {
        Self {
            action: "none".to_owned(),
            term_a: None,
            term_b: None,
            reason: Some(reason.to_owned()),
            support: None,
            flagged_terms: Vec::new(),
        }
    }

    pub(crate) fn rejected(
        reason: &'static str,
        pair: Option<(String, String)>,
    ) -> Self {
        let (term_a, term_b) = match pair {
            Some((a, b)) => (Some(a), Some(b)),
            None => (None, None),
        };
        Self {
            action: "rejected".to_owned(),
            term_a,
            term_b,
            reason: Some(reason.to_owned()),
            support: None,
            flagged_terms: Vec::new(),
        }
    }

    pub(crate) fn learned(
        action: &'static str,
        reason: &'static str,
        term_a: String,
        term_b: String,
        support: u32,
    ) -> Self {
        Self {
            action: action.to_owned(),
            term_a: Some(term_a),
            term_b: Some(term_b),
            reason: Some(reason.to_owned()),
            support: Some(support),
            flagged_terms: Vec::new(),
        }
    }

    pub(crate) fn flagged(flagged_terms: Vec<(String, String)>) -> Self {
        let (term_a, term_b) = flagged_terms
            .first()
            .cloned()
            .map(|(a, b)| (Some(a), Some(b)))
            .unwrap_or((None, None));
        Self {
            action: "flagged".to_owned(),
            term_a,
            term_b,
            reason: Some("flagged_for_inspection".to_owned()),
            support: None,
            flagged_terms,
        }
    }
}

/// Authoritative stored event data loaded inside a transaction for automatic term learning.
#[derive(Debug, Clone)]
pub(crate) struct StoredEventForLearning {
    pub(crate) meta: Meta,
    pub(crate) topic: String,
    pub(crate) subject: String,
    pub(crate) situation: String,
    pub(crate) action: String,
    pub(crate) text: String,
    pub(crate) constraint: ConstraintRecord,
}

/// Compact in-memory rule cached per `SharedScope` for fast confirmed query expansion.
#[derive(Debug, Clone)]
pub(crate) struct ActiveTermRule {
    pub(crate) term_a_words: Vec<String>,
    pub(crate) term_b_words: Vec<String>,
    pub(crate) term_a: String,
    pub(crate) term_b: String,
    pub(crate) exception_contexts: Vec<ExceptionMatcher>,
}

#[derive(Debug, Clone)]
pub(crate) struct ExceptionMatcher {
    pub(crate) raw: String,
    pub(crate) words: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpandedQueryText {
    pub situation: String,
    pub action: String,
    pub applied_terms: Vec<(String, String)>,
}

/// Normalize a term or context phrase: trim, lowercase, collapse internal whitespace,
/// reject control chars, empty/non-alphanumeric text, or oversized strings.
pub fn normalize_term_phrase(field: &'static str, raw: &str) -> Result<String, ValidationError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || !trimmed.chars().any(char::is_alphanumeric) {
        return Err(ValidationError::InvalidTermRelationship(format!(
            "{field} must contain at least one alphanumeric character"
        )));
    }
    if trimmed.len() > MAX_TERM_LEN {
        return Err(ValidationError::InvalidTermRelationship(format!(
            "{field} exceeds maximum length of {MAX_TERM_LEN} bytes"
        )));
    }
    if trimmed.chars().any(char::is_control) {
        return Err(ValidationError::InvalidTermRelationship(format!(
            "{field} must not contain control characters"
        )));
    }

    let mut out = String::with_capacity(trimmed.len());
    let mut prev_space = false;
    for ch in trimmed.chars() {
        if ch.is_whitespace() {
            if !prev_space && !out.is_empty() {
                out.push(' ');
                prev_space = true;
            }
        } else {
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
            prev_space = false;
        }
    }
    Ok(out)
}

pub fn normalize_optional_note(
    field: &'static str,
    raw: Option<&str>,
) -> Result<String, ValidationError> {
    let Some(s) = raw else {
        return Ok(String::new());
    };
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Ok(String::new());
    }
    if trimmed.len() > MAX_NOTE_LEN {
        return Err(ValidationError::InvalidTermRelationship(format!(
            "{field} exceeds maximum length of {MAX_NOTE_LEN} bytes"
        )));
    }
    if trimmed.chars().any(char::is_control) {
        return Err(ValidationError::InvalidTermRelationship(format!(
            "{field} must not contain control characters"
        )));
    }
    Ok(trimmed.to_owned())
}

/// Canonicalize an unordered pair of terms into `(term_a, term_b)` with `term_a < term_b`.
pub fn canonical_term_pair(
    raw_a: &str,
    raw_b: &str,
) -> Result<(String, String), ValidationError> {
    let a = normalize_term_phrase("term_a", raw_a)?;
    let b = normalize_term_phrase("term_b", raw_b)?;
    if a == b {
        return Err(ValidationError::InvalidTermRelationship(format!(
            "term_a and term_b must be distinct (both normalized to {a:?})"
        )));
    }
    if a < b { Ok((a, b)) } else { Ok((b, a)) }
}

pub(super) fn split_match_words(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-' && c != '/')
        .filter(|w| !w.is_empty())
        .map(str::to_owned)
        .collect()
}

pub(super) fn words_contain_phrase(haystack: &[String], needle: &[String]) -> bool {
    if needle.is_empty() || needle.len() > haystack.len() {
        return false;
    }
    haystack
        .windows(needle.len())
        .any(|window| window == needle)
}

#[derive(Debug, Clone)]
struct WordSpan {
    start: usize,
    end: usize,
    lower: String,
}

fn scan_word_spans(text: &str) -> Vec<WordSpan> {
    let mut spans = Vec::new();
    let mut current_start: Option<usize> = None;

    for (byte_idx, ch) in text.char_indices() {
        let is_word_ch = ch.is_alphanumeric() || ch == '_' || ch == '-' || ch == '/';
        if is_word_ch {
            if current_start.is_none() {
                current_start = Some(byte_idx);
            }
        } else if let Some(start) = current_start.take() {
            spans.push(WordSpan {
                start,
                end: byte_idx,
                lower: text[start..byte_idx].to_lowercase(),
            });
        }
    }
    if let Some(start) = current_start {
        spans.push(WordSpan {
            start,
            end: text.len(),
            lower: text[start..].to_lowercase(),
        });
    }
    spans
}

fn replace_phrase_in_text(text: &str, from_words: &[String], to_phrase: &str) -> Option<String> {
    if text.is_empty() || from_words.is_empty() {
        return None;
    }
    let spans = scan_word_spans(text);
    if from_words.len() > spans.len() {
        return None;
    }

    let mut replacements: Vec<(usize, usize)> = Vec::new();
    let mut i = 0usize;
    while i + from_words.len() <= spans.len() {
        let matched = (0..from_words.len()).all(|k| spans[i + k].lower == from_words[k]);
        if matched {
            let start = spans[i].start;
            let end = spans[i + from_words.len() - 1].end;
            replacements.push((start, end));
            i += from_words.len();
        } else {
            i += 1;
        }
    }

    if replacements.is_empty() {
        return None;
    }

    let mut out = String::with_capacity(text.len() + replacements.len() * to_phrase.len());
    let mut cursor = 0usize;
    for (start, end) in replacements {
        out.push_str(&text[cursor..start]);
        out.push_str(to_phrase);
        cursor = end;
    }
    out.push_str(&text[cursor..]);
    Some(out)
}

pub(super) fn exception_matches_query(
    exc: &ExceptionMatcher,
    topic: Option<&str>,
    subject: Option<&str>,
    sit_words: &[String],
    act_words: &[String],
) -> bool {
    if let Some(t) = topic {
        if t.eq_ignore_ascii_case(&exc.raw) {
            return true;
        }
    }
    if let Some(s) = subject {
        if s.eq_ignore_ascii_case(&exc.raw) {
            return true;
        }
    }
    words_contain_phrase(sit_words, &exc.words) || words_contain_phrase(act_words, &exc.words)
}

/// Expand `(situation, action)` using active confirmed term relationships for the scope.
///
/// - Respects per-relationship exceptions against `topic`, `subject`, `situation`, and `action`.
/// - Performs 1-hop whole-phrase replacement (no transitive chaining, no self-loops).
/// - Produces at most `MAX_EXPANDED_VARIANTS` distinct rewritten query variants.
pub(crate) fn expand_query_texts(
    rules: &[ActiveTermRule],
    situation: &str,
    action: &str,
    topic: Option<&str>,
    subject: Option<&str>,
) -> Vec<ExpandedQueryText> {
    if rules.is_empty() || (situation.is_empty() && action.is_empty()) {
        return Vec::new();
    }

    let sit_words = split_match_words(situation);
    let act_words = split_match_words(action);

    // Collect applicable directed rewrites `(from_words, to_phrase, canonical_pair)`
    // from confirmed, non-excepted rules.
    let mut directed: Vec<(&[String], &str, (&str, &str))> = Vec::new();
    for rule in rules {
        let suppressed = rule
            .exception_contexts
            .iter()
            .any(|exc| exception_matches_query(exc, topic, subject, &sit_words, &act_words));
        if suppressed {
            continue;
        }
        let pair = (rule.term_a.as_str(), rule.term_b.as_str());
        let has_a = words_contain_phrase(&sit_words, &rule.term_a_words)
            || words_contain_phrase(&act_words, &rule.term_a_words);
        let has_b = words_contain_phrase(&sit_words, &rule.term_b_words)
            || words_contain_phrase(&act_words, &rule.term_b_words);
        if has_a && !has_b {
            directed.push((&rule.term_a_words, &rule.term_b, pair));
        } else if has_b && !has_a {
            directed.push((&rule.term_b_words, &rule.term_a, pair));
        } else if has_a && has_b {
            // Query already mentions both sides; still emit both swaps if useful for one-sided memories.
            directed.push((&rule.term_a_words, &rule.term_b, pair));
            directed.push((&rule.term_b_words, &rule.term_a, pair));
        }
    }

    if directed.is_empty() {
        return Vec::new();
    }

    // Prefer longer phrases first so multi-word terms like "pause menu" take precedence over subwords.
    directed.sort_by(|a, b| {
        b.0.len()
            .cmp(&a.0.len())
            .then_with(|| a.1.cmp(b.1))
    });

    let mut variants: Vec<ExpandedQueryText> = Vec::new();
    let mut seen: HashSet<(String, String)> = HashSet::new();
    seen.insert((situation.to_owned(), action.to_owned()));

    // Variant 0: apply all non-conflicting rewrites simultaneously (handles multi-term queries cleanly).
    let mut combined_sit = situation.to_owned();
    let mut combined_act = action.to_owned();
    let mut used_sources: HashSet<&[String]> = HashSet::new();
    let mut combined_applied: Vec<(String, String)> = Vec::new();
    let mut any_combined = false;
    for &(from_words, to_phrase, pair) in &directed {
        if !used_sources.insert(from_words) {
            continue;
        }
        let mut applied_here = false;
        if let Some(next_sit) = replace_phrase_in_text(&combined_sit, from_words, to_phrase) {
            combined_sit = next_sit;
            any_combined = true;
            applied_here = true;
        }
        if let Some(next_act) = replace_phrase_in_text(&combined_act, from_words, to_phrase) {
            combined_act = next_act;
            any_combined = true;
            applied_here = true;
        }
        if applied_here {
            let owned_pair = (pair.0.to_owned(), pair.1.to_owned());
            if !combined_applied.contains(&owned_pair) {
                combined_applied.push(owned_pair);
            }
        }
    }
    if any_combined && seen.insert((combined_sit.clone(), combined_act.clone())) {
        variants.push(ExpandedQueryText {
            situation: combined_sit,
            action: combined_act,
            applied_terms: combined_applied,
        });
    }

    // Additional variants: individual rewrites (handles multi-target phrases A==B and A==C up to cap).
    for &(from_words, to_phrase, pair) in &directed {
        if variants.len() >= MAX_EXPANDED_VARIANTS {
            break;
        }
        let next_sit = replace_phrase_in_text(situation, from_words, to_phrase)
            .unwrap_or_else(|| situation.to_owned());
        let next_act = replace_phrase_in_text(action, from_words, to_phrase)
            .unwrap_or_else(|| action.to_owned());
        if seen.insert((next_sit.clone(), next_act.clone())) {
            variants.push(ExpandedQueryText {
                situation: next_sit,
                action: next_act,
                applied_terms: vec![(pair.0.to_owned(), pair.1.to_owned())],
            });
        }
    }

    variants
}


mod align;
mod store;

pub(crate) use align::{auto_learn_from_helped_in_tx, flag_terms_from_hurt_in_tx};
pub(crate) use store::{
    add_term_exception_in_db, get_term_equivalence_in_db, init_term_tables,
    learn_term_equivalence_in_db, list_term_equivalences_in_db, load_active_term_rules,
    query_scope_terms_version, remove_term_exception_in_db, withdraw_term_equivalence_in_db,
};
