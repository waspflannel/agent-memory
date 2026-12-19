//! Write and read compilation pipeline: Splitter -> Rust Validator -> 48-Byte Compiler.
//!
//! Strictly domain-agnostic and zero external dependencies. Enforces the Host vs. LLM
//! trust boundary, slug shape, text grounding, Strict Reject vs. Soft Abstain, and
//! deterministic 48-byte atom compilation.

use std::collections::HashSet;
use std::fmt;

use crate::core::atom::{
    ATOM_VERSION, Atom, AtomMask, FLAG_UNTAGGED, MemoryKind, Meta, Outcome, ProofLevel,
    encode_ternary_band, hash_key_32, hash_source_16,
};
use crate::retrieval::constraints::{
    ConstraintRecord, extract_constraint, indexed_operations_from_constraint,
    serialize_constraint_json, validate_and_normalize_constraint,
};
use crate::retrieval::index::FetchConfig;
use crate::retrieval::semantic::SemanticScoreMode;

pub const MAX_TEXT_BYTES: usize = 65_536;
pub const MAX_TOKENS: usize = 128;
pub const DEFAULT_CONFIDENCE_THRESHOLD: f32 = 0.6;

const MAX_SLUG_LEN: usize = 64;
const MAX_EVENT_ID_LEN: usize = 128;
const FLAGS_MASK: u8 = 0x1F;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionRole {
    Host,
    Llm,
}

#[derive(Debug, Clone, Default)]
pub struct WriteRequest<'a> {
    pub event_id: &'a str,
    pub text: &'a str,
    pub payload: Option<&'a [u8]>,
    pub topic: Option<&'a str>,
    pub subject: Option<&'a str>,
    pub situation: Option<&'a str>,
    pub action: Option<&'a str>,
    pub result: Option<&'a str>,
    pub kind: Option<MemoryKind>,
    pub outcome: Option<Outcome>,
    pub proof: Option<ProofLevel>,
    pub flags: u8,
    pub supersedes: &'a [&'a str],
    pub valid_from: Option<i64>,
    pub valid_until: Option<i64>,
    pub constraint: Option<&'a ConstraintRecord>,
}

#[derive(Debug, Clone)]
pub struct ReadQuery<'a> {
    pub text: &'a str,
    pub topic: Option<&'a str>,
    pub subject: Option<&'a str>,
    pub situation: Option<&'a str>,
    pub action: Option<&'a str>,
    pub result: Option<&'a str>,
    pub mask_result: bool,
    pub limit: usize,
    pub as_of: Option<i64>,
    pub kind_filter: Option<MemoryKind>,
    pub min_proof: Option<ProofLevel>,
    pub include_retired: bool,
}

impl Default for ReadQuery<'_> {
    fn default() -> Self {
        Self {
            text: "",
            topic: None,
            subject: None,
            situation: None,
            action: None,
            result: None,
            mask_result: true,
            limit: 8,
            as_of: None,
            kind_filter: None,
            min_proof: None,
            include_retired: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct FetchQuery<'a> {
    pub text: &'a str,
    pub topic: Option<&'a str>,
    pub subject: Option<&'a str>,
    pub situation: Option<&'a str>,
    pub action: Option<&'a str>,
    pub max_results: usize,
    pub max_chars: usize,
    pub snippet_chars: usize,
    pub as_of: Option<i64>,
    pub kind_filter: Option<MemoryKind>,
    pub min_proof: Option<ProofLevel>,
    pub include_retired: bool,
    pub semantic_score_mode: Option<SemanticScoreMode>,
    pub constraint: Option<&'a ConstraintRecord>,
}

impl Default for FetchQuery<'_> {
    fn default() -> Self {
        Self {
            text: "",
            topic: None,
            subject: None,
            situation: None,
            action: None,
            max_results: FetchConfig::DEFAULT.max_results,
            max_chars: 2800,
            snippet_chars: 240,
            as_of: None,
            kind_filter: None,
            min_proof: None,
            include_retired: false,
            semantic_score_mode: None,
            constraint: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SplitProposal {
    pub topic: Option<String>,
    pub subject: Option<String>,
    pub situation: Option<String>,
    pub action: Option<String>,
    pub result: Option<String>,
    pub topic_confidence: Option<f32>,
    pub subject_confidence: Option<f32>,
    pub situation_confidence: Option<f32>,
    pub action_confidence: Option<f32>,
    pub result_confidence: Option<f32>,
    pub flags: u8,
    pub converter_version: u8,
}

pub trait MemorySplitter: Send + Sync {
    fn split(
        &self,
        text: &str,
        topic: Option<&str>,
        subject: Option<&str>,
        situation: Option<&str>,
        action: Option<&str>,
        result: Option<&str>,
    ) -> SplitProposal;
}

#[derive(Debug, Default, Clone, Copy)]
pub struct DeterministicSplitter;

impl MemorySplitter for DeterministicSplitter {
    fn split(
        &self,
        text: &str,
        topic: Option<&str>,
        subject: Option<&str>,
        situation: Option<&str>,
        action: Option<&str>,
        result: Option<&str>,
    ) -> SplitProposal {
        if topic.is_none() && subject.is_none() && situation.is_none() {
            return SplitProposal {
                topic: None,
                subject: None,
                situation: Some(text.to_string()),
                action: action.map(str::to_string),
                result: result.map(str::to_string),
                topic_confidence: None,
                subject_confidence: None,
                situation_confidence: None,
                action_confidence: None,
                result_confidence: None,
                flags: FLAG_UNTAGGED,
                converter_version: 1,
            };
        }

        SplitProposal {
            topic: topic.map(str::to_string),
            subject: subject.map(str::to_string),
            situation: situation.map(str::to_string),
            action: action.map(str::to_string),
            result: result.map(str::to_string),
            topic_confidence: None,
            subject_confidence: None,
            situation_confidence: None,
            action_confidence: None,
            result_confidence: None,
            flags: 0,
            converter_version: 1,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ValidationError {
    EmptyText,
    TextTooLarge { len: usize, max: usize },
    InvalidEventId { value: String },
    InvalidOriginId { value: String },
    InvalidLineageId { value: String },
    InvalidEpisodeId { value: String },
    InvalidDecisionId { value: String },
    InvalidCaptureReason { value: String },
    InvalidFeedbackVerdict { value: String },
    InvalidValidityInterval { valid_from: i64, valid_until: i64 },
    InvalidSlug { field: &'static str, value: String },
    DisallowedTopic { topic: String },
    UngroundedField { field: &'static str, detail: String },
    UnauthorizedSupersede,
    UnauthorizedProof,
    UnauthorizedKind,
    UnauthorizedOutcome,
    UnauthorizedFlags,
    UnauthorizedConstraint,
    UnauthorizedTermMutation,
    UnauthorizedRemember,
    UnauthorizedFeedback,
    SupersedeNotAllowedForCaptureReason { capture_reason: &'static str },
    ContradictoryCaptureReason {
        capture_reason: &'static str,
        detail: &'static str,
    },
    InvalidConstraint(String),
    InvalidTermRelationship(String),
    InvalidFeedback(String),
}

impl fmt::Display for ValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyText => f.write_str("text must contain at least one alphanumeric character"),
            Self::TextTooLarge { len, max } => {
                write!(f, "text length {len} exceeds maximum {max} bytes")
            }
            Self::InvalidEventId { value } => {
                write!(
                    f,
                    "invalid event_id {value:?}: expected 1..={MAX_EVENT_ID_LEN} trimmed non-control chars"
                )
            }
            Self::InvalidOriginId { value } => {
                write!(
                    f,
                    "invalid origin_id {value:?}: expected 1..={MAX_EVENT_ID_LEN} trimmed non-control chars"
                )
            }
            Self::InvalidLineageId { value } => {
                write!(
                    f,
                    "invalid lineage_id {value:?}: expected 1..={MAX_EVENT_ID_LEN} trimmed non-control chars"
                )
            }
            Self::InvalidEpisodeId { value } => {
                write!(
                    f,
                    "invalid episode_id {value:?}: expected 1..={MAX_EVENT_ID_LEN} trimmed non-control chars"
                )
            }
            Self::InvalidDecisionId { value } => {
                write!(
                    f,
                    "invalid decision_id {value:?}: expected 1..={MAX_EVENT_ID_LEN} trimmed non-control chars"
                )
            }
            Self::InvalidCaptureReason { value } => {
                write!(
                    f,
                    "invalid capture_reason {value:?}: expected one of 'successful_procedure', 'failed_action', 'correction', 'exception', 'changed_fact', 'user_instruction', 'independent_confirmation', 'repeated_observation', 'intermediate_navigation', 'routine_telemetry', 'unsupported_guess', 'speculative_note'"
                )
            }
            Self::InvalidFeedbackVerdict { value } => {
                write!(
                    f,
                    "invalid feedback verdict {value:?}: expected one of 'helped', 'hurt', 'irrelevant', 'inconclusive'"
                )
            }
            Self::InvalidValidityInterval {
                valid_from,
                valid_until,
            } => {
                write!(
                    f,
                    "invalid validity interval: valid_until ({valid_until}) is earlier than valid_from ({valid_from})"
                )
            }
            Self::InvalidSlug { field, value } => {
                write!(
                    f,
                    "invalid {field} slug {value:?}: expected 1..={MAX_SLUG_LEN} chars of [a-z0-9-_/.]"
                )
            }
            Self::DisallowedTopic { topic } => {
                write!(f, "topic {topic:?} is not in allowed_topics")
            }
            Self::UngroundedField { field, detail } => {
                write!(f, "ungrounded {field}: {detail}")
            }
            Self::UnauthorizedSupersede => {
                f.write_str("llm session cannot supersede existing events")
            }
            Self::UnauthorizedProof => {
                f.write_str("llm session is locked to unverified proof level")
            }
            Self::UnauthorizedKind => f.write_str("llm session is locked to note memory kind"),
            Self::UnauthorizedOutcome => {
                f.write_str("llm session is locked to unknown outcome")
            }
            Self::UnauthorizedFlags => f.write_str("llm session cannot set custom meta flags"),
            Self::UnauthorizedConstraint => {
                f.write_str("llm session cannot supply custom constraint records")
            }
            Self::UnauthorizedTermMutation => {
                f.write_str("llm session cannot create, modify, or withdraw term relationships")
            }
            Self::UnauthorizedRemember => {
                f.write_str("llm session cannot call host-facing remember()")
            }
            Self::UnauthorizedFeedback => {
                f.write_str("llm session cannot record or query host outcome feedback")
            }
            Self::SupersedeNotAllowedForCaptureReason { capture_reason } => {
                write!(
                    f,
                    "supersedes cannot be combined with capture_reason {capture_reason:?}"
                )
            }
            Self::ContradictoryCaptureReason {
                capture_reason,
                detail,
            } => {
                write!(
                    f,
                    "capture_reason {capture_reason:?} contradicts submitted evidence: {detail}"
                )
            }
            Self::InvalidConstraint(detail) => write!(f, "invalid constraint: {detail}"),
            Self::InvalidTermRelationship(detail) => {
                write!(f, "invalid term relationship: {detail}")
            }
            Self::InvalidFeedback(detail) => write!(f, "invalid outcome feedback: {detail}"),
        }
    }
}

impl std::error::Error for ValidationError {}

#[derive(Debug, Clone)]
pub struct CompiledWrite {
    pub topic: String,
    pub subject: String,
    pub situation: String,
    pub action: String,
    pub result: String,
    pub meta: Meta,
    pub atom: Atom,
    pub constraint_json: String,
    pub operations: [Option<&'static str>; 2],
}

#[derive(Debug, Clone)]
pub struct CompiledQuery {
    pub topic_hash: Option<u32>,
    pub subject_hash: Option<u32>,
    pub query_atom: Atom,
    pub mask: AtomMask,
}

#[derive(Debug, Clone)]
pub struct CompiledFetchQuery {
    pub topic_slug: Option<String>,
    pub subject_slug: Option<String>,
    pub topic_hash: Option<u32>,
    pub subject_hash: Option<u32>,
    pub query_atom: Atom,
    pub has_situation: bool,
    pub has_action: bool,
    pub situation_text: String,
    pub action_text: String,
    pub constraint: ConstraintRecord,
}

fn is_stop_word(word: &str) -> bool {
    matches!(
        word,
        "the"
            | "a"
            | "an"
            | "on"
            | "in"
            | "at"
            | "of"
            | "to"
            | "is"
            | "are"
            | "was"
            | "were"
            | "be"
            | "where"
            | "what"
            | "who"
            | "how"
            | "when"
            | "why"
            | "do"
            | "does"
            | "did"
    )
}

/// Scan lowercase text into raw lexical tokens while preserving numeric signs
/// (`-5`, `+5`, `-100`) and comparison operators (`<`, `<=`, `>`, `>=`, `!=`, `<>`, `==`, `=`).
/// Hyphenated words like `libssl-dev` or `lock-75` and arrows (`->`, `=>`) retain their
/// existing lexical splitting behaviour.
fn scan_lexical_tokens(lower: &str) -> Vec<String> {
    let chars: Vec<char> = lower.chars().collect();
    let len = chars.len();
    let mut out = Vec::new();
    let mut i = 0usize;

    while i < len {
        let ch = chars[i];

        // Skip arrows (`->`, `=>`) so formatting arrows are never treated as `>`.
        if i + 1 < len && matches!((ch, chars[i + 1]), ('-', '>') | ('=', '>')) {
            i += 2;
            continue;
        }

        // Preserve two-character comparison operators.
        if i + 1 < len {
            let two = match (ch, chars[i + 1]) {
                ('<', '=') => Some("<="),
                ('>', '=') => Some(">="),
                ('!', '=') => Some("!="),
                ('<', '>') => Some("<>"),
                ('=', '=') => Some("=="),
                _ => None,
            };
            if let Some(op) = two {
                out.push(op.to_owned());
                i += 2;
                continue;
            }
        }

        // Preserve single-character comparison operators.
        if matches!(ch, '<' | '>' | '=') {
            out.push(ch.to_string());
            i += 1;
            continue;
        }

        // Preserve leading `+` / `-` sign directly on numbers when not preceded by an
        // identifier character (so `libssl-dev` and `lock-75` split normally).
        let prev_is_ident = i > 0 && (chars[i - 1].is_alphanumeric() || chars[i - 1] == '_');
        if matches!(ch, '-' | '+')
            && !prev_is_ident
            && chars.get(i + 1).is_some_and(char::is_ascii_digit)
        {
            let start = i;
            i += 1;
            while i < len && chars[i].is_alphanumeric() {
                i += 1;
            }
            let tok: String = chars[start..i].iter().collect();
            out.push(tok);
            continue;
        }

        if ch.is_alphanumeric() {
            let start = i;
            i += 1;
            while i < len && chars[i].is_alphanumeric() {
                i += 1;
            }
            let tok: String = chars[start..i].iter().collect();
            out.push(tok);
            continue;
        }

        i += 1;
    }

    out
}

/// Normalize text into lowercase unigrams and adjacent bigrams (`"a_b"`),
/// preserving numeric signs and comparison operators while stripping other
/// punctuation and tiny English stop words, capped at `MAX_TOKENS`.
pub fn normalize_tokens(text: &str) -> Vec<String> {
    let lower = text.to_lowercase();
    let mut unigrams = Vec::new();
    let mut raw_fallback = Vec::new();

    for word in scan_lexical_tokens(&lower) {
        if word.is_empty() {
            continue;
        }
        if raw_fallback.len() < MAX_TOKENS {
            raw_fallback.push(word.clone());
        }
        if !is_stop_word(&word) && unigrams.len() < MAX_TOKENS {
            unigrams.push(word);
        }
        if unigrams.len() == MAX_TOKENS {
            break;
        }
    }

    if unigrams.is_empty() {
        unigrams = raw_fallback;
    }

    let unigram_count = unigrams.len();
    let mut tokens = unigrams;
    if unigram_count >= 2 && tokens.len() < MAX_TOKENS {
        for i in 0..(unigram_count - 1) {
            if tokens.len() >= MAX_TOKENS {
                break;
            }
            tokens.push(format!("{}_{}", tokens[i], tokens[i + 1]));
        }
    }

    tokens
}

/// Validate and lowercase a short identifier slug (`1..=64` ASCII chars of `[a-z0-9-_/.]`).
/// Rejects empty strings, whitespace, punctuation outside the allowed set, and overly long values.
pub fn validate_slug(field: &'static str, raw: &str) -> Result<String, ValidationError> {
    if raw.is_empty() || raw.len() > MAX_SLUG_LEN {
        return Err(ValidationError::InvalidSlug {
            field,
            value: raw.to_string(),
        });
    }

    let mut normalized = String::with_capacity(raw.len());
    let mut has_alnum = false;

    for ch in raw.chars() {
        let lower = ch.to_ascii_lowercase();
        if lower.is_ascii_lowercase() || lower.is_ascii_digit() {
            has_alnum = true;
            normalized.push(lower);
        } else if matches!(lower, '-' | '_' | '/' | '.') {
            normalized.push(lower);
        } else {
            return Err(ValidationError::InvalidSlug {
                field,
                value: raw.to_string(),
            });
        }
    }

    if !has_alnum {
        return Err(ValidationError::InvalidSlug {
            field,
            value: raw.to_string(),
        });
    }

    Ok(normalized)
}

fn should_abstain(confidence: Option<f32>) -> bool {
    confidence.is_some_and(|c| !c.is_finite() || c < DEFAULT_CONFIDENCE_THRESHOLD)
}

fn apply_soft_abstain(proposal: &mut SplitProposal) {
    if should_abstain(proposal.topic_confidence) {
        proposal.topic = None;
    }
    if should_abstain(proposal.subject_confidence) {
        proposal.subject = None;
    }
    if should_abstain(proposal.situation_confidence) {
        proposal.situation = None;
    }
    if should_abstain(proposal.action_confidence) {
        proposal.action = None;
    }
    if should_abstain(proposal.result_confidence) {
        proposal.result = None;
    }
}

pub(crate) fn validate_event_id(event_id: &str) -> Result<(), ValidationError> {
    if event_id.is_empty()
        || event_id.len() > MAX_EVENT_ID_LEN
        || event_id.trim() != event_id
        || event_id.chars().any(char::is_control)
    {
        return Err(ValidationError::InvalidEventId {
            value: event_id.to_string(),
        });
    }
    Ok(())
}

pub fn validate_origin_id(origin_id: &str) -> Result<String, ValidationError> {
    if origin_id.is_empty()
        || origin_id.len() > MAX_EVENT_ID_LEN
        || origin_id.trim() != origin_id
        || origin_id.chars().any(char::is_control)
    {
        return Err(ValidationError::InvalidOriginId {
            value: origin_id.to_string(),
        });
    }
    Ok(origin_id.to_owned())
}

pub fn validate_lineage_id(lineage_id: &str) -> Result<String, ValidationError> {
    if lineage_id.is_empty()
        || lineage_id.len() > MAX_EVENT_ID_LEN
        || lineage_id.trim() != lineage_id
        || lineage_id.chars().any(char::is_control)
    {
        return Err(ValidationError::InvalidLineageId {
            value: lineage_id.to_string(),
        });
    }
    Ok(lineage_id.to_owned())
}

pub fn validate_episode_id(episode_id: &str) -> Result<String, ValidationError> {
    if episode_id.is_empty()
        || episode_id.len() > MAX_EVENT_ID_LEN
        || episode_id.trim() != episode_id
        || episode_id.chars().any(char::is_control)
    {
        return Err(ValidationError::InvalidEpisodeId {
            value: episode_id.to_string(),
        });
    }
    Ok(episode_id.to_owned())
}

pub fn validate_decision_id(decision_id: &str) -> Result<String, ValidationError> {
    if decision_id.is_empty()
        || decision_id.len() > MAX_EVENT_ID_LEN
        || decision_id.trim() != decision_id
        || decision_id.chars().any(char::is_control)
    {
        return Err(ValidationError::InvalidDecisionId {
            value: decision_id.to_string(),
        });
    }
    Ok(decision_id.to_owned())
}

/// Resolve the independent origin key for a stored or live event.
/// Shared checkpoint/clone lineages collapse to `lineage_id`; otherwise fall back to
/// `origin_id`, and finally to the session `author` for legacy rows.
pub fn resolve_effective_origin<'a>(
    author: &'a str,
    origin_id: &'a str,
    lineage_id: &'a str,
) -> &'a str {
    if !lineage_id.is_empty() {
        lineage_id
    } else if !origin_id.is_empty() {
        origin_id
    } else {
        author
    }
}

pub(crate) fn validate_validity_interval(
    valid_from: Option<i64>,
    valid_until: Option<i64>,
) -> Result<(), ValidationError> {
    if let (Some(from), Some(until)) = (valid_from, valid_until) {
        if until < from {
            return Err(ValidationError::InvalidValidityInterval {
                valid_from: from,
                valid_until: until,
            });
        }
    }
    Ok(())
}

pub(crate) fn is_subject_grounded_in_text(subject: &str, text: &str) -> bool {
    if subject.is_empty() || text.trim().is_empty() {
        return false;
    }
    let lower = text.to_lowercase();
    let text_words: HashSet<&str> = lower
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .collect();
    check_subject_grounded(subject, &text_words).is_ok()
}

fn check_subject_grounded(
    subject: &str,
    text_words: &HashSet<&str>,
) -> Result<(), ValidationError> {
    let mut has_content_token = false;
    let mut has_token = false;
    let mut all_present = true;

    for tok in subject.split(|c: char| !c.is_alphanumeric()) {
        if tok.is_empty() {
            continue;
        }
        has_token = true;
        if !is_stop_word(tok) {
            has_content_token = true;
        }
        let present = text_words.contains(tok)
            || (tok.len() >= 4 && text_words.iter().any(|w| w.starts_with(tok)));
        if !present {
            all_present = false;
            break;
        }
    }

    if has_token && has_content_token && all_present {
        return Ok(());
    }

    Err(ValidationError::UngroundedField {
        field: "subject",
        detail: format!("'{subject}' does not appear in text"),
    })
}

fn check_band_grounded(
    role: SessionRole,
    field: &'static str,
    value: &str,
    text_words: &HashSet<&str>,
) -> Result<(), ValidationError> {
    let lower = value.to_lowercase();
    let mut unique_content: HashSet<&str> = HashSet::new();
    let mut unique_raw: HashSet<&str> = HashSet::new();

    for tok in lower.split(|c: char| !c.is_alphanumeric()) {
        if tok.is_empty() {
            continue;
        }
        unique_raw.insert(tok);
        if !is_stop_word(tok) {
            unique_content.insert(tok);
        }
    }

    if unique_raw.is_empty() {
        return Err(ValidationError::UngroundedField {
            field,
            detail: "contains no alphanumeric tokens".to_string(),
        });
    }

    if unique_content.is_empty() {
        let total = unique_raw.len();
        let matched = unique_raw
            .iter()
            .filter(|tok| text_words.contains(**tok))
            .count();
        if matched == total {
            return Ok(());
        }
        return Err(ValidationError::UngroundedField {
            field,
            detail: format!("only {matched}/{total} tokens appear in text"),
        });
    }

    let total = unique_content.len();
    let matched = unique_content
        .iter()
        .filter(|tok| text_words.contains(**tok))
        .count();

    let grounded = match role {
        SessionRole::Llm => matched == total,
        SessionRole::Host => {
            if total <= 2 {
                matched == total
            } else {
                matched * 5 >= total * 3
            }
        }
    };

    if grounded {
        Ok(())
    } else {
        Err(ValidationError::UngroundedField {
            field,
            detail: format!("only {matched}/{total} unique content tokens appear in text"),
        })
    }
}

fn has_alphanumeric(text: &str) -> bool {
    text.chars().any(char::is_alphanumeric)
}

pub(crate) fn validate_text_shape(text: &str) -> Result<(), ValidationError> {
    if text.len() > MAX_TEXT_BYTES {
        return Err(ValidationError::TextTooLarge {
            len: text.len(),
            max: MAX_TEXT_BYTES,
        });
    }
    if text.trim().is_empty() || !has_alphanumeric(text) {
        return Err(ValidationError::EmptyText);
    }
    Ok(())
}

/// Validate a write request against the session trust boundary, slug rules, and text
/// grounding checks, then compile its derived 48-byte `Atom` (with `journal_id = 0`).
pub fn validate_and_compile_write(
    role: SessionRole,
    effective_origin: &str,
    req: &WriteRequest<'_>,
    splitter: &dyn MemorySplitter,
    allowed_topics: Option<&HashSet<String>>,
) -> Result<CompiledWrite, ValidationError> {
    // 1. Trust boundary lock.
    let (kind, outcome, proof) = match role {
        SessionRole::Llm => {
            if !req.supersedes.is_empty() {
                return Err(ValidationError::UnauthorizedSupersede);
            }
            if matches!(req.proof, Some(p) if p != ProofLevel::Unverified) {
                return Err(ValidationError::UnauthorizedProof);
            }
            if matches!(req.kind, Some(k) if k != MemoryKind::Note) {
                return Err(ValidationError::UnauthorizedKind);
            }
            if matches!(req.outcome, Some(o) if o != Outcome::Unknown) {
                return Err(ValidationError::UnauthorizedOutcome);
            }
            if req.flags != 0 {
                return Err(ValidationError::UnauthorizedFlags);
            }
            if req.constraint.is_some() {
                return Err(ValidationError::UnauthorizedConstraint);
            }
            (
                MemoryKind::Note,
                Outcome::Unknown,
                ProofLevel::Unverified,
            )
        }
        SessionRole::Host => (
            req.kind.unwrap_or(MemoryKind::Observation),
            req.outcome.unwrap_or(Outcome::Unknown),
            req.proof.unwrap_or(ProofLevel::DirectObservation),
        ),
    };

    // 2. Event ID, validity interval, and text shape checks.
    validate_event_id(req.event_id)?;
    validate_validity_interval(req.valid_from, req.valid_until)?;
    validate_text_shape(req.text)?;

    // 3. Split and apply Soft Abstain to low-confidence splitter proposals.
    let mut proposal = splitter.split(
        req.text,
        req.topic,
        req.subject,
        req.situation,
        req.action,
        req.result,
    );
    apply_soft_abstain(&mut proposal);

    let mut flags = (req.flags | proposal.flags) & FLAGS_MASK;
    if proposal.topic.is_none() && proposal.subject.is_none() {
        flags |= FLAG_UNTAGGED;
        if proposal.situation.is_none() {
            proposal.situation = Some(req.text.to_string());
        }
    }

    // 4. Validate topic and subject slugs.
    let topic = match proposal.topic {
        Some(raw) => {
            let normalized = validate_slug("topic", &raw)?;
            if let Some(allowed) = allowed_topics {
                if !allowed.contains(&normalized) {
                    return Err(ValidationError::DisallowedTopic { topic: normalized });
                }
            }
            normalized
        }
        None => String::new(),
    };

    let subject = match proposal.subject {
        Some(raw) => validate_slug("subject", &raw)?,
        None => String::new(),
    };

    let situation = proposal
        .situation
        .as_deref()
        .map(str::trim)
        .unwrap_or("")
        .to_string();
    let action = proposal
        .action
        .as_deref()
        .map(str::trim)
        .unwrap_or("")
        .to_string();
    let result = proposal
        .result
        .as_deref()
        .map(str::trim)
        .unwrap_or("")
        .to_string();

    // 5. Grounding checks against raw text.
    let text_lower = req.text.to_lowercase();
    let text_words: HashSet<&str> = text_lower
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .collect();

    if !subject.is_empty() {
        check_subject_grounded(&subject, &text_words)?;
    }
    if !situation.is_empty() {
        check_band_grounded(role, "situation", &situation, &text_words)?;
    }
    if !action.is_empty() {
        check_band_grounded(role, "action", &action, &text_words)?;
    }
    if !result.is_empty() {
        check_band_grounded(role, "result", &result, &text_words)?;
    }

    // 6. Final untagged fallback and deterministic 48-byte atom compilation.
    let situation = if situation.is_empty() && topic.is_empty() && subject.is_empty() {
        flags |= FLAG_UNTAGGED;
        req.text.trim().to_string()
    } else {
        situation
    };

    let meta = Meta {
        version: ATOM_VERSION,
        kind,
        outcome,
        proof,
        flags: flags & FLAGS_MASK,
    };

    let atom = compile_atom_from_stored(
        effective_origin,
        req.text,
        &topic,
        &subject,
        &situation,
        &action,
        &result,
        meta,
        0,
    );

    let (constraint_json, operations) = match req.constraint {
        Some(raw) => {
            let normalized = validate_and_normalize_constraint(raw)
                .map_err(ValidationError::InvalidConstraint)?;
            let ops = indexed_operations_from_constraint(&normalized, &situation, &action);
            (serialize_constraint_json(&normalized), ops)
        }
        None => {
            let extracted = extract_constraint(&situation, &action, req.text);
            let ops = indexed_operations_from_constraint(&extracted, &situation, &action);
            let json = if extracted.is_empty() {
                String::new()
            } else {
                serialize_constraint_json(&extracted)
            };
            (json, ops)
        }
    };

    Ok(CompiledWrite {
        topic,
        subject,
        situation,
        action,
        result,
        meta,
        atom,
        constraint_json,
        operations,
    })
}

/// Validate a read query's shape and optional slugs, then compile the query `Atom`
/// and `AtomMask` for index search.
pub fn validate_and_compile_query(
    query: &ReadQuery<'_>,
    splitter: &dyn MemorySplitter,
) -> Result<CompiledQuery, ValidationError> {
    validate_text_shape(query.text)?;

    let mut proposal = splitter.split(
        query.text,
        query.topic,
        query.subject,
        query.situation,
        query.action,
        query.result,
    );
    apply_soft_abstain(&mut proposal);

    let topic_hash = match proposal.topic {
        Some(raw) => Some(hash_key_32(&validate_slug("topic", &raw)?)),
        None => None,
    };
    let subject_hash = match proposal.subject {
        Some(raw) => Some(hash_key_32(&validate_slug("subject", &raw)?)),
        None => None,
    };

    let situation_src = proposal
        .situation
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(query.text);
    let action_src = proposal.action.as_deref().map(str::trim).unwrap_or("");
    let result_src = proposal.result.as_deref().map(str::trim).unwrap_or("");

    let sit_tokens = normalize_tokens(situation_src);
    let act_tokens = if action_src.is_empty() {
        Vec::new()
    } else {
        normalize_tokens(action_src)
    };
    let res_tokens = if result_src.is_empty() {
        Vec::new()
    } else {
        normalize_tokens(result_src)
    };

    let flags = if topic_hash.is_none() && subject_hash.is_none() {
        (proposal.flags | FLAG_UNTAGGED) & FLAGS_MASK
    } else {
        proposal.flags & FLAGS_MASK
    };

    let meta = Meta {
        version: ATOM_VERSION,
        kind: query.kind_filter.unwrap_or(MemoryKind::Question),
        outcome: Outcome::Unknown,
        proof: query.min_proof.unwrap_or(ProofLevel::Unverified),
        flags,
    };

    let query_atom = Atom::new(
        topic_hash.unwrap_or(0),
        subject_hash.unwrap_or(0),
        encode_ternary_band::<12>(&sit_tokens),
        encode_ternary_band::<8>(&act_tokens),
        encode_ternary_band::<8>(&res_tokens),
        meta,
        0,
        0,
    );

    let mask = AtomMask::for_query_bands(
        !act_tokens.is_empty(),
        !query.mask_result && !res_tokens.is_empty(),
    );

    Ok(CompiledQuery {
        topic_hash,
        subject_hash,
        query_atom,
        mask,
    })
}

/// Validate a hybrid `fetch` query's lengths, optional slugs, and bands, then compile
/// the query `Atom` with `Result` masked off (`[0x55; 8]`).
pub fn validate_and_compile_fetch(
    query: &FetchQuery<'_>,
    splitter: &dyn MemorySplitter,
) -> Result<CompiledFetchQuery, ValidationError> {
    if query.text.len() > MAX_TEXT_BYTES {
        return Err(ValidationError::TextTooLarge {
            len: query.text.len(),
            max: MAX_TEXT_BYTES,
        });
    }
    if let Some(sit) = query.situation {
        if sit.len() > MAX_TEXT_BYTES {
            return Err(ValidationError::TextTooLarge {
                len: sit.len(),
                max: MAX_TEXT_BYTES,
            });
        }
    }
    if let Some(act) = query.action {
        if act.len() > MAX_TEXT_BYTES {
            return Err(ValidationError::TextTooLarge {
                len: act.len(),
                max: MAX_TEXT_BYTES,
            });
        }
    }

    let sit_input = query.situation.filter(|s| has_alphanumeric(s));
    let act_input = query.action.filter(|s| has_alphanumeric(s));

    let mut proposal = if has_alphanumeric(query.text) {
        let mut split = splitter.split(
            query.text,
            query.topic,
            query.subject,
            sit_input,
            act_input,
            None,
        );
        apply_soft_abstain(&mut split);
        split
    } else {
        let flags = if query.topic.is_none() && query.subject.is_none() {
            FLAG_UNTAGGED
        } else {
            0
        };
        SplitProposal {
            topic: query.topic.map(str::to_string),
            subject: query.subject.map(str::to_string),
            situation: sit_input.map(str::to_string),
            action: act_input.map(str::to_string),
            result: None,
            topic_confidence: None,
            subject_confidence: None,
            situation_confidence: None,
            action_confidence: None,
            result_confidence: None,
            flags,
            converter_version: 1,
        }
    };

    let topic_slug = match proposal.topic.take() {
        Some(raw) => Some(validate_slug("topic", &raw)?),
        None => None,
    };
    let subject_slug = match proposal.subject.take() {
        Some(raw) => Some(validate_slug("subject", &raw)?),
        None => None,
    };
    let topic_hash = topic_slug.as_deref().map(hash_key_32);
    let subject_hash = subject_slug.as_deref().map(hash_key_32);

    let situation_src = proposal
        .situation
        .as_deref()
        .map(str::trim)
        .filter(|s| has_alphanumeric(s))
        .or_else(|| Some(query.text.trim()).filter(|s| has_alphanumeric(s)));
    let sit_tokens = situation_src.map(normalize_tokens).unwrap_or_default();
    let has_situation = !sit_tokens.is_empty();

    let action_src = proposal
        .action
        .as_deref()
        .map(str::trim)
        .filter(|s| has_alphanumeric(s));
    let act_tokens = action_src.map(normalize_tokens).unwrap_or_default();
    let has_action = !act_tokens.is_empty();

    let flags = if topic_hash.is_none() && subject_hash.is_none() {
        (proposal.flags | FLAG_UNTAGGED) & FLAGS_MASK
    } else {
        proposal.flags & FLAGS_MASK
    };

    let meta = Meta {
        version: ATOM_VERSION,
        kind: query.kind_filter.unwrap_or(MemoryKind::Question),
        outcome: Outcome::Unknown,
        proof: query.min_proof.unwrap_or(ProofLevel::Unverified),
        flags,
    };

    let query_atom = Atom::new(
        topic_hash.unwrap_or(0),
        subject_hash.unwrap_or(0),
        encode_ternary_band::<12>(&sit_tokens),
        encode_ternary_band::<8>(&act_tokens),
        encode_ternary_band::<8>(&[]),
        meta,
        0,
        0,
    );

    let situation_text = if has_situation {
        situation_src.unwrap_or("").to_owned()
    } else {
        String::new()
    };
    let action_text = if has_action {
        action_src.unwrap_or("").to_owned()
    } else {
        String::new()
    };

    let constraint = match query.constraint {
        Some(raw) => validate_and_normalize_constraint(raw)
            .map_err(ValidationError::InvalidConstraint)?,
        None => extract_constraint(&situation_text, &action_text, query.text),
    };

    Ok(CompiledFetchQuery {
        topic_slug,
        subject_slug,
        topic_hash,
        subject_hash,
        query_atom,
        has_situation,
        has_action,
        situation_text,
        action_text,
        constraint,
    })
}

/// Recompile an exact deterministic 48-byte `Atom` from stored SQLite fields.
#[allow(clippy::too_many_arguments)]
pub fn compile_atom_from_stored(
    effective_origin: &str,
    text: &str,
    topic: &str,
    subject: &str,
    situation: &str,
    action: &str,
    result: &str,
    meta: Meta,
    journal_id: u64,
) -> Atom {
    let topic_hash = hash_key_32(topic);
    let subject_hash = hash_key_32(subject);

    let situation_src = if !situation.is_empty() {
        situation
    } else {
        text
    };

    let sit_tokens = normalize_tokens(situation_src);
    let act_tokens = if action.is_empty() {
        Vec::new()
    } else {
        normalize_tokens(action)
    };
    let res_tokens = if result.is_empty() {
        Vec::new()
    } else {
        normalize_tokens(result)
    };

    Atom::new(
        topic_hash,
        subject_hash,
        encode_ternary_band::<12>(&sit_tokens),
        encode_ternary_band::<8>(&act_tokens),
        encode_ternary_band::<8>(&res_tokens),
        meta,
        hash_source_16(effective_origin),
        journal_id,
    )
}
