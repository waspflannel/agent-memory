use super::store::bump_scope_terms_version;
use super::{
    AutoTermOutcome, ExceptionMatcher, MAX_CANDIDATE_PHRASE_WORDS, MAX_NOTE_LEN,
    MIN_OUTCOME_SUPPORT_ORIGINS, RetrievalAttribution, StoredEventForLearning, canonical_term_pair,
    exception_matches_query, split_match_words,
};
use crate::core::atom::{Meta, Outcome, ProofLevel};
use crate::core::compiler::{is_subject_grounded_in_text, validate_slug};
use crate::retrieval::constraints::{
    ConstraintSource, Polarity, extract_constraint, extract_operation_from_text,
    has_strict_negation, is_strict_negation_word, operations_are_opposite,
    validate_and_normalize_constraint, verify_hit_gate,
};
use crate::Error;
use rusqlite::{OptionalExtension, Transaction, params};

// ---------------------------------------------------------------------------
// Automatic Scoped Synonym Learning & Harmful-Expansion Inspection Flagging
// ---------------------------------------------------------------------------

fn is_harmless_article(word: &str) -> bool {
    matches!(word, "the" | "a" | "an")
}

fn is_non_content_word(word: &str) -> bool {
    matches!(
        word,
        "the"
            | "a"
            | "an"
            | "of"
            | "for"
            | "with"
            | "by"
            | "at"
            | "to"
            | "in"
            | "on"
            | "as"
            | "is"
            | "are"
            | "was"
            | "were"
            | "be"
            | "been"
            | "being"
            | "do"
            | "does"
            | "did"
            | "have"
            | "has"
            | "had"
            | "will"
            | "would"
            | "can"
            | "could"
            | "may"
            | "might"
            | "must"
            | "should"
            | "shall"
            | "and"
            | "or"
            | "but"
            | "if"
            | "then"
            | "so"
            | "that"
            | "this"
            | "these"
            | "those"
            | "it"
            | "its"
            | "they"
            | "them"
            | "their"
            | "we"
            | "us"
            | "our"
            | "you"
            | "your"
            | "he"
            | "him"
            | "his"
            | "she"
            | "her"
            | "who"
            | "what"
            | "where"
            | "when"
            | "why"
            | "how"
            | "please"
            | "just"
            | "very"
            | "really"
            | "also"
            | "too"
            | "only"
            | "still"
            | "already"
            | "now"
            | "here"
            | "there"
    )
}

fn is_negation_or_privative_token(word: &str) -> bool {
    if is_strict_negation_word(word) {
        return true;
    }
    matches!(
        word,
        "no" | "none"
            | "nothing"
            | "nobody"
            | "nowhere"
            | "without"
            | "except"
            | "unless"
            | "non"
            | "never"
            | "always"
    )
}

fn is_comparison_operator_token(tok: &str) -> bool {
    matches!(tok, "<" | "<=" | ">" | ">=" | "=" | "==" | "!=" | "<>" | "%")
}

fn is_quantity_or_number_token(tok: &str) -> bool {
    if tok.chars().any(|c| c.is_ascii_digit()) || is_comparison_operator_token(tok) {
        return true;
    }
    matches!(
        tok,
        "zero"
            | "one"
            | "two"
            | "three"
            | "four"
            | "five"
            | "six"
            | "seven"
            | "eight"
            | "nine"
            | "ten"
            | "eleven"
            | "twelve"
            | "thirteen"
            | "fourteen"
            | "fifteen"
            | "sixteen"
            | "seventeen"
            | "eighteen"
            | "nineteen"
            | "twenty"
            | "thirty"
            | "forty"
            | "fifty"
            | "sixty"
            | "seventy"
            | "eighty"
            | "ninety"
            | "hundred"
            | "thousand"
            | "million"
            | "billion"
            | "first"
            | "second"
            | "third"
            | "fourth"
            | "fifth"
            | "sixth"
            | "seventh"
            | "eighth"
            | "ninth"
            | "tenth"
            | "once"
            | "twice"
            | "thrice"
            | "single"
            | "double"
            | "triple"
            | "half"
            | "quarter"
            | "all"
            | "every"
            | "each"
            | "any"
            | "some"
            | "few"
            | "several"
            | "many"
            | "most"
            | "more"
            | "less"
            | "fewer"
            | "least"
            | "min"
            | "minimum"
            | "max"
            | "maximum"
            | "both"
            | "either"
            | "neither"
            | "greater"
            | "smaller"
            | "higher"
            | "lower"
            | "larger"
            | "bigger"
            | "equal"
            | "unequal"
            | "exact"
            | "exactly"
            | "multiple"
            | "extra"
            | "total"
    )
}

fn is_unit_token(tok: &str) -> bool {
    matches!(
        tok,
        "ns" | "us"
            | "ms"
            | "msec"
            | "msecs"
            | "millisecond"
            | "milliseconds"
            | "s"
            | "sec"
            | "secs"
            | "second"
            | "seconds"
            | "min"
            | "mins"
            | "minute"
            | "minutes"
            | "h"
            | "hr"
            | "hrs"
            | "hour"
            | "hours"
            | "d"
            | "day"
            | "days"
            | "wk"
            | "week"
            | "weeks"
            | "mo"
            | "month"
            | "months"
            | "yr"
            | "year"
            | "years"
            | "tick"
            | "ticks"
            | "frames"
            | "cycles"
            | "epochs"
            | "b"
            | "bit"
            | "bits"
            | "byte"
            | "bytes"
            | "kb"
            | "kib"
            | "mb"
            | "mib"
            | "gb"
            | "gib"
            | "tb"
            | "tib"
            | "pb"
            | "pct"
            | "percent"
            | "percentage"
            | "bps"
            | "kbps"
            | "mbps"
            | "gbps"
            | "fps"
            | "rps"
            | "qps"
            | "hz"
            | "khz"
            | "mhz"
            | "ghz"
            | "px"
            | "pixel"
            | "pixels"
            | "mm"
            | "cm"
            | "m"
            | "km"
            | "inch"
            | "inches"
            | "ft"
            | "foot"
            | "feet"
            | "yd"
            | "mi"
            | "mile"
            | "miles"
            | "mg"
            | "g"
            | "kg"
            | "lb"
            | "lbs"
            | "oz"
            | "ml"
            | "l"
            | "liter"
            | "liters"
            | "deg"
            | "degree"
            | "degrees"
            | "rad"
            | "radian"
            | "radians"
            | "celsius"
            | "fahrenheit"
            | "kelvin"
            | "volt"
            | "volts"
            | "mv"
            | "amp"
            | "amps"
            | "ma"
            | "watt"
            | "watts"
            | "kw"
            | "ohm"
            | "ohms"
            | "tile"
            | "tiles"
            | "unit"
            | "units"
            | "item"
            | "items"
            | "coin"
            | "coins"
            | "calorie"
            | "calories"
            | "cell"
            | "cells"
            | "slot"
            | "slots"
            | "step"
            | "steps"
            | "hop"
            | "hops"
    )
}

fn is_direction_token(tok: &str) -> bool {
    matches!(
        tok,
        "->" | "=>"
            | "left"
            | "right"
            | "up"
            | "down"
            | "upward"
            | "upwards"
            | "downward"
            | "downwards"
            | "north"
            | "south"
            | "east"
            | "west"
            | "northeast"
            | "northwest"
            | "southeast"
            | "southwest"
            | "forward"
            | "forwards"
            | "backward"
            | "backwards"
            | "ahead"
            | "behind"
            | "front"
            | "rear"
            | "top"
            | "bottom"
            | "above"
            | "below"
            | "over"
            | "under"
            | "inside"
            | "outside"
            | "inner"
            | "outer"
            | "inward"
            | "outward"
            | "inbound"
            | "outbound"
            | "incoming"
            | "outgoing"
            | "upstream"
            | "downstream"
            | "clockwise"
            | "counterclockwise"
            | "anticlockwise"
            | "horizontal"
            | "vertical"
            | "ascending"
            | "descending"
            | "asc"
            | "desc"
            | "before"
            | "after"
            | "earlier"
            | "later"
            | "from"
            | "to"
            | "into"
            | "onto"
            | "in"
            | "out"
            | "on"
            | "off"
            | "back"
            | "next"
            | "prev"
            | "previous"
            | "prior"
    )
}

fn is_negation_prefix_pair(a: &str, b: &str) -> bool {
    const PREFIXES: &[&str] = &[
        "un", "non", "in", "im", "ir", "il", "dis", "de", "anti", "mis",
    ];
    let check = |longer: &str, shorter: &str| {
        shorter.len() >= 3
            && PREFIXES.iter().any(|pfx| {
                longer
                    .strip_prefix(pfx)
                    .is_some_and(|rest| rest == shorter || rest.strip_prefix('-') == Some(shorter))
            })
    };
    check(a, b) || check(b, a)
}

fn words_are_explicit_opposites(a: &str, b: &str) -> bool {
    const PAIRS: &[(&str, &str)] = &[
        ("copy", "move"),
        ("copy", "transfer"),
        ("clone", "move"),
        ("clone", "transfer"),
        ("read", "write"),
        ("start", "end"),
        ("begin", "end"),
        ("begin", "finish"),
        ("pause", "resume"),
        ("freeze", "thaw"),
        ("commit", "rollback"),
        ("commit", "revert"),
        ("merge", "split"),
        ("join", "leave"),
        ("enter", "exit"),
        ("login", "logout"),
        ("signin", "signout"),
        ("true", "false"),
        ("yes", "no"),
        ("pass", "fail"),
        ("succeed", "fail"),
        ("success", "failure"),
        ("win", "lose"),
        ("online", "offline"),
        ("active", "passive"),
        ("public", "private"),
        ("local", "remote"),
        ("sync", "async"),
        ("synchronous", "asynchronous"),
        ("primary", "secondary"),
        ("leader", "follower"),
        ("master", "slave"),
        ("parent", "child"),
        ("client", "server"),
        ("source", "target"),
        ("input", "output"),
        ("ingress", "egress"),
        ("hot", "cold"),
        ("warm", "cold"),
        ("wet", "dry"),
        ("hard", "soft"),
        ("fast", "slow"),
        ("high", "low"),
        ("heavy", "light"),
        ("light", "dark"),
        ("big", "small"),
        ("large", "small"),
        ("long", "short"),
        ("wide", "narrow"),
        ("deep", "shallow"),
        ("full", "empty"),
        ("clean", "dirty"),
        ("fresh", "stale"),
        ("new", "old"),
        ("early", "late"),
        ("strict", "lenient"),
        ("alive", "dead"),
        ("ready", "busy"),
        ("keep", "drop"),
        ("retain", "drop"),
        ("add", "drop"),
        ("install", "delete"),
        ("open", "shutdown"),
    ];
    PAIRS
        .iter()
        .any(|&(x, y)| (a == x && b == y) || (a == y && b == x))
}

fn phrases_are_opposing_operations(span_a: &[String], span_b: &[String]) -> bool {
    let phrase_a = span_a.join(" ");
    let phrase_b = span_b.join(" ");
    if let (Some(op_a), Some(op_b)) = (
        extract_operation_from_text(&phrase_a),
        extract_operation_from_text(&phrase_b),
    ) {
        if operations_are_opposite(&op_a, &op_b) {
            return true;
        }
    }
    for wa in span_a {
        for wb in span_b {
            if words_are_explicit_opposites(wa, wb) {
                return true;
            }
            if let (Some(op_a), Some(op_b)) = (
                extract_operation_from_text(wa),
                extract_operation_from_text(wb),
            ) {
                if operations_are_opposite(&op_a, &op_b) {
                    return true;
                }
            }
        }
    }
    false
}

fn is_instance_identifier_pair(a: &str, b: &str) -> bool {
    for sep in ['-', '_', '/'] {
        if let (Some((pa, sa)), Some((pb, sb))) = (a.rsplit_once(sep), b.rsplit_once(sep)) {
            if !pa.is_empty() && pa == pb && sa.len() == 1 && sb.len() == 1 && sa != sb {
                return true;
            }
        }
    }
    false
}

fn is_clean_match_word(tok: &str) -> bool {
    tok.len() >= 2
        && tok.chars().any(char::is_alphanumeric)
        && tok
            .chars()
            .all(|c| c.is_alphanumeric() || c == '_' || c == '-' || c == '/')
}

/// Tokenize text for safe phrase alignment while preserving contractions (`don't`),
/// comparison operators (`<=`, `>=`, `!=`, `<`, `>`, `=`), arrows (`->`, `=>`),
/// `%`, and signed numbers so safety filters never miss them.
fn tokenize_for_alignment(text: &str) -> Vec<String> {
    let normalized = text.replace('\u{2019}', "'").to_lowercase();
    let chars: Vec<char> = normalized.chars().collect();
    let len = chars.len();
    let mut i = 0usize;
    let mut out = Vec::new();

    while i < len {
        let ch = chars[i];
        if ch.is_whitespace() {
            i += 1;
            continue;
        }
        if i + 1 < len {
            let two = match (ch, chars[i + 1]) {
                ('-', '>') => Some("->"),
                ('=', '>') => Some("=>"),
                ('<', '=') => Some("<="),
                ('>', '=') => Some(">="),
                ('!', '=') => Some("!="),
                ('<', '>') => Some("<>"),
                ('=', '=') => Some("=="),
                _ => None,
            };
            if let Some(tok) = two {
                out.push(tok.to_owned());
                i += 2;
                continue;
            }
        }
        if matches!(ch, '<' | '>' | '=' | '%') {
            out.push(ch.to_string());
            i += 1;
            continue;
        }
        let prev_is_ident = i > 0 && (chars[i - 1].is_alphanumeric() || chars[i - 1] == '_');
        if matches!(ch, '-' | '+')
            && !prev_is_ident
            && chars.get(i + 1).is_some_and(char::is_ascii_digit)
        {
            let start = i;
            i += 1;
            while i < len
                && (chars[i].is_alphanumeric()
                    || (chars[i] == '.' && chars.get(i + 1).is_some_and(char::is_ascii_digit)))
            {
                i += 1;
            }
            out.push(chars[start..i].iter().collect());
            continue;
        }
        if ch.is_alphanumeric() || ch == '_' {
            let start = i;
            i += 1;
            while i < len {
                let c = chars[i];
                let keep = c.is_alphanumeric()
                    || c == '_'
                    || c == '\''
                    || (matches!(c, '-' | '/')
                        && chars.get(i + 1).is_some_and(|n| n.is_alphanumeric()))
                    || (c == '.'
                        && chars[i - 1].is_ascii_digit()
                        && chars.get(i + 1).is_some_and(char::is_ascii_digit));
                if keep {
                    i += 1;
                } else {
                    break;
                }
            }
            let raw: String = chars[start..i].iter().collect();
            let trimmed = raw.trim_matches('\'');
            if !trimmed.is_empty() {
                out.push(trimmed.to_owned());
            }
            continue;
        }
        i += 1;
    }
    out
}

fn trim_boundary_articles<'a>(mut span: &'a [String]) -> &'a [String] {
    while let Some(first) = span.first() {
        if is_harmless_article(first) {
            span = &span[1..];
        } else {
            break;
        }
    }
    while let Some(last) = span.last() {
        if is_harmless_article(last) {
            span = &span[..span.len() - 1];
        } else {
            break;
        }
    }
    span
}

enum FieldDiff {
    Skipped,
    Identical { shared_content: usize },
    SingleSub {
        term_a: String,
        term_b: String,
        shared_content: usize,
    },
    Rejected(&'static str),
}

fn count_content_words(tokens: &[String]) -> usize {
    tokens
        .iter()
        .filter(|t| is_clean_match_word(t) && !is_non_content_word(t))
        .count()
}

fn validate_raw_diff_safety(raw_a: &[String], raw_b: &[String]) -> Result<(), &'static str> {
    for tok in raw_a.iter().chain(raw_b.iter()) {
        if is_negation_or_privative_token(tok) {
            return Err("negation_difference");
        }
        if is_quantity_or_number_token(tok) {
            return Err("quantity_difference");
        }
        if is_unit_token(tok) {
            return Err("unit_difference");
        }
        if is_direction_token(tok) {
            return Err("direction_difference");
        }
    }
    Ok(())
}

fn align_phrase_pair(query_phrase: &str, mem_phrase: &str, grounded_subject: &str) -> FieldDiff {
    let a = tokenize_for_alignment(query_phrase);
    let b = tokenize_for_alignment(mem_phrase);
    if a.is_empty() || b.is_empty() {
        return FieldDiff::Skipped;
    }

    let mut prefix = 0usize;
    while prefix < a.len() && prefix < b.len() && a[prefix] == b[prefix] {
        prefix += 1;
    }
    if prefix == a.len() && prefix == b.len() {
        return FieldDiff::Identical {
            shared_content: count_content_words(&a),
        };
    }

    let mut suffix = 0usize;
    while suffix < (a.len() - prefix)
        && suffix < (b.len() - prefix)
        && a[a.len() - 1 - suffix] == b[b.len() - 1 - suffix]
    {
        suffix += 1;
    }

    let shared_content =
        count_content_words(&a[..prefix]) + count_content_words(&a[a.len() - suffix..]);
    let raw_a = &a[prefix..a.len() - suffix];
    let raw_b = &b[prefix..b.len() - suffix];

    if let Err(reason) = validate_raw_diff_safety(raw_a, raw_b) {
        return FieldDiff::Rejected(reason);
    }

    let span_a = trim_boundary_articles(raw_a);
    let span_b = trim_boundary_articles(raw_b);

    if span_a.is_empty() && span_b.is_empty() {
        return FieldDiff::Identical { shared_content };
    }
    if span_a.is_empty() || span_b.is_empty() {
        return FieldDiff::Rejected("insertion_or_deletion");
    }

    // Any shared token inside the differing middle spans means multiple non-contiguous edits.
    if span_a.iter().any(|t| span_b.iter().any(|u| u == t)) {
        return FieldDiff::Rejected("multiple_substitutions");
    }

    if span_a.len() > MAX_CANDIDATE_PHRASE_WORDS || span_b.len() > MAX_CANDIDATE_PHRASE_WORDS {
        return FieldDiff::Rejected("phrase_too_long");
    }

    // Contextual post-numeric guard: never equate tokens immediately following a number or comparator.
    if prefix > 0 {
        let prev = &a[prefix - 1];
        if is_comparison_operator_token(prev) {
            return FieldDiff::Rejected("quantity_difference");
        }
        if is_quantity_or_number_token(prev) {
            return FieldDiff::Rejected("unit_difference");
        }
    }

    if span_a.len() == 1 && span_b.len() == 1 {
        if is_negation_prefix_pair(&span_a[0], &span_b[0]) {
            return FieldDiff::Rejected("negation_difference");
        }
        if is_instance_identifier_pair(&span_a[0], &span_b[0]) {
            return FieldDiff::Rejected("instance_identifier_difference");
        }
    } else {
        for wa in span_a {
            for wb in span_b {
                if is_negation_prefix_pair(wa, wb) {
                    return FieldDiff::Rejected("negation_difference");
                }
            }
        }
    }

    if phrases_are_opposing_operations(span_a, span_b) {
        return FieldDiff::Rejected("opposing_operation");
    }

    if !span_a.iter().all(|t| is_clean_match_word(t))
        || !span_b.iter().all(|t| is_clean_match_word(t))
    {
        return FieldDiff::Rejected("empty_or_stopword");
    }
    if count_content_words(span_a) == 0 || count_content_words(span_b) == 0 {
        return FieldDiff::Rejected("empty_or_stopword");
    }

    let phrase_a = span_a.join(" ");
    let phrase_b = span_b.join(" ");

    // Never substitute the grounded subject itself for a different entity.
    if phrase_a == grounded_subject || phrase_b == grounded_subject {
        return FieldDiff::Rejected("subject_substitution");
    }

    match canonical_term_pair(&phrase_a, &phrase_b) {
        Ok((term_a, term_b)) => FieldDiff::SingleSub {
            term_a,
            term_b,
            shared_content,
        },
        Err(_) => FieldDiff::Rejected("invalid_term_phrase"),
    }
}

fn query_has_grounded_subject(subject: &str, attr: &RetrievalAttribution) -> bool {
    is_subject_grounded_in_text(subject, &attr.query_text)
        || is_subject_grounded_in_text(subject, &attr.query_situation)
        || is_subject_grounded_in_text(subject, &attr.query_action)
}

fn effective_attribution_texts<'a>(
    attr: &'a RetrievalAttribution,
    mem: &'a StoredEventForLearning,
) -> (&'a str, &'a str, &'a str, &'a str) {
    let q_sit = if !attr.query_situation.trim().is_empty() {
        attr.query_situation.trim()
    } else if attr.query_action.trim().is_empty() {
        attr.query_text.trim()
    } else {
        ""
    };
    let q_act = attr.query_action.trim();
    // Always use authoritative wording from the stored SQLite event row, never
    // caller-supplied `attr.memory_situation` / `attr.memory_action`.
    let m_sit = if !mem.situation.trim().is_empty() {
        mem.situation.trim()
    } else {
        mem.text.trim()
    };
    let m_act = mem.action.trim();
    (q_sit, q_act, m_sit, m_act)
}

/// Isolate at most one safe, meaningful scoped synonym candidate `(term_a, term_b)`
/// from a retrieval attribution and its authoritative stored memory event.
pub(crate) fn propose_synonym_candidate(
    attr: &RetrievalAttribution,
    mem: &StoredEventForLearning,
) -> Result<(String, String), &'static str> {
    if mem.subject.is_empty() {
        return Err("missing_subject");
    }

    // Topic compatibility when both sides specify a topic.
    if let Some(raw_qt) = attr.query_topic.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        let norm_qt = validate_slug("topic", raw_qt).map_err(|_| "topic_mismatch")?;
        if !mem.topic.is_empty() && norm_qt != mem.topic {
            return Err("topic_mismatch");
        }
    }

    // Same grounded subject check.
    match attr
        .query_subject
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(raw_qs) => {
            let norm_qs = validate_slug("subject", raw_qs).map_err(|_| "subject_mismatch")?;
            if norm_qs != mem.subject {
                return Err("subject_mismatch");
            }
        }
        None => {
            if !query_has_grounded_subject(&mem.subject, attr) {
                return Err("missing_subject");
            }
        }
    }

    let (q_sit, q_act, m_sit, m_act) = effective_attribution_texts(attr, mem);
    if q_sit.is_empty() && q_act.is_empty() {
        return Err("empty_query_wording");
    }

    // Build normalized constraints for verify gate + strict aligned-field checks.
    let q_constraint = match attr.query_constraint.as_ref() {
        Some(c) if !c.is_empty() => validate_and_normalize_constraint(c)
            .unwrap_or_else(|_| extract_constraint(q_sit, q_act, &attr.query_text)),
        _ => extract_constraint(q_sit, q_act, &attr.query_text),
    };
    let m_constraint = if !mem.constraint.is_empty() {
        mem.constraint.clone()
    } else {
        extract_constraint(m_sit, m_act, &mem.text)
    };

    // 1. Unified verify gate check.
    let gate = verify_hit_gate(
        &q_constraint,
        q_sit,
        q_act,
        &m_constraint,
        m_sit,
        m_act,
        &mem.text,
    );
    if gate.is_mismatch() {
        let reason = gate.reason.as_deref().unwrap_or("");
        if reason.contains("polarity") {
            return Err("negation_difference");
        }
        if reason.contains("operation") {
            return Err("opposing_operation");
        }
        if reason.contains("direction") {
            return Err("direction_difference");
        }
        if reason.contains("unit") {
            return Err("unit_difference");
        }
        if reason.contains("numeric") || reason.contains("sign") {
            return Err("quantity_difference");
        }
        return Err("constraint_mismatch");
    }

    // 2. Strict polarity/negation symmetry across aligned fields & host constraints.
    if (!q_sit.is_empty() && !m_sit.is_empty() && has_strict_negation(q_sit) != has_strict_negation(m_sit))
        || (!q_act.is_empty() && !m_act.is_empty() && has_strict_negation(q_act) != has_strict_negation(m_act))
        || ((q_constraint.polarity == Some(Polarity::DoNot)
            || m_constraint.polarity == Some(Polarity::DoNot))
            && q_constraint.polarity != m_constraint.polarity)
    {
        return Err("negation_difference");
    }

    // 3. Strict direction & numeric symmetry on host constraints and aligned fields.
    if (q_constraint.source == ConstraintSource::Host || m_constraint.source == ConstraintSource::Host)
        && q_constraint.direction != m_constraint.direction
    {
        return Err("direction_difference");
    }
    if (q_constraint.source == ConstraintSource::Host || m_constraint.source == ConstraintSource::Host)
        && q_constraint.numeric != m_constraint.numeric
    {
        return Err("quantity_difference");
    }

    let q_aligned = extract_constraint(q_sit, q_act, "");
    let m_aligned = extract_constraint(m_sit, m_act, "");
    if q_aligned.direction != m_aligned.direction
        && (q_aligned.direction.is_some() || m_aligned.direction.is_some())
    {
        return Err("direction_difference");
    }
    if q_aligned.numeric != m_aligned.numeric
        && (!q_aligned.numeric.is_empty() || !m_aligned.numeric.is_empty())
    {
        return Err("quantity_difference");
    }

    // 4. Phrase alignment across situation and action.
    let sit_diff = if !q_sit.is_empty() && !m_sit.is_empty() {
        align_phrase_pair(q_sit, m_sit, &mem.subject)
    } else {
        FieldDiff::Skipped
    };
    let act_diff = if !q_act.is_empty() && !m_act.is_empty() {
        align_phrase_pair(q_act, m_act, &mem.subject)
    } else {
        FieldDiff::Skipped
    };

    let mut total_shared_content = 0usize;
    let mut candidate: Option<(String, String)> = None;

    for diff in [sit_diff, act_diff] {
        match diff {
            FieldDiff::Skipped => {}
            FieldDiff::Identical { shared_content } => {
                total_shared_content += shared_content;
            }
            FieldDiff::SingleSub {
                term_a,
                term_b,
                shared_content,
            } => {
                total_shared_content += shared_content;
                match candidate.as_ref() {
                    None => candidate = Some((term_a, term_b)),
                    Some((prev_a, prev_b)) if prev_a == &term_a && prev_b == &term_b => {}
                    Some(_) => return Err("multiple_substitutions"),
                }
            }
            FieldDiff::Rejected(reason) => return Err(reason),
        }
    }

    let Some((term_a, term_b)) = candidate else {
        return Err("no_difference");
    };
    if total_shared_content == 0 {
        return Err("no_shared_context");
    }
    Ok((term_a, term_b))
}

fn relationship_has_matching_exception_in_tx(
    tx: &Transaction<'_>,
    scope: &str,
    term_a: &str,
    term_b: &str,
    topic: Option<&str>,
    subject: Option<&str>,
    q_sit: &str,
    q_act: &str,
    m_sit: &str,
    m_act: &str,
) -> Result<bool, Error> {
    let mut stmt = tx.prepare_cached(
        "SELECT context FROM term_relationship_exceptions
         WHERE scope = ?1 AND term_a = ?2 AND term_b = ?3",
    )?;
    let contexts: Vec<String> = stmt
        .query_map(params![scope, term_a, term_b], |r| r.get(0))?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    drop(stmt);

    if contexts.is_empty() {
        return Ok(false);
    }

    let q_sit_words = split_match_words(q_sit);
    let q_act_words = split_match_words(q_act);
    let m_sit_words = split_match_words(m_sit);
    let m_act_words = split_match_words(m_act);

    for raw in contexts {
        let exc = ExceptionMatcher {
            words: split_match_words(&raw),
            raw,
        };
        if exception_matches_query(&exc, topic, subject, &q_sit_words, &q_act_words)
            || exception_matches_query(&exc, topic, subject, &m_sit_words, &m_act_words)
        {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Automatically propose or corroborate a scoped term equivalence inside an active
/// `record_feedback` `IMMEDIATE` transaction when `verdict == Helped`.
///
/// Returns `(AutoTermOutcome, Option<new_terms_version>)`. `new_terms_version` is
/// `Some(ver)` whenever active confirmed rules in `scope` were updated so the caller
/// refreshes `SharedScope`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn auto_learn_from_helped_in_tx(
    tx: &Transaction<'_>,
    scope: &str,
    decision_id: &str,
    memory_event_id: &str,
    outcome_event_id: &str,
    outcome_position: i64,
    outcome_meta: Meta,
    origin_id: &str,
    lineage_id: Option<&str>,
    effective_origin: &str,
    mem: &StoredEventForLearning,
    attr: &RetrievalAttribution,
) -> Result<(AutoTermOutcome, Option<i64>), Error> {
    // 1. Require a linked, directly observed or stronger worked outcome.
    if outcome_meta.outcome != Outcome::Worked {
        return Ok((AutoTermOutcome::rejected("outcome_not_worked", None), None));
    }
    if outcome_meta.proof < ProofLevel::DirectObservation {
        return Ok((AutoTermOutcome::rejected("outcome_unverified", None), None));
    }

    // 2. Require a host-trusted (non-unverified), non-failed retrieved memory.
    if mem.meta.proof < ProofLevel::DirectObservation {
        return Ok((AutoTermOutcome::rejected("memory_unverified", None), None));
    }
    if mem.meta.outcome == Outcome::Failed {
        return Ok((AutoTermOutcome::rejected("memory_failed", None), None));
    }

    // 3. Isolate one safe, meaningful phrase substitution.
    let (term_a, term_b) = match propose_synonym_candidate(attr, mem) {
        Ok(pair) => pair,
        Err(reason) => return Ok((AutoTermOutcome::rejected(reason, None), None)),
    };

    // 4. Respect authoritative withdrawal and contextual exceptions.
    let existing: Option<(i64, i64)> = tx
        .prepare_cached(
            "SELECT confirmed_by_correction, withdrawn
             FROM term_relationships
             WHERE scope = ?1 AND term_a = ?2 AND term_b = ?3",
        )?
        .query_row(params![scope, term_a, term_b], |r| Ok((r.get(0)?, r.get(1)?)))
        .optional()?;

    if let Some((_, prev_withdrawn)) = existing {
        if prev_withdrawn != 0 {
            return Ok((
                AutoTermOutcome::rejected("withdrawn", Some((term_a, term_b))),
                None,
            ));
        }
    }

    let (q_sit, q_act, m_sit, m_act) = effective_attribution_texts(attr, mem);
    let eff_topic = (!mem.topic.is_empty())
        .then_some(mem.topic.as_str())
        .or(attr.query_topic.as_deref());
    if relationship_has_matching_exception_in_tx(
        tx,
        scope,
        &term_a,
        &term_b,
        eff_topic,
        Some(mem.subject.as_str()),
        q_sit,
        q_act,
        m_sit,
        m_act,
    )? {
        return Ok((
            AutoTermOutcome::rejected("excepted", Some((term_a, term_b))),
            None,
        ));
    }

    // 5. Record candidate evidence in existing term relationship tables.
    if existing.is_none() {
        tx.execute(
            "INSERT INTO term_relationships(
                scope, term_a, term_b, confirmed_by_correction, withdrawn,
                withdrawn_by, withdrawn_reason, needs_inspection, inspection_reason, updated_seq
             ) VALUES (?1, ?2, ?3, 0, 0, '', '', 0, '', 0)",
            params![scope, term_a, term_b],
        )?;
    }

    let dup_exists: Option<i64> = tx
        .prepare_cached(
            "SELECT id FROM term_relationship_evidence
             WHERE scope = ?1 AND term_a = ?2 AND term_b = ?3
               AND source = 'outcome' AND event_id = ?4 AND effective_origin = ?5
             LIMIT 1",
        )?
        .query_row(
            params![scope, term_a, term_b, outcome_event_id, effective_origin],
            |r| r.get(0),
        )
        .optional()?;

    if dup_exists.is_none() {
        let mut auto_note = format!(
            "auto-learned from helped feedback (decision={decision_id}, memory={memory_event_id}, subject={})",
            mem.subject
        );
        if auto_note.len() > MAX_NOTE_LEN {
            auto_note.truncate(MAX_NOTE_LEN);
            while !auto_note.is_char_boundary(auto_note.len()) {
                auto_note.pop();
            }
        }
        tx.execute(
            "INSERT INTO term_relationship_evidence(
                scope, term_a, term_b, source, event_id, event_position,
                origin_id, lineage_id, effective_origin, note
             ) VALUES (?1, ?2, ?3, 'outcome', ?4, ?5, ?6, ?7, ?8, ?9)",
            params![
                scope,
                term_a,
                term_b,
                outcome_event_id,
                outcome_position,
                origin_id,
                lineage_id.unwrap_or(""),
                effective_origin,
                auto_note,
            ],
        )?;
    }

    // 6. Count independent origins and activate confirmed relationships via terms_version.
    let support: u32 = tx
        .prepare_cached(
            "SELECT COUNT(DISTINCT effective_origin)
             FROM term_relationship_evidence
             WHERE scope = ?1 AND term_a = ?2 AND term_b = ?3",
        )?
        .query_row(params![scope, term_a, term_b], |r| {
            let cnt: i64 = r.get(0)?;
            Ok(cnt.max(0) as u32)
        })?;

    let confirmed_by_corr = existing.is_some_and(|(c, _)| c != 0);
    let is_confirmed = confirmed_by_corr || support >= MIN_OUTCOME_SUPPORT_ORIGINS;
    let new_ver = if is_confirmed {
        let ver = bump_scope_terms_version(tx, scope)?;
        tx.execute(
            "UPDATE term_relationships SET updated_seq = ?4
             WHERE scope = ?1 AND term_a = ?2 AND term_b = ?3",
            params![scope, term_a, term_b, ver],
        )?;
        Some(ver)
    } else {
        None
    };

    let outcome = if is_confirmed {
        AutoTermOutcome::learned(
            "confirmed",
            "confirmed_equivalence",
            term_a,
            term_b,
            support,
        )
    } else {
        AutoTermOutcome::learned(
            "candidate",
            "recorded_candidate",
            term_a,
            term_b,
            support,
        )
    };
    Ok((outcome, new_ver))
}

/// Flag any existing non-withdrawn term relationships involved in a harmful (`hurt`)
/// decision for explicit host inspection. Never creates or un-withdraws relationships.
#[allow(clippy::too_many_arguments)]
pub(crate) fn flag_terms_from_hurt_in_tx(
    tx: &Transaction<'_>,
    scope: &str,
    decision_id: &str,
    memory_event_id: &str,
    outcome_event_id: &str,
    origin_id: &str,
    lineage_id: Option<&str>,
    effective_origin: &str,
    note: &str,
    mem: &StoredEventForLearning,
    attr: &RetrievalAttribution,
) -> Result<AutoTermOutcome, Error> {
    let mut pairs: Vec<(String, String)> = Vec::new();
    for (raw_a, raw_b) in &attr.applied_terms {
        if let Ok(pair) = canonical_term_pair(raw_a, raw_b) {
            if !pairs.contains(&pair) {
                pairs.push(pair);
            }
        }
    }
    if pairs.is_empty() {
        if let Ok(pair) = propose_synonym_candidate(attr, mem) {
            pairs.push(pair);
        }
    }
    if pairs.is_empty() {
        return Ok(AutoTermOutcome::none("no_matching_relationship"));
    }

    let mut reason = if note.is_empty() {
        format!("hurt feedback on decision {decision_id:?} (outcome {outcome_event_id:?})")
    } else {
        format!(
            "hurt feedback on decision {decision_id:?} (outcome {outcome_event_id:?}): {note}"
        )
    };
    if reason.len() > MAX_NOTE_LEN {
        reason.truncate(MAX_NOTE_LEN);
        while !reason.is_char_boundary(reason.len()) {
            reason.pop();
        }
    }

    let mut flagged: Vec<(String, String)> = Vec::new();
    for (term_a, term_b) in pairs {
        let withdrawn: Option<i64> = tx
            .prepare_cached(
                "SELECT withdrawn FROM term_relationships
                 WHERE scope = ?1 AND term_a = ?2 AND term_b = ?3",
            )?
            .query_row(params![scope, term_a, term_b], |r| r.get(0))
            .optional()?;
        let Some(withdrawn_flag) = withdrawn else {
            continue;
        };
        if withdrawn_flag != 0 {
            // Already withdrawn; passive hurt feedback leaves withdrawn records untouched.
            continue;
        }

        tx.execute(
            "INSERT OR IGNORE INTO term_relationship_flags(
                scope, term_a, term_b, decision_id, memory_event_id, outcome_event_id,
                origin_id, lineage_id, effective_origin, reason
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
            params![
                scope,
                term_a,
                term_b,
                decision_id,
                memory_event_id,
                outcome_event_id,
                origin_id,
                lineage_id.unwrap_or(""),
                effective_origin,
                reason,
            ],
        )?;
        tx.execute(
            "UPDATE term_relationships
             SET needs_inspection = 1,
                 inspection_reason = ?4
             WHERE scope = ?1 AND term_a = ?2 AND term_b = ?3",
            params![scope, term_a, term_b, reason],
        )?;
        flagged.push((term_a, term_b));
    }

    if flagged.is_empty() {
        Ok(AutoTermOutcome::none("no_matching_relationship"))
    } else {
        Ok(AutoTermOutcome::flagged(flagged))
    }
}
