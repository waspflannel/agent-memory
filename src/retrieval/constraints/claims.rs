use super::extract::{
    LexToken, canonicalize_standalone_unit, standalone_unit_after, tokenize_constraint_text,
    word_operator_before,
};
use super::verify::compare_single_numeric;
use super::{
    ComparisonOp, NumericConstraint, VerifyStatus, collapse_ws_lower, normalize_claim_text,
};

// ---------------------------------------------------------------------------
// Empty-result / plain-text claim assertion & value-disagreement detection
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct ClaimAssertion {
    key: String,
    value_raw: String,
    value_numeric: Option<NumericConstraint>,
    explicit_assignment: bool,
    negated_value: bool,
}

fn strip_leading_bracket_prefix(s: &str) -> &str {
    let trimmed = s.trim();
    if let Some(rest) = trimmed.strip_prefix('[') {
        if let Some(end) = rest.find(']') {
            return rest[end + 1..].trim();
        }
    }
    trimmed
}

fn clean_claim_key(raw: &str) -> Option<String> {
    let stripped = strip_leading_bracket_prefix(raw);
    let collapsed = collapse_ws_lower(stripped);
    let trimmed = collapsed.trim_matches(|c: char| matches!(c, ':' | ',' | ';' | '-' | '.'));
    let words: Vec<&str> = trimmed.split_whitespace().collect();
    let mut start = 0usize;
    while start < words.len() && matches!(words[start], "the" | "a" | "an" | "my" | "our") {
        start += 1;
    }
    let slice = &words[start..];
    if slice.is_empty() || slice.len() > 8 {
        return None;
    }
    if slice.len() == 1
        && matches!(
            slice[0],
            "it" | "this"
                | "that"
                | "there"
                | "here"
                | "they"
                | "we"
                | "he"
                | "she"
                | "what"
                | "which"
                | "who"
                | "where"
        )
    {
        return None;
    }
    Some(slice.join(" "))
}

fn clean_claim_value(raw: &str) -> Option<String> {
    let collapsed = collapse_ws_lower(raw);
    let trimmed = collapsed
        .trim_end_matches(|c: char| matches!(c, '.' | ';' | '!' | '?' | ','))
        .trim();
    if trimmed.is_empty() {
        return None;
    }
    let words: Vec<&str> = trimmed.split_whitespace().collect();
    let mut start = 0usize;
    while start < words.len() && matches!(words[start], "the" | "a" | "an") {
        start += 1;
    }
    let slice = &words[start..];
    if slice.is_empty() {
        None
    } else {
        Some(slice.join(" "))
    }
}

fn parse_single_numeric_value(
    val: &str,
    leading_op: Option<ComparisonOp>,
) -> Option<NumericConstraint> {
    let tokens = tokenize_constraint_text(val);
    if tokens.is_empty() {
        return None;
    }
    let mut num_idx: Option<usize> = None;
    for (idx, tok) in tokens.iter().enumerate() {
        if matches!(tok, LexToken::Number { .. }) {
            if num_idx.is_some() {
                return None;
            }
            num_idx = Some(idx);
        }
    }
    let idx = num_idx?;
    let LexToken::Number {
        value,
        attached_unit,
    } = &tokens[idx]
    else {
        return None;
    };

    // Ensure every token after the number is at most one standalone unit word.
    let mut unit = attached_unit.clone();
    if idx + 1 < tokens.len() {
        if idx + 1 == tokens.len() - 1 && unit.is_none() {
            if let LexToken::Word(w) = &tokens[idx + 1] {
                unit = Some(canonicalize_standalone_unit(w)?.to_owned());
            } else {
                return None;
            }
        } else {
            return None;
        }
    }

    // Ensure any tokens before the number are solely a comparison operator or word operator.
    let mut op = leading_op;
    if idx > 0 {
        let inferred_op = word_operator_before(&tokens, idx, None)?;
        let allowed_prefix = match &tokens[..idx] {
            [LexToken::Op(_)] => true,
            [LexToken::Word(w)] if matches!(w.as_str(), "below" | "under" | "above" | "over" | "beyond" | "exceeding" | "equals") => true,
            [LexToken::Word(w1), LexToken::Word(w2)]
                if matches!(
                    (w1.as_str(), w2.as_str()),
                    ("less", "than")
                        | ("greater", "than")
                        | ("more", "than")
                        | ("at", "most")
                        | ("up", "to")
                        | ("at", "least")
                        | ("equal", "to")
                ) => true,
            [LexToken::Word(w1), LexToken::Word(w2), LexToken::Word(w3)]
                if matches!(
                    (w1.as_str(), w2.as_str(), w3.as_str()),
                    ("no", "more", "than") | ("no", "less", "than") | ("not", "equal", "to")
                ) => true,
            _ => false,
        };
        if !allowed_prefix {
            return None;
        }
        op = Some(inferred_op);
    }

    Some(NumericConstraint {
        op,
        value: *value,
        unit,
    })
}

fn find_symbolic_separator(clause: &str) -> Option<(usize, usize, Option<ComparisonOp>)> {
    let bytes = clause.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    while i < len {
        if i + 1 < len {
            match (bytes[i], bytes[i + 1]) {
                (b'<', b'=') => return Some((i, 2, Some(ComparisonOp::Le))),
                (b'>', b'=') => return Some((i, 2, Some(ComparisonOp::Ge))),
                (b'!', b'=') | (b'<', b'>') => return Some((i, 2, Some(ComparisonOp::Ne))),
                (b'=', b'=') => return Some((i, 2, Some(ComparisonOp::Eq))),
                _ => {}
            }
        }
        match bytes[i] {
            b'=' => return Some((i, 1, Some(ComparisonOp::Eq))),
            b'<' => return Some((i, 1, Some(ComparisonOp::Lt))),
            b'>' => return Some((i, 1, Some(ComparisonOp::Gt))),
            b':' => {
                // Only treat `:` as key-value separator when followed by whitespace
                // (avoids URLs like `http://` and host:port like `127.0.0.1:8080`).
                if i + 1 < len && bytes[i + 1].is_ascii_whitespace() {
                    return Some((i, 1, Some(ComparisonOp::Eq)));
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

fn extract_claim_assertion(text: &str) -> Option<ClaimAssertion> {
    let normalized = text.replace('\u{2019}', "'");
    let trimmed = strip_leading_bracket_prefix(&normalized)
        .trim_end_matches(|c: char| matches!(c, '.' | ';' | '!' | '?'))
        .trim();
    if trimmed.is_empty() {
        return None;
    }

    // 1. Symbolic assignment / comparison: `<key> (=|==|:|<|<=|>|>=|!=) <value>`.
    if let Some((pos, width, op)) = find_symbolic_separator(trimmed) {
        if let (Some(key), Some(value_raw)) = (
            clean_claim_key(&trimmed[..pos]),
            clean_claim_value(&trimmed[pos + width..]),
        ) {
            let value_numeric = parse_single_numeric_value(&value_raw, op);
            return Some(ClaimAssertion {
                key,
                value_raw,
                value_numeric,
                explicit_assignment: true,
                negated_value: false,
            });
        }
    }

    let lower = collapse_ws_lower(trimmed);

    // 2. Imperative assignment: `(set|configure|assign) <key> to <value>`.
    for lead in ["set ", "configure ", "assign "] {
        if let Some(rest) = lower.strip_prefix(lead) {
            if let Some(to_pos) = rest.rfind(" to ") {
                if let (Some(key), Some(value_raw)) = (
                    clean_claim_key(&rest[..to_pos]),
                    clean_claim_value(&rest[to_pos + 4..]),
                ) {
                    let value_numeric = parse_single_numeric_value(&value_raw, Some(ComparisonOp::Eq));
                    return Some(ClaimAssertion {
                        key,
                        value_raw,
                        value_numeric,
                        explicit_assignment: true,
                        negated_value: false,
                    });
                }
            }
        }
    }

    // 3. Verbal assignment / copula phrases (longest first).
    const VERBAL_SEPS: &[(&str, bool, bool)] = &[
        (" is not set to ", true, true),
        (" are not set to ", true, true),
        (" was not set to ", true, true),
        (" is set to ", true, false),
        (" are set to ", true, false),
        (" was set to ", true, false),
        (" were set to ", true, false),
        (" is configured to ", true, false),
        (" is configured as ", true, false),
        (" configured to ", true, false),
        (" configured as ", true, false),
        (" defaults to ", true, false),
        (" default is ", true, false),
        (" should not be ", true, true),
        (" must not be ", true, true),
        (" should be ", true, false),
        (" must be ", true, false),
        (" will be ", true, false),
        (" set to ", true, false),
        (" equals ", true, false),
        (" is not ", false, true),
        (" are not ", false, true),
        (" was not ", false, true),
        (" were not ", false, true),
        (" isn't ", false, true),
        (" aren't ", false, true),
        (" wasn't ", false, true),
        (" weren't ", false, true),
        (" is ", false, false),
        (" are ", false, false),
        (" was ", false, false),
        (" were ", false, false),
        (" uses ", false, false),
    ];

    for &(sep, explicit_assignment, negated_value) in VERBAL_SEPS {
        if let Some(pos) = lower.find(sep) {
            let left = &lower[..pos];
            let right = &lower[pos + sep.len()..];
            if let (Some(key), Some(value_raw)) = (clean_claim_key(left), clean_claim_value(right)) {
                let value_numeric = parse_single_numeric_value(&value_raw, None);
                return Some(ClaimAssertion {
                    key,
                    value_raw,
                    value_numeric,
                    explicit_assignment,
                    negated_value,
                });
            }
        }
    }

    None
}

fn values_are_opposite_states(a: &str, b: &str) -> bool {
    if a == b {
        return false;
    }
    let pair = if a < b { (a, b) } else { (b, a) };
    matches!(
        pair,
        ("false", "true")
            | ("no", "yes")
            | ("off", "on")
            | ("disabled", "enabled")
            | ("active", "inactive")
            | ("active", "passive")
            | ("closed", "open")
            | ("locked", "unlocked")
            | ("allowed", "denied")
            | ("invalid", "valid")
            | ("private", "public")
            | ("async", "sync")
            | ("down", "up")
            | ("read-only", "read-write")
            | ("readonly", "readwrite")
            | ("optional", "required")
            | ("lenient", "strict")
            | ("auto", "manual")
            | ("local", "remote")
    )
}

fn value_looks_like_predicate_phrase(val: &str) -> bool {
    let first = val.split_whitespace().next().unwrap_or("");
    matches!(
        first,
        "on" | "in"
            | "at"
            | "for"
            | "with"
            | "by"
            | "from"
            | "during"
            | "when"
            | "because"
            | "after"
            | "before"
            | "used"
            | "needed"
            | "required"
            | "located"
            | "running"
            | "waiting"
            | "failing"
            | "working"
            | "currently"
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AssertionComparison {
    Agree,
    Disagree,
    Inconclusive,
}

fn compare_claim_assertions(a: &ClaimAssertion, b: &ClaimAssertion) -> AssertionComparison {
    if a.key != b.key {
        return AssertionComparison::Inconclusive;
    }

    if let (Some(na), Some(nb)) = (a.value_numeric.as_ref(), b.value_numeric.as_ref()) {
        if a.negated_value != b.negated_value {
            let eq = compare_single_numeric(na, nb).status == VerifyStatus::Verified;
            return if eq {
                AssertionComparison::Disagree
            } else {
                AssertionComparison::Inconclusive
            };
        }
        let ab = compare_single_numeric(na, nb);
        let ba = compare_single_numeric(nb, na);
        if ab.is_mismatch() || ba.is_mismatch() {
            return AssertionComparison::Disagree;
        }
        if ab.status == VerifyStatus::Verified && ba.status == VerifyStatus::Verified {
            return AssertionComparison::Agree;
        }
        return AssertionComparison::Inconclusive;
    }

    if a.negated_value != b.negated_value {
        return if a.value_raw == b.value_raw {
            AssertionComparison::Disagree
        } else {
            AssertionComparison::Inconclusive
        };
    }

    if a.value_raw == b.value_raw {
        return AssertionComparison::Agree;
    }

    if values_are_opposite_states(&a.value_raw, &b.value_raw) {
        return AssertionComparison::Disagree;
    }

    if value_looks_like_predicate_phrase(&a.value_raw)
        || value_looks_like_predicate_phrase(&b.value_raw)
    {
        return AssertionComparison::Inconclusive;
    }

    let a_words = a.value_raw.split_whitespace().count();
    let b_words = b.value_raw.split_whitespace().count();
    let key_words = a.key.split_whitespace().count();
    if a_words <= 3
        && b_words <= 3
        && (a.explicit_assignment || b.explicit_assignment || key_words >= 2)
    {
        AssertionComparison::Disagree
    } else {
        AssertionComparison::Inconclusive
    }
}

fn extract_numeric_skeleton(text: &str) -> (Vec<String>, Vec<NumericConstraint>) {
    let tokens = tokenize_constraint_text(text);
    let mut skeleton = Vec::with_capacity(tokens.len());
    let mut nums = Vec::new();
    let mut idx = 0usize;
    while idx < tokens.len() {
        match &tokens[idx] {
            LexToken::Number {
                value,
                attached_unit,
            } => {
                let op = word_operator_before(&tokens, idx, None);
                let mut unit = attached_unit.clone();
                if unit.is_none() {
                    if let Some((canon, consumed)) = standalone_unit_after(&tokens, idx) {
                        unit = Some(canon.to_owned());
                        idx += consumed;
                    }
                }
                nums.push(NumericConstraint {
                    op,
                    value: *value,
                    unit,
                });
                skeleton.push("#".to_owned());
            }
            LexToken::Word(w) => skeleton.push(w.clone()),
            LexToken::Op(_) | LexToken::Arrow | LexToken::Sep => {}
        }
        idx += 1;
    }
    (skeleton, nums)
}

fn compare_numeric_skeletons(text_a: &str, text_b: &str) -> AssertionComparison {
    let (skel_a, nums_a) = extract_numeric_skeleton(text_a);
    if nums_a.is_empty() {
        return AssertionComparison::Inconclusive;
    }
    let (skel_b, nums_b) = extract_numeric_skeleton(text_b);
    if nums_a.len() != nums_b.len() || skel_a != skel_b {
        return AssertionComparison::Inconclusive;
    }
    let word_count = skel_a.iter().filter(|t| t.as_str() != "#").count();
    if word_count == 0 {
        return AssertionComparison::Inconclusive;
    }

    let mut all_verified = true;
    for (na, nb) in nums_a.iter().zip(nums_b.iter()) {
        let ab = compare_single_numeric(na, nb);
        let ba = compare_single_numeric(nb, na);
        if ab.is_mismatch() || ba.is_mismatch() {
            return AssertionComparison::Disagree;
        }
        if ab.status != VerifyStatus::Verified || ba.status != VerifyStatus::Verified {
            all_verified = false;
        }
    }
    if all_verified {
        AssertionComparison::Agree
    } else {
        AssertionComparison::Inconclusive
    }
}

/// Returns `true` when two plain-text or empty-result claims assert differing values
/// for the same property/key (e.g. `"server listen port is 8080"` vs `"server listen port is 9090"`).
pub fn claims_disagree_on_value(text_a: &str, text_b: &str) -> bool {
    if normalize_claim_text(text_a) == normalize_claim_text(text_b) {
        return false;
    }
    if let (Some(a), Some(b)) = (
        extract_claim_assertion(text_a),
        extract_claim_assertion(text_b),
    ) {
        match compare_claim_assertions(&a, &b) {
            AssertionComparison::Disagree => return true,
            AssertionComparison::Agree => return false,
            AssertionComparison::Inconclusive => {}
        }
    }
    compare_numeric_skeletons(text_a, text_b) == AssertionComparison::Disagree
}

/// Returns `true` when two empty-result memories filed under the exact same structured
/// `(topic, subject, situation, action)` disagree (excluding identical normalized text
/// or unit-equivalent claims like `1000 ms` vs `1 s`).
pub fn structured_empty_result_claims_conflict(text_a: &str, text_b: &str) -> bool {
    if normalize_claim_text(text_a) == normalize_claim_text(text_b) {
        return false;
    }
    if let (Some(a), Some(b)) = (
        extract_claim_assertion(text_a),
        extract_claim_assertion(text_b),
    ) {
        if compare_claim_assertions(&a, &b) == AssertionComparison::Agree {
            return false;
        }
    }
    if compare_numeric_skeletons(text_a, text_b) == AssertionComparison::Agree {
        return false;
    }
    true
}

