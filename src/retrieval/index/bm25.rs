//! In-memory stemmed IDF/BM25 inverted index and subject/identifier scorer.
//!
//! Maintained alongside [`super::ScopeIndex`] (rebuilt on load, updated incrementally
//! on insert and retire) with zero SQLite schema changes.

use std::collections::HashMap;

const BM25_K1: f32 = 1.2;
const BM25_B: f32 = 0.35;
const MAX_DL_RATIO: f32 = 4.0;
const MAX_DOC_BODY_TOKENS: usize = 2048;
const MAX_QUERY_TOKENS: usize = 128;

#[inline]
pub(crate) fn is_bm25_stop_word(word: &str) -> bool {
    matches!(
        word,
        "a" | "about"
            | "after"
            | "already"
            | "also"
            | "an"
            | "and"
            | "any"
            | "are"
            | "as"
            | "at"
            | "be"
            | "because"
            | "been"
            | "before"
            | "being"
            | "below"
            | "between"
            | "both"
            | "but"
            | "by"
            | "can"
            | "could"
            | "did"
            | "do"
            | "does"
            | "during"
            | "each"
            | "every"
            | "for"
            | "from"
            | "had"
            | "has"
            | "have"
            | "he"
            | "her"
            | "here"
            | "him"
            | "his"
            | "how"
            | "i"
            | "if"
            | "in"
            | "into"
            | "is"
            | "it"
            | "its"
            | "just"
            | "me"
            | "more"
            | "most"
            | "my"
            | "of"
            | "on"
            | "only"
            | "or"
            | "other"
            | "our"
            | "over"
            | "own"
            | "same"
            | "she"
            | "should"
            | "so"
            | "some"
            | "still"
            | "such"
            | "than"
            | "that"
            | "the"
            | "their"
            | "them"
            | "then"
            | "there"
            | "these"
            | "they"
            | "this"
            | "those"
            | "through"
            | "to"
            | "too"
            | "under"
            | "until"
            | "us"
            | "very"
            | "was"
            | "we"
            | "were"
            | "what"
            | "when"
            | "where"
            | "whether"
            | "which"
            | "while"
            | "who"
            | "why"
            | "will"
            | "with"
            | "would"
            | "you"
            | "your"
    )
}

#[inline]
fn is_ascii_vowel(b: u8) -> bool {
    matches!(b, b'a' | b'e' | b'i' | b'o' | b'u' | b'y')
}

#[inline]
fn has_vowel(s: &str) -> bool {
    s.bytes().any(is_ascii_vowel)
}

#[inline]
fn is_undouble_consonant(b: u8) -> bool {
    matches!(b, b'b' | b'd' | b'g' | b'm' | b'n' | b'p' | b'r' | b't')
}

fn finish_verb_stem(stem: &str) -> String {
    let bytes = stem.as_bytes();
    let len = bytes.len();
    if len >= 4 && bytes[len - 1] == bytes[len - 2] && is_undouble_consonant(bytes[len - 1]) {
        return stem[..len - 1].to_owned();
    }

    // Restore silent trailing 'e' for common productive verb stem shapes
    // (e.g., produc -> produce, clos -> close, mov -> move, enabl -> enable, updat -> update).
    let restore_e = if len >= 3 {
        let tail = &bytes[len - 2..];
        let prev_is_consonant = !is_ascii_vowel(bytes[len - 2]);
        let consonant_l = bytes[len - 1] == b'l'
            && prev_is_consonant
            && !matches!(bytes[len - 2], b'l' | b'r' | b'n' | b'w' | b'h');
        consonant_l
            || matches!(
                tail,
                b"iz" | b"uc" | b"ov" | b"av" | b"ac" | b"os" | b"iv" | b"ur"
            )
            || (tail == b"at"
                && len >= 4
                && !matches!(
                    stem,
                    "format"
                        | "combat"
                        | "repeat"
                        | "treat"
                        | "cheat"
                        | "float"
                        | "bloat"
                        | "sweat"
                        | "threat"
                ))
    } else {
        false
    };

    if restore_e {
        let mut out = String::with_capacity(len + 1);
        out.push_str(stem);
        out.push('e');
        out
    } else {
        stem.to_owned()
    }
}

/// Lightweight, conservative English plural and verb-suffix stemmer.
///
/// Expects an already-lowercased alphanumeric token and avoids mangling short words
/// or identifiers (e.g. `ui`, `box`, `seed`, `string`, `status`, `press`).
pub(crate) fn stem_token(word: &str) -> String {
    if word.len() < 4 || !word.is_ascii() {
        return word.to_owned();
    }
    if word.bytes().any(|b| b.is_ascii_digit()) {
        return word.to_owned();
    }

    // Plurals & -ied
    if word.len() >= 5 && word.ends_with("ies") {
        let stem = &word[..word.len() - 3];
        if has_vowel(stem) {
            let mut out = String::with_capacity(stem.len() + 1);
            out.push_str(stem);
            out.push('y');
            return out;
        }
    }
    if word.len() >= 5 && word.ends_with("ied") {
        let stem = &word[..word.len() - 3];
        if has_vowel(stem) {
            let mut out = String::with_capacity(stem.len() + 1);
            out.push_str(stem);
            out.push('y');
            return out;
        }
    }
    if word.len() >= 5
        && (word.ends_with("shes")
            || word.ends_with("ches")
            || word.ends_with("xes")
            || word.ends_with("zes")
            || word.ends_with("sses"))
    {
        let stem = &word[..word.len() - 2];
        if stem.len() >= 3 && has_vowel(stem) {
            return stem.to_owned();
        }
    }
    if word.len() >= 6 && word.ends_with("ing") {
        let stem = &word[..word.len() - 3];
        if stem.len() >= 3 && has_vowel(stem) {
            return finish_verb_stem(stem);
        }
    }
    if word.len() >= 5 && word.ends_with("ed") && !word.ends_with("eed") {
        let stem = &word[..word.len() - 2];
        if stem.len() >= 3 && has_vowel(stem) {
            return finish_verb_stem(stem);
        }
    }
    if word.ends_with('s')
        && !word.ends_with("ss")
        && !word.ends_with("us")
        && !word.ends_with("is")
        && !word.ends_with("os")
    {
        let stem = &word[..word.len() - 1];
        if stem.len() >= 3 && has_vowel(stem) {
            return stem.to_owned();
        }
    }

    word.to_owned()
}

/// Split an alphanumeric segment on camelCase / PascalCase boundaries
/// (e.g. `InventoryUi` -> `["Inventory", "Ui"]`, `UIButton` -> `["UI", "Button"]`).
fn split_camel_case(segment: &str) -> Vec<&str> {
    if segment.is_empty() {
        return Vec::new();
    }
    let indices: Vec<(usize, char)> = segment.char_indices().collect();
    let len = indices.len();
    let mut parts = Vec::new();
    let mut start_byte = 0usize;

    for i in 1..len {
        let prev = indices[i - 1].1;
        let curr = indices[i].1;
        let next = indices.get(i + 1).map(|&(_, c)| c);

        let lower_to_upper = (prev.is_lowercase() || prev.is_ascii_digit()) && curr.is_uppercase();
        let acronym_end =
            prev.is_uppercase() && curr.is_uppercase() && next.is_some_and(char::is_lowercase);

        if lower_to_upper || acronym_end {
            let split_byte = indices[i].0;
            if split_byte > start_byte {
                parts.push(&segment[start_byte..split_byte]);
            }
            start_byte = split_byte;
        }
    }
    if start_byte < segment.len() {
        parts.push(&segment[start_byte..]);
    }
    parts
}

#[derive(Debug, Clone)]
struct ExtractedToken {
    term: String,
    is_compound_raw: bool,
}

/// Tokenize free text or identifier-rich fields by splitting punctuation/whitespace,
/// preserving raw underscore-joined identifiers alongside their split parts, splitting
/// camelCase, lowercasing, stemming, and dropping stop words.
fn tokenize_field(text: &str, max_base_tokens: usize) -> Vec<ExtractedToken> {
    if text.is_empty() || max_base_tokens == 0 {
        return Vec::new();
    }

    let mut out = Vec::new();
    let mut base_count = 0usize;

    let mut span_start: Option<usize> = None;
    for (idx, ch) in text.char_indices() {
        let is_ident_char = ch.is_alphanumeric() || ch == '_';
        if is_ident_char {
            if span_start.is_none() {
                span_start = Some(idx);
            }
        } else if let Some(start) = span_start.take() {
            emit_identifier_span(&text[start..idx], &mut out, &mut base_count, max_base_tokens);
            if base_count >= max_base_tokens {
                return out;
            }
        }
    }
    if let Some(start) = span_start {
        emit_identifier_span(&text[start..], &mut out, &mut base_count, max_base_tokens);
    }

    out
}

fn emit_identifier_span(
    raw_span: &str,
    out: &mut Vec<ExtractedToken>,
    base_count: &mut usize,
    max_base_tokens: usize,
) {
    let trimmed = raw_span.trim_matches('_');
    if trimmed.is_empty() || *base_count >= max_base_tokens {
        return;
    }

    if trimmed.contains('_') {
        let underscore_parts: Vec<&str> =
            trimmed.split('_').filter(|part| !part.is_empty()).collect();
        if underscore_parts.len() >= 2 {
            out.push(ExtractedToken {
                term: trimmed.to_lowercase(),
                is_compound_raw: true,
            });
        }
        for part in underscore_parts {
            for camel in split_camel_case(part) {
                if *base_count >= max_base_tokens {
                    return;
                }
                let lower = camel.to_lowercase();
                if lower.is_empty() || is_bm25_stop_word(&lower) {
                    continue;
                }
                let stemmed = stem_token(&lower);
                if stemmed.is_empty() || is_bm25_stop_word(&stemmed) {
                    continue;
                }
                out.push(ExtractedToken {
                    term: stemmed,
                    is_compound_raw: false,
                });
                *base_count += 1;
            }
        }
        return;
    }

    for camel in split_camel_case(trimmed) {
        if *base_count >= max_base_tokens {
            return;
        }
        let lower = camel.to_lowercase();
        if lower.is_empty() || is_bm25_stop_word(&lower) {
            continue;
        }
        let stemmed = stem_token(&lower);
        if stemmed.is_empty() || is_bm25_stop_word(&stemmed) {
            continue;
        }
        out.push(ExtractedToken {
            term: stemmed,
            is_compound_raw: false,
        });
        *base_count += 1;
    }
}

#[derive(Debug, Clone)]
pub(crate) struct Bm25TermEntry {
    pub(crate) term: String,
    pub(crate) tf_body: u16,
    pub(crate) in_subject: bool,
    pub(crate) is_subject_raw: bool,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct Bm25DocTokens {
    pub(crate) terms: Vec<Bm25TermEntry>,
    pub(crate) body_len: u32,
    pub(crate) subject_part_count: u16,
}

/// Extract normalized BM25 and subject/identifier tokens from a memory's fields.
///
/// Uses `situation` when non-empty and falls back to `text` when `situation` is empty,
/// matching Cortex's effective situation semantics.
pub(crate) fn extract_bm25_doc_tokens(
    topic: &str,
    subject: &str,
    situation: &str,
    action: &str,
    result: &str,
    text: &str,
) -> Bm25DocTokens {
    let mut map: HashMap<String, (u16, bool, bool)> = HashMap::new();
    let mut body_len = 0u32;

    let effective_situation = if !situation.trim().is_empty() {
        situation
    } else {
        text.trim()
    };

    for field in [topic, effective_situation, action, result] {
        if field.trim().is_empty() {
            continue;
        }
        for tok in tokenize_field(field, MAX_DOC_BODY_TOKENS) {
            if !tok.is_compound_raw {
                body_len = body_len.saturating_add(1);
            }
            map.entry(tok.term)
                .and_modify(|entry| {
                    entry.0 = entry.0.saturating_add(1);
                })
                .or_insert((1, false, false));
        }
    }

    let mut subject_part_count = 0u16;
    let subj_trimmed = subject.trim();
    if !subj_trimmed.is_empty() {
        let mut seen_subject_parts: HashMap<String, ()> = HashMap::new();
        for tok in tokenize_field(subj_trimmed, MAX_QUERY_TOKENS) {
            let is_base = !tok.is_compound_raw;
            if is_base && seen_subject_parts.insert(tok.term.clone(), ()).is_none() {
                subject_part_count = subject_part_count.saturating_add(1);
            }
            map.entry(tok.term)
                .and_modify(|entry| {
                    entry.1 = true;
                    if tok.is_compound_raw {
                        entry.2 = true;
                    }
                })
                .or_insert((0, true, tok.is_compound_raw));
        }

        // Identify the exact leaf identifier of the subject slug (e.g. `twig` from `twig`,
        // `inventory_ui` from `inventory_ui`, `item_transfer` from `inventory/item_transfer`).
        let leaf = subj_trimmed
            .rsplit('/')
            .next()
            .unwrap_or(subj_trimmed)
            .trim_matches('_');
        if !leaf.is_empty() {
            let leaf_lower = leaf.to_lowercase();
            let raw_key = if leaf_lower.contains('_') {
                Some(leaf_lower)
            } else if leaf_lower.chars().all(char::is_alphanumeric) && !is_bm25_stop_word(&leaf_lower)
            {
                let stemmed = stem_token(&leaf_lower);
                if !stemmed.is_empty() && !is_bm25_stop_word(&stemmed) {
                    Some(stemmed)
                } else {
                    None
                }
            } else {
                None
            };

            if let Some(key) = raw_key {
                map.entry(key)
                    .and_modify(|entry| {
                        entry.1 = true;
                        entry.2 = true;
                    })
                    .or_insert((0, true, true));
            }
        }
    }

    let terms = map
        .into_iter()
        .map(|(term, (tf_body, in_subject, is_subject_raw))| Bm25TermEntry {
            term,
            tf_body,
            in_subject,
            is_subject_raw,
        })
        .collect();

    Bm25DocTokens {
        terms,
        body_len,
        subject_part_count,
    }
}

#[derive(Debug, Clone, Copy)]
struct Bm25Posting {
    journal_id: u64,
    tf_body: u16,
    in_subject: bool,
    is_subject_raw: bool,
}

#[derive(Debug, Clone)]
struct Bm25DocMeta {
    active: bool,
    body_len: u32,
    subject_part_count: u16,
    unique_terms: Vec<u32>,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct Bm25HitScore {
    pub(super) bm25_dist: u16,
    pub(super) coverage_idf: f32,
    pub(super) subject_part_hits: u16,
    pub(super) subject_raw_matched: bool,
    pub(super) compound_id_matched: bool,
}

#[derive(Debug, Default)]
pub(super) struct Bm25QueryEval {
    pub(super) gate_zero_overlap: bool,
    pub(super) scores: HashMap<u64, Bm25HitScore>,
}

#[derive(Debug, Default)]
struct DocAccum {
    body_bm25: f32,
    matched_base_idf: f32,
    subject_matched_idf: f32,
    subject_part_hits: u16,
    subject_raw_matched: bool,
    subject_raw_idf: f32,
    compound_id_matched: bool,
}

#[inline]
fn bm25_idf(active_docs: f32, df: f32) -> f32 {
    let num = (active_docs - df).max(0.0) + 0.5;
    let den = df + 0.5;
    (1.0 + num / den).ln()
}

#[derive(Debug, Clone, Default)]
pub(crate) struct Bm25Index {
    term_to_id: HashMap<String, u32>,
    postings: Vec<Vec<Bm25Posting>>,
    doc_freq: Vec<u32>,
    docs: HashMap<u64, Bm25DocMeta>,
    active_doc_count: u64,
    active_total_body_len: u64,
}

impl Bm25Index {
    pub(crate) fn is_empty(&self) -> bool {
        self.docs.is_empty()
    }

    pub(crate) fn clear(&mut self) {
        self.term_to_id.clear();
        self.postings.clear();
        self.doc_freq.clear();
        self.docs.clear();
        self.active_doc_count = 0;
        self.active_total_body_len = 0;
    }

    pub(crate) fn ram_bytes(&self) -> usize {
        let term_bytes: usize = self
            .term_to_id
            .keys()
            .map(|k| k.capacity() + std::mem::size_of::<String>() + std::mem::size_of::<u32>() + 1)
            .sum();
        let postings_bytes: usize = self
            .postings
            .iter()
            .map(|v| v.capacity() * std::mem::size_of::<Bm25Posting>())
            .sum();
        let doc_terms_bytes: usize = self
            .docs
            .values()
            .map(|d| d.unique_terms.capacity() * std::mem::size_of::<u32>())
            .sum();
        std::mem::size_of::<Self>()
            + term_bytes
            + self.postings.capacity() * std::mem::size_of::<Vec<Bm25Posting>>()
            + postings_bytes
            + self.doc_freq.capacity() * std::mem::size_of::<u32>()
            + self.docs.capacity()
                * (std::mem::size_of::<u64>() + std::mem::size_of::<Bm25DocMeta>() + 1)
            + doc_terms_bytes
    }

    fn intern_term(&mut self, term: &str) -> u32 {
        if let Some(&id) = self.term_to_id.get(term) {
            return id;
        }
        let id = self.postings.len() as u32;
        self.term_to_id.insert(term.to_owned(), id);
        self.postings.push(Vec::new());
        self.doc_freq.push(0);
        id
    }

    /// Insert a document into the inverted index and update active DF/length stats
    /// when `is_retired` is `false`. Idempotent per `journal_id`.
    pub(crate) fn index_doc(
        &mut self,
        journal_id: u64,
        doc_tokens: &Bm25DocTokens,
        is_retired: bool,
    ) {
        if self.docs.contains_key(&journal_id) {
            return;
        }
        let mut unique_terms = Vec::with_capacity(doc_tokens.terms.len());
        for entry in &doc_tokens.terms {
            let tid = self.intern_term(&entry.term);
            unique_terms.push(tid);
            self.postings[tid as usize].push(Bm25Posting {
                journal_id,
                tf_body: entry.tf_body,
                in_subject: entry.in_subject,
                is_subject_raw: entry.is_subject_raw,
            });
            if !is_retired {
                self.doc_freq[tid as usize] = self.doc_freq[tid as usize].saturating_add(1);
            }
        }
        if !is_retired {
            self.active_doc_count = self.active_doc_count.saturating_add(1);
            self.active_total_body_len = self
                .active_total_body_len
                .saturating_add(u64::from(doc_tokens.body_len));
        }
        self.docs.insert(
            journal_id,
            Bm25DocMeta {
                active: !is_retired,
                body_len: doc_tokens.body_len,
                subject_part_count: doc_tokens.subject_part_count,
                unique_terms,
            },
        );
    }

    /// Incrementally retire a document from active DF and length statistics.
    /// Keeps postings intact so historical `as_of` / `include_retired` queries remain accurate.
    pub(crate) fn retire_doc(&mut self, journal_id: u64) {
        let Some(doc) = self.docs.get_mut(&journal_id) else {
            return;
        };
        if !doc.active {
            return;
        }
        doc.active = false;
        self.active_doc_count = self.active_doc_count.saturating_sub(1);
        self.active_total_body_len = self
            .active_total_body_len
            .saturating_sub(u64::from(doc.body_len));
        for &tid in &doc.unique_terms {
            if let Some(df) = self.doc_freq.get_mut(tid as usize) {
                *df = df.saturating_sub(1);
            }
        }
    }

    /// Score all eligible documents sharing at least one stemmed non-stopword term
    /// (or compound identifier) with the query text.
    pub(super) fn score_query<F>(
        &self,
        situation_text: &str,
        action_text: &str,
        is_eligible: F,
    ) -> Bm25QueryEval
    where
        F: Fn(u64) -> bool,
    {
        // Deduplicate query terms while preserving whether each term is a base token
        // vs. a raw compound underscore identifier.
        let mut query_terms: HashMap<String, bool> = HashMap::new();
        for field in [situation_text, action_text] {
            if field.trim().is_empty() {
                continue;
            }
            for tok in tokenize_field(field, MAX_QUERY_TOKENS) {
                query_terms
                    .entry(tok.term)
                    .and_modify(|is_raw_only| {
                        if !tok.is_compound_raw {
                            *is_raw_only = false;
                        }
                    })
                    .or_insert(tok.is_compound_raw);
            }
        }

        if query_terms.is_empty() {
            return Bm25QueryEval {
                gate_zero_overlap: true,
                scores: HashMap::new(),
            };
        }

        let n_docs = self.active_doc_count.max(1) as f32;
        let avgdl = (self.active_total_body_len as f32 / n_docs).max(1.0);
        let oov_idf = bm25_idf(n_docs, 1.0);

        let mut query_base_idf_total = 0.0f32;
        let mut lookup_plan: Vec<(u32, f32, bool)> = Vec::with_capacity(query_terms.len());

        for (term, is_compound_raw) in &query_terms {
            let term_id_opt = self.term_to_id.get(term).copied();
            let idf = match term_id_opt {
                Some(tid) => {
                    let df = self.doc_freq[tid as usize].max(1) as f32;
                    bm25_idf(n_docs, df)
                }
                None => oov_idf,
            };
            if !*is_compound_raw {
                query_base_idf_total += idf;
            }
            if let Some(tid) = term_id_opt {
                lookup_plan.push((tid, idf, *is_compound_raw));
            }
        }

        if query_base_idf_total <= 0.0 {
            // Degenerate case where only raw compounds existed; use their IDF sum.
            query_base_idf_total = lookup_plan.iter().map(|&(_, idf, _)| idf).sum::<f32>().max(oov_idf);
        }

        let mut accums: HashMap<u64, DocAccum> = HashMap::new();

        for (tid, idf, is_compound_raw) in lookup_plan {
            let list = &self.postings[tid as usize];
            for posting in list {
                let jid = posting.journal_id;
                if !is_eligible(jid) {
                    continue;
                }
                let Some(doc) = self.docs.get(&jid) else {
                    continue;
                };
                let dl_ratio = (doc.body_len as f32 / avgdl).min(MAX_DL_RATIO);
                let norm_denom = BM25_K1 * (1.0 - BM25_B + BM25_B * dl_ratio);

                let acc = accums.entry(jid).or_default();
                if posting.tf_body > 0 {
                    let tf = f32::from(posting.tf_body);
                    let tf_sat = (tf * (BM25_K1 + 1.0)) / (tf + norm_denom);
                    if is_compound_raw {
                        acc.body_bm25 += 0.5 * idf * tf_sat;
                        acc.compound_id_matched = true;
                    } else {
                        acc.body_bm25 += idf * tf_sat;
                    }
                } else if is_compound_raw {
                    acc.compound_id_matched = true;
                }

                if !is_compound_raw {
                    acc.matched_base_idf += idf;
                }

                if posting.in_subject {
                    if !is_compound_raw {
                        acc.subject_matched_idf += idf;
                        acc.subject_part_hits = acc.subject_part_hits.saturating_add(1);
                    }
                    if posting.is_subject_raw {
                        acc.subject_raw_matched = true;
                        acc.subject_raw_idf = acc.subject_raw_idf.max(idf);
                    }
                }
            }
        }

        let mut scores = HashMap::with_capacity(accums.len());
        for (jid, acc) in accums {
            let Some(doc) = self.docs.get(&jid) else {
                continue;
            };
            let coverage_idf = (acc.matched_base_idf / query_base_idf_total).clamp(0.0, 1.0);
            let body_ratio = (acc.body_bm25 / query_base_idf_total).clamp(0.0, 1.35);
            let body_score = (0.88 * body_ratio).min(0.96);

            let subject_coverage = if doc.subject_part_count > 0 {
                (f32::from(acc.subject_part_hits) / f32::from(doc.subject_part_count)).min(1.0)
            } else if acc.subject_raw_matched {
                1.0
            } else {
                0.0
            };
            let subject_query_idf_frac =
                (acc.subject_matched_idf / query_base_idf_total).clamp(0.0, 1.0);
            let subject_raw_idf_frac = (acc.subject_raw_idf / query_base_idf_total).clamp(0.0, 1.0);

            let subject_boost = if acc.subject_raw_matched {
                let idf_weight = subject_query_idf_frac.max(subject_raw_idf_frac);
                (0.28 + 0.30 * subject_coverage) * (0.50 + 0.50 * idf_weight)
            } else if acc.subject_part_hits > 0 {
                (0.24 + 0.32 * subject_coverage) * (0.50 + 0.50 * subject_query_idf_frac)
            } else {
                0.0
            };

            let identifier_boost = if acc.compound_id_matched && !acc.subject_raw_matched {
                0.18
            } else {
                0.0
            };

            let raw_signal = body_score + subject_boost + identifier_boost;
            let bm25_dist = (90.0 * (-1.6 * raw_signal).exp()).round().clamp(0.0, 88.0) as u16;

            scores.insert(
                jid,
                Bm25HitScore {
                    bm25_dist,
                    coverage_idf,
                    subject_part_hits: acc.subject_part_hits,
                    subject_raw_matched: acc.subject_raw_matched,
                    compound_id_matched: acc.compound_id_matched,
                },
            );
        }

        Bm25QueryEval {
            gate_zero_overlap: true,
            scores,
        }
    }
}
