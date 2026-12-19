//! Hybrid lexical + semantic retrieval, constraint verification, conflict detection,
//! and attribution construction for [`Session::fetch`].

use super::Session;
use crate::core::atom::{Atom, ProofLevel, encode_ternary_band};
use crate::core::compiler::{
    CompiledFetchQuery, FetchQuery, normalize_tokens, resolve_effective_origin,
    validate_and_compile_fetch,
};
use crate::core::error::Error;
use crate::core::types::{FetchHit, FetchResponse, PartBreakdown};
use crate::retrieval::constraints::{
    ConstraintRecord, VerifyDecision, VerifyStatus, claims_disagree_on_value, extract_constraint,
    normalize_claim_text, opposite_operation_context_supported, parse_constraint_json,
    query_opposite_operations, query_same_operations, structured_empty_result_claims_conflict,
    verify_hit_gate,
};
use crate::retrieval::index::{
    FetchConfig, FetchIndexHit, FetchIndexResult, FetchParams, FetchStatus, MatchTier,
    collect_conflict_involved_filtered, dedup_stage1_hits, fetch_primary_cmp,
    has_strong_trusted_hit, merge_fetch_results, merge_lexical_and_semantic_results,
    merge_shortlists, rerank_semantic_shortlist, validity_intervals_overlap,
};
use crate::retrieval::semantic::{SemanticQuery, SemanticRerankQuery};
use crate::retrieval::terms::{ExpandedQueryText, RetrievalAttribution, expand_query_texts};
use crate::storage::normalize_stored_origin;
use rusqlite::{OptionalExtension, params};
use std::collections::{HashMap, HashSet};

const OPPOSITE_ACTION_WARNING: &str = "opposite_action";
const OPPOSITE_OP_SHORTLIST_CAP: usize = 32;

#[derive(Debug, Clone)]
struct EventRowData {
    position: i64,
    event_id: String,
    origin_id: String,
    lineage_id: Option<String>,
    valid_from: Option<i64>,
    valid_until: Option<i64>,
    topic: String,
    subject: String,
    situation: String,
    action: String,
    result: String,
    text: String,
    constraint: ConstraintRecord,
}

fn effective_situation_text(row: &EventRowData) -> &str {
    if !row.situation.is_empty() {
        row.situation.as_str()
    } else {
        row.text.trim()
    }
}

fn resolve_row_constraint(
    stored_json: &str,
    situation: &str,
    action: &str,
    text: &str,
) -> ConstraintRecord {
    if !stored_json.is_empty() {
        if let Some(parsed) = parse_constraint_json(stored_json) {
            return parsed;
        }
    }
    extract_constraint(situation, action, text)
}

fn clip_utf8_chars(text: &str, max_chars: usize) -> (String, bool) {
    if max_chars == 0 {
        return (String::new(), !text.is_empty());
    }
    match text.char_indices().nth(max_chars) {
        Some((byte_idx, _)) => (text[..byte_idx].to_owned(), true),
        None => (text.to_owned(), false),
    }
}


#[derive(Default)]
struct FetchRowCache {
    rows: HashMap<u64, Option<EventRowData>>,
    verify_decisions: HashMap<u64, VerifyDecision>,
}

impl FetchRowCache {
    fn get_or_load<'a>(
        &'a mut self,
        session: &Session,
        jid: u64,
    ) -> Result<Option<&'a EventRowData>, Error> {
        if let std::collections::hash_map::Entry::Vacant(slot) = self.rows.entry(jid) {
            let loaded = session.load_event_row_data(jid as i64)?;
            slot.insert(loaded);
        }
        Ok(self.rows.get(&jid).and_then(Option::as_ref))
    }

    /// Run the single unified verify gate for a candidate hit against the query.
    fn verify_hit(
        &mut self,
        session: &Session,
        compiled: &CompiledFetchQuery,
        hit: &FetchIndexHit,
    ) -> Result<Option<VerifyDecision>, Error> {
        if let Some(cached) = self.verify_decisions.get(&hit.journal_id) {
            return Ok(Some(cached.clone()));
        }
        let Some(row) = self.get_or_load(session, hit.journal_id)? else {
            return Ok(None);
        };
        let mem_sit = effective_situation_text(row);
        let decision = verify_hit_gate(
            &compiled.constraint,
            &compiled.situation_text,
            &compiled.action_text,
            &row.constraint,
            mem_sit,
            &row.action,
            &row.text,
        );
        self.verify_decisions
            .insert(hit.journal_id, decision.clone());
        Ok(Some(decision))
    }

    /// Check whether two retrieved memories are mutually compatible through the same verify gate.
    fn verify_pair_compatible(
        &mut self,
        session: &Session,
        a_jid: u64,
        b_jid: u64,
    ) -> Result<bool, Error> {
        let Some(a_row) = self.get_or_load(session, a_jid)?.cloned() else {
            return Ok(false);
        };
        let Some(b_row) = self.get_or_load(session, b_jid)?.cloned() else {
            return Ok(false);
        };
        let decision = verify_hit_gate(
            &a_row.constraint,
            effective_situation_text(&a_row),
            &a_row.action,
            &b_row.constraint,
            effective_situation_text(&b_row),
            &b_row.action,
            &b_row.text,
        );
        Ok(!decision.is_mismatch())
    }
}

fn record_applied_terms(
    map: &mut HashMap<u64, Vec<(String, String)>>,
    jid: u64,
    terms: &[(String, String)],
) {
    if terms.is_empty() {
        return;
    }
    let entry = map.entry(jid).or_default();
    for pair in terms {
        if !entry.contains(pair) {
            entry.push(pair.clone());
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_fetch_hit(
    hit: &FetchIndexHit,
    row: &EventRowData,
    decision: &VerifyDecision,
    paired_with: Option<String>,
    snippet_chars: usize,
    query_text: &str,
    compiled: &CompiledFetchQuery,
    applied_terms: Vec<(String, String)>,
) -> FetchHit {
    let (snippet, text_truncated) = clip_utf8_chars(&row.text, snippet_chars);
    let is_mismatch = hit.opposite_action || decision.is_mismatch();
    let warning = if is_mismatch {
        Some(OPPOSITE_ACTION_WARNING.to_owned())
    } else {
        None
    };
    let verify_status = if is_mismatch {
        VerifyStatus::Mismatch.as_str().to_owned()
    } else {
        decision.status.as_str().to_owned()
    };
    let verify_reason = if is_mismatch {
        decision.reason.clone()
    } else {
        None
    };
    let constraint = (!row.constraint.is_empty()).then(|| row.constraint.clone());
    let attribution = RetrievalAttribution {
        query_text: query_text.to_owned(),
        query_topic: compiled.topic_slug.clone(),
        query_subject: compiled.subject_slug.clone(),
        query_situation: compiled.situation_text.clone(),
        query_action: compiled.action_text.clone(),
        memory_event_id: Some(row.event_id.clone()),
        memory_topic: (!row.topic.is_empty()).then(|| row.topic.clone()),
        memory_subject: (!row.subject.is_empty()).then(|| row.subject.clone()),
        memory_situation: effective_situation_text(row).to_owned(),
        memory_action: row.action.clone(),
        match_kind: Some(hit.match_kind.as_str().to_owned()),
        applied_terms,
        query_constraint: (!compiled.constraint.is_empty()).then(|| compiled.constraint.clone()),
        memory_constraint: constraint.clone(),
    };

    FetchHit {
        event_id: row.event_id.clone(),
        position: row.position,
        tier: hit.tier.as_str().to_owned(),
        match_kind: hit.match_kind.as_str().to_owned(),
        similarity_pct: hit.similarity_pct,
        kind: hit.meta.kind.as_str().to_owned(),
        outcome: hit.meta.outcome.as_str().to_owned(),
        proof: hit.meta.proof.as_str().to_owned(),
        support: hit.support,
        origin_id: row.origin_id.clone(),
        lineage_id: row.lineage_id.clone(),
        valid_from: row.valid_from,
        valid_until: row.valid_until,
        topic: row.topic.clone(),
        subject: row.subject.clone(),
        situation: row.situation.clone(),
        action: row.action.clone(),
        result: row.result.clone(),
        snippet,
        text_truncated,
        paired_with,
        exception_ids: Vec::new(),
        warning,
        verify_status,
        verify_reason,
        constraint,
        why: PartBreakdown {
            eff_dist: hit.eff_dist,
            situation_bits: hit.situation_bits,
            action_bits: hit.action_bits,
            topic_matched: hit.topic_matched,
            subject_matched: hit.subject_matched,
            widened: hit.widened,
        },
        attribution,
    }
}

fn empty_no_match(indexed_through: i64) -> FetchResponse {
    FetchResponse {
        status: FetchStatus::NoMatch.as_str().to_owned(),
        hits: Vec::new(),
        widened: false,
        truncated: false,
        indexed_through,
        omitted_conflict_ids: Vec::new(),
    }
}

fn compile_expanded_fetch_variant(
    base: &CompiledFetchQuery,
    expanded: &ExpandedQueryText,
) -> CompiledFetchQuery {
    let sit_tokens = if expanded.situation.is_empty() {
        Vec::new()
    } else {
        normalize_tokens(&expanded.situation)
    };
    let act_tokens = if expanded.action.is_empty() {
        Vec::new()
    } else {
        normalize_tokens(&expanded.action)
    };
    let query_atom = Atom::new(
        base.topic_hash.unwrap_or(0),
        base.subject_hash.unwrap_or(0),
        encode_ternary_band::<12>(&sit_tokens),
        encode_ternary_band::<8>(&act_tokens),
        encode_ternary_band::<8>(&[]),
        base.query_atom.meta(),
        0,
        0,
    );
    CompiledFetchQuery {
        topic_slug: base.topic_slug.clone(),
        subject_slug: base.subject_slug.clone(),
        topic_hash: base.topic_hash,
        subject_hash: base.subject_hash,
        query_atom,
        has_situation: !sit_tokens.is_empty(),
        has_action: !act_tokens.is_empty(),
        situation_text: expanded.situation.clone(),
        action_text: expanded.action.clone(),
        constraint: base.constraint.clone(),
    }
}

impl Session {
    fn check_strong_trusted_lexical(
        &self,
        compiled: &CompiledFetchQuery,
        lex_res: &mut FetchIndexResult,
        cache: &mut FetchRowCache,
    ) -> Result<(bool, bool), Error> {
        if lex_res.status == FetchStatus::NoMatch || lex_res.hits.is_empty() {
            return Ok((false, false));
        }
        let needs_verify =
            compiled.has_situation || compiled.has_action || !compiled.constraint.is_empty();
        if !needs_verify {
            return Ok((has_strong_trusted_hit(&lex_res.hits), false));
        }
        let mut any_downgraded = false;
        for hit in &mut lex_res.hits {
            if hit.tier != MatchTier::Strong
                || hit.opposite_action
                || hit.meta.proof < ProofLevel::DirectObservation
            {
                continue;
            }
            match cache.verify_hit(self, compiled, hit)? {
                Some(decision) if !decision.is_mismatch() => return Ok((true, any_downgraded)),
                Some(_) => {
                    hit.tier = MatchTier::Weak;
                    hit.opposite_action = true;
                    any_downgraded = true;
                }
                None => {}
            }
        }
        Ok((false, any_downgraded))
    }

    fn has_adequate_positive_match(
        &self,
        compiled: &CompiledFetchQuery,
        index_res: &mut FetchIndexResult,
        cache: &mut FetchRowCache,
    ) -> Result<(bool, bool), Error> {
        if index_res.status == FetchStatus::NoMatch || index_res.hits.is_empty() {
            return Ok((false, false));
        }
        let needs_verify =
            compiled.has_situation || compiled.has_action || !compiled.constraint.is_empty();
        let mut any_downgraded = false;
        for hit in &mut index_res.hits {
            if hit.opposite_action
                || hit.tier < MatchTier::Partial
                || hit.meta.proof < ProofLevel::DirectObservation
            {
                continue;
            }
            if !needs_verify {
                return Ok((true, any_downgraded));
            }
            match cache.verify_hit(self, compiled, hit)? {
                Some(decision) if !decision.is_mismatch() => return Ok((true, any_downgraded)),
                Some(_) => {
                    hit.tier = MatchTier::Weak;
                    hit.opposite_action = true;
                    any_downgraded = true;
                }
                None => {}
            }
        }
        Ok((false, any_downgraded))
    }

    #[allow(clippy::too_many_arguments)]
    fn collect_verified_same_operation_action_hits(
        &self,
        compiled: &CompiledFetchQuery,
        expanded_variants: &[CompiledFetchQuery],
        query_subject: &str,
        fetch_params: &FetchParams<'_>,
        existing_hits: &[FetchIndexHit],
        cache: &mut FetchRowCache,
    ) -> Result<Vec<FetchIndexHit>, Error> {
        if compiled.has_action || !compiled.has_situation {
            return Ok(Vec::new());
        }
        let mut same_ops = query_same_operations(
            &compiled.constraint,
            &compiled.situation_text,
            &compiled.action_text,
        );
        for variant in expanded_variants {
            for op in query_same_operations(
                &variant.constraint,
                &variant.situation_text,
                &variant.action_text,
            ) {
                if !same_ops.contains(&op) {
                    same_ops.push(op);
                }
            }
        }
        if same_ops.is_empty() {
            return Ok(Vec::new());
        }

        let query_action_band = encode_ternary_band::<8>(&normalize_tokens(&compiled.situation_text));
        let excluded_jids: HashSet<u64> = existing_hits.iter().map(|h| h.journal_id).collect();
        let raw_candidates = {
            let state = self.shared.state.read().unwrap();
            state.index.collect_same_operation_action_candidates(
                fetch_params,
                &same_ops,
                query_action_band,
                &excluded_jids,
                OPPOSITE_OP_SHORTLIST_CAP,
            )
        };
        if raw_candidates.is_empty() {
            return Ok(Vec::new());
        }

        let mut verified: Vec<FetchIndexHit> = Vec::new();
        for mut hit in raw_candidates {
            let Some(row) = cache.get_or_load(self, hit.journal_id)?.cloned() else {
                continue;
            };
            if row.action.trim().is_empty() {
                continue;
            }
            let mem_sit = effective_situation_text(&row);
            let context_ok = std::iter::once(compiled)
                .chain(expanded_variants.iter())
                .any(|q| {
                    opposite_operation_context_supported(
                        &q.constraint,
                        &q.situation_text,
                        &q.action_text,
                        query_subject,
                        &row.constraint,
                        mem_sit,
                        &row.action,
                        &row.subject,
                        hit.subject_matched,
                    )
                });
            if !context_ok {
                continue;
            }
            if fetch_params.config.verify_constraints {
                if let Some(decision) = cache.verify_hit(self, compiled, &hit)? {
                    if decision.is_mismatch() {
                        hit.tier = MatchTier::Weak;
                        hit.opposite_action = true;
                    }
                }
            }
            verified.push(hit);
        }

        if verified.is_empty() {
            return Ok(Vec::new());
        }
        let mut deduped = dedup_stage1_hits(verified);
        let bw = fetch_params.config.dist_band_width;
        deduped.sort_by(|a, b| fetch_primary_cmp(a, b, bw));
        Ok(deduped)
    }

    #[allow(clippy::too_many_arguments)]
    fn collect_verified_opposite_operation_hits(
        &self,
        compiled: &CompiledFetchQuery,
        expanded_variants: &[CompiledFetchQuery],
        query_subject: &str,
        fetch_params: &FetchParams<'_>,
        existing_hits: &[FetchIndexHit],
        query_sem: Option<&SemanticQuery>,
        cache: &mut FetchRowCache,
    ) -> Result<Vec<FetchIndexHit>, Error> {
        let mut opp_ops = query_opposite_operations(
            &compiled.constraint,
            &compiled.situation_text,
            &compiled.action_text,
        );
        for variant in expanded_variants {
            for op in query_opposite_operations(
                &variant.constraint,
                &variant.situation_text,
                &variant.action_text,
            ) {
                if !opp_ops.contains(&op) {
                    opp_ops.push(op);
                }
            }
        }
        if opp_ops.is_empty() {
            return Ok(Vec::new());
        }

        let excluded_jids: HashSet<u64> = existing_hits.iter().map(|h| h.journal_id).collect();
        let raw_candidates = {
            let state = self.shared.state.read().unwrap();
            let sem_ref = self.shared.encoder.as_ref().map(|_| &state.semantic);
            state.index.collect_opposite_operation_candidates(
                fetch_params,
                &opp_ops,
                &excluded_jids,
                sem_ref,
                query_sem,
                OPPOSITE_OP_SHORTLIST_CAP,
            )
        };
        if raw_candidates.is_empty() {
            return Ok(Vec::new());
        }

        let mut verified: Vec<FetchIndexHit> = Vec::new();
        for mut hit in raw_candidates {
            let Some(row) = cache.get_or_load(self, hit.journal_id)?.cloned() else {
                continue;
            };
            let mem_sit = effective_situation_text(&row);
            let context_ok = std::iter::once(compiled)
                .chain(expanded_variants.iter())
                .any(|q| {
                    opposite_operation_context_supported(
                        &q.constraint,
                        &q.situation_text,
                        &q.action_text,
                        query_subject,
                        &row.constraint,
                        mem_sit,
                        &row.action,
                        &row.subject,
                        hit.subject_matched,
                    )
                });
            if !context_ok {
                continue;
            }
            let Some(decision) = cache.verify_hit(self, compiled, &hit)? else {
                continue;
            };
            if !decision.is_mismatch() {
                continue;
            }
            hit.tier = MatchTier::Weak;
            hit.opposite_action = true;
            verified.push(hit);
        }

        if verified.is_empty() {
            return Ok(Vec::new());
        }
        let mut deduped = dedup_stage1_hits(verified);
        let bw = fetch_params.config.dist_band_width;
        deduped.sort_by(|a, b| fetch_primary_cmp(a, b, bw));
        Ok(deduped)
    }

    fn has_any_valid_trusted(
        &self,
        compiled: &CompiledFetchQuery,
        hits: &[FetchIndexHit],
        cache: &mut FetchRowCache,
    ) -> Result<bool, Error> {
        let needs_verify =
            compiled.has_situation || compiled.has_action || !compiled.constraint.is_empty();
        if !needs_verify {
            return Ok(hits
                .iter()
                .any(|h| !h.opposite_action && h.meta.proof >= ProofLevel::DirectObservation));
        }
        for hit in hits {
            if hit.opposite_action || hit.meta.proof < ProofLevel::DirectObservation {
                continue;
            }
            if cache
                .verify_hit(self, compiled, hit)?
                .is_some_and(|d| !d.is_mismatch())
            {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn effective_merged_rel_cutoff(
        &self,
        compiled: &CompiledFetchQuery,
        hits: &[FetchIndexHit],
        fallback_rel_cutoff: u16,
        cache: &mut FetchRowCache,
    ) -> Result<u16, Error> {
        let needs_verify =
            compiled.has_situation || compiled.has_action || !compiled.constraint.is_empty();
        if !needs_verify || hits.is_empty() {
            return Ok(fallback_rel_cutoff);
        }
        let mut trusted_order: Vec<usize> = hits
            .iter()
            .enumerate()
            .filter(|(_, h)| !h.opposite_action && h.meta.proof >= ProofLevel::DirectObservation)
            .map(|(idx, _)| idx)
            .collect();
        trusted_order.sort_unstable_by_key(|&idx| hits[idx].eff_dist);

        for idx in trusted_order {
            if cache
                .verify_hit(self, compiled, &hits[idx])?
                .is_some_and(|d| !d.is_mismatch())
            {
                return Ok(hits[idx]
                    .eff_dist
                    .saturating_add(FetchConfig::DEFAULT.sem_rel_delta));
            }
        }
        let best_any = hits.iter().map(|h| h.eff_dist).min().unwrap_or(0);
        Ok(best_any.saturating_add(FetchConfig::DEFAULT.sem_rel_delta))
    }

    #[allow(clippy::too_many_arguments)]
    fn detect_value_conflicts(
        &self,
        compiled: &CompiledFetchQuery,
        query_needs_verify: bool,
        hits: &[FetchIndexHit],
        rel_cutoff: u16,
        any_trusted: bool,
        cache: &mut FetchRowCache,
        has_conflict: &mut bool,
        conflict_involved: &mut [bool],
    ) -> Result<(), Error> {
        let mut eligible: Vec<usize> = Vec::new();
        for (idx, hit) in hits.iter().enumerate() {
            if hit.opposite_action {
                continue;
            }
            if any_trusted && hit.meta.proof < ProofLevel::DirectObservation {
                continue;
            }
            if hit.eff_dist > rel_cutoff && hit.tier != MatchTier::Strong {
                continue;
            }
            eligible.push(idx);
        }
        if eligible.len() < 2 {
            return Ok(());
        }

        let mut loaded: Vec<(usize, EventRowData)> = Vec::with_capacity(eligible.len());
        for idx in eligible {
            let hit = &hits[idx];
            if query_needs_verify {
                let passes = cache
                    .verify_hit(self, compiled, hit)?
                    .is_some_and(|d| !d.is_mismatch());
                if !passes {
                    continue;
                }
            }
            if let Some(row) = cache.get_or_load(self, hit.journal_id)?.cloned() {
                loaded.push((idx, row));
            }
        }
        if loaded.len() < 2 {
            return Ok(());
        }

        for a_pos in 0..loaded.len() {
            let (i, ref row_i) = loaded[a_pos];
            let hi = &hits[i];
            for &(j, ref row_j) in &loaded[a_pos + 1..] {
                let hj = &hits[j];
                let within_cutoff = (hi.eff_dist <= rel_cutoff && hj.eff_dist <= rel_cutoff)
                    || (hi.tier == MatchTier::Strong && hj.tier == MatchTier::Strong);
                if !within_cutoff {
                    continue;
                }
                if !validity_intervals_overlap(
                    hi.valid_from,
                    hi.valid_until,
                    hj.valid_from,
                    hj.valid_until,
                ) {
                    continue;
                }
                if !row_i.topic.is_empty()
                    && !row_j.topic.is_empty()
                    && row_i.topic != row_j.topic
                {
                    continue;
                }
                if !row_i.subject.is_empty()
                    && !row_j.subject.is_empty()
                    && row_i.subject != row_j.subject
                {
                    continue;
                }

                let both_empty_result =
                    row_i.result.trim().is_empty() && row_j.result.trim().is_empty();
                let conflicts = if both_empty_result {
                    let same_structured_key = row_i.topic == row_j.topic
                        && row_i.subject == row_j.subject
                        && row_i.situation == row_j.situation
                        && row_i.action == row_j.action
                        && (!row_i.situation.is_empty() || !row_i.action.is_empty());

                    if same_structured_key {
                        structured_empty_result_claims_conflict(&row_i.text, &row_j.text)
                    } else {
                        claims_disagree_on_value(&row_i.text, &row_j.text)
                    }
                } else {
                    let same_situation = normalize_claim_text(&row_i.situation)
                        == normalize_claim_text(&row_j.situation);
                    if !same_situation {
                        false
                    } else {
                        let res_conflict = !row_i.result.trim().is_empty()
                            && !row_j.result.trim().is_empty()
                            && claims_disagree_on_value(&row_i.result, &row_j.result);
                        let act_conflict = !row_i.action.trim().is_empty()
                            && !row_j.action.trim().is_empty()
                            && claims_disagree_on_value(&row_i.action, &row_j.action);
                        res_conflict
                            || act_conflict
                            || claims_disagree_on_value(&row_i.text, &row_j.text)
                    }
                };

                if conflicts {
                    conflict_involved[i] = true;
                    conflict_involved[j] = true;
                    *has_conflict = true;
                }
            }
        }

        Ok(())
    }

    fn load_event_row_data(&self, pos: i64) -> Result<Option<EventRowData>, Error> {
        let row = self
            .db
            .prepare_cached(
                "SELECT position, event_id, author, origin_id, lineage_id,
                        valid_from, valid_until, constraint_json,
                        topic, subject, situation, action, result, text
                 FROM events
                 WHERE scope = ?1 AND position = ?2",
            )?
            .query_row(params![self.scope, pos], |row| {
                let author: String = row.get("author")?;
                let stored_origin: String = row.get("origin_id")?;
                let stored_lineage: String = row.get("lineage_id")?;
                let stored_constraint_json: String = row.get("constraint_json")?;
                let situation: String = row.get("situation")?;
                let action: String = row.get("action")?;
                let result: String = row.get("result")?;
                let text: String = row.get("text")?;
                let (origin_id, lineage_id) =
                    normalize_stored_origin(&author, stored_origin, stored_lineage);
                let constraint =
                    resolve_row_constraint(&stored_constraint_json, &situation, &action, &text);
                Ok(EventRowData {
                    position: row.get("position")?,
                    event_id: row.get("event_id")?,
                    origin_id,
                    lineage_id,
                    valid_from: row.get("valid_from")?,
                    valid_until: row.get("valid_until")?,
                    topic: row.get("topic")?,
                    subject: row.get("subject")?,
                    situation,
                    action,
                    result,
                    text,
                    constraint,
                })
            })
            .optional()?;
        Ok(row)
    }

    fn load_semantic_texts_batch(&self, jids: &[u64]) -> Result<Vec<(String, String)>, Error> {
        if jids.is_empty() {
            return Ok(Vec::new());
        }
        let mut by_pos: HashMap<u64, (String, String)> = HashMap::with_capacity(jids.len());
        for chunk in jids.chunks(256) {
            let mut sql = String::from(
                "SELECT position, text, situation, action FROM events WHERE scope = ?1 AND position IN (",
            );
            for (i, &jid) in chunk.iter().enumerate() {
                if i > 0 {
                    sql.push(',');
                }
                use std::fmt::Write;
                let _ = write!(sql, "{}", jid as i64);
            }
            sql.push(')');
            let mut stmt = self.db.prepare(&sql)?;
            let mut rows = stmt.query(params![self.scope])?;
            while let Some(row) = rows.next()? {
                let pos: i64 = row.get(0)?;
                let text: String = row.get(1)?;
                let situation: String = row.get(2)?;
                let action: String = row.get(3)?;
                let sit_src = if !situation.is_empty() {
                    situation
                } else {
                    text.trim().to_owned()
                };
                by_pos.insert(pos as u64, (sit_src, action));
            }
        }
        Ok(jids
            .iter()
            .map(|jid| by_pos.get(jid).cloned().unwrap_or_default())
            .collect())
    }

    fn count_distinct_origins(&self, member_jids: &[u64]) -> Result<u32, Error> {
        let mut stmt = self.db.prepare_cached(
            "SELECT author, origin_id, lineage_id
             FROM events
             WHERE scope = ?1 AND position = ?2",
        )?;
        let mut distinct: HashSet<String> = HashSet::new();
        for &jid in member_jids {
            let row: Option<(String, String, String)> = stmt
                .query_row(params![self.scope, jid as i64], |r| {
                    Ok((r.get(0)?, r.get(1)?, r.get(2)?))
                })
                .optional()?;
            if let Some((author, origin_id, lineage_id)) = row {
                let eff = resolve_effective_origin(&author, &origin_id, &lineage_id);
                distinct.insert(eff.to_owned());
            }
        }
        Ok((distinct.len() as u32).max(1))
    }

    /// Hybrid retrieval: chance-floor scoring, trust-anchored cutoff, origin dedup,
    /// rule/exception pairing, unified verify gate, conflict detection, and budget-aware packing.
    pub fn fetch(&mut self, query: FetchQuery<'_>) -> Result<FetchResponse, Error> {
        self.sync_for_read()?;
        let compiled = validate_and_compile_fetch(&query, self.splitter.as_ref())?;
        if compiled.topic_hash.is_none()
            && compiled.subject_hash.is_none()
            && !compiled.has_situation
            && !compiled.has_action
        {
            let indexed_through = self.shared.state.read().unwrap().index.indexed_through();
            return Ok(empty_no_match(indexed_through));
        }
        let as_of = query.as_of.map(|v| v.max(0) as u64);

        let mut cfg = FetchConfig::DEFAULT;
        if let Some(score_mode) = query.semantic_score_mode {
            cfg.semantic_score_mode = score_mode;
        }
        if query.max_results > cfg.sem_rerank_cap {
            cfg.sem_rerank_cap = query.max_results;
        }
        if query.max_results > cfg.sem_shortlist_cap {
            cfg.sem_shortlist_cap = query.max_results;
        }
        let fetch_params = FetchParams {
            query: &compiled.query_atom,
            has_situation: compiled.has_situation,
            has_action: compiled.has_action,
            topic_filter: compiled.topic_hash,
            subject_filter: compiled.subject_hash,
            include_retired: query.include_retired,
            as_of,
            kind_filter: query.kind_filter,
            min_proof: query.min_proof,
            config: &cfg,
        };
        let can_run_semantic = compiled.has_situation || compiled.has_action;
        let query_needs_verify =
            compiled.has_situation || compiled.has_action || !compiled.constraint.is_empty();
        let bw = FetchConfig::DEFAULT.dist_band_width;

        let mut cache = FetchRowCache::default();
        let mut hit_applied_terms: HashMap<u64, Vec<(String, String)>> = HashMap::new();
        let (indexed_through, expanded_texts, expanded_variants, mut lex_res) = {
            let state = self.shared.state.read().unwrap();
            let expanded_texts = expand_query_texts(
                &state.active_term_rules,
                &compiled.situation_text,
                &compiled.action_text,
                query.topic,
                query.subject,
            );
            let variants: Vec<CompiledFetchQuery> = expanded_texts
                .iter()
                .map(|exp| compile_expanded_fetch_variant(&compiled, exp))
                .collect();
            let mut lex = state.index.fetch_with_text(
                &fetch_params,
                &compiled.situation_text,
                &compiled.action_text,
            );
            let base_lex_dist: HashMap<u64, u16> = if variants.is_empty() {
                HashMap::new()
            } else {
                lex.hits.iter().map(|h| (h.journal_id, h.eff_dist)).collect()
            };
            for (variant, exp_text) in variants.iter().zip(&expanded_texts) {
                let variant_params = FetchParams {
                    query: &variant.query_atom,
                    has_situation: variant.has_situation,
                    has_action: variant.has_action,
                    ..fetch_params
                };
                let var_lex = state.index.fetch_with_text(
                    &variant_params,
                    &variant.situation_text,
                    &variant.action_text,
                );
                for h in &var_lex.hits {
                    let improved = base_lex_dist
                        .get(&h.journal_id)
                        .is_none_or(|&base_d| h.eff_dist < base_d);
                    if improved {
                        record_applied_terms(
                            &mut hit_applied_terms,
                            h.journal_id,
                            &exp_text.applied_terms,
                        );
                    }
                }
                lex = merge_fetch_results(lex, var_lex, fetch_params.config, None, cfg.rel_delta);
            }
            (state.index.indexed_through(), expanded_texts, variants, lex)
        };
        let (has_strong_lex, lex_downgraded) = if cfg.verify_constraints {
            self.check_strong_trusted_lexical(&compiled, &mut lex_res, &mut cache)?
        } else {
            (
                lex_res.status != FetchStatus::NoMatch && has_strong_trusted_hit(&lex_res.hits),
                false,
            )
        };

        // Skip semantic fallback only when a trusted lexical hit also passes the verify gate.
        let mut merged_modes = false;
        let mut base_sem_query: Option<SemanticQuery> = None;
        let mut index_res = if has_strong_lex {
            lex_res
        } else if can_run_semantic && self.shared.encoder.is_some() {
            let encoder = self
                .shared
                .encoder
                .as_ref()
                .expect("encoder presence checked above");
            let mut sem_pairs: Vec<(SemanticQuery, SemanticRerankQuery)> =
                Vec::with_capacity(1 + expanded_variants.len());
            sem_pairs.push(encoder.embed_query_with_rerank(
                &compiled.situation_text,
                &compiled.action_text,
                cfg.semantic_score_mode,
            ));
            for variant in &expanded_variants {
                sem_pairs.push(encoder.embed_query_with_rerank(
                    &variant.situation_text,
                    &variant.action_text,
                    cfg.semantic_score_mode,
                ));
            }
            let sem_res = if cfg.sem_rerank_enabled {
                let shortlist = {
                    let state = self.shared.state.read().unwrap();
                    if sem_pairs.len() == 1 {
                        state.index.collect_semantic_shortlist(
                            &fetch_params,
                            &state.semantic,
                            &sem_pairs[0].0,
                        )
                    } else {
                        let mut lists = Vec::with_capacity(sem_pairs.len());
                        let base_list = state.index.collect_semantic_shortlist(
                            &fetch_params,
                            &state.semantic,
                            &sem_pairs[0].0,
                        );
                        let base_sem_dist: HashMap<u64, u16> = base_list
                            .iter()
                            .map(|h| (h.journal_id, h.eff_dist))
                            .collect();
                        lists.push(base_list);
                        for (idx, (coarse_q, _)) in sem_pairs.iter().enumerate().skip(1) {
                            let v = &expanded_variants[idx - 1];
                            let p = FetchParams {
                                query: &v.query_atom,
                                has_situation: v.has_situation,
                                has_action: v.has_action,
                                ..fetch_params
                            };
                            let var_list = state.index.collect_semantic_shortlist(
                                &p,
                                &state.semantic,
                                coarse_q,
                            );
                            for h in &var_list {
                                let improved = base_sem_dist
                                    .get(&h.journal_id)
                                    .is_none_or(|&base_d| h.eff_dist < base_d);
                                if improved {
                                    record_applied_terms(
                                        &mut hit_applied_terms,
                                        h.journal_id,
                                        &expanded_texts[idx - 1].applied_terms,
                                    );
                                }
                            }
                            lists.push(var_list);
                        }
                        merge_shortlists(lists, cfg.sem_shortlist_cap)
                    }
                };
                if shortlist.is_empty() {
                    FetchIndexResult {
                        status: FetchStatus::NoMatch,
                        hits: Vec::new(),
                        widened: false,
                        rel_cutoff: 0,
                    }
                } else {
                    let jids: Vec<u64> = shortlist.iter().map(|h| h.journal_id).collect();
                    let texts = self.load_semantic_texts_batch(&jids)?;
                    let rerank_refs: Vec<&SemanticRerankQuery> =
                        sem_pairs.iter().map(|(_, rq)| rq).collect();
                    let state = self.shared.state.read().unwrap();
                    rerank_semantic_shortlist(
                        shortlist,
                        &texts,
                        &fetch_params,
                        &state.semantic,
                        &rerank_refs,
                        encoder,
                    )
                }
            } else {
                let state = self.shared.state.read().unwrap();
                let mut merged = state.index.fetch_semantic_query(
                    &fetch_params,
                    &state.semantic,
                    &sem_pairs[0].0,
                );
                let base_sem_dist: HashMap<u64, u16> = if sem_pairs.len() > 1 {
                    merged
                        .hits
                        .iter()
                        .map(|h| (h.journal_id, h.eff_dist))
                        .collect()
                } else {
                    HashMap::new()
                };
                for (idx, (coarse_q, _)) in sem_pairs.iter().enumerate().skip(1) {
                    let v = &expanded_variants[idx - 1];
                    let p = FetchParams {
                        query: &v.query_atom,
                        has_situation: v.has_situation,
                        has_action: v.has_action,
                        ..fetch_params
                    };
                    let var_sem =
                        state
                            .index
                            .fetch_semantic_query(&p, &state.semantic, coarse_q);
                    for h in &var_sem.hits {
                        let improved = base_sem_dist
                            .get(&h.journal_id)
                            .is_none_or(|&base_d| h.eff_dist < base_d);
                        if improved {
                            record_applied_terms(
                                &mut hit_applied_terms,
                                h.journal_id,
                                &expanded_texts[idx - 1].applied_terms,
                            );
                        }
                    }
                    merged = merge_fetch_results(
                        merged,
                        var_sem,
                        fetch_params.config,
                        Some(&state.semantic),
                        cfg.sem_rel_delta,
                    );
                }
                merged
            };
            base_sem_query = sem_pairs.into_iter().next().map(|(q, _)| q);
            if lex_res.status == FetchStatus::NoMatch {
                sem_res
            } else if sem_res.status == FetchStatus::NoMatch {
                lex_res
            } else {
                merged_modes = true;
                let state = self.shared.state.read().unwrap();
                merge_lexical_and_semantic_results(
                    lex_res,
                    sem_res,
                    fetch_params.config,
                    &state.semantic,
                )
            }
        } else {
            lex_res
        };

        let (mut has_adequate_match, mut post_downgraded) = if cfg.verify_constraints {
            self.has_adequate_positive_match(&compiled, &mut index_res, &mut cache)?
        } else {
            (
                index_res.status != FetchStatus::NoMatch
                    && index_res.hits.iter().any(|h| {
                        !h.opposite_action
                            && h.tier >= MatchTier::Partial
                            && h.meta.proof >= ProofLevel::DirectObservation
                    }),
                false,
            )
        };
        let mut added_opposite_candidates = false;
        if !has_adequate_match && !compiled.has_action && compiled.has_situation {
            let same_hits = self.collect_verified_same_operation_action_hits(
                &compiled,
                &expanded_variants,
                query.subject.unwrap_or(""),
                &fetch_params,
                &index_res.hits,
                &mut cache,
            )?;
            if !same_hits.is_empty() {
                added_opposite_candidates = true;
                if index_res.status == FetchStatus::NoMatch || index_res.hits.is_empty() {
                    index_res.status = FetchStatus::Matched;
                    index_res.widened = same_hits.iter().any(|h| h.widened);
                    index_res.hits = same_hits;
                } else {
                    index_res.widened |= same_hits.iter().any(|h| h.widened);
                    index_res.hits.extend(same_hits);
                }
                if cfg.verify_constraints {
                    let (now_adequate, now_downgraded) =
                        self.has_adequate_positive_match(&compiled, &mut index_res, &mut cache)?;
                    has_adequate_match = now_adequate;
                    post_downgraded |= now_downgraded;
                }
            }
        }
        if cfg.verify_constraints && !has_adequate_match {
            let opp_hits = self.collect_verified_opposite_operation_hits(
                &compiled,
                &expanded_variants,
                query.subject.unwrap_or(""),
                &fetch_params,
                &index_res.hits,
                base_sem_query.as_ref(),
                &mut cache,
            )?;
            if !opp_hits.is_empty() {
                added_opposite_candidates = true;
                if index_res.status == FetchStatus::NoMatch || index_res.hits.is_empty() {
                    index_res.status = FetchStatus::Matched;
                    index_res.widened = opp_hits.iter().any(|h| h.widened);
                    index_res.hits = opp_hits;
                } else {
                    index_res.widened |= opp_hits.iter().any(|h| h.widened);
                    index_res.hits.extend(opp_hits);
                }
            }
        }

        if index_res.status == FetchStatus::NoMatch || index_res.hits.is_empty() {
            return Ok(empty_no_match(indexed_through));
        }

        // Group each primary hit with its immediately following paired children purely in RAM.
        let mut raw_groups: Vec<(FetchIndexHit, Vec<FetchIndexHit>)> = Vec::new();
        for hit in index_res.hits {
            if let Some(p_jid) = hit.paired_with_journal_id {
                if let Some(last) = raw_groups.last_mut() {
                    if last.0.journal_id == p_jid {
                        last.1.push(hit);
                        continue;
                    }
                }
            }
            raw_groups.push((hit, Vec::new()));
        }

        if lex_downgraded || post_downgraded || added_opposite_candidates {
            raw_groups.sort_by(|a, b| fetch_primary_cmp(&a.0, &b.0, bw));
        }

        // Stage C: Lazily verify every retrieval path through the single verify gate and
        // hydrate ONLY the groups needed to fill the response budget.
        type VerifiedChild = (FetchIndexHit, EventRowData, VerifyDecision);
        type VerifiedGroup = (FetchIndexHit, EventRowData, VerifyDecision, Vec<VerifiedChild>);
        let mut verified_normal: Vec<VerifiedGroup> = Vec::new();
        let mut verified_downgraded: Vec<VerifiedGroup> = Vec::new();
        let mut selected_any_detached = false;
        let mut visited_count = 0usize;

        if query.max_results > 0 && query.max_chars > 0 {
            let any_group_has_children = raw_groups.iter().any(|(_, c)| !c.is_empty());
            let mut idx = 0usize;
            while idx < raw_groups.len() {
                if verified_normal.len() >= query.max_results {
                    if selected_any_detached {
                        verified_normal.sort_by(|a, b| fetch_primary_cmp(&a.0, &b.0, bw));
                        selected_any_detached = false;
                    }
                    let nth_hit = &verified_normal[query.max_results - 1].0;
                    let next_primary_worse =
                        fetch_primary_cmp(&raw_groups[idx].0, nth_hit, bw) != std::cmp::Ordering::Less;
                    let later_child_outranks = any_group_has_children
                        && raw_groups[idx..].iter().any(|(_, children)| {
                            children.iter().any(|c| {
                                fetch_primary_cmp(c, nth_hit, bw) == std::cmp::Ordering::Less
                            })
                        });
                    if next_primary_worse && !later_child_outranks {
                        break;
                    }
                }

                visited_count = idx + 1;
                let (p_hit_orig, children_orig) = &mut raw_groups[idx];
                idx += 1;

                let Some(p_row) = cache.get_or_load(self, p_hit_orig.journal_id)?.cloned() else {
                    continue;
                };
                if !p_hit_orig.support_member_jids.is_empty() {
                    let exact = self.count_distinct_origins(&p_hit_orig.support_member_jids)?;
                    if exact != p_hit_orig.support {
                        p_hit_orig.support = exact;
                        selected_any_detached = true;
                    }
                }
                let p_decision = if cfg.verify_constraints && query_needs_verify {
                    cache
                        .verify_hit(self, &compiled, p_hit_orig)?
                        .unwrap_or_else(VerifyDecision::unverified)
                } else {
                    VerifyDecision::unverified()
                };
                if cfg.verify_constraints && p_decision.is_mismatch() {
                    p_hit_orig.tier = MatchTier::Weak;
                    p_hit_orig.opposite_action = true;
                }

                let mut kept_children: Vec<VerifiedChild> = Vec::new();
                for c_hit in children_orig.iter_mut() {
                    let Some(c_row) = cache.get_or_load(self, c_hit.journal_id)?.cloned() else {
                        continue;
                    };
                    if !c_hit.support_member_jids.is_empty() {
                        c_hit.support = self.count_distinct_origins(&c_hit.support_member_jids)?;
                    }
                    let c_decision = if cfg.verify_constraints && query_needs_verify {
                        cache
                            .verify_hit(self, &compiled, c_hit)?
                            .unwrap_or_else(VerifyDecision::unverified)
                    } else {
                        VerifyDecision::unverified()
                    };
                    if cfg.verify_constraints && c_decision.is_mismatch() {
                        c_hit.tier = MatchTier::Weak;
                        c_hit.opposite_action = true;
                    }
                    let actions_clash = if cfg.verify_constraints {
                        let pair_compatible = cache.verify_pair_compatible(
                            self,
                            p_hit_orig.journal_id,
                            c_hit.journal_id,
                        )?;
                        c_hit.opposite_action != p_hit_orig.opposite_action || !pair_compatible
                    } else {
                        false
                    };
                    if !actions_clash {
                        kept_children.push((c_hit.clone(), c_row, c_decision));
                    } else {
                        c_hit.paired_with_journal_id = None;
                        selected_any_detached = true;
                        if c_hit.opposite_action {
                            verified_downgraded.push((
                                c_hit.clone(),
                                c_row,
                                c_decision,
                                Vec::new(),
                            ));
                        } else {
                            verified_normal.push((c_hit.clone(), c_row, c_decision, Vec::new()));
                        }
                    }
                }

                if p_hit_orig.opposite_action {
                    verified_downgraded.push((
                        p_hit_orig.clone(),
                        p_row,
                        p_decision,
                        kept_children,
                    ));
                } else {
                    verified_normal.push((p_hit_orig.clone(), p_row, p_decision, kept_children));
                }
            }
        }

        let has_unvisited_groups = visited_count < raw_groups.len();
        if query.max_results > 0
            && query.max_chars > 0
            && verified_normal.is_empty()
            && verified_downgraded.is_empty()
        {
            return Ok(empty_no_match(indexed_through));
        }

        if selected_any_detached {
            verified_normal.sort_by(|a, b| fetch_primary_cmp(&a.0, &b.0, bw));
        }
        if verified_downgraded.len() > 1 {
            verified_downgraded.sort_by(|a, b| fetch_primary_cmp(&a.0, &b.0, bw));
        }
        for (_, _, _, children) in verified_normal.iter_mut().chain(verified_downgraded.iter_mut()) {
            if children.len() > 1 {
                children.sort_by(|a, b| fetch_primary_cmp(&a.0, &b.0, bw));
            }
        }

        let mut packed: Vec<FetchHit> = Vec::new();
        let mut chars_used: usize = 0;
        let mut truncated = false;

        if query.max_results == 0 || query.max_chars == 0 {
            truncated = true;
        } else {
            let candidate_groups = verified_normal.into_iter().chain(verified_downgraded);
            for (p_idx_hit, p_row, p_decision, children) in candidate_groups {
                if packed.len() >= query.max_results {
                    truncated = true;
                    break;
                }

                let p_applied = hit_applied_terms
                    .get(&p_idx_hit.journal_id)
                    .cloned()
                    .unwrap_or_default();
                let mut primary = build_fetch_hit(
                    &p_idx_hit,
                    &p_row,
                    &p_decision,
                    None,
                    query.snippet_chars,
                    query.text,
                    &compiled,
                    p_applied,
                );
                let p_chars = primary.snippet.chars().count();
                if chars_used + p_chars > query.max_chars {
                    if packed.is_empty() {
                        let (clipped, did_clip) =
                            clip_utf8_chars(&primary.snippet, query.max_chars);
                        primary.snippet = clipped;
                        if did_clip {
                            primary.text_truncated = true;
                        }
                        truncated = true;
                    } else {
                        truncated = true;
                        break;
                    }
                }

                let parent_event_id = primary.event_id.clone();
                chars_used += primary.snippet.chars().count();
                let p_idx = packed.len();
                packed.push(primary);

                for (c_idx_hit, c_row, c_decision) in children {
                    let c_applied = hit_applied_terms
                        .get(&c_idx_hit.journal_id)
                        .cloned()
                        .unwrap_or_default();
                    let mut child = build_fetch_hit(
                        &c_idx_hit,
                        &c_row,
                        &c_decision,
                        Some(parent_event_id.clone()),
                        query.snippet_chars,
                        query.text,
                        &compiled,
                        c_applied,
                    );
                    let e_chars = child.snippet.chars().count();
                    let remaining = query.max_chars.saturating_sub(chars_used);
                    if packed.len() < query.max_results && chars_used + e_chars <= query.max_chars {
                        chars_used += e_chars;
                        packed.push(child);
                    } else if packed.len() < query.max_results && remaining >= 80 {
                        let (clipped, did_clip) = clip_utf8_chars(&child.snippet, remaining);
                        child.snippet = clipped;
                        if did_clip {
                            child.text_truncated = true;
                        }
                        truncated = true;
                        chars_used += child.snippet.chars().count();
                        packed.push(child);
                    } else {
                        packed[p_idx].exception_ids.push(child.event_id);
                        truncated = true;
                    }
                }
            }
            if has_unvisited_groups {
                truncated = true;
            }
        }

        // Stage D: Decide conflict status and omitted_conflict_ids over all applicable, trusted
        // evidence BEFORE trimming/packing, loading DB rows only for pairs that pass structural checks.
        let (final_status, omitted_conflict_ids) = if cfg.filter_conflicts {
            let total_hits: usize = raw_groups.iter().map(|(_, c)| 1 + c.len()).sum();
            let mut all_index_hits: Vec<FetchIndexHit> = Vec::with_capacity(total_hits);
            for (p_hit, children) in raw_groups {
                all_index_hits.push(p_hit);
                all_index_hits.extend(children);
            }

            if merged_modes {
                index_res.rel_cutoff = self.effective_merged_rel_cutoff(
                    &compiled,
                    &all_index_hits,
                    index_res.rel_cutoff,
                    &mut cache,
                )?;
            }

            let any_trusted =
                self.has_any_valid_trusted(&compiled, &all_index_hits, &mut cache)?;
            let mut verify_err: Option<Error> = None;
            let (mut has_conflict, mut conflict_involved) = {
                let state = self.shared.state.read().unwrap();
                collect_conflict_involved_filtered(
                    &all_index_hits,
                    index_res.rel_cutoff,
                    &cfg,
                    Some(&state.semantic),
                    any_trusted,
                    |i, j| {
                        if verify_err.is_some() {
                            return false;
                        }
                        let hit_i = &all_index_hits[i];
                        let hit_j = &all_index_hits[j];
                        if cfg.verify_constraints && query_needs_verify {
                            match cache.verify_hit(self, &compiled, hit_i) {
                                Ok(Some(d)) if !d.is_mismatch() => {}
                                Ok(_) => return false,
                                Err(err) => {
                                    verify_err = Some(err);
                                    return false;
                                }
                            }
                            match cache.verify_hit(self, &compiled, hit_j) {
                                Ok(Some(d)) if !d.is_mismatch() => {}
                                Ok(_) => return false,
                                Err(err) => {
                                    verify_err = Some(err);
                                    return false;
                                }
                            }
                        }
                        if cfg.verify_constraints {
                            match cache.verify_pair_compatible(
                                self,
                                hit_i.journal_id,
                                hit_j.journal_id,
                            ) {
                                Ok(compat) => compat,
                                Err(err) => {
                                    verify_err = Some(err);
                                    false
                                }
                            }
                        } else {
                            true
                        }
                    },
                )
            };
            if let Some(err) = verify_err {
                return Err(err);
            }

            // Channel 5: Detect value disagreements among overlapping memories (empty-result
            // claims and same-situation structured claims whose action/result values disagree).
            self.detect_value_conflicts(
                &compiled,
                cfg.verify_constraints && query_needs_verify,
                &all_index_hits,
                index_res.rel_cutoff,
                any_trusted,
                &mut cache,
                &mut has_conflict,
                &mut conflict_involved,
            )?;

            let status = if has_conflict {
                FetchStatus::Conflicted
            } else {
                FetchStatus::Matched
            };

            let packed_positions: HashSet<i64> = packed.iter().map(|h| h.position).collect();
            let mut seen_omitted: HashSet<i64> = HashSet::new();
            let mut omitted: Vec<i64> = Vec::new();
            for (idx, hit) in all_index_hits.iter().enumerate() {
                if conflict_involved[idx] {
                    let pos = hit.journal_id as i64;
                    if !packed_positions.contains(&pos) && seen_omitted.insert(pos) {
                        omitted.push(pos);
                    }
                }
            }
            (status, omitted)
        } else {
            (FetchStatus::Matched, Vec::new())
        };

        let widened = if packed.is_empty() {
            index_res.widened
        } else {
            packed.iter().any(|h| h.why.widened)
        };

        Ok(FetchResponse {
            status: final_status.as_str().to_owned(),
            hits: packed,
            widened,
            truncated,
            indexed_through,
            omitted_conflict_ids,
        })
    }
}

