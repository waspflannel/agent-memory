use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};

use super::conflicts::{has_fetch_conflict, hits_overlap_in_time};
use super::scoring::{compatible_hit_actions, weighted_avg};
use super::{
    FetchConfig, FetchIndexHit, FetchIndexResult, FetchParams, FetchStatus, MatchKind, MatchTier,
};
use crate::core::atom::{FLAG_COPIED, MemoryKind, Outcome, ProofLevel};
use crate::retrieval::semantic::{
    SEM_HAS_ACTION, SEM_HAS_SITUATION, SemanticBands, SemanticEncoder, SemanticIndex,
    SemanticQuery, SemanticRerankQuery, cosine_equiv_bits, cosine_unit_256, hamming_256,
    norm_asymmetric_disagreement, norm_cosine_similarity, norm_semantic_bits,
};

#[inline]
pub(crate) fn has_strong_trusted_hit(hits: &[FetchIndexHit]) -> bool {
    hits.iter().any(|h| {
        h.tier == MatchTier::Strong
            && !h.opposite_action
            && h.meta.proof >= ProofLevel::DirectObservation
    })
}

fn prefer_merged_hit(existing: &FetchIndexHit, candidate: &FetchIndexHit) -> bool {
    if existing.opposite_action && !candidate.opposite_action {
        return false;
    }
    if !existing.opposite_action && candidate.opposite_action {
        return true;
    }
    match candidate.tier.cmp(&existing.tier) {
        Ordering::Greater => true,
        Ordering::Less => false,
        Ordering::Equal => match candidate.eff_dist.cmp(&existing.eff_dist) {
            Ordering::Less => true,
            Ordering::Greater => false,
            Ordering::Equal => {
                candidate.match_kind == MatchKind::Lexical
                    && existing.match_kind != MatchKind::Lexical
            }
        },
    }
}

pub(crate) fn merge_lexical_and_semantic_results(
    lex: FetchIndexResult,
    sem: FetchIndexResult,
    cfg: &FetchConfig,
    sem_index: &SemanticIndex,
) -> FetchIndexResult {
    merge_fetch_results(lex, sem, cfg, Some(sem_index), cfg.sem_rel_delta)
}

pub(crate) fn merge_fetch_results(
    first: FetchIndexResult,
    second: FetchIndexResult,
    cfg: &FetchConfig,
    sem_index: Option<&SemanticIndex>,
    rel_delta: u16,
) -> FetchIndexResult {
    if first.status == FetchStatus::NoMatch || first.hits.is_empty() {
        return second;
    }
    if second.status == FetchStatus::NoMatch || second.hits.is_empty() {
        return first;
    }

    let mut by_journal: HashMap<u64, FetchIndexHit> =
        HashMap::with_capacity(first.hits.len() + second.hits.len());

    for hit in first.hits.into_iter().chain(second.hits) {
        let jid = hit.journal_id;
        match by_journal.get_mut(&jid) {
            Some(existing) => {
                let merged_support = existing.support.max(hit.support);
                let merged_opposite = existing.opposite_action || hit.opposite_action;
                let saved_paired = existing
                    .paired_with_journal_id
                    .or(hit.paired_with_journal_id);
                let mut merged_members = std::mem::take(&mut existing.support_member_jids);
                for &member_jid in &hit.support_member_jids {
                    if !merged_members.contains(&member_jid) {
                        merged_members.push(member_jid);
                    }
                }
                let cross_mode_dists = if existing.match_kind != hit.match_kind {
                    if existing.match_kind == MatchKind::Lexical {
                        Some((existing.eff_dist, hit.eff_dist))
                    } else {
                        Some((hit.eff_dist, existing.eff_dist))
                    }
                } else {
                    None
                };
                if prefer_merged_hit(existing, &hit) {
                    *existing = hit;
                }
                if let Some((lex_dist, sem_dist)) = cross_mode_dists {
                    // Grant a bounded agreement bonus only when BOTH a non-gated
                    // overlapping lexical hit (`lex_dist < 95`) and semantic similarity
                    // (`sem_dist < 95`) agree on the same memory.
                    if lex_dist < 95 && sem_dist < 95 {
                        let bonus = if existing.match_kind == MatchKind::Semantic {
                            ((95u16.saturating_sub(lex_dist)) / 10).min(8)
                        } else {
                            ((95u16.saturating_sub(sem_dist)) / 4).min(8)
                        };
                        if bonus > 0 {
                            existing.eff_dist = existing.eff_dist.saturating_sub(bonus);
                            existing.similarity_pct =
                                100u16.saturating_sub(existing.eff_dist.min(100)) as u8;
                        }
                    }
                }
                existing.support = merged_support;
                existing.support_member_jids = merged_members;
                existing.opposite_action = merged_opposite;
                if cfg.verify_constraints && merged_opposite {
                    existing.tier = MatchTier::Weak;
                }
                existing.paired_with_journal_id = saved_paired;
            }
            None => {
                by_journal.insert(jid, hit);
            }
        }
    }

    let present_ids: HashSet<u64> = by_journal.keys().copied().collect();
    let mut primary_roots: Vec<FetchIndexHit> = Vec::with_capacity(by_journal.len());
    let mut children_by_parent: HashMap<u64, Vec<FetchIndexHit>> = HashMap::new();

    for mut hit in by_journal.into_values() {
        let valid_parent = hit
            .paired_with_journal_id
            .filter(|&p_jid| p_jid != hit.journal_id && present_ids.contains(&p_jid));
        if let Some(p_jid) = valid_parent {
            hit.paired_with_journal_id = Some(p_jid);
            children_by_parent.entry(p_jid).or_default().push(hit);
        } else {
            hit.paired_with_journal_id = None;
            primary_roots.push(hit);
        }
    }

    // If any paired child pointed to another child rather than a root, promote orphans to roots.
    let root_ids: HashSet<u64> = primary_roots.iter().map(|r| r.journal_id).collect();
    let orphan_parents: Vec<u64> = children_by_parent
        .keys()
        .copied()
        .filter(|p_jid| !root_ids.contains(p_jid))
        .collect();
    for p_jid in orphan_parents {
        if let Some(orphans) = children_by_parent.remove(&p_jid) {
            for mut orphan in orphans {
                orphan.paired_with_journal_id = None;
                primary_roots.push(orphan);
            }
        }
    }

    primary_roots.sort_unstable_by(|a, b| fetch_primary_cmp(a, b, cfg.dist_band_width));

    let total_children: usize = children_by_parent.values().map(Vec::len).sum();
    let mut ordered_hits = Vec::with_capacity(primary_roots.len() + total_children);
    for root in primary_roots {
        let root_id = root.journal_id;
        ordered_hits.push(root);
        if let Some(mut children) = children_by_parent.remove(&root_id) {
            children.sort_unstable_by(|a, b| fetch_primary_cmp(a, b, cfg.dist_band_width));
            ordered_hits.extend(children);
        }
    }

    let best_trusted = ordered_hits
        .iter()
        .filter(|h| h.meta.proof >= ProofLevel::DirectObservation && !h.opposite_action)
        .map(|h| h.eff_dist)
        .min();
    let best_anchor = best_trusted
        .unwrap_or_else(|| ordered_hits.iter().map(|h| h.eff_dist).min().unwrap_or(0));
    let rel_cutoff = best_anchor.saturating_add(rel_delta);

    let status = if cfg.filter_conflicts
        && has_fetch_conflict(&ordered_hits, rel_cutoff, cfg, sem_index)
    {
        FetchStatus::Conflicted
    } else {
        FetchStatus::Matched
    };
    let widened = ordered_hits.iter().any(|h| h.widened);

    FetchIndexResult {
        status,
        hits: ordered_hits,
        widened,
        rel_cutoff,
    }
}

#[inline]
fn shortlist_cmp(a: &FetchIndexHit, b: &FetchIndexHit) -> Ordering {
    let a_trusted = a.meta.proof >= ProofLevel::DirectObservation;
    let b_trusted = b.meta.proof >= ProofLevel::DirectObservation;
    let a_orig = (a.meta.flags & FLAG_COPIED) == 0;
    let b_orig = (b.meta.flags & FLAG_COPIED) == 0;
    b_trusted
        .cmp(&a_trusted)
        .then_with(|| b_orig.cmp(&a_orig))
        .then_with(|| a.eff_dist.cmp(&b.eff_dist))
        .then_with(|| b.meta.proof.cmp(&a.meta.proof))
        .then_with(|| b.journal_id.cmp(&a.journal_id))
}

pub(super) struct ShortlistHeapItem(FetchIndexHit);

impl PartialEq for ShortlistHeapItem {
    fn eq(&self, other: &Self) -> bool {
        shortlist_cmp(&self.0, &other.0) == Ordering::Equal
    }
}

impl Eq for ShortlistHeapItem {}

impl Ord for ShortlistHeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        // Max-heap places the WORST shortlisted candidate at the root.
        shortlist_cmp(&self.0, &other.0)
    }
}

impl PartialOrd for ShortlistHeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

pub(super) struct ShortlistHeap {
    limit: usize,
    pub(super) cutoff_eff_dist: u16,
    heap: BinaryHeap<ShortlistHeapItem>,
}

impl ShortlistHeap {
    pub(super) fn new(limit: usize) -> Self {
        Self {
            limit,
            cutoff_eff_dist: u16::MAX,
            heap: BinaryHeap::with_capacity(limit.min(512)),
        }
    }

    #[inline]
    fn refresh_cutoff(&mut self) {
        if self.heap.len() < self.limit {
            return;
        }
        if let Some(worst) = self.heap.peek() {
            if worst.0.meta.proof >= ProofLevel::DirectObservation
                && (worst.0.meta.flags & FLAG_COPIED) == 0
            {
                self.cutoff_eff_dist = worst.0.eff_dist;
            }
        }
    }

    #[inline]
    pub(super) fn push(&mut self, hit: FetchIndexHit) {
        if self.heap.len() < self.limit {
            self.heap.push(ShortlistHeapItem(hit));
            self.refresh_cutoff();
            return;
        }
        let mut replaced = false;
        if let Some(mut worst) = self.heap.peek_mut() {
            if shortlist_cmp(&hit, &worst.0) == Ordering::Less {
                *worst = ShortlistHeapItem(hit);
                replaced = true;
            }
        }
        if replaced {
            self.refresh_cutoff();
        }
    }

    pub(super) fn into_sorted_vec(self) -> Vec<FetchIndexHit> {
        let mut out: Vec<FetchIndexHit> = self.heap.into_iter().map(|item| item.0).collect();
        out.sort_unstable_by(shortlist_cmp);
        out
    }
}

/// Merge multiple coarse shortlists (e.g. original query + expanded synonym variants),
/// keeping the best coarse score per `journal_id` and bounding the union to `cap`.
pub(crate) fn merge_shortlists(
    lists: Vec<Vec<FetchIndexHit>>,
    cap: usize,
) -> Vec<FetchIndexHit> {
    let mut by_jid: HashMap<u64, FetchIndexHit> = HashMap::new();
    for list in lists {
        for hit in list {
            match by_jid.get_mut(&hit.journal_id) {
                Some(existing) => {
                    if shortlist_cmp(&hit, existing) == Ordering::Less {
                        *existing = hit;
                    }
                }
                None => {
                    by_jid.insert(hit.journal_id, hit);
                }
            }
        }
    }
    let mut merged: Vec<FetchIndexHit> = by_jid.into_values().collect();
    merged.sort_unstable_by(shortlist_cmp);
    merged.truncate(cap.max(1));
    merged
}

/// Stage 1b: Re-embed a bounded coarse shortlist (`<= 256` candidates) on demand with the
/// local static model (`f32` unit vectors), score exact cosine similarity against one or more
/// rerank query vectors (original + optional expanded variants), apply exact rerank cutoffs,
/// and finalize down to `<= cfg.sem_rerank_cap` (default `32`) primary roots plus paired children.
pub(crate) fn rerank_semantic_shortlist(
    shortlist: Vec<FetchIndexHit>,
    texts: &[(String, String)],
    params: &FetchParams<'_>,
    sem_index: &SemanticIndex,
    rerank_queries: &[&SemanticRerankQuery],
    encoder: &SemanticEncoder,
) -> FetchIndexResult {
    if shortlist.is_empty() || rerank_queries.is_empty() {
        return FetchIndexResult {
            status: FetchStatus::NoMatch,
            hits: Vec::new(),
            widened: false,
            rel_cutoff: 0,
        };
    }

    let pairs: Vec<(&str, &str)> = texts
        .iter()
        .map(|(sit, act)| (sit.as_str(), act.as_str()))
        .collect();
    let embedded = encoder.embed_batch_unit_float(&pairs);
    let cfg = params.config;
    let any_query_has_act = rerank_queries
        .iter()
        .any(|rq| (rq.flags & SEM_HAS_ACTION) != 0);

    let mut survivors: Vec<FetchIndexHit> = Vec::with_capacity(shortlist.len());
    for (mut hit, mem_vecs) in shortlist.into_iter().zip(embedded) {
        let mem_has_sit = mem_vecs.situation.is_some();
        let mem_has_act = mem_vecs.action.is_some();
        let mem_action_present = hit.atom.has_action() || mem_has_act;

        let mut best_eval: Option<(u16, u16, Option<u16>, u16, Option<u16>, bool, bool)> = None;
        for &rq in rerank_queries {
            let q_has_sit = (rq.flags & SEM_HAS_SITUATION) != 0;
            let q_has_act = (rq.flags & SEM_HAS_ACTION) != 0;
            if (!q_has_sit && !q_has_act)
                || (!q_has_sit && q_has_act && !mem_has_act)
                || (q_has_sit && !q_has_act && !mem_has_sit)
                || (q_has_sit && q_has_act && !mem_has_sit && !mem_has_act)
            {
                continue;
            }

            let (s_norm, s_diag_bits) = if q_has_sit {
                match (rq.situation.as_ref(), mem_vecs.situation.as_ref()) {
                    (Some(qv), Some(mv)) => {
                        let cos = cosine_unit_256(qv, mv);
                        (norm_cosine_similarity(cos), cosine_equiv_bits(cos))
                    }
                    _ => (100, 128),
                }
            } else {
                (0, 0)
            };

            let (a_norm, a_diag_bits) = if q_has_act && mem_action_present {
                match (rq.action.as_ref(), mem_vecs.action.as_ref()) {
                    (Some(qv), Some(mv)) => {
                        let cos = cosine_unit_256(qv, mv);
                        (Some(norm_cosine_similarity(cos)), Some(cosine_equiv_bits(cos)))
                    }
                    _ => (Some(100), Some(128)),
                }
            } else {
                (None, None)
            };

            let band_dist: u16 = if !q_has_act {
                s_norm
            } else if !q_has_sit {
                a_norm.unwrap_or(100)
            } else if let Some(an) = a_norm {
                weighted_avg(s_norm, an, cfg.w_situation, cfg.w_action)
            } else {
                s_norm.saturating_add(cfg.sem_no_action_penalty)
            };

            let dual = q_has_sit && mem_has_sit && q_has_act && mem_has_act;
            let rerank_max = if hit.topic_matched && hit.subject_matched {
                cfg.sem_rerank_max_subject
            } else if hit.topic_matched || hit.subject_matched {
                if dual {
                    cfg.sem_rerank_max_topic_dual
                } else {
                    cfg.sem_rerank_max_topic_single
                }
            } else if dual {
                cfg.sem_rerank_max_fuzzy_dual
            } else {
                cfg.sem_rerank_max_fuzzy_single
            };

            if band_dist > rerank_max {
                continue;
            }

            if best_eval.is_none_or(|prev| band_dist < prev.0) {
                best_eval = Some((
                    band_dist,
                    s_norm,
                    a_norm,
                    s_diag_bits,
                    a_diag_bits,
                    q_has_sit,
                    q_has_act,
                ));
            }
        }

        let Some((band_dist, s_norm, a_norm, s_diag_bits, a_diag_bits, q_has_sit, _q_has_act)) =
            best_eval
        else {
            continue;
        };

        let topic_pen = match params.topic_filter {
            None => 0,
            Some(t) if hit.atom.topic() == t => 0,
            Some(_) if hit.atom.topic() == 0 => cfg.topic_untagged_penalty,
            Some(_) => cfg.topic_mismatch_penalty,
        };
        let subject_pen = match params.subject_filter {
            None => 0,
            Some(s) if hit.atom.subject() == s => 0,
            Some(_) if hit.atom.subject() == 0 => cfg.subject_untagged_penalty,
            Some(_) => cfg.subject_mismatch_penalty,
        };
        let eff_dist = band_dist
            .saturating_add(topic_pen)
            .saturating_add(subject_pen);
        let similarity_pct = 100u16.saturating_sub(eff_dist.min(100)) as u8;

        // Semantic hits remain hard-capped at MatchTier::Partial (never MatchTier::Strong).
        let tier = if !q_has_sit {
            let an = a_norm.unwrap_or(100);
            if an <= cfg.sem_partial_a_veto
                && (an <= cfg.sem_partial_a_strong || hit.subject_matched)
            {
                MatchTier::Partial
            } else {
                MatchTier::Weak
            }
        } else if !a_norm.is_some_and(|an| an > cfg.sem_partial_a_veto)
            && (s_norm <= cfg.sem_partial_s_max
                || a_norm.is_some_and(|an| {
                    an <= cfg.sem_partial_a_strong && s_norm <= cfg.sem_partial_s_with_action_max
                })
                || (hit.subject_matched && s_norm <= cfg.sem_partial_subject_s_max))
        {
            MatchTier::Partial
        } else {
            MatchTier::Weak
        };

        hit.tier = tier;
        hit.similarity_pct = similarity_pct;
        hit.eff_dist = eff_dist;
        hit.situation_bits = s_diag_bits;
        hit.action_bits = a_diag_bits;
        hit.action_norm = a_norm;
        survivors.push(hit);
    }

    finalize_fetch_hits_with_cap(
        survivors,
        params,
        any_query_has_act,
        cfg.sem_rel_delta,
        Some(sem_index),
        Some(cfg.sem_rerank_cap),
    )
}

#[inline]
pub(crate) fn fetch_primary_cmp(
    a: &FetchIndexHit,
    b: &FetchIndexHit,
    dist_band_width: u16,
) -> Ordering {
    let bw = dist_band_width.max(1);
    let a_trusted = a.meta.proof >= ProofLevel::DirectObservation;
    let b_trusted = b.meta.proof >= ProofLevel::DirectObservation;
    b_trusted
        .cmp(&a_trusted)
        .then_with(|| b.tier.cmp(&a.tier))
        .then_with(|| a.opposite_action.cmp(&b.opposite_action))
        .then_with(|| (a.eff_dist / bw).cmp(&(b.eff_dist / bw)))
        .then_with(|| b.meta.proof.cmp(&a.meta.proof))
        .then_with(|| b.support.cmp(&a.support))
        .then_with(|| a.eff_dist.cmp(&b.eff_dist))
        .then_with(|| b.journal_id.cmp(&a.journal_id))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum PairingOutcomeGroup {
    Worked,
    Failed,
    Other,
}

#[inline]
fn pairing_outcome_group(outcome: Outcome) -> PairingOutcomeGroup {
    match outcome {
        Outcome::Worked => PairingOutcomeGroup::Worked,
        Outcome::Failed => PairingOutcomeGroup::Failed,
        Outcome::Unknown | Outcome::Partial => PairingOutcomeGroup::Other,
    }
}

#[derive(Default)]
struct ActionRootBucket {
    /// Smallest index in `primary_roots` for any root in this bucket.
    first_any: Option<usize>,
    /// Smallest index in `primary_roots` for a root with no lexical action band.
    first_actionless: Option<usize>,
    /// Smallest index in `primary_roots` for each exact 8-byte lexical action band.
    by_exact_action: HashMap<[u8; 8], usize>,
    /// Earliest root index per distinct lexical action band (plus semantic-mode roots
    /// whose 256-bit semantic action band may differ), stored in ascending rank order.
    action_roots: Vec<usize>,
}

impl ActionRootBucket {
    fn insert(&mut self, root_idx: usize, root: &FetchIndexHit) {
        if self.first_any.is_none() {
            self.first_any = Some(root_idx);
        }
        if !root.atom.has_action() {
            if self.first_actionless.is_none() {
                self.first_actionless = Some(root_idx);
            }
            return;
        }
        let action = *root.atom.action();
        match self.by_exact_action.entry(action) {
            std::collections::hash_map::Entry::Vacant(slot) => {
                slot.insert(root_idx);
                self.action_roots.push(root_idx);
            }
            std::collections::hash_map::Entry::Occupied(_) => {
                if root.match_kind == MatchKind::Semantic {
                    self.action_roots.push(root_idx);
                }
            }
        }
    }

    fn find_best_parent(
        &self,
        child: &FetchIndexHit,
        primary_roots: &[FetchIndexHit],
        cfg: &FetchConfig,
        sem_index: Option<&SemanticIndex>,
    ) -> Option<usize> {
        if !child.atom.has_action() {
            return self.first_any;
        }
        let mut best = self.first_actionless;
        if let Some(&exact_idx) = self.by_exact_action.get(child.atom.action()) {
            if best.is_none_or(|b| exact_idx < b) {
                best = Some(exact_idx);
            }
        }
        if best == Some(0) {
            return best;
        }
        for &root_idx in &self.action_roots {
            if best.is_some_and(|b| root_idx >= b) {
                break;
            }
            if compatible_hit_actions(&primary_roots[root_idx], child, cfg, sem_index) {
                best = Some(root_idx);
                break;
            }
        }
        best
    }
}

#[derive(Default)]
struct RootPairingIndex {
    /// Non-exception roots keyed by `(topic, subject, trusted, outcome_group)`.
    by_outcome: HashMap<(u32, u32, bool, PairingOutcomeGroup), ActionRootBucket>,
    /// Non-exception roots keyed by `(topic, subject, trusted)` across all outcomes,
    /// used to attach `MemoryKind::Exception` children regardless of parent outcome.
    all_non_exception: HashMap<(u32, u32, bool), ActionRootBucket>,
    /// Set when any indexed root carries an explicit validity window.
    any_bounded_validity: bool,
}

impl RootPairingIndex {
    fn insert_non_exception(&mut self, root_idx: usize, root: &FetchIndexHit) {
        let topic = root.atom.topic();
        let subject = root.atom.subject();
        if (topic, subject) == (0, 0) || root.meta.kind == MemoryKind::Exception {
            return;
        }
        if root.valid_from.is_some() || root.valid_until.is_some() {
            self.any_bounded_validity = true;
        }
        let trusted = root.meta.proof >= ProofLevel::DirectObservation;
        let outcome_group = pairing_outcome_group(root.meta.outcome);
        self.by_outcome
            .entry((topic, subject, trusted, outcome_group))
            .or_default()
            .insert(root_idx, root);
        self.all_non_exception
            .entry((topic, subject, trusted))
            .or_default()
            .insert(root_idx, root);
    }

    fn find_parent(
        &self,
        child: &FetchIndexHit,
        primary_roots: &[FetchIndexHit],
        query_has_action: bool,
        cfg: &FetchConfig,
        sem_index: Option<&SemanticIndex>,
    ) -> Option<u64> {
        let topic = child.atom.topic();
        let subject = child.atom.subject();
        if (topic, subject) == (0, 0) {
            return None;
        }

        let child_trusted = child.meta.proof >= ProofLevel::DirectObservation;
        let is_exception = child.meta.kind == MemoryKind::Exception;
        let needed_outcome = if is_exception {
            None
        } else {
            let outcome = match child.meta.outcome {
                Outcome::Worked => PairingOutcomeGroup::Failed,
                Outcome::Failed => PairingOutcomeGroup::Worked,
                Outcome::Unknown | Outcome::Partial => return None,
            };
            let max_a_norm = match child.match_kind {
                MatchKind::Lexical => cfg.strong_a_max,
                MatchKind::Semantic => cfg.sem_partial_a_veto,
            };
            if query_has_action && !child.action_norm.is_some_and(|an| an <= max_a_norm) {
                return None;
            }
            Some(outcome)
        };

        if self.any_bounded_validity || child.valid_from.is_some() || child.valid_until.is_some() {
            for root in primary_roots {
                if root.meta.kind == MemoryKind::Exception
                    || root.atom.topic() != topic
                    || root.atom.subject() != subject
                {
                    continue;
                }
                let parent_trusted = root.meta.proof >= ProofLevel::DirectObservation;
                if parent_trusted && !child_trusted {
                    continue;
                }
                if let Some(outcome) = needed_outcome {
                    if pairing_outcome_group(root.meta.outcome) != outcome {
                        continue;
                    }
                }
                if hits_overlap_in_time(root, child)
                    && compatible_hit_actions(root, child, cfg, sem_index)
                {
                    return Some(root.journal_id);
                }
            }
            return None;
        }

        let trust_choices: &[bool] = if child_trusted {
            &[true, false]
        } else {
            &[false]
        };

        let mut best_idx: Option<usize> = None;
        if is_exception {
            for &parent_trusted in trust_choices {
                if let Some(bucket) = self.all_non_exception.get(&(topic, subject, parent_trusted))
                {
                    if let Some(idx) =
                        bucket.find_best_parent(child, primary_roots, cfg, sem_index)
                    {
                        if best_idx.is_none_or(|b| idx < b) {
                            best_idx = Some(idx);
                        }
                    }
                }
            }
            return best_idx.map(|idx| primary_roots[idx].journal_id);
        }

        let needed_outcome = needed_outcome.expect("non-exception has needed_outcome");
        for &parent_trusted in trust_choices {
            if let Some(bucket) =
                self.by_outcome
                    .get(&(topic, subject, parent_trusted, needed_outcome))
            {
                if let Some(idx) = bucket.find_best_parent(child, primary_roots, cfg, sem_index) {
                    if best_idx.is_none_or(|b| idx < b) {
                        best_idx = Some(idx);
                    }
                }
            }
        }
        best_idx.map(|idx| primary_roots[idx].journal_id)
    }
}

pub(super) fn finalize_fetch_hits(
    survivors: Vec<FetchIndexHit>,
    params: &FetchParams<'_>,
    query_has_action: bool,
    rel_delta: u16,
    sem_index: Option<&SemanticIndex>,
) -> FetchIndexResult {
    finalize_fetch_hits_with_cap(survivors, params, query_has_action, rel_delta, sem_index, None)
}

pub(super) fn finalize_fetch_hits_with_cap(
    survivors: Vec<FetchIndexHit>,
    params: &FetchParams<'_>,
    query_has_action: bool,
    rel_delta: u16,
    sem_index: Option<&SemanticIndex>,
    primary_root_cap: Option<usize>,
) -> FetchIndexResult {
    if survivors.is_empty() {
        return FetchIndexResult {
            status: FetchStatus::NoMatch,
            hits: Vec::new(),
            widened: false,
            rel_cutoff: 0,
        };
    }

    // Stage 2: In-RAM origin dedup and support count.
    let deduped = dedup_stage1_hits(survivors);

    // Stage 3: Trust-anchored relative cutoff & rule/exception pinning.
    let cfg = params.config;
    let best_trusted = deduped
        .iter()
        .filter(|h| h.meta.proof >= ProofLevel::DirectObservation)
        .map(|h| h.eff_dist)
        .min();
    let best_anchor = best_trusted
        .unwrap_or_else(|| deduped.iter().map(|h| h.eff_dist).min().unwrap_or(0));
    let rel_cutoff = best_anchor.saturating_add(rel_delta);

    let mut primary_kept: Vec<FetchIndexHit> = Vec::new();
    let mut unkept: Vec<FetchIndexHit> = Vec::new();
    for hit in deduped {
        if hit.eff_dist <= rel_cutoff {
            primary_kept.push(hit);
        } else {
            unkept.push(hit);
        }
    }

    primary_kept.sort_unstable_by(|a, b| fetch_primary_cmp(a, b, cfg.dist_band_width));

    if !cfg.filter_conflicts {
        if let Some(cap) = primary_root_cap {
            primary_kept.truncate(cap.max(1));
        }
        let widened = primary_kept.iter().any(|h| h.widened);
        return FetchIndexResult {
            status: FetchStatus::Matched,
            hits: primary_kept,
            widened,
            rel_cutoff,
        };
    }

    let mut children_by_parent: HashMap<u64, Vec<FetchIndexHit>> = HashMap::new();

    // Separate kept Exceptions (which always attach to a non-Exception parent rule/experience
    // even when committed later) from kept non-Exceptions.
    let mut kept_non_exceptions: Vec<FetchIndexHit> = Vec::with_capacity(primary_kept.len());
    let mut kept_exceptions: Vec<FetchIndexHit> = Vec::new();
    for hit in primary_kept {
        if hit.meta.kind == MemoryKind::Exception {
            kept_exceptions.push(hit);
        } else {
            kept_non_exceptions.push(hit);
        }
    }

    // Build primary roots from non-Exceptions, pairing lower-ranked opposing-outcome
    // siblings onto their highest-ranked already-accepted root via grouped buckets.
    let mut primary_roots: Vec<FetchIndexHit> = Vec::with_capacity(kept_non_exceptions.len());
    let mut pairing_index = RootPairingIndex::default();
    for mut hit in kept_non_exceptions {
        if hit.paired_with_journal_id.is_none() {
            if let Some(p_jid) =
                pairing_index.find_parent(&hit, &primary_roots, query_has_action, cfg, sem_index)
            {
                hit.paired_with_journal_id = Some(p_jid);
                children_by_parent.entry(p_jid).or_default().push(hit);
                continue;
            }
        }
        let root_idx = primary_roots.len();
        pairing_index.insert_non_exception(root_idx, &hit);
        primary_roots.push(hit);
    }

    // Attach kept Exceptions to their highest-ranked compatible non-Exception root;
    // standalone Exceptions with no matching root remain top-level primary roots.
    let mut standalone_exceptions: Vec<FetchIndexHit> = Vec::new();
    for mut exc in kept_exceptions {
        if exc.paired_with_journal_id.is_none() {
            if let Some(p_jid) =
                pairing_index.find_parent(&exc, &primary_roots, query_has_action, cfg, sem_index)
            {
                exc.paired_with_journal_id = Some(p_jid);
                children_by_parent.entry(p_jid).or_default().push(exc);
                continue;
            }
        }
        standalone_exceptions.push(exc);
    }

    // Rescue opposing/exception unkept Stage-2 survivors onto their highest-ranked
    // compatible non-Exception primary root before merging standalone Exceptions.
    for mut rescued in unkept {
        if let Some(p_jid) =
            pairing_index.find_parent(&rescued, &primary_roots, query_has_action, cfg, sem_index)
        {
            rescued.paired_with_journal_id = Some(p_jid);
            children_by_parent.entry(p_jid).or_default().push(rescued);
        }
    }

    if !standalone_exceptions.is_empty() {
        primary_roots.extend(standalone_exceptions);
        primary_roots.sort_unstable_by(|a, b| fetch_primary_cmp(a, b, cfg.dist_band_width));
    }

    if let Some(cap) = primary_root_cap {
        primary_roots.truncate(cap.max(1));
    }

    let total_children: usize = children_by_parent.values().map(Vec::len).sum();
    let mut ordered_hits = Vec::with_capacity(primary_roots.len() + total_children);
    for root in primary_roots {
        let root_id = root.journal_id;
        ordered_hits.push(root);
        if let Some(mut children) = children_by_parent.remove(&root_id) {
            children.sort_unstable_by(|a, b| fetch_primary_cmp(a, b, cfg.dist_band_width));
            ordered_hits.extend(children);
        }
    }

    let status = if cfg.filter_conflicts
        && has_fetch_conflict(&ordered_hits, rel_cutoff, cfg, sem_index)
    {
        FetchStatus::Conflicted
    } else {
        FetchStatus::Matched
    };
    let widened = ordered_hits.iter().any(|h| h.widened);

    FetchIndexResult {
        status,
        hits: ordered_hits,
        widened,
        rel_cutoff,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct DedupKey {
    topic: u32,
    subject: u32,
    situation: [u8; 12],
    action: [u8; 8],
    result: [u8; 8],
    outcome: Outcome,
    is_exception: bool,
    valid_from: Option<i64>,
    valid_until: Option<i64>,
    constraint_hash: u64,
}

#[derive(Default)]
struct SourceSet {
    first: Option<u16>,
    extra: Vec<u16>,
}

impl SourceSet {
    fn insert(&mut self, src: u16) {
        match self.first {
            None => self.first = Some(src),
            Some(first) if first == src => {}
            Some(_) => {
                if !self.extra.contains(&src) {
                    self.extra.push(src);
                }
            }
        }
    }

    fn len(&self) -> usize {
        usize::from(self.first.is_some()) + self.extra.len()
    }
}

#[derive(Default)]
struct MemberJidSet {
    first: Option<u64>,
    extra: Vec<u64>,
}

impl MemberJidSet {
    fn insert(&mut self, jid: u64) {
        match self.first {
            None => self.first = Some(jid),
            Some(first) if first == jid => {}
            Some(_) => {
                if !self.extra.contains(&jid) {
                    self.extra.push(jid);
                }
            }
        }
    }

    fn into_multi_vec(self) -> Vec<u64> {
        if self.extra.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(1 + self.extra.len());
        if let Some(first) = self.first {
            out.push(first);
        }
        out.extend(self.extra);
        out
    }
}

struct DedupCluster {
    rep: FetchIndexHit,
    trusted_sources: SourceSet,
    untrusted_sources: SourceSet,
    trusted_members: MemberJidSet,
    untrusted_members: MemberJidSet,
}

impl DedupCluster {
    fn new(hit: FetchIndexHit) -> Self {
        let mut trusted_sources = SourceSet::default();
        let mut untrusted_sources = SourceSet::default();
        let mut trusted_members = MemberJidSet::default();
        let mut untrusted_members = MemberJidSet::default();
        if (hit.meta.flags & FLAG_COPIED) == 0 {
            let src = hit.atom.source();
            if hit.meta.proof >= ProofLevel::DirectObservation {
                trusted_sources.insert(src);
                trusted_members.insert(hit.journal_id);
            } else {
                untrusted_sources.insert(src);
                untrusted_members.insert(hit.journal_id);
            }
        }
        Self {
            rep: hit,
            trusted_sources,
            untrusted_sources,
            trusted_members,
            untrusted_members,
        }
    }

    fn merge(&mut self, hit: FetchIndexHit) {
        if (hit.meta.flags & FLAG_COPIED) == 0 {
            let src = hit.atom.source();
            if hit.meta.proof >= ProofLevel::DirectObservation {
                self.trusted_sources.insert(src);
                self.trusted_members.insert(hit.journal_id);
            } else {
                self.untrusted_sources.insert(src);
                self.untrusted_members.insert(hit.journal_id);
            }
        }
        if dedup_rep_key(&hit) > dedup_rep_key(&self.rep) {
            self.rep = hit;
        }
    }

    fn into_hit(mut self) -> FetchIndexHit {
        let (distinct, member_jids) = if self.rep.meta.proof >= ProofLevel::DirectObservation {
            (
                self.trusted_sources.len(),
                self.trusted_members.into_multi_vec(),
            )
        } else {
            (
                self.untrusted_sources.len(),
                self.untrusted_members.into_multi_vec(),
            )
        };
        self.rep.support = (distinct as u32).max(1);
        self.rep.support_member_jids = member_jids;
        self.rep
    }
}

#[inline]
fn dedup_rep_key(hit: &FetchIndexHit) -> (ProofLevel, bool, u64) {
    (
        hit.meta.proof,
        (hit.meta.flags & FLAG_COPIED) == 0,
        hit.journal_id,
    )
}

pub(super) fn score_opposite_semantic_hint(
    mem_bands: &SemanticBands,
    mem_flags: u8,
    query: &SemanticQuery,
) -> Option<u16> {
    let mem_has_sit = (mem_flags & SEM_HAS_SITUATION) != 0;
    let mem_has_act = (mem_flags & SEM_HAS_ACTION) != 0;
    if !mem_has_sit && !mem_has_act {
        return None;
    }
    let mut best: Option<u16> = None;
    let mut consider = |norm: u16| {
        best = Some(best.map_or(norm, |prev| prev.min(norm)));
    };
    match query {
        SemanticQuery::Hamming { bands, flags } => {
            let q_has_sit = (flags & SEM_HAS_SITUATION) != 0;
            let q_has_act = (flags & SEM_HAS_ACTION) != 0;
            if q_has_sit && mem_has_sit {
                consider(norm_semantic_bits(hamming_256(
                    &mem_bands.situation,
                    &bands.situation,
                )));
            }
            if q_has_sit && mem_has_act {
                consider(norm_semantic_bits(hamming_256(
                    &mem_bands.action,
                    &bands.situation,
                )));
            }
            if q_has_act && mem_has_act {
                consider(norm_semantic_bits(hamming_256(
                    &mem_bands.action,
                    &bands.action,
                )));
            }
            if q_has_act && mem_has_sit {
                consider(norm_semantic_bits(hamming_256(
                    &mem_bands.situation,
                    &bands.action,
                )));
            }
        }
        SemanticQuery::Asymmetric {
            situation, action, ..
        } => {
            if let Some(sit_tbl) = situation.as_ref() {
                if mem_has_sit {
                    consider(norm_asymmetric_disagreement(
                        sit_tbl.weighted_disagreement(&mem_bands.situation),
                    ));
                }
                if mem_has_act {
                    consider(norm_asymmetric_disagreement(
                        sit_tbl.weighted_disagreement(&mem_bands.action),
                    ));
                }
            }
            if let Some(act_tbl) = action.as_ref() {
                if mem_has_act {
                    consider(norm_asymmetric_disagreement(
                        act_tbl.weighted_disagreement(&mem_bands.action),
                    ));
                }
                if mem_has_sit {
                    consider(norm_asymmetric_disagreement(
                        act_tbl.weighted_disagreement(&mem_bands.situation),
                    ));
                }
            }
        }
    }
    best
}

pub(crate) fn dedup_stage1_hits(survivors: Vec<FetchIndexHit>) -> Vec<FetchIndexHit> {
    let mut clusters: HashMap<DedupKey, DedupCluster> = HashMap::with_capacity(survivors.len());
    for hit in survivors {
        let key = DedupKey {
            topic: hit.atom.topic(),
            subject: hit.atom.subject(),
            situation: *hit.atom.situation(),
            action: *hit.atom.action(),
            result: *hit.atom.result(),
            outcome: hit.meta.outcome,
            is_exception: hit.meta.kind == MemoryKind::Exception,
            valid_from: hit.valid_from,
            valid_until: hit.valid_until,
            constraint_hash: hit.constraint_hash,
        };
        clusters
            .entry(key)
            .and_modify(|cluster| cluster.merge(hit.clone()))
            .or_insert_with(|| DedupCluster::new(hit));
    }
    clusters.into_values().map(DedupCluster::into_hit).collect()
}
