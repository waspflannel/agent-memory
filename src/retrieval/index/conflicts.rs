use std::collections::HashMap;

use super::scoring::{compatible_action, compatible_hit_actions};
use super::{FetchConfig, FetchIndexHit, MatchKind, MatchTier};
use crate::core::atom::{MemoryKind, Meta, Outcome, ProofLevel};
use crate::retrieval::semantic::SemanticIndex;

#[inline]
pub(crate) fn validity_intervals_overlap(
    a_from: Option<i64>,
    a_until: Option<i64>,
    b_from: Option<i64>,
    b_until: Option<i64>,
) -> bool {
    let a_point = matches!((a_from, a_until), (Some(f), Some(u)) if f == u);
    let b_point = matches!((b_from, b_until), (Some(f), Some(u)) if f == u);
    match (a_point, b_point) {
        (true, true) => a_from == b_from,
        (true, false) => {
            let t = a_from.expect("point interval has valid_from");
            b_from.is_none_or(|bf| t >= bf) && b_until.is_none_or(|bu| t < bu)
        }
        (false, true) => {
            let t = b_from.expect("point interval has valid_from");
            a_from.is_none_or(|af| t >= af) && a_until.is_none_or(|au| t < au)
        }
        (false, false) => {
            let a_before_b = matches!((a_until, b_from), (Some(au), Some(bf)) if au <= bf);
            let b_before_a = matches!((b_until, a_from), (Some(bu), Some(af)) if bu <= af);
            !a_before_b && !b_before_a
        }
    }
}

#[inline]
pub(super) fn hits_overlap_in_time(a: &FetchIndexHit, b: &FetchIndexHit) -> bool {
    validity_intervals_overlap(a.valid_from, a.valid_until, b.valid_from, b.valid_until)
}

#[inline]
fn is_negative_outcome(meta: Meta) -> bool {
    meta.outcome == Outcome::Failed
        || (meta.kind == MemoryKind::Exception && meta.outcome != Outcome::Worked)
}

#[inline]
fn same_key_different_result(a: &FetchIndexHit, b: &FetchIndexHit) -> bool {
    a.atom.topic() == b.atom.topic()
        && a.atom.subject() == b.atom.subject()
        && a.atom.situation() == b.atom.situation()
        && a.atom.action() == b.atom.action()
        && a.atom.has_result()
        && b.atom.has_result()
        && a.atom.result() != b.atom.result()
}

#[inline]
fn opposing_outcomes(a: &FetchIndexHit, b: &FetchIndexHit) -> bool {
    (a.meta.outcome == Outcome::Worked && is_negative_outcome(b.meta))
        || (b.meta.outcome == Outcome::Worked && is_negative_outcome(a.meta))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct ResultConflictKey {
    topic: u32,
    subject: u32,
    situation: [u8; 12],
    action: [u8; 8],
}

#[derive(Default)]
struct ActionConflictBucket {
    actionless: Vec<usize>,
    action_groups: Vec<([u8; 8], Vec<usize>)>,
    exact_group_idx: HashMap<[u8; 8], usize>,
    semantic_action_indices: Vec<usize>,
}

impl ActionConflictBucket {
    fn from_indices(indices: &[usize], hits: &[FetchIndexHit]) -> Self {
        let mut bucket = Self::default();
        for &idx in indices {
            let hit = &hits[idx];
            if !hit.atom.has_action() {
                bucket.actionless.push(idx);
                continue;
            }
            let action = *hit.atom.action();
            if let Some(&group_idx) = bucket.exact_group_idx.get(&action) {
                bucket.action_groups[group_idx].1.push(idx);
            } else {
                let group_idx = bucket.action_groups.len();
                bucket.exact_group_idx.insert(action, group_idx);
                bucket.action_groups.push((action, vec![idx]));
            }
            if hit.match_kind == MatchKind::Semantic {
                bucket.semantic_action_indices.push(idx);
            }
        }
        bucket
    }
}

fn find_compatible_partner<F>(
    idx: usize,
    other_indices: &[usize],
    other_bucket: &ActionConflictBucket,
    hits: &[FetchIndexHit],
    cfg: &FetchConfig,
    sem_index: Option<&SemanticIndex>,
    verify_pair: &mut F,
) -> Option<usize>
where
    F: FnMut(usize, usize) -> bool,
{
    let hit = &hits[idx];
    if !hit.atom.has_action() {
        for &other in other_indices {
            if hits_overlap_in_time(hit, &hits[other])
                && verify_pair(idx.min(other), idx.max(other))
            {
                return Some(other);
            }
        }
        return None;
    }

    for &other in &other_bucket.actionless {
        if hits_overlap_in_time(hit, &hits[other]) && verify_pair(idx.min(other), idx.max(other)) {
            return Some(other);
        }
    }

    let exact_action = hit.atom.action();
    let exact_group = other_bucket.exact_group_idx.get(exact_action).copied();
    if let Some(group_idx) = exact_group {
        for &other in &other_bucket.action_groups[group_idx].1 {
            if hits_overlap_in_time(hit, &hits[other])
                && verify_pair(idx.min(other), idx.max(other))
            {
                return Some(other);
            }
        }
    }

    for (group_idx, (_, members)) in other_bucket.action_groups.iter().enumerate() {
        if exact_group == Some(group_idx) {
            continue;
        }
        if compatible_action(&hit.atom, &hits[members[0]].atom, cfg.same_action_max_bits) {
            for &other in members {
                if hits_overlap_in_time(hit, &hits[other])
                    && verify_pair(idx.min(other), idx.max(other))
                {
                    return Some(other);
                }
            }
        }
    }

    if sem_index.is_some() {
        if hit.match_kind == MatchKind::Semantic {
            for &other in other_indices {
                if hits[other].atom.has_action()
                    && hits_overlap_in_time(hit, &hits[other])
                    && !compatible_action(&hit.atom, &hits[other].atom, cfg.same_action_max_bits)
                    && compatible_hit_actions(hit, &hits[other], cfg, sem_index)
                    && verify_pair(idx.min(other), idx.max(other))
                {
                    return Some(other);
                }
            }
        } else {
            for &other in &other_bucket.semantic_action_indices {
                if hits_overlap_in_time(hit, &hits[other])
                    && !compatible_action(&hit.atom, &hits[other].atom, cfg.same_action_max_bits)
                    && compatible_hit_actions(hit, &hits[other], cfg, sem_index)
                    && verify_pair(idx.min(other), idx.max(other))
                {
                    return Some(other);
                }
            }
        }
    }

    None
}

#[allow(clippy::too_many_arguments)]
fn mark_opposing_side_conflicts<F>(
    side_a: &[usize],
    side_b: &[usize],
    hits: &[FetchIndexHit],
    cfg: &FetchConfig,
    sem_index: Option<&SemanticIndex>,
    involved: &mut [bool],
    stop_at_first: bool,
    verify_pair: &mut F,
) -> bool
where
    F: FnMut(usize, usize) -> bool,
{
    if side_a.is_empty() || side_b.is_empty() {
        return false;
    }

    let mut found_any = false;
    let bucket_b = ActionConflictBucket::from_indices(side_b, hits);
    for &i in side_a {
        if involved[i] {
            continue;
        }
        if let Some(j) =
            find_compatible_partner(i, side_b, &bucket_b, hits, cfg, sem_index, verify_pair)
        {
            involved[i] = true;
            involved[j] = true;
            found_any = true;
            if stop_at_first {
                return true;
            }
        }
    }

    let any_unmarked_b = side_b.iter().any(|&j| !involved[j]);
    if !any_unmarked_b {
        return found_any;
    }

    let bucket_a = ActionConflictBucket::from_indices(side_a, hits);
    for &j in side_b {
        if involved[j] {
            continue;
        }
        if let Some(i) =
            find_compatible_partner(j, side_a, &bucket_a, hits, cfg, sem_index, verify_pair)
        {
            involved[i] = true;
            involved[j] = true;
            found_any = true;
            if stop_at_first {
                return true;
            }
        }
    }

    found_any
}

fn find_conflict_involved_filtered<F>(
    hits: &[FetchIndexHit],
    rel_cutoff: u16,
    cfg: &FetchConfig,
    sem_index: Option<&SemanticIndex>,
    any_trusted: bool,
    stop_at_first: bool,
    mut verify_pair: F,
) -> (bool, Vec<bool>)
where
    F: FnMut(usize, usize) -> bool,
{
    let mut involved = vec![false; hits.len()];
    if hits.len() < 2 {
        return (false, involved);
    }

    let mut eligible: Vec<usize> = Vec::with_capacity(hits.len());
    let mut any_paired = false;
    for (idx, hit) in hits.iter().enumerate() {
        if hit.opposite_action {
            continue;
        }
        if any_trusted && hit.meta.proof < ProofLevel::DirectObservation {
            continue;
        }
        if hit.paired_with_journal_id.is_some() {
            any_paired = true;
        }
        eligible.push(idx);
    }

    if eligible.len() < 2 {
        return (false, involved);
    }

    let mut has_conflict = false;

    // Channel 1: Directly paired parent/child hits (O(N)).
    if any_paired {
        let mut idx_by_jid: HashMap<u64, usize> = HashMap::with_capacity(eligible.len());
        for &idx in &eligible {
            idx_by_jid.insert(hits[idx].journal_id, idx);
        }
        for &child_idx in &eligible {
            let Some(parent_jid) = hits[child_idx].paired_with_journal_id else {
                continue;
            };
            let Some(&parent_idx) = idx_by_jid.get(&parent_jid) else {
                continue;
            };
            if parent_idx == child_idx {
                continue;
            }
            let a = &hits[parent_idx];
            let b = &hits[child_idx];
            let conflicts = (opposing_outcomes(a, b) || same_key_different_result(a, b))
                && hits_overlap_in_time(a, b);
            if conflicts
                && compatible_hit_actions(a, b, cfg, sem_index)
                && verify_pair(parent_idx.min(child_idx), parent_idx.max(child_idx))
            {
                involved[parent_idx] = true;
                involved[child_idx] = true;
                has_conflict = true;
                if stop_at_first {
                    return (true, involved);
                }
            }
        }
    }

    // Channel 2: Same `(topic, subject, situation, action)` with differing `result` bands (O(N)).
    enum ResultGroupSlot {
        One(usize),
        Many(Vec<usize>),
    }
    let mut result_groups: HashMap<ResultConflictKey, ResultGroupSlot> = HashMap::new();
    for &idx in &eligible {
        let hit = &hits[idx];
        if !hit.atom.has_result() {
            continue;
        }
        if hit.eff_dist > rel_cutoff && hit.tier != MatchTier::Strong {
            continue;
        }
        let key = ResultConflictKey {
            topic: hit.atom.topic(),
            subject: hit.atom.subject(),
            situation: *hit.atom.situation(),
            action: *hit.atom.action(),
        };
        match result_groups.entry(key) {
            std::collections::hash_map::Entry::Vacant(slot) => {
                slot.insert(ResultGroupSlot::One(idx));
            }
            std::collections::hash_map::Entry::Occupied(mut slot) => match slot.get_mut() {
                ResultGroupSlot::One(first) => {
                    let first_idx = *first;
                    *slot.get_mut() = ResultGroupSlot::Many(vec![first_idx, idx]);
                }
                ResultGroupSlot::Many(list) => list.push(idx),
            },
        }
    }
    for slot in result_groups.into_values() {
        let ResultGroupSlot::Many(members) = slot else {
            continue;
        };
        let first_res = hits[members[0]].atom.result();
        if members.iter().all(|&idx| hits[idx].atom.result() == first_res) {
            continue;
        }
        let mut by_result: HashMap<[u8; 8], Vec<usize>> = HashMap::new();
        for idx in members {
            by_result.entry(*hits[idx].atom.result()).or_default().push(idx);
        }
        let buckets: Vec<Vec<usize>> = by_result.into_values().collect();
        for b_idx in 0..buckets.len() {
            for &i in &buckets[b_idx] {
                if involved[i] {
                    continue;
                }
                'search_partner: for (other_b_idx, other_bucket) in buckets.iter().enumerate() {
                    if other_b_idx == b_idx {
                        continue;
                    }
                    for &j in other_bucket {
                        let triggered = ((hits[i].eff_dist <= rel_cutoff
                            && hits[j].eff_dist <= rel_cutoff)
                            || (hits[i].tier == MatchTier::Strong
                                && hits[j].tier == MatchTier::Strong))
                            && hits_overlap_in_time(&hits[i], &hits[j]);
                        if triggered && verify_pair(i.min(j), i.max(j)) {
                            involved[i] = true;
                            involved[j] = true;
                            has_conflict = true;
                            if stop_at_first {
                                return (true, involved);
                            }
                            break 'search_partner;
                        }
                    }
                }
            }
        }
    }

    // Channel 3: Opposing outcomes (`Worked` vs negative) sharing non-zero `(topic, subject)`
    // within `rel_cutoff`, grouped by subject and compatible action (O(N)).
    let mut by_ts: HashMap<(u32, u32), (Vec<usize>, Vec<usize>)> = HashMap::new();
    let mut strong_worked: Vec<usize> = Vec::new();
    let mut strong_negative: Vec<usize> = Vec::new();
    for &idx in &eligible {
        let hit = &hits[idx];
        let worked = hit.meta.outcome == Outcome::Worked;
        let negative = is_negative_outcome(hit.meta);
        if !worked && !negative {
            continue;
        }
        let ts = (hit.atom.topic(), hit.atom.subject());
        if ts != (0, 0) && hit.eff_dist <= rel_cutoff {
            let entry = by_ts.entry(ts).or_default();
            if worked {
                entry.0.push(idx);
            } else {
                entry.1.push(idx);
            }
        }
        if hit.tier == MatchTier::Strong {
            if worked {
                strong_worked.push(idx);
            } else {
                strong_negative.push(idx);
            }
        }
    }

    for (worked, negative) in by_ts.into_values() {
        if mark_opposing_side_conflicts(
            &worked,
            &negative,
            hits,
            cfg,
            sem_index,
            &mut involved,
            stop_at_first,
            &mut verify_pair,
        ) {
            has_conflict = true;
            if stop_at_first {
                return (true, involved);
            }
        }
    }

    // Channel 4: Opposing outcomes where both hits are `MatchTier::Strong` across subjects.
    if mark_opposing_side_conflicts(
        &strong_worked,
        &strong_negative,
        hits,
        cfg,
        sem_index,
        &mut involved,
        stop_at_first,
        &mut verify_pair,
    ) {
        has_conflict = true;
    }

    (has_conflict, involved)
}

pub(crate) fn has_fetch_conflict(
    hits: &[FetchIndexHit],
    rel_cutoff: u16,
    cfg: &FetchConfig,
    sem_index: Option<&SemanticIndex>,
) -> bool {
    let any_trusted = hits
        .iter()
        .any(|h| !h.opposite_action && h.meta.proof >= ProofLevel::DirectObservation);
    if find_conflict_involved_filtered(hits, rel_cutoff, cfg, sem_index, any_trusted, true, |_, _| {
        true
    })
    .0
    {
        return true;
    }

    // Pure-RAM structured empty-result conflict check: same non-empty `(topic, subject,
    // situation, action)` with neutral `result` band and differing claim identity hash.
    const NEUTRAL_SITUATION: [u8; 12] = [0x55; 12];
    let mut by_key: HashMap<ResultConflictKey, Vec<usize>> = HashMap::new();
    for (idx, hit) in hits.iter().enumerate() {
        if hit.opposite_action || hit.atom.has_result() {
            continue;
        }
        if any_trusted && hit.meta.proof < ProofLevel::DirectObservation {
            continue;
        }
        if hit.eff_dist > rel_cutoff && hit.tier != MatchTier::Strong {
            continue;
        }
        if hit.atom.situation() == &NEUTRAL_SITUATION && !hit.atom.has_action() {
            continue;
        }
        let key = ResultConflictKey {
            topic: hit.atom.topic(),
            subject: hit.atom.subject(),
            situation: *hit.atom.situation(),
            action: *hit.atom.action(),
        };
        by_key.entry(key).or_default().push(idx);
    }
    for members in by_key.into_values() {
        if members.len() < 2 {
            continue;
        }
        for a_pos in 0..members.len() {
            let a = &hits[members[a_pos]];
            for &b_idx in &members[a_pos + 1..] {
                let b = &hits[b_idx];
                if a.constraint_hash != b.constraint_hash
                    && hits_overlap_in_time(a, b)
                    && ((a.eff_dist <= rel_cutoff && b.eff_dist <= rel_cutoff)
                        || (a.tier == MatchTier::Strong && b.tier == MatchTier::Strong))
                {
                    return true;
                }
            }
        }
    }
    false
}

pub(crate) fn collect_conflict_involved_filtered<F>(
    hits: &[FetchIndexHit],
    rel_cutoff: u16,
    cfg: &FetchConfig,
    sem_index: Option<&SemanticIndex>,
    any_trusted: bool,
    verify_pair: F,
) -> (bool, Vec<bool>)
where
    F: FnMut(usize, usize) -> bool,
{
    find_conflict_involved_filtered(
        hits,
        rel_cutoff,
        cfg,
        sem_index,
        any_trusted,
        false,
        verify_pair,
    )
}

