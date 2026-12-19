use std::sync::OnceLock;

use super::bm25::Bm25QueryEval;
use super::ranking::score_opposite_semantic_hint;
use super::{FetchConfig, FetchIndexHit, FetchParams, MatchKind, MatchTier, ScopeIndex};
use crate::core::atom::{ACTION_SPOTS, Atom, ProofLevel, SITUATION_SPOTS};
use crate::retrieval::semantic::{
    AsymmetricBandTable, SEM_ASYM_CHANCE, SEM_CHANCE_BITS, SEM_HAS_ACTION, SEM_HAS_SITUATION,
    SemanticBands, SemanticIndex, SemanticQuery, asymmetric_dual_sum_disagreement_cap,
    asymmetric_equiv_bits, asymmetric_single_disagreement_cap, hamming_256,
    norm_asymmetric_disagreement, norm_semantic_bits,
};

impl ScopeIndex {
    pub(super) fn evaluate_same_operation_action_atom(
        &self,
        atom: &Atom,
        params: &FetchParams<'_>,
        prepared: &PreparedFetchQuery,
        q_act_word: u64,
        q_act_neut: u64,
    ) -> Option<FetchIndexHit> {
        let meta = atom.meta();
        if let Some(required_kind) = params.kind_filter {
            if meta.kind != required_kind {
                return None;
            }
        }
        if let Some(min_p) = params.min_proof {
            if meta.proof < min_p {
                return None;
            }
        }

        let cfg = params.config;
        let topic_exact = params.topic_filter.is_some_and(|t| atom.topic() == t);
        let subject_exact = params.subject_filter.is_some_and(|s| atom.subject() == s);
        let widened = (params.topic_filter.is_some() && !topic_exact)
            || (params.subject_filter.is_some() && !subject_exact);

        let b = &atom.0;
        let wa = u64::from_ne_bytes([b[20], b[21], b[22], b[23], b[24], b[25], b[26], b[27]]);
        let a_bits = (wa ^ q_act_word).count_ones();
        let mut_neut = (neutral_lanes_u64(wa) & q_act_neut).count_ones();
        let a_active = ACTION_SPOTS.saturating_sub(mut_neut);
        let a_norm: u16 = if a_active == 0 {
            0
        } else {
            norm_spots(a_bits, a_active)
        };

        let s_bits = if params.has_situation {
            let a_lo = u64::from_ne_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]);
            let a_hi = u32::from_ne_bytes([b[16], b[17], b[18], b[19]]);
            (a_lo ^ prepared.s_lo).count_ones() + (a_hi ^ prepared.s_hi).count_ones()
        } else {
            0
        };

        let topic_pen = match params.topic_filter {
            None => 0,
            Some(t) if atom.topic() == t => 0,
            Some(_) if atom.topic() == 0 => cfg.topic_untagged_penalty,
            Some(_) => cfg.topic_mismatch_penalty,
        };
        let subject_pen = match params.subject_filter {
            None => 0,
            Some(s) if atom.subject() == s => 0,
            Some(_) if atom.subject() == 0 => cfg.subject_untagged_penalty,
            Some(_) => cfg.subject_mismatch_penalty,
        };
        let eff_dist = a_norm
            .saturating_add(topic_pen)
            .saturating_add(subject_pen);
        let similarity_pct = 100u16.saturating_sub(eff_dist.min(100)) as u8;
        let tier = if a_norm <= cfg.partial_a_veto {
            MatchTier::Partial
        } else {
            MatchTier::Weak
        };
        let journal_id = atom.journal_id();
        let (valid_from, valid_until) = self.validity_of(journal_id);
        let constraint_hash = self.constraint_hash_of(journal_id);

        Some(FetchIndexHit {
            journal_id,
            atom: *atom,
            meta,
            tier,
            match_kind: MatchKind::Lexical,
            similarity_pct,
            eff_dist,
            situation_bits: s_bits.min(u32::from(u16::MAX)) as u16,
            action_bits: Some(a_bits.min(u32::from(u16::MAX)) as u16),
            action_norm: Some(a_norm),
            topic_matched: topic_exact,
            subject_matched: subject_exact,
            widened,
            opposite_action: false,
            support: 1,
            paired_with_journal_id: None,
            valid_from,
            valid_until,
            constraint_hash,
            support_member_jids: Vec::new(),
        })
    }

    pub(super) fn evaluate_opposite_operation_atom(
        &self,
        atom: &Atom,
        params: &FetchParams<'_>,
        prepared: &PreparedFetchQuery,
        sem_index: Option<&SemanticIndex>,
        query_sem: Option<&SemanticQuery>,
    ) -> Option<FetchIndexHit> {
        let meta = atom.meta();
        if let Some(required_kind) = params.kind_filter {
            if meta.kind != required_kind {
                return None;
            }
        }
        if let Some(min_p) = params.min_proof {
            if meta.proof < min_p {
                return None;
            }
        }

        let cfg = params.config;
        let topic_exact = params.topic_filter.is_some_and(|t| atom.topic() == t);
        let subject_exact = params.subject_filter.is_some_and(|s| atom.subject() == s);
        let widened = (params.topic_filter.is_some() && !topic_exact)
            || (params.subject_filter.is_some() && !subject_exact);

        let (s_bits, s_active) = if params.has_situation {
            let b = &atom.0;
            let a_lo = u64::from_ne_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]);
            let a_hi = u32::from_ne_bytes([b[16], b[17], b[18], b[19]]);
            let bits = (a_lo ^ prepared.s_lo).count_ones() + (a_hi ^ prepared.s_hi).count_ones();
            let mut_neut = (neutral_lanes_u64(a_lo) & prepared.s_neut_lo).count_ones()
                + (neutral_lanes_u32(a_hi) & prepared.s_neut_hi).count_ones();
            (bits, SITUATION_SPOTS.saturating_sub(mut_neut))
        } else {
            (0, SITUATION_SPOTS)
        };

        let mem_has_action = atom.has_action();
        let (a_bits, a_active) = if params.has_action && mem_has_action {
            let b = &atom.0;
            let wa = u64::from_ne_bytes([b[20], b[21], b[22], b[23], b[24], b[25], b[26], b[27]]);
            let bits = (wa ^ prepared.a_word).count_ones();
            let mut_neut = (neutral_lanes_u64(wa) & prepared.a_neut).count_ones();
            (Some(bits), ACTION_SPOTS.saturating_sub(mut_neut))
        } else {
            (None, ACTION_SPOTS)
        };

        let s_norm: u16 = if params.has_situation {
            if s_active == 0 {
                0
            } else {
                norm_spots(s_bits, s_active)
            }
        } else {
            0
        };
        let a_norm: Option<u16> = a_bits.map(|ab| {
            if a_active == 0 {
                0
            } else {
                norm_spots(ab, a_active)
            }
        });

        let lex_band_dist: u16 = if !params.has_situation && !params.has_action {
            0
        } else if !params.has_action {
            s_norm
        } else if !params.has_situation {
            a_norm.unwrap_or(100)
        } else if let Some(an) = a_norm {
            weighted_avg(s_norm, an, cfg.w_situation, cfg.w_action)
        } else {
            s_norm.saturating_add(cfg.no_action_penalty)
        };

        let journal_id = atom.journal_id();
        let sem_band_dist: Option<u16> = match (sem_index, query_sem) {
            (Some(sem), Some(q)) => sem.get(journal_id).and_then(|(mem_bands, mem_flags)| {
                score_opposite_semantic_hint(mem_bands, mem_flags, q)
            }),
            _ => None,
        };
        let band_dist = sem_band_dist
            .map(|sd| lex_band_dist.min(sd))
            .unwrap_or(lex_band_dist);

        let topic_pen = match params.topic_filter {
            None => 0,
            Some(t) if atom.topic() == t => 0,
            Some(_) if atom.topic() == 0 => cfg.topic_untagged_penalty,
            Some(_) => cfg.topic_mismatch_penalty,
        };
        let subject_pen = match params.subject_filter {
            None => 0,
            Some(s) if atom.subject() == s => 0,
            Some(_) if atom.subject() == 0 => cfg.subject_untagged_penalty,
            Some(_) => cfg.subject_mismatch_penalty,
        };
        let eff_dist = band_dist
            .saturating_add(topic_pen)
            .saturating_add(subject_pen);
        let similarity_pct = 100u16.saturating_sub(eff_dist.min(100)) as u8;
        let (valid_from, valid_until) = self.validity_of(journal_id);
        let constraint_hash = self.constraint_hash_of(journal_id);

        Some(FetchIndexHit {
            journal_id,
            atom: *atom,
            meta,
            tier: MatchTier::Weak,
            match_kind: MatchKind::Lexical,
            similarity_pct,
            eff_dist,
            situation_bits: s_bits.min(u32::from(u16::MAX)) as u16,
            action_bits: a_bits.map(|ab| ab.min(u32::from(u16::MAX)) as u16),
            action_norm: a_norm,
            topic_matched: topic_exact,
            subject_matched: subject_exact,
            widened,
            opposite_action: true,
            support: 1,
            paired_with_journal_id: None,
            valid_from,
            valid_until,
            constraint_hash,
            support_member_jids: Vec::new(),
        })
    }


    pub(super) fn evaluate_semantic_atom(
        &self,
        atom: &Atom,
        params: &FetchParams<'_>,
        sem_index: &SemanticIndex,
        query: &SemanticQuery,
        asym_caps: Option<&AsymmetricCapTables>,
        max_eff_dist: u16,
        compute_diag_bits: bool,
    ) -> Option<(FetchIndexHit, bool)> {
        let query_flags = query.flags();
        let q_has_sit = (query_flags & SEM_HAS_SITUATION) != 0;
        let q_has_act = (query_flags & SEM_HAS_ACTION) != 0;
        let topic_exact = params.topic_filter.is_some_and(|t| atom.topic() == t);
        let subject_exact = params.subject_filter.is_some_and(|s| atom.subject() == s);
        let widened = (params.topic_filter.is_some() && !topic_exact)
            || (params.subject_filter.is_some() && !subject_exact);

        let cfg = params.config;
        let topic_pen = match params.topic_filter {
            None => 0,
            Some(t) if atom.topic() == t => 0,
            Some(_) if atom.topic() == 0 => cfg.topic_untagged_penalty,
            Some(_) => cfg.topic_mismatch_penalty,
        };
        let subject_pen = match params.subject_filter {
            None => 0,
            Some(s) if atom.subject() == s => 0,
            Some(_) if atom.subject() == 0 => cfg.subject_untagged_penalty,
            Some(_) => cfg.subject_mismatch_penalty,
        };
        let anchor_pen = topic_pen.saturating_add(subject_pen);
        if max_eff_dist < anchor_pen {
            return None;
        }

        let journal_id = atom.journal_id();
        let (mem_bands, mem_flags) = sem_index.get(journal_id)?;
        let mem_has_sit = (mem_flags & SEM_HAS_SITUATION) != 0;
        let mem_has_act = (mem_flags & SEM_HAS_ACTION) != 0;
        let mem_action_present = atom.has_action() || mem_has_act;

        if !q_has_sit && q_has_act && !mem_has_act {
            return None;
        }
        if q_has_sit && !q_has_act && !mem_has_sit {
            return None;
        }
        if q_has_sit && q_has_act && !mem_has_sit && !mem_has_act {
            return None;
        }

        let dual = q_has_sit && mem_has_sit && q_has_act && mem_has_act;
        let fixed_max = if topic_exact && subject_exact {
            cfg.sem_fixed_max_subject
        } else if topic_exact || subject_exact {
            if dual {
                cfg.sem_fixed_max_topic_dual
            } else {
                cfg.sem_fixed_max_topic_single
            }
        } else if dual {
            cfg.sem_fixed_max_fuzzy_dual
        } else {
            cfg.sem_fixed_max_fuzzy_single
        };
        let effective_max = if max_eff_dist < u16::MAX {
            fixed_max.min(max_eff_dist - anchor_pen)
        } else {
            fixed_max
        };

        let (s_norm, a_norm, s_diag_bits, a_diag_bits) = match query {
            SemanticQuery::Hamming {
                bands: query_bands, ..
            } => score_hamming_bands(
                mem_bands,
                query_bands,
                q_has_sit,
                q_has_act,
                mem_has_sit,
                mem_has_act,
                mem_action_present,
                effective_max,
                cfg,
            )?,
            SemanticQuery::Asymmetric {
                situation: sit_table,
                action: act_table,
                ..
            } => score_asymmetric_bands(
                mem_bands,
                sit_table.as_ref(),
                act_table.as_ref(),
                q_has_sit,
                q_has_act,
                mem_has_sit,
                mem_has_act,
                mem_action_present,
                effective_max,
                cfg,
                asym_caps?,
                compute_diag_bits,
            )?,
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

        if band_dist > effective_max {
            return None;
        }

        if let Some(cutoff) = params.as_of {
            if journal_id > cutoff {
                return None;
            }
        }
        if !params.include_retired && self.is_retired(journal_id, params.as_of) {
            return None;
        }

        let meta = atom.meta();
        if let Some(required_kind) = params.kind_filter {
            if meta.kind != required_kind {
                return None;
            }
        }
        if let Some(min_p) = params.min_proof {
            if meta.proof < min_p {
                return None;
            }
        }

        let eff_dist = band_dist.saturating_add(anchor_pen);
        let similarity_pct = 100u16.saturating_sub(eff_dist.min(100)) as u8;

        // Semantic hits are hard-capped at MatchTier::Partial (never MatchTier::Strong).
        let tier = if !q_has_sit {
            let an = a_norm.unwrap_or(100);
            if an <= cfg.sem_partial_a_veto && (an <= cfg.sem_partial_a_strong || subject_exact) {
                MatchTier::Partial
            } else {
                MatchTier::Weak
            }
        } else if !a_norm.is_some_and(|an| an > cfg.sem_partial_a_veto)
            && (s_norm <= cfg.sem_partial_s_max
                || a_norm.is_some_and(|an| {
                    an <= cfg.sem_partial_a_strong && s_norm <= cfg.sem_partial_s_with_action_max
                })
                || (subject_exact && s_norm <= cfg.sem_partial_subject_s_max))
        {
            MatchTier::Partial
        } else {
            MatchTier::Weak
        };

        let is_fast_lane_anchor = meta.proof >= ProofLevel::DirectObservation
            && !widened
            && (topic_exact || subject_exact)
            && if q_has_sit {
                s_norm <= cfg.sem_fast_lane_s_max
                    && (!q_has_act || a_norm.is_some_and(|an| an <= cfg.sem_fast_lane_a_max))
            } else {
                a_norm.is_some_and(|an| an <= cfg.sem_fast_lane_a_max)
            };

        let (valid_from, valid_until) = self.validity_of(journal_id);
        let constraint_hash = self.constraint_hash_of(journal_id);
        let hit = FetchIndexHit {
            journal_id,
            atom: *atom,
            meta,
            tier,
            match_kind: MatchKind::Semantic,
            similarity_pct,
            eff_dist,
            situation_bits: s_diag_bits,
            action_bits: a_diag_bits,
            action_norm: a_norm,
            topic_matched: topic_exact,
            subject_matched: subject_exact,
            widened,
            opposite_action: false,
            support: 1,
            paired_with_journal_id: None,
            valid_from,
            valid_until,
            constraint_hash,
            support_member_jids: Vec::new(),
        };
        Some((hit, is_fast_lane_anchor))
    }

    #[inline]
    pub(super) fn evaluate_fetch_atom(
        &self,
        atom: &Atom,
        params: &FetchParams<'_>,
        prepared: &PreparedFetchQuery,
        bm25_eval: Option<&Bm25QueryEval>,
    ) -> Option<FetchIndexHit> {
        let topic_exact = params.topic_filter.is_some_and(|t| atom.topic() == t);
        let subject_exact = params.subject_filter.is_some_and(|s| atom.subject() == s);
        let widened = (params.topic_filter.is_some() && !topic_exact)
            || (params.subject_filter.is_some() && !subject_exact);

        if !params.has_situation && !params.has_action && widened {
            return None;
        }

        let cfg = params.config;
        let mem_has_action = atom.has_action();
        if !params.has_situation && params.has_action && !mem_has_action {
            return None;
        }
        let dual = params.has_situation && params.has_action && mem_has_action;
        let fixed_max = if topic_exact && subject_exact {
            cfg.fixed_max_subject
        } else if topic_exact || subject_exact {
            if dual {
                cfg.fixed_max_topic_dual
            } else {
                cfg.fixed_max_topic_single
            }
        } else if dual {
            cfg.fixed_max_fuzzy_dual
        } else {
            cfg.fixed_max_fuzzy_single
        };

        // Fast division-free distance pre-filter before retired-bitset / Meta unpack.
        let (s_bits, s_active) = if params.has_situation {
            let b = &atom.0;
            let a_lo = u64::from_ne_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]);
            let a_hi = u32::from_ne_bytes([b[16], b[17], b[18], b[19]]);
            let bits = (a_lo ^ prepared.s_lo).count_ones() + (a_hi ^ prepared.s_hi).count_ones();
            let mut_neut = (neutral_lanes_u64(a_lo) & prepared.s_neut_lo).count_ones()
                + (neutral_lanes_u32(a_hi) & prepared.s_neut_hi).count_ones();
            (bits, SITUATION_SPOTS.saturating_sub(mut_neut))
        } else {
            (0, SITUATION_SPOTS)
        };

        let (a_bits, a_active) = if params.has_action && mem_has_action {
            let b = &atom.0;
            let wa = u64::from_ne_bytes([b[20], b[21], b[22], b[23], b[24], b[25], b[26], b[27]]);
            let bits = (wa ^ prepared.a_word).count_ones();
            let mut_neut = (neutral_lanes_u64(wa) & prepared.a_neut).count_ones();
            (Some(bits), ACTION_SPOTS.saturating_sub(mut_neut))
        } else {
            (None, ACTION_SPOTS)
        };

        if bm25_eval.is_none() && fixed_max < 100 {
            if params.has_situation && !params.has_action {
                if s_active > 0
                    && u64::from(s_bits.min(s_active)) * 100
                        > (u64::from(fixed_max) + 1) * u64::from(s_active)
                {
                    return None;
                }
            } else if !params.has_situation && params.has_action {
                if let Some(ab) = a_bits {
                    if a_active > 0
                        && u64::from(ab.min(a_active)) * 100
                            > (u64::from(fixed_max) + 1) * u64::from(a_active)
                    {
                        return None;
                    }
                }
            } else if params.has_situation && params.has_action {
                if let Some(ab) = a_bits {
                    let w_s = u64::from(cfg.w_situation);
                    let w_a = u64::from(cfg.w_action);
                    let w_sum = w_s + w_a;
                    if w_sum > 0 && s_active > 0 && a_active > 0 {
                        let sa = u64::from(s_active);
                        let aa = u64::from(a_active);
                        let lhs = (u64::from(s_bits.min(s_active)) * aa * w_s
                            + u64::from(ab.min(a_active)) * sa * w_a)
                            * 100;
                        let rhs = (u64::from(fixed_max) + 2) * w_sum * sa * aa;
                        if lhs > rhs {
                            return None;
                        }
                    }
                } else {
                    if cfg.no_action_penalty > fixed_max {
                        return None;
                    }
                    if s_active > 0 {
                        let eff_cap = u64::from(fixed_max - cfg.no_action_penalty) + 1;
                        if u64::from(s_bits.min(s_active)) * 100 > eff_cap * u64::from(s_active) {
                            return None;
                        }
                    }
                }
            }
        }

        let s_norm: u16 = if params.has_situation {
            if s_active == 0 {
                0
            } else {
                norm_spots(s_bits, s_active)
            }
        } else {
            0
        };
        let a_norm: Option<u16> = a_bits.map(|ab| {
            if a_active == 0 {
                0
            } else {
                norm_spots(ab, a_active)
            }
        });

        let band_dist: u16 = if !params.has_action {
            s_norm
        } else if !params.has_situation {
            a_norm.unwrap_or(100)
        } else if let Some(an) = a_norm {
            weighted_avg(s_norm, an, cfg.w_situation, cfg.w_action)
        } else {
            s_norm.saturating_add(cfg.no_action_penalty)
        };

        if bm25_eval.is_none() && band_dist > fixed_max {
            return None;
        }

        let journal_id = atom.journal_id();
        if let Some(cutoff) = params.as_of {
            if journal_id > cutoff {
                return None;
            }
        }
        if !params.include_retired && self.is_retired(journal_id, params.as_of) {
            return None;
        }

        let meta = atom.meta();
        if let Some(required_kind) = params.kind_filter {
            if meta.kind != required_kind {
                return None;
            }
        }
        if let Some(min_p) = params.min_proof {
            if meta.proof < min_p {
                return None;
            }
        }

        let topic_pen = match params.topic_filter {
            None => 0,
            Some(t) if atom.topic() == t => 0,
            Some(_) if atom.topic() == 0 => cfg.topic_untagged_penalty,
            Some(_) => cfg.topic_mismatch_penalty,
        };
        let subject_pen = match params.subject_filter {
            None => 0,
            Some(s) if atom.subject() == s => 0,
            Some(_) if atom.subject() == 0 => cfg.subject_untagged_penalty,
            Some(_) => cfg.subject_mismatch_penalty,
        };

        let (eff_dist, similarity_pct, tier) = if let Some(eval) = bm25_eval.filter(|e| e.gate_zero_overlap) {
            let bm25_hit = if eval.scores.is_empty() {
                None
            } else {
                eval.scores.get(&journal_id).copied()
            };
            match bm25_hit {
                None => {
                    // Fix 2: Gate zero-overlap lexical SimHash candidates so they cannot earn
                    // Partial/Strong tier or compete on distance against semantic hits.
                    let sim_eff = band_dist
                        .saturating_add(topic_pen)
                        .saturating_add(subject_pen);
                    let gated_dist = 95u16.saturating_add((sim_eff / 20).min(5));
                    let sim_pct = 100u16.saturating_sub(gated_dist.min(100)) as u8;
                    (gated_dist, sim_pct, MatchTier::Weak)
                }
                Some(bm) => {
                    // Fix 1: Stemmed IDF/BM25 + subject/identifier distance, refined by SimHash
                    // only when query term coverage is strong enough to trust it.
                    let blended_band = if bm.coverage_idf >= 0.60 {
                        let avg =
                            ((u32::from(bm.bm25_dist) * 2 + u32::from(band_dist)) / 3) as u16;
                        bm.bm25_dist.min(avg)
                    } else if bm.coverage_idf >= 0.30 {
                        bm.bm25_dist
                            .min(band_dist.max(bm.bm25_dist.saturating_sub(6)))
                    } else {
                        bm.bm25_dist
                    };
                    if blended_band > fixed_max {
                        return None;
                    }
                    let dist = blended_band
                        .saturating_add(topic_pen)
                        .saturating_add(subject_pen);
                    let sim_pct = 100u16.saturating_sub(dist.min(100)) as u8;
                    let action_vetoed = params.has_action
                        && a_norm.is_some_and(|an| an > cfg.partial_a_veto)
                        && bm.coverage_idf < 0.65
                        && !bm.subject_raw_matched;
                    let is_strong = !widened
                        && !action_vetoed
                        && ((bm.subject_raw_matched && bm.bm25_dist <= 30)
                            || (bm.subject_part_hits > 0
                                && bm.coverage_idf >= 0.50
                                && bm.bm25_dist <= 28)
                            || (bm.coverage_idf >= 0.70 && blended_band <= 28)
                            || ((topic_exact || subject_exact)
                                && bm.coverage_idf >= 0.50
                                && blended_band <= 38));
                    let tier = if is_strong {
                        MatchTier::Strong
                    } else if !action_vetoed
                        && ((bm.subject_part_hits > 0 && blended_band <= 55)
                            || (bm.compound_id_matched && blended_band <= 60)
                            || (bm.coverage_idf >= 0.25 && blended_band <= 55))
                    {
                        MatchTier::Partial
                    } else {
                        MatchTier::Weak
                    };
                    (dist, sim_pct, tier)
                }
            }
        } else {
            let eff_dist = band_dist
                .saturating_add(topic_pen)
                .saturating_add(subject_pen);
            let similarity_pct = 100u16.saturating_sub(eff_dist.min(100)) as u8;

            let tier = if !params.has_situation && !params.has_action {
                MatchTier::Strong
            } else if !params.has_situation {
                let an = a_norm.unwrap_or(100);
                if !widened
                    && (topic_exact || subject_exact || an <= cfg.strong_unanchored_s_max)
                    && an <= cfg.strong_a_max
                {
                    MatchTier::Strong
                } else if an <= cfg.partial_a_veto
                    && (an <= cfg.strong_a_max || (subject_exact && an <= cfg.partial_a_veto))
                {
                    MatchTier::Partial
                } else {
                    MatchTier::Weak
                }
            } else {
                let is_strong = !widened
                    && (topic_exact || subject_exact || s_norm <= cfg.strong_unanchored_s_max)
                    && s_norm <= cfg.strong_s_max
                    && (!params.has_action || a_norm.is_some_and(|an| an <= cfg.strong_a_max));

                if is_strong {
                    MatchTier::Strong
                } else if !a_norm.is_some_and(|an| an > cfg.partial_a_veto)
                    && (s_norm <= cfg.strong_s_max
                        || a_norm.is_some_and(|an| {
                            an <= cfg.partial_a_strong && s_norm <= cfg.partial_s_with_action_max
                        })
                        || (subject_exact && s_norm <= cfg.partial_subject_s_max))
                {
                    MatchTier::Partial
                } else {
                    MatchTier::Weak
                }
            };
            (eff_dist, similarity_pct, tier)
        };

        let (valid_from, valid_until) = self.validity_of(journal_id);
        let constraint_hash = self.constraint_hash_of(journal_id);
        Some(FetchIndexHit {
            journal_id,
            atom: *atom,
            meta,
            tier,
            match_kind: MatchKind::Lexical,
            similarity_pct,
            eff_dist,
            situation_bits: s_bits.min(u32::from(u16::MAX)) as u16,
            action_bits: a_bits.map(|ab| ab.min(u32::from(u16::MAX)) as u16),
            action_norm: a_norm,
            topic_matched: topic_exact,
            subject_matched: subject_exact,
            widened,
            opposite_action: false,
            support: 1,
            paired_with_journal_id: None,
            valid_from,
            valid_until,
            constraint_hash,
            support_member_jids: Vec::new(),
        })
    }

}

#[derive(Debug, Clone, Copy)]
pub(super) struct PreparedFetchQuery {
    pub(super) s_lo: u64,
    pub(super) s_hi: u32,
    pub(super) s_neut_lo: u64,
    pub(super) s_neut_hi: u32,
    pub(super) a_word: u64,
    pub(super) a_neut: u64,
}

impl PreparedFetchQuery {
    #[inline]
    pub(super) fn new(params: &FetchParams<'_>) -> Self {
        let q = &params.query.0;
        let s_lo = u64::from_ne_bytes([q[8], q[9], q[10], q[11], q[12], q[13], q[14], q[15]]);
        let s_hi = u32::from_ne_bytes([q[16], q[17], q[18], q[19]]);
        let a_word = u64::from_ne_bytes([q[20], q[21], q[22], q[23], q[24], q[25], q[26], q[27]]);
        Self {
            s_lo,
            s_hi,
            s_neut_lo: neutral_lanes_u64(s_lo),
            s_neut_hi: neutral_lanes_u32(s_hi),
            a_word,
            a_neut: neutral_lanes_u64(a_word),
        }
    }
}

pub(super) struct AsymmetricCapTables {
    pub(super) single: [u32; 101],
    pub(super) dual: [u32; 101],
}

pub(super) fn asymmetric_cap_tables() -> &'static AsymmetricCapTables {
    static TABLES: OnceLock<AsymmetricCapTables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let mut single = [0u32; 101];
        let mut dual = [0u32; 101];
        for n in 0..=100u16 {
            single[n as usize] = asymmetric_single_disagreement_cap(n);
            dual[n as usize] = asymmetric_dual_sum_disagreement_cap(n);
        }
        AsymmetricCapTables { single, dual }
    })
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn score_hamming_bands(
    mem_bands: &SemanticBands,
    query_bands: &SemanticBands,
    q_has_sit: bool,
    q_has_act: bool,
    mem_has_sit: bool,
    mem_has_act: bool,
    mem_action_present: bool,
    fixed_max: u16,
    cfg: &FetchConfig,
) -> Option<(u16, Option<u16>, u16, Option<u16>)> {
    let s_bits = if q_has_sit && mem_has_sit {
        hamming_256(&mem_bands.situation, &query_bands.situation)
    } else {
        SEM_CHANCE_BITS
    };
    let a_bits = if q_has_act && mem_action_present {
        if mem_has_act {
            Some(hamming_256(&mem_bands.action, &query_bands.action))
        } else {
            Some(SEM_CHANCE_BITS)
        }
    } else {
        None
    };

    // Fast division-free distance pre-filter before as_of / retired-bitset / Meta unpack.
    if fixed_max < 100 {
        let chance = u64::from(SEM_CHANCE_BITS);
        if q_has_sit && !q_has_act {
            if u64::from(s_bits.min(SEM_CHANCE_BITS)) * 100
                > (u64::from(fixed_max) + 1) * chance
            {
                return None;
            }
        } else if !q_has_sit && q_has_act {
            if let Some(ab) = a_bits {
                if u64::from(ab.min(SEM_CHANCE_BITS)) * 100
                    > (u64::from(fixed_max) + 1) * chance
                {
                    return None;
                }
            }
        } else if q_has_sit && q_has_act {
            if let Some(ab) = a_bits {
                let w_s = u64::from(cfg.w_situation);
                let w_a = u64::from(cfg.w_action);
                let w_sum = w_s + w_a;
                if w_sum > 0 {
                    let lhs = (u64::from(s_bits.min(SEM_CHANCE_BITS)) * w_s
                        + u64::from(ab.min(SEM_CHANCE_BITS)) * w_a)
                        * 100;
                    let rhs = (u64::from(fixed_max) + 2) * w_sum * chance;
                    if lhs > rhs {
                        return None;
                    }
                }
            } else {
                if cfg.sem_no_action_penalty > fixed_max {
                    return None;
                }
                let eff_cap = u64::from(fixed_max - cfg.sem_no_action_penalty) + 1;
                if u64::from(s_bits.min(SEM_CHANCE_BITS)) * 100 > eff_cap * chance {
                    return None;
                }
            }
        }
    }

    let s_norm: u16 = if q_has_sit {
        if mem_has_sit {
            norm_semantic_bits(s_bits)
        } else {
            100
        }
    } else {
        0
    };
    let a_norm: Option<u16> = a_bits.map(norm_semantic_bits);
    let s_diag = if q_has_sit && mem_has_sit {
        s_bits as u16
    } else {
        0
    };
    let a_diag = a_bits.map(|b| b as u16);
    Some((s_norm, a_norm, s_diag, a_diag))
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn score_asymmetric_bands(
    mem_bands: &SemanticBands,
    sit_table: Option<&AsymmetricBandTable>,
    act_table: Option<&AsymmetricBandTable>,
    q_has_sit: bool,
    q_has_act: bool,
    mem_has_sit: bool,
    mem_has_act: bool,
    mem_action_present: bool,
    fixed_max: u16,
    cfg: &FetchConfig,
    caps: &AsymmetricCapTables,
    compute_diag_bits: bool,
) -> Option<(u16, Option<u16>, u16, Option<u16>)> {
    let s_dis = if q_has_sit && mem_has_sit {
        sit_table?.weighted_disagreement(&mem_bands.situation)
    } else {
        SEM_ASYM_CHANCE
    };

    if fixed_max < 100 {
        if q_has_sit && !q_has_act {
            if s_dis > caps.single[fixed_max as usize] {
                return None;
            }
        } else if q_has_sit && q_has_act && !mem_action_present {
            if cfg.sem_no_action_penalty > fixed_max {
                return None;
            }
            if s_dis > caps.single[(fixed_max - cfg.sem_no_action_penalty) as usize] {
                return None;
            }
        } else if q_has_sit
            && q_has_act
            && cfg.w_situation == cfg.w_action
            && cfg.w_situation > 0
            && s_dis.min(SEM_ASYM_CHANCE) > caps.dual[fixed_max as usize]
        {
            return None;
        }
    }

    let a_dis = if q_has_act && mem_action_present {
        if mem_has_act {
            Some(act_table?.weighted_disagreement(&mem_bands.action))
        } else {
            Some(SEM_ASYM_CHANCE)
        }
    } else {
        None
    };

    if fixed_max < 100 {
        if !q_has_sit && q_has_act {
            if a_dis.is_some_and(|ad| ad > caps.single[fixed_max as usize]) {
                return None;
            }
        } else if q_has_sit && q_has_act {
            if let Some(ad) = a_dis {
                if cfg.w_situation == cfg.w_action && cfg.w_situation > 0 {
                    if s_dis.min(SEM_ASYM_CHANCE) + ad.min(SEM_ASYM_CHANCE)
                        > caps.dual[fixed_max as usize]
                    {
                        return None;
                    }
                } else {
                    let w_s = u64::from(cfg.w_situation);
                    let w_a = u64::from(cfg.w_action);
                    let w_sum = w_s + w_a;
                    if w_sum > 0 {
                        let chance = u64::from(SEM_ASYM_CHANCE);
                        let lhs = (u64::from(s_dis.min(SEM_ASYM_CHANCE)) * w_s
                            + u64::from(ad.min(SEM_ASYM_CHANCE)) * w_a)
                            * 100;
                        let rhs = (u64::from(fixed_max) + 2) * w_sum * chance;
                        if lhs > rhs {
                            return None;
                        }
                    }
                }
            }
        }
    }

    let s_norm: u16 = if q_has_sit {
        if mem_has_sit {
            norm_asymmetric_disagreement(s_dis)
        } else {
            100
        }
    } else {
        0
    };
    let a_norm: Option<u16> = a_dis.map(norm_asymmetric_disagreement);
    let s_diag = if compute_diag_bits && q_has_sit && mem_has_sit {
        asymmetric_equiv_bits(s_dis)
    } else {
        0
    };
    let a_diag = if compute_diag_bits {
        a_dis.map(asymmetric_equiv_bits)
    } else {
        None
    };
    Some((s_norm, a_norm, s_diag, a_diag))
}

#[inline]
pub(super) fn norm_spots(bits: u32, spots: u32) -> u16 {
    ((bits.min(spots) * 100 + (spots / 2)) / spots) as u16
}

#[inline]
pub(super) fn neutral_lanes_u64(w: u64) -> u64 {
    (w & 0x5555_5555_5555_5555) & !(w >> 1)
}

#[inline]
fn neutral_lanes_u32(w: u32) -> u32 {
    (w & 0x5555_5555) & !(w >> 1)
}

#[inline]
pub(super) fn weighted_avg(a: u16, b: u16, w_a: u32, w_b: u32) -> u16 {
    let wa = u64::from(w_a);
    let wb = u64::from(w_b);
    let w_sum = wa + wb;
    if w_sum == 0 {
        a
    } else {
        ((u64::from(a) * wa + u64::from(b) * wb + (w_sum / 2)) / w_sum) as u16
    }
}

#[inline]
pub(super) fn compatible_action(a: &Atom, b: &Atom, same_action_max_bits: u32) -> bool {
    !a.has_action() || !b.has_action() || a.action_distance(b) <= same_action_max_bits
}

#[inline]
pub(super) fn compatible_hit_actions(
    a: &FetchIndexHit,
    b: &FetchIndexHit,
    cfg: &FetchConfig,
    sem_index: Option<&SemanticIndex>,
) -> bool {
    if compatible_action(&a.atom, &b.atom, cfg.same_action_max_bits) {
        return true;
    }
    if a.match_kind == MatchKind::Semantic || b.match_kind == MatchKind::Semantic {
        if let Some(sem) = sem_index {
            if let (Some((ba, fa)), Some((bb, fb))) = (sem.get(a.journal_id), sem.get(b.journal_id))
            {
                if (fa & SEM_HAS_ACTION) == 0 || (fb & SEM_HAS_ACTION) == 0 {
                    return false;
                }
                return hamming_256(&ba.action, &bb.action) <= cfg.sem_same_action_max_bits;
            }
        }
    }
    false
}

