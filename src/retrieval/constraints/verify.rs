use super::extract::{
    extract_constraint, has_strict_negation, operations_are_opposite, temperature_to_celsius,
    unit_scale,
};
use super::{
    ComparisonOp, ConstraintRecord, Direction, NumericConstraint, Polarity, VerifyDecision,
    VerifyStatus,
};

fn properties_compatible(a: Option<&str>, b: Option<&str>) -> bool {
    let (Some(pa), Some(pb)) = (a, b) else {
        return true;
    };
    if pa == pb {
        return true;
    }
    let toks_a: Vec<&str> = pa
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .collect();
    let toks_b: Vec<&str> = pb
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .collect();
    if toks_a.is_empty() || toks_b.is_empty() {
        return true;
    }
    toks_a.iter().any(|wa| toks_b.contains(wa))
}

fn compare_direction(q: &Direction, m: &Direction) -> VerifyDecision {
    match (&q.source, &q.target, &m.source, &m.target) {
        (Some(qf), Some(qt), Some(mf), Some(mt)) => {
            if qf == mf && qt == mt {
                VerifyDecision::verified()
            } else if qf == mt && qt == mf && qf != qt {
                VerifyDecision::mismatch(format!(
                    "direction_reversed: {qf} -> {qt} vs {mf} -> {mt}"
                ))
            } else if qf == mf || qt == mt || qf == mt || qt == mf {
                VerifyDecision::mismatch(format!(
                    "direction_mismatch: {qf} -> {qt} vs {mf} -> {mt}"
                ))
            } else {
                VerifyDecision::unverified()
            }
        }
        (Some(qf), None, None, Some(mt)) if qf == mt => VerifyDecision::mismatch(format!(
            "direction_reversed: from {qf} vs to {mt}"
        )),
        (None, Some(qt), Some(mf), None) if qt == mf => VerifyDecision::mismatch(format!(
            "direction_reversed: to {qt} vs from {mf}"
        )),
        (Some(qf), None, Some(mf), None) => {
            if qf == mf {
                VerifyDecision::verified()
            } else {
                VerifyDecision::mismatch(format!("direction_mismatch: from {qf} vs from {mf}"))
            }
        }
        (None, Some(qt), None, Some(mt)) => {
            if qt == mt {
                VerifyDecision::verified()
            } else {
                VerifyDecision::mismatch(format!("direction_mismatch: to {qt} vs to {mt}"))
            }
        }
        _ => VerifyDecision::unverified(),
    }
}

enum NumericScaleOutcome {
    Comparable(f64, f64),
    UnitMissingOneSide,
    IncompatibleUnits,
}

fn scale_numeric_pair(q: &NumericConstraint, m: &NumericConstraint) -> NumericScaleOutcome {
    match (q.unit.as_deref(), m.unit.as_deref()) {
        (None, None) => NumericScaleOutcome::Comparable(q.value, m.value),
        (Some(_), None) | (None, Some(_)) => NumericScaleOutcome::UnitMissingOneSide,
        (Some(qu), Some(mu)) if qu == mu => NumericScaleOutcome::Comparable(q.value, m.value),
        (Some(qu), Some(mu)) => {
            if let (Some(qc), Some(mc)) = (
                temperature_to_celsius(qu, q.value),
                temperature_to_celsius(mu, m.value),
            ) {
                NumericScaleOutcome::Comparable(qc, mc)
            } else if let (Some((q_dim, q_scale)), Some((m_dim, m_scale))) =
                (unit_scale(qu), unit_scale(mu))
            {
                if q_dim == m_dim {
                    NumericScaleOutcome::Comparable(q.value * q_scale, m.value * m_scale)
                } else {
                    NumericScaleOutcome::IncompatibleUnits
                }
            } else {
                NumericScaleOutcome::IncompatibleUnits
            }
        }
    }
}

pub(super) fn compare_single_numeric(q: &NumericConstraint, m: &NumericConstraint) -> VerifyDecision {
    const EPS: f64 = 1e-9;

    let q_op = q.op.unwrap_or(ComparisonOp::Eq);
    let m_op = m.op.unwrap_or(ComparisonOp::Eq);

    // Opposite inequality directions (e.g. `< 30` vs `> 30`, `<= 16` vs `>= 16`).
    let q_is_upper = matches!(q_op, ComparisonOp::Lt | ComparisonOp::Le);
    let q_is_lower = matches!(q_op, ComparisonOp::Gt | ComparisonOp::Ge);
    let m_is_upper = matches!(m_op, ComparisonOp::Lt | ComparisonOp::Le);
    let m_is_lower = matches!(m_op, ComparisonOp::Gt | ComparisonOp::Ge);

    let (qv, mv) = match scale_numeric_pair(q, m) {
        NumericScaleOutcome::Comparable(qv, mv) => (qv, mv),
        NumericScaleOutcome::IncompatibleUnits => {
            return VerifyDecision::mismatch(format!(
                "numeric_unit_mismatch: {} vs {}",
                q.format_short(),
                m.format_short()
            ));
        }
        NumericScaleOutcome::UnitMissingOneSide => {
            if (q_is_upper && m_is_lower) || (q_is_lower && m_is_upper) {
                return VerifyDecision::mismatch(format!(
                    "numeric_operator_mismatch: {} vs {}",
                    q.format_short(),
                    m.format_short()
                ));
            }
            if (q.value < -EPS && m.value > EPS) || (q.value > EPS && m.value < -EPS) {
                return VerifyDecision::mismatch(format!(
                    "numeric_sign_mismatch: {} vs {}",
                    q.format_short(),
                    m.format_short()
                ));
            }
            return VerifyDecision::unverified();
        }
    };

    if (q_is_upper && m_is_lower) || (q_is_lower && m_is_upper) {
        return VerifyDecision::mismatch(format!(
            "numeric_operator_mismatch: {} vs {}",
            q.format_short(),
            m.format_short()
        ));
    }

    // Opposite signs on non-zero numbers.
    if (qv < -EPS && mv > EPS) || (qv > EPS && mv < -EPS) {
        return VerifyDecision::mismatch(format!(
            "numeric_sign_mismatch: {} vs {}",
            q.format_short(),
            m.format_short()
        ));
    }

    // Exact value vs exact value (or unspecified operators treated as values).
    match (q_op, m_op) {
        (ComparisonOp::Eq, ComparisonOp::Eq) => {
            if (qv - mv).abs() <= EPS {
                VerifyDecision::verified()
            } else {
                VerifyDecision::mismatch(format!(
                    "numeric_value_mismatch: {} vs {}",
                    q.format_short(),
                    m.format_short()
                ))
            }
        }
        (ComparisonOp::Eq, ComparisonOp::Ne) | (ComparisonOp::Ne, ComparisonOp::Eq) => {
            if (qv - mv).abs() <= EPS {
                VerifyDecision::mismatch(format!(
                    "numeric_operator_mismatch: {} vs {}",
                    q.format_short(),
                    m.format_short()
                ))
            } else {
                VerifyDecision::verified()
            }
        }
        (ComparisonOp::Eq, ComparisonOp::Lt) => {
            if qv < mv - EPS {
                VerifyDecision::verified()
            } else {
                VerifyDecision::mismatch(format!(
                    "numeric_bound_mismatch: {} vs {}",
                    q.format_short(),
                    m.format_short()
                ))
            }
        }
        (ComparisonOp::Eq, ComparisonOp::Le) => {
            if qv <= mv + EPS {
                VerifyDecision::verified()
            } else {
                VerifyDecision::mismatch(format!(
                    "numeric_bound_mismatch: {} vs {}",
                    q.format_short(),
                    m.format_short()
                ))
            }
        }
        (ComparisonOp::Eq, ComparisonOp::Gt) => {
            if qv > mv + EPS {
                VerifyDecision::verified()
            } else {
                VerifyDecision::mismatch(format!(
                    "numeric_bound_mismatch: {} vs {}",
                    q.format_short(),
                    m.format_short()
                ))
            }
        }
        (ComparisonOp::Eq, ComparisonOp::Ge) => {
            if qv >= mv - EPS {
                VerifyDecision::verified()
            } else {
                VerifyDecision::mismatch(format!(
                    "numeric_bound_mismatch: {} vs {}",
                    q.format_short(),
                    m.format_short()
                ))
            }
        }
        (ComparisonOp::Lt, ComparisonOp::Eq) => {
            if mv < qv - EPS {
                VerifyDecision::verified()
            } else {
                VerifyDecision::mismatch(format!(
                    "numeric_bound_mismatch: {} vs {}",
                    q.format_short(),
                    m.format_short()
                ))
            }
        }
        (ComparisonOp::Le, ComparisonOp::Eq) => {
            if mv <= qv + EPS {
                VerifyDecision::verified()
            } else {
                VerifyDecision::mismatch(format!(
                    "numeric_bound_mismatch: {} vs {}",
                    q.format_short(),
                    m.format_short()
                ))
            }
        }
        (ComparisonOp::Gt, ComparisonOp::Eq) => {
            if mv > qv + EPS {
                VerifyDecision::verified()
            } else {
                VerifyDecision::mismatch(format!(
                    "numeric_bound_mismatch: {} vs {}",
                    q.format_short(),
                    m.format_short()
                ))
            }
        }
        (ComparisonOp::Ge, ComparisonOp::Eq) => {
            if mv >= qv - EPS {
                VerifyDecision::verified()
            } else {
                VerifyDecision::mismatch(format!(
                    "numeric_bound_mismatch: {} vs {}",
                    q.format_short(),
                    m.format_short()
                ))
            }
        }
        (ComparisonOp::Lt, ComparisonOp::Lt) | (ComparisonOp::Le, ComparisonOp::Le) => {
            if (qv - mv).abs() <= EPS {
                VerifyDecision::verified()
            } else if qv < mv {
                VerifyDecision::unverified()
            } else {
                VerifyDecision::mismatch(format!(
                    "numeric_bound_mismatch: {} vs {}",
                    q.format_short(),
                    m.format_short()
                ))
            }
        }
        (ComparisonOp::Lt, ComparisonOp::Le) => {
            if qv <= mv + EPS {
                VerifyDecision::unverified()
            } else {
                VerifyDecision::mismatch(format!(
                    "numeric_bound_mismatch: {} vs {}",
                    q.format_short(),
                    m.format_short()
                ))
            }
        }
        (ComparisonOp::Le, ComparisonOp::Lt) => {
            if qv < mv - EPS {
                VerifyDecision::unverified()
            } else {
                VerifyDecision::mismatch(format!(
                    "numeric_bound_mismatch: {} vs {}",
                    q.format_short(),
                    m.format_short()
                ))
            }
        }
        (ComparisonOp::Gt, ComparisonOp::Gt) | (ComparisonOp::Ge, ComparisonOp::Ge) => {
            if (qv - mv).abs() <= EPS {
                VerifyDecision::verified()
            } else if qv > mv {
                VerifyDecision::unverified()
            } else {
                VerifyDecision::mismatch(format!(
                    "numeric_bound_mismatch: {} vs {}",
                    q.format_short(),
                    m.format_short()
                ))
            }
        }
        (ComparisonOp::Gt, ComparisonOp::Ge) => {
            if qv >= mv - EPS {
                VerifyDecision::unverified()
            } else {
                VerifyDecision::mismatch(format!(
                    "numeric_bound_mismatch: {} vs {}",
                    q.format_short(),
                    m.format_short()
                ))
            }
        }
        (ComparisonOp::Ge, ComparisonOp::Gt) => {
            if qv > mv + EPS {
                VerifyDecision::unverified()
            } else {
                VerifyDecision::mismatch(format!(
                    "numeric_bound_mismatch: {} vs {}",
                    q.format_short(),
                    m.format_short()
                ))
            }
        }
        (ComparisonOp::Ne, ComparisonOp::Ne) => {
            if (qv - mv).abs() <= EPS {
                VerifyDecision::verified()
            } else {
                VerifyDecision::mismatch(format!(
                    "numeric_bound_mismatch: {} vs {}",
                    q.format_short(),
                    m.format_short()
                ))
            }
        }
        _ => VerifyDecision::unverified(),
    }
}

fn verify_constraints_detailed(
    query: &ConstraintRecord,
    candidate: &ConstraintRecord,
) -> (VerifyDecision, bool) {
    let mut mismatches: Vec<String> = Vec::new();
    let mut verified_dims = 0u32;
    let mut has_unverified_compared_dim = false;

    // 1. Polarity (`do` vs `do_not`).
    if let (Some(qp), Some(mp)) = (query.polarity, candidate.polarity) {
        if qp != mp {
            mismatches.push(format!(
                "polarity_mismatch: {} vs {}",
                qp.as_str(),
                mp.as_str()
            ));
        } else {
            verified_dims += 1;
        }
    }

    // 2. Operation (`enable` vs `disable`, `increase` vs `decrease`, `install` vs `remove`, etc.).
    if let (Some(qop), Some(mop)) = (query.operation.as_deref(), candidate.operation.as_deref()) {
        if operations_are_opposite(qop, mop) {
            mismatches.push(format!("operation_mismatch: {qop} vs {mop}"));
        } else if qop == mop {
            verified_dims += 1;
        }
    }

    // 3. Direction (`from` / `to`).
    if let (Some(qdir), Some(mdir)) = (query.direction.as_ref(), candidate.direction.as_ref()) {
        let decision = compare_direction(qdir, mdir);
        match decision.status {
            VerifyStatus::Mismatch => {
                if let Some(reason) = decision.reason {
                    mismatches.push(reason);
                }
            }
            VerifyStatus::Verified => verified_dims += 1,
            VerifyStatus::Unverified => has_unverified_compared_dim = true,
        }
    }

    // 4. Numeric constraints (sign, operator, value, unit).
    if !query.numeric.is_empty()
        && !candidate.numeric.is_empty()
        && properties_compatible(query.property.as_deref(), candidate.property.as_deref())
    {
        let pair_count = query.numeric.len().min(candidate.numeric.len());
        for idx in 0..pair_count {
            let decision = compare_single_numeric(&query.numeric[idx], &candidate.numeric[idx]);
            match decision.status {
                VerifyStatus::Mismatch => {
                    if let Some(reason) = decision.reason {
                        mismatches.push(reason);
                    }
                }
                VerifyStatus::Verified => verified_dims += 1,
                VerifyStatus::Unverified => has_unverified_compared_dim = true,
            }
        }
    }

    if !mismatches.is_empty() {
        return (
            VerifyDecision::mismatch(mismatches.join("; ")),
            has_unverified_compared_dim,
        );
    }
    if verified_dims > 0 && !has_unverified_compared_dim {
        (VerifyDecision::verified(), false)
    } else {
        (VerifyDecision::unverified(), has_unverified_compared_dim)
    }
}

/// Core structured verification between two [`ConstraintRecord`]s.
///
/// Unknown fields on either side remain `"unverified"` and never trigger a mismatch.
pub fn verify_constraints(query: &ConstraintRecord, candidate: &ConstraintRecord) -> VerifyDecision {
    verify_constraints_detailed(query, candidate).0
}

fn fallback_polarity_from_text(situation: &str, action: &str, text: &str) -> Option<Polarity> {
    let extracted = extract_constraint(situation, action, text);
    if extracted.polarity.is_some() {
        return extracted.polarity;
    }
    if (!action.trim().is_empty() && has_strict_negation(action))
        || (!situation.trim().is_empty() && has_strict_negation(situation))
        || (!text.trim().is_empty() && has_strict_negation(text))
    {
        return Some(Polarity::DoNot);
    }
    None
}

/// The ONE unified verify gate executed by every retrieval path (lexical, semantic, merged)
/// and pair-compatibility check.
#[allow(clippy::too_many_arguments)]
pub fn verify_hit_gate(
    query_constraint: &ConstraintRecord,
    query_situation: &str,
    query_action: &str,
    candidate_constraint: &ConstraintRecord,
    candidate_situation: &str,
    candidate_action: &str,
    candidate_text: &str,
) -> VerifyDecision {
    // 1. Primary structured constraint verification.
    //    If a partial host constraint left `polarity == None`, fall back to text polarity
    //    extraction so explicit negations like "do not set timeout to 30" cannot slip through.
    let q_fallback_pol = if query_constraint.polarity.is_none() {
        fallback_polarity_from_text(query_situation, query_action, "")
    } else {
        None
    };
    let c_fallback_pol = if candidate_constraint.polarity.is_none() {
        fallback_polarity_from_text(candidate_situation, candidate_action, candidate_text)
    } else {
        None
    };

    let (mut decision, _) = if q_fallback_pol.is_some() || c_fallback_pol.is_some() {
        let mut q_eff = query_constraint.clone();
        let mut c_eff = candidate_constraint.clone();
        if q_eff.polarity.is_none() {
            q_eff.polarity = q_fallback_pol;
        }
        if c_eff.polarity.is_none() {
            c_eff.polarity = c_fallback_pol;
        }
        // If one side has an explicit/fallback DoNot and the other side still has None
        // (e.g. partial host constraint on non-negated text without an operation verb),
        // treat the non-negated side as Do for polarity comparison.
        if q_eff.polarity == Some(Polarity::DoNot)
            && c_eff.polarity.is_none()
            && (!candidate_action.trim().is_empty()
                || !candidate_situation.trim().is_empty()
                || !candidate_text.trim().is_empty())
        {
            c_eff.polarity = Some(Polarity::Do);
        } else if c_eff.polarity == Some(Polarity::DoNot)
            && q_eff.polarity.is_none()
            && (!query_action.trim().is_empty() || !query_situation.trim().is_empty())
        {
            q_eff.polarity = Some(Polarity::Do);
        }
        verify_constraints_detailed(&q_eff, &c_eff)
    } else {
        verify_constraints_detailed(query_constraint, candidate_constraint)
    };
    if decision.is_mismatch() {
        return decision;
    }

    // 2. Situation-level constraint and polarity checks, even when `action=` drove the
    //    primary ConstraintRecord (e.g. `situation="timeout < 30"` vs `situation="timeout > 30"`,
    //    or `situation="caching is enabled"` vs `situation="caching is disabled"`).
    if !query_situation.trim().is_empty() && !candidate_situation.trim().is_empty() {
        let either_has_action = !query_action.trim().is_empty() || !candidate_action.trim().is_empty();
        if either_has_action
            || (!query_constraint.is_host_supplied() && !candidate_constraint.is_host_supplied())
        {
            let q_sit_rec = extract_constraint(query_situation, "", "");
            let c_sit_rec = extract_constraint(candidate_situation, "", "");
            let (sit_decision, sit_unverified_compared) =
                verify_constraints_detailed(&q_sit_rec, &c_sit_rec);
            if sit_decision.is_mismatch() {
                let reason = sit_decision.reason.unwrap_or_default();
                return VerifyDecision::mismatch(format!("situation_{reason}"));
            }
            if !query_constraint.is_host_supplied()
                && !candidate_constraint.is_host_supplied()
                && has_strict_negation(query_situation) != has_strict_negation(candidate_situation)
            {
                let q_pol = if has_strict_negation(query_situation) {
                    "do_not"
                } else {
                    "do"
                };
                let m_pol = if has_strict_negation(candidate_situation) {
                    "do_not"
                } else {
                    "do"
                };
                return VerifyDecision::mismatch(format!(
                    "situation_polarity_mismatch: {q_pol} vs {m_pol}"
                ));
            }
            if decision.status == VerifyStatus::Verified && sit_unverified_compared {
                decision = VerifyDecision::unverified();
            }
        }
    }

    decision
}

