//! Public event, search hit, and hybrid fetch result models.

use crate::retrieval::constraints::ConstraintRecord;
use crate::retrieval::terms::RetrievalAttribution;

#[cfg_attr(
    feature = "python",
    pyo3::pyclass(frozen, get_all, module = "cortex_memory")
)]
#[derive(Debug, Clone)]
pub struct Event {
    pub position: i64,
    pub event_id: String,
    pub topic: String,
    pub subject: String,
    pub author: String,
    pub origin_id: String,
    pub lineage_id: Option<String>,
    pub episode_id: Option<String>,
    pub capture_reason: Option<String>,
    pub valid_from: Option<i64>,
    pub valid_until: Option<i64>,
    pub text: String,
    pub payload: Vec<u8>,
    pub supersedes: Vec<String>,
    pub constraint: Option<ConstraintRecord>,
}

#[cfg_attr(
    feature = "python",
    pyo3::pyclass(frozen, get_all, module = "cortex_memory")
)]
#[derive(Debug, Clone)]
pub struct SearchHit {
    pub event: Event,
    pub distance: u32,
    pub widened: bool,
    pub kind: String,
    pub outcome: String,
    pub proof: String,
    pub atom_hex: String,
}

#[cfg_attr(
    feature = "python",
    pyo3::pyclass(frozen, get_all, module = "cortex_memory")
)]
#[derive(Debug, Clone)]
pub struct PartBreakdown {
    pub eff_dist: u16,
    pub situation_bits: u16,
    pub action_bits: Option<u16>,
    pub topic_matched: bool,
    pub subject_matched: bool,
    pub widened: bool,
}

#[cfg_attr(
    feature = "python",
    pyo3::pyclass(frozen, get_all, module = "cortex_memory")
)]
#[derive(Debug, Clone)]
pub struct FetchHit {
    pub event_id: String,
    pub position: i64,
    pub tier: String,
    pub match_kind: String,
    pub similarity_pct: u8,
    pub kind: String,
    pub outcome: String,
    pub proof: String,
    pub support: u32,
    pub origin_id: String,
    pub lineage_id: Option<String>,
    pub valid_from: Option<i64>,
    pub valid_until: Option<i64>,
    pub topic: String,
    pub subject: String,
    pub situation: String,
    pub action: String,
    pub result: String,
    pub snippet: String,
    pub text_truncated: bool,
    pub paired_with: Option<String>,
    pub exception_ids: Vec<String>,
    pub warning: Option<String>,
    pub verify_status: String,
    pub verify_reason: Option<String>,
    pub constraint: Option<ConstraintRecord>,
    pub why: PartBreakdown,
    pub attribution: RetrievalAttribution,
}

#[cfg_attr(
    feature = "python",
    pyo3::pyclass(frozen, get_all, module = "cortex_memory")
)]
#[derive(Debug, Clone)]
pub struct FetchResponse {
    pub status: String,
    pub hits: Vec<FetchHit>,
    pub widened: bool,
    pub truncated: bool,
    pub indexed_through: i64,
    pub omitted_conflict_ids: Vec<i64>,
}

impl FetchResponse {
    /// Return the preserved [`RetrievalAttribution`] for `event_id` if present in `hits`.
    pub fn attribution_for(&self, event_id: &str) -> Option<RetrievalAttribution> {
        self.hits
            .iter()
            .find(|h| h.event_id == event_id)
            .map(|h| h.attribution.clone())
    }
}

