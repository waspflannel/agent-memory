use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::Read;
use std::path::{Path, PathBuf};

use crate::core::atom::{
    ATOM_VERSION, Atom, AtomMask, MemoryKind, Meta, ProofLevel, masked_hamming,
};
use crate::retrieval::semantic::{
    SEM_HAS_ACTION, SEM_HAS_SITUATION, SemanticBands, SemanticIndex, SemanticQuery,
    SemanticScoreMode,
};

mod bench;
mod bm25;
mod conflicts;
mod ranking;
mod scoring;
mod sidecar;

pub use bench::{
    CANONICAL_BENCH_SEED, CutoffCurvePoint, FetchBenchmark, FetchModeMetrics,
    FetchModesBenchmark, Gear1Benchmark, benchmark_fetch, benchmark_fetch_modes,
    benchmark_fetch_modes_with_seed, benchmark_fetch_modes_with_seed_and_options,
    benchmark_fetch_modes_with_seed_and_scoring, benchmark_fetch_with_config,
    benchmark_fetch_with_seed_and_config, benchmark_gear1,
};
pub(crate) use bm25::{Bm25DocTokens, Bm25Index, extract_bm25_doc_tokens};
use bm25::Bm25QueryEval;
pub(crate) use conflicts::{collect_conflict_involved_filtered, validity_intervals_overlap};
pub(crate) use ranking::{
    dedup_stage1_hits, fetch_primary_cmp, has_strong_trusted_hit, merge_fetch_results,
    merge_lexical_and_semantic_results, merge_shortlists, rerank_semantic_shortlist,
};
use ranking::{ShortlistHeap, finalize_fetch_hits};
use scoring::{PreparedFetchQuery, asymmetric_cap_tables, neutral_lanes_u64};
use sidecar::{ATOM_BYTES, SIDECAR_HEADER_LEN, SIDECAR_MAGIC, fnv1a_64};

pub const FLUSH_THRESHOLD: usize = 4096;
pub const COMPACT_BLOCK_LIMIT: usize = 8;
pub const APPEND_COMPACT_THRESHOLD: usize = 4096;
pub const APPEND_COMPACT_MAX_THRESHOLD: usize = 32_768;
/// Cap bitset at 1M u64 words (8 MiB = 67,108,864 journal IDs); larger IDs fall back to `retired_at`.
const MAX_BITSET_WORDS: usize = 1 << 20;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SidecarAppendOutcome {
    Appended(u64),
    LengthChanged(u64),
    NeedsSnapshot,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SidecarDiskState {
    pub disk_through: i64,
    pub appended_records: usize,
    pub total_records: usize,
    pub file_len: u64,
    pub header_reloaded: bool,
}

#[inline]
pub fn sidecar_compact_threshold(total_records: usize) -> usize {
    (total_records / 4).clamp(APPEND_COMPACT_THRESHOLD, APPEND_COMPACT_MAX_THRESHOLD)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndexHit {
    pub journal_id: u64,
    pub distance: u32,
    pub meta: Meta,
    pub atom: Atom,
    pub widened: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct SearchParams<'a> {
    pub query: &'a Atom,
    pub mask: &'a AtomMask,
    pub topic_filter: Option<u32>,
    pub subject_filter: Option<u32>,
    pub include_retired: bool,
    pub as_of: Option<u64>,
    pub kind_filter: Option<MemoryKind>,
    pub min_proof: Option<ProofLevel>,
    pub limit: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FetchStatus {
    Matched,
    Conflicted,
    NoMatch,
}

impl FetchStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Matched => "matched",
            Self::Conflicted => "conflicted",
            Self::NoMatch => "no_match",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum MatchTier {
    Weak = 0,
    Partial = 1,
    Strong = 2,
}

impl MatchTier {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Weak => "weak",
            Self::Partial => "partial",
            Self::Strong => "strong",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatchKind {
    Lexical,
    Semantic,
}

impl MatchKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Lexical => "lexical",
            Self::Semantic => "semantic",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FetchMode {
    LexicalOnly,
    HybridFallback,
    SemanticOnly,
}

#[derive(Debug, Clone, Copy)]
pub struct FetchConfig {
    pub mode: FetchMode,
    pub semantic_score_mode: SemanticScoreMode,
    pub max_results: usize,
    pub verify_constraints: bool,
    pub filter_conflicts: bool,
    pub w_situation: u32,
    pub w_action: u32,
    pub no_action_penalty: u16,
    pub topic_untagged_penalty: u16,
    pub topic_mismatch_penalty: u16,
    pub subject_untagged_penalty: u16,
    pub subject_mismatch_penalty: u16,
    pub strong_s_max: u16,
    pub strong_a_max: u16,
    pub strong_unanchored_s_max: u16,
    pub partial_a_strong: u16,
    pub partial_s_with_action_max: u16,
    pub partial_subject_s_max: u16,
    pub partial_a_veto: u16,
    pub fixed_max_subject: u16,
    pub fixed_max_topic_single: u16,
    pub fixed_max_topic_dual: u16,
    pub fixed_max_fuzzy_single: u16,
    pub fixed_max_fuzzy_dual: u16,
    pub rel_delta: u16,
    pub same_action_max_bits: u32,
    pub dist_band_width: u16,
    pub sem_no_action_penalty: u16,
    pub sem_fixed_max_subject: u16,
    pub sem_fixed_max_topic_single: u16,
    pub sem_fixed_max_topic_dual: u16,
    pub sem_fixed_max_fuzzy_single: u16,
    pub sem_fixed_max_fuzzy_dual: u16,
    pub sem_fast_lane_s_max: u16,
    pub sem_fast_lane_a_max: u16,
    pub sem_partial_s_max: u16,
    pub sem_partial_a_strong: u16,
    pub sem_partial_s_with_action_max: u16,
    pub sem_partial_subject_s_max: u16,
    pub sem_partial_a_veto: u16,
    pub sem_rel_delta: u16,
    pub sem_same_action_max_bits: u32,
    pub sem_rerank_enabled: bool,
    pub sem_shortlist_cap: usize,
    pub sem_rerank_cap: usize,
    pub sem_coarse_slack: u16,
    pub sem_rerank_max_subject: u16,
    pub sem_rerank_max_topic_single: u16,
    pub sem_rerank_max_topic_dual: u16,
    pub sem_rerank_max_fuzzy_single: u16,
    pub sem_rerank_max_fuzzy_dual: u16,
}

impl FetchConfig {
    pub const DEFAULT: Self = Self {
        mode: FetchMode::HybridFallback,
        semantic_score_mode: SemanticScoreMode::Asymmetric,
        max_results: 10,
        // Unfiltered top-10 recall experiment: disable constraint verification demotions
        // and conflict filtering/suppression on fetch returns while preserving ranking.
        verify_constraints: false,
        filter_conflicts: false,
        w_situation: 1,
        w_action: 1,
        no_action_penalty: 16,
        topic_untagged_penalty: 8,
        topic_mismatch_penalty: 15,
        subject_untagged_penalty: 12,
        subject_mismatch_penalty: 25,
        strong_s_max: 64,
        strong_a_max: 60,
        strong_unanchored_s_max: 42,
        partial_a_strong: 56,
        partial_s_with_action_max: 74,
        partial_subject_s_max: 70,
        partial_a_veto: 70,
        // Hard lexical distance & relative-delta cutoffs disabled (previous: 72/55/67/43/60/18).
        fixed_max_subject: u16::MAX,
        fixed_max_topic_single: u16::MAX,
        fixed_max_topic_dual: u16::MAX,
        fixed_max_fuzzy_single: u16::MAX,
        fixed_max_fuzzy_dual: u16::MAX,
        rel_delta: u16::MAX,
        same_action_max_bits: 12,
        dist_band_width: 6,
        sem_no_action_penalty: 36,
        // Hard semantic coarse cutoffs disabled (previous: 73/54/73/54/70).
        sem_fixed_max_subject: u16::MAX,
        sem_fixed_max_topic_single: u16::MAX,
        sem_fixed_max_topic_dual: u16::MAX,
        sem_fixed_max_fuzzy_single: u16::MAX,
        sem_fixed_max_fuzzy_dual: u16::MAX,
        sem_fast_lane_s_max: 56,
        sem_fast_lane_a_max: 56,
        sem_partial_s_max: 62,
        sem_partial_a_strong: 60,
        sem_partial_s_with_action_max: 72,
        sem_partial_subject_s_max: 70,
        sem_partial_a_veto: 64,
        // Semantic relative-delta cutoff disabled (previous: 22).
        sem_rel_delta: u16::MAX,
        sem_same_action_max_bits: 52,
        sem_rerank_enabled: true,
        sem_shortlist_cap: 256,
        sem_rerank_cap: 32,
        sem_coarse_slack: 8,
        // Hard semantic rerank cutoffs disabled (previous: 76/58/72/56/70).
        sem_rerank_max_subject: u16::MAX,
        sem_rerank_max_topic_single: u16::MAX,
        sem_rerank_max_topic_dual: u16::MAX,
        sem_rerank_max_fuzzy_single: u16::MAX,
        sem_rerank_max_fuzzy_dual: u16::MAX,
    };

    /// Build a coarse 1-bit scan config whose Stage-1 fixed cutoffs include `sem_coarse_slack`
    /// so borderline paraphrases enter the bounded shortlist for exact f32 reranking.
    pub fn with_coarse_shortlist_cutoffs(&self) -> Self {
        let mut coarse = *self;
        let relax = |base: u16| -> u16 {
            if base == u16::MAX {
                u16::MAX
            } else {
                base.saturating_add(self.sem_coarse_slack).min(86)
            }
        };
        coarse.sem_fixed_max_subject = relax(self.sem_rerank_max_subject);
        coarse.sem_fixed_max_topic_single = relax(self.sem_rerank_max_topic_single);
        coarse.sem_fixed_max_topic_dual = relax(self.sem_rerank_max_topic_dual);
        coarse.sem_fixed_max_fuzzy_single = relax(self.sem_rerank_max_fuzzy_single);
        coarse.sem_fixed_max_fuzzy_dual = relax(self.sem_rerank_max_fuzzy_dual);
        coarse
    }
}

impl Default for FetchConfig {
    fn default() -> Self {
        Self::DEFAULT
    }
}

#[derive(Debug, Clone, Copy)]
pub struct FetchParams<'a> {
    pub query: &'a Atom,
    pub has_situation: bool,
    pub has_action: bool,
    pub topic_filter: Option<u32>,
    pub subject_filter: Option<u32>,
    pub include_retired: bool,
    pub as_of: Option<u64>,
    pub kind_filter: Option<MemoryKind>,
    pub min_proof: Option<ProofLevel>,
    pub config: &'a FetchConfig,
}

#[derive(Debug, Clone)]
pub struct FetchIndexHit {
    pub journal_id: u64,
    pub atom: Atom,
    pub meta: Meta,
    pub tier: MatchTier,
    pub match_kind: MatchKind,
    pub similarity_pct: u8,
    pub eff_dist: u16,
    pub situation_bits: u16,
    pub action_bits: Option<u16>,
    pub action_norm: Option<u16>,
    pub topic_matched: bool,
    pub subject_matched: bool,
    pub widened: bool,
    pub opposite_action: bool,
    pub support: u32,
    pub paired_with_journal_id: Option<u64>,
    pub valid_from: Option<i64>,
    pub valid_until: Option<i64>,
    pub constraint_hash: u64,
    pub support_member_jids: Vec<u64>,
}

#[derive(Debug, Clone)]
pub struct FetchIndexResult {
    pub status: FetchStatus,
    pub hits: Vec<FetchIndexHit>,
    pub widened: bool,
    pub rel_cutoff: u16,
}

/// Immutable block of 48-byte atoms sorted lexicographically by `(topic, subject, journal_id)`
/// (matching leading bytes `0..8` with `journal_id` as deterministic tie-breaker).
/// Kept clean so Gear 2 6-chunk `Situation` jump tables can attach directly per block.
#[derive(Debug, Clone)]
pub struct SortedBlock {
    pub atoms: Vec<Atom>,
}

impl SortedBlock {
    fn from_unsorted(mut atoms: Vec<Atom>) -> Self {
        atoms.sort_unstable_by_key(atom_sort_key);
        Self { atoms }
    }

    #[inline]
    fn range_for_filter(&self, topic: u32, subject: Option<u32>) -> (usize, usize) {
        match subject {
            Some(subj) => {
                let lo = self
                    .atoms
                    .partition_point(|a| (a.topic(), a.subject()) < (topic, subj));
                let hi = lo
                    + self.atoms[lo..]
                        .partition_point(|a| (a.topic(), a.subject()) <= (topic, subj));
                (lo, hi)
            }
            None => {
                let lo = self.atoms.partition_point(|a| a.topic() < topic);
                let hi = lo + self.atoms[lo..].partition_point(|a| a.topic() <= topic);
                (lo, hi)
            }
        }
    }

    #[inline]
    fn slice_for_filter(&self, topic: u32, subject: Option<u32>) -> &[Atom] {
        let (lo, hi) = self.range_for_filter(topic, subject);
        &self.atoms[lo..hi]
    }
}


#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OpPosting {
    pub journal_id: u64,
    pub topic: u32,
    pub subject: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct OperationIndexStats {
    pub distinct_operations: usize,
    pub postings: usize,
    pub ram_bytes: usize,
}

#[derive(Debug, Clone)]
pub struct ScopeIndex {
    sidecar_path: Option<PathBuf>,
    hot_buffer: Vec<Atom>,
    hot_buffer_jid_sorted: bool,
    sorted_blocks: Vec<SortedBlock>,
    retired_bits: Vec<u64>,
    retired_at: HashMap<u64, u64>,
    validity: HashMap<u64, (Option<i64>, Option<i64>)>,
    constraint_hashes: HashMap<u64, u64>,
    operation_postings: HashMap<&'static str, Vec<OpPosting>>,
    bm25: Bm25Index,
    min_journal_id: Option<u64>,
    max_journal_id: Option<u64>,
    max_retired_by_pos: u64,
    indexed_through: i64,
    appended_records: usize,
    needs_compact: bool,
    sidecar_has_base: bool,
}

impl ScopeIndex {
    pub fn sidecar_path_for(db_path: &Path, scope: &str) -> PathBuf {
        let name = db_path
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("cortex");
        let scope_hash = fnv1a_64(scope.as_bytes());
        let filename = format!("{name}.{scope_hash:016x}.atoms");
        match db_path.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => parent.join(filename),
            _ => PathBuf::from(filename),
        }
    }

    pub fn sidecar_lock_path_for(db_path: &Path, scope: &str) -> PathBuf {
        let name = db_path
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("cortex");
        let scope_hash = fnv1a_64(scope.as_bytes());
        let filename = format!("{name}.{scope_hash:016x}.lock");
        match db_path.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => parent.join(filename),
            _ => PathBuf::from(filename),
        }
    }

    /// Read only the 32-byte `.atoms` header and file length to verify the file exists
    /// and carries a valid header. Returns `Some((file_len, header_hash))` when valid.
    pub fn sidecar_header_valid(path: &Path) -> Option<(u64, u64)> {
        let mut file = fs::File::open(path).ok()?;
        let file_len = file.metadata().ok()?.len();
        if file_len < SIDECAR_HEADER_LEN as u64 {
            return None;
        }
        let mut hdr = [0u8; SIDECAR_HEADER_LEN];
        file.read_exact(&mut hdr).ok()?;
        if &hdr[0..8] != SIDECAR_MAGIC || hdr[8] != ATOM_VERSION || hdr[9..12] != [0, 0, 0] {
            return None;
        }
        let indexed_through = i64::from_le_bytes(hdr[12..20].try_into().ok()?);
        if indexed_through < 0 {
            return None;
        }
        Some((file_len, fnv1a_64(&hdr)))
    }

    pub fn new(sidecar_path: Option<PathBuf>) -> Self {
        Self {
            sidecar_path,
            hot_buffer: Vec::new(),
            hot_buffer_jid_sorted: true,
            sorted_blocks: Vec::new(),
            retired_bits: Vec::new(),
            retired_at: HashMap::new(),
            validity: HashMap::new(),
            constraint_hashes: HashMap::new(),
            operation_postings: HashMap::new(),
            bm25: Bm25Index::default(),
            min_journal_id: None,
            max_journal_id: None,
            max_retired_by_pos: 0,
            indexed_through: 0,
            appended_records: 0,
            needs_compact: false,
            sidecar_has_base: false,
        }
    }

    pub fn load_or_new(sidecar_path: Option<PathBuf>) -> (Self, bool) {
        let Some(ref path) = sidecar_path else {
            return (Self::new(None), false);
        };
        let Ok(data) = fs::read(path) else {
            return (Self::new(sidecar_path), false);
        };
        match Self::decode_sidecar(&data, sidecar_path.clone()) {
            Some((index, None)) => (index, true),
            Some((index, Some(valid_end))) => {
                // Truncate detected torn trailing append back to the last checksum-valid frame;
                // if truncation fails, fall back to a full rebuild from SQLite.
                if let Ok(file) = OpenOptions::new().write(true).open(path) {
                    if file.set_len(valid_end as u64).is_ok() {
                        return (index, true);
                    }
                }
                (Self::new(sidecar_path), false)
            }
            None => (Self::new(sidecar_path), false),
        }
    }

    pub fn appended_records(&self) -> usize {
        self.appended_records
    }

    pub fn set_appended_records(&mut self, count: usize) {
        self.appended_records = count;
    }

    pub fn has_base(&self) -> bool {
        self.sidecar_has_base
    }

    pub fn needs_compaction(&self) -> bool {
        self.needs_compact || self.appended_records >= sidecar_compact_threshold(self.len())
    }

    pub fn can_append_deltas(&self, _atom_count: usize, frame_count: usize) -> bool {
        self.sidecar_path.is_some()
            && self.sidecar_has_base
            && !self.needs_compact
            && self.appended_records.saturating_add(frame_count)
                < sidecar_compact_threshold(self.len())
    }

    /// Parse checksum-valid `ADLT` frames from an already-open file starting at `from_offset`.


    pub fn sidecar_path(&self) -> Option<&Path> {
        self.sidecar_path.as_deref()
    }

    pub fn indexed_through(&self) -> i64 {
        self.indexed_through
    }

    pub fn set_indexed_through(&mut self, pos: i64) {
        self.indexed_through = pos;
    }

    pub fn len(&self) -> usize {
        let block_atoms: usize = self.sorted_blocks.iter().map(|b| b.atoms.len()).sum();
        self.hot_buffer.len() + block_atoms
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn retired_count(&self) -> usize {
        self.retired_at.len()
    }

    pub fn min_journal_id(&self) -> Option<u64> {
        self.min_journal_id
    }

    pub fn max_journal_id(&self) -> Option<u64> {
        self.max_journal_id
    }

    pub fn max_retired_by_position(&self) -> u64 {
        self.max_retired_by_pos
    }

    pub fn retired_by_position(&self, target_journal_id: u64) -> Option<u64> {
        self.retired_at.get(&target_journal_id).copied()
    }

    pub fn collect_sorted_journal_ids(&self) -> (Vec<u64>, bool) {
        let mut jids = Vec::with_capacity(self.len());
        for block in &self.sorted_blocks {
            for atom in &block.atoms {
                jids.push(atom.journal_id());
            }
        }
        for atom in &self.hot_buffer {
            jids.push(atom.journal_id());
        }
        jids.sort_unstable();
        let has_dups = jids.windows(2).any(|pair| pair[0] == pair[1]);
        (jids, has_dups)
    }

    #[inline]
    fn record_atom_jid_bounds(&mut self, jid: u64) {
        self.min_journal_id = Some(match self.min_journal_id {
            Some(min_jid) => min_jid.min(jid),
            None => jid,
        });
        self.max_journal_id = Some(match self.max_journal_id {
            Some(max_jid) => max_jid.max(jid),
            None => jid,
        });
    }

    pub fn operation_index_ram_bytes(&self) -> usize {
        let postings_bytes: usize = self
            .operation_postings
            .values()
            .map(|v| v.capacity() * std::mem::size_of::<OpPosting>())
            .sum();
        self.operation_postings.capacity()
            * (std::mem::size_of::<&'static str>() + std::mem::size_of::<Vec<OpPosting>>() + 1)
            + postings_bytes
    }

    pub fn operation_index_stats(&self) -> OperationIndexStats {
        let postings: usize = self.operation_postings.values().map(Vec::len).sum();
        OperationIndexStats {
            distinct_operations: self.operation_postings.len(),
            postings,
            ram_bytes: self.operation_index_ram_bytes(),
        }
    }

    pub fn ram_bytes(&self) -> usize {
        let block_atoms_bytes: usize = self
            .sorted_blocks
            .iter()
            .map(|b| b.atoms.capacity() * std::mem::size_of::<Atom>())
            .sum();
        std::mem::size_of::<Self>()
            + self.hot_buffer.capacity() * std::mem::size_of::<Atom>()
            + self.sorted_blocks.capacity() * std::mem::size_of::<SortedBlock>()
            + block_atoms_bytes
            + self.retired_bits.capacity() * std::mem::size_of::<u64>()
            + self.retired_at.capacity() * (std::mem::size_of::<u64>() * 2 + 1)
            + self.validity.capacity()
                * (std::mem::size_of::<u64>() + std::mem::size_of::<(Option<i64>, Option<i64>)>() + 1)
            + self.constraint_hashes.capacity() * (std::mem::size_of::<u64>() * 2 + 1)
            + self.operation_index_ram_bytes()
            + self.bm25.ram_bytes()
    }

    pub fn encoded_disk_bytes(&self) -> usize {
        let block_bytes: usize = self
            .sorted_blocks
            .iter()
            .map(|b| 4 + b.atoms.len() * ATOM_BYTES)
            .sum();
        SIDECAR_HEADER_LEN
            + self.retired_at.len() * 16
            + block_bytes
            + self.hot_buffer.len() * ATOM_BYTES
    }

    pub fn push(&mut self, atom: Atom, position: i64) {
        let jid = atom.journal_id();
        self.record_atom_jid_bounds(jid);
        if self.hot_buffer_jid_sorted {
            if let Some(last) = self.hot_buffer.last() {
                if jid < last.journal_id() {
                    self.hot_buffer_jid_sorted = false;
                }
            }
        }
        self.hot_buffer.push(atom);
        if position > self.indexed_through {
            self.indexed_through = position;
        }
        if self.hot_buffer.len() >= FLUSH_THRESHOLD {
            self.flush();
        }
    }

    pub fn set_validity(
        &mut self,
        journal_id: u64,
        valid_from: Option<i64>,
        valid_until: Option<i64>,
    ) {
        if valid_from.is_some() || valid_until.is_some() {
            self.validity.insert(journal_id, (valid_from, valid_until));
        } else {
            self.validity.remove(&journal_id);
        }
    }

    pub fn clear_validity(&mut self) {
        self.validity.clear();
    }

    #[inline]
    pub fn validity_of(&self, journal_id: u64) -> (Option<i64>, Option<i64>) {
        if self.validity.is_empty() {
            return (None, None);
        }
        self.validity.get(&journal_id).copied().unwrap_or((None, None))
    }

    pub fn set_constraint_hash(&mut self, journal_id: u64, hash: u64) {
        if hash != 0 {
            self.constraint_hashes.insert(journal_id, hash);
        } else {
            self.constraint_hashes.remove(&journal_id);
        }
    }

    pub fn clear_constraint_hashes(&mut self) {
        self.constraint_hashes.clear();
    }

    #[inline]
    pub fn constraint_hash_of(&self, journal_id: u64) -> u64 {
        if self.constraint_hashes.is_empty() {
            return 0;
        }
        self.constraint_hashes.get(&journal_id).copied().unwrap_or(0)
    }

    pub fn set_operations(
        &mut self,
        journal_id: u64,
        topic: u32,
        subject: u32,
        ops: [Option<&'static str>; 2],
    ) {
        let posting = OpPosting {
            journal_id,
            topic,
            subject,
        };
        for op in ops.into_iter().flatten() {
            let list = self.operation_postings.entry(op).or_default();
            match list.last() {
                Some(last) if last.journal_id < journal_id => list.push(posting),
                Some(last) if last.journal_id == journal_id => {}
                None => list.push(posting),
                Some(_) => {
                    if let Err(pos) = list.binary_search_by_key(&journal_id, |p| p.journal_id) {
                        list.insert(pos, posting);
                    }
                }
            }
        }
    }

    pub fn clear_operations(&mut self) {
        self.operation_postings.clear();
    }

    pub(crate) fn index_bm25_doc(&mut self, journal_id: u64, tokens: &Bm25DocTokens) {
        let retired = self.is_retired(journal_id, None);
        self.bm25.index_doc(journal_id, tokens, retired);
    }

    pub(crate) fn clear_bm25(&mut self) {
        self.bm25.clear();
    }

    pub fn operation_postings(&self, op: &str) -> &[OpPosting] {
        self.operation_postings
            .get(op)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    pub fn find_atom(&self, topic: u32, subject: u32, journal_id: u64) -> Option<Atom> {
        let key = (topic, subject, journal_id);
        for block in &self.sorted_blocks {
            if let Ok(idx) = block.atoms.binary_search_by_key(&key, atom_sort_key) {
                return Some(block.atoms[idx]);
            }
        }
        if self.hot_buffer_jid_sorted {
            if let Ok(idx) = self
                .hot_buffer
                .binary_search_by_key(&journal_id, Atom::journal_id)
            {
                return Some(self.hot_buffer[idx]);
            }
        } else if let Some(atom) = self
            .hot_buffer
            .iter()
            .rev()
            .find(|a| a.journal_id() == journal_id)
        {
            return Some(*atom);
        }
        None
    }

    pub fn retire(&mut self, target_journal_id: u64, by_position: u64) {
        let word_idx = (target_journal_id / 64) as usize;
        if word_idx < MAX_BITSET_WORDS {
            if word_idx >= self.retired_bits.len() {
                self.retired_bits.resize(word_idx + 1, 0);
            }
            let bit_idx = (target_journal_id % 64) as u32;
            self.retired_bits[word_idx] |= 1u64 << bit_idx;
        }
        match self.retired_at.entry(target_journal_id) {
            std::collections::hash_map::Entry::Vacant(slot) => {
                slot.insert(by_position);
                if by_position > self.max_retired_by_pos {
                    self.max_retired_by_pos = by_position;
                }
            }
            std::collections::hash_map::Entry::Occupied(mut slot) => {
                let existing = *slot.get();
                if by_position < existing {
                    slot.insert(by_position);
                    if existing == self.max_retired_by_pos {
                        self.max_retired_by_pos =
                            self.retired_at.values().copied().max().unwrap_or(0);
                    }
                }
            }
        }
        self.bm25.retire_doc(target_journal_id);
    }

    #[inline]
    pub fn is_retired(&self, journal_id: u64, as_of: Option<u64>) -> bool {
        match as_of {
            Some(cutoff) => self.retired_at.get(&journal_id).is_some_and(|&by| by <= cutoff),
            None => {
                let word_idx = (journal_id / 64) as usize;
                if word_idx < MAX_BITSET_WORDS {
                    let bit_idx = (journal_id % 64) as u32;
                    self.retired_bits
                        .get(word_idx)
                        .is_some_and(|&word| (word & (1u64 << bit_idx)) != 0)
                } else {
                    self.retired_at.contains_key(&journal_id)
                }
            }
        }
    }

    pub fn flush(&mut self) {
        if !self.hot_buffer.is_empty() {
            let atoms = std::mem::take(&mut self.hot_buffer);
            self.hot_buffer_jid_sorted = true;
            self.sorted_blocks.push(SortedBlock::from_unsorted(atoms));
        }
        if self.sorted_blocks.len() > COMPACT_BLOCK_LIMIT {
            self.merge_sorted_blocks();
        }
    }

    pub fn compact(&mut self) {
        self.flush();
        if self.sorted_blocks.len() > 1 {
            self.merge_sorted_blocks();
        }
    }

    pub fn clear(&mut self) {
        self.hot_buffer.clear();
        self.hot_buffer_jid_sorted = true;
        self.sorted_blocks.clear();
        self.retired_bits.clear();
        self.retired_at.clear();
        self.validity.clear();
        self.constraint_hashes.clear();
        self.operation_postings.clear();
        self.bm25.clear();
        self.min_journal_id = None;
        self.max_journal_id = None;
        self.max_retired_by_pos = 0;
        self.indexed_through = 0;
        self.appended_records = 0;
        self.needs_compact = false;
        self.sidecar_has_base = false;
        if let Some(ref path) = self.sidecar_path {
            let _ = fs::remove_file(path);
        }
    }

    pub fn search(&self, params: &SearchParams<'_>) -> Vec<IndexHit> {
        if params.limit == 0 {
            return Vec::new();
        }

        let hits = self.search_once(
            params,
            params.mask,
            params.topic_filter,
            params.subject_filter,
            false,
        );
        if !hits.is_empty() {
            return hits;
        }

        let situation_mask = AtomMask::situation_only();

        if params.topic_filter.is_some() {
            let widened_hits = self.search_once(
                params,
                params.mask,
                None,
                params.subject_filter,
                true,
            );
            if !widened_hits.is_empty() {
                return widened_hits;
            }
            if params.subject_filter.is_some() {
                return self.search_once(params, &situation_mask, None, None, true);
            }
        } else if params.subject_filter.is_some() {
            return self.search_once(params, &situation_mask, None, None, true);
        }

        Vec::new()
    }

    /// Hybrid chance-floor retrieval with fast-lane widening, origin dedup, trust-anchored
    /// relative cutoff, rule/exception pinning, and conflict detection (0 SQLite reads).
    pub fn fetch(&self, params: &FetchParams<'_>) -> FetchIndexResult {
        self.fetch_inner(params, None)
    }

    /// Lexical retrieval augmented with in-memory stemmed IDF/BM25 scoring, subject/identifier
    /// boosting, and zero-overlap SimHash gating.
    pub fn fetch_with_text(
        &self,
        params: &FetchParams<'_>,
        situation_text: &str,
        action_text: &str,
    ) -> FetchIndexResult {
        let bm25_eval = if !self.bm25.is_empty() && (params.has_situation || params.has_action) {
            Some(self.bm25.score_query(situation_text, action_text, |jid| {
                if let Some(cutoff) = params.as_of {
                    if jid > cutoff {
                        return false;
                    }
                }
                params.include_retired || !self.is_retired(jid, params.as_of)
            }))
        } else {
            None
        };
        self.fetch_inner(params, bm25_eval.as_ref())
    }

    fn fetch_inner(
        &self,
        params: &FetchParams<'_>,
        bm25_eval: Option<&Bm25QueryEval>,
    ) -> FetchIndexResult {
        let prepared = PreparedFetchQuery::new(params);
        let mut survivors: Vec<FetchIndexHit> = Vec::new();
        let has_key_filter = params.topic_filter.is_some() || params.subject_filter.is_some();

        if has_key_filter {
            // Fast Lane: exact matches on requested (topic_filter, subject_filter).
            for atom in &self.hot_buffer {
                if matches_fast_lane(atom, params.topic_filter, params.subject_filter) {
                    if let Some(hit) = self.evaluate_fetch_atom(atom, params, &prepared, bm25_eval) {
                        survivors.push(hit);
                    }
                }
            }
            match params.topic_filter {
                Some(t) => {
                    for block in &self.sorted_blocks {
                        let slice = block.slice_for_filter(t, params.subject_filter);
                        for atom in slice {
                            if let Some(hit) =
                                self.evaluate_fetch_atom(atom, params, &prepared, bm25_eval)
                            {
                                survivors.push(hit);
                            }
                        }
                    }
                }
                None => {
                    let subj = params.subject_filter.expect("subject_filter is Some");
                    for block in &self.sorted_blocks {
                        for atom in &block.atoms {
                            if atom.subject() == subj {
                                if let Some(hit) =
                                    self.evaluate_fetch_atom(atom, params, &prepared, bm25_eval)
                                {
                                    survivors.push(hit);
                                }
                            }
                        }
                    }
                }
            }

            let has_strong = survivors.iter().any(|h| {
                h.tier == MatchTier::Strong && h.meta.proof >= ProofLevel::DirectObservation
            });
            if !has_strong && (params.has_situation || params.has_action) {
                // Single-pass widening over atoms NOT already visited in the Fast Lane.
                for atom in &self.hot_buffer {
                    if !matches_fast_lane(atom, params.topic_filter, params.subject_filter) {
                        if let Some(hit) =
                            self.evaluate_fetch_atom(atom, params, &prepared, bm25_eval)
                        {
                            survivors.push(hit);
                        }
                    }
                }
                match params.topic_filter {
                    Some(t) => {
                        for block in &self.sorted_blocks {
                            let (lo, hi) = block.range_for_filter(t, params.subject_filter);
                            for atom in &block.atoms[..lo] {
                                if let Some(hit) =
                                    self.evaluate_fetch_atom(atom, params, &prepared, bm25_eval)
                                {
                                    survivors.push(hit);
                                }
                            }
                            for atom in &block.atoms[hi..] {
                                if let Some(hit) =
                                    self.evaluate_fetch_atom(atom, params, &prepared, bm25_eval)
                                {
                                    survivors.push(hit);
                                }
                            }
                        }
                    }
                    None => {
                        let subj = params.subject_filter.expect("subject_filter is Some");
                        for block in &self.sorted_blocks {
                            for atom in &block.atoms {
                                if atom.subject() != subj {
                                    if let Some(hit) = self.evaluate_fetch_atom(
                                        atom,
                                        params,
                                        &prepared,
                                        bm25_eval,
                                    ) {
                                        survivors.push(hit);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        } else {
            for atom in &self.hot_buffer {
                if let Some(hit) = self.evaluate_fetch_atom(atom, params, &prepared, bm25_eval) {
                    survivors.push(hit);
                }
            }
            for block in &self.sorted_blocks {
                for atom in &block.atoms {
                    if let Some(hit) = self.evaluate_fetch_atom(atom, params, &prepared, bm25_eval) {
                        survivors.push(hit);
                    }
                }
            }
        }

        finalize_fetch_hits(
            survivors,
            params,
            params.has_action,
            params.config.rel_delta,
            None,
        )
    }

    /// Semantic fallback retrieval over 256-bit sign-binarised bands in `SemanticIndex`
    /// using Hamming (sign-vs-sign) scoring.
    pub fn fetch_semantic(
        &self,
        params: &FetchParams<'_>,
        sem_index: &SemanticIndex,
        query_bands: &SemanticBands,
        query_flags: u8,
    ) -> FetchIndexResult {
        let query = SemanticQuery::Hamming {
            bands: *query_bands,
            flags: query_flags,
        };
        self.fetch_semantic_query(params, sem_index, &query)
    }

    /// Semantic fallback retrieval over 256-bit sign-binarised bands in `SemanticIndex`,
    /// supporting both Hamming (sign-vs-sign) and asymmetric (float-query vs. stored-sign) scoring.
    /// Semantic hits are hard-capped at `MatchTier::Partial` and never emit `MatchTier::Strong`.
    pub fn fetch_semantic_query(
        &self,
        params: &FetchParams<'_>,
        sem_index: &SemanticIndex,
        query: &SemanticQuery,
    ) -> FetchIndexResult {
        let query_flags = query.flags();
        let q_has_sit = (query_flags & SEM_HAS_SITUATION) != 0;
        let q_has_act = (query_flags & SEM_HAS_ACTION) != 0;
        if (!q_has_sit && !q_has_act)
            || (params.has_situation && !q_has_sit)
            || (params.has_action && !q_has_act)
        {
            return FetchIndexResult {
                status: FetchStatus::NoMatch,
                hits: Vec::new(),
                widened: false,
                rel_cutoff: 0,
            };
        }

        let asym_caps = match query {
            SemanticQuery::Asymmetric { .. } => Some(asymmetric_cap_tables()),
            SemanticQuery::Hamming { .. } => None,
        };

        let mut survivors: Vec<FetchIndexHit> = Vec::new();
        let has_key_filter = params.topic_filter.is_some() || params.subject_filter.is_some();

        if has_key_filter {
            let mut has_fast_lane_anchor = false;

            for atom in &self.hot_buffer {
                if matches_fast_lane(atom, params.topic_filter, params.subject_filter) {
                    if let Some((hit, is_anchor)) = self.evaluate_semantic_atom(
                        atom,
                        params,
                        sem_index,
                        query,
                        asym_caps,
                        u16::MAX,
                        true,
                    ) {
                        has_fast_lane_anchor |= is_anchor;
                        survivors.push(hit);
                    }
                }
            }
            match params.topic_filter {
                Some(t) => {
                    for block in &self.sorted_blocks {
                        let slice = block.slice_for_filter(t, params.subject_filter);
                        for atom in slice {
                            if let Some((hit, is_anchor)) = self.evaluate_semantic_atom(
                                atom,
                                params,
                                sem_index,
                                query,
                                asym_caps,
                                u16::MAX,
                                true,
                            ) {
                                has_fast_lane_anchor |= is_anchor;
                                survivors.push(hit);
                            }
                        }
                    }
                }
                None => {
                    let subj = params.subject_filter.expect("subject_filter is Some");
                    for block in &self.sorted_blocks {
                        for atom in &block.atoms {
                            if atom.subject() == subj {
                                if let Some((hit, is_anchor)) = self.evaluate_semantic_atom(
                                    atom,
                                    params,
                                    sem_index,
                                    query,
                                    asym_caps,
                                    u16::MAX,
                                    true,
                                ) {
                                    has_fast_lane_anchor |= is_anchor;
                                    survivors.push(hit);
                                }
                            }
                        }
                    }
                }
            }

            if !has_fast_lane_anchor {
                for atom in &self.hot_buffer {
                    if !matches_fast_lane(atom, params.topic_filter, params.subject_filter) {
                        if let Some((hit, _)) = self.evaluate_semantic_atom(
                            atom,
                            params,
                            sem_index,
                            query,
                            asym_caps,
                            u16::MAX,
                            true,
                        ) {
                            survivors.push(hit);
                        }
                    }
                }
                match params.topic_filter {
                    Some(t) => {
                        for block in &self.sorted_blocks {
                            let (lo, hi) = block.range_for_filter(t, params.subject_filter);
                            for atom in &block.atoms[..lo] {
                                if let Some((hit, _)) = self.evaluate_semantic_atom(
                                    atom,
                                    params,
                                    sem_index,
                                    query,
                                    asym_caps,
                                    u16::MAX,
                                    true,
                                ) {
                                    survivors.push(hit);
                                }
                            }
                            for atom in &block.atoms[hi..] {
                                if let Some((hit, _)) = self.evaluate_semantic_atom(
                                    atom,
                                    params,
                                    sem_index,
                                    query,
                                    asym_caps,
                                    u16::MAX,
                                    true,
                                ) {
                                    survivors.push(hit);
                                }
                            }
                        }
                    }
                    None => {
                        let subj = params.subject_filter.expect("subject_filter is Some");
                        for block in &self.sorted_blocks {
                            for atom in &block.atoms {
                                if atom.subject() != subj {
                                    if let Some((hit, _)) = self.evaluate_semantic_atom(
                                        atom,
                                        params,
                                        sem_index,
                                        query,
                                        asym_caps,
                                        u16::MAX,
                                        true,
                                    ) {
                                        survivors.push(hit);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        } else {
            for atom in &self.hot_buffer {
                if let Some((hit, _)) = self.evaluate_semantic_atom(
                    atom,
                    params,
                    sem_index,
                    query,
                    asym_caps,
                    u16::MAX,
                    true,
                ) {
                    survivors.push(hit);
                }
            }
            for block in &self.sorted_blocks {
                for atom in &block.atoms {
                    if let Some((hit, _)) = self.evaluate_semantic_atom(
                        atom,
                        params,
                        sem_index,
                        query,
                        asym_caps,
                        u16::MAX,
                        true,
                    ) {
                        survivors.push(hit);
                    }
                }
            }
        }

        finalize_fetch_hits(
            survivors,
            params,
            q_has_act,
            params.config.sem_rel_delta,
            Some(sem_index),
        )
    }

    /// Stage 1a: Collect a bounded coarse shortlist (`<= cfg.sem_shortlist_cap`, default 256)
    /// using fast 1-bit asymmetric/Hamming scoring with relaxed coarse cutoffs.
    /// Host-trusted and non-copied candidates are prioritized so untrusted notes or clones
    /// cannot evict original host memories from the shortlist.
    pub fn collect_semantic_shortlist(
        &self,
        params: &FetchParams<'_>,
        sem_index: &SemanticIndex,
        query: &SemanticQuery,
    ) -> Vec<FetchIndexHit> {
        let query_flags = query.flags();
        let q_has_sit = (query_flags & SEM_HAS_SITUATION) != 0;
        let q_has_act = (query_flags & SEM_HAS_ACTION) != 0;
        if (!q_has_sit && !q_has_act)
            || (params.has_situation && !q_has_sit)
            || (params.has_action && !q_has_act)
        {
            return Vec::new();
        }

        let coarse_cfg = params.config.with_coarse_shortlist_cutoffs();
        let coarse_params = FetchParams {
            config: &coarse_cfg,
            ..*params
        };
        let asym_caps = match query {
            SemanticQuery::Asymmetric { .. } => Some(asymmetric_cap_tables()),
            SemanticQuery::Hamming { .. } => None,
        };

        let mut shortlist = ShortlistHeap::new(params.config.sem_shortlist_cap.max(1));
        let has_key_filter = params.topic_filter.is_some() || params.subject_filter.is_some();

        if has_key_filter {
            let mut has_fast_lane_anchor = false;

            for atom in &self.hot_buffer {
                if matches_fast_lane(atom, coarse_params.topic_filter, coarse_params.subject_filter)
                {
                    if let Some((hit, is_anchor)) = self.evaluate_semantic_atom(
                        atom,
                        &coarse_params,
                        sem_index,
                        query,
                        asym_caps,
                        shortlist.cutoff_eff_dist,
                        false,
                    ) {
                        has_fast_lane_anchor |= is_anchor;
                        shortlist.push(hit);
                    }
                }
            }
            match coarse_params.topic_filter {
                Some(t) => {
                    for block in &self.sorted_blocks {
                        let slice = block.slice_for_filter(t, coarse_params.subject_filter);
                        for atom in slice {
                            if let Some((hit, is_anchor)) = self.evaluate_semantic_atom(
                                atom,
                                &coarse_params,
                                sem_index,
                                query,
                                asym_caps,
                                shortlist.cutoff_eff_dist,
                                false,
                            ) {
                                has_fast_lane_anchor |= is_anchor;
                                shortlist.push(hit);
                            }
                        }
                    }
                }
                None => {
                    let subj = coarse_params
                        .subject_filter
                        .expect("subject_filter is Some");
                    for block in &self.sorted_blocks {
                        for atom in &block.atoms {
                            if atom.subject() == subj {
                                if let Some((hit, is_anchor)) = self.evaluate_semantic_atom(
                                    atom,
                                    &coarse_params,
                                    sem_index,
                                    query,
                                    asym_caps,
                                    shortlist.cutoff_eff_dist,
                                    false,
                                ) {
                                    has_fast_lane_anchor |= is_anchor;
                                    shortlist.push(hit);
                                }
                            }
                        }
                    }
                }
            }

            if !has_fast_lane_anchor {
                for atom in &self.hot_buffer {
                    if !matches_fast_lane(
                        atom,
                        coarse_params.topic_filter,
                        coarse_params.subject_filter,
                    ) {
                        if let Some((hit, _)) = self.evaluate_semantic_atom(
                            atom,
                            &coarse_params,
                            sem_index,
                            query,
                            asym_caps,
                            shortlist.cutoff_eff_dist,
                            false,
                        ) {
                            shortlist.push(hit);
                        }
                    }
                }
                match coarse_params.topic_filter {
                    Some(t) => {
                        for block in &self.sorted_blocks {
                            let (lo, hi) = block.range_for_filter(t, coarse_params.subject_filter);
                            for atom in &block.atoms[..lo] {
                                if let Some((hit, _)) = self.evaluate_semantic_atom(
                                    atom,
                                    &coarse_params,
                                    sem_index,
                                    query,
                                    asym_caps,
                                    shortlist.cutoff_eff_dist,
                                    false,
                                ) {
                                    shortlist.push(hit);
                                }
                            }
                            for atom in &block.atoms[hi..] {
                                if let Some((hit, _)) = self.evaluate_semantic_atom(
                                    atom,
                                    &coarse_params,
                                    sem_index,
                                    query,
                                    asym_caps,
                                    shortlist.cutoff_eff_dist,
                                    false,
                                ) {
                                    shortlist.push(hit);
                                }
                            }
                        }
                    }
                    None => {
                        let subj = coarse_params
                            .subject_filter
                            .expect("subject_filter is Some");
                        for block in &self.sorted_blocks {
                            for atom in &block.atoms {
                                if atom.subject() != subj {
                                    if let Some((hit, _)) = self.evaluate_semantic_atom(
                                        atom,
                                        &coarse_params,
                                        sem_index,
                                        query,
                                        asym_caps,
                                        shortlist.cutoff_eff_dist,
                                        false,
                                    ) {
                                        shortlist.push(hit);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        } else {
            for atom in &self.hot_buffer {
                if let Some((hit, _)) = self.evaluate_semantic_atom(
                    atom,
                    &coarse_params,
                    sem_index,
                    query,
                    asym_caps,
                    shortlist.cutoff_eff_dist,
                    false,
                ) {
                    shortlist.push(hit);
                }
            }
            for block in &self.sorted_blocks {
                for atom in &block.atoms {
                    if let Some((hit, _)) = self.evaluate_semantic_atom(
                        atom,
                        &coarse_params,
                        sem_index,
                        query,
                        asym_caps,
                        shortlist.cutoff_eff_dist,
                        false,
                    ) {
                        shortlist.push(hit);
                    }
                }
            }
        }

        shortlist.into_sorted_vec()
    }

    /// Collect a bounded in-RAM shortlist of candidate memories carrying operations
    /// explicitly opposing the query's operation(s). Enforces `as_of`, retirement,
    /// `topic`/`subject` compatibility, `kind_filter`, and `min_proof` before any SQLite
    /// row hydration, and marks every returned candidate as `MatchTier::Weak` +
    /// `opposite_action = true` so it can never surface as a positive recommendation.
    pub fn collect_opposite_operation_candidates(
        &self,
        params: &FetchParams<'_>,
        opp_ops: &[&str],
        excluded_jids: &HashSet<u64>,
        sem_index: Option<&SemanticIndex>,
        query_sem: Option<&SemanticQuery>,
        cap: usize,
    ) -> Vec<FetchIndexHit> {
        if opp_ops.is_empty() || cap == 0 || self.operation_postings.is_empty() {
            return Vec::new();
        }
        let prepared = PreparedFetchQuery::new(params);
        let mut shortlist = ShortlistHeap::new(cap);
        let mut seen_jids: Option<HashSet<u64>> = (opp_ops.len() > 1).then(HashSet::new);

        for &op in opp_ops {
            let postings = self.operation_postings(op);
            if postings.is_empty() {
                continue;
            }
            for &posting in postings {
                let jid = posting.journal_id;
                if let Some(cutoff) = params.as_of {
                    if jid > cutoff {
                        break;
                    }
                }
                if excluded_jids.contains(&jid) {
                    continue;
                }
                if let Some(ref mut seen) = seen_jids {
                    if !seen.insert(jid) {
                        continue;
                    }
                }
                if !params.include_retired && self.is_retired(jid, params.as_of) {
                    continue;
                }
                if let Some(t) = params.topic_filter {
                    if posting.topic != 0 && posting.topic != t {
                        continue;
                    }
                }
                if let Some(s) = params.subject_filter {
                    if posting.subject != 0 && posting.subject != s {
                        continue;
                    }
                }
                let Some(atom) = self.find_atom(posting.topic, posting.subject, jid) else {
                    continue;
                };
                if let Some(hit) = self.evaluate_opposite_operation_atom(
                    &atom,
                    params,
                    &prepared,
                    sem_index,
                    query_sem,
                ) {
                    shortlist.push(hit);
                }
            }
        }

        shortlist.into_sorted_vec()
    }

    /// Collect a bounded in-RAM shortlist of tagged memories whose `action` band carries
    /// the same canonical operation as a single-clause query (`has_situation && !has_action`).
    /// Enforces `as_of`, retirement, `topic`/`subject` compatibility, `kind_filter`, and
    /// `min_proof` before any SQLite row hydration, and scores the query's action-encoded
    /// band directly against each candidate's stored `action` band.
    pub fn collect_same_operation_action_candidates(
        &self,
        params: &FetchParams<'_>,
        same_ops: &[&str],
        query_action_band: [u8; 8],
        excluded_jids: &HashSet<u64>,
        cap: usize,
    ) -> Vec<FetchIndexHit> {
        if same_ops.is_empty() || cap == 0 || self.operation_postings.is_empty() {
            return Vec::new();
        }
        let prepared = PreparedFetchQuery::new(params);
        let q_act_word = u64::from_ne_bytes(query_action_band);
        let q_act_neut = neutral_lanes_u64(q_act_word);
        let mut shortlist = ShortlistHeap::new(cap);
        let mut seen_jids: Option<HashSet<u64>> = (same_ops.len() > 1).then(HashSet::new);

        for &op in same_ops {
            let postings = self.operation_postings(op);
            if postings.is_empty() {
                continue;
            }
            for &posting in postings {
                let jid = posting.journal_id;
                if let Some(cutoff) = params.as_of {
                    if jid > cutoff {
                        break;
                    }
                }
                if excluded_jids.contains(&jid) {
                    continue;
                }
                if let Some(ref mut seen) = seen_jids {
                    if !seen.insert(jid) {
                        continue;
                    }
                }
                if !params.include_retired && self.is_retired(jid, params.as_of) {
                    continue;
                }
                if let Some(t) = params.topic_filter {
                    if posting.topic != 0 && posting.topic != t {
                        continue;
                    }
                }
                if let Some(s) = params.subject_filter {
                    if posting.subject != 0 && posting.subject != s {
                        continue;
                    }
                }
                let Some(atom) = self.find_atom(posting.topic, posting.subject, jid) else {
                    continue;
                };
                if !atom.has_action() {
                    continue;
                }
                if let Some(hit) = self.evaluate_same_operation_action_atom(
                    &atom,
                    params,
                    &prepared,
                    q_act_word,
                    q_act_neut,
                ) {
                    shortlist.push(hit);
                }
            }
        }

        shortlist.into_sorted_vec()
    }


    pub fn fetch_with_mode(
        &self,
        params: &FetchParams<'_>,
        sem_index: Option<&SemanticIndex>,
        query_sem: Option<&SemanticQuery>,
    ) -> FetchIndexResult {
        self.fetch_with_mode_lazy(params, sem_index, || query_sem.cloned())
    }

    pub fn fetch_with_mode_lazy<F>(
        &self,
        params: &FetchParams<'_>,
        sem_index: Option<&SemanticIndex>,
        embed_query: F,
    ) -> FetchIndexResult
    where
        F: FnOnce() -> Option<SemanticQuery>,
    {
        match params.config.mode {
            FetchMode::LexicalOnly => self.fetch(params),
            FetchMode::SemanticOnly => {
                let Some(sem) = sem_index else {
                    return FetchIndexResult {
                        status: FetchStatus::NoMatch,
                        hits: Vec::new(),
                        widened: false,
                        rel_cutoff: 0,
                    };
                };
                let Some(query) = embed_query() else {
                    return FetchIndexResult {
                        status: FetchStatus::NoMatch,
                        hits: Vec::new(),
                        widened: false,
                        rel_cutoff: 0,
                    };
                };
                self.fetch_semantic_query(params, sem, &query)
            }
            FetchMode::HybridFallback => {
                let lex = self.fetch(params);
                if lex.status != FetchStatus::NoMatch && has_strong_trusted_hit(&lex.hits) {
                    return lex;
                }
                if !(params.has_situation || params.has_action) {
                    return lex;
                }
                let Some(sem) = sem_index else {
                    return lex;
                };
                let Some(query) = embed_query() else {
                    return lex;
                };
                let sem_res = self.fetch_semantic_query(params, sem, &query);
                if lex.status == FetchStatus::NoMatch {
                    return sem_res;
                }
                if sem_res.status == FetchStatus::NoMatch {
                    return lex;
                }
                merge_lexical_and_semantic_results(lex, sem_res, params.config, sem)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]

    fn merge_sorted_blocks(&mut self) {
        let total: usize = self.sorted_blocks.iter().map(|b| b.atoms.len()).sum();
        let mut merged = Vec::with_capacity(total);
        for mut block in self.sorted_blocks.drain(..) {
            merged.append(&mut block.atoms);
        }
        if !merged.is_empty() {
            self.sorted_blocks.push(SortedBlock::from_unsorted(merged));
        }
    }

    fn search_once(
        &self,
        params: &SearchParams<'_>,
        mask: &AtomMask,
        topic_filter: Option<u32>,
        subject_filter: Option<u32>,
        widened: bool,
    ) -> Vec<IndexHit> {
        let mut top_k = TopK::new(params.limit);

        // Step 1: Scan append-only RAM hot buffer linearly.
        self.scan_slice(
            &self.hot_buffer,
            params,
            mask,
            topic_filter,
            subject_filter,
            widened,
            &mut top_k,
        );

        // Step 2: Query each immutable sorted block via Fast Lane (binary search) or Fuzzy scan.
        match topic_filter {
            Some(topic) => {
                for block in &self.sorted_blocks {
                    let slice = block.slice_for_filter(topic, subject_filter);
                    // Topic and subject already matched by binary search slice.
                    self.scan_slice(slice, params, mask, None, None, widened, &mut top_k);
                }
            }
            None => {
                for block in &self.sorted_blocks {
                    self.scan_slice(
                        &block.atoms,
                        params,
                        mask,
                        None,
                        subject_filter,
                        widened,
                        &mut top_k,
                    );
                }
            }
        }

        top_k.into_sorted_vec()
    }

    #[allow(clippy::too_many_arguments)]
    fn scan_slice(
        &self,
        atoms: &[Atom],
        params: &SearchParams<'_>,
        mask: &AtomMask,
        topic_filter: Option<u32>,
        subject_filter: Option<u32>,
        widened: bool,
        top_k: &mut TopK,
    ) {
        let query = params.query;
        let as_of = params.as_of;
        let include_retired = params.include_retired;
        let kind_filter = params.kind_filter;
        let min_proof = params.min_proof;

        for atom in atoms {
            if let Some(t) = topic_filter {
                if atom.topic() != t {
                    continue;
                }
            }
            if let Some(s) = subject_filter {
                if atom.subject() != s {
                    continue;
                }
            }

            let distance = masked_hamming(atom, query, mask);
            if distance > top_k.cutoff_distance {
                continue;
            }

            let journal_id = atom.journal_id();
            if let Some(cutoff) = as_of {
                if journal_id > cutoff {
                    continue;
                }
            }
            if !include_retired && self.is_retired(journal_id, as_of) {
                continue;
            }

            let meta = atom.meta();
            if let Some(required_kind) = kind_filter {
                if meta.kind != required_kind {
                    continue;
                }
            }
            if let Some(min_p) = min_proof {
                if meta.proof < min_p {
                    continue;
                }
            }

            top_k.push(IndexHit {
                journal_id,
                distance,
                meta,
                atom: *atom,
                widened,
            });
        }
    }


}

#[derive(Debug, Clone, Copy)]
struct HeapHit(IndexHit);

impl PartialEq for HeapHit {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.0.distance == other.0.distance
            && self.0.meta.proof == other.0.meta.proof
            && self.0.journal_id == other.0.journal_id
    }
}

impl Eq for HeapHit {}

impl Ord for HeapHit {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        // Max-heap places the WORST hit at the root:
        // larger distance is worse, lower proof is worse, older journal_id is worse.
        hit_order(&self.0, &other.0)
    }
}

impl PartialOrd for HeapHit {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[inline]
fn hit_order(a: &IndexHit, b: &IndexHit) -> Ordering {
    a.distance
        .cmp(&b.distance)
        .then_with(|| b.meta.proof.cmp(&a.meta.proof))
        .then_with(|| b.journal_id.cmp(&a.journal_id))
}

struct TopK {
    limit: usize,
    cutoff_distance: u32,
    heap: BinaryHeap<HeapHit>,
}

impl TopK {
    fn new(limit: usize) -> Self {
        Self {
            limit,
            cutoff_distance: u32::MAX,
            heap: BinaryHeap::with_capacity(limit.min(1024)),
        }
    }

    #[inline]
    fn push(&mut self, hit: IndexHit) {
        if self.heap.len() < self.limit {
            self.heap.push(HeapHit(hit));
            if self.heap.len() == self.limit {
                if let Some(worst) = self.heap.peek() {
                    self.cutoff_distance = worst.0.distance;
                }
            }
            return;
        }

        let mut replaced = false;
        if let Some(mut worst) = self.heap.peek_mut() {
            if hit_order(&hit, &worst.0) == Ordering::Less {
                *worst = HeapHit(hit);
                replaced = true;
            }
        }
        if replaced {
            if let Some(new_worst) = self.heap.peek() {
                self.cutoff_distance = new_worst.0.distance;
            }
        }
    }

    fn into_sorted_vec(self) -> Vec<IndexHit> {
        let mut out: Vec<IndexHit> = self.heap.into_iter().map(|h| h.0).collect();
        out.sort_unstable_by(hit_order);
        out
    }
}

#[inline]
pub(super) fn atom_sort_key(atom: &Atom) -> (u32, u32, u64) {
    (atom.topic(), atom.subject(), atom.journal_id())
}

#[inline]
pub(super) fn matches_fast_lane(atom: &Atom, topic_filter: Option<u32>, subject_filter: Option<u32>) -> bool {
    topic_filter.is_none_or(|t| atom.topic() == t)
        && subject_filter.is_none_or(|s| atom.subject() == s)
}
