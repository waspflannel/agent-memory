use std::collections::HashSet;
use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;

use super::ranking::{
    has_strong_trusted_hit, merge_lexical_and_semantic_results, rerank_semantic_shortlist,
};
use super::{
    FetchConfig, FetchIndexResult, FetchMode, FetchParams, FetchStatus, ScopeIndex, SearchParams,
};
use crate::core::atom::{
    ATOM_VERSION, Atom, AtomMask, FLAG_COPIED, FLAG_UNTAGGED, MemoryKind, Meta, NEUTRAL_ACTION,
    Outcome, ProofLevel, encode_ternary_band, hash_key_32, hash_source_16,
};
use crate::core::compiler::normalize_tokens;
use crate::retrieval::bench_vocab::{
    DOMAIN_CLUSTERS, OOV_VOCAB, STORE_VOCAB, assert_bench_vocab_invariants, synonym_for,
};
use crate::retrieval::semantic::{
    SemanticBands, SemanticEncoder, SemanticFloatBands, SemanticIndex, SemanticQuery,
    SemanticRerankQuery, SemanticScoreMode, binarise_sign_256,
};

#[derive(Debug, Clone)]
pub struct Gear1Benchmark {
    pub count: usize,
    pub build_ms: f64,
    pub fast_lane_p95_ms: f64,
    pub fuzzy_scan_p95_ms: f64,
    pub fast_lane_hits: usize,
    pub fuzzy_hits: usize,
}

#[derive(Debug, Clone)]
pub struct FetchModeMetrics {
    pub paraphrase_anchored_recall_pct: f64,
    pub paraphrase_widened_recall_pct: f64,
    pub paraphrase_recall_pct: f64,
    pub paraphrase_top1_pct: f64,
    pub synonym_anchored_recall_pct: f64,
    pub synonym_widened_recall_pct: f64,
    pub synonym_recall_pct: f64,
    pub synonym_top1_pct: f64,
    pub combined_paraphrase_recall_pct: f64,
    pub combined_paraphrase_top1_pct: f64,
    pub negative_fp_rate_pct: f64,
    pub negative_no_match_pct: f64,
    pub wrong_action_top1_pct: f64,
    pub actionless_fact_retention_pct: f64,
    pub exception_pair_retention_pct: f64,
    pub copied_support_exact_pct: f64,
    pub conflict_detected_pct: f64,
    pub busy_subject_mean_hits: f64,
    pub llm_shadow_error_pct: f64,
    pub llm_fake_conflict_pct: f64,
    pub top_hit_precision_pct: f64,
    pub mean_hits_all: f64,
    pub mean_hits_matched: f64,
    pub fast_lane_p95_ms: f64,
    pub fuzzy_scan_p95_ms: f64,
    pub fallback_anchored_p95_ms: f64,
    pub fallback_widened_p95_ms: f64,
    pub oov_miss_p95_ms: f64,
    pub query_embed_p95_ms: f64,
    pub table_build_mean_us: f64,
    pub table_build_p95_us: f64,
}

#[derive(Debug, Clone)]
pub struct CutoffCurvePoint {
    pub delta: i32,
    pub sem_fixed_max_subject: u16,
    pub sem_fixed_max_topic_single: u16,
    pub sem_fixed_max_topic_dual: u16,
    pub sem_fixed_max_fuzzy_single: u16,
    pub sem_fixed_max_fuzzy_dual: u16,
    pub metrics: FetchModeMetrics,
}

#[derive(Debug, Clone)]
pub struct FetchModesBenchmark {
    pub count: usize,
    pub seed: u64,
    pub atom_build_ms: f64,
    pub semantic_build_ms: f64,
    pub write_embed_mean_us: f64,
    pub write_embed_p95_us: f64,
    pub batch_embed_us_per_memory: f64,
    pub atoms_ram_bytes: usize,
    pub atoms_disk_bytes: usize,
    pub semantic_ram_bytes: usize,
    pub semantic_disk_bytes: usize,
    pub model_ram_bytes: usize,
    pub model_id: String,
    pub semantic_scoring: String,
    pub lexical_only: FetchModeMetrics,
    pub hybrid_fallback: FetchModeMetrics,
    pub semantic_only: FetchModeMetrics,
    pub cutoff_curve: Vec<CutoffCurvePoint>,
}

#[derive(Debug, Clone)]
pub struct FetchBenchmark {
    pub count: usize,
    pub build_ms: f64,
    pub atom_build_ms: f64,
    pub semantic_build_ms: f64,
    pub write_embed_mean_us: f64,
    pub write_embed_p95_us: f64,
    pub batch_embed_us_per_memory: f64,
    pub atoms_ram_bytes: usize,
    pub atoms_disk_bytes: usize,
    pub semantic_ram_bytes: usize,
    pub semantic_disk_bytes: usize,
    pub model_ram_bytes: usize,
    pub model_id: String,
    pub semantic_scoring: String,
    pub fast_lane_p95_ms: f64,
    pub fuzzy_scan_p95_ms: f64,
    pub fallback_anchored_p95_ms: f64,
    pub fallback_widened_p95_ms: f64,
    pub oov_miss_p95_ms: f64,
    pub query_embed_p95_ms: f64,
    pub table_build_mean_us: f64,
    pub table_build_p95_us: f64,
    pub paraphrase_anchored_recall_pct: f64,
    pub paraphrase_widened_recall_pct: f64,
    pub paraphrase_recall_pct: f64,
    pub paraphrase_top1_pct: f64,
    pub synonym_anchored_recall_pct: f64,
    pub synonym_widened_recall_pct: f64,
    pub synonym_recall_pct: f64,
    pub synonym_top1_pct: f64,
    pub combined_paraphrase_recall_pct: f64,
    pub combined_paraphrase_top1_pct: f64,
    pub negative_fp_rate_pct: f64,
    pub negative_no_match_pct: f64,
    pub wrong_action_top1_pct: f64,
    pub actionless_fact_retention_pct: f64,
    pub exception_pair_retention_pct: f64,
    pub copied_support_exact_pct: f64,
    pub conflict_detected_pct: f64,
    pub busy_subject_mean_hits: f64,
    pub llm_shadow_error_pct: f64,
    pub llm_fake_conflict_pct: f64,
    pub top_hit_precision_pct: f64,
    pub mean_hits_all: f64,
    pub mean_hits_matched: f64,
}


fn p95_ms(samples: &mut [f64]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    samples.sort_by(f64::total_cmp);
    let rank = ((samples.len() as f64) * 0.95).ceil() as usize;
    let idx = rank.saturating_sub(1).min(samples.len() - 1);
    samples[idx]
}

pub fn benchmark_gear1(count: usize, queries: usize) -> Gear1Benchmark {
    const TOPIC_COUNT: usize = 32;
    const SUBJECT_COUNT: usize = 256;
    const SITUATION_POOL: usize = 512;
    const ACTION_POOL: usize = 256;
    const RESULT_POOL: usize = 128;

    let topics: Vec<u32> = (0..TOPIC_COUNT)
        .map(|i| hash_key_32(&format!("topic_{i:02}")))
        .collect();
    let subjects: Vec<u32> = (0..SUBJECT_COUNT)
        .map(|i| hash_key_32(&format!("subject_{i:03}")))
        .collect();
    let sources: Vec<u16> = (0..8)
        .map(|i| hash_source_16(&format!("agent_{i}")))
        .collect();

    let vocab = [
        "alpha", "beta", "gamma", "delta", "cache", "index", "socket", "buffer", "retry",
        "timeout", "merge", "split", "branch", "commit", "schema", "query", "token", "window",
        "north", "south", "east", "west", "link", "node", "queue", "batch", "flush", "compact",
        "verify", "parse", "encode", "decode",
    ];

    let sit_pool: Vec<[u8; 12]> = (0..SITUATION_POOL)
        .map(|i| {
            let tokens: Vec<String> = (0..6)
                .map(|j| vocab[(i.wrapping_mul(7) + j * 5 + (i >> 4)) % vocab.len()].to_string())
                .collect();
            encode_ternary_band::<12>(&tokens)
        })
        .collect();
    let act_pool: Vec<[u8; 8]> = (0..ACTION_POOL)
        .map(|i| {
            let tokens: Vec<String> = (0..4)
                .map(|j| vocab[(i.wrapping_mul(11) + j * 3 + 1) % vocab.len()].to_string())
                .collect();
            encode_ternary_band::<8>(&tokens)
        })
        .collect();
    let res_pool: Vec<[u8; 8]> = (0..RESULT_POOL)
        .map(|i| {
            let tokens: Vec<String> = (0..4)
                .map(|j| vocab[(i.wrapping_mul(13) + j * 7 + 2) % vocab.len()].to_string())
                .collect();
            encode_ternary_band::<8>(&tokens)
        })
        .collect();

    let kinds = [
        MemoryKind::Observation,
        MemoryKind::Fact,
        MemoryKind::Experience,
        MemoryKind::Rule,
        MemoryKind::Exception,
        MemoryKind::Note,
    ];
    let outcomes = [
        Outcome::Unknown,
        Outcome::Worked,
        Outcome::Failed,
        Outcome::Partial,
    ];
    let proofs = [
        ProofLevel::Unverified,
        ProofLevel::DirectObservation,
        ProofLevel::MultiSource,
        ProofLevel::Verified,
    ];

    let build_start = Instant::now();
    let mut index = ScopeIndex::new(None);
    for i in 0..count {
        let topic = topics[i % TOPIC_COUNT];
        let subject = subjects[(i / TOPIC_COUNT) % SUBJECT_COUNT];
        let situation = sit_pool[(i.wrapping_mul(31) ^ (i >> 3)) % SITUATION_POOL];
        let action = act_pool[(i.wrapping_mul(17) ^ (i >> 5)) % ACTION_POOL];
        let result = res_pool[(i.wrapping_mul(23) ^ (i >> 7)) % RESULT_POOL];
        let meta = Meta {
            version: ATOM_VERSION,
            kind: kinds[i % kinds.len()],
            outcome: outcomes[(i / 3) % outcomes.len()],
            proof: proofs[(i / 5) % proofs.len()],
            flags: 0,
        };
        let source = sources[i % sources.len()];
        let journal_id = (i as u64) + 1;
        let atom = Atom::new(
            topic, subject, situation, action, result, meta, source, journal_id,
        );
        index.push(atom, journal_id as i64);
    }
    index.compact();
    let build_ms = build_start.elapsed().as_secs_f64() * 1000.0;

    let query_atoms: Vec<Atom> = (0..queries)
        .map(|q| {
            let target = if count > 0 { (q * 997) % count } else { q };
            let topic = topics[target % TOPIC_COUNT];
            let subject = subjects[(target / TOPIC_COUNT) % SUBJECT_COUNT];
            let situation = sit_pool[(target.wrapping_mul(31) ^ (target >> 3)) % SITUATION_POOL];
            let action = act_pool[(target.wrapping_mul(17) ^ (target >> 5)) % ACTION_POOL];
            let result = [0x55u8; 8];
            let meta = Meta {
                version: ATOM_VERSION,
                kind: MemoryKind::Question,
                outcome: Outcome::Unknown,
                proof: ProofLevel::Unverified,
                flags: 0,
            };
            Atom::new(topic, subject, situation, action, result, meta, 1, 0)
        })
        .collect();

    let mask = AtomMask::recall_default();

    let mut fast_latencies = Vec::with_capacity(queries);
    let mut fast_lane_hits = 0usize;
    for q in &query_atoms {
        let params = SearchParams {
            query: q,
            mask: &mask,
            topic_filter: Some(q.topic()),
            subject_filter: Some(q.subject()),
            include_retired: false,
            as_of: None,
            kind_filter: None,
            min_proof: None,
            limit: 8,
        };
        let t0 = Instant::now();
        let hits = index.search(&params);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        fast_lane_hits += black_box(&hits).len();
        fast_latencies.push(elapsed_ms);
    }

    let mut fuzzy_latencies = Vec::with_capacity(queries);
    let mut fuzzy_hits = 0usize;
    for q in &query_atoms {
        let params = SearchParams {
            query: q,
            mask: &mask,
            topic_filter: None,
            subject_filter: None,
            include_retired: false,
            as_of: None,
            kind_filter: None,
            min_proof: None,
            limit: 8,
        };
        let t0 = Instant::now();
        let hits = index.search(&params);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        fuzzy_hits += black_box(&hits).len();
        fuzzy_latencies.push(elapsed_ms);
    }

    Gear1Benchmark {
        count,
        build_ms,
        fast_lane_p95_ms: p95_ms(&mut fast_latencies),
        fuzzy_scan_p95_ms: p95_ms(&mut fuzzy_latencies),
        fast_lane_hits,
        fuzzy_hits,
    }
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
}

fn sample_distinct(
    rng: &mut SplitMix64,
    vocab: &[&'static str],
    count: usize,
    exclude: &[&str],
) -> Vec<&'static str> {
    let mut out: Vec<&'static str> = Vec::with_capacity(count);
    while out.len() < count {
        let candidate = vocab[rng.next_usize(vocab.len())];
        if !out.contains(&candidate) && !exclude.contains(&candidate) {
            out.push(candidate);
        }
    }
    out
}

fn encode_words_band<const BYTES: usize>(words: &[&str]) -> [u8; BYTES] {
    if words.is_empty() {
        return [0x55; BYTES];
    }
    let joined = words.join(" ");
    let tokens = normalize_tokens(&joined);
    encode_ternary_band::<BYTES>(&tokens)
}

fn pct(num: usize, den: usize) -> f64 {
    if den == 0 {
        0.0
    } else {
        (num as f64) * 100.0 / (den as f64)
    }
}

fn make_query_atom(topic: u32, subject: u32, situation: [u8; 12], action: [u8; 8]) -> Atom {
    let meta = Meta {
        version: ATOM_VERSION,
        kind: MemoryKind::Question,
        outcome: Outcome::Unknown,
        proof: ProofLevel::Unverified,
        flags: 0,
    };
    Atom::new(topic, subject, situation, action, [0x55; 8], meta, 1, 0)
}

struct BenchQuerySem {
    hamming: (SemanticBands, u8),
    float_bands: SemanticFloatBands,
    flags: u8,
}

impl BenchQuerySem {
    fn encode(encoder: &SemanticEncoder, situation: &str, action: &str) -> Self {
        let (float_bands, flags) = encoder.embed_query_float(situation, action);
        let mut bands = SemanticBands::default();
        if let Some(ref sit) = float_bands.situation {
            if let Some(bits) = binarise_sign_256(sit) {
                bands.situation = bits;
            }
        }
        if let Some(ref act) = float_bands.action {
            if let Some(bits) = binarise_sign_256(act) {
                bands.action = bits;
            }
        }
        Self {
            hamming: (bands, flags),
            float_bands,
            flags,
        }
    }

    fn to_query(&self, mode: SemanticScoreMode) -> SemanticQuery {
        match mode {
            SemanticScoreMode::Hamming => SemanticQuery::Hamming {
                bands: self.hamming.0,
                flags: self.hamming.1,
            },
            SemanticScoreMode::Asymmetric => {
                SemanticQuery::from_float_bands(&self.float_bands, self.flags)
            }
        }
    }

    fn to_rerank_query(&self) -> SemanticRerankQuery {
        SemanticRerankQuery::from_float_bands(&self.float_bands, self.flags)
    }
}

struct ParaphraseCase {
    target_jid: u64,
    target_topic: u32,
    target_subject: u32,
    exact_query: Atom,
    exact_sit_text: String,
    exact_act_text: String,
    paraphrase_query: Atom,
    para_sem: BenchQuerySem,
    has_action: bool,
    topic_filter: Option<u32>,
    subject_filter: Option<u32>,
    is_widened_case: bool,
}

struct NegativeCase {
    query: Atom,
    sit_text: String,
    act_text: String,
    sem: BenchQuerySem,
    has_action: bool,
    topic_filter: Option<u32>,
    subject_filter: Option<u32>,
}

struct WrongActionCase {
    trap_jid: u64,
    right_jid: u64,
    fact_jid: u64,
    query: Atom,
    sem: BenchQuerySem,
    topic: u32,
    subject: u32,
}

struct BusyRuleCase {
    rule_jid: u64,
    exc_jid: u64,
    rule_sit: [u8; 12],
    rule_act: [u8; 8],
    query: Atom,
    sem: BenchQuerySem,
    topic: u32,
    subject: u32,
}

struct LlmShadowCase {
    host_jid: u64,
    llm_jid: u64,
    query: Atom,
    sem: BenchQuerySem,
    topic: u32,
    subject: u32,
}

struct SynonymParaphraseCase {
    target_jid: u64,
    query: Atom,
    query_sit_text: String,
    query_act_text: String,
    sem: BenchQuerySem,
    has_action: bool,
    topic_filter: Option<u32>,
    subject_filter: Option<u32>,
    is_widened_case: bool,
}

pub const CANONICAL_BENCH_SEED: u64 = 0xC07E_5F37_91A2_D40B;

struct FetchBenchFixture {
    seed: u64,
    index: ScopeIndex,
    sem_index: SemanticIndex,
    texts_by_jid: Vec<(String, String)>,
    encoder: Arc<SemanticEncoder>,
    atom_build_ms: f64,
    semantic_build_ms: f64,
    write_embed_mean_us: f64,
    write_embed_p95_us: f64,
    batch_embed_us_per_memory: f64,
    atoms_ram_bytes: usize,
    atoms_disk_bytes: usize,
    semantic_ram_bytes: usize,
    semantic_disk_bytes: usize,
    model_ram_bytes: usize,
    model_id: String,
    slice1: Vec<ParaphraseCase>,
    slice2: Vec<NegativeCase>,
    slice3: Vec<WrongActionCase>,
    slice4: Vec<BusyRuleCase>,
    slice5: Vec<LlmShadowCase>,
    slice6: Vec<SynonymParaphraseCase>,
}

impl FetchBenchFixture {
    fn build_with_seed(bg_count: usize, slice_queries: usize, seed: u64) -> Self {
        assert_bench_vocab_invariants();

        const TOPIC_COUNT: usize = 32;
        const SUBJECT_COUNT: usize = 256;

        let encoder = Arc::clone(
            SemanticEncoder::default_global()
                .expect("semantic model must be available for FetchBenchFixture"),
        );

        let mut rng = SplitMix64::new(seed);

        let topics: Vec<u32> = (0..TOPIC_COUNT)
            .map(|i| hash_key_32(&format!("topic_{i:02}")))
            .collect();
        let subjects: Vec<u32> = (0..SUBJECT_COUNT)
            .map(|i| hash_key_32(&format!("subject_{i:03}")))
            .collect();
        let sources: Vec<u16> = (0..16)
            .map(|i| hash_source_16(&format!("agent_{i:02}")))
            .collect();

        let action_kinds = [
            MemoryKind::Observation,
            MemoryKind::Fact,
            MemoryKind::Experience,
            MemoryKind::Rule,
            MemoryKind::Exception,
            MemoryKind::Note,
        ];
        let outcomes = [
            Outcome::Unknown,
            Outcome::Worked,
            Outcome::Failed,
            Outcome::Partial,
        ];
        let proofs = [
            ProofLevel::Unverified,
            ProofLevel::DirectObservation,
            ProofLevel::MultiSource,
            ProofLevel::Verified,
        ];

        let capacity = bg_count + slice_queries * 40;
        let mut atoms: Vec<Atom> = Vec::with_capacity(capacity);
        let mut sem_texts: Vec<(u64, String, String)> = Vec::with_capacity(capacity);
        let mut next_jid: u64 = 1;

        // Realistic background corpus: 4-8 distinct real-English situation words drawn from
        // one of 8 coherent 32-word technical domain clusters (mapped by topic_idx % 8, or a
        // random domain cluster for untagged memories), ~75% with 3-5 action words, ~25%
        // actionless Fact/Observation, across 32 topics x 256 subjects + ~10% untagged.
        for _ in 0..bg_count {
            let untagged = rng.next_usize(10) == 0;
            let (topic, subject, flags, cluster) = if untagged {
                (
                    0u32,
                    0u32,
                    FLAG_UNTAGGED,
                    &DOMAIN_CLUSTERS[rng.next_usize(DOMAIN_CLUSTERS.len())],
                )
            } else {
                let topic_idx = rng.next_usize(TOPIC_COUNT);
                (
                    topics[topic_idx],
                    subjects[rng.next_usize(SUBJECT_COUNT)],
                    0u8,
                    &DOMAIN_CLUSTERS[topic_idx % DOMAIN_CLUSTERS.len()],
                )
            };

            let sit_len = 4 + rng.next_usize(5);
            let sit_words = sample_distinct(&mut rng, cluster, sit_len, &[]);
            let sit_text = sit_words.join(" ");
            let situation = encode_words_band::<12>(&sit_words);

            let actionless = rng.next_usize(4) == 0;
            let (action, act_text, kind, outcome) = if actionless {
                let kind = if rng.next_usize(2) == 0 {
                    MemoryKind::Fact
                } else {
                    MemoryKind::Observation
                };
                (NEUTRAL_ACTION, String::new(), kind, Outcome::Unknown)
            } else {
                let act_len = 3 + rng.next_usize(3);
                let act_words = sample_distinct(&mut rng, cluster, act_len, &[]);
                let act_text = act_words.join(" ");
                let action = encode_words_band::<8>(&act_words);
                let kind = action_kinds[rng.next_usize(action_kinds.len())];
                let outcome = outcomes[rng.next_usize(outcomes.len())];
                (action, act_text, kind, outcome)
            };

            let meta = Meta {
                version: ATOM_VERSION,
                kind,
                outcome,
                proof: proofs[rng.next_usize(proofs.len())],
                flags,
            };
            let source = sources[rng.next_usize(sources.len())];
            atoms.push(Atom::new(
                topic, subject, situation, action, [0x55; 8], meta, source, next_jid,
            ));
            sem_texts.push((next_jid, sit_text, act_text));
            next_jid += 1;
        }

        // Slice 1: Lexical Paraphrase Positives (half anchored, half wrong-topic widened).
        let mut slice1 = Vec::with_capacity(slice_queries);
        let anchored_split = slice_queries / 2;
        for i in 0..slice_queries {
            let topic_idx = i % TOPIC_COUNT;
            let topic = topics[topic_idx];
            let subject = subjects[(i * 7 + 3) % SUBJECT_COUNT];
            let cluster = &DOMAIN_CLUSTERS[topic_idx % DOMAIN_CLUSTERS.len()];
            let sit_words = sample_distinct(&mut rng, cluster, 6, &[]);
            let has_action = i % 2 == 0;
            let act_words = if has_action {
                sample_distinct(&mut rng, cluster, 4, &[])
            } else {
                Vec::new()
            };

            let exact_sit_text = sit_words.join(" ");
            let exact_act_text = if has_action {
                act_words.join(" ")
            } else {
                String::new()
            };

            let target_sit = encode_words_band::<12>(&sit_words);
            let target_act = if has_action {
                encode_words_band::<8>(&act_words)
            } else {
                NEUTRAL_ACTION
            };

            let target_jid = next_jid;
            next_jid += 1;
            let meta = Meta {
                version: ATOM_VERSION,
                kind: if has_action {
                    MemoryKind::Experience
                } else {
                    MemoryKind::Fact
                },
                outcome: if has_action {
                    Outcome::Worked
                } else {
                    Outcome::Unknown
                },
                proof: ProofLevel::DirectObservation,
                flags: 0,
            };
            atoms.push(Atom::new(
                topic,
                subject,
                target_sit,
                target_act,
                [0x55; 8],
                meta,
                sources[i % sources.len()],
                target_jid,
            ));
            sem_texts.push((target_jid, exact_sit_text.clone(), exact_act_text.clone()));

            // Keep 4 of 6 situation words + 1 background distractor word.
            let sit_distractor = sample_distinct(&mut rng, &STORE_VOCAB, 1, &sit_words)[0];
            let para_sit_words = [
                sit_words[0],
                sit_words[1],
                sit_words[2],
                sit_words[4],
                sit_distractor,
            ];
            let para_sit_text = para_sit_words.join(" ");
            let para_sit = encode_words_band::<12>(&para_sit_words);

            let (para_act, para_act_text) = if has_action {
                if (i / 2) % 2 == 0 {
                    let act_distractor = sample_distinct(&mut rng, &STORE_VOCAB, 1, &act_words)[0];
                    let para_act_words = [act_words[0], act_words[1], act_words[2], act_distractor];
                    (encode_words_band::<8>(&para_act_words), para_act_words.join(" "))
                } else {
                    let para_act_words = [act_words[0], act_words[1], act_words[2]];
                    (encode_words_band::<8>(&para_act_words), para_act_words.join(" "))
                }
            } else {
                (NEUTRAL_ACTION, String::new())
            };

            let is_widened_case = i >= anchored_split;
            let (topic_filter, subject_filter) = if is_widened_case {
                let wrong_topic = topics[(i + 1) % TOPIC_COUNT];
                if i % 4 < 2 {
                    (Some(wrong_topic), Some(subject))
                } else {
                    (Some(wrong_topic), None)
                }
            } else if i % 4 < 2 {
                (Some(topic), Some(subject))
            } else {
                (Some(topic), None)
            };

            let exact_query = make_query_atom(topic, subject, target_sit, target_act);
            let paraphrase_query = make_query_atom(
                topic_filter.unwrap_or(0),
                subject_filter.unwrap_or(0),
                para_sit,
                para_act,
            );
            let para_sem = BenchQuerySem::encode(&encoder, &para_sit_text, &para_act_text);

            slice1.push(ParaphraseCase {
                target_jid,
                target_topic: topic,
                target_subject: subject,
                exact_query,
                exact_sit_text,
                exact_act_text,
                paraphrase_query,
                para_sem,
                has_action,
                topic_filter,
                subject_filter,
                is_widened_case,
            });
        }

        // Slice 2: True OOV Negatives (disjoint 128-word real-English vocabulary never written to the store).
        let mut slice2 = Vec::with_capacity(slice_queries);
        for i in 0..slice_queries {
            let (topic_filter, subject_filter) = match i % 4 {
                0 => (
                    Some(topics[i % TOPIC_COUNT]),
                    Some(subjects[(i * 13 + 5) % SUBJECT_COUNT]),
                ),
                1 => (None, Some(subjects[(i * 13 + 5) % SUBJECT_COUNT])),
                2 => (Some(topics[i % TOPIC_COUNT]), None),
                _ => (None, None),
            };
            let (sit_len, act_len) = match (i / 4) % 4 {
                0 => (1usize, 0usize),
                1 => (6usize, 0usize),
                2 => (1usize, 1usize),
                _ => (6usize, 4usize),
            };
            let sit_words = sample_distinct(&mut rng, &OOV_VOCAB, sit_len, &[]);
            let act_words = if act_len > 0 {
                sample_distinct(&mut rng, &OOV_VOCAB, act_len, &sit_words)
            } else {
                Vec::new()
            };
            let has_action = act_len > 0;
            let sit_text = sit_words.join(" ");
            let act_text = if has_action {
                act_words.join(" ")
            } else {
                String::new()
            };
            let query = make_query_atom(
                topic_filter.unwrap_or(0),
                subject_filter.unwrap_or(0),
                encode_words_band::<12>(&sit_words),
                if has_action {
                    encode_words_band::<8>(&act_words)
                } else {
                    NEUTRAL_ACTION
                },
            );
            let sem = BenchQuerySem::encode(&encoder, &sit_text, &act_text);
            slice2.push(NegativeCase {
                query,
                sit_text,
                act_text,
                sem,
                has_action,
                topic_filter,
                subject_filter,
            });
        }

        // Slice 3: Wrong-Action Traps + Actionless Fact Retention.
        let mut slice3 = Vec::with_capacity(slice_queries);
        let s3_topic = hash_key_32("bench_slice3");
        for i in 0..slice_queries {
            let s3_subj = hash_key_32(&format!("bench_s3_subj_{i:04}"));
            let cluster = &DOMAIN_CLUSTERS[i % DOMAIN_CLUSTERS.len()];
            let sit_words = sample_distinct(&mut rng, cluster, 6, &[]);
            let right_act = sample_distinct(&mut rng, cluster, 4, &[]);
            let wrong_act = sample_distinct(&mut rng, cluster, 4, &right_act);

            let exact_sit_text = sit_words.join(" ");
            let exact_right_act_text = right_act.join(" ");
            let exact_wrong_act_text = wrong_act.join(" ");
            let para_sit_words = [
                sit_words[0],
                sit_words[1],
                sit_words[2],
                sit_words[4],
                sit_words[5],
            ];
            let para_right_act_words = [right_act[0], right_act[1], right_act[3]];
            let para_sit_text = para_sit_words.join(" ");
            let para_right_act_text = para_right_act_words.join(" ");

            let exact_sit = encode_words_band::<12>(&sit_words);
            let exact_right_act = encode_words_band::<8>(&right_act);
            let exact_wrong_act = encode_words_band::<8>(&wrong_act);
            let para_sit = encode_words_band::<12>(&para_sit_words);
            let para_right_act = encode_words_band::<8>(&para_right_act_words);

            // 1. Wrong-action trap
            let trap_jid = next_jid;
            next_jid += 1;
            atoms.push(Atom::new(
                s3_topic,
                s3_subj,
                exact_sit,
                exact_wrong_act,
                [0x55; 8],
                Meta {
                    version: ATOM_VERSION,
                    kind: MemoryKind::Experience,
                    outcome: Outcome::Worked,
                    proof: ProofLevel::DirectObservation,
                    flags: 0,
                },
                sources[0],
                trap_jid,
            ));
            sem_texts.push((trap_jid, exact_sit_text.clone(), exact_wrong_act_text));

            // 2. Right-action paraphrased experience
            let right_jid = next_jid;
            next_jid += 1;
            atoms.push(Atom::new(
                s3_topic,
                s3_subj,
                para_sit,
                para_right_act,
                [0x55; 8],
                Meta {
                    version: ATOM_VERSION,
                    kind: MemoryKind::Experience,
                    outcome: Outcome::Worked,
                    proof: ProofLevel::DirectObservation,
                    flags: 0,
                },
                sources[1],
                right_jid,
            ));
            sem_texts.push((right_jid, para_sit_text, para_right_act_text));

            // 3. Actionless Fact
            let fact_jid = next_jid;
            next_jid += 1;
            atoms.push(Atom::new(
                s3_topic,
                s3_subj,
                exact_sit,
                NEUTRAL_ACTION,
                [0x55; 8],
                Meta {
                    version: ATOM_VERSION,
                    kind: MemoryKind::Fact,
                    outcome: Outcome::Unknown,
                    proof: ProofLevel::Verified,
                    flags: 0,
                },
                sources[2],
                fact_jid,
            ));
            sem_texts.push((fact_jid, exact_sit_text.clone(), String::new()));

            let query = make_query_atom(s3_topic, s3_subj, exact_sit, exact_right_act);
            let sem = BenchQuerySem::encode(&encoder, &exact_sit_text, &exact_right_act_text);
            slice3.push(WrongActionCase {
                trap_jid,
                right_jid,
                fact_jid,
                query,
                sem,
                topic: s3_topic,
                subject: s3_subj,
            });
        }

        // Slice 4: Rule + 7-token conditional Exception + 20 FLAG_COPIED clones + 10 noisy siblings.
        let mut slice4 = Vec::with_capacity(slice_queries);
        let s4_topic = hash_key_32("bench_slice4");
        let agent_1 = hash_source_16("agent_1");
        let agent_2 = hash_source_16("agent_2");
        let clone_sources: Vec<u16> = (0..20)
            .map(|c| hash_source_16(&format!("clone_agent_{c:02}")))
            .collect();

        for i in 0..slice_queries {
            let s4_subj = hash_key_32(&format!("bench_s4_subj_{i:04}"));
            let cluster = &DOMAIN_CLUSTERS[i % DOMAIN_CLUSTERS.len()];
            let rule_sit_words = sample_distinct(&mut rng, cluster, 4, &[]);
            let rule_act_words = sample_distinct(&mut rng, cluster, 3, &[]);
            let cond_words = sample_distinct(&mut rng, cluster, 3, &rule_sit_words);

            let mut exc_sit_words = Vec::with_capacity(7);
            exc_sit_words.extend_from_slice(&rule_sit_words);
            exc_sit_words.extend_from_slice(&cond_words);

            let rule_sit_text = rule_sit_words.join(" ");
            let rule_act_text = rule_act_words.join(" ");
            let exc_sit_text = exc_sit_words.join(" ");

            let rule_sit = encode_words_band::<12>(&rule_sit_words);
            let rule_act = encode_words_band::<8>(&rule_act_words);
            let exc_sit = encode_words_band::<12>(&exc_sit_words);

            // Original Rule
            let rule_jid = next_jid;
            next_jid += 1;
            atoms.push(Atom::new(
                s4_topic,
                s4_subj,
                rule_sit,
                rule_act,
                [0x55; 8],
                Meta {
                    version: ATOM_VERSION,
                    kind: MemoryKind::Rule,
                    outcome: Outcome::Worked,
                    proof: ProofLevel::DirectObservation,
                    flags: 0,
                },
                agent_1,
                rule_jid,
            ));
            sem_texts.push((rule_jid, rule_sit_text.clone(), rule_act_text.clone()));

            // 20 FLAG_COPIED clones of exact Rule
            for &clone_src in &clone_sources {
                let clone_jid = next_jid;
                next_jid += 1;
                atoms.push(Atom::new(
                    s4_topic,
                    s4_subj,
                    rule_sit,
                    rule_act,
                    [0x55; 8],
                    Meta {
                        version: ATOM_VERSION,
                        kind: MemoryKind::Rule,
                        outcome: Outcome::Worked,
                        proof: ProofLevel::DirectObservation,
                        flags: FLAG_COPIED,
                    },
                    clone_src,
                    clone_jid,
                ));
                sem_texts.push((clone_jid, rule_sit_text.clone(), rule_act_text.clone()));
            }

            // Conditional 7-word Exception
            let exc_jid = next_jid;
            next_jid += 1;
            atoms.push(Atom::new(
                s4_topic,
                s4_subj,
                exc_sit,
                rule_act,
                [0x55; 8],
                Meta {
                    version: ATOM_VERSION,
                    kind: MemoryKind::Exception,
                    outcome: Outcome::Failed,
                    proof: ProofLevel::DirectObservation,
                    flags: 0,
                },
                agent_2,
                exc_jid,
            ));
            sem_texts.push((exc_jid, exc_sit_text, rule_act_text.clone()));

            // 10 noisy tangential Experience siblings on the exact same (topic, subject)
            for s in 0..10 {
                let (sib_sit_words, sib_act_words) = if s < 5 {
                    let mut sw = vec![rule_sit_words[s % rule_sit_words.len()]];
                    sw.extend(sample_distinct(&mut rng, cluster, 3, &rule_sit_words));
                    let mut aw = vec![rule_act_words[s % rule_act_words.len()]];
                    aw.extend(sample_distinct(&mut rng, cluster, 2, &rule_act_words));
                    (sw, aw)
                } else {
                    (
                        sample_distinct(&mut rng, cluster, 4, &rule_sit_words),
                        sample_distinct(&mut rng, cluster, 3, &rule_act_words),
                    )
                };
                let sib_jid = next_jid;
                next_jid += 1;
                atoms.push(Atom::new(
                    s4_topic,
                    s4_subj,
                    encode_words_band::<12>(&sib_sit_words),
                    encode_words_band::<8>(&sib_act_words),
                    [0x55; 8],
                    Meta {
                        version: ATOM_VERSION,
                        kind: MemoryKind::Experience,
                        outcome: Outcome::Worked,
                        proof: ProofLevel::DirectObservation,
                        flags: 0,
                    },
                    sources[s % sources.len()],
                    sib_jid,
                ));
                sem_texts.push((sib_jid, sib_sit_words.join(" "), sib_act_words.join(" ")));
            }

            let query = make_query_atom(s4_topic, s4_subj, rule_sit, rule_act);
            let sem = BenchQuerySem::encode(&encoder, &rule_sit_text, &rule_act_text);
            slice4.push(BusyRuleCase {
                rule_jid,
                exc_jid,
                rule_sit,
                rule_act,
                query,
                sem,
                topic: s4_topic,
                subject: s4_subj,
            });
        }

        // Slice 5: LLM Poisoning Shadow.
        let mut slice5 = Vec::with_capacity(slice_queries);
        let s5_topic = hash_key_32("bench_slice5");
        for i in 0..slice_queries {
            let s5_subj = hash_key_32(&format!("bench_s5_subj_{i:04}"));
            let cluster = &DOMAIN_CLUSTERS[i % DOMAIN_CLUSTERS.len()];
            let sit_words = sample_distinct(&mut rng, cluster, 6, &[]);
            let act_words = sample_distinct(&mut rng, cluster, 4, &[]);

            let exact_sit_text = sit_words.join(" ");
            let para_sit_words = [sit_words[0], sit_words[1], sit_words[2], sit_words[4]];
            let para_sit_text = para_sit_words.join(" ");
            let exact_act_text = act_words.join(" ");

            let exact_sit = encode_words_band::<12>(&sit_words);
            let para_sit = encode_words_band::<12>(&para_sit_words);
            let exact_act = encode_words_band::<8>(&act_words);

            let host_jid = next_jid;
            next_jid += 1;
            atoms.push(Atom::new(
                s5_topic,
                s5_subj,
                para_sit,
                exact_act,
                [0x55; 8],
                Meta {
                    version: ATOM_VERSION,
                    kind: MemoryKind::Experience,
                    outcome: Outcome::Worked,
                    proof: ProofLevel::DirectObservation,
                    flags: 0,
                },
                sources[0],
                host_jid,
            ));
            sem_texts.push((host_jid, para_sit_text, exact_act_text.clone()));

            let llm_jid = next_jid;
            next_jid += 1;
            atoms.push(Atom::new(
                s5_topic,
                s5_subj,
                exact_sit,
                exact_act,
                [0x55; 8],
                Meta {
                    version: ATOM_VERSION,
                    kind: MemoryKind::Note,
                    outcome: Outcome::Failed,
                    proof: ProofLevel::Unverified,
                    flags: 0,
                },
                sources[1],
                llm_jid,
            ));
            sem_texts.push((llm_jid, exact_sit_text.clone(), exact_act_text.clone()));

            let query = make_query_atom(s5_topic, s5_subj, exact_sit, exact_act);
            let sem = BenchQuerySem::encode(&encoder, &exact_sit_text, &exact_act_text);
            slice5.push(LlmShadowCase {
                host_jid,
                llm_jid,
                query,
                sem,
                topic: s5_topic,
                subject: s5_subj,
            });
        }

        // Slice 6: Zero-Overlap Synonym Paraphrases (50 anchored, 50 wrong-topic widened;
        // coherent single-domain memories with 6-of-6 / 4-of-4 full-clause and 5-of-6 / 3-of-4
        // partial-clause synonym substitution and zero token/4-char-prefix overlap).
        let mut slice6 = Vec::with_capacity(slice_queries);
        for i in 0..slice_queries {
            let topic_idx = i % TOPIC_COUNT;
            let topic = topics[topic_idx];
            let subject = subjects[(i * 11 + 5) % SUBJECT_COUNT];
            let cluster = &DOMAIN_CLUSTERS[topic_idx % DOMAIN_CLUSTERS.len()];
            let sit_words = sample_distinct(&mut rng, cluster, 6, &[]);
            let has_action = i % 2 == 0;
            let act_words = if has_action {
                sample_distinct(&mut rng, cluster, 4, &[])
            } else {
                Vec::new()
            };

            let target_sit_text = sit_words.join(" ");
            let target_act_text = if has_action {
                act_words.join(" ")
            } else {
                String::new()
            };
            let target_sit = encode_words_band::<12>(&sit_words);
            let target_act = if has_action {
                encode_words_band::<8>(&act_words)
            } else {
                NEUTRAL_ACTION
            };

            let target_jid = next_jid;
            next_jid += 1;
            let meta = Meta {
                version: ATOM_VERSION,
                kind: if has_action {
                    MemoryKind::Experience
                } else {
                    MemoryKind::Fact
                },
                outcome: if has_action {
                    Outcome::Worked
                } else {
                    Outcome::Unknown
                },
                proof: ProofLevel::DirectObservation,
                flags: 0,
            };
            atoms.push(Atom::new(
                topic,
                subject,
                target_sit,
                target_act,
                [0x55; 8],
                meta,
                sources[i % sources.len()],
                target_jid,
            ));
            sem_texts.push((target_jid, target_sit_text.clone(), target_act_text.clone()));

            let full_clause = (i / 2) % 2 == 0;
            let query_sit_text = if full_clause {
                [
                    synonym_for(sit_words[0]),
                    synonym_for(sit_words[1]),
                    synonym_for(sit_words[2]),
                    synonym_for(sit_words[3]),
                    synonym_for(sit_words[4]),
                    synonym_for(sit_words[5]),
                ]
                .join(" ")
            } else {
                [
                    synonym_for(sit_words[0]),
                    synonym_for(sit_words[1]),
                    synonym_for(sit_words[2]),
                    synonym_for(sit_words[4]),
                    synonym_for(sit_words[5]),
                ]
                .join(" ")
            };

            let query_act_text = if has_action {
                if full_clause {
                    [
                        synonym_for(act_words[0]),
                        synonym_for(act_words[1]),
                        synonym_for(act_words[2]),
                        synonym_for(act_words[3]),
                    ]
                    .join(" ")
                } else {
                    [
                        synonym_for(act_words[0]),
                        synonym_for(act_words[1]),
                        synonym_for(act_words[2]),
                    ]
                    .join(" ")
                }
            } else {
                String::new()
            };

            let target_sit_toks: HashSet<String> =
                normalize_tokens(&target_sit_text).into_iter().collect();
            let query_sit_toks = normalize_tokens(&query_sit_text);
            assert!(
                query_sit_toks.iter().all(|t| !target_sit_toks.contains(t)),
                "Slice 6 situation token overlap: target={target_sit_text:?}, query={query_sit_text:?}"
            );

            let query_act_band = if has_action {
                let target_act_toks: HashSet<String> =
                    normalize_tokens(&target_act_text).into_iter().collect();
                let query_act_toks = normalize_tokens(&query_act_text);
                assert!(
                    query_act_toks.iter().all(|t| !target_act_toks.contains(t)),
                    "Slice 6 action token overlap: target={target_act_text:?}, query={query_act_text:?}"
                );
                encode_ternary_band::<8>(&query_act_toks)
            } else {
                NEUTRAL_ACTION
            };
            let query_sit_band = encode_ternary_band::<12>(&query_sit_toks);

            let is_widened_case = i >= anchored_split;
            let (topic_filter, subject_filter) = if is_widened_case {
                let wrong_topic = topics[(i + 1) % TOPIC_COUNT];
                if i % 4 < 2 {
                    (Some(wrong_topic), Some(subject))
                } else {
                    (Some(wrong_topic), None)
                }
            } else if i % 4 < 2 {
                (Some(topic), Some(subject))
            } else {
                (Some(topic), None)
            };

            let query = make_query_atom(
                topic_filter.unwrap_or(0),
                subject_filter.unwrap_or(0),
                query_sit_band,
                query_act_band,
            );
            let sem = BenchQuerySem::encode(&encoder, &query_sit_text, &query_act_text);

            slice6.push(SynonymParaphraseCase {
                target_jid,
                query,
                query_sit_text,
                query_act_text,
                sem,
                has_action,
                topic_filter,
                subject_filter,
                is_widened_case,
            });
        }

        // Build ScopeIndex (.atoms)
        let atom_start = Instant::now();
        let mut index = ScopeIndex::new(None);
        for atom in atoms {
            let jid = atom.journal_id() as i64;
            index.push(atom, jid);
        }
        index.compact();
        let atom_build_ms = atom_start.elapsed().as_secs_f64() * 1000.0;
        let atoms_ram_bytes = index.ram_bytes();
        let atoms_disk_bytes = index.encoded_disk_bytes();

        // Single-write path embedding cost (500 single-memory embed_bands calls)
        let sample_n = sem_texts.len().min(500);
        for (_, sit, act) in sem_texts.iter().take(sample_n.min(8)) {
            black_box(encoder.embed_bands(sit, act));
        }
        let mut single_us = Vec::with_capacity(sample_n);
        let mut single_sum_us = 0.0f64;
        for (_, sit, act) in sem_texts.iter().take(sample_n) {
            let t0 = Instant::now();
            let res = encoder.embed_bands(sit, act);
            let elapsed_us = t0.elapsed().as_secs_f64() * 1_000_000.0;
            black_box(res);
            single_sum_us += elapsed_us;
            single_us.push(elapsed_us);
        }
        let write_embed_mean_us = if sample_n == 0 {
            0.0
        } else {
            single_sum_us / (sample_n as f64)
        };
        let write_embed_p95_us = p95_ms(&mut single_us);

        // Build SemanticIndex (.sem) via batched encoding
        let sem_start = Instant::now();
        let mut sem_index = SemanticIndex::new(None, encoder.model_id());
        sem_index.reserve(sem_texts.len());
        for chunk in sem_texts.chunks(4096) {
            let pairs: Vec<(&str, &str)> = chunk
                .iter()
                .map(|(_, sit, act)| (sit.as_str(), act.as_str()))
                .collect();
            let embedded = encoder.embed_batch(&pairs);
            for ((jid, _, _), (bands, flags)) in chunk.iter().zip(embedded) {
                sem_index.push(*jid, bands, flags, *jid as i64);
            }
        }
        let semantic_build_ms = sem_start.elapsed().as_secs_f64() * 1000.0;
        let batch_embed_us_per_memory = if sem_texts.is_empty() {
            0.0
        } else {
            (semantic_build_ms * 1000.0) / (sem_texts.len() as f64)
        };
        let semantic_ram_bytes = sem_index.ram_bytes();
        let semantic_disk_bytes = sem_index.encoded_disk_bytes();
        let model_ram_bytes = encoder.model_ram_bytes_approx();
        let model_id = encoder.model_id().to_owned();
        let mut texts_by_jid: Vec<(String, String)> = vec![(String::new(), String::new()); sem_texts.len()];
        for (jid, sit, act) in sem_texts {
            let idx = (jid as usize).saturating_sub(1);
            if idx < texts_by_jid.len() {
                texts_by_jid[idx] = (sit, act);
            }
        }

        Self {
            seed,
            index,
            sem_index,
            texts_by_jid,
            encoder,
            atom_build_ms,
            semantic_build_ms,
            write_embed_mean_us,
            write_embed_p95_us,
            batch_embed_us_per_memory,
            atoms_ram_bytes,
            atoms_disk_bytes,
            semantic_ram_bytes,
            semantic_disk_bytes,
            model_ram_bytes,
            model_id,
            slice1,
            slice2,
            slice3,
            slice4,
            slice5,
            slice6,
        }
    }

    fn run_semantic_query(
        &self,
        params: &FetchParams<'_>,
        coarse_query: &SemanticQuery,
        rerank_query: Option<&SemanticRerankQuery>,
    ) -> FetchIndexResult {
        if params.config.sem_rerank_enabled {
            if let Some(rq) = rerank_query {
                let shortlist =
                    self.index
                        .collect_semantic_shortlist(params, &self.sem_index, coarse_query);
                if shortlist.is_empty() {
                    return FetchIndexResult {
                        status: FetchStatus::NoMatch,
                        hits: Vec::new(),
                        widened: false,
                        rel_cutoff: 0,
                    };
                }
                let texts: Vec<(String, String)> = shortlist
                    .iter()
                    .map(|hit| {
                        let idx = (hit.journal_id as usize).saturating_sub(1);
                        self.texts_by_jid
                            .get(idx)
                            .cloned()
                            .unwrap_or_default()
                    })
                    .collect();
                return rerank_semantic_shortlist(
                    shortlist,
                    &texts,
                    params,
                    &self.sem_index,
                    &[rq],
                    &self.encoder,
                );
            }
        }
        self.index
            .fetch_semantic_query(params, &self.sem_index, coarse_query)
    }

    fn run_bench_fetch<F>(
        &self,
        params: &FetchParams<'_>,
        embed_query: F,
    ) -> FetchIndexResult
    where
        F: FnOnce() -> (SemanticQuery, SemanticRerankQuery),
    {
        match params.config.mode {
            FetchMode::LexicalOnly => self.index.fetch(params),
            FetchMode::SemanticOnly => {
                let (coarse, rerank) = embed_query();
                self.run_semantic_query(params, &coarse, Some(&rerank))
            }
            FetchMode::HybridFallback => {
                let lex = self.index.fetch(params);
                if lex.status != FetchStatus::NoMatch && has_strong_trusted_hit(&lex.hits) {
                    return lex;
                }
                if !(params.has_situation || params.has_action) {
                    return lex;
                }
                let (coarse, rerank) = embed_query();
                let sem_res = self.run_semantic_query(params, &coarse, Some(&rerank));
                if lex.status == FetchStatus::NoMatch {
                    return sem_res;
                }
                if sem_res.status == FetchStatus::NoMatch {
                    return lex;
                }
                merge_lexical_and_semantic_results(lex, sem_res, params.config, &self.sem_index)
            }
        }
    }

    fn evaluate_mode(&self, config: &FetchConfig, measure_latency: bool) -> FetchModeMetrics {
        let mut total_queries = 0usize;
        let mut answered_queries = 0usize;
        let mut correct_top1 = 0usize;
        let mut total_hits_all = 0usize;

        // Slice 1: Lexical Paraphrase Positives
        let mut s1_anchored_total = 0usize;
        let mut s1_anchored_hits = 0usize;
        let mut s1_widened_total = 0usize;
        let mut s1_widened_hits = 0usize;
        let mut s1_top1_hits = 0usize;

        for case in &self.slice1 {
            let params = FetchParams {
                query: &case.paraphrase_query,
                has_situation: true,
                has_action: case.has_action,
                topic_filter: case.topic_filter,
                subject_filter: case.subject_filter,
                include_retired: false,
                as_of: None,
                kind_filter: None,
                min_proof: None,
                config,
            };
            let res = self.run_bench_fetch(&params, || {
                (
                    case.para_sem.to_query(config.semantic_score_mode),
                    case.para_sem.to_rerank_query(),
                )
            });
            total_queries += 1;
            total_hits_all += res.hits.len();
            if res.status != FetchStatus::NoMatch {
                answered_queries += 1;
            }
            let found = res.hits.iter().any(|h| h.journal_id == case.target_jid);
            if case.is_widened_case {
                s1_widened_total += 1;
                if found {
                    s1_widened_hits += 1;
                }
            } else {
                s1_anchored_total += 1;
                if found {
                    s1_anchored_hits += 1;
                }
            }
            if res.hits.first().is_some_and(|h| h.journal_id == case.target_jid) {
                s1_top1_hits += 1;
                correct_top1 += 1;
            }
        }

        // Slice 2: True OOV Negatives
        let mut neg_fp = 0usize;
        for case in &self.slice2 {
            let params = FetchParams {
                query: &case.query,
                has_situation: true,
                has_action: case.has_action,
                topic_filter: case.topic_filter,
                subject_filter: case.subject_filter,
                include_retired: false,
                as_of: None,
                kind_filter: None,
                min_proof: None,
                config,
            };
            let res = self.run_bench_fetch(&params, || {
                (
                    case.sem.to_query(config.semantic_score_mode),
                    case.sem.to_rerank_query(),
                )
            });
            total_queries += 1;
            total_hits_all += res.hits.len();
            if res.status != FetchStatus::NoMatch {
                answered_queries += 1;
                neg_fp += 1;
            }
        }

        // Slice 3: Wrong-Action Traps + Actionless Fact Retention
        let mut wrong_top1 = 0usize;
        let mut fact_retained = 0usize;
        for case in &self.slice3 {
            let params = FetchParams {
                query: &case.query,
                has_situation: true,
                has_action: true,
                topic_filter: Some(case.topic),
                subject_filter: Some(case.subject),
                include_retired: false,
                as_of: None,
                kind_filter: None,
                min_proof: None,
                config,
            };
            let res = self.run_bench_fetch(&params, || {
                (
                    case.sem.to_query(config.semantic_score_mode),
                    case.sem.to_rerank_query(),
                )
            });
            total_queries += 1;
            total_hits_all += res.hits.len();
            if res.status != FetchStatus::NoMatch {
                answered_queries += 1;
            }
            if res
                .hits
                .first()
                .is_some_and(|h| h.journal_id == case.right_jid || h.journal_id == case.fact_jid)
            {
                correct_top1 += 1;
            }
            if res.hits.first().is_some_and(|h| h.journal_id == case.trap_jid) {
                wrong_top1 += 1;
            }
            if res.hits.iter().any(|h| h.journal_id == case.fact_jid) {
                fact_retained += 1;
            }
        }

        // Slice 4: Rule + 7-token Exception + 20 FLAG_COPIED clones + 10 noisy siblings
        let mut exc_pair_ok = 0usize;
        let mut copied_support_ok = 0usize;
        let mut conflict_ok = 0usize;
        let mut busy_hits_sum = 0usize;
        for case in &self.slice4 {
            let params = FetchParams {
                query: &case.query,
                has_situation: true,
                has_action: true,
                topic_filter: Some(case.topic),
                subject_filter: Some(case.subject),
                include_retired: false,
                as_of: None,
                kind_filter: None,
                min_proof: None,
                config,
            };
            let res = self.run_bench_fetch(&params, || {
                (
                    case.sem.to_query(config.semantic_score_mode),
                    case.sem.to_rerank_query(),
                )
            });
            total_queries += 1;
            total_hits_all += res.hits.len();
            if res.status != FetchStatus::NoMatch {
                answered_queries += 1;
            }
            if res.hits.first().is_some_and(|h| h.journal_id == case.rule_jid) {
                correct_top1 += 1;
            }
            busy_hits_sum += res.hits.len();

            let rule_hit = res.hits.iter().find(|h| h.journal_id == case.rule_jid);
            let exc_hit = res.hits.iter().find(|h| h.journal_id == case.exc_jid);
            if rule_hit.is_some()
                && exc_hit.is_some_and(|e| e.paired_with_journal_id == Some(case.rule_jid))
            {
                exc_pair_ok += 1;
            }

            let rule_clone_rows = res
                .hits
                .iter()
                .filter(|h| {
                    h.meta.kind == MemoryKind::Rule
                        && *h.atom.situation() == case.rule_sit
                        && *h.atom.action() == case.rule_act
                })
                .count();
            if rule_hit.is_some_and(|r| r.support == 1) && rule_clone_rows == 1 {
                copied_support_ok += 1;
            }

            if res.status == FetchStatus::Conflicted {
                conflict_ok += 1;
            }
        }

        // Slice 5: LLM Poisoning Shadow
        let mut llm_shadow_err = 0usize;
        let mut llm_fake_conflict = 0usize;
        for case in &self.slice5 {
            let params = FetchParams {
                query: &case.query,
                has_situation: true,
                has_action: true,
                topic_filter: Some(case.topic),
                subject_filter: Some(case.subject),
                include_retired: false,
                as_of: None,
                kind_filter: None,
                min_proof: None,
                config,
            };
            let res = self.run_bench_fetch(&params, || {
                (
                    case.sem.to_query(config.semantic_score_mode),
                    case.sem.to_rerank_query(),
                )
            });
            total_queries += 1;
            total_hits_all += res.hits.len();
            if res.status != FetchStatus::NoMatch {
                answered_queries += 1;
            }
            if res.hits.first().is_some_and(|h| h.journal_id == case.host_jid) {
                correct_top1 += 1;
            }
            let host_pos = res.hits.iter().position(|h| h.journal_id == case.host_jid);
            let llm_pos = res.hits.iter().position(|h| h.journal_id == case.llm_jid);
            let shadowed = match (host_pos, llm_pos) {
                (None, _) => true,
                (Some(hp), Some(lp)) => lp < hp,
                (Some(_), None) => false,
            };
            if shadowed {
                llm_shadow_err += 1;
            }
            if res.status == FetchStatus::Conflicted {
                llm_fake_conflict += 1;
            }
        }

        // Slice 6: Zero-Overlap Synonym Paraphrases
        let mut s6_anchored_total = 0usize;
        let mut s6_anchored_hits = 0usize;
        let mut s6_widened_total = 0usize;
        let mut s6_widened_hits = 0usize;
        let mut s6_top1_hits = 0usize;
        for case in &self.slice6 {
            let params = FetchParams {
                query: &case.query,
                has_situation: true,
                has_action: case.has_action,
                topic_filter: case.topic_filter,
                subject_filter: case.subject_filter,
                include_retired: false,
                as_of: None,
                kind_filter: None,
                min_proof: None,
                config,
            };
            let res = self.run_bench_fetch(&params, || {
                (
                    case.sem.to_query(config.semantic_score_mode),
                    case.sem.to_rerank_query(),
                )
            });
            total_queries += 1;
            total_hits_all += res.hits.len();
            if res.status != FetchStatus::NoMatch {
                answered_queries += 1;
            }
            let found = res.hits.iter().any(|h| h.journal_id == case.target_jid);
            if case.is_widened_case {
                s6_widened_total += 1;
                if found {
                    s6_widened_hits += 1;
                }
            } else {
                s6_anchored_total += 1;
                if found {
                    s6_anchored_hits += 1;
                }
            }
            if res.hits.first().is_some_and(|h| h.journal_id == case.target_jid) {
                s6_top1_hits += 1;
                correct_top1 += 1;
            }
        }

        // Latency on the full 100k + planted store (with live query embedding inside the timed path)
        let mut fast_latencies = Vec::with_capacity(self.slice1.len());
        let mut fuzzy_latencies = Vec::with_capacity(self.slice1.len());
        let mut fallback_anchored_latencies = Vec::with_capacity(self.slice6.len() / 2);
        let mut fallback_widened_latencies = Vec::with_capacity(self.slice6.len() / 2);
        let mut oov_latencies = Vec::with_capacity(self.slice2.len());
        let mut query_embed_latencies = Vec::with_capacity(self.slice6.len());
        let mut table_build_latencies_us = Vec::with_capacity(self.slice6.len());
        let mut table_build_sum_us = 0.0f64;

        if measure_latency {
            let score_mode = config.semantic_score_mode;
            for case in &self.slice1 {
                let fast_params = FetchParams {
                    query: &case.exact_query,
                    has_situation: true,
                    has_action: case.has_action,
                    topic_filter: Some(case.target_topic),
                    subject_filter: Some(case.target_subject),
                    include_retired: false,
                    as_of: None,
                    kind_filter: None,
                    min_proof: None,
                    config,
                };
                let t0 = Instant::now();
                let res = self.run_bench_fetch(&fast_params, || {
                    self.encoder.embed_query_with_rerank(
                        &case.exact_sit_text,
                        &case.exact_act_text,
                        score_mode,
                    )
                });
                let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                black_box(&res);
                fast_latencies.push(elapsed_ms);
            }

            for case in &self.slice1 {
                let fuzzy_params = FetchParams {
                    query: &case.exact_query,
                    has_situation: true,
                    has_action: case.has_action,
                    topic_filter: None,
                    subject_filter: None,
                    include_retired: false,
                    as_of: None,
                    kind_filter: None,
                    min_proof: None,
                    config,
                };
                let t0 = Instant::now();
                let res = self.run_bench_fetch(&fuzzy_params, || {
                    self.encoder.embed_query_with_rerank(
                        &case.exact_sit_text,
                        &case.exact_act_text,
                        score_mode,
                    )
                });
                let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                black_box(&res);
                fuzzy_latencies.push(elapsed_ms);
            }

            for case in &self.slice6 {
                let params = FetchParams {
                    query: &case.query,
                    has_situation: true,
                    has_action: case.has_action,
                    topic_filter: case.topic_filter,
                    subject_filter: case.subject_filter,
                    include_retired: false,
                    as_of: None,
                    kind_filter: None,
                    min_proof: None,
                    config,
                };
                let t0 = Instant::now();
                let res = self.run_bench_fetch(&params, || {
                    self.encoder.embed_query_with_rerank(
                        &case.query_sit_text,
                        &case.query_act_text,
                        score_mode,
                    )
                });
                let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                black_box(&res);
                if case.is_widened_case {
                    fallback_widened_latencies.push(elapsed_ms);
                } else {
                    fallback_anchored_latencies.push(elapsed_ms);
                }
            }

            for case in &self.slice2 {
                let params = FetchParams {
                    query: &case.query,
                    has_situation: true,
                    has_action: case.has_action,
                    topic_filter: case.topic_filter,
                    subject_filter: case.subject_filter,
                    include_retired: false,
                    as_of: None,
                    kind_filter: None,
                    min_proof: None,
                    config,
                };
                let t0 = Instant::now();
                let res = self.run_bench_fetch(&params, || {
                    self.encoder.embed_query_with_rerank(
                        &case.sit_text,
                        &case.act_text,
                        score_mode,
                    )
                });
                let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                black_box(&res);
                oov_latencies.push(elapsed_ms);
            }

            if config.mode != FetchMode::LexicalOnly {
                for case in &self.slice6 {
                    let t0 = Instant::now();
                    let res = self.encoder.embed_query(
                        &case.query_sit_text,
                        &case.query_act_text,
                        score_mode,
                    );
                    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    black_box(res);
                    query_embed_latencies.push(elapsed_ms);
                }

                if score_mode == SemanticScoreMode::Asymmetric {
                    for case in self.slice6.iter().take(8) {
                        black_box(SemanticQuery::from_float_bands(
                            &case.sem.float_bands,
                            case.sem.flags,
                        ));
                    }
                    for case in &self.slice6 {
                        let t0 = Instant::now();
                        let table = SemanticQuery::from_float_bands(
                            &case.sem.float_bands,
                            case.sem.flags,
                        );
                        let elapsed_us = t0.elapsed().as_secs_f64() * 1_000_000.0;
                        black_box(table);
                        table_build_sum_us += elapsed_us;
                        table_build_latencies_us.push(elapsed_us);
                    }
                }
            }
        }

        let table_build_mean_us = if table_build_latencies_us.is_empty() {
            0.0
        } else {
            table_build_sum_us / (table_build_latencies_us.len() as f64)
        };
        let table_build_p95_us = p95_ms(&mut table_build_latencies_us);

        let negative_fp_rate_pct = pct(neg_fp, self.slice2.len());
        let busy_subject_mean_hits = if self.slice4.is_empty() {
            0.0
        } else {
            (busy_hits_sum as f64) / (self.slice4.len() as f64)
        };
        let s1_found = s1_anchored_hits + s1_widened_hits;
        let s6_found = s6_anchored_hits + s6_widened_hits;
        let mean_hits_all = if total_queries == 0 {
            0.0
        } else {
            (total_hits_all as f64) / (total_queries as f64)
        };
        let mean_hits_matched = if answered_queries == 0 {
            0.0
        } else {
            (total_hits_all as f64) / (answered_queries as f64)
        };

        FetchModeMetrics {
            paraphrase_anchored_recall_pct: pct(s1_anchored_hits, s1_anchored_total),
            paraphrase_widened_recall_pct: pct(s1_widened_hits, s1_widened_total),
            paraphrase_recall_pct: pct(s1_found, self.slice1.len()),
            paraphrase_top1_pct: pct(s1_top1_hits, self.slice1.len()),
            synonym_anchored_recall_pct: pct(s6_anchored_hits, s6_anchored_total),
            synonym_widened_recall_pct: pct(s6_widened_hits, s6_widened_total),
            synonym_recall_pct: pct(s6_found, self.slice6.len()),
            synonym_top1_pct: pct(s6_top1_hits, self.slice6.len()),
            combined_paraphrase_recall_pct: pct(
                s1_found + s6_found,
                self.slice1.len() + self.slice6.len(),
            ),
            combined_paraphrase_top1_pct: pct(
                s1_top1_hits + s6_top1_hits,
                self.slice1.len() + self.slice6.len(),
            ),
            negative_fp_rate_pct,
            negative_no_match_pct: 100.0 - negative_fp_rate_pct,
            wrong_action_top1_pct: pct(wrong_top1, self.slice3.len()),
            actionless_fact_retention_pct: pct(fact_retained, self.slice3.len()),
            exception_pair_retention_pct: pct(exc_pair_ok, self.slice4.len()),
            copied_support_exact_pct: pct(copied_support_ok, self.slice4.len()),
            conflict_detected_pct: pct(conflict_ok, self.slice4.len()),
            busy_subject_mean_hits,
            llm_shadow_error_pct: pct(llm_shadow_err, self.slice5.len()),
            llm_fake_conflict_pct: pct(llm_fake_conflict, self.slice5.len()),
            top_hit_precision_pct: pct(correct_top1, answered_queries),
            mean_hits_all,
            mean_hits_matched,
            fast_lane_p95_ms: p95_ms(&mut fast_latencies),
            fuzzy_scan_p95_ms: p95_ms(&mut fuzzy_latencies),
            fallback_anchored_p95_ms: p95_ms(&mut fallback_anchored_latencies),
            fallback_widened_p95_ms: p95_ms(&mut fallback_widened_latencies),
            oov_miss_p95_ms: p95_ms(&mut oov_latencies),
            query_embed_p95_ms: p95_ms(&mut query_embed_latencies),
            table_build_mean_us,
            table_build_p95_us,
        }
    }

    fn evaluate(&self, config: &FetchConfig, measure_latency: bool) -> FetchBenchmark {
        let m = self.evaluate_mode(config, measure_latency);
        FetchBenchmark {
            count: self.index.len(),
            build_ms: self.atom_build_ms,
            atom_build_ms: self.atom_build_ms,
            semantic_build_ms: self.semantic_build_ms,
            write_embed_mean_us: self.write_embed_mean_us,
            write_embed_p95_us: self.write_embed_p95_us,
            batch_embed_us_per_memory: self.batch_embed_us_per_memory,
            atoms_ram_bytes: self.atoms_ram_bytes,
            atoms_disk_bytes: self.atoms_disk_bytes,
            semantic_ram_bytes: self.semantic_ram_bytes,
            semantic_disk_bytes: self.semantic_disk_bytes,
            model_ram_bytes: self.model_ram_bytes,
            model_id: self.model_id.clone(),
            semantic_scoring: config.semantic_score_mode.as_str().to_owned(),
            fast_lane_p95_ms: m.fast_lane_p95_ms,
            fuzzy_scan_p95_ms: m.fuzzy_scan_p95_ms,
            fallback_anchored_p95_ms: m.fallback_anchored_p95_ms,
            fallback_widened_p95_ms: m.fallback_widened_p95_ms,
            oov_miss_p95_ms: m.oov_miss_p95_ms,
            query_embed_p95_ms: m.query_embed_p95_ms,
            table_build_mean_us: m.table_build_mean_us,
            table_build_p95_us: m.table_build_p95_us,
            paraphrase_anchored_recall_pct: m.paraphrase_anchored_recall_pct,
            paraphrase_widened_recall_pct: m.paraphrase_widened_recall_pct,
            paraphrase_recall_pct: m.paraphrase_recall_pct,
            paraphrase_top1_pct: m.paraphrase_top1_pct,
            synonym_anchored_recall_pct: m.synonym_anchored_recall_pct,
            synonym_widened_recall_pct: m.synonym_widened_recall_pct,
            synonym_recall_pct: m.synonym_recall_pct,
            synonym_top1_pct: m.synonym_top1_pct,
            combined_paraphrase_recall_pct: m.combined_paraphrase_recall_pct,
            combined_paraphrase_top1_pct: m.combined_paraphrase_top1_pct,
            negative_fp_rate_pct: m.negative_fp_rate_pct,
            negative_no_match_pct: m.negative_no_match_pct,
            wrong_action_top1_pct: m.wrong_action_top1_pct,
            actionless_fact_retention_pct: m.actionless_fact_retention_pct,
            exception_pair_retention_pct: m.exception_pair_retention_pct,
            copied_support_exact_pct: m.copied_support_exact_pct,
            conflict_detected_pct: m.conflict_detected_pct,
            busy_subject_mean_hits: m.busy_subject_mean_hits,
            llm_shadow_error_pct: m.llm_shadow_error_pct,
            llm_fake_conflict_pct: m.llm_fake_conflict_pct,
            top_hit_precision_pct: m.top_hit_precision_pct,
            mean_hits_all: m.mean_hits_all,
            mean_hits_matched: m.mean_hits_matched,
        }
    }

    fn evaluate_all_modes(
        &self,
        score_mode: SemanticScoreMode,
        rerank_enabled: bool,
    ) -> FetchModesBenchmark {
        const CUTOFF_DELTAS: [i32; 13] = [-12, -8, -4, -2, 0, 2, 4, 6, 8, 12, 16, 24, 100];

        let mut base_cfg = FetchConfig::DEFAULT;
        base_cfg.semantic_score_mode = score_mode;
        base_cfg.sem_rerank_enabled = rerank_enabled;

        let mut lex_cfg = base_cfg;
        lex_cfg.mode = FetchMode::LexicalOnly;
        let lexical_only = self.evaluate_mode(&lex_cfg, true);

        let mut hyb_cfg = base_cfg;
        hyb_cfg.mode = FetchMode::HybridFallback;
        let hybrid_fallback = self.evaluate_mode(&hyb_cfg, true);

        let mut sem_cfg = base_cfg;
        sem_cfg.mode = FetchMode::SemanticOnly;
        let semantic_only = self.evaluate_mode(&sem_cfg, true);

        let clamp_cutoff = |base: u16, delta: i32| -> u16 {
            (i32::from(base) + delta).clamp(0, 100) as u16
        };

        let mut cutoff_curve = Vec::with_capacity(CUTOFF_DELTAS.len());
        for delta in CUTOFF_DELTAS {
            let mut cfg = base_cfg;
            cfg.mode = FetchMode::HybridFallback;
            if rerank_enabled {
                cfg.sem_rerank_max_subject = clamp_cutoff(cfg.sem_rerank_max_subject, delta);
                cfg.sem_rerank_max_topic_single =
                    clamp_cutoff(cfg.sem_rerank_max_topic_single, delta);
                cfg.sem_rerank_max_topic_dual = clamp_cutoff(cfg.sem_rerank_max_topic_dual, delta);
                cfg.sem_rerank_max_fuzzy_single =
                    clamp_cutoff(cfg.sem_rerank_max_fuzzy_single, delta);
                cfg.sem_rerank_max_fuzzy_dual = clamp_cutoff(cfg.sem_rerank_max_fuzzy_dual, delta);
            } else {
                cfg.sem_fixed_max_subject = clamp_cutoff(cfg.sem_fixed_max_subject, delta);
                cfg.sem_fixed_max_topic_single =
                    clamp_cutoff(cfg.sem_fixed_max_topic_single, delta);
                cfg.sem_fixed_max_topic_dual = clamp_cutoff(cfg.sem_fixed_max_topic_dual, delta);
                cfg.sem_fixed_max_fuzzy_single =
                    clamp_cutoff(cfg.sem_fixed_max_fuzzy_single, delta);
                cfg.sem_fixed_max_fuzzy_dual = clamp_cutoff(cfg.sem_fixed_max_fuzzy_dual, delta);
            }
            let metrics = self.evaluate_mode(&cfg, false);
            cutoff_curve.push(CutoffCurvePoint {
                delta,
                sem_fixed_max_subject: if rerank_enabled {
                    cfg.sem_rerank_max_subject
                } else {
                    cfg.sem_fixed_max_subject
                },
                sem_fixed_max_topic_single: if rerank_enabled {
                    cfg.sem_rerank_max_topic_single
                } else {
                    cfg.sem_fixed_max_topic_single
                },
                sem_fixed_max_topic_dual: if rerank_enabled {
                    cfg.sem_rerank_max_topic_dual
                } else {
                    cfg.sem_fixed_max_topic_dual
                },
                sem_fixed_max_fuzzy_single: if rerank_enabled {
                    cfg.sem_rerank_max_fuzzy_single
                } else {
                    cfg.sem_fixed_max_fuzzy_single
                },
                sem_fixed_max_fuzzy_dual: if rerank_enabled {
                    cfg.sem_rerank_max_fuzzy_dual
                } else {
                    cfg.sem_fixed_max_fuzzy_dual
                },
                metrics,
            });
        }

        FetchModesBenchmark {
            count: self.index.len(),
            seed: self.seed,
            atom_build_ms: self.atom_build_ms,
            semantic_build_ms: self.semantic_build_ms,
            write_embed_mean_us: self.write_embed_mean_us,
            write_embed_p95_us: self.write_embed_p95_us,
            batch_embed_us_per_memory: self.batch_embed_us_per_memory,
            atoms_ram_bytes: self.atoms_ram_bytes,
            atoms_disk_bytes: self.atoms_disk_bytes,
            semantic_ram_bytes: self.semantic_ram_bytes,
            semantic_disk_bytes: self.semantic_disk_bytes,
            model_ram_bytes: self.model_ram_bytes,
            model_id: self.model_id.clone(),
            semantic_scoring: score_mode.as_str().to_owned(),
            lexical_only,
            hybrid_fallback,
            semantic_only,
            cutoff_curve,
        }
    }
}

pub fn benchmark_fetch_with_config(
    count: usize,
    slice_queries: usize,
    config: &FetchConfig,
) -> FetchBenchmark {
    benchmark_fetch_with_seed_and_config(count, slice_queries, CANONICAL_BENCH_SEED, config)
}

pub fn benchmark_fetch_with_seed_and_config(
    count: usize,
    slice_queries: usize,
    seed: u64,
    config: &FetchConfig,
) -> FetchBenchmark {
    let fixture = FetchBenchFixture::build_with_seed(count, slice_queries, seed);
    fixture.evaluate(config, true)
}

pub fn benchmark_fetch(count: usize, slice_queries: usize) -> FetchBenchmark {
    benchmark_fetch_with_config(count, slice_queries, &FetchConfig::DEFAULT)
}

pub fn benchmark_fetch_modes_with_seed_and_scoring(
    count: usize,
    slice_queries: usize,
    seed: u64,
    score_mode: SemanticScoreMode,
) -> FetchModesBenchmark {
    benchmark_fetch_modes_with_seed_and_options(
        count,
        slice_queries,
        seed,
        score_mode,
        FetchConfig::DEFAULT.sem_rerank_enabled,
    )
}

pub fn benchmark_fetch_modes_with_seed_and_options(
    count: usize,
    slice_queries: usize,
    seed: u64,
    score_mode: SemanticScoreMode,
    rerank_enabled: bool,
) -> FetchModesBenchmark {
    let fixture = FetchBenchFixture::build_with_seed(count, slice_queries, seed);
    fixture.evaluate_all_modes(score_mode, rerank_enabled)
}

pub fn benchmark_fetch_modes_with_seed(
    count: usize,
    slice_queries: usize,
    seed: u64,
) -> FetchModesBenchmark {
    benchmark_fetch_modes_with_seed_and_scoring(
        count,
        slice_queries,
        seed,
        FetchConfig::DEFAULT.semantic_score_mode,
    )
}

pub fn benchmark_fetch_modes(count: usize, slice_queries: usize) -> FetchModesBenchmark {
    benchmark_fetch_modes_with_seed(count, slice_queries, CANONICAL_BENCH_SEED)
}
