//! Local semantic embedding encoder (`model2vec-rs`), 256-bit sign-binarised
//! bands, Hamming scoring, and per-scope `.sem` sidecar index.

use model2vec_rs::model::StaticModel;
use std::fmt;
use std::fs::{self, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Arc, OnceLock};

pub const SEM_BAND_BITS: u32 = 256;
pub const SEM_BAND_BYTES: usize = (SEM_BAND_BITS / 8) as usize;
pub const SEM_CHANCE_BITS: u32 = 128;
pub const SEM_ASYM_SCALE: u32 = 32_768;
pub const SEM_ASYM_CHANCE: u32 = SEM_ASYM_SCALE / 2;
pub const SEM_HAS_SITUATION: u8 = 0x01;
pub const SEM_HAS_ACTION: u8 = 0x02;
pub const SEM_SITUATION_NEGATED: u8 = 0x04;
pub const SEM_ACTION_NEGATED: u8 = 0x08;

const SEM_SIDECAR_MAGIC: &[u8; 8] = b"CRTXSEM1";
const SEM_SIDECAR_VERSION: u8 = 2;
const SEM_SIDECAR_FIXED_HEADER_LEN: usize = 26;
const SEM_RECORD_BYTES: usize = 73;
const SEM_DELTA_MAGIC: &[u8; 4] = b"SDLT";
const SEM_DELTA_PAYLOAD_BYTES: usize = 85;
const SEM_DELTA_RECORD_BYTES: usize = 93;
pub const SEM_APPEND_COMPACT_THRESHOLD: usize = 4096;
pub const SEM_APPEND_COMPACT_MAX_THRESHOLD: usize = 32_768;
/// Sequential embedding threshold: avoid Rayon thread-pool wakeups / cross-process oversubscription
/// on typical write batches, reserving parallel `encode_flat` for large bulk rebuilds.
const SEQUENTIAL_EMBED_BATCH_MAX: usize = 256;

#[inline]
pub fn sem_compact_threshold(total_records: usize) -> usize {
    (total_records / 4).clamp(SEM_APPEND_COMPACT_THRESHOLD, SEM_APPEND_COMPACT_MAX_THRESHOLD)
}
const MAX_DIRECT_JID_SLOTS: usize = 1 << 24;
const MIN_DIRECT_JID_SLOTS: usize = 4096;
const DIRECT_JID_SLACK_FACTOR: usize = 8;
const EMPTY_SLOT: u32 = u32::MAX;
const MODEL_HASH_SAMPLE_BYTES: usize = 64 * 1024;
const DEFAULT_MODEL_SUBDIR: &str = "potion-base-8M";

const FNV64_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV64_PRIME: u64 = 0x0000_0100_0000_01b3;

static TMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);
static DEFAULT_ENCODER: OnceLock<Result<Arc<SemanticEncoder>, String>> = OnceLock::new();

#[inline]
pub fn is_negation_word(word: &str) -> bool {
    crate::retrieval::constraints::is_strict_negation_word(word)
}

pub fn has_negation(text: &str) -> bool {
    crate::retrieval::constraints::has_strict_negation(text)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SemanticScoreMode {
    Hamming,
    Asymmetric,
}

impl SemanticScoreMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Hamming => "hamming",
            Self::Asymmetric => "asymmetric",
        }
    }

    pub fn from_str_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "hamming" => Some(Self::Hamming),
            "asymmetric" => Some(Self::Asymmetric),
            _ => None,
        }
    }
}

#[repr(C, align(8))]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SemanticBands {
    pub situation: [u64; 4],
    pub action: [u64; 4],
}

#[derive(Debug, Clone)]
pub struct SemanticFloatBands {
    pub situation: Option<[f32; 256]>,
    pub action: Option<[f32; 256]>,
}

const SEM_ASYM_FP_SHIFT: u32 = 8;
const SEM_ASYM_FP_HALF: i32 = 1 << (SEM_ASYM_FP_SHIFT - 1);

/// Per-byte-position lookup table for asymmetric float-query vs. 256-bit stored-sign scoring.
///
/// Organized as 4 words x 8 bytes x 256 byte values (16 KiB total, fitting in L1d cache).
/// Entry `lut[word_idx][byte_in_word][byte_val]` stores the scaled magnitude-weighted
/// disagreement over the 8 dimensions covered by that byte. Summing all 32 lookups for a
/// stored vector yields a total disagreement in `0..=SEM_ASYM_SCALE` where `0` is exact sign
/// agreement and `SEM_ASYM_CHANCE` is zero inner product (chance).
#[derive(Debug, Clone)]
pub struct AsymmetricBandTable {
    lut: Box<[[[u16; 256]; 8]; 4]>,
}

impl AsymmetricBandTable {
    /// Build a 32x256 lookup table from a 256-dim floating-point query vector.
    ///
    /// Returns `None` if `vec.len() != 256` or if all coordinates are `0.0`.
    pub fn from_float_256(vec: &[f32]) -> Option<Self> {
        if vec.len() != SEM_BAND_BITS as usize {
            return None;
        }
        let mut l1 = 0.0f32;
        for &x in vec {
            l1 += x.abs();
        }
        if l1 <= 0.0 || !l1.is_finite() {
            return None;
        }

        let fp_scale = ((SEM_ASYM_SCALE << SEM_ASYM_FP_SHIFT) as f32) / l1;
        let mut lut_words: Vec<[[u16; 256]; 8]> = vec![[[0u16; 256]; 8]; 4];
        let mut row_fp = [0i32; 256];

        for (word_idx, word_lut) in lut_words.iter_mut().enumerate() {
            for (byte_in_word, lut_row) in word_lut.iter_mut().enumerate() {
                let base = word_idx * 64 + byte_in_word * 8;
                let mut base_disagreement = 0i32;
                let mut deltas = [0i32; 8];

                for bit_idx in 0..8 {
                    let val = vec[base + bit_idx];
                    let weight = (val.abs() * fp_scale + 0.5) as i32;
                    if val > 0.0 {
                        base_disagreement += weight;
                        deltas[bit_idx] = -weight;
                    } else {
                        deltas[bit_idx] = weight;
                    }
                }

                row_fp[0] = base_disagreement;
                for (bit_idx, &delta) in deltas.iter().enumerate() {
                    let stride = 1usize << bit_idx;
                    let (src, dst) = row_fp.split_at_mut(stride);
                    for (out, &prev) in dst[..stride].iter_mut().zip(src.iter()) {
                        *out = prev + delta;
                    }
                }

                for (slot, &val) in lut_row.iter_mut().zip(row_fp.iter()) {
                    *slot = ((val.max(0) + SEM_ASYM_FP_HALF) >> SEM_ASYM_FP_SHIFT) as u16;
                }
            }
        }

        let lut: Box<[[[u16; 256]; 8]; 4]> = lut_words
            .into_boxed_slice()
            .try_into()
            .expect("lut_words has exact length 4");
        Some(Self { lut })
    }

    /// Sum the 32 per-byte query disagreement contributions for a stored 256-bit sign band.
    #[inline]
    pub fn weighted_disagreement(&self, band: &[u64; 4]) -> u32 {
        let w0 = sum_word_disagreement(&self.lut[0], band[0]);
        let w1 = sum_word_disagreement(&self.lut[1], band[1]);
        let w2 = sum_word_disagreement(&self.lut[2], band[2]);
        let w3 = sum_word_disagreement(&self.lut[3], band[3]);
        (w0 + w1) + (w2 + w3)
    }
}

#[inline]
fn sum_word_disagreement(word_lut: &[[u16; 256]; 8], word: u64) -> u32 {
    let b = word.to_le_bytes();
    let p0 =
        u32::from(word_lut[0][usize::from(b[0])]) + u32::from(word_lut[1][usize::from(b[1])]);
    let p1 =
        u32::from(word_lut[2][usize::from(b[2])]) + u32::from(word_lut[3][usize::from(b[3])]);
    let p2 =
        u32::from(word_lut[4][usize::from(b[4])]) + u32::from(word_lut[5][usize::from(b[5])]);
    let p3 =
        u32::from(word_lut[6][usize::from(b[6])]) + u32::from(word_lut[7][usize::from(b[7])]);
    (p0 + p1) + (p2 + p3)
}

#[derive(Debug, Clone)]
pub enum SemanticQuery {
    Hamming {
        bands: SemanticBands,
        flags: u8,
    },
    Asymmetric {
        situation: Option<AsymmetricBandTable>,
        action: Option<AsymmetricBandTable>,
        flags: u8,
    },
}

impl SemanticQuery {
    #[inline]
    pub fn flags(&self) -> u8 {
        match self {
            Self::Hamming { flags, .. } | Self::Asymmetric { flags, .. } => *flags,
        }
    }

    pub fn from_float_bands(bands: &SemanticFloatBands, flags: u8) -> Self {
        let situation = bands
            .situation
            .as_ref()
            .and_then(|v| AsymmetricBandTable::from_float_256(v));
        let action = bands
            .action
            .as_ref()
            .and_then(|v| AsymmetricBandTable::from_float_256(v));
        let mut effective_flags = flags;
        if situation.is_none() {
            effective_flags &= !(SEM_HAS_SITUATION | SEM_SITUATION_NEGATED);
        }
        if action.is_none() {
            effective_flags &= !(SEM_HAS_ACTION | SEM_ACTION_NEGATED);
        }
        Self::Asymmetric {
            situation,
            action,
            flags: effective_flags,
        }
    }
}

/// Unit-normalized 256-dim floating-point query vectors for exact cosine shortlist reranking.
#[derive(Debug, Clone)]
pub struct SemanticRerankQuery {
    pub situation: Option<[f32; 256]>,
    pub action: Option<[f32; 256]>,
    pub flags: u8,
}

impl SemanticRerankQuery {
    pub fn from_float_bands(bands: &SemanticFloatBands, flags: u8) -> Self {
        let situation = bands
            .situation
            .as_ref()
            .and_then(|v| normalize_float_256(v));
        let action = bands.action.as_ref().and_then(|v| normalize_float_256(v));
        let mut effective_flags = flags;
        if situation.is_none() {
            effective_flags &= !(SEM_HAS_SITUATION | SEM_SITUATION_NEGATED);
        }
        if action.is_none() {
            effective_flags &= !(SEM_HAS_ACTION | SEM_ACTION_NEGATED);
        }
        Self {
            situation,
            action,
            flags: effective_flags,
        }
    }
}

/// L2-normalize a 256-dim embedding vector. Returns `None` if zero or non-finite.
#[inline]
pub fn normalize_float_256(vec: &[f32]) -> Option<[f32; 256]> {
    if vec.len() != SEM_BAND_BITS as usize {
        return None;
    }
    let mut norm_sq = 0.0f32;
    for &x in vec {
        norm_sq += x * x;
    }
    if norm_sq <= 0.0 || !norm_sq.is_finite() {
        return None;
    }
    let inv_norm = norm_sq.sqrt().recip();
    let mut out = [0.0f32; 256];
    for (dst, &src) in out.iter_mut().zip(vec.iter()) {
        *dst = src * inv_norm;
    }
    Some(out)
}

/// Exact cosine similarity between two unit-normalized 256-dim float vectors.
#[inline]
pub fn cosine_unit_256(a: &[f32; 256], b: &[f32; 256]) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    for i in (0..256).step_by(4) {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    ((s0 + s1) + (s2 + s3)).clamp(-1.0, 1.0)
}

/// Map cosine similarity in `[-1.0, 1.0]` onto the `0..=100` angular distance scale
/// matching `norm_semantic_bits` and `norm_asymmetric_disagreement`.
#[inline]
pub fn norm_cosine_similarity(cos: f32) -> u16 {
    if cos <= 0.0 {
        return 100;
    }
    let angular = (2.0 / std::f32::consts::PI) * cos.clamp(0.0, 1.0).acos();
    ((angular * 100.0 + 0.5) as u16).min(100)
}

/// Map cosine similarity in `[-1.0, 1.0]` onto an equivalent `0..=256` angular bit distance
/// for diagnostics (`PartBreakdown`).
#[inline]
pub fn cosine_equiv_bits(cos: f32) -> u16 {
    let bits = (256.0 / std::f32::consts::PI) * cos.clamp(-1.0, 1.0).acos();
    (bits + 0.5) as u16
}

/// Convert asymmetric weighted disagreement (`0..=SEM_ASYM_SCALE`, chance = `SEM_ASYM_CHANCE`)
/// into the `0..=100` angular distance scale matching `norm_semantic_bits`.
#[inline]
pub fn norm_asymmetric_disagreement(disagreement: u32) -> u16 {
    if disagreement >= SEM_ASYM_CHANCE {
        return 100;
    }
    let cos_est = (1.0 - (disagreement as f32) / (SEM_ASYM_CHANCE as f32)).clamp(0.0, 1.0);
    let angular = (2.0 / std::f32::consts::PI) * cos_est.acos();
    ((angular * 100.0 + 0.5) as u16).min(100)
}

/// Convert asymmetric weighted disagreement into an equivalent 0..=256 angular bit distance
/// for diagnostics (`PartBreakdown`).
#[inline]
pub fn asymmetric_equiv_bits(disagreement: u32) -> u16 {
    let cos_est = (1.0 - (disagreement as f32) / (SEM_ASYM_CHANCE as f32)).clamp(-1.0, 1.0);
    let bits = (256.0 / std::f32::consts::PI) * cos_est.acos();
    (bits + 0.5) as u16
}

/// Safe upper bound on single-band `weighted_disagreement` for `norm_asymmetric_disagreement <= max_norm`.
#[inline]
pub fn asymmetric_single_disagreement_cap(max_norm: u16) -> u32 {
    if max_norm >= 100 {
        return SEM_ASYM_SCALE;
    }
    let t = ((max_norm as f32) + 0.6) / 100.0;
    if t >= 1.0 {
        return SEM_ASYM_CHANCE;
    }
    let max_d = 1.0 - (t * std::f32::consts::FRAC_PI_2).cos();
    ((max_d * (SEM_ASYM_CHANCE as f32)).ceil() as u32).min(SEM_ASYM_CHANCE)
}

/// Safe upper bound on `s_dis.min(CHANCE) + a_dis.min(CHANCE)` for equal-weight dual bands
/// with `weighted_avg(s_norm, a_norm, w, w) <= max_norm`, using concavity of `(2/pi) * arccos(1 - d)`.
#[inline]
pub fn asymmetric_dual_sum_disagreement_cap(max_norm: u16) -> u32 {
    if max_norm >= 100 {
        return SEM_ASYM_SCALE;
    }
    let t = ((max_norm as f32) + 1.1) / 100.0;
    if t >= 1.0 {
        return SEM_ASYM_SCALE;
    }
    let max_sum_d = if 2.0 * t <= 1.0 {
        1.0 - (t * std::f32::consts::PI).cos()
    } else {
        2.0 - ((t - 0.5) * std::f32::consts::PI).cos()
    };
    ((max_sum_d * (SEM_ASYM_CHANCE as f32)).ceil() as u32).min(SEM_ASYM_SCALE)
}

/// Sign-binarise a 256-dim embedding vector into 4 little-endian `u64` words.
///
/// Returns `None` if `vec.len() != 256` or if all coordinates are `0.0`
/// (which `model2vec-rs` returns for empty or all-`[UNK]` inputs).
pub fn binarise_sign_256(vec: &[f32]) -> Option<[u64; 4]> {
    if vec.len() != SEM_BAND_BITS as usize || !vec.iter().any(|&x| x != 0.0) {
        return None;
    }
    let mut out = [0u64; 4];
    for (word_idx, word) in out.iter_mut().enumerate() {
        let base = word_idx * 64;
        let mut bits = 0u64;
        for bit_idx in 0..64 {
            if vec[base + bit_idx] > 0.0 {
                bits |= 1u64 << bit_idx;
            }
        }
        *word = bits;
    }
    Some(out)
}

#[inline]
pub fn hamming_256(a: &[u64; 4], b: &[u64; 4]) -> u32 {
    (a[0] ^ b[0]).count_ones()
        + (a[1] ^ b[1]).count_ones()
        + (a[2] ^ b[2]).count_ones()
        + (a[3] ^ b[3]).count_ones()
}

#[inline]
pub fn norm_semantic_bits(bits: u32) -> u16 {
    ((bits.min(SEM_CHANCE_BITS) * 100 + (SEM_CHANCE_BITS / 2)) / SEM_CHANCE_BITS) as u16
}

pub struct SemanticEncoder {
    model: StaticModel,
    model_id: String,
    model_dir: PathBuf,
    model_ram_bytes: usize,
}

impl fmt::Debug for SemanticEncoder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SemanticEncoder")
            .field("model_id", &self.model_id)
            .field("model_dir", &self.model_dir)
            .field("dim", &self.model.dim())
            .field("model_ram_bytes", &self.model_ram_bytes)
            .finish()
    }
}

impl SemanticEncoder {
    pub fn default_global() -> Result<&'static Arc<SemanticEncoder>, String> {
        let state = DEFAULT_ENCODER.get_or_init(|| {
            let dir = Self::resolve_default_model_dir()?;
            let encoder = Self::load_from_dir(&dir)?;
            Ok(Arc::new(encoder))
        });
        match state {
            Ok(encoder) => Ok(encoder),
            Err(err) => Err(err.clone()),
        }
    }

    pub fn resolve_default_model_dir() -> Result<PathBuf, String> {
        if let Ok(raw) = std::env::var("CORTEX_MODEL_DIR") {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                let dir = PathBuf::from(trimmed);
                validate_model_dir(&dir)?;
                return Ok(dir);
            }
        }

        let mut candidates: Vec<PathBuf> = Vec::with_capacity(6);
        candidates.push(PathBuf::from("models").join(DEFAULT_MODEL_SUBDIR));

        if let Ok(exe) = std::env::current_exe() {
            if let Some(exe_dir) = exe.parent() {
                for ancestor in exe_dir.ancestors().take(4) {
                    candidates.push(ancestor.join("models").join(DEFAULT_MODEL_SUBDIR));
                }
            }
        }

        candidates.push(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("models")
                .join(DEFAULT_MODEL_SUBDIR),
        );

        for candidate in &candidates {
            if has_required_model_files(candidate) {
                return Ok(candidate.clone());
            }
        }

        let searched: Vec<String> = candidates
            .iter()
            .map(|p| p.display().to_string())
            .collect();
        Err(format!(
            "semantic model directory not found (searched: {})",
            searched.join(", ")
        ))
    }

    pub fn load_from_dir(dir: &Path) -> Result<Self, String> {
        validate_model_dir(dir)?;

        let config_path = dir.join("config.json");
        let tokenizer_path = dir.join("tokenizer.json");
        let model_path = dir.join("model.safetensors");

        let config_bytes = fs::read(&config_path)
            .map_err(|e| format!("failed to read {}: {e}", config_path.display()))?;
        let tokenizer_bytes = fs::read(&tokenizer_path)
            .map_err(|e| format!("failed to read {}: {e}", tokenizer_path.display()))?;
        let model_bytes = fs::read(&model_path)
            .map_err(|e| format!("failed to read {}: {e}", model_path.display()))?;

        let stamp = compute_model_stamp(&config_bytes, &tokenizer_bytes, &model_bytes);
        let name = dir
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or(DEFAULT_MODEL_SUBDIR);
        let model_id = format!("{name}:{stamp:016x}");
        let model_ram_bytes = tokenizer_bytes.len() + model_bytes.len();

        let model = StaticModel::from_bytes(tokenizer_bytes, model_bytes, config_bytes, None)
            .map_err(|e| format!("failed to load semantic model from {}: {e}", dir.display()))?;
        if model.dim() != SEM_BAND_BITS as usize {
            return Err(format!(
                "expected {SEM_BAND_BITS}-dim semantic model in {}, got {}",
                dir.display(),
                model.dim()
            ));
        }

        Ok(Self {
            model,
            model_id,
            model_dir: dir.to_path_buf(),
            model_ram_bytes,
        })
    }

    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    pub fn model_dir(&self) -> &Path {
        &self.model_dir
    }

    pub fn model_ram_bytes_approx(&self) -> usize {
        self.model_ram_bytes
    }

    pub fn embed_text_float(&self, text: &str) -> Option<[f32; 256]> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return None;
        }
        let vec = self.model.encode_single(trimmed);
        if vec.len() != SEM_BAND_BITS as usize || !vec.iter().any(|&x| x != 0.0) {
            return None;
        }
        let mut out = [0.0f32; 256];
        out.copy_from_slice(&vec);
        Some(out)
    }

    pub fn embed_text(&self, text: &str) -> Option<[u64; 4]> {
        let vec = self.embed_text_float(text)?;
        binarise_sign_256(&vec)
    }

    pub fn embed_query_float(&self, situation: &str, action: &str) -> (SemanticFloatBands, u8) {
        let mut bands = SemanticFloatBands {
            situation: None,
            action: None,
        };
        let mut flags = 0u8;
        if let Some(sit) = self.embed_text_float(situation) {
            bands.situation = Some(sit);
            flags |= SEM_HAS_SITUATION;
            if has_negation(situation) {
                flags |= SEM_SITUATION_NEGATED;
            }
        }
        if let Some(act) = self.embed_text_float(action) {
            bands.action = Some(act);
            flags |= SEM_HAS_ACTION;
            if has_negation(action) {
                flags |= SEM_ACTION_NEGATED;
            }
        }
        (bands, flags)
    }

    pub fn embed_query_asymmetric(&self, situation: &str, action: &str) -> SemanticQuery {
        let (float_bands, flags) = self.embed_query_float(situation, action);
        SemanticQuery::from_float_bands(&float_bands, flags)
    }

    pub fn embed_query(&self, situation: &str, action: &str, mode: SemanticScoreMode) -> SemanticQuery {
        match mode {
            SemanticScoreMode::Hamming => {
                let (bands, flags) = self.embed_bands(situation, action);
                SemanticQuery::Hamming { bands, flags }
            }
            SemanticScoreMode::Asymmetric => self.embed_query_asymmetric(situation, action),
        }
    }

    /// Embed query once and return both the coarse scan query (Hamming or Asymmetric LUT)
    /// and the unit-normalized f32 query used for exact cosine shortlist reranking.
    pub fn embed_query_with_rerank(
        &self,
        situation: &str,
        action: &str,
        mode: SemanticScoreMode,
    ) -> (SemanticQuery, SemanticRerankQuery) {
        let (float_bands, flags) = self.embed_query_float(situation, action);
        let rerank_query = SemanticRerankQuery::from_float_bands(&float_bands, flags);
        let coarse_query = match mode {
            SemanticScoreMode::Hamming => {
                let mut bands = SemanticBands::default();
                let mut h_flags = 0u8;
                if let Some(ref sit) = float_bands.situation {
                    if let Some(bits) = binarise_sign_256(sit) {
                        bands.situation = bits;
                        h_flags |= flags & (SEM_HAS_SITUATION | SEM_SITUATION_NEGATED);
                    }
                }
                if let Some(ref act) = float_bands.action {
                    if let Some(bits) = binarise_sign_256(act) {
                        bands.action = bits;
                        h_flags |= flags & (SEM_HAS_ACTION | SEM_ACTION_NEGATED);
                    }
                }
                SemanticQuery::Hamming {
                    bands,
                    flags: h_flags,
                }
            }
            SemanticScoreMode::Asymmetric => SemanticQuery::from_float_bands(&float_bands, flags),
        };
        (coarse_query, rerank_query)
    }

    /// Batch-embed shortlisted `(situation, action)` texts into unit-normalized f32 vectors
    /// in one `encode_flat` pass for on-demand shortlist reranking.
    pub fn embed_batch_unit_float(&self, items: &[(&str, &str)]) -> Vec<SemanticFloatBands> {
        if items.is_empty() {
            return Vec::new();
        }

        let mut texts: Vec<String> = Vec::with_capacity(items.len() * 2);
        let mut slots: Vec<(Option<usize>, Option<usize>)> = Vec::with_capacity(items.len());

        for &(situation, action) in items {
            let sit_trimmed = situation.trim();
            let sit_idx = if sit_trimmed.is_empty() {
                None
            } else {
                let idx = texts.len();
                texts.push(sit_trimmed.to_owned());
                Some(idx)
            };

            let act_trimmed = action.trim();
            let act_idx = if act_trimmed.is_empty() {
                None
            } else {
                let idx = texts.len();
                texts.push(act_trimmed.to_owned());
                Some(idx)
            };

            slots.push((sit_idx, act_idx));
        }

        if texts.is_empty() {
            return vec![
                SemanticFloatBands {
                    situation: None,
                    action: None,
                };
                items.len()
            ];
        }

        let flat = self.model.encode_flat(&texts);
        let dim = SEM_BAND_BITS as usize;

        let mut out = Vec::with_capacity(items.len());
        for (sit_idx, act_idx) in slots {
            let situation = sit_idx
                .and_then(|idx| flat.get(idx * dim..(idx + 1) * dim))
                .and_then(normalize_float_256);
            let action = act_idx
                .and_then(|idx| flat.get(idx * dim..(idx + 1) * dim))
                .and_then(normalize_float_256);
            out.push(SemanticFloatBands { situation, action });
        }
        out
    }

    pub fn embed_bands(&self, situation: &str, action: &str) -> (SemanticBands, u8) {
        let mut bands = SemanticBands::default();
        let mut flags = 0u8;
        if let Some(sit) = self.embed_text(situation) {
            bands.situation = sit;
            flags |= SEM_HAS_SITUATION;
            if has_negation(situation) {
                flags |= SEM_SITUATION_NEGATED;
            }
        }
        if let Some(act) = self.embed_text(action) {
            bands.action = act;
            flags |= SEM_HAS_ACTION;
            if has_negation(action) {
                flags |= SEM_ACTION_NEGATED;
            }
        }
        (bands, flags)
    }

    pub fn embed_batch(&self, items: &[(&str, &str)]) -> Vec<(SemanticBands, u8)> {
        if items.is_empty() {
            return Vec::new();
        }

        // For normal write batches (<= 256 memories), encode directly on the calling thread.
        // `model2vec-rs::encode_flat` dispatches to Rayon's global thread pool, which causes
        // severe thread oversubscription when multiple worker processes write concurrently
        // and adds unnecessary wakeup overhead on small batches.
        if items.len() <= SEQUENTIAL_EMBED_BATCH_MAX {
            let mut out = Vec::with_capacity(items.len());
            for &(situation, action) in items {
                out.push(self.embed_bands(situation, action));
            }
            return out;
        }

        let mut texts: Vec<String> = Vec::with_capacity(items.len() * 2);
        let mut slots: Vec<(Option<usize>, Option<usize>)> = Vec::with_capacity(items.len());

        for &(situation, action) in items {
            let sit_trimmed = situation.trim();
            let sit_idx = if sit_trimmed.is_empty() {
                None
            } else {
                let idx = texts.len();
                texts.push(sit_trimmed.to_owned());
                Some(idx)
            };

            let act_trimmed = action.trim();
            let act_idx = if act_trimmed.is_empty() {
                None
            } else {
                let idx = texts.len();
                texts.push(act_trimmed.to_owned());
                Some(idx)
            };

            slots.push((sit_idx, act_idx));
        }

        if texts.is_empty() {
            return vec![(SemanticBands::default(), 0u8); items.len()];
        }

        let flat = self.model.encode_flat(&texts);
        let dim = SEM_BAND_BITS as usize;

        let mut out = Vec::with_capacity(items.len());
        for (sit_idx, act_idx) in slots {
            let mut bands = SemanticBands::default();
            let mut flags = 0u8;

            if let Some(idx) = sit_idx {
                if let Some(slice) = flat.get(idx * dim..(idx + 1) * dim) {
                    if let Some(bits) = binarise_sign_256(slice) {
                        bands.situation = bits;
                        flags |= SEM_HAS_SITUATION;
                        if has_negation(&texts[idx]) {
                            flags |= SEM_SITUATION_NEGATED;
                        }
                    }
                }
            }

            if let Some(idx) = act_idx {
                if let Some(slice) = flat.get(idx * dim..(idx + 1) * dim) {
                    if let Some(bits) = binarise_sign_256(slice) {
                        bands.action = bits;
                        flags |= SEM_HAS_ACTION;
                        if has_negation(&texts[idx]) {
                            flags |= SEM_ACTION_NEGATED;
                        }
                    }
                }
            }

            out.push((bands, flags));
        }

        out
    }
}

#[derive(Debug, Clone)]
pub struct SemanticIndex {
    sidecar_path: Option<PathBuf>,
    model_id: String,
    indexed_through: i64,
    base_jid: u64,
    bands: Vec<SemanticBands>,
    flags: Vec<u8>,
    journal_ids: Vec<u64>,
    slot_by_jid: Vec<u32>,
    appended_records: usize,
    sidecar_has_base: bool,
}

impl SemanticIndex {
    pub fn sidecar_path_for(db_path: &Path, scope: &str) -> PathBuf {
        let name = db_path
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("cortex");
        let scope_hash = fnv1a_64(scope.as_bytes());
        let filename = format!("{name}.{scope_hash:016x}.sem");
        match db_path.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => parent.join(filename),
            _ => PathBuf::from(filename),
        }
    }

    pub fn new(sidecar_path: Option<PathBuf>, model_id: impl Into<String>) -> Self {
        Self {
            sidecar_path,
            model_id: model_id.into(),
            indexed_through: 0,
            base_jid: 0,
            bands: Vec::new(),
            flags: Vec::new(),
            journal_ids: Vec::new(),
            slot_by_jid: Vec::new(),
            appended_records: 0,
            sidecar_has_base: false,
        }
    }

    pub fn load_or_new(sidecar_path: Option<PathBuf>, expected_model_id: &str) -> (Self, bool) {
        let Some(ref path) = sidecar_path else {
            return (Self::new(None, expected_model_id), false);
        };
        let Ok(data) = fs::read(path) else {
            return (Self::new(sidecar_path, expected_model_id), false);
        };
        match Self::decode_sidecar(&data, sidecar_path.clone(), expected_model_id) {
            Some((index, None)) => (index, true),
            Some((index, Some(valid_end))) => {
                // Truncate detected torn trailing append back to the last checksum-valid frame;
                // if truncation fails, fall back to a full rebuild from SQLite.
                if let Ok(file) = OpenOptions::new().write(true).open(path) {
                    if file.set_len(valid_end as u64).is_ok() {
                        return (index, true);
                    }
                }
                (Self::new(sidecar_path, expected_model_id), false)
            }
            None => (Self::new(sidecar_path, expected_model_id), false),
        }
    }

    /// Read only the `.sem` header and file length to verify the file exists and matches
    /// `expected_model_id`. Returns `Some((file_len, header_hash))` when valid.
    pub fn sidecar_header_valid(path: &Path, expected_model_id: &str) -> Option<(u64, u64)> {
        let mut file = fs::File::open(path).ok()?;
        let file_len = file.metadata().ok()?.len();
        let header_len = SEM_SIDECAR_FIXED_HEADER_LEN + expected_model_id.len();
        if file_len < header_len as u64 {
            return None;
        }
        let mut hdr = vec![0u8; header_len];
        file.read_exact(&mut hdr).ok()?;
        if &hdr[0..8] != SEM_SIDECAR_MAGIC || hdr[8] != SEM_SIDECAR_VERSION || hdr[9] != 0 {
            return None;
        }
        let band_bits = u16::from_le_bytes(hdr[10..12].try_into().ok()?);
        if u32::from(band_bits) != SEM_BAND_BITS {
            return None;
        }
        let indexed_through = i64::from_le_bytes(hdr[12..20].try_into().ok()?);
        if indexed_through < 0 {
            return None;
        }
        let model_id_len = u16::from_le_bytes(hdr[24..26].try_into().ok()?) as usize;
        if model_id_len != expected_model_id.len() {
            return None;
        }
        if &hdr[SEM_SIDECAR_FIXED_HEADER_LEN..header_len] != expected_model_id.as_bytes() {
            return None;
        }
        Some((file_len, fnv1a_64(&hdr)))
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
        self.appended_records >= sem_compact_threshold(self.journal_ids.len())
    }

    pub fn can_append_records(&self, record_count: usize) -> bool {
        self.sidecar_path.is_some()
            && self.sidecar_has_base
            && self.appended_records.saturating_add(record_count)
                < sem_compact_threshold(self.journal_ids.len())
    }

    fn inspect_delta_tail_in_file(
        file: &mut fs::File,
        from_offset: u64,
        file_len: u64,
    ) -> Option<(i64, usize)> {
        use std::io::{Seek, SeekFrom};
        if file_len < from_offset {
            return None;
        }
        if file_len == from_offset {
            return Some((0, 0));
        }
        let tail_len = usize::try_from(file_len - from_offset).ok()?;
        if tail_len % SEM_DELTA_RECORD_BYTES != 0 {
            return None;
        }
        file.seek(SeekFrom::Start(from_offset)).ok()?;
        let mut data = vec![0u8; tail_len];
        file.read_exact(&mut data).ok()?;

        let mut max_pos = 0i64;
        let mut count = 0usize;
        for frame in data.chunks_exact(SEM_DELTA_RECORD_BYTES) {
            if &frame[0..4] != SEM_DELTA_MAGIC {
                return None;
            }
            let expected_cksum = u64::from_le_bytes(
                frame[SEM_DELTA_PAYLOAD_BYTES..SEM_DELTA_RECORD_BYTES]
                    .try_into()
                    .ok()?,
            );
            if fnv1a_64(&frame[..SEM_DELTA_PAYLOAD_BYTES]) != expected_cksum {
                return None;
            }
            let position = i64::from_le_bytes(frame[4..12].try_into().ok()?);
            if position < 0 {
                return None;
            }
            max_pos = max_pos.max(position);
            count += 1;
        }
        Some((max_pos, count))
    }

    fn inspect_base_layout_in_file(
        file: &mut fs::File,
        expected_model_id: &str,
        file_len: u64,
    ) -> Option<(i64, u64, usize)> {
        use std::io::{Seek, SeekFrom};
        let header_len = SEM_SIDECAR_FIXED_HEADER_LEN + expected_model_id.len();
        if file_len < header_len as u64 {
            return None;
        }
        file.seek(SeekFrom::Start(0)).ok()?;
        let mut hdr = vec![0u8; header_len];
        file.read_exact(&mut hdr).ok()?;
        if &hdr[0..8] != SEM_SIDECAR_MAGIC || hdr[8] != SEM_SIDECAR_VERSION || hdr[9] != 0 {
            return None;
        }
        let band_bits = u16::from_le_bytes(hdr[10..12].try_into().ok()?);
        if u32::from(band_bits) != SEM_BAND_BITS {
            return None;
        }
        let base_through = i64::from_le_bytes(hdr[12..20].try_into().ok()?);
        if base_through < 0 {
            return None;
        }
        let entry_count = u32::from_le_bytes(hdr[20..24].try_into().ok()?) as usize;
        let model_id_len = u16::from_le_bytes(hdr[24..26].try_into().ok()?) as usize;
        if model_id_len != expected_model_id.len() {
            return None;
        }
        if &hdr[SEM_SIDECAR_FIXED_HEADER_LEN..header_len] != expected_model_id.as_bytes() {
            return None;
        }
        let base_end = (header_len as u64)
            .checked_add((entry_count as u64).checked_mul(SEM_RECORD_BYTES as u64)?)?;
        if base_end > file_len {
            return None;
        }
        Some((base_through, base_end, entry_count))
    }

    /// Inspect an already-open `.sem` sidecar file using cached cursor metadata when possible,
    /// transparently handling both cross-process delta appends and cross-process compactions
    /// on the exact same open handle.
    pub fn inspect_open_file(
        file: &mut fs::File,
        expected_model_id: &str,
        expected_len: Option<u64>,
        prev_through: i64,
        prev_appended: usize,
        prev_total: usize,
    ) -> Option<crate::retrieval::index::SidecarDiskState> {
        let file_len = file.metadata().ok()?.len();
        let min_base_len = (SEM_SIDECAR_FIXED_HEADER_LEN + expected_model_id.len()) as u64;
        if file_len < min_base_len {
            return None;
        }
        if let Some(exp) = expected_len {
            if file_len == exp {
                return Some(crate::retrieval::index::SidecarDiskState {
                    disk_through: prev_through,
                    appended_records: prev_appended,
                    total_records: prev_total,
                    file_len,
                    header_reloaded: false,
                });
            }
            if file_len > exp {
                if let Some((tail_max, tail_count)) =
                    Self::inspect_delta_tail_in_file(file, exp, file_len)
                {
                    return Some(crate::retrieval::index::SidecarDiskState {
                        disk_through: prev_through.max(tail_max),
                        appended_records: prev_appended.saturating_add(tail_count),
                        total_records: prev_total.saturating_add(tail_count),
                        file_len,
                        header_reloaded: false,
                    });
                }
            }
        }

        let (base_through, base_end, base_records) =
            Self::inspect_base_layout_in_file(file, expected_model_id, file_len)?;
        let (tail_max, tail_count) = Self::inspect_delta_tail_in_file(file, base_end, file_len)?;
        Some(crate::retrieval::index::SidecarDiskState {
            disk_through: base_through.max(tail_max),
            appended_records: tail_count,
            total_records: base_records.saturating_add(tail_count),
            file_len,
            header_reloaded: true,
        })
    }

    /// Append semantic delta records to an append-opened `.sem` file handle in one write syscall.
    pub fn append_records_to_open_file(
        file: &mut fs::File,
        records: &[(u64, SemanticBands, u8, i64)],
    ) -> io::Result<u64> {
        if records.is_empty() {
            return Ok(0);
        }
        let mut buf = Vec::with_capacity(records.len() * SEM_DELTA_RECORD_BYTES);
        for &(journal_id, bands, flags, position) in records {
            let frame = Self::encode_delta_record(journal_id, bands, flags, position);
            buf.extend_from_slice(&frame);
        }
        file.write_all(&buf)?;
        Ok(buf.len() as u64)
    }

    fn encode_delta_record(
        journal_id: u64,
        bands: SemanticBands,
        flags: u8,
        position: i64,
    ) -> [u8; SEM_DELTA_RECORD_BYTES] {
        let mut frame = [0u8; SEM_DELTA_RECORD_BYTES];
        frame[0..4].copy_from_slice(SEM_DELTA_MAGIC);
        frame[4..12].copy_from_slice(&position.to_le_bytes());
        frame[12..20].copy_from_slice(&journal_id.to_le_bytes());
        frame[20] = flags;
        for (i, word) in bands.situation.iter().enumerate() {
            let off = 21 + i * 8;
            frame[off..off + 8].copy_from_slice(&word.to_le_bytes());
        }
        for (i, word) in bands.action.iter().enumerate() {
            let off = 53 + i * 8;
            frame[off..off + 8].copy_from_slice(&word.to_le_bytes());
        }
        let checksum = fnv1a_64(&frame[..SEM_DELTA_PAYLOAD_BYTES]);
        frame[SEM_DELTA_PAYLOAD_BYTES..SEM_DELTA_RECORD_BYTES]
            .copy_from_slice(&checksum.to_le_bytes());
        frame
    }

    /// Inspect checksum-valid `SDLT` delta records appended to `path` starting at `from_offset`.
    /// Returns `Some((max_pos, record_count, file_len))` if all bytes in `from_offset..file_len`
    /// form valid fixed-size semantic delta frames.
    pub fn inspect_delta_tail(path: &Path, from_offset: u64) -> Option<(i64, usize, u64)> {
        use std::io::{Seek, SeekFrom};
        let mut file = fs::File::open(path).ok()?;
        let file_len = file.metadata().ok()?.len();
        if file_len <= from_offset {
            return None;
        }
        let tail_len = usize::try_from(file_len - from_offset).ok()?;
        if tail_len % SEM_DELTA_RECORD_BYTES != 0 {
            return None;
        }
        file.seek(SeekFrom::Start(from_offset)).ok()?;
        let mut data = vec![0u8; tail_len];
        file.read_exact(&mut data).ok()?;

        let mut max_pos = 0i64;
        let mut count = 0usize;
        for frame in data.chunks_exact(SEM_DELTA_RECORD_BYTES) {
            if &frame[0..4] != SEM_DELTA_MAGIC {
                return None;
            }
            let expected_cksum = u64::from_le_bytes(
                frame[SEM_DELTA_PAYLOAD_BYTES..SEM_DELTA_RECORD_BYTES]
                    .try_into()
                    .ok()?,
            );
            if fnv1a_64(&frame[..SEM_DELTA_PAYLOAD_BYTES]) != expected_cksum {
                return None;
            }
            let position = i64::from_le_bytes(frame[4..12].try_into().ok()?);
            if position < 0 {
                return None;
            }
            max_pos = max_pos.max(position);
            count += 1;
        }
        if count == 0 {
            return None;
        }
        Some((max_pos, count, file_len))
    }

    /// Append a batch of semantic delta frames in one file open + write syscall.
    /// When `expected_len` is `Some(len)` and the file's current length differs,
    /// returns `Ok(SidecarAppendOutcome::LengthChanged(actual_len))` without writing.
    pub fn append_records_batch(
        &mut self,
        records: &[(u64, SemanticBands, u8, i64)],
        expected_len: Option<u64>,
    ) -> io::Result<crate::retrieval::index::SidecarAppendOutcome> {
        use crate::retrieval::index::SidecarAppendOutcome;
        if records.is_empty() {
            return Ok(SidecarAppendOutcome::NeedsSnapshot);
        }
        let Some(ref path) = self.sidecar_path else {
            return Ok(SidecarAppendOutcome::NeedsSnapshot);
        };
        let mut buf = Vec::with_capacity(records.len() * SEM_DELTA_RECORD_BYTES);
        for &(journal_id, bands, flags, position) in records {
            let frame = Self::encode_delta_record(journal_id, bands, flags, position);
            buf.extend_from_slice(&frame);
        }

        let mut file = match OpenOptions::new().append(true).open(path) {
            Ok(f) => f,
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                return Ok(SidecarAppendOutcome::NeedsSnapshot);
            }
            Err(err) => return Err(err),
        };
        let min_base_len = (SEM_SIDECAR_FIXED_HEADER_LEN + self.model_id.len()) as u64;
        let current_len = match file.metadata() {
            Ok(m) if m.len() >= min_base_len => m.len(),
            _ => return Ok(SidecarAppendOutcome::NeedsSnapshot),
        };
        if let Some(exp) = expected_len {
            if current_len != exp {
                return Ok(SidecarAppendOutcome::LengthChanged(current_len));
            }
        }
        file.write_all(&buf)?;
        self.appended_records += records.len();
        self.sidecar_has_base = true;
        Ok(SidecarAppendOutcome::Appended(current_len + buf.len() as u64))
    }

    pub fn append_record(
        &mut self,
        journal_id: u64,
        bands: SemanticBands,
        flags: u8,
        position: i64,
    ) -> io::Result<()> {
        use crate::retrieval::index::SidecarAppendOutcome;
        let Some(_) = self.sidecar_path else {
            return Ok(());
        };
        if !self.sidecar_has_base || self.needs_compaction() {
            return self.save_sidecar();
        }
        match self.append_records_batch(&[(journal_id, bands, flags, position)], None)? {
            SidecarAppendOutcome::Appended(_) => Ok(()),
            SidecarAppendOutcome::LengthChanged(_) | SidecarAppendOutcome::NeedsSnapshot => {
                self.save_sidecar()
            }
        }
    }

    pub fn save_sidecar(&mut self) -> io::Result<()> {
        self.save_sidecar_with_meta().map(|_| ())
    }

    /// Write a clean compacted `.sem` snapshot and return `Some((file_len, header_hash))`.
    pub fn save_sidecar_with_meta(&mut self) -> io::Result<Option<(u64, u64)>> {
        let Some(ref path) = self.sidecar_path else {
            return Ok(None);
        };
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }

        let buf = self.encode_sidecar()?;
        let header_len = SEM_SIDECAR_FIXED_HEADER_LEN + self.model_id.len();
        let header_hash = fnv1a_64(&buf[..header_len]);
        let file_len = buf.len() as u64;
        let tmp_path = temp_sidecar_path(path);
        fs::write(&tmp_path, &buf)?;

        let res = match fs::rename(&tmp_path, path) {
            Ok(()) => Ok(()),
            Err(_) => {
                // On Windows, replacing an existing file via rename can fail if briefly locked
                // or not overwritten; fall back to removing/retrying and direct overwrite.
                let _ = fs::remove_file(path);
                if fs::rename(&tmp_path, path).is_ok() {
                    Ok(())
                } else {
                    let write_res = fs::write(path, &buf);
                    let _ = fs::remove_file(&tmp_path);
                    write_res
                }
            }
        };
        res?;
        self.appended_records = 0;
        self.sidecar_has_base = true;
        Ok(Some((file_len, header_hash)))
    }

    pub fn push(&mut self, journal_id: u64, bands: SemanticBands, flags: u8, position: i64) {
        if position > self.indexed_through {
            self.indexed_through = position;
        }

        if self
            .journal_ids
            .last()
            .is_none_or(|&last| journal_id > last)
        {
            let slot = self.journal_ids.len();
            self.journal_ids.push(journal_id);
            self.bands.push(bands);
            self.flags.push(flags);
            self.set_direct_slot(journal_id, slot);
            return;
        }

        match self.journal_ids.binary_search(&journal_id) {
            Ok(slot) => {
                self.bands[slot] = bands;
                self.flags[slot] = flags;
            }
            Err(insert_idx) => {
                self.journal_ids.insert(insert_idx, journal_id);
                self.bands.insert(insert_idx, bands);
                self.flags.insert(insert_idx, flags);
                self.rebuild_slot_lookup();
            }
        }
    }

    pub fn insert_sorted_batch(&mut self, entries: &[(u64, SemanticBands, u8)]) {
        if entries.is_empty() {
            return;
        }
        let is_pure_tail = self
            .journal_ids
            .last()
            .is_none_or(|&last| entries[0].0 > last);
        if is_pure_tail {
            self.reserve(entries.len());
            for &(jid, bands, flags) in entries {
                self.push(jid, bands, flags, jid as i64);
            }
            return;
        }

        let total = self.journal_ids.len() + entries.len();
        let mut merged_jids = Vec::with_capacity(total);
        let mut merged_bands = Vec::with_capacity(total);
        let mut merged_flags = Vec::with_capacity(total);

        let mut old_idx = 0usize;
        let mut new_idx = 0usize;
        while old_idx < self.journal_ids.len() && new_idx < entries.len() {
            let old_jid = self.journal_ids[old_idx];
            let (new_jid, new_bands, new_flags) = entries[new_idx];
            if old_jid < new_jid {
                merged_jids.push(old_jid);
                merged_bands.push(self.bands[old_idx]);
                merged_flags.push(self.flags[old_idx]);
                old_idx += 1;
            } else if new_jid < old_jid {
                merged_jids.push(new_jid);
                merged_bands.push(new_bands);
                merged_flags.push(new_flags);
                new_idx += 1;
            } else {
                merged_jids.push(new_jid);
                merged_bands.push(new_bands);
                merged_flags.push(new_flags);
                old_idx += 1;
                new_idx += 1;
            }
        }
        while old_idx < self.journal_ids.len() {
            merged_jids.push(self.journal_ids[old_idx]);
            merged_bands.push(self.bands[old_idx]);
            merged_flags.push(self.flags[old_idx]);
            old_idx += 1;
        }
        while new_idx < entries.len() {
            let (new_jid, new_bands, new_flags) = entries[new_idx];
            merged_jids.push(new_jid);
            merged_bands.push(new_bands);
            merged_flags.push(new_flags);
            new_idx += 1;
        }

        if let Some(&last_jid) = merged_jids.last() {
            let last_pos = last_jid as i64;
            if last_pos > self.indexed_through {
                self.indexed_through = last_pos;
            }
        }
        self.journal_ids = merged_jids;
        self.bands = merged_bands;
        self.flags = merged_flags;
        self.rebuild_slot_lookup();
    }

    pub fn reserve(&mut self, additional: usize) {
        self.bands.reserve(additional);
        self.flags.reserve(additional);
        self.journal_ids.reserve(additional);
    }

    #[inline]
    pub fn get(&self, journal_id: u64) -> Option<(&SemanticBands, u8)> {
        if self.journal_ids.is_empty() {
            return None;
        }
        let rel_u64 = journal_id.checked_sub(self.base_jid)?;
        if let Ok(rel) = usize::try_from(rel_u64) {
            if let Some(&slot) = self.slot_by_jid.get(rel) {
                if slot == EMPTY_SLOT {
                    return None;
                }
                let idx = slot as usize;
                return Some((&self.bands[idx], self.flags[idx]));
            }
        }

        let idx = self.journal_ids.binary_search(&journal_id).ok()?;
        Some((&self.bands[idx], self.flags[idx]))
    }

    pub fn len(&self) -> usize {
        self.journal_ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.journal_ids.is_empty()
    }

    pub fn min_journal_id(&self) -> Option<u64> {
        self.journal_ids.first().copied()
    }

    pub fn max_journal_id(&self) -> Option<u64> {
        self.journal_ids.last().copied()
    }

    pub fn journal_ids(&self) -> &[u64] {
        &self.journal_ids
    }

    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    pub fn sidecar_path(&self) -> Option<&Path> {
        self.sidecar_path.as_deref()
    }

    pub fn indexed_through(&self) -> i64 {
        self.indexed_through
    }

    pub fn set_indexed_through(&mut self, pos: i64) {
        self.indexed_through = pos;
    }

    pub fn clear(&mut self) {
        self.bands.clear();
        self.flags.clear();
        self.journal_ids.clear();
        self.slot_by_jid.clear();
        self.base_jid = 0;
        self.indexed_through = 0;
        self.appended_records = 0;
        self.sidecar_has_base = false;
        if let Some(ref path) = self.sidecar_path {
            let _ = fs::remove_file(path);
        }
    }

    pub fn ram_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.model_id.capacity()
            + self.bands.capacity() * std::mem::size_of::<SemanticBands>()
            + self.flags.capacity() * std::mem::size_of::<u8>()
            + self.journal_ids.capacity() * std::mem::size_of::<u64>()
            + self.slot_by_jid.capacity() * std::mem::size_of::<u32>()
    }

    pub fn encoded_disk_bytes(&self) -> usize {
        SEM_SIDECAR_FIXED_HEADER_LEN
            + self.model_id.len()
            + self.journal_ids.len() * SEM_RECORD_BYTES
    }

    fn set_direct_slot(&mut self, journal_id: u64, slot: usize) {
        if slot == 0 {
            self.base_jid = journal_id;
            self.slot_by_jid.clear();
        }
        let cap = direct_slot_cap(self.journal_ids.len());
        let Ok(rel) = usize::try_from(journal_id - self.base_jid) else {
            return;
        };
        if rel >= cap {
            return;
        }
        let Ok(slot_u32) = u32::try_from(slot) else {
            return;
        };
        if slot_u32 == EMPTY_SLOT {
            return;
        }
        if slot > 0 {
            let prev_rel = usize::try_from(self.journal_ids[slot - 1] - self.base_jid)
                .unwrap_or(usize::MAX);
            if prev_rel >= self.slot_by_jid.len() {
                self.rebuild_slot_lookup();
                return;
            }
        }
        if rel >= self.slot_by_jid.len() {
            self.slot_by_jid.resize(rel + 1, EMPTY_SLOT);
        }
        self.slot_by_jid[rel] = slot_u32;
    }

    fn rebuild_slot_lookup(&mut self) {
        self.slot_by_jid.clear();
        let Some(&first) = self.journal_ids.first() else {
            self.base_jid = 0;
            return;
        };
        self.base_jid = first;
        let cap = direct_slot_cap(self.journal_ids.len());
        let len = self.journal_ids.len();
        let max_rel = self
            .journal_ids
            .iter()
            .rev()
            .enumerate()
            .find_map(|(rev_i, &jid)| {
                let slot = len - 1 - rev_i;
                u32::try_from(slot)
                    .ok()
                    .filter(|&s| s != EMPTY_SLOT)?;
                usize::try_from(jid - first).ok().filter(|&rel| rel < cap)
            });
        let Some(max_rel) = max_rel else {
            return;
        };
        self.slot_by_jid.resize(max_rel + 1, EMPTY_SLOT);
        for (slot, &jid) in self.journal_ids.iter().enumerate() {
            let Ok(rel) = usize::try_from(jid - first) else {
                break;
            };
            if rel > max_rel {
                break;
            }
            if let Ok(slot_u32) = u32::try_from(slot) {
                if slot_u32 != EMPTY_SLOT {
                    self.slot_by_jid[rel] = slot_u32;
                }
            }
        }
    }

    fn encode_sidecar(&self) -> io::Result<Vec<u8>> {
        let entry_count = u32::try_from(self.journal_ids.len())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "too many semantic entries"))?;
        let model_id_bytes = self.model_id.as_bytes();
        let model_id_len = u16::try_from(model_id_bytes.len())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "model_id too long"))?;

        let mut buf = Vec::with_capacity(self.encoded_disk_bytes());
        buf.extend_from_slice(SEM_SIDECAR_MAGIC);
        buf.push(SEM_SIDECAR_VERSION);
        buf.push(0u8);
        buf.extend_from_slice(&(SEM_BAND_BITS as u16).to_le_bytes());
        buf.extend_from_slice(&self.indexed_through.to_le_bytes());
        buf.extend_from_slice(&entry_count.to_le_bytes());
        buf.extend_from_slice(&model_id_len.to_le_bytes());
        buf.extend_from_slice(model_id_bytes);

        for idx in 0..self.journal_ids.len() {
            buf.extend_from_slice(&self.journal_ids[idx].to_le_bytes());
            buf.push(self.flags[idx]);
            let bands = &self.bands[idx];
            for word in bands.situation {
                buf.extend_from_slice(&word.to_le_bytes());
            }
            for word in bands.action {
                buf.extend_from_slice(&word.to_le_bytes());
            }
        }

        Ok(buf)
    }

    fn decode_sidecar(
        data: &[u8],
        sidecar_path: Option<PathBuf>,
        expected_model_id: &str,
    ) -> Option<(Self, Option<usize>)> {
        if data.len() < SEM_SIDECAR_FIXED_HEADER_LEN {
            return None;
        }
        if &data[0..8] != SEM_SIDECAR_MAGIC {
            return None;
        }
        if data[8] != SEM_SIDECAR_VERSION || data[9] != 0 {
            return None;
        }
        let band_bits = u16::from_le_bytes(data[10..12].try_into().ok()?);
        if u32::from(band_bits) != SEM_BAND_BITS {
            return None;
        }
        let indexed_through = i64::from_le_bytes(data[12..20].try_into().ok()?);
        if indexed_through < 0 {
            return None;
        }
        let entry_count = u32::from_le_bytes(data[20..24].try_into().ok()?) as usize;
        let model_id_len = u16::from_le_bytes(data[24..26].try_into().ok()?) as usize;

        let model_id_end = SEM_SIDECAR_FIXED_HEADER_LEN.checked_add(model_id_len)?;
        if model_id_end > data.len() {
            return None;
        }
        let model_id = std::str::from_utf8(&data[SEM_SIDECAR_FIXED_HEADER_LEN..model_id_end]).ok()?;
        if model_id != expected_model_id {
            return None;
        }

        let records_bytes = entry_count.checked_mul(SEM_RECORD_BYTES)?;
        let base_end = model_id_end.checked_add(records_bytes)?;
        if base_end > data.len() {
            return None;
        }

        let mut index = Self::new(sidecar_path, expected_model_id);
        index.indexed_through = indexed_through;
        let est_deltas = (data.len() - base_end) / SEM_DELTA_RECORD_BYTES;
        index.reserve(entry_count + est_deltas);

        let mut prev_jid: Option<u64> = None;
        for chunk in data[model_id_end..base_end].chunks_exact(SEM_RECORD_BYTES) {
            let journal_id = u64::from_le_bytes(chunk[0..8].try_into().ok()?);
            if prev_jid.is_some_and(|prev| journal_id <= prev) {
                return None;
            }
            prev_jid = Some(journal_id);

            let flags = chunk[8];
            let situation = [
                u64::from_le_bytes(chunk[9..17].try_into().ok()?),
                u64::from_le_bytes(chunk[17..25].try_into().ok()?),
                u64::from_le_bytes(chunk[25..33].try_into().ok()?),
                u64::from_le_bytes(chunk[33..41].try_into().ok()?),
            ];
            let action = [
                u64::from_le_bytes(chunk[41..49].try_into().ok()?),
                u64::from_le_bytes(chunk[49..57].try_into().ok()?),
                u64::from_le_bytes(chunk[57..65].try_into().ok()?),
                u64::from_le_bytes(chunk[65..73].try_into().ok()?),
            ];

            index.journal_ids.push(journal_id);
            index.flags.push(flags);
            index.bands.push(SemanticBands { situation, action });
        }

        let mut cursor = base_end;
        let mut truncate_to: Option<usize> = None;
        while cursor < data.len() {
            let remaining = data.len() - cursor;
            if remaining < SEM_DELTA_RECORD_BYTES {
                truncate_to = Some(cursor);
                break;
            }
            let frame = &data[cursor..cursor + SEM_DELTA_RECORD_BYTES];
            if &frame[0..4] != SEM_DELTA_MAGIC {
                truncate_to = Some(cursor);
                break;
            }
            let expected_cksum = u64::from_le_bytes(
                frame[SEM_DELTA_PAYLOAD_BYTES..SEM_DELTA_RECORD_BYTES]
                    .try_into()
                    .ok()?,
            );
            if fnv1a_64(&frame[..SEM_DELTA_PAYLOAD_BYTES]) != expected_cksum {
                truncate_to = Some(cursor);
                break;
            }
            let position = i64::from_le_bytes(frame[4..12].try_into().ok()?);
            if position < 0 {
                truncate_to = Some(cursor);
                break;
            }
            let journal_id = u64::from_le_bytes(frame[12..20].try_into().ok()?);
            if prev_jid.is_some_and(|prev| journal_id <= prev) {
                return None;
            }
            prev_jid = Some(journal_id);

            let flags = frame[20];
            let situation = [
                u64::from_le_bytes(frame[21..29].try_into().ok()?),
                u64::from_le_bytes(frame[29..37].try_into().ok()?),
                u64::from_le_bytes(frame[37..45].try_into().ok()?),
                u64::from_le_bytes(frame[45..53].try_into().ok()?),
            ];
            let action = [
                u64::from_le_bytes(frame[53..61].try_into().ok()?),
                u64::from_le_bytes(frame[61..69].try_into().ok()?),
                u64::from_le_bytes(frame[69..77].try_into().ok()?),
                u64::from_le_bytes(frame[77..85].try_into().ok()?),
            ];

            index.journal_ids.push(journal_id);
            index.flags.push(flags);
            index.bands.push(SemanticBands { situation, action });
            if position > index.indexed_through {
                index.indexed_through = position;
            }
            index.appended_records += 1;
            cursor += SEM_DELTA_RECORD_BYTES;
        }

        index.sidecar_has_base = true;
        index.rebuild_slot_lookup();
        Some((index, truncate_to))
    }
}

#[inline]
fn direct_slot_cap(entry_count: usize) -> usize {
    entry_count
        .saturating_mul(DIRECT_JID_SLACK_FACTOR)
        .max(MIN_DIRECT_JID_SLOTS)
        .min(MAX_DIRECT_JID_SLOTS)
}

fn has_required_model_files(dir: &Path) -> bool {
    dir.join("config.json").is_file()
        && dir.join("tokenizer.json").is_file()
        && dir.join("model.safetensors").is_file()
}

fn validate_model_dir(dir: &Path) -> Result<(), String> {
    for filename in ["config.json", "tokenizer.json", "model.safetensors"] {
        let path = dir.join(filename);
        if !path.is_file() {
            return Err(format!(
                "missing required semantic model file: {}",
                path.display()
            ));
        }
    }
    Ok(())
}

fn compute_model_stamp(config_bytes: &[u8], tokenizer_bytes: &[u8], model_bytes: &[u8]) -> u64 {
    let mut hash = FNV64_OFFSET_BASIS;
    hash = fnv1a_64_update(hash, config_bytes);
    hash = fnv1a_64_update(hash, tokenizer_bytes);
    hash = fnv1a_64_update(hash, &(model_bytes.len() as u64).to_le_bytes());

    let head_len = model_bytes.len().min(MODEL_HASH_SAMPLE_BYTES);
    hash = fnv1a_64_update(hash, &model_bytes[..head_len]);

    let tail_start = model_bytes.len().saturating_sub(MODEL_HASH_SAMPLE_BYTES);
    fnv1a_64_update(hash, &model_bytes[tail_start..])
}

#[inline]
fn fnv1a_64(bytes: &[u8]) -> u64 {
    fnv1a_64_update(FNV64_OFFSET_BASIS, bytes)
}

#[inline]
fn fnv1a_64_update(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV64_PRIME);
    }
    hash
}

fn temp_sidecar_path(path: &Path) -> PathBuf {
    let seq = TMP_FILE_COUNTER.fetch_add(1, AtomicOrdering::Relaxed);
    let pid = std::process::id();
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("cortex.sem");
    let tmp_name = format!("{name}.tmp.{pid}.{seq}");
    match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(tmp_name),
        _ => PathBuf::from(tmp_name),
    }
}
