//! Fixed-width 48-byte binary memory atoms, deterministic hashing,
//! 2-bit ternary SimHash encoding, and native XOR + POPCNT masked Hamming scoring.
//!
//! Layout (big-endian, left-to-right broad-to-specific, 8-byte aligned):
//! - `0..4`   : Topic (`u32`, 32-bit FNV-1a; `0` = untagged)
//! - `4..8`   : Subject (`u32`, 32-bit FNV-1a; `0` = untagged)
//! - `8..20`  : Situation (`[u8; 12]`, 48 ternary spots)
//! - `20..28` : Action (`[u8; 8]`, 32 ternary spots)
//! - `28..36` : Result (`[u8; 8]`, 32 ternary spots)
//! - `36..38` : Meta (`u16` BE bitfield)
//! - `38..40` : Source (`u16` BE origin hash)
//! - `40..48` : Journal ID (`u64` BE commit position)

pub const ATOM_VERSION: u8 = 1;

pub const SITUATION_SPOTS: u32 = 48;
pub const ACTION_SPOTS: u32 = 32;
pub const NEUTRAL_ACTION: [u8; 8] = [0x55; 8];
pub const NEUTRAL_RESULT: [u8; 8] = [0x55; 8];

pub const FLAG_COPIED: u8 = 1 << 4;
pub const FLAG_HAS_EXCEPTION: u8 = 1 << 3;
pub const FLAG_CONDITIONAL: u8 = 1 << 2;
pub const FLAG_PINNED: u8 = 1 << 1;
pub const FLAG_UNTAGGED: u8 = 1 << 0;

const FNV32_OFFSET_BASIS: u32 = 0x811c_9dc5;
const FNV32_PRIME: u32 = 0x0100_0193;

const FNV64_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV64_PRIME: u64 = 0x0000_0100_0000_01b3;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum MemoryKind {
    Observation = 0,
    Fact = 1,
    Experience = 2,
    Rule = 3,
    Exception = 4,
    Question = 5,
    Note = 6,
}

impl MemoryKind {
    pub fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::Observation),
            1 => Some(Self::Fact),
            2 => Some(Self::Experience),
            3 => Some(Self::Rule),
            4 => Some(Self::Exception),
            5 => Some(Self::Question),
            6 => Some(Self::Note),
            _ => None,
        }
    }

    pub fn from_str_name(name: &str) -> Option<Self> {
        let s = name.trim();
        if s.eq_ignore_ascii_case("observation") {
            Some(Self::Observation)
        } else if s.eq_ignore_ascii_case("fact") {
            Some(Self::Fact)
        } else if s.eq_ignore_ascii_case("experience") {
            Some(Self::Experience)
        } else if s.eq_ignore_ascii_case("rule") {
            Some(Self::Rule)
        } else if s.eq_ignore_ascii_case("exception") {
            Some(Self::Exception)
        } else if s.eq_ignore_ascii_case("question") {
            Some(Self::Question)
        } else if s.eq_ignore_ascii_case("note") {
            Some(Self::Note)
        } else {
            None
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Observation => "observation",
            Self::Fact => "fact",
            Self::Experience => "experience",
            Self::Rule => "rule",
            Self::Exception => "exception",
            Self::Question => "question",
            Self::Note => "note",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Outcome {
    Unknown = 0,
    Worked = 1,
    Failed = 2,
    Partial = 3,
}

impl Outcome {
    pub fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::Unknown),
            1 => Some(Self::Worked),
            2 => Some(Self::Failed),
            3 => Some(Self::Partial),
            _ => None,
        }
    }

    pub fn from_str_name(name: &str) -> Option<Self> {
        let s = name.trim();
        if s.eq_ignore_ascii_case("unknown") {
            Some(Self::Unknown)
        } else if s.eq_ignore_ascii_case("worked") {
            Some(Self::Worked)
        } else if s.eq_ignore_ascii_case("failed") {
            Some(Self::Failed)
        } else if s.eq_ignore_ascii_case("partial") {
            Some(Self::Partial)
        } else {
            None
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Unknown => "unknown",
            Self::Worked => "worked",
            Self::Failed => "failed",
            Self::Partial => "partial",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum ProofLevel {
    Unverified = 0,
    DirectObservation = 1,
    MultiSource = 2,
    Verified = 3,
}

impl ProofLevel {
    pub fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::Unverified),
            1 => Some(Self::DirectObservation),
            2 => Some(Self::MultiSource),
            3 => Some(Self::Verified),
            _ => None,
        }
    }

    pub fn from_str_name(name: &str) -> Option<Self> {
        let s = name.trim();
        if s.eq_ignore_ascii_case("unverified") {
            Some(Self::Unverified)
        } else if s.eq_ignore_ascii_case("direct_observation") {
            Some(Self::DirectObservation)
        } else if s.eq_ignore_ascii_case("multi_source") {
            Some(Self::MultiSource)
        } else if s.eq_ignore_ascii_case("verified") {
            Some(Self::Verified)
        } else {
            None
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Unverified => "unverified",
            Self::DirectObservation => "direct_observation",
            Self::MultiSource => "multi_source",
            Self::Verified => "verified",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Meta {
    pub version: u8,
    pub kind: MemoryKind,
    pub outcome: Outcome,
    pub proof: ProofLevel,
    pub flags: u8,
}

impl Meta {
    /// Pack into a 16-bit bitfield:
    /// - bits `15..12`: `version` (4 bits)
    /// - bits `11..9` : `kind` (3 bits)
    /// - bits `8..7`  : `outcome` (2 bits)
    /// - bits `6..5`  : `proof` (2 bits)
    /// - bits `4..0`  : `flags` (5 bits)
    pub fn pack(&self) -> u16 {
        let version = (u16::from(self.version) & 0x0F) << 12;
        let kind = (u16::from(self.kind as u8) & 0x07) << 9;
        let outcome = (u16::from(self.outcome as u8) & 0x03) << 7;
        let proof = (u16::from(self.proof as u8) & 0x03) << 5;
        let flags = u16::from(self.flags) & 0x1F;
        version | kind | outcome | proof | flags
    }

    /// Unpack from a 16-bit bitfield. Returns `None` if an enum field holds an invalid value.
    pub fn unpack(raw: u16) -> Option<Self> {
        let version = ((raw >> 12) & 0x0F) as u8;
        let kind = MemoryKind::from_u8(((raw >> 9) & 0x07) as u8)?;
        let outcome = Outcome::from_u8(((raw >> 7) & 0x03) as u8)?;
        let proof = ProofLevel::from_u8(((raw >> 5) & 0x03) as u8)?;
        let flags = (raw & 0x1F) as u8;
        Some(Self {
            version,
            kind,
            outcome,
            proof,
            flags,
        })
    }
}

#[repr(C, align(8))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Atom(pub [u8; 48]);

impl Atom {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        topic: u32,
        subject: u32,
        situation: [u8; 12],
        action: [u8; 8],
        result: [u8; 8],
        meta: Meta,
        source: u16,
        journal_id: u64,
    ) -> Self {
        let mut bytes = [0u8; 48];
        bytes[0..4].copy_from_slice(&topic.to_be_bytes());
        bytes[4..8].copy_from_slice(&subject.to_be_bytes());
        bytes[8..20].copy_from_slice(&situation);
        bytes[20..28].copy_from_slice(&action);
        bytes[28..36].copy_from_slice(&result);
        bytes[36..38].copy_from_slice(&meta.pack().to_be_bytes());
        bytes[38..40].copy_from_slice(&source.to_be_bytes());
        bytes[40..48].copy_from_slice(&journal_id.to_be_bytes());
        Self(bytes)
    }

    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let atom = Self(<[u8; 48]>::try_from(bytes).ok()?);
        let meta = Meta::unpack(atom.meta_raw())?;
        if meta.version != ATOM_VERSION {
            return None;
        }
        Some(atom)
    }

    pub fn as_bytes(&self) -> &[u8; 48] {
        &self.0
    }

    pub fn with_journal_id(mut self, journal_id: u64) -> Self {
        self.0[40..48].copy_from_slice(&journal_id.to_be_bytes());
        self
    }

    pub fn to_hex(&self) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut out = String::with_capacity(96);
        for &b in &self.0 {
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0F) as usize] as char);
        }
        out
    }

    pub fn topic(&self) -> u32 {
        u32::from_be_bytes([self.0[0], self.0[1], self.0[2], self.0[3]])
    }

    pub fn subject(&self) -> u32 {
        u32::from_be_bytes([self.0[4], self.0[5], self.0[6], self.0[7]])
    }

    pub fn situation(&self) -> &[u8; 12] {
        self.0[8..20]
            .try_into()
            .expect("situation slice has length 12")
    }

    pub fn action(&self) -> &[u8; 8] {
        self.0[20..28]
            .try_into()
            .expect("action slice has length 8")
    }

    pub fn result(&self) -> &[u8; 8] {
        self.0[28..36]
            .try_into()
            .expect("result slice has length 8")
    }

    pub fn meta_raw(&self) -> u16 {
        u16::from_be_bytes([self.0[36], self.0[37]])
    }

    pub fn meta(&self) -> Meta {
        let raw = self.meta_raw();
        Meta::unpack(raw).unwrap_or(Meta {
            version: ((raw >> 12) & 0x0F) as u8,
            kind: MemoryKind::Note,
            outcome: Outcome::from_u8(((raw >> 7) & 0x03) as u8).unwrap_or(Outcome::Unknown),
            proof: ProofLevel::from_u8(((raw >> 5) & 0x03) as u8).unwrap_or(ProofLevel::Unverified),
            flags: (raw & 0x1F) as u8,
        })
    }

    pub fn source(&self) -> u16 {
        u16::from_be_bytes([self.0[38], self.0[39]])
    }

    pub fn journal_id(&self) -> u64 {
        u64::from_be_bytes([
            self.0[40], self.0[41], self.0[42], self.0[43], self.0[44], self.0[45], self.0[46],
            self.0[47],
        ])
    }

    #[inline]
    pub fn has_action(&self) -> bool {
        self.action() != &NEUTRAL_ACTION
    }

    #[inline]
    pub fn has_result(&self) -> bool {
        self.result() != &NEUTRAL_RESULT
    }

    #[inline]
    pub fn situation_distance(&self, other: &Self) -> u32 {
        let a = &self.0;
        let b = &other.0;
        let a_lo = u64::from_ne_bytes([a[8], a[9], a[10], a[11], a[12], a[13], a[14], a[15]]);
        let b_lo = u64::from_ne_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]);
        let a_hi = u32::from_ne_bytes([a[16], a[17], a[18], a[19]]);
        let b_hi = u32::from_ne_bytes([b[16], b[17], b[18], b[19]]);
        (a_lo ^ b_lo).count_ones() + (a_hi ^ b_hi).count_ones()
    }

    #[inline]
    pub fn action_distance(&self, other: &Self) -> u32 {
        let a = &self.0;
        let b = &other.0;
        let wa = u64::from_ne_bytes([a[20], a[21], a[22], a[23], a[24], a[25], a[26], a[27]]);
        let wb = u64::from_ne_bytes([b[20], b[21], b[22], b[23], b[24], b[25], b[26], b[27]]);
        (wa ^ wb).count_ones()
    }
}

#[inline]
fn fnv1a_32(bytes: &[u8]) -> u32 {
    let mut hash = FNV32_OFFSET_BASIS;
    for &b in bytes {
        hash ^= u32::from(b);
        hash = hash.wrapping_mul(FNV32_PRIME);
    }
    hash
}

#[inline]
fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash = FNV64_OFFSET_BASIS;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV64_PRIME);
    }
    hash
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Deterministic 32-bit FNV-1a hash for normalized `topic`/`subject` slugs.
/// Returns `0` for empty `""` (reserved for untagged), and maps an exact `0` digest to `1`.
pub fn hash_key_32(normalized: &str) -> u32 {
    if normalized.is_empty() {
        return 0;
    }
    let h = fnv1a_32(normalized.as_bytes());
    if h == 0 { 1 } else { h }
}

/// Deterministic 16-bit origin hash computed by XOR-folding 32-bit FNV-1a, mapping `0` to `1`.
pub fn hash_source_16(origin: &str) -> u16 {
    let h = fnv1a_32(origin.as_bytes());
    let folded = ((h >> 16) ^ (h & 0xFFFF)) as u16;
    if folded == 0 { 1 } else { folded }
}

/// Encode tokens into a 2-bit ternary SimHash band (`00` No, `01` Neutral, `11` Yes).
///
/// The illegal `10` state is never emitted. Empty token slices encode every spot as
/// Neutral (`0b01`, i.e. `0x55` per byte). Non-empty slices accumulate deterministic
/// signed `±1` votes per `(token, spot_index)` and quantize against a `0.5 * sqrt(N)`
/// deadzone so both single-token queries and large token bags retain strong signal.
pub fn encode_ternary_band<const BYTES: usize>(tokens: &[String]) -> [u8; BYTES] {
    if tokens.is_empty() {
        return [0x55; BYTES];
    }

    let token_hashes: Vec<u64> = tokens.iter().map(|t| fnv1a_64(t.as_bytes())).collect();
    let threshold = (tokens.len() as f64).sqrt() * 0.5;

    let mut out = [0u8; BYTES];
    for (byte_idx, slot) in out.iter_mut().enumerate() {
        let mut byte = 0u8;
        for lane in 0..4usize {
            let spot_idx = (byte_idx * 4 + lane) as u64;
            let spot_salt = spot_idx.wrapping_mul(0x9e37_79b9_7f4a_7c15);
            let mut vote = 0i32;
            for &th in &token_hashes {
                let mixed = splitmix64(th ^ spot_salt);
                if (mixed >> 63) == 1 {
                    vote += 1;
                } else {
                    vote -= 1;
                }
            }
            let v = f64::from(vote);
            let code: u8 = if v < -threshold {
                0b00
            } else if v > threshold {
                0b11
            } else {
                0b01
            };
            byte |= code << ((3 - lane) * 2);
        }
        *slot = byte;
    }

    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AtomMask(pub [u64; 6]);

const fn range_mask(start: usize, end: usize) -> AtomMask {
    let mut bytes = [0u8; 48];
    let mut i = start;
    while i < end {
        bytes[i] = 0xFF;
        i += 1;
    }
    AtomMask::from_byte_mask(bytes)
}

impl AtomMask {
    pub const fn from_byte_mask(bytes: [u8; 48]) -> Self {
        let mut words = [0u64; 6];
        let mut i = 0;
        while i < 6 {
            let o = i * 8;
            words[i] = u64::from_ne_bytes([
                bytes[o],
                bytes[o + 1],
                bytes[o + 2],
                bytes[o + 3],
                bytes[o + 4],
                bytes[o + 5],
                bytes[o + 6],
                bytes[o + 7],
            ]);
            i += 1;
        }
        Self(words)
    }

    /// `Situation + Action` ON (`8..28`), `Result` OFF so prior fixes and counterexamples return together.
    pub const fn recall_default() -> Self {
        range_mask(8, 28)
    }

    /// `Topic + Subject + Situation + Action` ON (`0..28`).
    pub const fn with_topic_subject() -> Self {
        range_mask(0, 28)
    }

    /// `Situation` ON (`8..20`).
    pub const fn situation_only() -> Self {
        range_mask(8, 20)
    }

    /// `Situation + Action + Result` ON (`8..36`).
    pub const fn include_result() -> Self {
        range_mask(8, 36)
    }

    /// Build a query mask covering `Situation` (`8..20`), plus `Action` (`20..28`) and/or
    /// `Result` (`28..36`) only when those query bands are populated and enabled.
    pub const fn for_query_bands(include_action: bool, include_result: bool) -> Self {
        let mut bytes = [0u8; 48];
        let mut i = 8;
        while i < 20 {
            bytes[i] = 0xFF;
            i += 1;
        }
        if include_action {
            let mut j = 20;
            while j < 28 {
                bytes[j] = 0xFF;
                j += 1;
            }
        }
        if include_result {
            let mut k = 28;
            while k < 36 {
                bytes[k] = 0xFF;
                k += 1;
            }
        }
        Self::from_byte_mask(bytes)
    }
}

/// Compute masked Hamming distance across all 6 `u64` words of two 48-byte atoms.
#[inline]
pub fn masked_hamming(a: &Atom, b: &Atom, mask: &AtomMask) -> u32 {
    let ab = &a.0;
    let bb = &b.0;
    let mut dist = 0u32;
    let mut i = 0;
    while i < 6 {
        let o = i * 8;
        let wa = u64::from_ne_bytes([
            ab[o],
            ab[o + 1],
            ab[o + 2],
            ab[o + 3],
            ab[o + 4],
            ab[o + 5],
            ab[o + 6],
            ab[o + 7],
        ]);
        let wb = u64::from_ne_bytes([
            bb[o],
            bb[o + 1],
            bb[o + 2],
            bb[o + 3],
            bb[o + 4],
            bb[o + 5],
            bb[o + 6],
            bb[o + 7],
        ]);
        dist += ((wa ^ wb) & mask.0[i]).count_ones();
        i += 1;
    }
    dist
}
