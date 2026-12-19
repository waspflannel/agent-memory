# Cortex Phase 1 (Gear 1), Hybrid `fetch(...)` & Semantic Fallback Implementation Plan

**Status:** Implemented (Phase 1 Gear 1 + Hybrid `fetch(...)` + Phase 1.6 Static Semantic Fallback & 100k 3-Mode Benchmark) · **Date:** December 15, 2026  
**Spec:** [binary-memory.md](binary-memory.md) · **Brief:** [CORTEX.md](CORTEX.md) · **Research Log:** [questions.md](questions.md)

## Goal

Implement the first complete offline, zero-LLM binary memory stack in Rust + Python in the repository root:

1. **48-Byte Memory Atom (`src/atom.rs`)** — deterministic left-to-right broad-to-specific encoding (`Topic → Subject → Situation → Action → Result → Meta → Source → Journal ID`) with 2-bit ternary SimHash (`00 / 01 / 11`) and native XOR + `POPCNT` masked Hamming scoring.
2. **Write & Read Pipeline (`src/compiler.rs`)** — pluggable `Splitter` (default deterministic / zero-model mode), strict Rust `Validator` (shape, enums, slug rules, grounding against `raw_text`, Host vs. LLM trust lock, Strict Reject vs. Soft Abstain), and 48-byte `Compiler`.
3. **Per-Scope Storage & Search Index (`src/index.rs`, Gear 1)** — per-scope append-only RAM `HotBuffer` + `Topic → Subject` sorted immutable blocks (binary search Fast Lane + direct contiguous XOR/`POPCNT` Fuzzy Lane + forgiving `.read()` widening) + 1-bit `Retirement` side-list, 100% rebuildable from SQLite.
4. **Journal Conflict Model (`src/lib.rs`)** — update SQLite directly in place with `event_supersedes(scope, target_event_id, by_event_id)` (`PRIMARY KEY (scope, target_event_id)`) so independent conflicting observations coexist while explicit 1-to-1 and many-to-1 `supersedes` remain strictly atomic and race-safe, and `.recall()` returns all active events.
5. **Python Bindings & Manual Verification (`src/python.rs`, `examples/`)** — expose both the trusted Host `Session` and the quarantined `LlmSession`, plus runnable examples exercising conflicts, masked recall, anti-poisoning, rebuildability, and 100k-atom latency.

**Design rules respected:**
- Engine stays strictly domain-agnostic (zero host-specific concepts in `cortex`).
- No compatibility shims or legacy dual paths — update `src/lib.rs` and `src/python.rs` cleanly in place.
- Zero network or LLM dependencies at runtime; `Cargo.toml` stays compact (`rusqlite`, `model2vec-rs` with `local-only`, and optional `pyo3`).
- Manual verification via runnable scripts/examples (no new automated test suites).

---

## Proposed File Changes

### 1. [NEW] `src/atom.rs` — 48-Byte Memory Atom & Native Masked Hamming

Defines the fixed-width, big-endian, 8-byte-aligned 48-byte atom and all deterministic encoding math.

- **Core types:**
  - `#[repr(C, align(8))] pub struct Atom(pub [u8; 48]);`
  - Byte-slice accessors:
    - `topic(&self) -> u32` (`0..4`)
    - `subject(&self) -> u32` (`4..8`)
    - `situation(&self) -> &[u8; 12]` (`8..20`, 48 ternary spots)
    - `action(&self) -> &[u8; 8]` (`20..28`, 32 ternary spots)
    - `result(&self) -> &[u8; 8]` (`28..36`, 32 ternary spots)
    - `meta(&self) -> Meta` (`36..38`)
    - `source(&self) -> u16` (`38..40`)
    - `journal_id(&self) -> u64` (`40..48`)
  - `pub struct Meta` with explicit bitfield packing/unpacking (`u16` big-endian):
    - `version: u8` (`bits 15..12`, currently `1`)
    - `kind: MemoryKind` (`bits 11..9`: `Observation=0, Fact=1, Experience=2, Rule=3, Exception=4, Question=5, Note=6`)
    - `outcome: Outcome` (`bits 8..7`: `Unknown=0, Worked=1, Failed=2, Partial=3`)
    - `proof: ProofLevel` (`bits 6..5`: `Unverified=0, DirectObservation=1, MultiSource=2, Verified=3`)
    - `flags: u8` (`bits 4..0`: `FLAG_COPIED=1<<4, FLAG_HAS_EXCEPTION=1<<3, FLAG_CONDITIONAL=1<<2, FLAG_PINNED=1<<1, FLAG_UNTAGGED=1<<0`)
- **Deterministic hashing (zero dependencies, cross-machine identical):**
  - `hash_key_32(normalized: &str) -> u32` — 32-bit FNV-1a (mapping exact `0` to `1` so `0` stays exclusively reserved for `untagged`).
  - `hash_source_16(origin: &str) -> u16` — XOR-folded 32-bit FNV-1a (mapping `0` to `1`).
- **2-bit ternary SimHash (`00` No / `01` Neutral / `11` Yes; `10` never emitted):**
  - `encode_ternary_band<const BYTES: usize>(tokens: &[String]) -> [u8; BYTES]`
  - Each token casts deterministic signed votes (`-1` / `+1`) across all `BYTES * 4` spots using splitmix/FNV seeded by `(token, spot_index)`.
  - Quantize each spot with `sqrt(N)` deadzone: `< -T => 0b00`, `[-T, +T] => 0b01`, `> +T => 0b11`. Empty token lists encode all spots to `0b01` (Neutral).
- **Masked Hamming scoring:**
  - `pub struct AtomMask(pub [u64; 6]);` with ergonomic presets:
    - `AtomMask::recall_default()` — `Situation + Action` ON, `Result` OFF (so prior fixes and counterexamples/exceptions return together).
    - `AtomMask::with_topic_subject()`, `AtomMask::situation_only()`, `AtomMask::include_result()`.
  - `pub fn masked_hamming(a: &Atom, b: &Atom, mask: &AtomMask) -> u32` — loads `6 × u64` words and accumulates `((wa ^ wb) & wm).count_ones()`.

---

### 2. [NEW] `src/compiler.rs` — Pluggable Splitter, Rust Validator & 48-Byte Compiler

Implements the strict behavior-enforcement and anti-poisoning gate in front of every write and read.

- **Types:**
  - `pub enum SessionRole { Host, Llm }`
  - `pub struct WriteRequest<'a>`:
    - `event_id: &'a str`
    - `text: &'a str` (required raw full text/payload description)
    - `payload: Option<&'a [u8]>` (optional raw bytes; defaults to `text.as_bytes()`)
    - `topic: Option<&'a str>`, `subject: Option<&'a str>`
    - `situation: Option<&'a str>`, `action: Option<&'a str>`, `result: Option<&'a str>`
    - `kind: Option<MemoryKind>`, `outcome: Option<Outcome>`, `proof: Option<ProofLevel>`
    - `flags: u8`, `supersedes: &'a [&'a str]`
  - `pub struct SplitProposal` + `pub trait MemorySplitter` (pluggable seam for future tiny neural word taggers; carries per-field confidence `Option<f32>` + `converter_version: u8`).
  - `pub struct DeterministicSplitter` — default v0.1 zero-model implementation:
    - If structured fields are given, forwards them directly.
    - If plain text only (`topic == None && subject == None && situation == None`), leaves `topic = None`, `subject = None`, sets `FLAG_UNTAGGED`, and routes normalized tokens + bigrams of `text` into `situation`.
- **Tokenizer & normalizer (`normalize_tokens`):**
  - Lowercase ASCII/UTF-8 word splitting, strip punctuation and tiny English stop words (`the`, `a`, `an`, `on`, `in`, `at`, `of`, `to`, `is`, `are`), emit unigrams + adjacent bigrams (`"atlas"`, `"stands"`, `"north"`, `"most"`, `"ridge"`, `"north_ridge"`), cap at a safe token limit (e.g., 128 tokens) so huge blobs cannot stall writes.
- **Rust Validator (`validate_and_compile`):**
  1. **Trust boundary lock:** If `role == SessionRole::Llm`:
     - Reject non-empty `supersedes` (`ValidationError::UnauthorizedSupersede`).
     - Reject any caller attempt to set `proof != Unverified` or restricted kinds (`Rule`, `Observation`) — or force-cap to `kind = Note`, `proof = Unverified` (strict reject if caller explicitly tried to escalate `proof`).
  2. **Shape checks:**
     - `text` must be non-empty and within size cap (e.g., 64 KiB for text validation; raw binary payloads still allowed via Host byte API).
     - `topic` and `subject` (when present) must be clean normalized slugs (`1..=64` chars, lowercase alphanumeric plus `-`, `_`, `/`, `.` — **no whitespace / full sentences**).
     - Optional host `allowed_topics: Option<&HashSet<String>>` check for `topic`.
  3. **Grounding checks against `text`:**
     - `subject` (normalized) must appear in `text` (token or substring match on normalized tokens).
     - `situation`, `action`, `result` meaningful tokens must ground in `text` (require majority / full overlap so invented/copy-pasted values fail fast).
     - `topic` is a broad category (e.g., `"location"`) and is **exempt** from verbatim presence in `text`.
  4. **Strict Reject vs. Soft Abstain:**
     - Explicit caller-supplied field fails validation → **Strict Reject** (`Err(ValidationError::...)`, 0 bytes written).
     - Pluggable neural splitter returns confidence below threshold on a field → **Soft Abstain** (clear that field to `None` / `0`, set `FLAG_UNTAGGED` if both `topic` and `subject` abstain, compile `text` into `situation`).
  5. **Compile:** Produces the final immutable 48-byte `Atom` stamped with `journal_id` (assigned upon SQLite commit) and `source = hash_source_16(author)`.

---

### 3. [NEW] `src/index.rs` — Per-Scope Storage & Search (Gear 1)

Implements fast append-only writes, instant visibility, sorted neighborhood reads, and retirement tracking.

- **Per-scope isolation:**
  - `ScopeIndex` holds state for **one scope only** (stored in `<db_stem>.<scope_hash>.atoms` sidecar file — strictly derived and disposable; deleted or mismatched version triggers clean rebuild from SQLite).
- **Data structures:**
  - `hot_buffer: Vec<Atom>` — append-only RAM buffer for newly committed atoms; flushed into `sorted_blocks` once `hot_buffer.len() >= FLUSH_THRESHOLD` (default `4096`).
  - `sorted_blocks: Vec<SortedBlock>` — each block holds immutable `Vec<Atom>` sorted lexicographically by bytes `0..8` (`(topic, subject, journal_id)`). Compacted into a single sorted block when block count exceeds a small threshold (e.g., `8`), keeping read fan-out bounded.
  - `retired: HashSet<u64>` (or compact `Vec<u64>` bitset indexed by `journal_id`) — live **Retirement Side-List** loaded from SQLite `event_supersedes` and updated in memory on every supersession.
  - `indexed_through: i64` — highest SQLite commit `position` reflected in this `ScopeIndex` (enables fast incremental catch-up across processes/sessions and exposes indexing freshness).
- **Search execution (`ScopeIndex::search`):**
  - Inputs: `query: &Atom`, `mask: &AtomMask`, `topic_filter: Option<u32>`, `subject_filter: Option<u32>`, `include_retired: bool`, `as_of: Option<u64>`, `kind_filter: Option<MemoryKind>`, `min_proof: Option<ProofLevel>`, `limit: usize`.
  - **Step 1 (Hot Buffer):** Linearly scan `hot_buffer` (always < 4,096 atoms ≈ < 10 µs) applying filters + `masked_hamming`.
  - **Step 2 (Sorted Blocks):**
    - If `topic_filter` is `Some(t)`: **binary search** (`partition_point`) on bytes `0..4` (or `0..8` when `subject_filter` is also `Some(s)`) to isolate the exact contiguous slice in `O(log N)`, then score only that slice with `masked_hamming`.
    - If `topic_filter` is `None`: direct contiguous XOR + `POPCNT` scan over the block (Gear 1; < 0.5 ms at 100k atoms).
  - **Step 3 (Forgiving `.read()` widening):**
    - If `topic_filter` was `Some` and total hits == 0: automatically retry with `topic_filter = None` (keeping `subject_filter` if set, then `Situation`-only if still 0) and report `widened = true` on the result so callers know fallback ran.
  - **Step 4 (Merge & Top-K):** Skip retired `journal_id`s (unless `include_retired` or historical `as_of` predates retirement), sort by `(distance, -proof, -journal_id)`, return top `limit` hits (`journal_id`, `distance`, `meta`, `widened`).
- **Gear 2 readiness:** Keep `SortedBlock` as a clean struct so adding 6-chunk `Situation` jump tables (`[ChunkTable; 6]`) above 100k atoms requires zero changes to `Atom`, `compiler.rs`, or SQLite.

---

### 4. [MODIFY] `src/lib.rs` — Journal Conflict Model & Integrated Store

Updates the SQLite journal in place and wires `atom.rs`, `compiler.rs`, and `index.rs` behind `Session`.

- **SQLite schema changes (in place, no compatibility layer):**
  ```sql
  CREATE TABLE IF NOT EXISTS events (
      position    INTEGER PRIMARY KEY,
      scope       TEXT NOT NULL,
      event_id    TEXT NOT NULL,
      topic       TEXT NOT NULL DEFAULT '',
      subject     TEXT NOT NULL DEFAULT '',
      author      TEXT NOT NULL,
      text        TEXT NOT NULL DEFAULT '',
      payload     BLOB NOT NULL,
      atom        BLOB,
      UNIQUE(scope, event_id)
  ) STRICT;

  CREATE TABLE IF NOT EXISTS event_supersedes (
      scope           TEXT NOT NULL,
      target_event_id TEXT NOT NULL,
      by_event_id     TEXT NOT NULL,
      by_position     INTEGER NOT NULL,
      PRIMARY KEY (scope, target_event_id)
  ) STRICT;

  CREATE INDEX IF NOT EXISTS subject_history ON events(scope, subject, position);
  CREATE INDEX IF NOT EXISTS supersedes_by   ON event_supersedes(scope, by_position);
  ```
  *(Storing the compiled 48-byte `atom` blob optionally alongside the raw row accelerates cold rebuilds while `rebuild_index()` can always recompile from `text`/`topic`/`subject`/fields directly, keeping derived bytes 100% disposable.)*
- **Updated `Error` enum:**
  - `Storage(rusqlite::Error)`
  - `ReusedId`
  - `UnknownTarget { target: String }`
  - `AlreadySuperseded { target: String, by: String }`
  - `Validation(ValidationError)`
- **Updated `Session` API:**
  - `Session::open(path, scope, identity)` (Host role) and `Session::open_llm(path, scope, identity)` (LLM role — locked down).
  - `write(&mut self, req: WriteRequest<'_>) -> Result<i64, Error>`:
    1. Run `Splitter → Validator` (rejects immediately before opening a write tx if invalid!).
    2. Begin `IMMEDIATE` SQLite transaction.
    3. Check idempotency by `(scope, event_id)` (exact match returns original `position`; mismatch returns `Error::ReusedId`).
    4. For every `target` in `req.supersedes`: verify `target` exists in `scope` (`UnknownTarget`) and check `event_supersedes` (`AlreadySuperseded { target, by }`).
    5. Insert into `events`, obtain `position`, stamp `journal_id = position as u64` onto the 48-byte `Atom`, update `atom` column (or insert with pre-allocated position), insert all `event_supersedes` rows, and commit.
    6. Push the 48-byte `Atom` into `ScopeIndex.hot_buffer` and mark any superseded target positions in `ScopeIndex.retired`.
  - `recall(&self, subject: &str, as_of: Option<i64>) -> Result<Vec<Event>, Error>`:
    - Returns **all active (non-retired) events** for `subject` at or before `as_of` (excluding any event superseded by a commit at `by_position <= as_of`).
  - `read(&mut self, query: ReadQuery<'_>) -> Result<Vec<SearchHit>, Error>`:
    - Syncs `ScopeIndex` incrementally if another process committed newer rows (`position > indexed_through`).
    - Compiles query through `Splitter → Validator → Atom`, runs `ScopeIndex::search` (defaulting `Result` masked OFF), and dereferences SQLite `Event` rows for only the top-K hits.
  - `get(&self, event_id: &str) -> Result<Option<Event>, Error>` and `history(&self, subject: &str, as_of: Option<i64>) -> Result<Vec<Event>, Error>` preserved.
  - `rebuild_index(&mut self) -> Result<usize, Error>` — wipes the derived `ScopeIndex` and rebuilds it cleanly from SQLite.

---

### 5. [MODIFY] `src/python.rs` — Python Bindings (`cortex_memory`)

Exposes the updated Rust API cleanly to Python with `py.detach(...)` for GIL-free DB/index work:

- `Session(path, *, scope, identity)` — trusted Host session:
  - `write(event_id, text, *, topic=None, subject=None, situation=None, action=None, result=None, kind=None, outcome=None, proof=None, supersedes=None, payload=None) -> int`
  - `read(text, *, topic=None, subject=None, situation=None, action=None, result=None, mask_result=True, limit=8, as_of=None, min_proof=None) -> list[SearchHit]`
  - `get(event_id) -> Event | None`
  - `recall(subject, *, as_of=None) -> list[Event]`
  - `history(subject, *, as_of=None) -> list[Event]`
  - `rebuild_index() -> int`
- `LlmSession(path, *, scope, identity)` — quarantined untrusted LLM tool surface:
  - `write(event_id, text, *, topic=None, subject=None, situation=None, action=None, result=None) -> int` (no `supersedes`, no `proof`, no `scope` parameter; always capped at `Note` + `Unverified`, strict validation enforced).
  - `read(text, *, topic=None, subject=None, limit=8) -> list[SearchHit]`
- `Event` (frozen pyclass with `position`, `event_id`, `topic`, `subject`, `author`, `text`, `payload`, `supersedes`)
- `SearchHit` (frozen pyclass with `event`, `distance`, `widened`, `kind`, `outcome`, `proof`, `atom_hex`)
- Clean exception mapping: `Validation`, `ReusedId`, `UnknownTarget`, `AlreadySuperseded` → `ValueError`; `Storage` → `RuntimeError`.

---

### 6. [MODIFY / NEW] `examples/` — Runnable Examples & Manual Verification

- **[MODIFY] `examples/handoff.py`** — update to the new `write` / `recall -> list[Event]` contract and demonstrate two coexisting observations + an explicit correction.
- **[NEW] `examples/binary_recall_demo.py`** — end-to-end manual walkthrough + mini benchmark:
  1. **Conflict coexistence + masked recall:** Write `v2 OpenSSL Fix` (`build/cortex`), `v3 OpenSSL Exception` (`build/cortex`), and `Git Merge Rule` (`git_workflow/build-runner`). Query `missing_openssl` with `Result` masked OFF → verify both fix and exception return together while `git_workflow` is skipped by Fast Lane binary search.
  2. **Plain-text untagged write + forgiving read:** `session.write("m1", "atlas stands on the north most ridge")` → read `"where is atlas?"` with a mismatched `topic="geography"` → verify automatic widening finds `"atlas stands on the north most ridge"`.
  3. **Anti-poisoning checks:** Via `LlmSession`, attempt hallucinated `subject="press-b"` on `"atlas stands on the north most ridge"` → verify `ValueError` and 0 bytes written; write valid LLM note → verify `proof == "unverified"` and cannot overshadow or retire Host observations.
  4. **Concurrent supersession race + historical `as_of`:** Two threads race to supersede `"trial-1"` → exactly one commits and the other receives `AlreadySuperseded`; `recall(subject, as_of=1)` still recovers the original record.
  5. **Disposable index rebuild:** Delete/clear derived index → call `rebuild_index()` → verify identical search results.
  6. **Gear 1 latency check (100,000 synthetic 48-byte atoms):** Print build time, Fast-Lane binary search p95, and Fuzzy contiguous scan p95.

---

### 7. [IMPLEMENTED] Phase 1.5 — Hybrid `fetch(...)` & Experiment 06 100k Benchmark

Extends Phase 1 (Gear 1) with decision-ready hybrid retrieval and the deterministic 5-slice 100k Experiment 06 evaluation harness, using the exact same 48-byte atom layout and zero new dependencies.

- **`FetchQuery` (`src/compiler.rs`, re-exported from `src/lib.rs`):**
  - Fields: `text`, `topic`, `subject`, `situation`, `action`, `max_results` (default `6`), `max_chars` (default `1600`), `snippet_chars` (default `240`), `as_of`, `kind_filter`, `min_proof`, `include_retired`.
  - Compiled via `validate_and_compile_fetch(...)`, which preserves `has_situation` / `has_action` flags and enforces the same slug/shape validation as `ReadQuery`.
- **`FetchConfig::DEFAULT` tuned parameters (`src/index.rs`):**
  - Band weighting & actionless penalty: `w_situation = 1`, `w_action = 1`, `no_action_penalty = 16`.
  - Anchor penalties: `topic_untagged_penalty = 8`, `topic_mismatch_penalty = 15`, `subject_untagged_penalty = 12`, `subject_mismatch_penalty = 25`.
  - Tier thresholds: `strong_s_max = 64`, `strong_a_max = 60`, `strong_unanchored_s_max = 42`, `partial_a_strong = 56`, `partial_s_with_action_max = 74`, `partial_subject_s_max = 70`, `partial_a_veto = 70`.
  - Stage-1 matched-anchor fixed `band_dist` cutoffs: `fixed_max_subject = 72` (dual-anchor `topic_exact && subject_exact`), `fixed_max_topic_single = 55` / `fixed_max_topic_dual = 67` (single-anchor `topic_exact` or `subject_exact`), `fixed_max_fuzzy_single = 43` / `fixed_max_fuzzy_dual = 60` (zero-anchor).
  - Stage-3 relative cutoff, pairing & tie-break band: `rel_delta = 18`, `same_action_max_bits = 12`, `dist_band_width = 6`.
- **`ScopeIndex::fetch` (`src/index.rs`):**
  - Active-spot chance-floor ternary normalization (`bits / (spots - mutual_neutral)`) with branchless `neutral_lanes` bitops and a division-free Stage-1 pre-filter.
  - Fast-Lane `Topic -> Subject` binary search with single-pass widening only when zero host-trusted (`proof >= DirectObservation`) `Strong` hits are found.
  - Stage-2 in-RAM origin dedup by `(topic, subject, situation, action, outcome, is_exception)` counting distinct trust-matched non-`FLAG_COPIED` `source` (`u16`) hashes into `support`.
  - Stage-3 trust-anchored relative cutoff (`best_trusted + rel_delta`), trust-guarded rule/exception & opposing-outcome sibling co-location and rescue (`paired_with`), trust-first ordering (`fetch_primary_cmp`), and 3-rule conflict detection (`has_fetch_conflict`, ignoring `Unverified` notes whenever host-trusted hits exist).
- **`Session::fetch`, `PartBreakdown`, `FetchHit`, `FetchResponse` (`src/lib.rs` & `src/python.rs`):**
  - Hydrates only winning index hits from SQLite, clips UTF-8 snippets to `snippet_chars`, packs `(primary, pinned_children)` atomically under `(max_results, max_chars)` — clipping overflow children down to remaining budget when `>= 80` chars or recording their IDs in `primary.exception_ids` for `get(event_id)` zoom — and recomputes `status` over the packed groups plus overflowed `exception_ids`.
  - Exposed in Python on both `Session.fetch(...)` and `LlmSession.fetch(...)` (alongside `LlmSession.get(event_id)`), returning frozen `FetchResponse` / `FetchHit` / `PartBreakdown` pyclasses (`PartBreakdown.action_bits` is `Option<u8>` / `int | None`).
- **`benchmark_fetch(count=100_000, slice_queries=100)` (`src/index.rs` & `src/python.rs`):**
  - Deterministic 5-slice 100k Experiment 06 benchmark returning build time, fast-lane/fuzzy p95 latency, paraphrase anchored/widened/overall recall & top-1, OOV false-positive and `no_match` rates, wrong-action top-1, actionless `Fact` retention, rule+exception pairing, `FLAG_COPIED` support accuracy, conflict detection, busy-subject mean hits, and LLM shadow / fake-conflict error rates (results recorded in [questions.md](questions.md)).
- **Scenario 7 in `examples/binary_recall_demo.py`:**
  - Verifies `fetch(...)` end-to-end: conflict pairing (`status == "conflicted"`, `openssl-exc-v3` paired with `openssl-fix-v2`), origin dedup `support` increment across distinct hosts vs. repeat writes, anti-poisoning (`Unverified` LLM note neither outranks host `verified` rule nor flips status to `"conflicted"`), `no_match` abstention on an unrelated query, and clipped-snippet `get(event_id)` zoom.

---

### 8. [IMPLEMENTED] Phase 1.6 — Meaning-Based Semantic Fallback (`potion-base-8M` + `CRTXSEM1` `.sem` Sidecar)

Adds an offline, static-embedding semantic fallback behind `FetchMode::HybridFallback` while leaving the 48-byte `Atom`, SQLite schema, `MemorySplitter`, Rust Validator, and `SortedBlock` layout completely unchanged.

- **Build & local dependency configuration:**
  - **`.cargo/config.toml`:** Enables `rustflags = ["-C", "target-cpu=native"]` on `x86_64-pc-windows-msvc` and `x86_64-unknown-linux-gnu` so XOR + `POPCNT` and static embedding vector ops use native CPU instructions.
  - **`Cargo.toml`:** Adds `model2vec-rs = { version = "0.6.1", default-features = false, features = ["fancy-regex", "local-only"] }` — strictly offline local loading with zero Hugging Face Hub network code compiled in.
  - **`scripts/fetch_model.py`:** One-time setup script that downloads and SHA-256-verifies `minishlab/potion-base-8M` (`config.json`, `tokenizer.json`, `model.safetensors`) into `models/potion-base-8M/`. At runtime, `SemanticEncoder::resolve_default_model_dir` resolves `CORTEX_MODEL_DIR` or local `models/potion-base-8M/` with zero network or LLM calls.
- **`src/semantic.rs` — Static Encoder & `CRTXSEM1` `.sem` Sidecar:**
  - `SemanticEncoder`: Process-wide `OnceLock<Arc<SemanticEncoder>>` loading `StaticModel::from_bytes(...)` (~`29.5 MiB` shared across sessions) and stamping `model_id = "<dir_name>:<fnv64>"` (e.g. `potion-base-8M:e48eafe94e4dedab`). Exposes `embed_text`, `embed_bands` (`0.80 µs` mean / `1.40 µs` p95 per write), and batched `embed_batch` (`39.70 ms` for `103,900` memories).
  - `SemanticBands` (`#[repr(C, align(8))]`, `64 B`: `situation: [u64; 4]`, `action: [u64; 4]`): 256+256 sign-binarised bands via `binarise_sign_256` with an all-zero `[UNK]` vector guard (`None` on all-`0.0` or non-256 vectors), `hamming_256`, and `norm_semantic_bits` (`128` orthogonal bits → `100` distance / `0%` similarity).
  - `SemanticIndex`: Per-scope `<db>.<scope_hash>.sem` sidecar with `CRTXSEM1` header (`26 B` fixed + UTF-8 `model_id`), packed `73 B` records (`journal_id`, `flags`, `situation`, `action`), `O(1)` `slot_by_jid` direct lookup, atomic write-and-rename persistence, and automatic 1-pass SQLite backfill whenever the `.sem` file is missing, corrupt, or stamped with a different `model_id` (plus full wipe/rebuild in `rebuild_index()`).
- **`src/bench_vocab.rs` — Domain-Clustered Real-English Evaluation Vocabulary:**
  - Replaces synthetic placeholder tokens with `STORE_VOCAB` (`256` real English engineering words partitioned into `8 × 32` coherent `DOMAIN_CLUSTERS`), 1:1 `SYNONYM_MAP` (`256` zero-overlap 1–2 word paraphrases), and `OOV_VOCAB` (`128` unrelated domain words).
  - Enforces `assert_bench_vocab_invariants()` on startup: zero Cortex stop words, exact `DOMAIN_CLUSTERS` partition equality, zero token overlap, and zero 4-character prefix overlap across `STORE_VOCAB`, `SYNONYM_MAP`, and `OOV_VOCAB`.
- **`FetchConfig::DEFAULT` tuned `sem_*` constants & pipeline (`src/index.rs`):**
  - Default mode: `FetchMode::HybridFallback` (lazy semantic pass runs **only** when lexical `fetch` returns `no_match`).
  - Matched-anchor cutoffs: `sem_fixed_max_subject = 73`, `sem_fixed_max_topic_single = 54`, `sem_fixed_max_topic_dual = 73`, `sem_fixed_max_fuzzy_single = 54`, `sem_fixed_max_fuzzy_dual = 70`.
  - Fast-lane widening gates: `sem_fast_lane_s_max = 56`, `sem_fast_lane_a_max = 56`.
  - Tiering & wrong-action veto (hard `MatchTier::Partial` ceiling; never `"strong"`): `sem_partial_s_max = 62`, `sem_partial_a_strong = 60`, `sem_partial_s_with_action_max = 72`, `sem_partial_subject_s_max = 70`, `sem_partial_a_veto = 64`.
  - Actionless penalty, relative cutoff & pairing: `sem_no_action_penalty = 36`, `sem_rel_delta = 22`, `sem_same_action_max_bits = 52`.
- **API & Python bindings (`src/lib.rs` & `src/python.rs`):**
  - `FetchHit.match_kind`: `"lexical"` or `"semantic"` (backed by `MatchKind`).
  - `PartBreakdown`: widened `situation_bits: u16` and `action_bits: Option<u16>` (from `u8`) to report both lexical ternary bit distances and 256-bit semantic Hamming distances.
  - `Session.semantic_sidecar_path` and `Session.semantic_model_id` getters exposed in Rust and Python.
  - `benchmark_fetch_modes(count=100_000, slice_queries=100, seed=None)`: runs the 6-slice 100k harness across `LexicalOnly`, `HybridFallback`, and `SemanticOnly` plus the cutoff sweep (`delta = -12..+100`), alongside the updated 6-slice `benchmark_fetch`.
- **Scenario 8 in `examples/binary_recall_demo.py`:**
  - Exercises zero-overlap natural (`freezing winter ice storm` / `switch battery power voltage` ↔ `subzero snowy frost blizzard` / `toggle electrical current energy`) and technical (`database deadlock froze concurrent transaction` ↔ `storage mutual freeze halted parallel query`) synonym fallback, wrong-action trap demotion, `"lexical"`/`"strong"` preservation on lexical hits, `"no_match"` abstention on OOV queries, `.sem` deletion backfill on reopen, and automatic `.sem` rebuild when the header `model_id` mismatches.
- **Future custom model distillation (drop-in swap):**
  - Because `SemanticEncoder` loads any 256-dim `model2vec` safetensors directory (`config.json`, `tokenizer.json`, `model.safetensors`) and stamps its content hash into `CRTXSEM1.model_id`, a future custom Colab `model2vec` / `tokenlearn` distillation (for example from `EmbeddingGemma` or Apache/MIT teacher encoders tuned on domain paraphrases) drops straight into `models/<name>/` (or `CORTEX_MODEL_DIR`). Existing stores detect the new `model_id` on open and automatically rebuild `.sem` in one pass with zero Rust, Python, or SQLite changes.

---

## Verification Plan (Manual)

From the repository root:

```powershell
# 0. Fetch & SHA-256-verify local potion-base-8M weights (once)
python scripts\fetch_model.py

# 1. Pure Rust compile check (zero warnings)
cargo build --locked

# 2. Build & install Python extension into local .venv
.\.venv\Scripts\python.exe -m pip install --no-build-isolation .

# 3. Run updated handoff example twice against a fresh SQLite store
.\.venv\Scripts\python.exe examples\handoff.py local-data\handoff-v2.sqlite
.\.venv\Scripts\python.exe examples\handoff.py local-data\handoff-v2.sqlite

# 4. Run full binary recall, hybrid fetch, semantic fallback, conflict, anti-poisoning & 100k latency walkthrough
.\.venv\Scripts\python.exe examples\binary_recall_demo.py local-data\binary-demo.sqlite
```

Success criteria (verified in [questions.md](questions.md)):
- Zero Rust compiler warnings or errors.
- `scripts/fetch_model.py` verifies all three local `potion-base-8M` files and runtime runs offline with zero network calls.
- All 8 scenarios in `binary_recall_demo.py` pass and print expected results (including Scenario 8 zero-overlap synonym fallback, wrong-action veto, OOV abstention, and `.sem` backfill / `model_id` rebuild).
- 100k-atom `benchmark_gear1`, `benchmark_fetch`, and `benchmark_fetch_modes` measure well under 5 ms p95 on local CPU (`0.001 ms` fast-lane, `0.74 ms` fuzzy scan, `~3 µs` query embed), with `0.0%` added semantic OOV FP, `0.0%` wrong-action top-1, `100.0%` rule+exception pairing, and `0.0%` LLM shadow/fake-conflict errors.
- Record observed numbers and any limitations in [questions.md](questions.md).

---

## Deferred to Next Phases (Explicit Non-Goals for Phase 1)

- **Gear 2 (6-chunk bit-split Multi-Index Hashing jump tables):** add once real workloads cross ~100k atoms/scope (drops into `src/index.rs` with zero changes to `Atom` or SQLite).
- **Tiny Neural Word Tagger:** train & plug behind `MemorySplitter` and benchmark against `DeterministicSplitter` in Experiment 06.
- **Portable `.cortex` snapshot export/merge:** Experiment 08, once live journal + atom round-trips are proven.
