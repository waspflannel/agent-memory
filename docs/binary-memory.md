# Cortex Binary Memory & Write Pipeline Specification

**Design record · December 14, 2026 · Locked for implementation**

This document captures the locked-in design for Cortex's compact binary memory representation and its write/read compilation pipeline (`Splitter → Rust Validator → 48-Byte Compiler`). It sits alongside the [architecture brief](CORTEX.md) and the [research log](questions.md).

**Core invariant:** The SQLite event journal remains the sole authoritative source of truth (exact untouched payload bytes, scope, origin, commit order). Every 48-byte Memory Atom is a **derived, disposable, rebuildable** search record.

---

## 1. The 48-Byte Memory Atom (384 Bits)

Memories are compiled into a fixed-width **48-byte** record ordered strictly **left-to-right, broad-to-specific** so sorting or bucketing by the leading bytes physically places related memories (observations, rules, failures, exceptions) right next to each other.

```text
Bytes:  0..4     4..8       8..20        20..28     28..36     36..38   38..40   40..48
       [ Topic ][ Subject ][ Situation ][ Action  ][ Result  ][ Meta  ][Source ][Journal ID]
         4 B       4 B        12 B         8 B        8 B       2 B      2 B       8 B
```

### Band Specification

| Band | Bytes | Size | Encoding (Zero AI, Deterministic) | Role |
|---|---|---|---|---|
| **Topic** | `0..4` | 4 B (32 b) | Deterministic 32-bit hash (4.29B space; `0` = untagged) | Coarse category (`build`, `location`, `git_workflow`, …). Fast-lane grouping on disk; skips unrelated neighborhoods immediately. |
| **Subject** | `4..8` | 4 B (32 b) | Deterministic 32-bit hash (4.29B space; `0` = untagged) | Specific entity/project (`cortex`, `atlas`, `press-b`, …). Narrows inside `Topic` so observations, rules, and exceptions about one thing sit together. |
| **Situation** | `8..20` | 12 B (96 b) | **48 three-level spots** (`00` No / `01` Neutral / `11` Yes) via voting (ternary SimHash) | Fuzzy similarity on state, conditions, or untagged plain text. Never saturates to all `1`s even on large memories. |
| **Action** | `20..28` | 8 B (64 b) | **32 three-level spots** via voting | Fuzzy similarity on what was attempted or intended. |
| **Result** | `28..36` | 8 B (64 b) | **32 three-level spots** via voting | Fuzzy similarity on outcome — **masked OFF by default during recall** so both prior successes and counterexamples/exceptions return together. |
| **Meta** | `36..38` | 2 B (16 b) | Exact packed bitfields (`version`, `kind`, `outcome`, `proof`, `flags`) | Zero-disk-read filtering and trust/kind inspection before loading SQLite rows. |
| **Source** | `38..40` | 2 B (16 b) | 16-bit origin/ancestry hash | Distinguishes independent witnesses from repeated copies of one inherited checkpoint. |
| **Journal ID** | `40..48` | 8 B (64 b) | `u64` exact commit `position` in SQLite | Points straight back to the authoritative event for exact quantities, full text, and provenance. |

### `Meta` Bitfield Packing (Bytes `36..38`, 16 Bits)

| Bits | Width | Field | Values |
|---|---|---|---|
| `15..12` | 4 b | `version` | Encoding/schema ID (`1` = v1 atom). Prevents comparing incompatible bit layouts. |
| `11..9` | 3 b | `kind` | `0` observation · `1` fact/claim · `2` experience · `3` rule/procedure · `4` exception · `5` question · `6` note/proposal |
| `8..7` | 2 b | `outcome` | `0` unknown · `1` worked · `2` failed · `3` partial |
| `6..5` | 2 b | `proof` | `0` unverified/guess · `1` direct observation (seen once) · `2` multi-source independent · `3` verified rule |
| `4..0` | 5 b | `flags` | `b4` copied/derived · `b3` has-exception · `b2` conditional · `b1` pinned · `b0` untagged (plain-text fallback) |

### Why 2-Bit Ternary (`00 / 01 / 11`) Uses Native Hamming Distance

Each similarity spot uses 2 bits with **three legal states** (`10` is disallowed):
- `00` = **Strongly No** (negative vote consensus)
- `01` = **Neutral / Weak** (vote near zero or band empty)
- `11` = **Strongly Yes** (positive vote consensus)

Because `00`, `01`, `11` form a 2-bit thermometer code, plain hardware `XOR` + `POPCNT` computes exact ternary distance across 4 spots per byte with zero subtraction or floats:
- `popcnt(00 ^ 01) = 1` (strong vs. neutral = mild gap)
- `popcnt(01 ^ 11) = 1` (neutral vs. strong = mild gap)
- `popcnt(00 ^ 11) = 2` (strong opposite = **double penalty**)

### Core Storage Properties

- **100% offline & cross-machine deterministic:** no AI model and no shared symbol dictionary required to compute identical 48-byte atoms on separate machines.
- **Compact:** 1 million self-contained memories = **48 MB** (6 × `u64` words per atom).
- **Immutable once written:** atoms are never edited or relocated in place. Superseded/retired memories are marked in a compact live side-list, keeping writes append-only and historical `as_of` queries intact.
- **Two-lane recall:** exact `Topic → Subject` prefix narrowing when known, plus masked fuzzy fallback (zeroing `Topic` and/or `Subject`) when wording differs or cross-domain recall is needed.

---

## 2. Write Pipeline: `Splitter → Rust Validator → 48-Byte Compiler`

Real-world inputs range from structured host telemetry to messy plain English (e.g., `memory.write("atlas stands on the north most ridge")`) to LLM tool calls. Every write flows through one strict, pluggable pipeline while the raw untouched text/bytes always persist directly to SQLite:

```text
Input (raw text + optional fields)
  ├──► SQLite Journal (authoritative untouched bytes + provenance)
  └──► [ Pluggable Splitter ] ──► [ Rust Validator (< 5 µs) ] ──► [ 48-Byte Compiler ] ──► 48-byte Atom
```

### Three Pluggable Splitter Modes

1. **Deterministic / No-Model Default (ships in v0.1, zero dependencies):**
   - Uses explicit structured fields passed by the host (`topic`, `subject`, `situation`, `action`, `result`).
   - For untagged plain text with no fields (`memory.write("atlas stands on the north most ridge")`), sets `Topic = 0`, `Subject = 0`, flips `Meta.flags.untagged = 1`, tokenizes/normalizes words + bigrams, and compiles them directly into `Situation`.
2. **Caller / LLM Dual-Input (`text` + structured params):**
   - When an LLM calls `.write(text=..., topic=..., subject=..., situation=..., action=..., result=...)`, Cortex leverages the LLM's comprehension at **zero extra model round-trips** and immediately cross-checks every extracted param against `text` in the Rust Validator.
3. **Optional Tiny Neural Word Tagger (future plug-in, ~1–3 ms CPU):**
   - A lightweight local sequence tagger (BIO span tagging + small `Topic`/`Kind` heads, a few MB) labels existing tokens in plain text:
     ```text
     Input:   "atlas    stands    on   the   north       most        ridge"
     Labels:  [SUBJECT] [ACTION]  [-]  [-]   [SITUATION] [SITUATION] [SITUATION]
     Heads:   Topic = "location" (0.94), Kind = "observation"
     ```
   - Because it only tags tokens already present in the input sentence, it **structurally cannot hallucinate words outside `text`**.
   - Must earn its place against the zero-model baseline in Experiment 06 ([questions.md](questions.md)).

### Five Behavior Enforcement & Anti-Poisoning Rules (Enforced in Rust)

1. **Host owns trust & scope — LLMs cannot self-promote:**
   - The host session controls `scope` and `proof`. Host-observed outcomes receive `proof = direct_observation`.
   - Any LLM tool write is automatically locked to `kind = note`, `outcome = unknown`, `proof = unverified`, and `flags = 0`. Attempts by an LLM to set `proof != unverified`, `kind != note`, `outcome != unknown`, custom flags, switch `scope`, or pass `supersedes` are rejected.
2. **Strict Rust Validator in front of every write:**
   - **Shape check:** `text` must be non-empty and bounded; `topic`/`subject` (when present) must be short normalized identifiers (lowercase slug, no full sentences); `kind`/`outcome`/`proof` must be valid enum values.
   - **Grounding check against `text`:** `subject`, `situation`, `action`, and `result` tokens must actually appear (normalized) in `text`.
   - **Topic category exception:** `topic` (e.g., `"location"`, `"build"`) is a broad category and does not need to appear verbatim in `text`; it is validated for clean slug shape (and optionally checked against a host-supplied topic allowlist).
3. **Strict Reject vs. Soft Abstain:**
   - **Explicit caller mismatch → Strict reject:** if a caller/LLM passes an ungrounded or malformed param (e.g., `subject="press-b"` on `"atlas stands on the north most ridge"`), Cortex writes **0 bytes** and returns a concise 1-line error so the caller can fix its call.
   - **Low-confidence neural splitter → Soft abstain:** if an optional neural splitter is unsure about a tag/topic (below confidence threshold), Cortex sets that slot to `0` (`untagged`) and compiles the full text into `Situation` so valid writes never fail on unusual phrasing.
4. **Neural converters never touch raw bits or storage directly:**
   - Any neural splitter only proposes structured fields into the exact same Rust Validator and is stamped with `converter_version`.
   - Because SQLite always preserves the untouched raw sentence, fixing or upgrading a converter lets Cortex recompile all 48-byte atoms cleanly with zero history loss.
5. **Split API surface & append-only history:**
   - **Host API (trusted code):** full structured capture (`write`, `supersedes`, `fetch`, `read`, `get`, `recall`, `history`, `rebuild_index`).
   - **LLM Tool API (untrusted caller):** narrow surface (`fetch(...)`, `read(...)`, `get(event_id)`, and quarantined `write(...)`).
   - All writes are append-only — a bad LLM note can never erase or overwrite a host observation; competing records stay visible with their `proof` and `source`.

### Forgiving `.read()` & `.fetch()` Widening

When a caller queries with a `topic` guess (e.g., `topic="geography", subject="atlas"` for `"where is atlas?"`):
1. Validator checks `topic` and `subject` (when provided) are clean normalized slugs.
2. Fast lane queries `Topic + Subject` first.
3. For low-level `read(...)`, if the fast lane returns **zero hits**, Cortex drops the `Topic` mask and widens to `Subject + Situation` (and then `Situation`-only if needed). For hybrid `fetch(...)`, widening runs in a single pass over non-fast-lane atoms whenever the fast lane yields **zero host-trusted (`proof >= DirectObservation`) `Strong` hits** (see Section 5).

---

## 3. Storage & Search Architecture (`Hot Buffer + Sorted Blocks + Bit-Split Jump`)

Every `scope` owns its own isolated binary blocks and retirement side-list — private scopes and shared scopes never share memory pages or index files.

### Two-Layer Storage (Instant Visibility + Physical Locality)

```text
.write() ──► [ Hot Buffer (RAM, append-only) ]  ◄── immediately readable (< 10 µs scan)
                        │
             (background flush when full, e.g. ~4,000 atoms)
                        ▼
             [ Sorted Immutable Block(s) (per scope, disk / mmap) ]
               • Sorted lexicographically by bytes 0..8 (Topic → Subject)
               • Optional 6-chunk Situation jump tables at scale (Gear 2)
               • Compact Retirement Side-List (1 bit per slot; skipped on current reads, kept for as_of)
```

- **Fast writes:** `.write()` appends the 48-byte atom to the small in-RAM Hot Buffer after SQLite commit — zero global locking, zero sorting on the write path, immediate `min_commit` visibility.
- **Immutability:** Flushed sorted blocks are immutable; supersession or retirement flips a single bit in the scope's compact Retirement Side-List rather than rewriting or relocating atoms.

### Two-Lane Search

1. **Fast Lane — Binary Search on `Topic → Subject` (bytes `0..8`):**
   - Because blocks are sorted by leading bytes `0..8`, a query with known `Topic` (and optionally `Subject`) runs binary search directly into the matching neighborhood (~20 hops across 1,000,000 atoms), then runs masked XOR + `POPCNT` only over that slice.
2. **Fuzzy Lane — Split-the-Bits Jump (Multi-Index Hashing over `Situation`):**
   - When `Topic` and `Subject` are unknown or omitted (e.g., `memory.read("where is atlas?")`), `Situation` (12 bytes = 96 bits) is split into **6 chunks of 2 bytes (16 bits)** each.
   - **Pigeonhole guarantee:** Any memory within 5 bit differences across all 96 bits *must* match identically on at least 1 of the 6 chunks.
   - Looking up the query's 6 chunks in 6 small chunk jump-tables pulls only candidate atoms that share at least one exact chunk, then scores those candidates with full 48-byte masked XOR + `POPCNT`.

### Query Execution Flow

Every `.read()` executes the same deterministic path:
1. Scan the small in-RAM **Hot Buffer** (ensuring newly committed writes are never missed).
2. Query the scope's **Sorted Immutable Block(s)** via Binary Search (Fast Lane) or Bit-Split Chunk Jump / Direct Scan (Fuzzy Lane).
3. Filter out retired slots via the **Retirement Side-List** (unless executing a historical `as_of` query).
4. Merge top-K candidates and dereference their `u64` **Journal ID** (bytes `40..48`) in SQLite to return exact payloads, quantities, exceptions, and provenance.

### Two-Gear Rollout (Same 48-Byte Format, Zero Rewrite)

- **Gear 1 (initial build, 0 – ~100k atoms per scope):** Per-scope `Hot Buffer` + `Topic → Subject` Sorted Blocks (binary search) + direct contiguous XOR + `POPCNT` scan for fuzzy queries (100k × 48 B = 4.8 MB scans in < 0.5 ms).
- **Gear 2 (auto-enabled at scale, 100k – 100M+ atoms):** Adds the **6-chunk bit-split jump tables** alongside the exact same sorted 48-byte blocks so fuzzy cross-topic queries stay under 5 ms p95 at multi-million scale.

---

## 4. Journal Conflict Model (Coexisting Observations vs. Supersession)

Experiment 01 showed that forcing every `subject` into a single linear `supersedes` chain prevents independent conflicting observations from coexisting. Cortex separates **adding a new observation** from **replacing an existing one**.

### Three Write Semantics

```text
1. Independent observations (supersedes = []):
   scout    ──► "v2 worked with openssl"   [ACTIVE]
   reviewer ──► "v3 failed with openssl"   [ACTIVE]
   → Both commit cleanly and sit side-by-side on the same subject.

2. Explicit correction (supersedes = ["trial-1"]):
   reviewer ──► replaces "trial-1" with "3 units needed"
   → "trial-1" retires atomically; new event is [ACTIVE].
   → A concurrent writer racing to supersede "trial-1" gets AlreadySuperseded.

3. Conflict resolution (supersedes = ["obs-1", "obs-2"]):
   host     ──► replaces both conflicting claims with one verified rule
   → All listed target IDs retire atomically in a single transaction.
```

### SQLite Schema, Claim Origins & Migration

- **Session & write API contract:**
  - `Session(path, *, scope, identity, origin_id=None, lineage_id=None)` and `LlmSession(path, *, scope, identity, origin_id=None, lineage_id=None)` accept optional `origin_id` (agent identity; defaults to `identity` when omitted or empty) and `lineage_id` (checkpoint/clone lineage; `None` when independent). Both expose read-only `.origin_id` and `.lineage_id` properties (Rust: `Session::open_with_origin`, `Session::open_llm_with_origin`, `origin_id()`, `lineage_id()`, `effective_origin()`).
  - `Session.write(..., valid_from=None, valid_until=None)` accepts an optional half-open validity interval `[valid_from, valid_until)` (`i64`; `None` = unbounded, `valid_from == valid_until` = exact instant; `valid_until < valid_from` is rejected with `ValueError` / `ValidationError::InvalidValidityInterval`).
  - `Event` and `FetchHit` expose `origin_id`, `lineage_id`, `valid_from`, and `valid_until`.
- **`events` table** remains strictly append-only with every raw accepted payload, `scope`, `event_id`, `subject`, `author` (session identity), `origin_id` (agent identity, defaulting to `author`), `lineage_id` (optional checkpoint/clone lineage, `''` when independent), optional half-open validity interval (`valid_from`, `valid_until`, `NULL` = unbounded), and commit `position`.
- **Effective origin resolution:** An event's independent origin key is `lineage_id` when non-empty, otherwise `origin_id` when non-empty, otherwise `author`. The 48-byte atom's `Source` field (`bytes 38..40`) hashes this effective origin (`hash_source_16`), so workers cloned from a shared checkpoint collapse to one origin while independent origins stay distinct.
- **In-place migration for existing DBs:** When opening a journal created before claim origins were added, `Session::open` checks `PRAGMA table_info(events)` inside an `IMMEDIATE` transaction and runs idempotent `ALTER TABLE events ADD COLUMN` statements for any missing columns:
  ```sql
  ALTER TABLE events ADD COLUMN origin_id   TEXT NOT NULL DEFAULT '';
  ALTER TABLE events ADD COLUMN lineage_id  TEXT NOT NULL DEFAULT '';
  ALTER TABLE events ADD COLUMN valid_from  INTEGER;
  ALTER TABLE events ADD COLUMN valid_until INTEGER;
  CREATE INDEX IF NOT EXISTS scope_validity
      ON events(scope, position)
      WHERE valid_from IS NOT NULL OR valid_until IS NOT NULL;
  ```
  Legacy rows have `origin_id = ''`, `lineage_id = ''`, `valid_from = NULL`, `valid_until = NULL`, so their effective origin falls back to `author` (matching existing `.atoms` sidecars with zero forced rebuild) and their validity interval stays unbounded.
- **`event_supersedes(scope, target_event_id, by_event_id)` link table** with **`PRIMARY KEY (scope, target_event_id)`**:
  - Empty `supersedes` list → new independent observation, always permitted (subject to `event_id` idempotency).
  - Non-empty `supersedes` list → inside one `IMMEDIATE` transaction, SQLite verifies every `target_event_id` exists in the same `scope` (else `UnknownTarget`) and inserts into `event_supersedes` (if any target is already superseded, the primary key rejects the stale update with `AlreadySuperseded { target, by }`).
- **Retirement Side-List sync:** Whenever `target_event_id` is superseded in SQLite, Cortex flips its 1-bit retired flag in the scope's derived **Retirement Side-List** — never mutating or relocating the immutable 48-byte atom.
- **Active `.recall()` returns a set, not one row:** `.recall(subject, as_of)` returns **all active (non-retired) events** visible through `as_of`:
  - A corrected single fact returns `[new_fact]` at present and `[old_fact]` at the earlier `as_of`.
  - Conflicting independent observations return `[obs_1, obs_2]` together with their `proof` and `source` so disagreements stay visible instead of silently hiding behind the latest write.
- **Trust boundary:** Only trusted **Host** sessions may submit `supersedes`. Untrusted **LLM** tool sessions can only append quarantined `unverified` notes and can never retire host observations.

---

## 5. Decision-Ready Hybrid Retrieval: `fetch(...)` vs. Raw `read(...)`

Raw `read(...)` is a low-level top-K masked Hamming probe over 48-byte atoms: it always returns up to `limit` nearest neighbors, even when nothing in the store is relevant, and leaves deduplication, conflict detection, trust separation, and context budgeting to the caller.

`fetch(...)` builds a deterministic, zero-LLM, **3-stage hybrid retrieval pipeline** directly on the same 48-byte atom index (`ScopeIndex::fetch` + `Session::fetch`) so callers receive a decision-ready `FetchResponse` (`status`, tiered/deduped `hits`, pinned exceptions, and character-budgeted snippets with `get(event_id)` zoom).

### Active-Spot Chance-Floor Ternary Normalization

In a 2-bit ternary band (`00` No / `01` Neutral / `11` Yes), short 3–6 token atoms leave 45–62% of spots in the neutral `01` state. Dividing raw XOR bit counts by the fixed band width (`SITUATION_SPOTS = 48`, `ACTION_SPOTS = 32`) treats mutual neutral lanes `(01 ^ 01 == 0)` as exact matches, pulling random unrelated pairs down to distance `35–46` and causing severe false positives on out-of-vocabulary queries.

`fetch(...)` excludes mutual neutral lanes using branchless bit operations (`neutral_lanes(w) = (w & 0x5555…) & !(w >> 1)`):

```text
active_spots = spots - popcnt(neutral_lanes(atom_band) & neutral_lanes(query_band))
norm(bits, active_spots) = round(min(bits, active_spots) * 100 / active_spots)
```

- **Uniform chance floor:** unrelated token bags of any length normalize to `100` (`0%` similarity) regardless of sparsity.
- **Exact match:** `0` bit differences normalize to `0` (`100%` similarity).
- **Effective distance & similarity:** `eff_dist = band_dist + topic_pen + subject_pen` (where untagged / mismatch anchor penalties are `topic_untagged = 8`, `topic_mismatch = 15`, `subject_untagged = 12`, `subject_mismatch = 25`), and `similarity_pct = 100 - min(eff_dist, 100)` (`0..=100`). This field is deliberately named `similarity_pct` rather than uncalibrated confidence.
- **Division-free Stage-1 pre-filter:** before unpacking `Meta` or checking the retirement bitset, `evaluate_fetch_atom` cross-multiplies against `fixed_max` so >99% of non-matching atoms are rejected without integer division.

### Actionless `Fact` / `Observation` Handling

When a query supplies an `Action` (e.g., `action="install libssl-dev"`), an actionless `Fact` or `Observation` stores an all-neutral `Action` band (`[0x55; 8]`). Rather than incurring ~32 bits of XOR noise against the query's `Action`, `fetch(...)` detects `[0x55; 8]` in `O(1)` (`atom.has_action() == false`) and sets:

- Dual-action match (`query.has_situation && query.has_action && atom.has_action()`): `band_dist = weighted_avg(s_norm, a_norm)` with equal weights `w_situation : w_action = 1 : 1` (`u64` accumulation).
- Actionless memory with situation+action query (`query.has_situation && query.has_action && !atom.has_action()`): `band_dist = s_norm + no_action_penalty` (`no_action_penalty = 16`), and `PartBreakdown.action_bits = None`.
- Action-only query (`!query.has_situation && query.has_action`): actionless records (`!atom.has_action()`) are rejected immediately (zero queried-band overlap); action-bearing records set `band_dist = a_norm` directly without zero-situation averaging.
- Situation-only query (`query.has_situation && !query.has_action`): `band_dist = s_norm` and `PartBreakdown.action_bits = None`.

### 3-Stage Pipeline (`FetchConfig::DEFAULT`)

1. **Stage 1 — Fast-Lane + Trust-Gated Widening, Anchor-Aware Fixed Cutoff & Tiering:**
   - **Fast-Lane binary search:** when `topic` and/or `subject` filters are supplied, `ScopeIndex::fetch` scans the matching `hot_buffer` entries and `SortedBlock` binary-search slices first.
   - **Trust-gated widening:** widening over the remaining non-fast-lane atoms runs in a single pass **only** when the fast lane yields zero host-trusted (`proof >= DirectObservation`) `Strong` hits (and the query has `Situation` or `Action` tokens).
   - **Matched-anchor fixed `band_dist` cutoffs (for `no_match` abstention):** `band_dist` (without anchor mismatch penalties, so widened hits are not double-penalized) is gated by the candidate atom's matched anchor cardinality:
     - `fixed_max_subject = 72` (dual-anchor match: `topic_exact && subject_exact`)
     - `fixed_max_topic_single = 55` / `fixed_max_topic_dual = 67` (single-anchor match: `topic_exact` only or `subject_exact` only, whether in the fast lane or during widening, single vs. dual band)
     - `fixed_max_fuzzy_single = 43` / `fixed_max_fuzzy_dual = 60` (zero-anchor match: `!topic_exact && !subject_exact`, single vs. dual band)
     - If zero atoms survive Stage 1, `fetch(...)` immediately returns `status = "no_match"`, `hits = []` with 0 SQLite reads.
   - **Per-part `strong` / `partial` / `weak` tiers with wrong-action veto:**
     - `strong`: not widened, anchored (or `s_norm <= strong_unanchored_s_max = 42`), `s_norm <= strong_s_max (64)`, and (if query has action) `a_norm <= strong_a_max (60)`.
     - `partial`: **wrong-action veto** `a_norm <= partial_a_veto (70)` must hold, plus either `s_norm <= 64`, (`a_norm <= partial_a_strong (56)` and `s_norm <= partial_s_with_action_max (74)`), or (`subject_exact` and `s_norm <= partial_subject_s_max (70)`).
     - `weak`: any remaining Stage-1 survivor (including wrong-action traps where `a_norm > 70`).
2. **Stage 2 — In-RAM Origin Dedup & `support` Count:**
   - Stage-1 survivors are clustered in RAM by `(topic, subject, situation, action, result, outcome, is_exception, valid_from, valid_until)`. Including `result` and the validity interval ensures different values or different time windows never collapse into false consensus.
   - Each cluster counts distinct non-`FLAG_COPIED` effective origins (collapsing shared `lineage_id`s and same `origin_id`s across sessions) within the representative's trust tier into `support` (minimum `1`). In RAM, `Atom::source` holds `hash_source_16(effective_origin)`; for multi-member clusters selected for delivery, `Session::fetch` verifies exact distinct effective-origin strings from SQLite so 16-bit hash collisions can never undercount support.
   - The cluster representative is chosen by `(proof DESC, non_copied DESC, journal_id DESC)`.
3. **Stage 3 — Trust-Anchored Relative Cutoff & Rule/Exception Pinning:**
   - **Trust-anchored relative cutoff:** `best_anchor` is the minimum `eff_dist` among host-trusted survivors (`proof >= DirectObservation`), falling back to the overall minimum only if no trusted hit exists. Primary survivors must satisfy `eff_dist <= best_anchor + rel_delta` (`rel_delta = 18`). This keeps busy subjects from padding tangential siblings ("sticks") and prevents a verbatim `0`-bit `Unverified` LLM note from lowering the cutoff and pruning host observations.
   - **Rule/exception & opposing-outcome pinning:** kept `Exception` hits and lower-ranked kept opposing-outcome siblings (`Worked` vs. `Failed`, with `a_norm <= strong_a_max` when the query has an action) on the same non-zero `(topic, subject)` with compatible action (`same_action_max_bits = 12`, or either atom actionless) are co-located (`paired_with`) directly beneath their highest-ranked non-`Exception` root, and unkept Stage-2 survivors meeting the same rule are rescued onto that root. `Unverified` notes are never pinned or rescued onto host-trusted (`proof >= DirectObservation`) parents.

### Trust-First Ordering, `conflicted` Detection & Atomic Budget Packing

- **Trust-first primary ordering (`fetch_primary_cmp`):**
  ```text
  (is_host_trusted DESC, tier DESC, eff_dist / 6 ASC, proof DESC, support DESC, eff_dist ASC, position DESC)
  ```
  Host-trusted evidence (`proof >= DirectObservation`) always outranks `Unverified` LLM notes regardless of tier, while `dist_band_width = 6` allows higher `proof` and independent `support` to break close-distance ties.
- **`conflicted` status check (`collect_conflict_involved_filtered`):** `status` is `"conflicted"` when any two eligible hits have overlapping validity intervals (`[valid_from, valid_until)`, where `NULL` is unbounded and `valid_from == valid_until` denotes a point instant) and either:
  - describe different non-empty `result` values for the same `(topic, subject, situation, action)` key (within `rel_cutoff`, both `Strong`, or paired), or
  - have opposing outcomes (`Worked` vs. `Failed`, or `Worked` vs. a non-`Worked` `Exception`) with compatible action (`same_action_max_bits = 12`) and satisfy at least one of: both `Strong`, same non-zero `(topic, subject)` within `rel_cutoff`, or `paired_with`.
  Evidence describing disjoint times or separate scopes stays separate and is not flagged as conflicted. Whenever any host-trusted hit is present, `Unverified` hits (`proof < DirectObservation`) are excluded from conflict pairs so untrusted `LlmSession` notes can never flip host results to `"conflicted"`. Conflict status and `omitted_conflict_ids` are computed over all surviving trusted evidence before presentation budget limits (`max_results`, `max_chars`) are applied.
- **Atomic budget packing & `get(event_id)` zoom (`Session::fetch`):** Winning index hits are hydrated from SQLite and grouped as `(primary, pinned_children)` under `(max_results = 6, max_chars = 1600, snippet_chars = 240)`. Pinned children are packed directly behind their parent (clipping a child snippet to remaining characters when `remaining >= 80`); any pinned child that cannot fit is recorded in the parent's `exception_ids` overflow list (setting `truncated = true`), any clipped snippet sets `text_truncated = true` so callers can zoom into the full record via `get(event_id)`, and `status` (`"conflicted"` vs. `"matched"`) is recomputed over the packed groups plus their overflowed `exception_ids` so omitted lower-ranked groups cannot cause false conflict flags.

---

## 6. Meaning-Based Semantic Fallback & `.sem` Sidecar (`CRTXSEM1`)

Lexical ternary SimHash over the 48-byte `Atom` is fast (`0.001 ms` fast-lane / `0.72 ms` 100k fuzzy scan), compact (`48 B`/memory), and immune to sibling-verb or negation confusion on shared wording, but it cannot recover memories when a query uses completely different words or misses the lexical Stage-1 cutoff. Phase 1.6 adds an offline, static-embedding semantic fallback directly alongside the atom index without changing the core storage contract.

### Why the Core Atom & Index Stay Untouched

- **Zero changes to the 48-byte `Atom`, SQLite schema, `MemorySplitter`, Rust Validator, or `Topic → Subject` `SortedBlock`s:** The SQLite journal stays the sole source of truth, and `.atoms` retains its exact 48-byte layout, `HotBuffer`, `SortedBlock` binary search, and 1-bit retirement side-list.
- **Per-scope disposable `.sem` sidecar (`<db>.<scope_hash>.sem`):** Semantic bit-vectors live in a separate per-scope sidecar keyed by `journal_id` (`u64`), keeping private and shared scopes isolated and allowing models to be swapped or upgraded with zero journal migrations.

### Static Encoder, 256+256 Sign Bits & `CRTXSEM1` File Layout

- **Offline static encoder (`minishlab/potion-base-8M` via `model2vec-rs` `0.6.1`, `local-only`):** Loaded once process-wide (`OnceLock<Arc<SemanticEncoder>>`) from local disk (`models/potion-base-8M/` or `CORTEX_MODEL_DIR`; ~`29.5 MiB` shared across all sessions). Makes zero network or LLM calls at runtime.
- **Sign-binarised bands (`SemanticBands`, `64 B` RAM):** Each 256-dim `f32` embedding for `Situation` and `Action` is sign-binarised (`v[i] > 0.0`) into four little-endian `u64` words (`256` bits per band; `64 B` aligned `#[repr(C, align(8))]`). With per-entry `flags`, `journal_ids`, and an `O(1)` direct `slot_by_jid` lookup table, in-RAM overhead is ~`78 B`/memory (`7.73 MiB` at `103,900` memories).
- **`[UNK]` all-zero vector guard (`binarise_sign_256`):** When `model2vec-rs` encounters an empty or all-`[UNK]` input it returns an all-`0.0` vector. `binarise_sign_256` rejects any vector whose length is not `256` or whose coordinates are all `0.0` (`None`), leaving `SEM_HAS_SITUATION` (`0x01`) / `SEM_HAS_ACTION` (`0x02`) unset so missing or `[UNK]` bands never produce spurious zero-bit matches.
- **On-disk `CRTXSEM1` layout (`73 B` per record):**
  ```text
  Header (26 B + model_id_len):
    [ magic: "CRTXSEM1" (8 B) ][ version: u8 (1) ][ reserved: u8 (0) ][ band_bits: u16 (256) ]
    [ indexed_through: i64 ][ entry_count: u32 ][ model_id_len: u16 ][ model_id: UTF-8 bytes ]

  Record × entry_count (73 B packed, sorted by journal_id):
    [ journal_id: u64 (8 B) ][ flags: u8 (1 B) ][ situation: 4 × u64 (32 B) ][ action: 4 × u64 (32 B) ]
  ```
- **Model-version stamp & 1-pass SQLite backfill:** `model_id` is stamped as `<dir_name>:<fnv64_hash>` (e.g. `potion-base-8M:e48eafe94e4dedab`) computed over `config.json`, `tokenizer.json`, and `model.safetensors`. If the `.sem` file is missing, corrupt, or carries a different `model_id` (such as after dropping in a newer distilled model), `Session::open` automatically runs a batched 1-pass backfill from SQLite (`embed_batch`, `~39.7 ms` for `103,900` memories) and saves a fresh sidecar. `rebuild_index()` wipes and rebuilds both `.atoms` and `.sem` together.

### Chance-Floor Normalization & Lazy Fallback Execution

- **Semantic chance-floor normalization (`norm_semantic_bits`):** Two unrelated 256-bit sign vectors differ in `128` bits on average (`SEM_CHANCE_BITS = 128`). Raw XOR + `POPCNT` Hamming distance (`hamming_256`) is mapped to the same `0..=100` normalized distance scale as lexical bands:
  ```text
  norm_semantic_bits(bits) = round(min(bits, 128) * 100 / 128)
  ```
  `0` differing bits → `0` (`100%` similarity); `>= 128` differing bits (orthogonal or anti-correlated) → `100` (`0%` similarity).
- **Write-time compile embedding vs. lazy read-time fallback:**
  - **Write path:** `Session::write(...)` embeds the memory's `Situation` and `Action` once (`0.80 µs` mean / `1.40 µs` p95) and appends the 256+256 sign bits to `SemanticIndex` alongside the 48-byte atom.
  - **Read path (`FetchMode::HybridFallback`, default):** `fetch(...)` always runs the lexical 48-byte atom pipeline first. When lexical `fetch` returns a host-trusted hit (`proof >= direct_observation`), the semantic path is skipped completely (`0 µs` query embed, `0` semantic scan). Only when lexical `fetch` returns `no_match` (or only `unverified` notes, preventing untrusted LLM echoes from shadowing host semantic memories) does Cortex embed the query (`~3 µs`) and run the semantic fallback pass over the same `Topic → Subject` fast-lane slices and trust-gated widening structure.

### Tuned Semantic Thresholds (`FetchConfig::DEFAULT`), `match_kind` & Hard `Partial` Ceiling

Calibrated across 5 independent seeds (`3,000` queries over five `103,900`-memory domain-clustered stores; see [questions.md](questions.md)):

- **Matched-anchor `sem_fixed_max_*` cutoffs:**
  - `sem_fixed_max_subject = 73` (dual-anchor: `topic_exact && subject_exact`)
  - `sem_fixed_max_topic_single = 54` / `sem_fixed_max_topic_dual = 73` (single-anchor: `topic_exact || subject_exact`, 1 vs. 2 bands)
  - `sem_fixed_max_fuzzy_single = 54` / `sem_fixed_max_fuzzy_dual = 70` (zero-anchor: `!topic_exact && !subject_exact`, 1 vs. 2 bands)
- **Fast-lane short-circuit & widening:** `sem_fast_lane_s_max = 56`, `sem_fast_lane_a_max = 56`. Semantic widening skips scanning non-fast-lane atoms only when the fast lane already contains a host-trusted (`proof >= DirectObservation`) hit within both bounds, preventing wrong-topic background noise from suppressing widening.
- **Actionless penalty, relative cutoff & pairing:** `sem_no_action_penalty = 36` (keeps actionless `Fact` records from outranking paraphrased right-action `Experience` hits while retaining `100%` of facts), `sem_rel_delta = 22`, and `sem_same_action_max_bits = 52` (action compatibility for exception pairing and conflict checks over 256-bit action bands).
- **Tiering, wrong-action veto & hard `Partial` ceiling:**
  - **Wrong-action veto:** `sem_partial_a_veto = 64` (sits at the midpoint between right-action paraphrases and wrong-action traps; any hit with `a_norm > 64` is demoted to `Weak`).
  - **Partial band gates:** `sem_partial_s_max = 62`, `sem_partial_a_strong = 60`, `sem_partial_s_with_action_max = 72`, `sem_partial_subject_s_max = 70`.
  - **Hard `MatchTier::Partial` ceiling:** Semantic fallback hits are **never** promoted to `"strong"` — static bag-of-words embeddings cannot reliably separate sibling verbs (`charged` vs. `replaced`) or negations (`did not replace`), so callers always see semantic matches capped at `"partial"` (or `"weak"`).
- **Explicit provenance on every hit (`FetchHit.match_kind`):** Every `FetchHit` exposes `match_kind: "lexical" | "semantic"`, and `PartBreakdown` uses `u16` bit widths (`situation_bits`, `action_bits`) to report exact bit distances on both lexical (`0..=96`/`64`) and semantic (`0..=256`) matches.

---

## 7. Shared Scope Index, Group Commit & Cross-Process Tail Catch-Up

### Process-Wide Shared Scope Index (`SharedScope` + `DbCoordinator`)

- **One shared index per `(canonical_db_path, scope)`:** All `Session` and `LlmSession` handles opened on the same file-backed database and scope in the same process share one `Arc<SharedScope>` (stored via `Weak` references in a process registry so memory is freed automatically when the last session drops). `:memory:` databases remain isolated per connection.
- **Immediate in-process visibility & concurrent reads:** Readers acquire `SharedScope::state.read()` for index scans and release it before SQLite row hydration. Every writer publishes its committed atoms, retirements, validity intervals, and semantic bands into the shared index before returning, so other sessions in the process see newly committed writes immediately without re-reading SQLite or rewriting sidecars.
- **Open-time coverage reconciliation preserved:** Cold opens (first session for a `(db, scope)` in the process) run the full incremental open-time coverage reconciliation on `.atoms` and `.sem` under the per-scope cross-process lock. Warm opens (reusing an existing live `SharedScope`) catch up any cross-process tail and run a fast header check to heal externally deleted or corrupted sidecars (including `model_id` mismatches).

### Leader-Follower Group Commit & `write_batch` API

- **Automatic group commit for concurrent writers:** All file-backed `write()` and `write_batch()` calls validate, compile atoms, and compute semantic embeddings outside any lock, then submit into a per-database leader-follower queue (`DbCoordinator`). When idle, the caller becomes leader immediately with zero sleep or timer latency. While a commit is in flight, concurrent writers enqueue and are drained into the next single SQLite `IMMEDIATE` transaction (`PRAGMA synchronous = FULL`) with explicit starvation-free leader handoff.
- **Durability invariant:** No caller is woken or returned `Ok(position)` until `tx.commit()` with `PRAGMA synchronous = FULL` has succeeded and the committed records are published into `SharedScope`. Every acknowledged write survives process crash and recovery.
- **Explicit batched durable writes (`write_batch`):**
  - **Rust:** `Session::write_batch(&mut self, requests: &[WriteRequest<'_>]) -> Result<Vec<i64>, Error>`
  - **Python:** `Session.write_batch(items) -> list[int]` and `LlmSession.write_batch(items) -> list[int]`, where each item is a `dict` using the same field names as `write(...)` (`event_id` and `text` required; host items also support `constraint`; `LlmSession.write_batch` rejects host-only fields such as `proof`, `kind`, `outcome`, `supersedes`, `payload`, `valid_from`, `valid_until`, `constraint`).
  - Batches validate all items up-front (0 bytes touched on validation failure), batch-embed semantic bands via `embed_batch`, and execute inside a SQLite `SAVEPOINT` so domain errors (`ReusedId`, `UnknownTarget`, `AlreadySuperseded`) roll back the entire failed batch atomically without aborting other writers sharing the same group commit transaction.

### Safe Cross-Process Tail Catch-Up (Zero Full Snapshot Rewrites)

- **Readers never rewrite sidecars:** Before `read()` or `fetch()`, `ensure_synced_for_read` compares the shared atomic watermark against `SELECT COALESCE(MAX(position), 0)` (reading the local watermark first so concurrent in-process commits never trigger false rebuilds). When another process has committed newer rows, the reader loads only the SQLite journal tail `(indexed_through, db_max_pos]` into RAM and writes **0 bytes** to `.atoms` or `.sem`.
- **Writers append only the missing delta tail:** Sidecar updates coordinate across processes via a 0-byte advisory lock file (`<db>.<scope_hash>.lock`, using OS file locking). On the fast path, each writer verifies the sidecar's byte length on the open append handle and writes all delta frames for the group in one `write_all` call. If another process appended frames in the meantime (`actual_len > expected_len`), the writer inspects only the newly appended delta bytes (`[expected_len..actual_len]`), verifies checksums, skips already-persisted positions, and appends only the remaining tail frames — avoiding duplicate frames, out-of-order records, and full snapshot rewrites.

---

## Implementation Plan

All six core design sections are implemented in Phase 1 (Gear 1 + Hybrid `fetch(...)` + Phase 1.6 Semantic Fallback). See [implementation-plan.md](implementation-plan.md) for the Rust + Python build details and [questions.md](questions.md) (Experiment 06) for the 100k parameter sweeps and 3-mode measurements.
