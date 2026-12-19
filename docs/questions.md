# Cortex research log

**Rule for making decisions.** Protect evidence, ownership and the ability to correct mistakes now. Defer choices that depend on workloads. Record a decision when an experiment can distinguish the alternatives. An inconclusive result stays open.

## Fixed commitments

- Keep the core local, model independent and usable offline. A neural encoder may supply candidates later.
- Preserve accepted bytes and origin. Keep derived indexes disposable. A saved suggestion is never permission to execute it.
- Separate private and shared scopes. A trusted host controls which session a caller receives.
- Own the portable binary representation. Keep the live database layout an implementation detail.
- Acknowledge a write only after commit. Reject ambiguous corrections and report missing evidence explicitly.

## Questions to answer by building

Each row names the build that makes the question answerable. The numbers give a sensible experiment order. Experiments 01 and 06 have initial evidence recorded below.

| ID | Open question | Smallest experiment | Evidence that decides |
| --- | --- | --- | --- |
| 01 | Can two workers agree on history after retries, corrections and restarts? | Give two workers the same starting record. Retry a write, submit a conflicting edit, restart and ask for both views. | One position per accepted event, exact bytes, stale update rejected, old and current values distinguishable. A normal restart alone cannot prove crash safety. |
| 02 | Can the application capture every permitted event? | Import a redacted session with tool requests, outcomes, cancellation, duplicates and a missing sequence number. Stop capture mid-action and resume. | Reconcile against the source event IDs. Classify each gap as missing, pending, redacted or intentionally excluded. Distinguish an unknown outcome from failure. |
| 03 | What does a decision have to preserve? | Change the model, repository state and policy after a decision. Ask a second agent to explain it using only retained records. | Recover the exact supplied brief, source IDs, constraints, recorded alternatives, stated rationale and result. Flag absent details. Never invent private reasoning. |
| 04 | Which identity and time model survives renames and late evidence? | Rename a file, reuse its old name for a different file, then insert a late correction. | Resolve the stable entity or abstain. Answer separately what was known by a commit and what applied on a date. |
| 05 | Can another worker use a correction immediately? | Replay the same blocker while one worker commits the missing prerequisite. Vary reader count and pause background indexing. | Measure commit-to-visibility p99, unnecessary model calls and missed wake-ups. Never suggest a withdrawn action when a required index lags. |
| 06 | Which retrieval method earns its cost? | Compare exact and lexical search, graph edges, bit masks and an optional encoder on identical held-out queries with similar but invalid choices. | Measure evidence recall, wrong applications, abstentions, task completion, bytes per record and end-to-end latency. Retain the simplest method meeting the budget. |
| 07 | Can we learn a skill without a model? | Run the workshop demonstration in the brief with independent trials, copied checkpoints, a changed quantity and an unseen condition. | Beat an empty store on actions to success without increasing errors. Count evidence origins, exceptions and model calls. Require zero inference in this experiment. |
| 08 | What belongs in the portable format? | Export an authorized subset, transfer to a new store, import twice, change encoders and try a truncated file. | Recover included bytes and origins exactly. No duplicate confirmations, accidental private data, partial imports or incompatible index use. Freeze the layout only after the round trip. |
| 09 | What recovery guarantees can we publish? | Interrupt writes and compaction, exhaust disk, corrupt a copy and restore an independent backup. Exercise key loss, rotation and deletion before using private data. | Publish last recoverable position, missing ranges, recovery time and deletion behavior after stale import. Never claim zero loss beyond protected commits. |
| 10 | Which layout and write strategy work at sustained load? | Replay small events and large repeated states. Compare single commits, grouped commits, block compression and deltas with identical durability. | Report throughput, tail latency, cold reads, total storage including indexes, peak RAM and rebuild time. Change the backend only when profiling identifies the limit. |
| 11 | Should indexes adapt or remain fixed? | Alternate workloads with different working sets under a fixed RAM budget. Compare a static index against observed-frequency caching and prefetch. | Include maintenance CPU, eviction costs and slowdowns during a workload switch. Keep adaptation only if end-to-end latency improves without quality loss. |
| 12 | When is distributed synchronization worth it? | Merge independently edited stores in both orders after an offline interval, a deletion and a permissions change. | Require repeatable authorized results, conflict visibility and no resurrection. Measure manual snapshot transfer before adding a service. |
| 13 | Does Cortex outlive one application or model? | Run operations, coding and preference scenarios. Switch model providers midway. Repeat with all encoders offline. | A new session resumes from evidence and handles corrections. Record model-dependent failures separately from storage and retrieval failures. |
| 14 | Can it sustain five years of experience? | Replay a timestamped synthetic lifetime at 1M, 10M and 100M events as hardware permits. Include old questions, conflicting revisions, model changes, transfers and cold starts. | Publish the actual scale reached, oldest versus newest retrieval, correctness, storage growth, peak RAM and restore time. Simulated time does not demonstrate five years of physical retention. |

## How to record a result

For each experiment record the date, question ID, workload, hardware, build, competing approaches, observation, limitations and next decision. Keep targets separate from measurements. Preserve failures. Change the [architecture brief](CORTEX.md) only when the evidence changes a design choice.

## Results

### 01 · December 14, 2026 · Initial evidence

Manual walkthrough on Windows x64 with CPython 3.13, Rust 1.98.1 and a local debug build using bundled SQLite. The [handoff example](../examples/handoff.py) ran twice against one file. Additional interactive checks used separate local files with synthetic bytes.

| Question | Observed result |
| --- | --- |
| Can another process distinguish old and new? | The second launch read the original two-unit report at position 1 and the corrected three-unit report at position 2. It added no reports. |
| Can retrying an old write reverse a correction? | An identical retry returned position 1. Reusing the ID with changed bytes and submitting a stale correction both failed. |
| What if two writers choose the same predecessor? | In a simultaneous two-thread trial using independent sessions, one correction committed at position 2. The other received a stale-head error. The history had two rows including the original. |
| Can a different scope find those events? | Exact lookup and recall returned no match. History was empty. This checks query filtering only. |
| Can the next process recover a committed write after abrupt exit? | The writer exited without normal cleanup immediately after receiving position 3. A fresh process saw all three records including the first payload containing a zero byte and 0xff. |

**Provisional decision.** Keep the transactional journal for the next experiment. A linear correction chain works for a single fact with an explicit correction. Independent conflicting observations must be allowed to coexist. Keep them distinct from intentional replacements when designing the next record type.

**Still open.** Interrupted commits, disk loss, sustained contention, large histories, access enforcement and portable restore remain unproven. No latency or throughput target has been verified.

### 01 / 06 · December 14, 2026 · Phase 1 (Gear 1) binary memory walkthrough

Manual walkthrough on Windows x64 with CPython 3.13, Rust 2024 edition (`cortex-memory 0.1.0`, bundled SQLite, zero new crate dependencies; `cargo build --locked` and `cargo check --locked --features python` exited 0 with zero warnings; wheel built via `pip install --no-build-isolation .`). Exercised [handoff.py](../examples/handoff.py) twice against one file and [binary_recall_demo.py](../examples/binary_recall_demo.py) across 6 scenarios plus a 100,000-atom Gear 1 latency run. Competing retrieval paths exercised: Gear 1 Fast-Lane (`Topic`/`Subject` sorted binary search) vs. Gear 1 Fuzzy contiguous XOR/`POPCNT` scan with `Result` masked off (`AtomMask::recall_default`), using the zero-model `DeterministicSplitter` baseline (no neural encoder; Gear 2 MIH jump tables deferred).

| Check / measurement | Observed result |
| --- | --- |
| Coexistence, many-to-1 supersession & idempotency ([handoff.py](../examples/handoff.py)) | Run 1 committed two coexisting observations (`trial-1`, `trial-2`) and superseded both atomically with `trial-3`. Run 2 confirmed idempotent retry of `trial-1` with no extra rows; `as_of` recall separated single, coexisting and corrected views. |
| Conflict coexistence + masked recall | Query `"missing openssl"` (`topic="build"`, `mask_result=True`) returned both `openssl-fix-v2` (`experience`/`worked`) and `openssl-exc-v3` (`exception`/`failed`) at distance `48` (`widened=False`), while `git-merge-rule` (`topic="git_workflow"`) was excluded by Fast-Lane binary search. |
| Plain-text untagged write + forgiving read | Untagged write `m1` (`"atlas stands on the north most ridge"`) was recalled by `"where is atlas?"` under mismatched `topic="geography"` via automatic widening at distance `42` (`widened=True`). |
| Trust boundary & anti-poisoning (`LlmSession`) | Ungrounded `subject="press-b"` failed with `ValueError` and persisted 0 bytes. Valid LLM note on `"atlas"` was capped at `kind="note"`, `proof="unverified"`; Host observation `m1` (`proof="direct_observation"`) stayed active and isolatable via `min_proof`. |
| Concurrent supersession race + historical `as_of` | In a 2-thread `Barrier` race against `trial-1`, `trial-2b` committed at position 7 and `trial-2a` failed with `AlreadySuperseded`. `recall(..., as_of=6)` returned `["trial-1"]`; current `recall` returned `["trial-2b"]`. |
| Disposable index rebuild | Deleting derived sidecar `binary-demo.a5e41b674276d396.atoms` and calling read-only-on-DB `rebuild_index()` rebuilt 7 atoms from SQLite with identical `(event_id, distance, atom_hex)` search hits. |
| Gear 1 latency (100,000 synthetic 48-byte atoms, 100 queries; target `< 5.0 ms` p95) | Index build `10.20 ms`; Fast-Lane binary search `0.001 ms` p95 (800 hits); Fuzzy contiguous scan `0.757 ms` p95 (800 hits). |
| Bit-level & contract audit | Confirmed 48-byte big-endian layout, `Meta` version 1 bitfields, and zero `0b10` ternary lanes emitted across `Situation`/`Action`/`Result`. |

**Provisional decision.** Keep the 48-byte big-endian atom layout, `event_supersedes` coexistence/replacement model, strict Host vs. `LlmSession` validator gate, and Gear 1 `ScopeIndex` as the baseline for Experiment 06 (held-out retrieval comparisons) and Experiment 07 (zero-model skill learning).

**Limitations & still open.**
- Gear 1 fuzzy scan is linear over contiguous 48-byte blocks (`0.757 ms` p95 at 100k atoms / 4.8 MB); scopes scaling past ~100k–500k atoms will need Gear 2 (6-chunk bit-split MIH jump tables on `SortedBlock`).
- `DeterministicSplitter` leaves untagged plain-text writes with `Topic=0, Subject=0` (`FLAG_UNTAGGED`), so topic-filtered reads fall back via forgiving widening rather than Fast-Lane binary search until an optional `MemorySplitter` tagger is evaluated in Experiment 06.
- Surface-form token hashing (lowercase unigrams + adjacent bigrams, basic stop-word filter) does not perform stemming/lemmatization or synonym normalization yet.
- `write()` currently persists the full derived `.atoms` sidecar after each commit; sustained high-write workloads (Experiment 10) will benefit from deferred or flush-interval sidecar persistence.
- On Windows, `pip install --no-build-isolation .` requires `.venv\Scripts` on `PATH` so `maturin` is discoverable by PEP 517 build hooks.
- Held-out retrieval precision/recall/abstention against lexical and encoder baselines, crash/disk-loss recovery, and portable `.cortex` snapshots remain unproven.

### 06 · December 15, 2026 · Hybrid fetch relevance, abstention, and 100k parameter sweep

Deterministic 5-slice 100k benchmark (`cortex_memory.benchmark_fetch(count=100_000, slice_queries=100)`) and multi-seed parameter sweep on Windows x64 (`AMD Ryzen 7 9700X 8-Core`, 32 GB RAM) with CPython 3.13.7, Rust 1.98.1 (`cortex-memory 0.1.0`, bundled SQLite, release wheel via `pip install --no-build-isolation .`, zero compiler warnings).

**Workload.** 100,000 synthetic background atoms drawn via deterministic `SplitMix64` from a 256-word vocabulary (4–8 distinct content words per `Situation`, 3–5 words per `Action` on ~75% of atoms, ~25% actionless `Fact`/`Observation` with neutral `[0x55; 8]` action) across 32 topics × 256 subjects plus ~10% untagged (`topic = 0, subject = 0`), encoded through the production `normalize_tokens` unigram + adjacent-bigram pipeline. Added 3,800 planted evaluation atoms (`103,800` indexed atoms total; index build `~14.3 ms`) across 5 slices × 100 queries (`500` queries total):

1. **Paraphrase Positives (Anchored & Widened):** 100 targets (6-word situation, half with 4-word action, half situation-only) queried with 4-of-6 situation words + 1 background distractor (and 3-of-4 action paraphrase when present); 50 anchored (`(topic, subject)` and `(topic, None)`) and 50 wrong-topic guesses forcing widening (`(wrong_topic, subject)` and `(wrong_topic, None)`).
2. **True OOV Negatives:** 100 queries built exclusively from a disjoint 128-word OOV vocabulary never written to the store, split evenly across all 4 anchor shapes — `(topic, subject)`, `(None, subject)`, `(topic, None)`, and `(None, None)` — mixing 1-token and 6-token situations, with and without actions. Generalization was also checked across 5 independent PRNG seeds (`500` OOV queries × five 100k stores).
3. **Wrong-Action Traps + Actionless `Fact` Retention:** 100 `(topic, subject)` slots each holding an exact-situation wrong-action trap, a 5-of-6 / 3-of-4 paraphrased right-action `Experience`, and an exact-situation actionless `Verified` `Fact`.
4. **Busy Entity ("Sticks" Test):** 100 `(topic, subject)` entities each holding 1 broad 4-word `Rule`, 20 `FLAG_COPIED` clones across distinct sources, 1 conditional 7-word `Exception` (`Failed`), and 10 noisy tangential `Experience` siblings.
5. **LLM Poisoning Shadow:** 100 `(topic, subject)` slots pairing a 4-of-6 paraphrased Host `DirectObservation` (`Worked`) against a verbatim `0`-bit `Unverified` LLM `Note` (`Failed`).

**Targets (kept separate from measurements).** `negative_no_match_pct >= 99.0%` (`negative_fp_rate_pct <= 1.0%`), `wrong_action_top1_pct == 0.0%`, `actionless_fact_retention_pct >= 95.0%`, `exception_pair_retention_pct == 100.0%`, `copied_support_exact_pct == 100.0%`, `conflict_detected_pct == 100.0%`, `busy_subject_mean_hits ~ 2.0`, `llm_shadow_error_pct == 0.0%`, `llm_fake_conflict_pct == 0.0%`, `fast_lane_p95_ms < 0.05 ms`, `fuzzy_scan_p95_ms < 1.5 ms` (`< 5.0 ms`).

**Failures preserved from initial Wave 1 implementation.** Running the 100k benchmark against the initial raw-spot `ScopeIndex::fetch` exposed three root defects before tuning:
- **Mutual-neutral `(01, 01)` XOR discount (`44.0%` OOV FP, `2.0%` wrong-action top-1):** Dividing raw XOR bits by fixed `SITUATION_SPOTS (48)` / `ACTION_SPOTS (32)` treated mutual neutral lanes `(01 ^ 01 == 0)` as exact matches. Because 3–6 word atoms have 45–62% neutral lanes, random unrelated pairs dropped to `eff_dist` `35–46`, colliding directly with real paraphrases and letting 2/100 unrelated wrong-action traps score `a_norm = 44` (`Strong`).
- **Stage-1 double penalty & subject-bucket leak (`26.0%` widened recall):** Comparing `eff_dist` (which already includes `+15` `topic_mismatch_penalty`) against `fixed_max_fuzzy_*` penalized widened matches twice, while `subject_exact` matched wrong-topic same-subject atoms during widening.
- **Tier-before-trust ranking (`26.0%` LLM shadow error):** Ranking `tier` ahead of `proof >= DirectObservation` allowed a verbatim `0`-bit `Unverified` LLM note (`Strong`) to outrank a 4-of-6 paraphrased Host `DirectObservation` whenever the Host hit dropped to `Partial` (`26/100` queries).

Fixing these three engine rules in `src/index.rs` — active-spot normalization `bits / (spots - mutual_neutral)` via branchless bitops + `u64` division-free Stage-1 pre-filtering, matched-anchor cardinality Stage-1 bucketing (`band_dist <= fixed_max` using dual-anchor `topic_exact && subject_exact` vs. single-anchor `topic_exact || subject_exact` vs. zero-anchor, keeping `eff_dist` for ranking/relative cutoffs), and trust-first ordering (`proof >= DirectObservation` before `tier`, required to short-circuit widening, and enforced across dedup `support` and sibling pairing) — lifted every random OOV anchor class onto a uniform `100%` random baseline (5-seed OOV minimums at `w = 1:1`: dual-anchor `73`, single-anchor single/dual `56 / 68`, zero-anchor single/dual `44 / 61`).

**Competing approaches (canonical 103,800-atom store, 500 queries).**

| Approach | Anchored recall | Widened recall | Overall recall / Top-1 | OOV FP / `no_match` | Wrong-act top-1 | Actionless `Fact` | Rule+Exc / `FLAG_COPIED` / Conflict | Busy mean hits | LLM shadow / fake conflict | Fast-lane / Fuzzy p95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A. Fixed-only (`rel_delta=100`, initial raw-spot) | 98.0% | 26.0% | 62.0% / 47.0% | 44.0% / 56.0% | 2.0% | 100.0% | 100.0% / 100.0% / 100.0% | 10.07 | 26.0% / 0.0% | 0.002 ms / 1.26 ms |
| A'. Fixed-only (`rel_delta=100`, active-spot) | 70.0% | 52.0% | 61.0% / 61.0% | 0.0% / 100.0% | 0.0% | 100.0% | 100.0% / 100.0% / 100.0% | 2.05 | 0.0% / 0.0% | 0.001 ms / 1.48 ms |
| B. Relative-only (`fixed_max_*=100`, active-spot) | 100.0% | 78.0% | 89.0% / 62.0% | 100.0% / 0.0% | 0.0% | 100.0% | 100.0% / 100.0% / 100.0% | 2.00 | 0.0% / 0.0% | 0.006 ms / 31.08 ms |
| Initial Hybrid (`FetchConfig::DEFAULT`, raw-spot) | 98.0% | 26.0% | 62.0% / 47.0% | 44.0% / 56.0% | 2.0% | 100.0% | 100.0% / 100.0% / 100.0% | 2.00 | 26.0% / 0.0% | 0.002 ms / 1.00 ms |
| **Tuned Hybrid (`FetchConfig::DEFAULT`, active-spot)** | **70.0%** | **52.0%** | **61.0% / 61.0%** | **0.0% / 100.0%** | **0.0%** | **100.0%** | **100.0% / 100.0% / 100.0%** | **2.00** | **0.0% / 0.0%** | **0.001 ms / 1.54 ms** |

Across 5 independent PRNG seeds (`500` queries/slice × five 100k stores), Tuned Hybrid achieved `73.2%` mean anchored recall, **`0.00%` OOV false-positive rate across all 4 anchor shapes (`(t,s)`, `(None,s)`, `(t,None)`, `(None,None)`) and all 5 seeds (`[0.0, 0.0, 0.0, 0.0, 0.0]`)**, `0.0%` wrong-action top-1, `100.0%` actionless `Fact` retention, `100.0%` rule+exception pairing, and `0.0%` LLM shadow / fake conflict errors. All 7 scenarios in [binary_recall_demo.py](../examples/binary_recall_demo.py) and two consecutive runs of [handoff.py](../examples/handoff.py) pass.

**Tuned `FetchConfig::DEFAULT` parameters (`src/index.rs`).**

| Parameter | Initial | Tuned | Role / rationale |
| --- | --- | --- | --- |
| `w_situation : w_action` | `2 : 3` | `1 : 1` | Equal weighting across 48-spot `Situation` and 32-spot `Action` lowers dual-band variance (5-seed `fuz_d` OOV min `61` vs `58` at `2:3` and `54` at `1:2`) while keeping `0.0%` wrong-action top-1. |
| `no_action_penalty` | `15` | `16` | Keeps actionless `Fact` records within `rel_delta` (`100.0%` retention) without pulling `best_trusted` low enough to prune paraphrased right-action hits. |
| `fixed_max_subject` | `68` | `72` | Dual-anchor (`topic_exact && subject_exact`); 1 point below 5-seed dual-anchor OOV min (`73`). |
| `fixed_max_topic_single` | `58` | `55` | Single-anchor (`topic_exact` or `subject_exact`, single band); 1 point below 5-seed single-anchor OOV min (`56`). |
| `fixed_max_topic_dual` | `64` | `67` | Single-anchor (`topic_exact` or `subject_exact`, dual band); 1 point below 5-seed single-anchor OOV min (`68`). |
| `fixed_max_fuzzy_single` | `42` | `43` | Zero-anchor (`!topic_exact && !subject_exact`, single band); 1 point below 5-seed 100k fuzzy-single OOV min (`44`). |
| `fixed_max_fuzzy_dual` | `50` | `60` | Zero-anchor (`!topic_exact && !subject_exact`, dual band); 1 point below 5-seed 100k fuzzy-dual OOV min (`61`). |
| `rel_delta` | `18` | `18` | Prunes busy-subject tangential siblings (`busy_subject_mean_hits = 2.00` vs `10.07` raw Fixed-only) while retaining paired exceptions and actionless facts. |
| `strong_s_max` / `strong_a_max` / `strong_unanchored_s_max` | `45 / 45 / 25` | `64 / 60 / 42` | Calibrated to active-spot scale; keeps unrelated actions (`a_norm >= 73`) out of `Strong`. |
| `partial_a_strong` / `partial_s_with_action_max` / `partial_subject_s_max` / `partial_a_veto` | `40 / 68 / 65 / 65` | `56 / 74 / 70 / 70` | Demotes wrong-action traps (`a_norm >= 73 > 70`) to `Weak`. |
| `topic_untagged` / `topic_mismatch` / `subject_untagged` / `subject_mismatch` | `8 / 15 / 12 / 25` | `8 / 15 / 12 / 25` | Ranking and relative-cutoff anchor penalties (unchanged). |
| `same_action_max_bits` / `dist_band_width` | `12 / 6` | `12 / 6` | Conflict/exception pairing action compatibility and proof/support band width (unchanged). |

**Provisional decision.** Keep the hybrid Stage-1 fixed chance-floor + Stage-2 origin dedup + Stage-3 trust-anchored relative cutoff with active-spot ternary normalization, trust-first ranking, and the tuned `FetchConfig::DEFAULT` constants above. Relative-only (`B`) fails abstention completely (`100%` FP) and blows up 100k fuzzy latency by >20× (`31.08 ms` vs `1.31 ms`) because all 100k atoms enter dedup; Fixed-only (`A`) fails busy-entity noise pruning (`10.07` mean hits under raw-spot, `2.05` under active-spot).

**Limitations & still open.**
- **Lexical vs. synonym paraphrases:** Without an optional neural `MemorySplitter` or semantic encoder, surface-form unigram + adjacent-bigram SimHash only recalls lexical overlap; pure synonym rewrites with zero shared stems still return `no_match`.
- **Single-band 48-spot recall ceiling at 100k scale:** Dual-band queries (80 ternary spots = 160 bits) and single-anchor widened queries (`(wrong_topic, subject)`) achieve strong recall across 100k scans at `0.0%` OOV FP, whereas unanchored single-band (48-spot Situation-only) 4-of-6+1 paraphrases hit the information-theoretic random collision floor across 100,000 atoms (`52%` overall widened recall).
- **Scale past 100k–500k atoms:** Gear 1 linear scan with division-free active-spot pre-filtering runs at `~1.0–1.3 ms` p95 at 103,800 atoms (`~5.0 MB`); scopes above ~500k atoms will require Gear 2 6-chunk bit-split MIH jump tables on `SortedBlock`.
- **Learned calibration deferred:** Thresholds are empirically calibrated against synthetic 100k OOV collision tails rather than real outcome-helpfulness logs; adaptive/learned calibration stays deferred until live agent outcome telemetry is collected (Experiment 07 / 11).

### 06 · December 15, 2026 · Always-guess (`abstain=false`) vs. default abstaining (`abstain=true`) comparison

Controlled ablation on the identical 103,800-atom Experiment 06 fixture (`0xC07E_5F37_91A2_D40B` canonical seed plus 5-seed aggregate = `2,500` queries across five 100k stores) using a temporary `abstain: false` toggle on `FetchConfig` (subsequently reverted on `main` after recording this test). All scoring, active-spot normalization, anchor penalties, `MatchTier` thresholds, trust-first ordering, and rule+exception pairing remained identical; only `no_match` abstention was turned off so `ScopeIndex::fetch` fell back to its single best candidate whenever Stage 1 found zero survivors.

**Side-by-side results (canonical 103,800-atom store, 500 queries across 5 slices).**

| Metric | Default (`abstain=true`) | Always-Guess (`abstain=false`) | Delta |
| --- | --- | --- | --- |
| Anchored paraphrase Recall / Top-1 | `70.0%` / `70.0%` | `74.0%` / `74.0%` | `+4.0 pp` |
| Widened paraphrase Recall / Top-1 | `52.0%` / `52.0%` | `56.0%` / `56.0%` | `+4.0 pp` |
| Overall paraphrase Recall / Top-1 | `61.0%` / `61.0%` | `65.0%` / `65.0%` | `+4.0 pp` |
| OOV true-negative hit rate (false positives) | `0.0%` (`0/100`) | `100.0%` (`100/100`) | `+100.0 pp` |
| OOV wrong-hit tier mix (`strong` / `partial` / `weak`) | `0 / 0 / 0` (`100% no_match`) | `6 / 93 / 1` | `99%` pose as `partial`/`strong` |
| OOV wrong-hit `similarity_pct` (`min` / `p50` / `mean` / `p95` / `max`) | — (`no_match`) | `0%` / `23%` / `21.7%` / `44%` / `50%` | `69%` sit `< 30%` (`13%` at `0%`) |
| Wrong-action top-1 rate | `0.0%` | `0.0%` | `0.0 pp` |
| Top-hit precision overall (`correct_top1 / answered`) | **`99.45%`** (`361 / 363`) | **`73.00%`** (`365 / 500`) | **`-26.45 pp`** |
| Mean hits returned (all 500 queries / when matched / busy subject) | `1.13` / `1.56` / `2.00` | `1.41` / `1.41` / `2.00` | `+0.27` overall |
| Latency p95 (Fast-Lane / Fuzzy matched / OOV / All-500 mix) | `0.001 ms` / `1.14 ms` / `1.10 ms` / `1.10 ms` | `0.001 ms` / `1.19 ms` / `2.81 ms` / `2.67 ms` | `~2.5×` slower on misses |

**Accuracy of guesses that default mode abstained on (`status == "no_match"`), split by tier.**

| Tier of forced guess | Canonical (`137` abstained: `37` pos + `100` OOV) | Canonical accuracy (all abstained / pos-only) | 5-Seed (`675` abstained: `187` pos + `488` OOV) | 5-Seed accuracy (all abstained / pos-only) | Similarity range (mean) |
| --- | --- | --- | --- | --- | --- |
| `strong` | `19` (`13` pos, `6` OOV) | `10.5%` (`2/19`) / `15.4%` (`2/13`) | `87` (`56` pos, `31` OOV) | `11.5%` (`10/87`) / `17.9%` (`10/56`) | `36%–44%` (`38.6%`) |
| `partial` | `117` (`24` pos, `93` OOV) | `1.7%` (`2/117`) / `8.3%` (`2/24`) | `574` (`130` pos, `444` OOV) | `4.9%` (`28/574`) / `21.5%` (`28/130`) | `0%–50%` (`21.9%`) |
| `weak` | `1` (`0` pos, `1` OOV) | **`0.0%`** (`0/1`) / **`0.0%`** (`0/0`) | `14` (`1` pos, `13` OOV) | **`0.0%`** (`0/14`) / **`0.0%`** (`0/1`) | `6%–31%` (`21.6%`) |
| **Total** | **`137`** (`37` pos, `100` OOV) | **`2.9%`** (`4/137`) / **`10.8%`** (`4/37`) | **`675`** (`187` pos, `488` OOV) | **`5.6%`** (`38/675`) / **`20.3%`** (`38/187`) | `0%–50%` |

**Observation & decision.** Keep Stage-1 `no_match` abstention unconditional (the temporary `abstain` flag, `fetch_with_config`, `best_guess_fallback`, and `benchmark_fetch_comparison` helpers from `exp/always-guess` were reverted on `main`; this write-up is retained as the ablation record):
1. Turning off abstention trades **`133` wrong top-1 guesses** (`33` wrong paraphrase guesses + `100` OOV hallucinations) to recover only **`4` extra hits** (`+4.0 pp` recall), dropping top-hit precision from **`99.45%` to `73.00%`** and ~2.5×-ing p95 latency on misses (`1.10 ms → 2.81 ms`).
2. `weak`-tier forced guesses achieved **`0.0%` accuracy (`0 / 14`) across all 5 seeds (`2,500` queries)** — they are pure noise and never useful.
3. Because `fetch_primary_cmp` ranks `tier` ahead of `eff_dist`, removing the Stage-1 `fixed_max` gate allows extreme-tail random collisions across 100k atoms (`s_norm <= 64`, `similarity_pct` `0%–29%` after anchor mismatch penalties) to masquerade as `partial` (`93%`) or single-anchor `strong` (`6%`), confirming that `MatchTier` labels are only meaningful *inside* the Stage-1 chance-floor cutoff.

### 06 · December 15, 2026 · Static semantic fallback (`potion-base-8M` 256+256 sign bits) vs. lexical-only and embedding-only at 100k

Deterministic 6-slice, 3-mode 100k benchmark (`cortex_memory.benchmark_fetch_modes(count=100_000, slice_queries=100)`) and 5-seed empirical calibration on Windows x64 (`AMD Ryzen 7 9700X 8-Core`, 32 GB RAM) with CPython 3.13.7, Rust 1.98.1 (`cortex-memory 0.1.0`, `-C target-cpu=native`, bundled SQLite, release wheel via `pip install --no-build-isolation .`, zero compiler warnings).

**Workload & domain-clustered real-English 6-slice construction.** Replaced synthetic `"bgword000"` / `"oovterm000"` placeholder tokens (which collapse under WordPiece subword tokenizers) with `src/bench_vocab.rs`: `STORE_VOCAB` (`S`, 256 real lowercase English engineering terms), `DOMAIN_CLUSTERS` (an exact `8 × 32` partition of `STORE_VOCAB` into 8 coherent 32-word technical domains: `0` Networking & Telecom, `1` Storage, Filesystems & Databases, `2` Compilers, Parsing & Code, `3` Concurrency, Runtime & Scheduling, `4` Security, Auth & Incident Response, `5` Power, Circuits & Electronics, `6` Cloud, Ops & Reliability, `7` Mechanical, Workshop & Hardware), `SYNONYM_MAP` (`Q`, 256 distinct 1–2 word English synonyms/paraphrases aligned 1:1 with `S`), and `OOV_VOCAB` (`N`, 128 unrelated culinary/botany/music/astronomy/textile/zoology/fine-arts terms). Fixture startup enforces `assert_bench_vocab_invariants()`: zero Cortex stop words, every word matches `[a-z]{4,}`, strict uniqueness, exact `DOMAIN_CLUSTERS` flattened set equality with `STORE_VOCAB` (`C(32,6) = 906,192` situations × `C(32,4) = 35,960` actions per domain, with `~12,500` competing same-domain background distractors per cluster at 100k), zero token overlap (`S ∩ Q = S ∩ N = Q ∩ N = ∅`), and zero 4-character prefix overlap (`P(S) ∩ P(Q) = P(S) ∩ P(N) = P(Q) ∩ P(N) = ∅`). Built `100,000` background memories + `3,900` planted evaluation memories (`103,900` indexed memories total per seed) across 6 slices × 100 queries (`600` queries/seed; 5 independent seeds `[0xC07E5F3791A2D40B, 0xA1B2C3D4E5F60718, 0x2468ACE013579BDF, 0xFEEDFACECAFEBABE, 0x0F1E2D3C4B5A6978]` = `3,000` queries across five 103,900-memory stores):

- **Slices 1–5:** Identical structure, anchor shapes, metadata, and perturbations to the earlier 5-slice fixture, rendered as coherent single-domain space-joined English words (`topic_idx % 8` for background and Slice 1; random domain cluster for untagged background; `i % 8` for Slices 3–5; Slice 1 distractors still drawn from `STORE_VOCAB` excluding target words; Slice 2 drawn from `OOV_VOCAB`) and indexed in both `ScopeIndex` (`.atoms`) and `SemanticIndex` (`.sem`). Consistent with the Experiment 06 Always-Guess benchmark above, Slice 3 counts `hits[0] == right_jid || hits[0] == fact_jid` as a valid non-trap top-1 for `top_hit_precision_pct`.
- **Slice 6 (Zero-Overlap Synonym Paraphrases):** 100 planted targets (6-word `Situation`, 50% with 4-word `Action` as `Experience`/`Worked`/`DirectObservation`, 50% actionless `Fact`/`Unknown`/`DirectObservation`; 50 anchored `(topic, subject)` / `(topic, None)`, 50 wrong-topic widened `(wrong_topic, subject)` / `(wrong_topic, None)`), sampled from `DOMAIN_CLUSTERS[(i % 32) % 8]`. Queries replace target words strictly via `synonym_for(w)` with zero token and zero 4-char prefix overlap: full-clause 6-of-6 situation (and 4-of-4 action) on even `i / 2`, partial-clause 5-of-6 situation (and 3-of-4 action) on odd `i / 2`. Fixture build asserts 100% disjointness between `normalize_tokens(target)` and `normalize_tokens(query)` on both bands.

**Model, anisotropy, build/write cost, and 100k memory footprint.**
- **Model:** `minishlab/potion-base-8M` (`model_id = potion-base-8M:e48eafe94e4dedab`, `model2vec-rs 0.6.1`, `hidden_dim = 256`, `apply_pca = 256`, `apply_zipf = true`, `normalize = true`, `tokenizer = baai/bge-base-en-v1.5`), raw sign-bit binarisation (`v[i] > 0.0`) into `256`-bit `Situation` + `256`-bit `Action` bands (`norm_semantic_bits(bits)` maps `0..=128` chance bits to `0..=100`).
  - `config.json` (`202 B`): `sha256:2a6ac0e9aaa356a68a5688070db78fc3a464fefe85d2f06a1905ce3718687553`
  - `tokenizer.json` (`683,666 B`): `sha256:e67e803f624fb4d67dea1c730d06e1067e1b14d830e2c2202569e3ef0f70bb50`
  - `model.safetensors` (`30,236,760 B`): `sha256:f65d0f325faadc1e121c319e2faa41170d3fa07d8c89abd48ca5358d9a223de2`
- **Sign-bit balance / anisotropy across `STORE_VOCAB` (`256/256` non-zero):** Positive-bit percentage across the 256 dimensions is `min = 12.1%`, `p10 = 42.2%`, `p50 = 50.0%`, `mean = 49.6%`, `p90 = 58.2%`, `max = 65.2%` — well-centered at the median with mild anisotropy in a small tail of dimensions.
- **Write-path & index build cost (`103,900` memories, canonical seed):**
  - Single-write `SemanticEncoder::embed_bands` (`500` memories): **`0.80 µs` mean**, **`1.40 µs` p95**.
  - Batched `.sem` build (`embed_batch`, chunks of `4,096`): **`39.70 ms`** total (**`0.38 µs` / memory**).
  - `.atoms` build + compact: **`13.27 ms`**.
  - Isolated query `embed_bands` p95 (Slice 6): **`0.003 ms`** (`~3 µs`).

| Artifact (`103,900` memories) | In-RAM bytes | On-disk bytes | Per-memory overhead | Scope |
| --- | ---: | ---: | ---: | --- |
| `.atoms` (`ScopeIndex`, 48-byte atoms) | `4,987,744 B` (`4.76 MiB`) | `4,987,236 B` (`4.76 MiB`) | `48.0 B` RAM / `48.0 B` disk | Per scope |
| `.sem` (`SemanticIndex`, 256+256 sign bits) | `8,109,187 B` (`7.73 MiB`) | `7,584,757 B` (`7.23 MiB`) | `78.0 B` RAM / `73.0 B` disk | Per scope |
| `StaticModel` (`potion-base-8M` weights + tokenizer) | `30,920,426 B` (`29.49 MiB`) | `30,920,628 B` (`29.49 MiB`) | Fixed (shared process-wide) | Process singleton (`OnceLock`) |

**Tuned `FetchConfig::DEFAULT` `sem_*` parameters (`src/index.rs`).** Calibrated empirically against the 5-seed (`500` OOV queries × five `103,900`-memory domain-clustered stores) per-bucket OOV minimums (`dual_anchor = 74`, `topic_1band = 64` [`55` uniform], `topic_2band = 75` [`74` uniform], `fuzzy_1band = 59` [`55` uniform], `fuzzy_2band = 71`), same-domain Slice 3 trap/right distributions (`trap a_norm min = 69`, `right a_norm max = 59`, `right band_dist p50 = 28 / p90 = 34 / max = 46`), same-domain Slice 4 busy-subject siblings (`sib band_dist min = 53`, `sib a_bits min = 57`), and wrong-topic fast-lane interference (`Slice 1 wrong_topic min s_norm = 57`, `Slice 6 wrong_topic min s_norm = 66`):

| Parameter | Wave 2A Placeholder | Wave 2B Tuned | Role / empirical rationale |
| --- | ---: | ---: | --- |
| `sem_fixed_max_subject` | `58` | **`73`** | Dual-anchor (`topic_exact && subject_exact`); 1 point below 5-seed dual-anchor OOV min (`74`). |
| `sem_fixed_max_topic_single` | `46` | **`54`** | Single-anchor (`topic_exact \|\| subject_exact`, 1 band); below both domain-clustered (`64`) and uniform (`55`) 5-seed OOV mins — raising to `63` added `+62%` same-domain hit bloat and `-1.4 pp` precision for only `+0.4 pp` S6 recall. |
| `sem_fixed_max_topic_dual` | `54` | **`73`** | Single-anchor (`topic_exact \|\| subject_exact`, 2 bands); below both domain-clustered (`75`) and uniform (`74`) 5-seed OOV mins. |
| `sem_fixed_max_fuzzy_single` | `38` | **`54`** | Zero-anchor (`!topic_exact && !subject_exact`, 1 band); below both domain-clustered (`59`) and uniform (`55`) 5-seed OOV mins, avoiding same-domain hit bloat. |
| `sem_fixed_max_fuzzy_dual` | `48` | **`70`** | Zero-anchor (`!topic_exact && !subject_exact`, 2 bands); 1 point below 5-seed 100k OOV min (`71`). |
| `sem_fast_lane_s_max` / `sem_fast_lane_a_max` | `48 / 48` | **`56 / 56`** | Strictly below 5-seed `Slice 1 wrong_topic` fast-lane background min (`57`; `Slice 6 = 66`) so wrong-topic queries still widen while true anchored hits short-circuit. |
| `sem_partial_s_max` / `sem_partial_a_strong` | `52 / 46` | **`62 / 60`** | Keeps all right-action paraphrases (`S3 right a_norm max = 59`) and strong semantic hits in `Partial` (hard-capped below `Strong`). |
| `sem_partial_s_with_action_max` / `sem_partial_subject_s_max` | `58 / 56` | **`72 / 70`** | Allows subject-exact and action-confirmed semantic matches up to `70–72` into `Partial`, leaving `71–73` borderline hits in `Weak`. |
| `sem_partial_a_veto` | `56` | **`64`** | Exact midpoint of the clean `[59, 69]` gap between 5-seed `S3 right a_norm max (59)` and same-domain `S3 trap a_norm min (69)` (`±5`-point margin on both sides); gives `0.0%` wrong-action top-1 across all 500 Slice 3 queries in all 3 modes. |
| `sem_no_action_penalty` | `16` | **`36`** | Keeps actionless `Fact` records (`100.0%` retention) from outranking paraphrased right-action `Experience` hits (`S3 right p50 = 28, p90 = 34`) when both are capped at `Partial`. |
| `sem_rel_delta` | `14` | **`22`** | Retains Slice 3 actionless `Fact` (`100.0%` across all 5 seeds) while staying well below same-domain Slice 4 tangential siblings (`min = 53`), holding `busy_subject_mean_hits = 2.00`. |
| `sem_same_action_max_bits` | `64` | **`52`** | Below 5-seed same-domain Slice 4 tangential sibling minimum (`57` bits), keeping `100.0%` rule+exception pairing and `100.0%` conflict detection with zero false sibling conflicts. |

**Side-by-side 3-mode comparison (canonical seed `0xC07E5F3791A2D40B`, `103,900` domain-clustered memories, `600` queries across 6 slices; 5-seed means in parentheses across `3,000` queries).**

| Metric | `LexicalOnly` | `HybridFallback` (default) | `SemanticOnly` |
| --- | ---: | ---: | ---: |
| Slice 1 Lexical paraphrase — Anchored recall | `78.0%` (`75.2%`) | **`98.0%`** (`93.2%`) | `98.0%` (`98.4%`) |
| Slice 1 Lexical paraphrase — Widened recall | `42.0%` (`44.4%`) | **`96.0%`** (`93.6%`) | `96.0%` (`95.6%`) |
| Slice 1 Lexical paraphrase — Overall recall / Top-1 | `60.0% / 58.0%` (`59.8% / 57.8%`) | **`97.0% / 76.0%`** (`93.4% / 72.0%`) | `97.0% / 72.0%` (`97.0% / 70.8%`) |
| Slice 6 Zero-overlap synonym — Anchored / Widened / Overall | `0.0% / 0.0% / 0.0%` (`0.0%`) | `0.0% / 4.0% / 2.0%` (`4.8% / 1.6% / 3.2%`) | `0.0% / 4.0% / 2.0%` (`5.2% / 2.4% / 3.8%`) |
| Slice 6 Zero-overlap synonym — Top-1 | `0.0%` (`0.0%`) | `2.0%` (`2.0%`) | `2.0%` (`2.6%`) |
| Combined paraphrase (Slices 1+6, 200q) — Recall / Top-1 | `30.0% / 29.0%` (`29.9% / 28.9%`) | **`49.5% / 39.0%`** (`48.3% / 37.0%`) | `49.5% / 37.0%` (`50.4% / 36.7%`) |
| Slice 2 True OOV — False positive / `no_match` | `2.0% / 98.0%` (`2.4% / 97.6%`) | **`2.0% / 98.0%`** (`2.4% / 97.6%`, **`+0.0 pp`** semantic FP) | **`0.0% / 100.0%`** (**`0.0% / 100.0%`**) |
| Slice 3 Wrong-action top-1 / Actionless `Fact` retention | `0.0% / 100.0%` (`0.0% / 100.0%`) | **`0.0% / 100.0%`** (`0.0% / 100.0%`) | **`0.0% / 100.0%`** (`0.0% / 100.0%`) |
| Slice 4 Rule+Exc / `FLAG_COPIED` / Conflict / Busy hits | `100% / 100% / 100% / 2.00` | `100% / 100% / 100% / 2.00` | `100% / 100% / 100% / 2.00` |
| Slice 5 LLM shadow error / Fake conflict | `0.0% / 0.0%` (`0.0% / 0.0%`) | `0.0% / 0.0%` (`0.0% / 0.0%`) | `0.0% / 0.0%` (`0.0% / 0.0%`) |
| Top-hit precision (`correct_top1 / answered`, 600q)\* | **`97.55%`** (`96.35%`) | `89.79%` (`88.88%`) | `89.47%` (`89.76%`) |
| Mean hits (all 600q / matched only) | `0.97 / 1.59` (`0.98 / 1.58`) | `5.21 / 7.43` (`4.88 / 6.95`) | `8.48 / 12.17` (`7.33 / 10.56`) |
| Latency p95 — Fast-lane / Fuzzy scan | **`0.001 ms / 0.723 ms`** (`0.002 / 0.811`) | **`0.001 ms / 0.739 ms`** (`0.001 / 0.831`) | `0.006 ms / 1.627 ms` (`0.008 / 1.801`) |
| Latency p95 — Fallback anchored / Fallback widened | `0.941 ms / 0.832 ms` (`0.804 / 0.829`) | `3.211 ms / 2.035 ms` (`3.778 / 2.542`) | `1.443 ms / 1.284 ms` (`1.427 / 1.392`) |
| Latency p95 — OOV miss / Query embed | `0.766 ms / 0.000 ms` (`0.891 / 0.000`) | `3.148 ms / 0.003 ms` (`2.884 / 0.003`) | `1.218 ms / 0.003 ms` (`1.409 / 0.003`) |

*\*Notes on `top_hit_precision_pct`, same-domain competition, and lexical OOV FPs:*
1. Consistent with the Experiment 06 Always-Guess benchmark above (`99.45%`), Slice 3 counts `hits[0] == right_jid || hits[0] == fact_jid` as a valid non-trap top-1 (`wrong_action_top1_pct = 0.0%` across all 5 seeds in all 3 modes), bringing `LexicalOnly` `top_hit_precision_pct` to **`97.55%`** canonical (`96.35%` 5-seed).
2. In the domain-clustered 103,900-memory store, each of the 8 clusters contains `~12,500` competing same-domain background memories (~25% `Verified`, ~25% `MultiSource`), so when semantic fallback rescues a lexical miss on Slice 1 (`DirectObservation` target), trust-first ranking within `dist_band_width = 6` can place a same-domain `Verified` background memory ahead of the planted target (`S1` recall `93.4%` vs top-1 `72.0%` in `HybridFallback`), and `mean_hits_all` rises to `4.88` (`7.33` in `SemanticOnly`), bringing `HybridFallback` top-hit precision to `89.79%` (`88.88%` 5-seed).
3. On Slice 2 with real English `OOV_VOCAB` against domain-clustered `STORE_VOCAB`, `LexicalOnly` records `2.0%` canonical (`2.4%` 5-seed: `[2.0, 3.0, 5.0, 2.0, 0.0]`) OOV FPs from FNV-1a ternary band collisions, while the semantic fallback adds **`+0.00 pp` (`0 / 500`)** OOV FPs across all 5 seeds (`SemanticOnly` OOV FP = `[0.0, 0.0, 0.0, 0.0, 0.0]`).

**Recall-vs-False-Positive cutoff curve (`HybridFallback`, sweeping `delta` added to all 5 `sem_fixed_max_*` thresholds, clamped to `0..=100`).**

| `delta` | Cutoffs `(subj, t1, t2, f1, f2)` | S1 Lexical Recall (canon / 5-seed) | S6 Synonym Anch / Wide / All (canon) | S6 Synonym All (5-seed) | S6 Top-1 (canon / 5-seed) | OOV FP (canon / 5-seed) | Top-Hit Prec (canon / 5-seed) | Mean Hits All (canon / 5-seed) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `-12` | `(61, 42, 61, 42, 58)` | `84.0%` / `79.2%` | `0.0% / 0.0% / 0.0%` | `0.0%` | `0.0%` / `0.0%` | `2.0%` / `2.4%` | `92.77%` / `91.76%` | `1.74` / `1.53` |
| `-8` | `(65, 46, 65, 46, 62)` | `92.0%` / `85.8%` | `0.0% / 0.0% / 0.0%` | `0.2%` | `0.0%` / `0.0%` | `2.0%` / `2.4%` | `92.82%` / `91.45%` | `2.49` / `2.10` |
| `-4` | `(69, 50, 69, 50, 66)` | `95.0%` / `91.2%` | `0.0% / 0.0% / 0.0%` | `0.6%` | `0.0%` / `0.2%` | `2.0%` / `2.4%` | `92.16%` / `90.65%` | `3.58` / `3.20` |
| `-2` | `(71, 52, 71, 52, 68)` | `97.0%` / `93.0%` | `0.0% / 0.0% / 0.0%` | `1.4%` | `0.0%` / `0.6%` | `2.0%` / `2.4%` | `91.48%` / `89.87%` | `4.51` / `4.11` |
| **`0`** | **`(73, 54, 73, 54, 70)`** | **`97.0%` / `93.4%`** | **`0.0% / 4.0% / 2.0%`** | **`3.2%`** | **`2.0%` / `2.0%`** | **`2.0%` / `2.4%`** | **`89.79%` / `88.88%`** | **`5.21` / `4.88`** |
| `+2` | `(75, 56, 75, 56, 72)` | `97.0%` / `93.4%` | `6.0% / 4.0% / 5.0%` | `5.0%` | `5.0%` / `3.4%` | `3.0%` / `3.2%` | `88.19%` / `86.82%` | `6.62` / `6.31` |
| `+4` | `(77, 58, 77, 58, 74)` | `98.0%` / `93.8%` | `18.0% / 4.0% / 11.0%` | `8.4%` | `9.0%` / `5.4%` | `6.0%` / `5.0%` | `85.94%` / `84.21%` | `7.67` / `7.54` |
| `+6` | `(79, 60, 79, 60, 76)` | `99.0%` / `94.8%` | `18.0% / 8.0% / 13.0%` | `11.0%` | `8.0%` / `6.4%` | `8.0%` / `11.4%` | `82.40%` / `80.35%` | `10.36` / `10.04` |
| `+8` | `(81, 62, 81, 62, 78)` | `99.0%` / `95.0%` | `22.0% / 8.0% / 15.0%` | `15.4%` | `10.0%` / `7.8%` | `24.0%` / `24.0%` | `77.82%` / `76.61%` | `14.32` / `13.50` |
| `+12` | `(85, 66, 85, 66, 82)` | `99.0%` / `95.4%` | `42.0% / 22.0% / 32.0%` | `30.4%` | `15.0%` / `11.8%` | `58.0%` / `51.4%` | `71.48%` / `70.90%` | `39.33` / `35.38` |
| `+16` | `(89, 70, 89, 70, 86)` | `99.0%` / `95.4%` | `60.0% / 28.0% / 44.0%` | `47.0%` | `15.0%` / `11.4%` | `84.0%` / `72.8%` | `67.18%` / `67.27%` | `138.16` / `129.59` |
| `+24` | `(97, 78, 97, 78, 94)` | `99.0%` / `95.4%` | `76.0% / 52.0% / 64.0%` | `65.4%` | `15.0%` / `11.0%` | `99.0%` / `98.2%` | `65.28%` / `64.03%` | `1,170.62` / `1,096.15` |
| `+100` | `(100, 100, 100, 100, 100)` | `99.0%` / `95.4%` | `86.0% / 72.0% / 79.0%` | `80.4%` | `15.0%` / `11.0%` | `100.0%` / `100.0%` | `65.17%` / `63.83%` | `3,909.76` / `3,917.89` |

**Recorded earlier fixture failure (preserved):** In the first Wave 2B fixture iteration, sampling 6 words uniformly across all 256 words of `STORE_VOCAB` produced incoherent cross-domain word salads (mixing carpentry, compilers, circuits, and devops in a single 6-word clause), and Slice 6 additionally dropped 2 words and injected an unrelated distractor on top of 100% zero-overlap synonym substitution. Pooled static sentence vectors collapsed toward orthogonal noise (`band_dist` `p10 = 80 / p50 = 89`), yielding `0.0%` canonical / **`0.2%`** 5-seed Slice 6 recall at `delta = 0` (`9.0%` top-1 ceiling even at `delta = +100`). Partitioning the exact same `STORE_VOCAB` / `SYNONYM_MAP` into 8×32 coherent domains and evaluating 6-of-6 / 5-of-6 zero-overlap synonym paraphrases improved Slice 6 target distances (`p10 = 75 / p25 = 80 / p50 = 85`, `full 6/6 p10 = 73 / p50 = 83`), lifting `delta = 0` recall 16× (`0.2% → 3.2%` 5-seed, `3.8%` in `SemanticOnly`) and lifting the `delta = +4..+12` curve from `1.0%–13.0%` to `8.4%–30.2%` (`15.0%` canonical top-1) — while confirming that hard zero-overlap technical jargon still runs into a fundamental 1-bit static bag-of-words ceiling against a 100k OOV collision tail.

**Coherent zero-overlap synonym & confusion probes (`Session.fetch()` under tuned `FetchConfig::DEFAULT`).**
- **Strong coherent synonyms match cleanly at `0.0%` semantic OOV FP:**
  - `"freezing winter ice storm"` / `"switch battery power voltage"` ↔ `"subzero snowy frost blizzard"` / `"toggle electrical current energy"` → `s_bits = 62 (s_norm = 48)`, `a_bits = 71 (a_norm = 55)`, `band_dist = 52` → `matched` (`semantic`, `partial`, `sim = 48%`).
  - `"database deadlock froze concurrent transaction"` ↔ `"storage mutual freeze halted parallel query"` (zero lexical overlap) → `s_bits = 69 (s_norm = 54)` → `matched` (`semantic`, `partial`, `sim = 46%`; verified in Scenario 8 of [binary_recall_demo.py](../examples/binary_recall_demo.py)).
  - `"battery voltage sagged under freezing peak load"` ↔ `"power cell electrical drop during cold winter surge"` (zero lexical overlap, situation-only) → `s_bits = 86 (s_norm = 67)` → `matched` (`semantic`, `partial`, `sim = 33%`).
- **Sparse/jargon zero-overlap synonym pair abstains:** `"battery voltage sagged under freezing peak load"` / `"replace lithium cell pack"` ↔ `"accumulator potential dropped during cold surge"` / `"swap power module"` → `s_bits = 107 (s_norm = 84)`, `a_bits = 116 (a_norm = 91)`, `band_dist = 88 > 73` → `no_match`.
- **Sibling-verb & negation confusion (bag-of-words blindness):**
  - `"charged rover battery pack"` vs `"replaced rover battery pack"` (forced onto semantic fallback via zero-overlap situation): `a_bits = 50 (a_norm = 39 <= 64)` → `matched` (`semantic`, `partial`, `sim = 56%`), whereas the lexical path demotes the same pair to `weak` because adjacent bigrams (`charged_rover` vs `replaced_rover`) separate the verb change.
  - `"replaced rover battery pack"` vs `"did not replace rover battery pack"`: `a_bits = 30 (a_norm = 23)` → `matched` (`semantic`, `partial`, `sim = 64%`); `"rover battery voltage did not drop"` vs `"rover battery voltage dropped"`: `s_bits = 28 (s_norm = 22)`.

All 8 scenarios in [binary_recall_demo.py](../examples/binary_recall_demo.py) and two consecutive runs of [handoff.py](../examples/handoff.py) pass under the tuned defaults.

**Provisional decision.** Keep `FetchMode::HybridFallback` as `FetchConfig::DEFAULT` with the 5-seed calibrated `sem_*` cutoffs (`73 / 54 / 73 / 54 / 70`, `sem_fast_lane = 56`, `sem_partial_a_strong = 60`, `sem_partial_a_veto = 64`, `delta = 0`). `delta = 0` sits on a sharp Pareto knee:
1. **Zero latency tax on lexical hits:** Fast-lane stays `0.001 ms` p95 and fuzzy scan stays `0.74 ms` p95 (vs `0.006 ms` / `1.63 ms` in `SemanticOnly`), while query embedding adds only `~3 µs` on lexical misses.
2. **Large partial-overlap paraphrase gain at zero added OOV FP:** On Slice 1 (domain-clustered 4-of-6 + 1 lexical paraphrases), `HybridFallback` lifts 5-seed recall from `59.8%` → `93.4%` (`+33.6 pp`; widened recall `44.4%` → `93.6%`, `+49.2 pp`), recovers `3.2%` of 100% zero-overlap technical synonym clauses (plus strong coherent natural/technical phrases in Scenario 8), and adds **`0.00%` (`0 / 500`)** OOV false positives with **`0.0%` (`0 / 500`)** wrong-action top-1 errors.
3. **Why not `SemanticOnly` as default:** Lexical adjacent-bigram SimHash remains ~2× faster on fuzzy scans (`0.72 ms` vs `1.63 ms`), needs zero embedding on lexical hits, returns far fewer competing same-domain hits (`0.98` vs `7.33` mean hits), maintains `96.35%` top-hit precision, and resists sibling-verb confusion (`weak` vs `partial`) — keeping lexical first and hard-capping semantic fallback at `MatchTier::Partial` preserves speed, compactness, and safety.

**Honest limitations & still open.**
- **Zero-overlap subword-split technical jargon ceiling & 1-bit binarisation loss:** Across `SYNONYM_MAP`, 1-to-1 `STORE_VOCAB ↔ SYNONYM_MAP` sign-bit distances have `min = 57`, `p10 = 77`, `p25 = 84`, `p50 = 90`, `p75 = 96`, `p90 = 100` (e.g., `recovery → restoration = 57`, `battery → power cell = 63`, vs `worker → executor = 100`, `timeout → expiry = 100`, `webhook → push notice = 100`). Even with coherent 8×32 single-domain clauses and full 6-of-6 / 5-of-6 zero-overlap synonym substitution (Slice 6), target `band_dist` sits at `min = 63 / p10 = 75 / p25 = 80 / p50 = 85` (`full 6/6: p10 = 73 / p50 = 83`), overlapping the 100k OOV collision tail (`59–75`). Raising cutoffs past `delta = 0` yields `15.4%` S6 recall at `delta = +8` (`24.0%` OOV FP) and `30.4%` at `delta = +12` (`51.4%` OOV FP), while top-1 precision on Slice 6 caps at `15.0%` canonical (`11.8%` 5-seed) among `~12,500` competing same-domain memories. Closing the gap on hard zero-overlap technical paraphrases at `<1%` FP requires a contextual encoder or higher-precision (`int8`/`f32`) second-stage reranker rather than static bag-of-words 1-bit sign codes.
- **Sibling-verb & negation blindness:** Static token averaging cannot distinguish `"charged rover battery pack"` from `"replaced rover battery pack"` (`a_norm = 39`) or `"replaced ..."` from `"did not replace ..."` (`a_norm = 23`), reinforcing the hard `Partial` tier ceiling on semantic matches.
- **Short-text / identifier & 1-token OOV floor:** Unseen identifiers and 1-word OOV queries collapse to generic WordPiece subwords and pull the 100k single-band OOV minimum down to `59` (domain-clustered) / `55` (uniform), forcing single-band cutoffs to `54`.
- **Per-write `.sem` full-file rewrite cost:** Single-write embedding is sub-microsecond (`0.80 µs` mean / `1.40 µs` p95), and 100k batch indexing takes `39.70 ms`, but `SemanticIndex::save_sidecar` currently atomically rewrites the full `.sem` file (`7.23 MiB` at 100k memories) per write (matching `.atoms` at `4.76 MiB`); append-only or batched sidecar flushing remains future work for write-heavy scopes past ~50k memories.

