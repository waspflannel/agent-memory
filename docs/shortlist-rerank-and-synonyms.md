# Shortlist Reranking & Scoped Learned Term Relationships (MEM-15)

**Date:** December 17, 2026 · **Branch:** `feat/shortlist-rerank-synonyms`

## 1. Higher-Precision Shortlist Reranking (`~256 -> ~32`)

### Design & Approach Comparison

Stage 1a uses the existing 1-bit sign-binarised `.sem` sidecar (`CRTXSEM1`, `73 B` disk / `78 B` RAM per memory) with asymmetric float-query vs. stored-sign LUT scoring (`src/semantic.rs`) and relaxed coarse cutoffs (`sem_coarse_slack = 8`) to collect a bounded shortlist of at most `256` candidates (`sem_shortlist_cap = 256`). Shortlist retention prioritizes `(is_host_trusted DESC, !is_copied DESC, coarse_eff_dist ASC, proof DESC, journal_id DESC)` so unverified LLM notes or `FLAG_COPIED` clones can never evict original host memories, and live heap-cutoff pruning avoids transcendental work on atoms worse than the 256th best trusted candidate.

Stage 1b reranks the `<= 256` shortlisted candidates at higher precision and finalizes down to at most `32` primary roots (`sem_rerank_cap = 32`, preserving paired exceptions and opposing-outcome siblings) before passing every hit through Stage C (unified verify gate) and Stage D (conflict status and `omitted_conflict_ids`).

Three reranking backends were benchmarked on the canonical 100k domain-clustered corpus (`seed = 0xC07E_5F37_91A2_D40B`, `potion-base-8M`):

| Rerank Strategy | Extra Storage / Memory | Total `.sem` / Memory | 256-Cand Rerank p95 | Slice 6 Recall @ 0% Sem FP | Slice 6 Top-1 |
|---|---:|---:|---:|---:|---:|
| 1-bit asymmetric (baseline, no rerank) | `0 B` | `73 B` disk / `78 B` RAM | `0.000 ms` | `7.0%` (`10%` anch / `4%` wide) | `6.0%` |
| 4-bit stored scalar quantized (`2×132 B`) | `+264 B` (`+231 B` compact) | `337 B` disk / `342 B` RAM | `0.095 ms` | `~25–27%` (probe) | `~14%` |
| 8-bit stored scalar quantized (`2×260 B`) | `+520 B` (`+455 B` compact) | `593 B` disk / `598 B` RAM | `0.099 ms` | `~25%` (probe) | `~13%` |
| **On-demand local potion `f32` re-embed (default)** | **`0 B`** | **`73 B` disk / `78 B` RAM** | **`0.38–0.41 ms`** (batched SQLite + `encode_flat`) | **`19.0%` (`34%` anch / `4%` wide)** at strict 0% Sem FP (`22%` at 1% Sem FP) | **`12.0%`** (`13.0%` sem-only) |

### Chosen Default: On-Demand Local `potion-base-8M` `f32` Re-Embedding

On-demand `f32` re-embedding won by measurement:
- **Zero extra storage per memory:** preserves the compact `73 B` disk / `78 B` RAM `.sem` sidecar (4.6× smaller than 4-bit and 8.1× smaller than 8-bit) with no sidecar schema change and no write-time quantization overhead.
- **Exact `f32` cosine precision:** achieves essentially identical recall/precision to 4-bit/8-bit stored vectors with zero quantization error.
- **Sub-millisecond rerank latency:** batched SQLite `position IN (...)` text fetch + `SemanticEncoder::embed_batch_unit_float` takes `~0.38–0.41 ms` p95 for a full 256-candidate shortlist (and `< 0.05 ms` on small scopes or fast-lane-narrowed slices), keeping 100k fallback p95 latency under `4.5 ms`.
- **Lock hygiene:** `Session::fetch` releases the `SharedScope` read lock before executing the batched SQLite text fetch.

### Calibrated Rerank Cutoffs (`FetchConfig::DEFAULT`)

- `sem_rerank_enabled = true`, `sem_shortlist_cap = 256`, `sem_rerank_cap = 32`, `sem_coarse_slack = 8`
- `sem_rerank_max_subject = 76`
- `sem_rerank_max_topic_single = 58`, `sem_rerank_max_topic_dual = 72`
- `sem_rerank_max_fuzzy_single = 56`, `sem_rerank_max_fuzzy_dual = 70`
- Semantic hits remain hard-capped at `MatchTier::Partial` (never `Strong`).

---

## 2. Scoped, Reversible Learned Term Relationships (`src/terms.rs`)

### Data Model & SQLite Source of Truth

Three strictly scope-keyed SQLite tables store all learned term equivalences (`term_a < term_b`, normalized lowercase collapsed-whitespace phrases):
- `term_relationships(scope, term_a, term_b, confirmed_by_correction, withdrawn, withdrawn_by, withdrawn_reason, updated_seq)`
- `term_relationship_evidence(id, scope, term_a, term_b, source, event_id, event_position, origin_id, lineage_id, effective_origin, note)`
- `term_relationship_exceptions(scope, term_a, term_b, context, reason, evidence_event_id, origin_id, lineage_id)`

`scope_index_state` gains `terms_version` (migrated idempotently on open) so `SharedScope` caches active confirmed rules in RAM and refreshes automatically across sessions and processes when `terms_version` advances.

### Support Counting, Confirmation, Exceptions & Withdrawal

- **Independent origin & lineage counting:** Support counts distinct `effective_origin` values (`lineage_id` if non-empty, else `origin_id`, else `author`) across supporting evidence. When `evidence_event_id` is supplied, Cortex verifies the event exists in `scope` and resolves its stored `(origin_id, lineage_id, effective_origin)` from `events`. Two workers sharing a checkpoint `lineage_id` collapse to `support = 1`.
- **Outcome vs. explicit correction:**
  - `source = "outcome"`: starts as `"candidate"` at `support = 1` (not used for expansion) and automatically promotes to `"confirmed"` once `support >= 2` independent origins corroborate it. Events with `outcome == "failed"` are rejected as positive outcome evidence.
  - `source = "correction"`: trusted Host correction immediately confirms the relationship (`status = "confirmed"`, `confirmed_by_correction = true`) while still tracking exact independent-origin `support`.
- **Exceptions:** `add_term_exception(term_a, term_b, context, *, reason=None, evidence_event_id=None)` records a context phrase/topic/subject that suppresses expansion whenever it matches the query (`topic`, `subject`, or whole-word phrase in `situation`/`action`). `remove_term_exception` reverses an exception.
- **Reversible withdrawal:** `withdraw_term_equivalence(term_a, term_b, *, reason=None)` marks `withdrawn = 1` (`status = "withdrawn"`) and immediately stops query expansion. Passive `"outcome"` evidence never silently un-withdraws a withdrawn pair; only an explicit Host `"correction"` can restore it.
- **Trust boundary:** Only Host `Session` may learn, add/remove exceptions, or withdraw term relationships. `LlmSession` has read-only inspection (`get_term_equivalence`, `list_term_equivalences`) and benefits from host-confirmed equivalences during `fetch()`.

### Query Expansion & Invariant Preservation

- Only `"confirmed"` (non-withdrawn, non-excepted) direct relationships expand queries in `Session::fetch` (1-hop whole-phrase replacement, no transitive chaining, capped at `MAX_EXPANDED_VARIANTS = 4`).
- Original and expanded query variants are merged in lexical search and (when fallback runs) in the bounded 256-candidate semantic shortlist + f32 reranker.
- Every surviving hit — lexical, semantic-reranked, or synonym-expanded — still passes through the single unified verify gate (`verify_hit_gate`) against the original compiled query, and Stage D preserves `status = "conflicted"` and `omitted_conflict_ids` before `max_results` / `max_chars` packing.

### Public API Summary (Rust & Python)

Host `Session`:
- `learn_term_equivalence(term_a, term_b, *, source="outcome", evidence_event_id=None, note=None) -> TermRelationship`
- `add_term_exception(term_a, term_b, context, *, reason=None, evidence_event_id=None) -> TermRelationship`
- `remove_term_exception(term_a, term_b, context) -> TermRelationship`
- `withdraw_term_equivalence(term_a, term_b, *, reason=None) -> TermRelationship`
- `get_term_equivalence(term_a, term_b) -> TermRelationship | None`
- `list_term_equivalences(*, include_candidates=False, include_withdrawn=False) -> list[TermRelationship]`

Read-only on `LlmSession`:
- `get_term_equivalence(term_a, term_b) -> TermRelationship | None`
- `list_term_equivalences(*, include_candidates=False, include_withdrawn=False) -> list[TermRelationship]`
