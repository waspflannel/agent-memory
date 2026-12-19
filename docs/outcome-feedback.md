# Outcome Feedback (`Session.record_feedback`)

This guide documents Cortex's host-only outcome feedback API (`Session.record_feedback(...)`), its append-only SQLite storage, when a host application such as an agent host should call it, and the future (currently disabled) usefulness tie-breaker and automatic synonym-learning hooks.

## 1. Why Outcome Feedback Exists

Cortex's `events` table records whether an **original action** worked (`outcome = "worked" | "failed" | "partial" | "unknown"`). That observation belongs to the past episode that produced the memory.

It does **not** record whether **recalling** that memory later helped another decision succeed. Those are separate observations:

- A historically successful procedure (`outcome = "worked"`) can be **irrelevant** in a different context or **harmful** when misapplied.
- A historically failed warning (`outcome = "failed"`) can **help** a later agent avoid repeating the same mistake.

`Session.record_feedback(...)` records that downstream decision-level evidence durably in an append-only SQLite table, without mutating the original event, changing the 48-byte binary atom, or altering retrieval ranking.

## 2. API Overview (Host-Only)

Outcome feedback is strictly **host-only**. It is exposed on `Session` (Host role) and intentionally absent from `LlmSession` (untrusted LLM role). In Rust, calling any feedback method on an LLM-role `Session` returns `ValidationError::UnauthorizedFeedback`.

### Python

```python
from cortex_memory import Session

session = Session("memory.sqlite", scope="build-abc", identity="agent-host")

# 1. Record feedback after a decision settles and its outcome event is stored.
rec = session.record_feedback(
    decision_id="run-42-step-18",
    memory_event_id="experience-105",
    outcome_event_id="experience-219",
    verdict="helped",
)

assert rec.verdict == "helped"
assert rec.memory_event_id == "experience-105"
assert rec.outcome_event_id == "experience-219"
assert rec.effective_origin  # captured from experience-219

# 2. Inspect append-only records (all filters optional).
rows = session.list_feedback(memory_event_id="experience-105")
helped_rows = session.list_feedback(verdict="helped")

# 3. Reconstruct verdict & independent-origin counts purely from feedback rows.
summary = session.feedback_summary("experience-105")
scope_summary = session.feedback_summary()
```

#### Method signatures

- `Session.record_feedback(decision_id, memory_event_id, outcome_event_id, verdict, *, note=None) -> FeedbackRecord`
- `Session.list_feedback(*, memory_event_id=None, decision_id=None, outcome_event_id=None, verdict=None) -> list[FeedbackRecord]`
- `Session.feedback_summary(memory_event_id=None) -> FeedbackSummary`

### Rust

```rust
use cortex_memory::{FeedbackRequest, FeedbackVerdict, Session};

let rec = session.record_feedback(FeedbackRequest {
    decision_id: "run-42-step-18",
    memory_event_id: "experience-105",
    outcome_event_id: "experience-219",
    verdict: FeedbackVerdict::Helped,
    note: None,
})?;

let rows = session.list_feedback(Some("experience-105"), None, None, None)?;
let summary = session.feedback_summary(Some("experience-105"))?;
```

### `FeedbackRecord`

| Field | Type | Meaning |
| --- | --- | --- |
| `id` | `int` | Monotonic append-only SQLite row ID |
| `scope` | `str` | Session namespace scope |
| `decision_id` | `str` | Host-supplied decision identifier (`1..=128` trimmed non-control chars) |
| `memory_event_id` | `str` | Retrieved memory `event_id` referenced by this feedback |
| `memory_position` | `int` | Journal `position` of `memory_event_id` in `events` |
| `outcome_event_id` | `str` | Subsequent observed outcome `event_id` in `events` |
| `outcome_position` | `int` | Journal `position` of `outcome_event_id` in `events` (`> memory_position`) |
| `verdict` | `str` | `"helped"`, `"hurt"`, `"irrelevant"`, or `"inconclusive"` |
| `origin_id` | `str` | Writer `origin_id` captured from `outcome_event_id` (falls back to `author` on legacy rows) |
| `lineage_id` | `str \| None` | Optional checkpoint/clone `lineage_id` captured from `outcome_event_id` |
| `effective_origin` | `str` | Independent-origin key (`lineage_id` if present, else `origin_id`, else `author`) captured from `outcome_event_id` |
| `note` | `str \| None` | Optional short host note (`<= 512` bytes, no control characters) |

`FeedbackRecord` also provides `.to_dict()`.

### `FeedbackSummary`

Reconstructed directly from `outcome_feedback` rows (no mutable summary cache):

| Field | Type | Meaning |
| --- | --- | --- |
| `scope` | `str` | Session namespace scope |
| `memory_event_id` | `str \| None` | Target memory ID, or `None` for the full scope |
| `helped` | `int` | Count of `"helped"` feedback rows |
| `hurt` | `int` | Count of `"hurt"` feedback rows |
| `irrelevant` | `int` | Count of `"irrelevant"` feedback rows |
| `inconclusive` | `int` | Count of `"inconclusive"` feedback rows |
| `total` | `int` | Total feedback rows |
| `helped_origins` | `int` | Distinct `effective_origin` count across `"helped"` rows |
| `hurt_origins` | `int` | Distinct `effective_origin` count across `"hurt"` rows |
| `distinct_origins` | `int` | Distinct `effective_origin` count across all rows |

`FeedbackSummary` also provides `.to_dict()`.

## 3. Verdicts

Exactly four canonical verdicts are accepted (case-insensitive after trimming):

| Verdict | Meaning |
| --- | --- |
| `"helped"` | The retrieved memory contributed to a successful decision. |
| `"hurt"` | Applying the retrieved memory contributed to a failure. |
| `"irrelevant"` | The agent explicitly evaluated the memory and found it inapplicable. |
| `"inconclusive"` | The observed outcome could not establish whether the memory was useful. |

Original event outcomes (`"worked"`, `"failed"`, `"partial"`, `"unknown"`) are **intentionally rejected** as feedback verdicts so the two concepts never get conflated.

## 4. Guarantees & Semantics

- **Scoped references & causal order**: Both `memory_event_id` and `outcome_event_id` must already exist in `events` within the session's `scope`, must be distinct, and the outcome event must have been committed after the memory event (`outcome_position > memory_position`).
- **Idempotency per `(scope, decision_id, memory_event_id)`**:
  - Resubmitting the exact same `(decision_id, memory_event_id, outcome_event_id, verdict, note)` returns the existing `FeedbackRecord` with the same `id` and writes zero duplicate rows.
  - Resubmitting the same `(decision_id, memory_event_id)` with a different `outcome_event_id`, `verdict`, or `note` fails with `ValueError` (`Error::FeedbackConflict`) rather than mutating the existing row, preserving strict append-only integrity.
  - One decision may record feedback for multiple distinct memories (`decision_id` same, `memory_event_id` different), and one memory may accumulate feedback across many distinct decisions.
- **Origin & lineage from the observed outcome**: `origin_id`, `lineage_id`, and `effective_origin` are always read from the stored `outcome_event_id` row in `events` — not from the calling host session. Even if a single coordinator session submits feedback on behalf of multiple workers, each record preserves the worker origin/lineage that actually observed the outcome. Shared checkpoint/clone lineages collapse to `lineage_id` in `effective_origin`.
- **Serialized & durable**: Writes run inside an `IMMEDIATE` transaction on the coordinator's serialized writer connection (`PRAGMA synchronous = FULL`, WAL mode).

## 5. When the Host Should Call `record_feedback()`

The host retains the `FetchResponse` in memory for the duration of a decision and reports only which memories were actually used or explicitly evaluated **after settlement**:

1. **During decision setup (after `fetch()`)**:
   - Hold the `FetchResponse` hits (especially each `hit.event_id`) and the host's `decision_id` (for example `f"{run_id}-step-{step_id}"` or `f"{run_id}-task-{task_id}-attempt-{n}"`) in ephemeral decision state.
   - **Do NOT persist every fetch.** Cortex intentionally does not log raw fetch impressions.
2. **During decision execution**:
   - Track which retrieved memory IDs the planner/decider actually relied on, and optionally which ones it explicitly inspected and ruled out as inapplicable.
   - **Never treat an ignored or unconsulted search hit as negative feedback.** Silence / non-use is not `"hurt"` and is not `"irrelevant"`.
3. **After settlement (once the outcome event is committed)**:
   - First persist the settled outcome observation via `Session.remember(...)` or `Session.write(...)`, obtaining its `outcome_event_id`.
   - Then call `session.record_feedback(...)` once per actually-used (or explicitly-evaluated) memory:

| Settlement case | Call `record_feedback()`? | Verdict |
| --- | --- | --- |
| Memory was used and the decision succeeded | Yes | `"helped"` |
| Memory was applied and contributed to a failed action/stall | Yes | `"hurt"` |
| Agent explicitly inspected the memory and rejected it as inapplicable to the current situation | Yes (only when explicitly evaluated) | `"irrelevant"` |
| Memory was used, but settlement was interrupted, timed out, or ambiguous | Yes | `"inconclusive"` |
| Memory appeared in `fetch().hits` but was ignored / never used | **No** | — |
| Settlement produced no durable outcome event (e.g. skipped routine telemetry) | **No** | — |

4. **Safe retries**: If a settlement hook retries after a crash or transient error, replaying the same `record_feedback(...)` calls is completely idempotent.

## 6. Ranking Policy Now & Future Bounded Usefulness Tie-Breaker (Designed, Not Enabled)

### Current behavior: collect only

Recording feedback **does not change retrieval ranking, scoring, tiers, conflict detection, or the 48-byte atom**. A `fetch(...)` query produces identical hits and ordering before and after feedback is recorded.

### Future bounded usefulness tie-breaker (design only — NOT enabled)

When enough multi-origin feedback has been collected, a later opt-in step may introduce a **bounded usefulness tie-breaker** during candidate ordering with the following non-negotiable invariants:

1. **Tie-breaker only among similarly relevant, equally eligible candidates**:
   - Applies strictly *after* match tier (`Strong` / `Partial` / `Weak`), quantized distance band (`eff_dist / dist_band_width`), and trust/proof tier (`ProofLevel`).
   - It may only break ties among candidates that are already equally eligible and within the same relevance band.
2. **Independent-origin minimum (`>= 2` origins)**:
   - Requires at least `MIN_USEFULNESS_TIEBREAK_ORIGINS = 2` distinct `effective_origin`s (`helped_origins >= 2` for positive tie-break, `hurt_origins >= 2` for negative tie-break).
   - Single-origin feedback or repeated feedback from clones sharing one `lineage_id` produces a tie-break score of `0`.
3. **Strict separation of concerns**:
   - Usefulness is kept separate from `ProofLevel`, lexical/semantic relevance distance, and original event `Outcome` (`worked` / `failed`).
   - High usefulness never promotes `Unverified` notes above `DirectObservation`/`Verified` evidence and never turns a `Weak`/`Partial` hit into `Strong`.
4. **Hard non-override invariants**:
   - Never overrides constraint mismatches (`verify_status == "mismatch"` / `opposite_action`).
   - Never suppresses or hides conflict warnings (`status == "conflicted"` / `omitted_conflict_ids`).
   - Never breaks rule/exception pairing (`paired_with` / `exception_ids`).
   - Never overrides temporal validity intervals (`valid_from` / `valid_until`) or supersession retirements.
5. **Bounded magnitude**:
   - Quantized to a small signed integer range (for example `-2..=+2` from net independent-origin evidence `clamped(helped_origins - hurt_origins)` once the `>= 2` origin threshold is met), preventing runaway popularity loops.
6. **100% reconstructible from append-only records**:
   - All aggregates are computed directly from `outcome_feedback` rows (`FeedbackSummary::from_records` / SQL grouping by `effective_origin`).
   - No mutable counters are stored on `events` or inside the 48-byte atom; deleting any future in-memory cache and re-reading `outcome_feedback` reproduces the exact same aggregate.

## 7. Future Hook: Automatic Synonym Learning

A subsequent step will mine `"helped"` feedback to propose and corroborate scoped term equivalences (`src/terms.rs`). Each row in `outcome_feedback` already stores everything required without further schema changes:

- `scope` + `verdict` (indexed by `outcome_feedback_verdict(scope, verdict, id)`) to scan `"helped"` records in a scope.
- `decision_id` to group feedback within one decision.
- `memory_event_id` / `memory_position` to inspect the retrieved memory's wording, topic, subject, situation, and action.
- `outcome_event_id` / `outcome_position` to inspect the settled outcome's wording and verify it succeeded.
- `origin_id`, `lineage_id`, and `effective_origin` to count independent-origin support (`>= 2` origins) before confirming any learned equivalence.

## 8. Storage & Legacy DB Migration

SQLite remains authoritative. Opening any existing database runs `init_feedback_tables(db)` automatically in place:

```sql
CREATE TABLE IF NOT EXISTS outcome_feedback (
    id               INTEGER PRIMARY KEY,
    scope            TEXT NOT NULL,
    decision_id      TEXT NOT NULL,
    memory_event_id  TEXT NOT NULL,
    memory_position  INTEGER NOT NULL,
    outcome_event_id TEXT NOT NULL,
    outcome_position INTEGER NOT NULL,
    verdict          TEXT NOT NULL
        CHECK(verdict IN ('helped', 'hurt', 'irrelevant', 'inconclusive')),
    origin_id        TEXT NOT NULL,
    lineage_id       TEXT NOT NULL DEFAULT '',
    effective_origin TEXT NOT NULL,
    note             TEXT NOT NULL DEFAULT '',
    UNIQUE(scope, decision_id, memory_event_id)
) STRICT;
```

- **Legacy databases migrate cleanly in place** on first open with zero data loss; existing events without `origin_id`/`lineage_id` resolve their `origin_id` and `effective_origin` from `author`.
- **48-byte binary atom is unchanged.** Neither `.atoms` nor `.sem` sidecars are modified by feedback writes.
