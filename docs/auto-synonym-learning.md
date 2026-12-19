# Automatic Scoped Synonym Learning

This guide documents Cortex's automatic scoped synonym-learning pipeline (`src/terms.rs`, `src/feedback.rs`), optional retrieval attribution (`RetrievalAttribution`), harmful-expansion inspection flags, and the tightened positive outcome-evidence requirements for both automatic and manual term learning.

## 1. Overview & Lifecycle

Previously, `src/terms.rs` supported scoped term equivalences (`learn_term_equivalence`, `add_term_exception`, `withdraw_term_equivalence`) with independent-origin counting, but the host application had to identify phrase equivalences itself.

With automatic scoped synonym learning, Cortex learns safe scoped equivalences passively from host-verified decision feedback without any host-authored synonym pairs:

1. **Preserve wording at retrieval (`fetch()`)**: Every `FetchHit` carries a frozen `RetrievalAttribution` object (`hit.attribution`, also accessible via `resp.attribution_for(event_id)`). It preserves the **original pre-expansion query wording**, the **matched memory wording**, structured constraints, `match_kind`, and any confirmed term pairs (`applied_terms`) that expanded the query.
2. **Align phrases on `"helped"` feedback (`record_feedback()`)**: When the host reports `verdict="helped"` with `attribution=...` after a settled decision, Cortex aligns the query and memory `situation` and `action` phrases.
3. **Isolate one safe substitution**: A candidate equivalence `(term_a, term_b)` is generated **only** when the query and matched memory share the same grounded subject, pass constraint compatibility, and isolate exactly one meaningful 1–3 word phrase substitution with shared context and zero unsafe differences.
4. **Require a linked worked observation**: Both automatic learning and manual `learn_term_equivalence(..., source="outcome")` require a linked event in `scope` with `outcome == "worked"` and `proof >= "direct_observation"` (`"direct_observation"`, `"multi_source"`, or `"verified"`). `unknown`, `partial`, `failed`, and `unverified` events are never accepted as positive evidence.
5. **Corroborate across independent origins**: Candidate evidence is written to the existing `term_relationships` and `term_relationship_evidence` SQLite tables. A relationship starts as `"candidate"` at `support = 1` (inactive) and promotes to `"confirmed"` once `support >= 2` distinct `effective_origin` values corroborate it (shared checkpoint/clone `lineage_id`s collapse to one origin).
6. **Activate via scoped `terms_version` refresh**: Once confirmed, `scope_index_state.terms_version` increments inside the same transaction and `SharedScope::refresh_term_rules` immediately refreshes the in-memory expansion cache for the current process (and any other process picks up the new `terms_version` on its next read).

Example: if two independent workers reuse a stored `"restart the worker"` procedure (`subject="worker"`) to successfully resolve `"reboot the worker"` requests (each recording a directly observed `"worked"` outcome and calling `record_feedback(..., verdict="helped", attribution=hit.attribution)`), Cortex automatically proposes and confirms `("reboot", "restart")` in that scope and activates it for future queries.

---

## 2. Host API (Python & Rust)

Automatic synonym learning is **host-only** (driven by `Session.record_feedback`, which is absent on `LlmSession`). `LlmSession` retains read-only access to `get_term_equivalence` and `list_term_equivalences` and benefits from host-confirmed equivalences during `fetch()`.

### Python

```python
from cortex_memory import RetrievalAttribution, Session

host = Session("memory.sqlite", scope="build-abc", identity="worker-1")

# 1. Fetch returns hits carrying pre-expansion query + matched memory attribution.
resp = host.fetch(
    "worker hung",
    topic="ops",
    subject="worker",
    action="reboot the worker",
)
hit = resp.hits[0]
attr = hit.attribution  # or resp.attribution_for(hit.event_id)

# 2. Persist the settled worked outcome observation.
host.write(
    "outcome-1",
    "worker hung; rebooted the worker and queue recovered",
    topic="ops",
    subject="worker",
    situation="worker hung",
    action="reboot the worker",
    result="queue recovered",
    kind="experience",
    outcome="worked",
    proof="direct_observation",
)

# 3. Report feedback with retrieval attribution.
rec = host.record_feedback(
    decision_id="run-1-step-4",
    memory_event_id=hit.event_id,
    outcome_event_id="outcome-1",
    verdict="helped",
    attribution=attr,
)

# Inspect what automatic learning did on this call.
assert rec.term_learning is not None
assert rec.term_learning.action == "candidate"  # "confirmed" after 2nd independent origin
assert (rec.term_learning.term_a, rec.term_learning.term_b) == ("reboot", "restart")
assert rec.term_learning.support == 1

# 4. Inspect relationships flagged by harmful ("hurt") feedback.
flagged = host.list_term_equivalences(include_candidates=True, flagged_only=True)
```

`record_feedback(..., attribution=...)` accepts:
- `hit.attribution` (`RetrievalAttribution`, recommended),
- `resp.attribution_for(event_id)` (`RetrievalAttribution | None`),
- a manually constructed `RetrievalAttribution(...)`,
- a `dict` with the same field names, or
- `None` (default — records feedback only, no automatic term learning or flagging).

When a manually constructed `RetrievalAttribution` omits memory wording fields (`memory_situation`, `memory_action`, `memory_subject`, `memory_topic`), Cortex fills them from the authoritative SQLite row for `memory_event_id`. If `attribution.memory_event_id` is set and disagrees with `memory_event_id`, `record_feedback()` raises `ValueError`.

#### Method & Type Additions

- `FetchHit.attribution -> RetrievalAttribution`
- `FetchResponse.attribution_for(event_id: str) -> RetrievalAttribution | None`
- `Session.record_feedback(decision_id, memory_event_id, outcome_event_id, verdict, *, note=None, attribution=None) -> FeedbackRecord`
- `FeedbackRecord.term_learning -> AutoTermOutcome | None`
- `Session.list_term_equivalences(*, include_candidates=False, include_withdrawn=False, flagged_only=False) -> list[TermRelationship]`
- `LlmSession.list_term_equivalences(*, include_candidates=False, include_withdrawn=False, flagged_only=False) -> list[TermRelationship]`
- `TermRelationship` new fields: `needs_inspection: bool`, `inspection_reason: str | None`, `hurt_count: int`, `hurt_origins: int` (plus `.to_dict()`)
- `RetrievalAttribution` fields: `query_text`, `query_topic`, `query_subject`, `query_situation`, `query_action`, `memory_event_id`, `memory_topic`, `memory_subject`, `memory_situation`, `memory_action`, `match_kind`, `applied_terms`, `query_constraint`, `memory_constraint` (plus `.to_dict()`)
- `AutoTermOutcome` fields: `action` (`"none" | "candidate" | "confirmed" | "rejected" | "flagged"`), `term_a`, `term_b`, `reason`, `support`, `flagged_terms` (plus `.to_dict()`)

### Rust

```rust
use cortex_memory::{FeedbackRequest, FeedbackVerdict, Session};

let resp = session.fetch(query)?;
let attr = resp.attribution_for(&hit.event_id);

let rec = session.record_feedback(FeedbackRequest {
    decision_id: "run-1-step-4",
    memory_event_id: &hit.event_id,
    outcome_event_id: "outcome-1",
    verdict: FeedbackVerdict::Helped,
    note: None,
    attribution: attr.as_ref(),
})?;

let flagged = session.list_term_equivalences_filtered(true, false, true)?;
```

---

## 3. Candidate Generation & Safety Exclusions

Automatic learning is intentionally conservative. Every candidate must satisfy **all** of the following gates:

1. **Evidence trust gate**:
   - Linked `outcome_event_id` must have `outcome == "worked"` and `proof >= "direct_observation"`.
   - Retrieved `memory_event_id` must have `proof >= "direct_observation"` and `outcome != "failed"` (unverified LLM notes and failed warnings never teach positive synonyms).
2. **Same grounded subject & compatible topic**:
   - The stored memory must have a non-empty grounded `subject`.
   - Either `query_subject` matches `memory.subject` exactly, or `query_subject` is omitted and `memory.subject` appears grounded in the query wording.
   - If both `query_topic` and `memory.topic` are non-empty, they must match.
   - The substituted phrase itself must not equal the grounded `subject` (prevents equating distinct entities).
3. **Compatible constraints**:
   - The unified verify gate (`verify_hit_gate`) must not return `Mismatch`.
   - Polarity/negation, structured direction, and structured numeric constraints must agree across host constraints and aligned phrases.
4. **Single contiguous meaningful phrase substitution**:
   - Query and memory `situation` and `action` phrases are aligned by longest common prefix and suffix (trimming only outer harmless articles `"the"`, `"a"`, `"an"`).
   - Across `situation` and `action`, at most **one** distinct substitution `(term_a, term_b)` is permitted (the same substitution repeated in both fields is allowed; two different substitutions are rejected as `"multiple_substitutions"`).
   - Pure insertions/deletions and non-contiguous edits (shared tokens inside the differing span) are rejected.
   - Each side must be 1–3 clean words (`>= 2` chars per word), contain at least one meaningful content word, and have at least one shared meaningful content word in the surrounding aligned context.
5. **Explicit dangerous-difference exclusions**:
   - **Negation & polarity**: strict negation words (`not`, `never`, `don't`, `cannot`, ...), privative words (`no`, `none`, `without`, `unless`, `except`, ...), and morphological negation prefixes (`un-`, `non-`, `in-`, `im-`, `ir-`, `il-`, `dis-`, `de-`, `anti-`, `mis-`).
   - **Quantities & numbers**: digits, signed/decimal numbers, comparison operators (`<`, `<=`, `>`, `>=`, `=`, `!=`, `%`), spelled-out numbers, ordinals, quantifiers, and comparatives (`zero`..`billion`, `first`..`tenth`, `once`, `twice`, `single`, `double`, `all`, `more`, `less`, `min`, `max`, `higher`, `lower`, ...).
   - **Units**: time, byte/size, frequency/rate, length, mass, temperature, angle, and generic count units — plus a contextual guard rejecting any substitution immediately following a number or comparison operator.
   - **Direction & order**: arrows (`->`, `=>`), spatial/cardinal/relative directions (`left`/`right`, `up`/`down`, `north`/`south`, `east`/`west`, `inbound`/`outbound`, `upstream`/`downstream`, `ascending`/`descending`, `before`/`after`, `from`/`to`, `in`/`out`, `on`/`off`, ...).
   - **Opposing operations & antonyms**: all opposing pairs in `constraints::operations_are_opposite(...)` plus explicit antonym/non-synonymous operation pairs (`copy`/`move`, `read`/`write`, `start`/`end`, `pause`/`resume`, `commit`/`rollback`, `merge`/`split`, `online`/`offline`, `true`/`false`, ...).
   - **Instance identifiers**: hyphen/underscore/slash IDs differing only by a single-character suffix (e.g. `press-a` vs `press-b`).

---

## 4. Tightened Outcome-Evidence Requirements (`resolve_evidence_event`)

Both automatic learning and manual `Session.learn_term_equivalence(..., source="outcome")` enforce the exact same positive outcome-evidence policy:

| Source | `evidence_event_id` | Required event `outcome` | Required event `proof` | Behavior |
| --- | --- | --- | --- | --- |
| `"outcome"` (manual or auto) | **Required** (must exist in `scope`) | `"worked"` only (`unknown`, `partial`, `failed` rejected) | `"direct_observation"` or stronger (`"unverified"` rejected) | Records candidate evidence; activates at `>= 2` independent `effective_origin`s |
| `"correction"` (explicit Host) | Optional (verified in `scope` if provided) | Any | Any (Host authority) | Immediately confirms, restores if withdrawn, and clears `needs_inspection` |

Calling manual `session.learn_term_equivalence("a", "b", source="outcome")` without `evidence_event_id`, or linking an `unknown`, `partial`, `failed`, or `unverified` event, raises `ValueError` (`ValidationError::InvalidTermRelationship`).

---

## 5. Harmful Results (`hurt`), Inspection Flags & Authoritative Host Controls

- **Flagging on `"hurt"`**: When `record_feedback(..., verdict="hurt", attribution=attr)` is recorded, Cortex flags any existing non-withdrawn term relationships involved in that retrieval:
  1. Every pair in `attr.applied_terms` (confirmed equivalences that actually expanded the query to produce or improve the hit).
  2. If `attr.applied_terms` is empty, any existing relationship isolated by aligning `attr` against the stored memory.
  Each flag writes a deduplicated audit row into `term_relationship_flags` (capturing `decision_id`, `memory_event_id`, `outcome_event_id`, `origin_id`, `lineage_id`, `effective_origin`, and `reason`) and sets `needs_inspection = 1` on `term_relationships`.
- **No silent auto-withdrawal**: Harmful feedback flags relationships for inspection without overriding explicit host policy. The host resolves a flagged relationship explicitly by:
  - calling `withdraw_term_equivalence(a, b, reason=...)` (withdraws the pair, stops expansion, clears `needs_inspection`),
  - calling `add_term_exception(a, b, context, reason=...)` (suppresses expansion in that context), or
  - calling `learn_term_equivalence(a, b, source="correction")` (explicitly re-authorizes the pair and clears `needs_inspection`).
- **Withdrawal & exceptions remain authoritative**:
  - Passive `"helped"` feedback **never** reactivates a withdrawn relationship (it returns `action="rejected", reason="withdrawn"` without modifying the withdrawn row or bumping `terms_version`).
  - Passive `"helped"` feedback in a context covered by an existing `term_relationship_exceptions` rule is rejected (`reason="excepted"`).

---

## 6. Storage & Legacy DB Migration

SQLite remains the sole source of truth and the 48-byte binary atom is unchanged. Opening an existing database migrates cleanly in place inside `init_term_tables(db)`:

- Adds `needs_inspection INTEGER NOT NULL DEFAULT 0` and `inspection_reason TEXT NOT NULL DEFAULT ''` columns to `term_relationships` when absent.
- Creates `term_relationship_flags(id, scope, term_a, term_b, decision_id, memory_event_id, outcome_event_id, origin_id, lineage_id, effective_origin, reason)` with `UNIQUE(scope, term_a, term_b, decision_id, memory_event_id)` and index `term_rel_flags_pair(scope, term_a, term_b)`.
