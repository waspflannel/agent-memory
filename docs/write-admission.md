# Write Admission Policy (`Session.remember`)

This guide documents Cortex's deterministic write admission layer (`Session.remember(...)`), how it relates to `Session.write(...)`, and when a host application such as an agent host should call it.

## 1. Why Write Admission Exists

`Session.write(...)` is Cortex's explicit evidence-storage primitive: it validates structural integrity, trust boundaries, slugs, and grounding, and then persists the event verbatim. Its behavior is unchanged.

However, structural validity alone does not decide whether an observation is useful long-term memory. Recording every turn's routine telemetry, intermediate navigation steps, repeated unchanged observations, or speculative guesses consumes storage, increases retrieval competition, and buries high-signal evidence.

`Session.remember(...)` adds an optional, host-facing, deterministic admission policy in Rust ahead of journal commit. Because Cortex cannot reliably infer whether an observation matters to the application, the host supplies two explicit inputs alongside the standard evidence fields:

- `episode_id`: host-defined episode or run/task identifier (`1..=128` trimmed non-control characters).
- `capture_reason`: why the host is submitting this observation.

## 2. API Overview

### Python

```python
from cortex_memory import Session

sess = Session("memory.sqlite", scope="build-abc", identity="agent-host")

decision = sess.remember(
    "ev-furnace-coal-1",
    "load 2 coal and start furnace when smelting iron ore in furnace; iron ore smelted into iron ingot",
    episode_id="run-042:task-smelt",
    capture_reason="successful_procedure",
    topic="crafting",
    subject="furnace",
    situation="smelting iron ore in furnace",
    action="load 2 coal and start furnace",
    result="iron ore smelted into iron ingot",
    kind="experience",
    outcome="worked",
    proof="direct_observation",
)

assert decision.disposition == "saved"      # "saved" | "suppressed" | "skipped" | "saved_unverified"
assert decision.reason == "successful_procedure"
assert decision.event_id == "ev-furnace-coal-1"
assert decision.position is not None
```

`Session.remember(...)` accepts the exact same evidence arguments as `Session.write(...)` (`event_id`, `text`, `topic`, `subject`, `situation`, `action`, `result`, `kind`, `outcome`, `proof`, `supersedes`, `payload`, `valid_from`, `valid_until`, `constraint`), plus required keyword arguments `episode_id` and `capture_reason`.

### Rust

```rust
use cortex_memory::{CaptureReason, RememberRequest, Session, WriteRequest};

let decision = session.remember(RememberRequest {
    write: WriteRequest {
        event_id: "ev-furnace-coal-1",
        text: "loading 2 coal into furnace smelts iron ore into iron ingot",
        topic: Some("crafting"),
        subject: Some("furnace"),
        ..Default::default()
    },
    episode_id: "run-042:task-smelt",
    capture_reason: CaptureReason::SuccessfulProcedure,
})?;
```

### `RememberDecision`

Every call returns a structured `RememberDecision`:

| Field | Type | Meaning |
| --- | --- | --- |
| `disposition` | `str` | `"saved"`, `"suppressed"`, `"skipped"`, or `"saved_unverified"` |
| `reason` | `str` | Deterministic policy reason (for example `"successful_procedure"`, `"duplicate_in_episode"`, `"duplicate_event_id"`, `"routine_telemetry"`, `"unsupported_guess"`, `"speculative_note"`) |
| `event_id` | `str \| None` | Newly saved event ID, existing duplicate event ID on suppression, or `None` when skipped / suppressed without a match |
| `position` | `int \| None` | Newly saved journal position, existing duplicate journal position on suppression, or `None` when skipped / suppressed without a match |
| `episode_id` | `str` | Validated host-supplied episode identifier |
| `capture_reason` | `str` | Canonical host-supplied capture reason |

Convenience getters on `RememberDecision`: `.saved` (`disposition in ("saved", "saved_unverified")`), `.suppressed`, `.skipped`, and `.to_dict()`.

## 3. Default Admission Policy

| Host situation | `capture_reason` (canonical / aliases) | Default disposition | Storage effect |
| --- | --- | --- | --- |
| Newly observed successful procedure | `"successful_procedure"` (`"procedure"`, `"new_procedure"`, `"newly_observed_procedure"`) | `"saved"` | Persisted (unless exact episode/event duplicate) |
| Failed action with an observed consequence | `"failed_action"` (`"failure"`, `"failed_action_consequence"`) | `"saved"` | Persisted (unless exact episode/event duplicate) |
| Correction of prior belief/rule | `"correction"` | `"saved"` | Persisted; explicit `supersedes` always runs under host control |
| Discovered exception or counterexample | `"exception"` (`"discovered_exception"`) | `"saved"` | Persisted (unless exact episode/event duplicate) |
| Changed fact, quantity, or constraint | `"changed_fact"` (`"changed_quantity"`, `"changed_constraint"`, `"state_change"`) | `"saved"` | Persisted (unless exact episode/event duplicate) |
| Durable user instruction or preference | `"user_instruction"` (`"user_preference"`, `"preference"`, `"durable_instruction"`) | `"saved"` | Persisted (unless exact episode/event duplicate) |
| Independent confirmation | `"independent_confirmation"` (`"confirmation"`) | `"saved"` | Persisted whenever `effective_origin` or `episode_id` differs |
| Repeated unchanged observation from the same episode | Automatic exact match, or explicit `"repeated_observation"` (`"unchanged_observation"`, `"duplicate_observation"`) | `"suppressed"` | 0 bytes written; returns existing `event_id` and `position` |
| Intermediate navigation | `"intermediate_navigation"` (`"navigation"`) | `"skipped"` | 0 bytes written; no embedding computed |
| Routine telemetry | `"routine_telemetry"` (`"telemetry"`) | `"skipped"` | 0 bytes written; no embedding computed |
| Unsupported explanation or guess | `"unsupported_guess"` (`"unsupported_explanation"`, `"guess"`, `"speculation"`) | `"skipped"` | 0 bytes written; no embedding computed |
| Explicitly requested speculative note | `"speculative_note"` (`"explicit_speculative_note"`) | `"saved_unverified"` | Persisted with `proof = "unverified"` (and default `kind = "note"` if omitted), subject to exact episode dedup |

If a save-eligible call explicitly passes `proof="unverified"`, its saved disposition is also `"saved_unverified"`.

`supersedes` cannot be combined with skip reasons (`intermediate_navigation`, `routine_telemetry`, `unsupported_guess`), `repeated_observation`, or `speculative_note`; those combinations raise a validation error (`ValueError` in Python) so explicit retirements remain strictly under host control.

## 4. Exact Duplicate Detection Rules

Cortex suppresses repeated unchanged observations deterministically inside the SQLite `IMMEDIATE` write transaction (race-free across concurrent threads and processes) **only** when all of the following match an **active (non-retired)** event:

1. **Same namespace and episode**: identical `scope`, `effective_origin` (`lineage_id` if present, otherwise `origin_id`, otherwise `author`), and non-empty `episode_id`.
2. **Same structured content**: identical normalized `topic`, `subject`, `situation`, `action`, and `result`.
3. **Same raw evidence**: identical verbatim `text` and raw `payload` bytes.
4. **Same classification and metadata**: identical packed `meta` (`kind`, `outcome`, `proof`, `flags`, and atom version).
5. **Same constraints**: identical canonical `constraint_json` (host-supplied or extracted constraint fields and source).
6. **Same validity window**: identical `valid_from` and `valid_until`.
7. **No explicit supersession**: incoming writes with non-empty `supersedes` are never suppressed by episode deduplication (same-`event_id` idempotency still applies).

Guarantees:

- **Never uses SimHash or semantic similarity alone to discard evidence.** Near-duplicate wording, different numbers/units, different outcomes, or different constraints are always preserved.
- **Retired events never block new writes.** If event A was superseded by B in the same episode and state later legitimately reverts to A, the new observation is saved because A is retired.
- **Independent observations are always preserved.** A second worker with a distinct `effective_origin` (even in the same `episode_id`) or the same worker in a new `episode_id` is never suppressed as a same-episode duplicate. Shared checkpoint/clone lineages sharing the same `lineage_id` and `episode_id` collapse under `effective_origin`.
- **Same `event_id` safety is preserved.** Repeating the exact same `event_id` with identical evidence returns `suppressed` (`reason="duplicate_event_id"`); reusing an `event_id` for different evidence still fails with `ReusedId` (`ValueError`).

## 5. When the Host Should Call `remember()`

The host should keep raw per-turn telemetry, movement ticks, sensor snapshots, and scratch reasoning in its existing run logs — **do not call `remember()` on every turn**.

Call `Session.remember(...)` only at high-signal lifecycle boundaries:

| Host lifecycle boundary | Recommended `capture_reason` | Suggested `episode_id` | Notes |
| --- | --- | --- | --- |
| **Task settlement (success)** | `"successful_procedure"` | `f"{run_id}:{task_id}"` | Record once when a task/step settles with verified outcome (`outcome="worked"`, `kind="experience"`). |
| **Task settlement (failure with consequence)** | `"failed_action"` | `f"{run_id}:{task_id}"` | Record when an attempted action fails with an observed world/state consequence (`outcome="failed"`). Skip pure transient retry jitter. |
| **Meaningful state change** | `"changed_fact"` | `f"{run_id}:{task_id}"` | Record when a fact, recipe cost, inventory/resource quantity, machine rule, or constraint changes (`kind="fact"`, supply `constraint` when structured). |
| **Verified discovery / exception** | `"exception"` | `f"{run_id}:{task_id}"` | Record when a previously working rule or procedure fails under a specific condition (`kind="exception"`). |
| **Explicit correction / retirement** | `"correction"` | `f"{run_id}:{task_id}"` | Supply `supersedes=[old_event_id]` so retirement remains explicitly host-controlled. |
| **Recovery boundary** | `"failed_action"` or `"exception"` or `"successful_procedure"` | `f"{run_id}:recovery-{recovery_id}"` | Record the stall cause and the recovery action that actually resolved (or failed to resolve) it — not every intermediate recovery probe. |
| **Independent re-confirmation** | `"independent_confirmation"` | New run/episode ID or distinct worker `origin_id` | Builds multi-origin support across runs without duplicating within one episode. |
| **Durable user instruction / preference** | `"user_instruction"` | `f"{run_id}:user"` | Record explicit user rules/preferences (`kind="rule"` or `"fact"`). |
| **Explicit speculative note requested by host/user** | `"speculative_note"` | `f"{run_id}:{task_id}"` | Stored with `proof="unverified"` so it cannot shadow verified evidence or trigger false conflicts. |
| **Per-turn navigation, polling, heartbeats, unverified LLM guesses** | Do not submit (or pass `"intermediate_navigation"` / `"routine_telemetry"` / `"unsupported_guess"` if auditing through one choke point) | `f"{run_id}:{task_id}"` | Keep in the host's run logs. If routed through `remember()`, Cortex skips them with 0 bytes written. |

### Practical Rule of Thumb for Hosts

1. **Per-turn loop (`host/engine.py`)**: Keep raw gateway observations, sensor readings, planning steps, and turn telemetry in the host's run log. Do not call `remember()` each turn.
2. **Settlement & boundary hooks**: Call `remember()` at task settlement, meaningful state transitions, verified discoveries/exceptions, user instructions, and recovery boundaries.
3. **Episode scoping**: Scope `episode_id` to a run or task attempt (for example `f"{run_id}:{task_id}"`). Repeating the same unchanged state check within that attempt will be deterministically suppressed, while observing it again in a new run or from a second independent worker will be retained.
4. **Explicit corrections stay explicit**: Whenever the host supersedes an outdated memory, pass `supersedes=[...]` with `capture_reason="correction"` (or call `write()` directly).

## 6. Storage & Compatibility

- **SQLite remains authoritative.** `events` stores `episode_id TEXT NOT NULL DEFAULT ''` and `capture_reason TEXT NOT NULL DEFAULT ''`. Pre-existing databases migrate in place automatically on open.
- **48-byte binary atom is unchanged.** Neither the `.atoms` sidecar format nor the `.sem` sidecar format changes.
- **Zero overhead on `Session.write(...)`.** The partial index `scope_episode_dedup` (`WHERE episode_id != ''`) excludes rows written via plain `write()`, and `write()` never runs episode deduplication.
