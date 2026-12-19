# Host Integration Guide: Constraint Records & Verify Gate

This guide explains how a host (such as an agent host) supplies optional structured constraint records to Cortex on write and read, and how Cortex's unified verify gate evaluates retrieved memories.

## 1. Constraint Record Schema

Each memory may carry an optional structured constraint record stored in the SQLite journal (`events.constraint_json`, leaving the 48-byte binary atom unchanged):

| Field | Type | Meaning | Unknown representation |
|---|---|---|---|
| `operation` | `str \| None` | Canonical action verb (`"enable"`, `"disable"`, `"install"`, `"remove"`, `"increase"`, `"decrease"`, `"copy"`, `"set"`, `"clamp"`, `"buy"`, `"sell"`, etc., or any host slug) | `None` / omitted |
| `property` | `str \| None` | Target setting, parameter, or resource (e.g. `"time_scale"`, `"threshold"`, `"graphics quality"`) | `None` / omitted |
| `direction` | `{"from": str \| None, "to": str \| None}` or `Direction(source=..., target=...)` | Directed source and target endpoints for transfer/copy/routing actions | `None` / omitted |
| `polarity` | `"do" \| "do_not" \| None` | Whether the memory prescribes or forbids the action | `None` / omitted |
| `numeric` | `list[{"op": str \| None, "value": float, "unit": str \| None}]` or `list[NumericConstraint]` | Signed numeric constraints (`value` preserves sign; `op` in `"="`, `"!="`, `"<"`, `"<="`, `">"`, `">="`; optional `unit` such as `"ms"`, `"s"`, `"%"`) | `[]` / omitted |

Unknown fields stay explicitly unknown (`None` / `[]`). Cortex never invents values for omitted fields on a host-supplied record.

## 2. Supplying Constraints from a Host (Python API)

A host can pass either a plain Python `dict` or a typed `ConstraintRecord` to `Session.write(...)` and `Session.fetch(...)`.

```python
from cortex_memory import ConstraintRecord, Direction, NumericConstraint, Session

sess = Session("memory.sqlite", scope="build-abc", identity="agent-host")

# Option A: plain dict on write (recommended for JSON-native host records)
sess.write(
    "gateway-timescale-cap",
    "set time_scale < 16.0 via gateway so the simulation stays stable",
    topic="gateway",
    subject="worker/gateway",
    situation="adjusting simulation speed via gateway",
    action="set time_scale < 16.0",
    result="time scale accepted by gateway",
    kind="fact",
    outcome="worked",
    proof="verified",
    constraint={
        "operation": "set",
        "property": "time_scale",
        "polarity": "do",
        "numeric": [{"op": "<", "value": 16.0}],
    },
)

# Option B: typed ConstraintRecord on write (e.g. directional copy rule)
sess.write(
    "fixture-copy-rule",
    "copy golden fixture to worker staging before instant boot",
    topic="execution",
    subject="host/execution_settle",
    situation="preparing worker disk state for fast boot",
    action="copy golden fixture to worker staging",
    result="worker booted directly into saved state",
    kind="rule",
    outcome="worked",
    proof="verified",
    constraint=ConstraintRecord(
        operation="copy",
        direction=Direction(source="golden fixture", target="worker staging"),
        polarity="do",
    ),
)
```

### Partial Records & Fallback Extraction

- **Host supplies `constraint=...`:** Cortex validates and normalizes the supplied record (`source="host"`) and leaves any omitted fields explicitly unknown.
- **Host omits `constraint` (`constraint=None`):** Cortex runs a small deterministic, zero-LLM fallback extractor on `(action, situation, text)` (`source="extracted"`). This handles signed numbers (`"set threshold to -5"` vs `"5"`), comparison operators (`"timeout < 30"` vs `"> 30"`), reversed copy directions (`"copy staging to production"` vs `"copy production to staging"`), negation polarity (`"do not ..."`), and antonym verbs (`"enable"` vs `"disable"`, `"lowered"` vs `"raise"`).
- **Untrusted `LlmSession.write(...)`:** `LlmSession` does not accept host `constraint` overrides; Cortex always extracts deterministically from the grounded text.

## 3. Reading & Acting on Verify Gate Outcomes

Every retrieval path in `Session.fetch(...)` (lexical, semantic fallback, and merged) passes candidates through the single verify gate. Hosts can also pass an optional `constraint=...` on `fetch(...)` (otherwise Cortex extracts it deterministically from the query).

Each returned `FetchHit` exposes:

- `hit.verify_status`:
  - `"verified"` — at least one known constraint dimension matched and none conflicted.
  - `"unverified"` — comparable fields were unknown on one or both sides (never treated as a mismatch).
  - `"mismatch"` — a known constraint contradicted the query.
- `hit.verify_reason`: `str | None` — concise explanation on mismatch (for example `"polarity_mismatch: do vs do_not"`, `"operation_mismatch: increase vs decrease"`, `"direction_reversed: staging -> production vs production -> staging"`, `"numeric_sign_mismatch: 5 vs = -5"`, `"numeric_operator_mismatch: > 30 vs < 30"`).
- `hit.warning`: `"opposite_action"` on mismatch, `None` otherwise.
- `hit.constraint`: `ConstraintRecord | None` — the stored or extracted constraint on the memory.

### Host Decision Rules

1. **Never treat a `"mismatch"` hit as positive support:** Mismatched hits are always downgraded to `tier == "weak"`, sorted after non-mismatched hits, and stamped with `warning == "opposite_action"`, `verify_status == "mismatch"`, and `verify_reason`. Surface them to the agent as a warning or counterexample, never as confirmation to proceed.
2. **Treat `"unverified"` as normal recall without constraint confirmation:** When a host omits unknown fields (or a memory has no structured constraint), `verify_status == "unverified"` preserves recall without false warnings.
3. **Honor `resp.status == "conflicted"` and `resp.omitted_conflict_ids`:** Conflict detection runs over all surviving compatible, trusted hits before budget trimming (`max_results` / `max_chars`). Mismatched counterexamples cannot suppress genuine conflicts or collapse distinct constraints into consensus.

## 4. Mapping Host Events to Constraints

Suggested mapping points when wiring a host into Cortex (no changes required in the host until ready):

- **Gateway / controller / config rules:** Supply `operation` (`"set"`, `"clamp"`, `"enable"`, `"disable"`, `"increase"`, `"decrease"`), `property` (exact config/control key such as `"time_scale"` or `"customer_reputation"`), `polarity`, and `numeric` (`op`, signed `value`, `unit`).
- **Workspace / checkpoint / fixture transfers:** Supply `operation="copy"` (or `"transfer"`), `direction={"from": src_role, "to": dst_role}`, and `polarity`.
- **Negative lessons / prohibitions:** Supply `polarity="do_not"` alongside the relevant `operation` / `property` so future queries proposing the positive action immediately receive the warning with a clear `verify_reason`.
- **Plain observations without structured parameters:** Omit `constraint` (or pass only the known fields) so unknown fields stay `"unverified"`.

## 5. Existing Database Migration

Opening any pre-existing Cortex SQLite journal automatically migrates `events` in place inside an `IMMEDIATE` transaction:

```sql
ALTER TABLE events ADD COLUMN constraint_json TEXT NOT NULL DEFAULT '';
```

Legacy rows with `constraint_json = ''` require no manual backfill: on `fetch(...)`, the verify gate lazily extracts their fallback constraint from `(situation, action, text)`. Newly written rows persist `constraint_json` directly in the journal.
