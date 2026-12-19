# Multi-Process Windows Writes & Host Settlement Batching

This guide documents how to get high durable write throughput from Cortex on Windows (and Linux) without weakening `PRAGMA synchronous = FULL`, covering:

1. Adopting `write_batch()` at natural host settlement boundaries.
2. Direct embedded multi-process write optimizations (default deployment).
3. Optional single-process local `WriterServer` over loopback IPC for multi-worker deployments.
4. Opt-in write-path stage profiling (`set_write_profiling` / `write_profile_snapshot`).

---

## 1. Adopt `write_batch()` at Natural Host Settlement Boundaries

Every individual `Session.write(...)` call from a single process executes one durable `PRAGMA synchronous = FULL` SQLite WAL commit (~0.4–0.6 ms on local NVMe). Even without contention, batching observations that become durable together amortizes the commit barrier across all items in the batch:

- Single-process individual writes (`batch=1`): **~1,800–2,000 memories/s**
- Single-process `write_batch()` (`batch=16`): **~15,500–16,300 memories/s** (~8×)
- Single-process `write_batch()` (`batch=64`): **~31,000–33,400 memories/s** (~17×)
- Single-process `write_batch()` (`batch=256`): **~45,500 memories/s** (~24×)

### Recommended host settlement boundaries

Hosts should buffer candidate writes in memory for the duration of a single natural unit of work and flush them with one atomic `Session.write_batch(items)` call at the boundary:

- **End of a turn / action chain settlement** (e.g., after an executor step or action chain settles and observed outcomes are confirmed).
- **End of a tool call or probe burst** (when a single tool invocation yields multiple structured facts/observations).
- **End of a task or episode checkpoint** (flushing accumulated non-routine observations together).

Rules for safe host batching:
- **Never acknowledge a memory as saved to downstream state before `write_batch()` returns.**
- **Assign deterministic `event_id`s before calling `write_batch()`.** If the host crashes or retries, re-submitting the same `event_id`s is strictly idempotent (`UNIQUE(scope, event_id)` returns the original committed positions without duplicating rows).
- **Batch atomicity:** If any item in `write_batch()` fails validation, `ReusedId`, `UnknownTarget`, or `AlreadySuperseded`, the entire batch rolls back cleanly with zero persisted rows.
- **Keep batches bounded (typically 16–256 items).** Larger batches increase per-call acknowledgement latency without proportionate throughput gains.

```python
from cortex_memory import Session

sess = Session("memory.sqlite", scope="build-abc", identity="worker-1")

# Collect settled observations from one execution step / chain
settled_items = [
    {
        "event_id": f"{run_id}:step-{step}:obs-{i}",
        "text": obs.text,
        "topic": obs.topic,
        "subject": obs.subject,
        "situation": obs.situation,
        "action": obs.action,
        "result": obs.result,
        "kind": "experience",
        "outcome": obs.outcome,
        "proof": "direct_observation",
    }
    for i, obs in enumerate(step_observations)
]

positions = sess.write_batch(settled_items)
```

---

## 2. Direct Embedded Deployment (Default)

For single-process hosts (or multi-process hosts with modest write concurrency), direct embedded writes require **no daemon and no configuration changes**:

- `PRAGMA synchronous = FULL` is always preserved; no write is acknowledged before SQLite commits durably.
- Ordinary writes pre-allocate `position` once per `IMMEDIATE` transaction and execute a single `INSERT OR IGNORE` with the compiled 48-byte atom in place (eliminating per-row pre-`SELECT` + post-`UPDATE`).
- A yield-first SQLite `busy_handler` avoids Windows' 15.6 ms system timer tick on short (< 2 ms) WAL lock handoffs while preserving a 5-second total busy budget.
- Sidecar delta appends (`.atoms` and `.sem`) use Windows append-only handles (`FILE_APPEND_DATA`), share cursor metadata through the already-open `.lock` file, detect cross-process compactions without ping-pong rewrites, use amortized compaction thresholds (`clamp(total / 4, 4096, 32768)`), and skip eager cross-process RAM catch-up during pure writes (reads still catch up lazily via `ensure_synced_for_read()`).
- Small/medium semantic batches (`<= 256` memories) embed sequentially on the calling thread, preventing Rayon thread-pool oversubscription across concurrent worker processes.

---

## 3. Optional Single Local `WriterServer` (Loopback IPC)

When **multiple independent OS processes** (typically 2–8+ workers) write concurrently to the same SQLite store on Windows, direct embedded writers still contend on SQLite's `BEGIN IMMEDIATE` write lock and commit one transaction per process.

`WriterServer` provides an opt-in single local writer process over loopback TCP (`127.0.0.1` only, `TCP_NODELAY`, per-server random authentication token):

- **Shared durable commit queue:** All connected worker processes coalesce into the writer server's `DbCoordinator` durable group-commit queue (`PRAGMA synchronous = FULL`).
- **Client-side validation & embedding:** Clients run validation, atom compilation, and semantic embedding locally across their own CPU cores before sending compact binary-framed `PreparedWrite` batches. Invalid writes fail locally with zero IPC traffic.
- **Zero durability weakening:** The server replies only after `tx.commit()` (`PRAGMA synchronous = FULL`) succeeds on disk.
- **Safe disconnect & retry:** Clients keep their original `event_id`s. If the IPC link drops before acknowledgement, the call raises `RuntimeError` (never silently succeeding); reconnecting and retrying the same `event_id`s is idempotent and returns exact original positions for any events that already committed.
- **Unchanged local reads:** Workers continue reading (`fetch`, `read`, `get`, `recall`, `history`) directly from local SQLite WAL using existing journal-tail synchronization (`ensure_synced_for_read()`).

### Python usage

In the coordinator / writer host process:

```python
from cortex_memory import WriterServer

# Option A: background thread inside a supervisor/coordinator process
with WriterServer("memory.sqlite", "127.0.0.1:0") as server:
    endpoint = server.endpoint  # e.g. "127.0.0.1:54321#<32-hex-token>"
    # Pass `endpoint` to child worker processes (e.g. via CLI arg or env var)
    ...

# Option B: dedicated standalone writer process
server = WriterServer("memory.sqlite", "127.0.0.1:0")
print(server.endpoint, flush=True)
server.serve_forever()
```

In each independent worker process:

```python
from cortex_memory import Session, LlmSession

# Pass `writer_endpoint` to route write(), write_batch(), and remember() over local IPC.
# Omit it (or pass None) for normal direct embedded writes.
sess = Session(
    "memory.sqlite",
    scope="build-abc",
    identity="worker-3",
    writer_endpoint=endpoint,
)
positions = sess.write_batch(settled_items)

# Reads still run directly against local SQLite WAL + journal-tail sync:
resp = sess.fetch("furnace stalled during crafting", topic="crafting", subject="furnace")

# Switch back to direct embedded writes or reconnect to a restarted server at any time:
sess.set_writer_endpoint(new_endpoint_or_none)
```

### Rust usage

```rust
use cortex_memory::{Session, WriterServer};

let server = WriterServer::bind("memory.sqlite", "127.0.0.1:0")?;
let mut handle = server.start_background();

let mut session = Session::open("memory.sqlite", "build-abc", "worker-1")?;
session.set_writer_endpoint(Some(handle.endpoint()))?;
// Writes now coalesce through the local WriterServer; reads stay local.
handle.shutdown();
```

---

## 4. Write-Path Stage Profiling API

Profiling is disabled by default (single relaxed atomic check, zero measurable overhead). Enable it explicitly when diagnosing write contention:

```python
import cortex_memory

cortex_memory.set_write_profiling(True)
cortex_memory.reset_write_profile()
# ... run writes ...
snap = cortex_memory.write_profile_snapshot()
# Keys include:
#   calls, memories_submitted, memories_committed, group_commits,
#   validate_compile_ms, embed_ms, coordinator_queue_ms,
#   sqlite_mutex_wait_ms, sqlite_begin_immediate_ms,
#   journal_insert_ms, journal_commit_ms,
#   xproc_catchup_ms, xproc_catchup_calls, xproc_catchup_events,
#   sync_lock_wait_ms, sidecar_lock_acq_ms, in_memory_pub_ms,
#   sidecar_atoms_persist_ms, sidecar_sem_persist_ms,
#   sidecar_atoms_appends, sidecar_atoms_compactions,
#   sidecar_atoms_append_bytes, sidecar_atoms_compact_bytes,
#   sidecar_sem_appends, sidecar_sem_compactions, sidecar_sem_rebuilds,
#   sidecar_sem_append_bytes, sidecar_sem_compact_bytes,
#   ipc_calls, ipc_roundtrip_ms
```

Setting `CORTEX_WRITE_PROFILE=1` in the environment also enables profiling from process startup.
