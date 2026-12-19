# Cortex

An offline, local-first, model-independent memory framework for AI agents, written in Rust with Python bindings.

## What it does

- **Durable journal + compact index:** a SQLite WAL journal is the source of truth, with a rebuildable 48-byte Memory Atom index for fast recall.
- **Hybrid retrieval:** stemmed BM25 with an offline `potion-base-8M` semantic fallback when keywords miss. No network or LLM calls at runtime.
- **Safe updates:** race-safe supersession, and a trust boundary between the host (full rights) and an LLM session (unverified notes only).
- **Debuggable:** opt-in structured logging and store inspection.

## Quickstart

Requires Rust, native C build tools and Python 3.10+.

```bash
python scripts/fetch_model.py   # one-time: download and verify the local model
pip install .
```

```python
from cortex_memory import Cortex

with Cortex("memory.sqlite", default_scope="app") as store:
    with store.session("agent-host") as session:
        session.write(
            "evt-1",
            "cargo build fails with missing openssl headers; install libssl-dev",
            topic="build",
            subject="cortex",
            situation="missing openssl headers",
            action="install libssl-dev",
        )
        response = session.fetch("missing openssl headers", topic="build", subject="cortex")
        print(response.status, response.hits[0].event_id)
        print(session.get("evt-1").text)
```

See [examples/quickstart.py](examples/quickstart.py) for a fuller walkthrough.

## Project layout

- `src/core/`: memory atom, compiler and sessions
- `src/retrieval/`: BM25 index, semantic fallback, constraints
- `src/storage/`: SQLite journal, scopes and multi-process writes
- `python/cortex_memory/`: Python package
- `examples/`: runnable examples
- `bench/`: benchmarks
- `docs/`: design notes
