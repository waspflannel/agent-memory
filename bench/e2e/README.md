# Cortex End-to-End Benchmark (`bench/e2e`)

End-to-end retrieval and decision benchmark through the public Python API (`Session.write`, `LlmSession.write`, and `Session.fetch`).

Scenarios are synthetic but realistic software-operations observations (releases, quotas, caches, gateways, schedulers, payments, storage), written as natural-language agent observations and queries rather than synthetic synonym tables.

## Splits

Two disjoint splits live in `scenarios.py` under separate Cortex scopes so tuning never leaks into held-out numbers:

- **`tuning`** (`e2e_tuning`): release rollbacks, seat quotas, CI caches, API rate limits, gateway sessions, scheduler retries, batch commits, launcher lock codes, and a region catalog.
- **`heldout`** (`e2e_heldout`): search indexing, storage retention, session lifetimes, payment webhooks, push notifications, training checkpoints, on-call policy, log observability, dashboards, and pricing discounts.

Each split covers:
- **Recall**: natural-language queries (overlapping and paraphrased) against busy subjects with background noise.
- **Opposite actions & near-identical commands**: antonym verbs (`enable` vs `disable`, `buy` vs `sell`, `increase` vs `decrease`), reversed copy directions, operator flips (`<` vs `>`), negated actions, and competing helpful vs negated candidates.
- **Conflicting facts & opposing outcomes**: independent sessions reporting different values for the same key, `worked` vs `failed` outcomes, `rule` + `exception` pairs, and conflict preservation under a `max_results=1` budget (`omitted_conflict_ids`).
- **Changing values**: explicit `supersedes=[...]` updates verifying the current value ranks first and retired values do not reappear.
- **Unanswerable queries**: out-of-scope queries testing `no_match` abstention.
- **With-Cortex vs empty-store decisions**: identical agent decision tasks run with a populated Cortex store vs an empty store, reporting both improvements and regressions.

## Metrics

- **Delivered recall@6**: fraction of answerable queries whose expected target appears in `resp.hits[:max_results]`.
- **Correct first hit**: fraction of rank-1 queries whose expected primary hit is `resp.hits[0]` without an `opposite_action` warning.
- **Abstention**: fraction of unanswerable queries returning `status == "no_match"` and empty `hits`.
- **Wrong-action count**: opposite-action queries where a trap ranks first without `warning == "opposite_action"`, or beats a valid preferred candidate.
- **False-consensus count**: conflict queries that fail to report `status == "conflicted"`, collapse into `support >= 2` under `matched`, or drop `omitted_conflict_ids` under a `max_results=1` budget.
- **Next action (Cortex vs empty)**: correct next-action count and net gain (`+improved`, `-regressed`) under a deterministic decision policy.

## How to run

Build the release Python extension first (from the Cortex repo root):

```powershell
.\.venv\Scripts\maturin.exe develop --release
```

If running from a worktree without a local `models/potion-base-8M/` directory, point `CORTEX_MODEL_DIR` at the local weights:

```powershell
$env:CORTEX_MODEL_DIR = "models\potion-base-8M"
```

Run both splits, or target `tuning` / `heldout` individually:

```powershell
.\.venv\Scripts\python.exe bench\e2e\runner.py --split all
.\.venv\Scripts\python.exe bench\e2e\runner.py --split heldout --verbose
.\.venv\Scripts\python.exe bench\e2e\runner.py --split all --json bench-results.json
```

Options:
- `--split {tuning,heldout,all}`: split selection (default: `all`).
- `--max-results N`: delivery limit passed to `Session.fetch` (default: `6`).
- `--db PATH`: optional persistent SQLite path (defaults to a temporary directory).
- `--json PATH`: write full per-case and aggregate metrics to JSON.
- `--verbose`: show every query and decision result.
