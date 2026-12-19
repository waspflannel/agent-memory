# Cortex

**An embedded long-term memory framework for AI agents**

Architecture decision · December 14, 2026 · Working name · Design only

**Implementation status.** See the [prototype README](../README.md) for the current API and [research log](questions.md) for the experiments behind open decisions. The examples and performance targets below describe the intended framework.

An agent should be able to resume a task a year later, explain exactly what it tried, and use what another agent learned five seconds ago. It should do that without rereading a year of conversations or waiting for a model to summarize each new event.

Cortex gives agents a durable history, a compact representation of what they currently believe, and a fast way to retrieve relevant experience. It runs locally, works across model providers, and lets applications share selected knowledge across agents. Any agent host can be a consumer, and the framework itself has no domain-specific concepts.

## The decision

**Build an embedded memory engine with an optional cognitive layer. Both must work with every model switched off.** Applications use one API. An LLM can use a small set of tools over that same API.

The defining experience is a new agent inheriting a skill from other agents, recognizing an exception they discovered and explaining its decision from the original evidence. It should work on a second machine, offline, with no access to the original agents.

Three design decisions govern the project.

1. **Separate memory from cognition.** The core preserves and retrieves evidence. The optional cognitive layer turns repeated observations into hypotheses, reusable procedures and questions worth investigating. The host decides what to do.
2. **Own the portable binary format and retrieval indexes.** Use an established transactional storage engine for local durability. A portable `.cortex` file carries an explicit selection of knowledge and evidence between applications. The live database layout stays private.
3. **Learn without model inference.** Use state differences, repeated sequences, counterexamples and evidence from independent trials. Neural encoders and LLMs may improve recall or propose explanations, but the offline learning loop must stand on its own.

The host already knows the current goal, which tools ran and what they returned. It records that evidence automatically and fetches a compact brief before asking the model to decide. This saves a model round trip on routine recall and preserves outcomes even when the model forgets to call a tool. An application can also use Cortex entirely without an LLM.

| Component | Responsibility |
| --- | --- |
| Host application | Decide what may be recorded or shared, supply live state and identity, execute actions and check outcomes. |
| Memory core | Persist events, serve exact and approximate queries, enforce scope and trace results back to evidence. |
| Optional cognitive layer | Compare outcomes, propose conditional rules, discover skills, track uncertainty and recommend experiments within a compute budget. |
| LLM, when present | Reason about unfamiliar situations, request more evidence and propose hypotheses. |
| Optional neural encoder | Find related experiences when wording or representation differs. It supplies candidates. Exact records determine quantities, scope and applicability. |

**First deliverable.** A local Rust library with a Python SDK, one writer per store, concurrent readers, deterministic retrieval and a compact context builder. Include one complete offline learning example that exports a skill, imports it into a fresh store and handles a changed condition. The host agent calls the library in process. A searchable wiki presents the same evidence to humans. A network service, custom model training and distributed execution can wait until a workload needs them.

### One turn

```text
Host observes a change ──► remember(event) ──► durable receipt
                                                   │
Host supplies goal and state ──► recall(min_commit) ◄┘
                                      │
                            Evidence and exceptions
                                      │
               ┌──────────────────────┼──────────────────────┐
        Known procedure         Missing condition       Novel decision
        Host checks it          Observe or wait         Host decides
               └──────────────────────┼──────────────────────┘
                                      ▼
                       Host records what happened next
```

Capture and recall use the same store in all integrations. A developer can call the SDK directly, add automatic capture and recall around a model call, or let a tool-capable assistant investigate a specific question. When a situation is novel, the host can explore, ask a person, involve a model or defer the task.

## The promise

**Keep every accepted experience. Retrieve only what the next decision needs.**

| Capability | Contract |
| --- | --- |
| Remember | A durable receipt means the exact accepted payload and its provenance can be recovered after a process crash or restart, assuming intact storage that honors flushes. |
| Recall | Fetch an authorized record by ID, replay an interval, or search by situation, goal, relationship and outcome. A similarity search may miss a record. An exact lookup must explain any gap. |
| Correct | Preserve what the agent believed at the time and why it changed its mind. Answer both “What did we know then?” and “What applies now?” |
| Learn together | Let agents contribute evidence to a shared scope while keeping private experience isolated. A discovery becomes reusable without retraining model weights. |
| Explain | Trace each recommendation to the original events, its conditions, contrary evidence and the rule that selected it. |

“Never forget” means no silent expiry, sampling, overwrite or replacement of originals by summaries. The guarantee begins at durable acknowledgment. An application decides what to collect, redact and retain before submission. A record containing only a URL preserves the URL. To preserve the content, ingest its bytes. Explicit deletion and retention policies remain under the owner's control.

Unlimited history requires growing storage. Loss of the only disk requires an independent backup to recover. Perfect semantic recall on every request is an evaluation goal, never a storage guarantee.

## One experience, several ways to use it

Imagine a coding agent discovers that a build fails only when an optional dependency is absent. It records the failure, the environment, the action it tried and the successful retry. Months later another agent sees the same error on a different platform.

1. A compact binary signature retrieves similar failures.
2. Exact records distinguish the dependency, platform and configuration for each attempt.
3. The agent sees the applicable procedure, supporting observations and known exceptions. If the current configuration is unknown, Cortex returns the missing condition.
4. The application checks the live environment and decides whether to act. The outcome becomes new evidence.
5. If a later release removes the dependency, the old procedure remains discoverable for historical work and stops being recommended for that release.

This is the unit of learning. A useful memory describes **what happened, under which conditions, after which action, with what result**.

## What the framework stores

| Record | Contents | Use |
| --- | --- | --- |
| Event | Stable ID, scope, agent, run, observation time, commit order, parent events, exact accepted payload and attachment references | Replay and independent verification |
| Claim | Subject, relationship, value, conditions, validity interval, status and supporting or opposing event IDs | Exact facts and changing beliefs |
| Experience | Situation, intention, action, outcome, cost and source events | Find similar successes and failures |
| Procedure | Preconditions, steps, expected effects, known failure modes and evidence | Reuse a skill when the situation fits |
| Question | An unknown, contradiction or missing observation and the evidence needed to settle it | Direct the next investigation |

The event journal is authoritative. Claims, search indexes, summaries and wiki pages are derived views. Store human edits as attributed events so rebuilding a view preserves corrections. Record both when something happened and when the system learned about it. A late report must not silently reverse a newer fact.

The smallest independently correctable unit of knowledge is a **conditional claim**. For example, “Station A uses two units per job when running recipe R” has its own identity, typed quantity, unit, conditions and evidence links. A change to the quantity should invalidate the procedures that depended on it without rewriting an entire wiki page. Internally, packed IDs point to shared symbols. Exports carry the dictionary needed to interpret them.

These records support several ways of remembering. Events preserve episodes. Claims describe facts. Procedures capture skills. Graph edges and search signatures provide associations. Time and revision fields preserve history. Questions capture future work and the limits of current knowledge. They all refer back to the same evidence.

## Learning with all models offline

The host supplies typed observations, stable entity references, the actions actually attempted and a way to recognize their outcomes. It distinguishes missing observations from observed zeroes. With only free text, the core still archives, indexes and retrieves it. Deriving reliable domain rules from arbitrary prose requires additional interpretation.

### From one transition to a reusable skill

1. **Observe.** Match a before-state, an action and a settled after-state by attempt ID. Record failures, partial results and ambiguous changes. Keep unrelated simultaneous activity visible.
2. **Compare.** Compute typed differences. If input falls by two and output rises by one, record both observations. The action is one possible explanation.
3. **Group.** Collect comparable attempts by action, target, relevant conditions and environment. Deduplicate common origins. Keep success, failure and inconclusive counts separate.
4. **Challenge.** Look for a counterexample. If the outcome also occurs without the action, keep the causal claim open. Ask the host for a comparison that changes one suspected condition.
5. **Generalize.** Find short repeated sequences that lead to the same verified effect. Replace incidental instance IDs with roles grounded in the host's vocabulary. Keep quantities, preconditions and stopping conditions explicit.
6. **Promote.** Apply the host's evidence policy to independent observations. Publish a candidate procedure with its applicability, known exceptions and source events. Only procedures approved for reuse become recommendations.
7. **Revise.** A counterexample can narrow a rule, suspend its use or split it by condition. Keep prior decisions explainable. Recompute the affected recommendations and notify subscribers.

For example, a mill and a furnace might both support “load input, start, wait, collect.” Cortex can propose this shared pattern for a third machine. The host must establish that each action and expected effect exists there before applying it.

### Uncertainty should lead to a useful question

| Evidence state | What the caller gets |
| --- | --- |
| No observation | The missing fact and any known way to observe it |
| Candidate | The proposed relationship and the next comparison that could challenge it |
| Supported in context | Conditions, independent origins, recent outcomes and applicable steps |
| Disputed | Both sides, the conditions that differ and the smallest useful follow-up experiment |
| Superseded | The replacement for current use and the older evidence for historical queries |

Keep evidence quality visible. Direct observation, copied testimony, source-derived hints and model suggestions carry different weight. A hundred copies of one event still represent one origin. If only part of the evidence is accessible, the answer must respect that scope.

### Background consolidation

The foreground records events and updates immediate lookup state. A resumable background worker uses a host-supplied time, CPU and memory budget to mine patterns, review exceptions, compress closed segments and refresh indexes. Save its progress by commit position. Reprocessing an interval must produce the same evidence counts. Pause when foreground latency rises or the host withdraws the budget.

The worker may recommend experiments. The host owns scheduling, execution, permissions and cost limits. Disabling the worker leaves the journal, existing knowledge and deterministic queries usable.

## How reads and writes stay fast

### Write once, learn asynchronously

1. Enforce collection policy and scope. Use the event ID within its origin and scope as the idempotency key. A retry with the same payload returns its original receipt. Reject reuse with different content.
2. Append the event and its idempotency entry in one transaction using the embedded storage engine. The event journal is a logical append-only collection in that engine. Batch concurrent commits behind a shared storage flush. The default write returns only after durable commit. A future buffered caller must be able to distinguish queued work from a durable receipt.
3. Expose committed records through a small in-memory index immediately. Return a commit position so a caller can request a view at least that fresh.
4. Build claims, binary signatures, procedures and summaries in the background. Model inference and Markdown rendering stay off the durable write path.
5. Publish immutable, memory-mapped snapshots. Readers use a consistent snapshot plus subsequent changes. Compact old segments losslessly and retire them only after verification and reader release.

Expose indexing lag. A read with `min_commit` must include changes through that position or report that it is behind. Search recent records directly where possible. If a correction is still being indexed, withhold affected recommendations until their validity can be checked. Apply backpressure or reject new writes when storage runs out. Never acknowledge a dropped event.

### Let the query choose the representation

| Question | Fast path |
| --- | --- |
| What happened in run 47? | Event ID and time indexes into compressed journal blocks |
| What produces this result? | Integer IDs and forward and reverse graph edges |
| Which procedures fit the current facts? | Bitmap intersections followed by exact quantity, range and permission checks |
| Have we seen something similar? | Packed binary signatures ranked by bit differences, followed by exact checks and reranking |
| What should the model see? | A small evidence bundle with applicable claims, exceptions, procedures and source IDs under a token budget |

Share immutable indexes across local readers. Keep live task state private. Cache by scope, relevant revisions and query inputs so one new observation need not invalidate every agent's work. Measure a contiguous scan before adding complex indexes.

### A bounded working set over a growing history

Keep active goals and subscriptions in RAM. Map frequently used graph edges, bitmaps and procedure indexes into shared read-only pages. Pack older events into independently decompressible blocks with a direct record directory. Move rarely used blocks to an archive only when the owner has configured one and the copy has been verified. Report unavailable archives explicitly.

Store repeated state as deltas when reconstruction is byte-exact. Bound the length of each delta chain with full checkpoints. Share identical payload bytes within an authorized scope while retaining each event's identity, timing and origin. Before retiring a block, verify that every retained event can still be reconstructed. Measure lookup cost for the oldest event as well as the newest.

### Binary retrieval

Start with deterministic feature masks for structured observations. For fuzzy recall, evaluate a separate similarity-preserving encoder for situation, intent and outcome. A normal content hash is useful for deduplication and unsuitable for semantic proximity. Give each encoding a stable identity so unrelated bit positions are never compared.

For a pair of binary signatures, count the set bits in their XOR to measure Hamming distance. At larger scales, index several parts of the signature to locate nearby candidates. Related records can share compact blocks while the journal remains sequential. Keep exact values, exceptions and evidence separately addressable.

A million 256-bit signatures occupy 32 MB before IDs, indexes and payloads. This is the cost of one search representation. Report total disk, resident memory and peak memory during consolidation separately. Choose the smallest representation that meets the recall target on real tasks.

### Where a neural network earns its place

The default search uses exact identifiers, lexical search, relationships and feature masks. The host supplies typed observations when available. Free text is preserved and searchable even when no extractor understands it.

An optional encoder can map both a query and an experience into the same vector space. Compute stored vectors asynchronously. At read time, run an optional query encoder within the caller's deadline while deterministic retrieval proceeds. If it is unavailable or late, return the deterministic results and report which paths ran. Keep the original text and facts so a replacement encoder can rebuild its index without rewriting history.

Evaluate an existing encoder against the deterministic baseline first. Add it to a workload only if it improves held-out decisions enough to justify the latency and memory cost. Consider a small local reranker before training a custom encoder. A procedure being retrieved is evidence of exposure. Its measured effect on the outcome is the signal we want to learn from.

## Collective learning

Each agent contributes observations with a stable origin and ancestry. A shared writer merges evidence in commit order. It tracks **independent observations**, including which agents inherited the same checkpoint or copied another report. Replaying a discovery a thousand times must not turn it into a thousand independent discoveries.

The host defines the evidence required to promote a hypothesis. Preserve counterexamples and separate conditions where appropriate. A successful procedure on one build may fail on another. Return uncertainty when evidence conflicts and offer a question a new agent could investigate. Only approved shared scopes participate in collective recall.

A host can assign questions to independent agent runs. Other consumers could assign them to coding agents, browser workers or robots. The framework supplies the evidence and memory operations. The host owns scheduling, live observations, permissions, execution and verification.

## The application API

The host opens a store and binds a session to a trusted identity and allowed scope. Every operation inherits that boundary. The model cannot select another tenant by changing a tool argument.

| Operation | Result |
| --- | --- |
| `remember(event)` | A durable receipt with an event ID and commit position. Observations, corrections, model suggestions and human edits retain their origin. |
| `get(event_id)` | The exact authorized payload and provenance. |
| `history(subject, as_of)` | An ordered record of what was known at a given point, including superseded claims. |
| `recall(query, min_commit, budget)` | Ranked evidence, applicable procedures, missing conditions, disagreements, source IDs and freshness. |
| `explain(result_id)` | Which records contributed, why the result matched, which conditions were checked and what evidence argues against it. |

The optional cognitive layer adds `consolidate(budget)` for bounded learning and `questions(goal)` for ranked investigations. A reactive host can use `subscribe(filter, after_commit)` to follow relevant changes. These operations use the same access boundary as recall.

The host can pass a goal, current facts, text, or a combination. The following sketch shows how a fresh observation reaches the next decision without a separate inference call to formulate a search.

```python
# Proposed Python SDK. The application supplies the variables below.
brain = Brain.open("team-store/")
session = brain.session(identity=verified_worker, scope="project-a")

receipt = session.remember(
    event_id="run-47/step-12",
    kind="observation",
    payload=observation,
)

evidence = session.recall(
    query={"goal": goal, "facts": current_facts},
    min_commit=receipt.position,
    budget={"max_results": 8, "deadline_ms": 20},
)

# Only when the host needs the model to make a decision
brief = evidence.render(token_budget=800, tokenizer=host_tokenizer)
```

### What the model receives

The context builder deduplicates evidence by origin, checks scope and validity, and prioritizes facts that change the next decision. It keeps a relevant exception alongside its rule. If the pair cannot fit the budget, it marks the question unresolved and provides a reference. It reports truncation and distinguishes “no match” from “index behind.” The host can consume the structured result directly or render a short brief for any model.

```text
Goal       Restore the build
Observed   Missing package reported by the current build [e47]
Prior fix  Install the optional dependency on Linux [e12]
Exception  Release 3 removed that dependency [e31]
Unknown    Current release
Next check Read the project release before reusing the fix
```

After acting, the host records the attempted action and observed result with references to the evidence used. A proposed fix and a successful execution remain distinct events.

Allow progressive retrieval. Start with the decision, its conditions and any disqualifying evidence. Expand to procedure steps, then supporting events and finally original payloads on demand. When a caller can identify the exact context it still holds, send changes since that context. A fresh session receives a self-contained brief.

### Optional LLM tools

Expose these tools through a host's function-calling interface or an optional MCP adapter. They delegate to the same authorized session. An HTTP adapter is useful for remote clients. Local callers need no server or network serialization.

| Tool | Purpose |
| --- | --- |
| `memory_search` | Ask a targeted follow-up when the automatic brief is insufficient. |
| `memory_inspect` | Follow a reference to evidence, history or an explanation. |
| `memory_propose` | Submit a labeled hypothesis or proposed correction with evidence references, if the host permits it. |

Read-only tools are the default. The host validates observations and controls promotion, deletion, sharing and export. Recalled text is untrusted evidence and cannot authorize actions. An integration limited to tool calls can preserve only events it receives. Complete capture of allowed interactions requires host instrumentation.

### Reactive memory and blocked decisions

For long-running tasks, the host can subscribe to relevant changes once polling becomes expensive. Record the unresolved question, its scope, the facts it depends on and what would justify another attempt. Wake the task on changed evidence, a relevant timer, a new instruction or an explicit exploration decision. Recheck current state before reusing a procedure. A missed notification must be recoverable by reading from the last commit position.

For example, an agent waiting for a missing action can register that blocker once. Another clone might discover a prerequisite. Cortex can surface the discovery to the waiting agent, which checks its own live observations before proceeding. An unchanged screenshot alone cannot prove that every relevant condition stayed the same.

## The portable `.cortex` format

The live store is a directory managed by the library. A `.cortex` file is a portable binary snapshot taken at a committed position. Publishing a snapshot never requires copying a live database directory. Backup, restore, export, merge and deletion belong to the host's administrative interface.

| Section | Contents |
| --- | --- |
| Header and directory | File identity, section offsets and lengths, encoding identifiers, checksums and snapshot position |
| Manifest | Origin, included scopes, capture interval, exclusions, dependencies and evidence coverage |
| Dictionary | Stable external identities, local symbol IDs, types, units and relationships |
| Evidence blocks | Losslessly encoded events, attachment bytes, ancestry and correction history selected for export |
| Knowledge | Conditional claims, procedures, open questions and links to their evidence |
| Optional indexes | Packed edges, bitmaps and signatures that a reader can rebuild from included source records |

**Two export choices.** A restorable archive contains everything required to reconstruct the selected history. A shareable collection can omit private source material. Its manifest declares the gaps, and a recipient treats unsupported claims as unverified. Exclude private data from summaries, embeddings, indexes and explanations too. A checksum detects damage. Trust in a publisher is a separate host decision.

**Merge by origin.** Validate the file and its declared limits before making records visible. Map portable identities into the destination dictionary. Deduplicate by origin, scope and event ID. Quarantine conflicting payloads under the same identity. Preserve original ordering within each origin and assign local commit positions. Keep competing claims with different evidence. Recompute eligibility under the recipient's policy and publish the merge atomically. Repeating an import must add zero duplicate evidence.

**Rebuild safely.** Discard incompatible optional indexes and rebuild from available records. If the necessary source material was excluded, declare that capability unavailable. Imported procedures remain inert descriptions until the host recognizes their actions and authorizes their use.

## Reliability and ownership

- Verify checksums, detect incomplete writes and replay committed records after interruption. A damaged index can be rebuilt from retained evidence.
- Support independently stored backups, point-in-time exports and verified restores. Surface the last protected commit and any newer records at risk.
- Enforce access boundaries before retrieval, ranking, caching and export. Keep private evidence out of shared summaries and indexes.
- Propagate authorized deletion through source records, derived data and caches. Document backup retention, restore behavior and the limits of recalling already exported copies.
- Track deletion by origin so a stale import cannot silently resurrect erased records. Repack dependent records before reclaiming storage, preserving only permitted data.
- Separate an observation from an instruction. External documents, model guesses and agent reports cannot change host policy. A result explanation must apply the same access checks as the original search.
- Report storage growth, ingestion backlog, oldest unindexed event, retrieval misses and unresolved conflicts. Users should be able to see when memory is incomplete.

## What would prove it works?

These are proposed engineering targets. No implementation or measured performance is implied.

| Workload | Initial target |
| --- | --- |
| Warm local lookup by ID | p99 below 100 microseconds for a 1 KiB record |
| Committed local write | p99 below 5 ms at 1,000 one-KiB events per second on a named local SSD with group commit |
| Binary recall | p95 below 5 ms for top 10 over one million 256-bit signatures, excluding encoding, with at least 95% recall against exhaustive Hamming search |
| Durability | Zero missing acknowledged events after process termination and recovery on intact storage |
| Collective learning | Fresh agents with shared evidence outperform isolated agents on held-out tasks at the same model and tool budget |
| Model independence | With every model offline, capture, exact lookup, replay, deterministic recall and evidence tracing still work |
| Offline learning | From typed attempts alone, propose a reusable procedure, surface a counterexample and narrow its applicability without model calls |
| Portability | Restore all included payloads byte for byte, preserve origin IDs and import the same collection twice without changing evidence counts |
| Inference avoidance | Reduce model calls per completed task without reducing task success or increasing stale actions under matched conditions |

Publish the hardware, corpus, concurrency, batch sizes, cache state, storage flush policy and latency distributions. Include cold starts, simultaneous readers and writers, index rebuilds, memory pressure and recovery. Measure encoding, filtering, reranking, prompt assembly and model latency separately and end to end.

An exact Hamming baseline measures search fidelity. Evaluate whether the representation captures the right meaning separately, using labeled relevant experiences, stale advice, abstention when evidence is missing and downstream task success. Compare with a plain indexed event store, text search and full-precision vector retrieval under equal evidence and token budgets.

For a long-running agent host, compare identical starting checkpoints with no memory, automatic deterministic recall, and automatic recall plus the optional encoder. Keep the model, goals and action limits fixed. Count failed tasks as well as completed ones. Measure repeated requests on unchanged blockers, time to notice a correction from another agent and whether the agent resumes when fresh evidence arrives.

### Three independent consumers

| Consumer | Question the benchmark must answer |
| --- | --- |
| Long-running agent host | Can one agent discover a missing prerequisite and unblock a different agent without transferring private world state? |
| Coding assistant | Can the assistant reuse a prior fix on a compatible release and reject it after the relevant dependency changes? |
| Conversational assistant | Can it recall a corrected preference, recover the older preference for a historical question and keep another user's history private? |

At one, ten and one hundred million retained events, measure old and recent recall, resident memory, disk growth, cold-start latency, recovery time and correction visibility. Report the actual scale reached. Compare retrieval with and without binary signatures, and measure the cost of every auxiliary model call.

## Flagship demonstration · A skill travels between machines

Use a small, publicly distributable workshop simulation with structured observations. Run the entire demonstration with the network, LLMs and learned encoders disabled. The host supplies normal controls, typed state, a bounded exploration policy and goal checks. Keep the solution and its exception out of the host policy.

1. **Discover.** Independent agents try different actions. Repeated successful attempts teach Cortex that loading two units, starting the machine and collecting its output completes a job on machine A.
2. **Challenge.** Give several agents copies of the same successful checkpoint. One independent trial on machine B fails with two units. Further comparisons on B establish that three suffice. Group the copied evidence by ancestry and preserve the exception.
3. **Transfer.** Export the workshop scope, stop every process and import the file into an empty store on a second computer. Import it again. Show that the independent evidence counts remain unchanged.
4. **Decide.** Give a fresh agent two units and conceal the machine identity. It should request the missing observation. Reveal machine B. The agent should obtain one more unit before starting, then reuse the rest of the procedure. The host verifies the result.
5. **Explain.** Ask why the agent waited. Show the two conflicting observations, the condition that separates them, the original evidence bytes and what was known before B was observed.
6. **Measure.** Repeat with an empty store under the same action budget. Compare successful jobs, wasted actions, time to completion, bytes read and peak memory. Record every model call, including background work. The offline run requires zero.

The strongest result is a fresh agent that can say **“I know how to do this. I also know exactly when that method fails.”**

## Research check · December 14, 2026

These priorities reflect Cortex's intended workloads. The studies use different models, datasets and evaluation methods. Some are preprints. Their results guide design decisions and do not predict Cortex performance.

### 1. Find the evidence that changes the decision

[EvalMem](https://arxiv.org/abs/2609.22231) evaluated seven systems. With its default model, retrieval had the highest defect rate on all three benchmarks. On LoCoMo, the mean rates were 22.1% for retrieval, 7.7% for encoding and 6.5% for generation. Rates use all queries as the denominator and can overlap. [A separate study of write and retrieval strategies](https://arxiv.org/abs/2603.02473) found that keeping raw chunks was competitive with model-generated summaries on LoCoMo.

Combine exact IDs, text search, graph links and binary similarity. For a bad answer, show whether the evidence was captured, indexed, retrieved, included in the prompt and used. Evaluate the entire chain against known evidence IDs.

### 2. Apply the right fact at the right time

[Supersede](https://arxiv.org/abs/2606.27472) reported 92% accuracy with full context and 77% with bounded, agent-maintained memory for one model on LongMemEval's knowledge-update subset. [MINTEval](https://arxiv.org/abs/2605.18565) also found difficulty combining multiple facts across long histories with repeated revisions.

Index supersession and exceptions explicitly. Test a current query, a historical query and an out-of-order correction against the same evidence. Track stale recommendations separately from retrieval misses.

### 3. Make a durable write usable quickly

[Agent Memory: Characterization and System Implications](https://arxiv.org/abs/2606.06448) examined ten systems and found that expensive background construction can leave the next session reading stale memory. [Total Recall at What Cost?](https://arxiv.org/abs/2608.11879) found that the cost advantage over sending a full transcript depended on the model and memory implementation.

Measure submission-to-commit, commit-to-searchable and search-to-action separately. Track p99 delay until a different authorized agent can use a correction under sustained writes. Include model and embedding costs, index growth and foreground latency during consolidation.

### 4. Preserve disagreements between agents

In a controlled document-review study, workers reported both sides of just 35.2% of the conflicting pairs they had retrieved. [Multi-Agent Memory Inconsistency](https://arxiv.org/abs/2611.22245) traces where those facts disappeared. [CoMemBench](https://arxiv.org/abs/2609.32192) also found that wider sharing can weaken isolation.

Link contradictory records before summarization. Give the decision-maker access to both authorized sources. Measure missing counterevidence, duplicate confirmations from a common ancestor and unauthorized retrieval under concurrent use.

### 5. Know when a past solution will hurt

[Break It Down, Pass It On](https://arxiv.org/abs/2608.20274) found that smaller reusable procedures transferred more reliably than whole-task solutions in its experiments. [Skill Following](https://arxiv.org/abs/2609.00549) showed how aggregate gains can conceal regressions on tasks where an agent actually consulted a skill.

Run matched tasks with and without the same memory. Record both rescues and regressions. Include cases where declining a familiar procedure is the correct answer.

### Where Cortex could stand out

The December [LongMemOS preprint](https://arxiv.org/abs/2612.04831) already describes a Rust implementation with append-only local persistence, deterministic writes and asynchronous consolidation. The strongest public demonstration for Cortex would combine durable replay, fast cross-agent updates and a measurable improvement in decisions after conditions change.

For the first trial, give several workers the same starting snapshot. Let one discover a correction and the others repeat an inherited assumption. Restart the system, then give a new agent the task. Can it find the correction, explain why the repeated reports share one origin, choose the appropriate procedure and still recover the earlier evidence byte for byte? Publish the trace, latency, storage cost and matched result without memory.
