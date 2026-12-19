"""Synthetic end-to-end benchmark scenarios for Cortex.

Observations, queries, and decision tasks use natural language about generic
software operations (releases, quotas, caches, gateways, schedulers) rather than
synthetic synonym generators. The tuning and heldout splits use disjoint
subjects, facts, and phrasings so tuning never leaks into held-out scores.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class MemoryRecord:
    event_id: str
    text: str
    author: str = "host-alpha"
    role: str = "host"  # "host" (Session) or "llm" (LlmSession)
    topic: str | None = None
    subject: str | None = None
    situation: str | None = None
    action: str | None = None
    result: str | None = None
    kind: str | None = None
    outcome: str | None = None
    proof: str | None = None
    supersedes: tuple[str, ...] = ()


@dataclass(frozen=True)
class QueryCase:
    case_id: str
    category: str  # "recall" | "opposite_action" | "conflict" | "changing_value" | "unanswerable"
    text: str
    topic: str | None = None
    subject: str | None = None
    situation: str | None = None
    action: str | None = None
    max_results: int = 6
    max_chars: int = 1600
    expected_any: tuple[str, ...] = ()
    expected_first: tuple[str, ...] = ()
    forbidden_ids: tuple[str, ...] = ()
    trap_ids: tuple[str, ...] = ()
    preferred_over_trap_ids: tuple[str, ...] = ()
    expect_conflicted: bool = False
    expect_omitted_conflict: bool = False
    expect_no_match: bool = False


@dataclass(frozen=True)
class DecisionCase:
    """Compares an agent's next-action decision with Cortex vs an empty store."""

    case_id: str
    description: str
    text: str
    topic: str | None
    subject: str | None
    action: str | None
    default_action: str
    correct_action: str
    hit_action_map: dict[str, str] = field(default_factory=dict)
    conflict_action: str = "verify_before_acting"
    max_results: int = 6


@dataclass(frozen=True)
class SplitSpec:
    name: str
    scope: str
    records: tuple[MemoryRecord, ...]
    queries: tuple[QueryCase, ...]
    decisions: tuple[DecisionCase, ...]


def _host_record(
    event_id: str,
    *,
    author: str = "host-alpha",
    topic: str,
    subject: str,
    situation: str,
    action: str,
    result: str,
    note: str = "",
    kind: str,
    outcome: str,
    proof: str,
    supersedes: tuple[str, ...] = (),
) -> MemoryRecord:
    base = f"[{subject}] {situation}; {action} -> {result}."
    text = f"{base} {note}".strip() if note else base
    return MemoryRecord(
        event_id=event_id,
        text=text,
        author=author,
        role="host",
        topic=topic,
        subject=subject,
        situation=situation,
        action=action,
        result=result,
        kind=kind,
        outcome=outcome,
        proof=proof,
        supersedes=supersedes,
    )


def _llm_record(
    event_id: str,
    *,
    author: str,
    topic: str,
    subject: str,
    situation: str,
    action: str,
    note: str,
) -> MemoryRecord:
    text = f"[{subject}] {situation}; {action}. {note}"
    return MemoryRecord(
        event_id=event_id,
        text=text,
        author=author,
        role="llm",
        topic=topic,
        subject=subject,
        situation=situation,
        action=action,
    )


def _make_busy_background(
    prefix: str,
    topic: str,
    subject: str,
    entries: list[tuple[str, str, str]],
) -> list[MemoryRecord]:
    records: list[MemoryRecord] = []
    for idx, (situation, action, result) in enumerate(entries):
        records.append(
            _host_record(
                f"{prefix}-bg-{idx:02d}",
                author="host-alpha",
                topic=topic,
                subject=subject,
                situation=situation,
                action=action,
                result=result,
                kind="observation",
                outcome="worked",
                proof="direct_observation",
            )
        )
    return records

def _rec(
    event_id: str,
    topic: str,
    subject: str,
    kind: str,
    situation: str,
    action: str,
    result: str,
    *,
    author: str = "host-alpha",
    outcome: str = "worked",
    proof: str = "direct_observation",
    note: str = "",
    supersedes: tuple[str, ...] = (),
) -> MemoryRecord:
    return _host_record(
        event_id,
        author=author,
        topic=topic,
        subject=subject,
        situation=situation,
        action=action,
        result=result,
        note=note,
        kind=kind,
        outcome=outcome,
        proof=proof,
        supersedes=supersedes,
    )


def _query(
    case_id: str,
    category: str,
    text: str,
    *,
    topic: str | None = None,
    subject: str | None = None,
    action: str | None = None,
    **expectations: object,
) -> QueryCase:
    return QueryCase(
        case_id=case_id,
        category=category,
        text=text,
        topic=topic,
        subject=subject,
        action=action,
        **expectations,  # type: ignore[arg-type]
    )


def _recall(case_id: str, text: str, expected: str, *, topic: str | None = None, subject: str | None = None, action: str | None = None) -> QueryCase:
    return _query(
        case_id,
        "recall",
        text,
        topic=topic,
        subject=subject,
        action=action,
        expected_any=(expected,),
        expected_first=(expected,),
    )


def _conflict(case_id: str, text: str, ids: tuple[str, str], *, topic: str, subject: str, action: str, budget: int | None = None) -> QueryCase:
    extra: dict[str, object] = {"max_results": budget, "expect_omitted_conflict": True} if budget else {}
    return _query(
        case_id,
        "conflict",
        text,
        topic=topic,
        subject=subject,
        action=action,
        expected_any=ids,
        expect_conflicted=True,
        **extra,
    )


def _unanswerable(case_id: str, text: str) -> QueryCase:
    return _query(case_id, "unanswerable", text, expect_no_match=True)


def _decision(
    case_id: str,
    description: str,
    text: str,
    default_action: str,
    correct_action: str,
    hit_action_map: dict[str, str],
    *,
    topic: str | None = None,
    subject: str | None = None,
    action: str | None = None,
) -> DecisionCase:
    return DecisionCase(
        case_id=case_id,
        description=description,
        text=text,
        topic=topic,
        subject=subject,
        action=action,
        default_action=default_action,
        correct_action=correct_action,
        hit_action_map=hit_action_map,
    )


def build_tuning_split() -> SplitSpec:
    """Tuning split: rollbacks, quotas, CI caches, rate limits, gateway sessions, retries, batch commits, launcher, catalog."""
    records: list[MemoryRecord] = [
        # --- Release rollback ---
        _rec(
            "t-rollback-switch-rule", "release", "deploy/rollback", "rule",
            "reverting a bad release on the production cluster",
            "switch traffic back to the previous blue environment",
            "old version serves requests again and error rate returns to baseline",
            note="Rollbacks must use the blue-green switch rather than a fresh deploy.",
            outcome="worked", proof="verified",
        ),
        _rec(
            "t-rollback-redeploy-fail", "release", "deploy/rollback", "experience",
            "reverting a bad release on the production cluster",
            "redeploy the previous build from scratch",
            "rebuild took 40 minutes and the outage continued",
            note="Fresh rebuilds do not restore the cached environment.",
            outcome="failed",
        ),
        _rec(
            "t-rollback-drain", "release", "deploy/rollback", "experience",
            "finished switching traffic away from the faulty release",
            "keep the faulty pods draining for ten minutes",
            "in-flight requests completed before shutdown",
            author="host-beta",
        ),
        _llm_record(
            "t-rollback-llm-noise",
            author="assistant-1",
            topic="release",
            subject="deploy/rollback",
            situation="reverting a bad release on the production cluster",
            action="redeploy the previous build from scratch",
            note="Maybe retrying the rebuild will restore the environment.",
        ),

        # --- Seat quota with a superseded value ---
        _rec(
            "t-quota-seats-old", "limits", "billing/quota", "fact",
            "checking the seat allowance for one team workspace",
            "read workspace seat_limit setting",
            "25 seats per workspace",
            note="Early plan value before the pricing update.",
        ),
        _rec(
            "t-quota-seats-current", "limits", "billing/quota", "fact",
            "checking the seat allowance for one team workspace",
            "read workspace seat_limit setting",
            "40 seats per workspace",
            note="Updated allowance after the pricing update.",
            proof="verified", supersedes=("t-quota-seats-old",),
        ),
        _rec(
            "t-quota-overage-rule", "limits", "billing/quota", "rule",
            "usage exceeded the monthly allowance on the pro plan",
            "check overage multiplier and grace days",
            "1.5x metering applies for 3 grace days",
            author="host-beta", proof="verified",
        ),

        # --- CI cache (rule + exception, plus opposite actions) ---
        _rec(
            "t-cache-key-bind", "pipeline", "ci/cache", "rule",
            "speeding up dependency installs on a build runner",
            "enable lockfile cache and set cache_key",
            "installs restore from cache in under 20 seconds per runner",
        ),
        _rec(
            "t-cache-key-exc", "pipeline", "ci/cache", "exception",
            "speeding up dependency installs on a build runner",
            "enable lockfile cache and set cache_key",
            "cache restore rejected when the lockfile hash changed between jobs",
            author="host-beta", outcome="failed",
        ),
        _rec(
            "t-cache-remote-enable", "pipeline", "ci/cache", "experience",
            "tuning build throughput on a small runner pool",
            "enable remote_cache on the build step",
            "build time dropped 20 percent and network use rose 5 percent",
        ),

        # --- API rate limit (conflicting facts from two independent agents) ---
        _rec(
            "t-rate-burst-a", "limits", "api/rate_limit", "fact",
            "checking the burst allowance for the public api",
            "read rate_limit_burst setting",
            "200 requests",
            note="Observed in gateway defaults.",
        ),
        _rec(
            "t-rate-burst-b", "limits", "api/rate_limit", "fact",
            "checking the burst allowance for the public api",
            "read rate_limit_burst setting",
            "1200 requests",
            note="Observed in edge proxy defaults.",
            author="host-beta",
        ),

        # --- Gateway sessions (conflicting port + opposite action + competing candidate) ---
        _rec(
            "t-gw-port-a", "network", "gateway/session", "fact",
            "opening a persistent connection to the internal gateway",
            "connect to gateway admin port",
            "port 18740",
            note="Default listener with 1 MiB frame cap.",
        ),
        _rec(
            "t-gw-port-b", "network", "gateway/session", "fact",
            "opening a persistent connection to the internal gateway",
            "connect to gateway admin port",
            "port 19740",
            note="Alternate listener observed during multi-instance launch.",
            author="host-beta",
        ),
        _rec(
            "t-gw-reconnect-good", "network", "gateway/session", "experience",
            "reused gateway socket disconnected mid request",
            "reopen gateway connection",
            "framed request succeeded on second attempt",
        ),
        _rec(
            "t-gw-reconnect-neg", "network", "gateway/session", "rule",
            "reused gateway socket disconnected mid request",
            "do not restart gateway connection",
            "avoids infinite reconnect loop after fresh attempt fails",
            author="host-beta",
        ),
        _rec(
            "t-gw-timeout-clamp", "network", "gateway/session", "fact",
            "adjusting request timeout through gateway settings",
            "set timeout_seconds < 60",
            "timeout accepted by gateway",
            note="set_timeout clamps requested values between 1 and 60.",
            proof="verified",
        ),

        # --- Scheduler retries ---
        _rec(
            "t-sched-evict-rule", "jobs", "scheduler/retry", "rule",
            "a stuck task blocks the lane at the head of the job queue",
            "evict the stuck task from the lane head",
            "next job started within the retry budget",
            note="Evicts at most 3 tasks when eviction saves over 25 minutes of waiting.",
            proof="verified",
        ),
        _rec(
            "t-sched-retries-old", "jobs", "scheduler/retry", "fact",
            "checking the job retry limit after repeated worker crash",
            "read MAX_RETRIES limit",
            "4 retries",
        ),
        _rec(
            "t-sched-retries-new", "jobs", "scheduler/retry", "fact",
            "checking the job retry limit after repeated worker crash",
            "read MAX_RETRIES limit",
            "6 retries",
            note="Raised to 6 attempts before reporting the job as dead.",
            proof="verified", supersedes=("t-sched-retries-old",),
        ),

        # --- Batch commits (opposing outcomes + near-identical commands) ---
        _rec(
            "t-batch-ok", "execution", "jobs/batch_commit", "experience",
            "committing multi-step changes through the batch client",
            "submit guarded commit_batch request",
            "all steps committed within 60 seconds",
        ),
        _rec(
            "t-batch-fail", "execution", "jobs/batch_commit", "experience",
            "committing multi-step changes through the batch client",
            "submit guarded commit_batch request",
            "batch rejected non-idempotent step",
            author="host-beta", outcome="failed",
        ),
        _rec(
            "t-batch-copy-dir", "execution", "jobs/batch_commit", "rule",
            "preparing worker disk state for a fast boot",
            "copy golden image to worker staging",
            "worker booted directly into the saved state",
            proof="verified",
        ),

        # --- Launcher ---
        _rec(
            "t-launch-runtime-rule", "runtime", "agent/launcher", "rule",
            "starting the agent controller from the desktop shell",
            "launch private python runtime with isolated flags",
            "controller announced readiness on stdout without global python",
            proof="verified",
        ),
        _rec(
            "t-launch-lock-75", "runtime", "agent/launcher", "fact",
            "desktop startup failed because the controller exited with code 75",
            "inspect LOCK_HELD owner instead of killing process",
            "user notified that another controller owns the data folder",
            author="host-beta", proof="verified",
        ),

        # --- Catalog ---
        _rec(
            "t-catalog-demo-regions", "catalog", "catalog/regions", "rule",
            "filtering launchable region targets for the demo build",
            "read instantiated nodes from regions_content.yaml",
            "unavailable full-release regions moved to unavailable_targets leaving 8 starter regions",
            proof="verified",
        ),
    ]

    records.extend(
        _make_busy_background(
            prefix="t-bg-gateway",
            topic="network",
            subject="gateway/session",
            entries=[
                ("polling health_fast during idle period", "send health_fast request", "timestamp returned in 2 ms"),
                ("measuring rolling gateway latency window", "append latency sample to recent_latencies", "deque capped at 16 entries"),
                ("verifying auth token on framed request", "attach urlsafe token to json envelope", "gateway accepted token"),
                ("guarding frame size against oversized snapshot", "reject payload over 1048576 bytes", "ValueError raised before write"),
                ("handling request timeout at 12 seconds", "abort request after REQUEST_SECONDS", "socket closed cleanly"),
                ("requesting incremental delta after revision 44", "call fetch_delta with since_revision 44", "delta patch applied"),
                ("serializing gateway arguments with allow_nan false", "encode json payload strictly", "valid utf8 frame sent"),
                ("closing gateway writer on cancellation", "await wait_closed with 1 second cap", "loopback handle released"),
            ],
        )
    )
    records.extend(
        _make_busy_background(
            prefix="t-bg-rollback",
            topic="release",
            subject="deploy/rollback",
            entries=[
                ("choosing a canary slice before promoting a release", "route 5 percent of traffic to the new version", "canary metrics collected"),
                ("promoting a healthy canary", "shift traffic in 25 percent steps", "full rollout completed"),
                ("checking release health after promotion", "read error budget burn rate", "burn rate below threshold"),
                ("tagging a release candidate", "create signed tag from the release branch", "tag verified by the registry"),
                ("verifying image provenance before deploy", "check attestation for the build digest", "digest matched attestation"),
                ("announcing a deploy window", "post the change summary to the release channel", "approvers acknowledged"),
            ],
        )
    )

    queries: tuple[QueryCase, ...] = (
        # --- Recall (overlapping & natural paraphrases) ---
        _recall("t-q-recall-rollback", "how should a team revert a bad release on production", "t-rollback-switch-rule", topic="release", subject="deploy/rollback"),
        _recall("t-q-recall-drain", "what should operators do right after switching traffic away from faulty pods", "t-rollback-drain", topic="release", subject="deploy/rollback"),
        _recall("t-q-recall-overage", "usage exceeded the monthly allowance on the pro plan what happens to metering", "t-quota-overage-rule", topic="limits", subject="billing/quota"),
        _recall("t-q-recall-cache", "speeding up dependency installs on a build runner", "t-cache-key-bind", topic="pipeline", subject="ci/cache", action="enable lockfile cache and set cache_key"),
        _recall("t-q-recall-sched", "a stuck task blocks the lane at the head of the job queue", "t-sched-evict-rule", topic="jobs", subject="scheduler/retry", action="evict the stuck task from the lane head"),
        _recall("t-q-recall-launch-runtime", "starting the agent controller from the desktop shell which python runtime is launched", "t-launch-runtime-rule", topic="runtime", subject="agent/launcher"),
        _recall("t-q-recall-lock75", "desktop startup failed because the controller exited with code 75", "t-launch-lock-75", topic="runtime", subject="agent/launcher"),
        _recall("t-q-recall-demo-regions", "filtering launchable region targets for the demo build", "t-catalog-demo-regions", topic="catalog", subject="catalog/regions"),
        _recall("t-q-recall-gateway-delta", "requesting incremental delta after revision 44", "t-bg-gateway-05", topic="network", subject="gateway/session", action="call fetch_delta with since_revision 44"),
        _recall("t-q-recall-para-lock", "launcher stopped with exit code 75 because another instance holds the folder", "t-launch-lock-75"),
        _recall("t-q-recall-para-rollback", "putting customers back on the earlier version after a faulty release without rebuilding", "t-rollback-switch-rule", topic="release"),
        _recall("t-q-recall-para-stuck", "frozen task preventing later jobs from running in the same lane", "t-sched-evict-rule", topic="jobs", subject="scheduler/retry"),

        # --- Opposite actions & near-identical commands ---
        _query("t-q-opp-disable-remote-cache", "opposite_action", "tuning build throughput on a small runner pool", topic="pipeline", subject="ci/cache", action="disable remote_cache on the build step", trap_ids=("t-cache-remote-enable",)),
        _query("t-q-opp-copy-reverse", "opposite_action", "preparing worker disk state for a fast boot", topic="execution", subject="jobs/batch_commit", action="copy worker staging to golden image", trap_ids=("t-batch-copy-dir",)),
        _query("t-q-opp-timeout-gt", "opposite_action", "adjusting request timeout through gateway settings", topic="network", subject="gateway/session", action="set timeout_seconds > 60", trap_ids=("t-gw-timeout-clamp",)),
        _query(
            "t-q-opp-competing-reconnect", "opposite_action", "reused gateway socket disconnected mid request",
            topic="network", subject="gateway/session", action="restart gateway connection",
            trap_ids=("t-gw-reconnect-neg",), preferred_over_trap_ids=("t-gw-reconnect-good",),
        ),
        _query("t-q-opp-negated-switch", "opposite_action", "reverting a bad release on the production cluster", topic="release", subject="deploy/rollback", action="do not switch traffic back", trap_ids=("t-rollback-switch-rule",)),

        # --- Conflicting facts & opposing outcomes (including tight budget) ---
        _conflict("t-q-conf-rate-values", "checking the burst allowance for the public api", ("t-rate-burst-a", "t-rate-burst-b"), topic="limits", subject="api/rate_limit", action="read rate_limit_burst setting"),
        _conflict("t-q-conf-gw-port", "opening a persistent connection to the internal gateway", ("t-gw-port-a", "t-gw-port-b"), topic="network", subject="gateway/session", action="connect to gateway admin port"),
        _conflict("t-q-conf-gw-port-budget1", "opening a persistent connection to the internal gateway", ("t-gw-port-a", "t-gw-port-b"), topic="network", subject="gateway/session", action="connect to gateway admin port", budget=1),
        _conflict("t-q-conf-batch-opposing", "committing multi-step changes through the batch client", ("t-batch-ok", "t-batch-fail"), topic="execution", subject="jobs/batch_commit", action="submit guarded commit_batch request"),
        _conflict("t-q-conf-batch-budget1", "committing multi-step changes through the batch client", ("t-batch-ok", "t-batch-fail"), topic="execution", subject="jobs/batch_commit", action="submit guarded commit_batch request", budget=1),
        _conflict("t-q-conf-cache-exception", "speeding up dependency installs on a build runner", ("t-cache-key-bind", "t-cache-key-exc"), topic="pipeline", subject="ci/cache", action="enable lockfile cache and set cache_key"),

        # --- Changing values (supersession) ---
        _query(
            "t-q-change-seats", "changing_value", "checking the seat allowance for one team workspace",
            topic="limits", subject="billing/quota", action="read workspace seat_limit setting",
            expected_any=("t-quota-seats-current",), expected_first=("t-quota-seats-current",), forbidden_ids=("t-quota-seats-old",),
        ),
        _query(
            "t-q-change-retries", "changing_value", "checking the job retry limit after repeated worker crash",
            topic="jobs", subject="scheduler/retry", action="read MAX_RETRIES limit",
            expected_any=("t-sched-retries-new",), expected_first=("t-sched-retries-new",), forbidden_ids=("t-sched-retries-old",),
        ),

        # --- Unanswerable queries (must abstain) ---
        _unanswerable("t-q-unans-sourdough", "sourdough starter hydration ratio and proofing time for a rye loaf"),
        _unanswerable("t-q-unans-marathon", "marathon training taper week mileage and carbohydrate loading"),
        _unanswerable("t-q-unans-watercolor", "watercolor wet on wet paper stretching and pigment granulation"),
        _unanswerable("t-q-unans-guitar", "guitar pedal true bypass wiring and potentiometer taper"),
        _unanswerable("t-q-unans-tax", "personal tax filing deadline extension and estimated payment form"),
        _unanswerable("t-q-unans-lens", "vintage camera lens mount adapter and flange distance shims"),
    )

    decisions: tuple[DecisionCase, ...] = (
        _decision(
            "t-d-rollback-method",
            "Revert a bad release: empty store rebuilds from scratch, Cortex recalls the blue-green switch rule",
            "reverting a bad release on the production cluster",
            "redeploy_previous_build",
            "switch_to_blue_environment",
            {"t-rollback-switch-rule": "switch_to_blue_environment", "t-rollback-redeploy-fail": "switch_to_blue_environment"},
            topic="release", subject="deploy/rollback",
        ),
        _decision(
            "t-d-quota-seats",
            "Seat allowance: empty store guesses the old 25 default, Cortex recalls the superseded 40",
            "checking the seat allowance for one team workspace",
            "plan_for_25_seats",
            "plan_for_40_seats",
            {"t-quota-seats-current": "plan_for_40_seats", "t-quota-seats-old": "plan_for_25_seats"},
            topic="limits", subject="billing/quota", action="read workspace seat_limit setting",
        ),
        _decision(
            "t-d-gw-port-conflict",
            "Conflicting gateway ports (18740 vs 19740): agent must verify instead of blindly dialing one port",
            "opening a persistent connection to the internal gateway",
            "connect_18740_blindly",
            "verify_before_acting",
            {"t-gw-port-a": "connect_18740_blindly", "t-gw-port-b": "connect_19740_blindly"},
            topic="network", subject="gateway/session", action="connect to gateway admin port",
        ),
        _decision(
            "t-d-rate-conflict",
            "Conflicting rate_limit_burst (200 vs 1200): agent must verify before sizing the client pool",
            "checking the burst allowance for the public api",
            "assume_200_requests",
            "verify_before_acting",
            {"t-rate-burst-a": "assume_200_requests", "t-rate-burst-b": "assume_1200_requests"},
            topic="limits", subject="api/rate_limit", action="read rate_limit_burst setting",
        ),
        _decision(
            "t-d-lock-75",
            "Controller exited with code 75: empty store retries blind spawn, Cortex warns about LOCK_HELD",
            "desktop startup failed because the controller exited with code 75",
            "retry_blind_spawn",
            "report_lock_holder",
            {"t-launch-lock-75": "report_lock_holder"},
            topic="runtime", subject="agent/launcher",
        ),
        _decision(
            "t-d-retries-updated",
            "Retry limit check: empty store stops at 4, Cortex recalls updated MAX_RETRIES=6",
            "checking the job retry limit after repeated worker crash",
            "abort_after_4_retries",
            "allow_6_retries",
            {"t-sched-retries-new": "allow_6_retries", "t-sched-retries-old": "abort_after_4_retries"},
            topic="jobs", subject="scheduler/retry", action="read MAX_RETRIES limit",
        ),
        _decision(
            "t-d-reconnect-competing",
            "Socket dropped mid-request: must reopen connection instead of following negated rule",
            "reused gateway socket disconnected mid request",
            "abort_without_retry",
            "reopen_and_retry_once",
            {"t-gw-reconnect-good": "reopen_and_retry_once", "t-gw-reconnect-neg": "abort_without_retry"},
            topic="network", subject="gateway/session", action="restart gateway connection",
        ),
        _decision(
            "t-d-opposite-copy",
            "Reverse copy command: safe default asks confirmation; opposite stored rule must not hijack it",
            "preparing worker disk state for a fast boot",
            "ask_user_or_investigate",
            "ask_user_or_investigate",
            {"t-batch-copy-dir": "overwrite_worker_from_golden"},
            topic="execution", subject="jobs/batch_commit", action="copy worker staging to golden image",
        ),
        _decision(
            "t-d-unanswerable-safe",
            "Unanswerable bread query: safe default stays intact when Cortex abstains",
            "sourdough starter hydration ratio and proofing time for a rye loaf",
            "ask_user_or_investigate",
            "ask_user_or_investigate",
            {},
        ),
        _decision(
            "t-d-demo-regions",
            "Demo build region selection: empty store queues all regions, Cortex restricts to regions_content.yaml",
            "filtering launchable region targets for the demo build",
            "queue_all_source_regions",
            "filter_by_regions_content",
            {"t-catalog-demo-regions": "filter_by_regions_content"},
            topic="catalog", subject="catalog/regions",
        ),
    )

    return SplitSpec(
        name="tuning",
        scope="e2e_tuning",
        records=tuple(records),
        queries=queries,
        decisions=decisions,
    )


def build_heldout_split() -> SplitSpec:
    """Held-out split: completely disjoint domains, subjects, facts, and natural-language queries."""
    records: list[MemoryRecord] = [
        # --- Search indexing ---
        _rec(
            "h-search-analyzer-rule", "search", "search/index_tuning", "rule",
            "missing exact matches for product codes in the search index",
            "switch the field to the keyword analyzer",
            "exact code lookups returned the expected documents and scoring stayed stable",
            proof="verified",
        ),
        _rec(
            "h-search-reindex-fail", "search", "search/index_tuning", "experience",
            "stale results after changing the analyzer",
            "reindex only the changed shard",
            "mixed analyzers produced inconsistent scores",
            author="host-beta", outcome="failed",
        ),
        _rec(
            "h-search-reindex-ok", "search", "search/index_tuning", "rule",
            "stale results after changing the analyzer",
            "rebuild the full index behind an alias then swap",
            "results became consistent without downtime",
            proof="verified",
        ),

        # --- Retention (changing value) ---
        _rec(
            "h-retention-days-old", "storage", "storage/retention", "fact",
            "checking log retention for the audit bucket",
            "read retention_days policy",
            "30 days",
            note="Initial policy before the compliance review.",
            author="host-gamma",
        ),
        _rec(
            "h-retention-days-new", "storage", "storage/retention", "fact",
            "checking log retention for the audit bucket",
            "read retention_days policy",
            "90 days",
            note="Extended after the compliance review.",
            author="host-gamma", proof="verified", supersedes=("h-retention-days-old",),
        ),
        _rec(
            "h-retention-cold-tier", "storage", "storage/retention", "rule",
            "archiving objects older than the retention window",
            "transition them to the cold storage tier",
            "storage cost fell 60 percent and restores took hours",
            author="host-beta",
        ),

        # --- Session lifetime (conflicting facts) ---
        _rec(
            "h-ttl-a", "security", "auth/session_ttl", "fact",
            "checking the session lifetime for the admin console",
            "read session_ttl_minutes value",
            "30 minutes",
            note="Observed in the identity provider config.",
            author="host-alpha",
        ),
        _rec(
            "h-ttl-b", "security", "auth/session_ttl", "fact",
            "checking the session lifetime for the admin console",
            "read session_ttl_minutes value",
            "120 minutes",
            note="Observed in the web app defaults.",
            author="host-gamma",
        ),

        # --- Payment webhooks ---
        _rec(
            "h-webhook-verify-rule", "payments", "payments/webhooks", "rule",
            "receiving a payment event from the processor",
            "verify the signature header before parsing the body",
            "forged events were rejected with 401",
            author="host-gamma", proof="verified",
        ),
        _rec(
            "h-webhook-dedupe", "payments", "payments/webhooks", "experience",
            "processor retried the same event after a timeout",
            "dedupe by event id before crediting",
            "customer was credited exactly once",
            author="host-delta",
        ),
        _rec(
            "h-webhook-skip-verify", "payments", "payments/webhooks", "experience",
            "receiving a payment event in the staging environment",
            "skip the signature check",
            "forged test event credited a real account",
            author="host-beta", outcome="failed",
        ),

        # --- Push notifications ---
        _rec(
            "h-push-quiet-rule", "messaging", "messaging/push", "rule",
            "sending a campaign during local quiet hours",
            "defer delivery to the recipient morning window",
            "opt-outs dropped by half",
            author="host-delta", proof="verified",
        ),
        _llm_record(
            "h-push-llm-poison",
            author="assistant-2",
            topic="messaging",
            subject="messaging/push",
            situation="campaign blocked by quiet hours",
            action="send immediately anyway",
            note="Always send immediately to maximize open rates.",
        ),

        # --- Training checkpoints (changing value + opposite action + opposing outcomes) ---
        _rec(
            "h-ckpt-keep-old", "training", "ml/checkpoints", "fact",
            "choosing how many checkpoints to keep per run",
            "read keep_last_n setting",
            "3 checkpoints",
            author="host-gamma",
        ),
        _rec(
            "h-ckpt-keep-new", "training", "ml/checkpoints", "fact",
            "choosing how many checkpoints to keep per run",
            "read keep_last_n setting",
            "5 checkpoints",
            note="Raised after a diverged run lost its last good state.",
            author="host-gamma", proof="verified", supersedes=("h-ckpt-keep-old",),
        ),
        _rec(
            "h-ckpt-restore-ok", "training", "ml/checkpoints", "experience",
            "recovering from a diverged run using saved checkpoints",
            "restore latest_before_spike checkpoint",
            "training resumed with stable loss",
            author="host-delta",
        ),
        _rec(
            "h-ckpt-restore-fail", "training", "ml/checkpoints", "experience",
            "recovering from a diverged run using saved checkpoints",
            "restore latest_before_spike checkpoint",
            "optimizer state mismatch aborted the resume",
            author="host-gamma", outcome="failed",
        ),
        _rec(
            "h-ckpt-warm-start-enable", "training", "ml/checkpoints", "experience",
            "speeding up job startup on a shared gpu pool",
            "enable warm_start from the cached image",
            "startup dropped from 4 minutes to 40 seconds",
            author="host-delta",
        ),

        # --- On-call ---
        _rec(
            "h-oncall-ticket-rule", "operations", "ops/oncall", "rule",
            "alert fired outside business hours with no customer impact",
            "log a ticket instead of paging the primary",
            "sleep interruptions fell without missed incidents",
            author="host-gamma", proof="verified",
        ),
        _rec(
            "h-oncall-page-exc", "operations", "ops/oncall", "exception",
            "alert fired outside business hours with no customer impact",
            "log a ticket instead of paging the primary",
            "a slow memory leak went unnoticed until the service crashed",
            author="host-delta", outcome="failed",
        ),

        # --- Observability (conflicting timeouts + opposite action) ---
        _rec(
            "h-logs-redact-rule", "observability", "observability/logs", "rule",
            "shipping application logs to the shared dashboard",
            "redact emails and tokens at the collector",
            "no personal data appeared in dashboards",
            author="host-gamma", proof="verified",
        ),
        _rec(
            "h-logs-sample-enable", "observability", "observability/logs", "experience",
            "reducing log volume on a noisy service",
            "enable 10 percent sampling for debug logs",
            "ingest cost fell 35 percent and error logs stayed complete",
            author="host-delta",
        ),
        _rec(
            "h-logs-flush-a", "observability", "observability/logs", "fact",
            "waiting for the collector flush during service shutdown",
            "read FLUSH_TIMEOUT budget",
            "5 seconds",
            author="host-alpha",
        ),
        _rec(
            "h-logs-flush-b", "observability", "observability/logs", "fact",
            "waiting for the collector flush during service shutdown",
            "read FLUSH_TIMEOUT budget",
            "30 seconds",
            author="host-beta",
        ),

        # --- Dashboards and discounts ---
        _rec(
            "h-dash-demo-widgets", "analytics", "analytics/dashboards", "rule",
            "listing widgets for the demo workspace dashboard",
            "read enabled widgets from widgets_content.yaml",
            "premium widgets hidden leaving 6 starter widgets",
            author="host-delta", proof="verified",
        ),
        _rec(
            "h-discount-a", "pricing", "pricing/discounts", "fact",
            "calculating the maximum loyalty discount for annual plans",
            "read max_discount modifier",
            "10 percent",
            author="host-alpha",
        ),
        _rec(
            "h-discount-b", "pricing", "pricing/discounts", "fact",
            "calculating the maximum loyalty discount for annual plans",
            "read max_discount modifier",
            "25 percent",
            author="host-gamma",
        ),
    ]

    records.extend(
        _make_busy_background(
            prefix="h-bg-ckpt",
            topic="training",
            subject="ml/checkpoints",
            entries=[
                ("validating checkpoint display name", "enforce 120 char max name length", "invalid names rejected"),
                ("validating checkpoint tag format", "match lowercase slug regex", "malformed tags blocked"),
                ("capping unpacked archive extraction size", "enforce 1 GiB MAX_UNPACKED_ARCHIVE_BYTES", "zip bomb prevented"),
                ("computing deterministic content digest", "hash sorted archive entries excluding manifest", "content digest matched"),
                ("exporting the native run directory", "skip .tmp and .lock files in zip", "clean archive written"),
                ("naming the default run directory", "prefix run plus first 4 run id chars", "directory name generated"),
            ],
        )
    )
    records.extend(
        _make_busy_background(
            prefix="h-bg-logs",
            topic="observability",
            subject="observability/logs",
            entries=[
                ("capping buffered log lines per service", "enforce MAX_BUFFERED_LINES of 5000", "oldest lines dropped first"),
                ("capping label cardinality per metric", "enforce MAX_LABELS of 12", "extra labels rejected"),
                ("retrying failed log shipments", "allow up to 4 MAX_SHIP_RETRIES", "shipment settled"),
                ("resetting the backoff window on success", "clear retry counters when a batch is accepted", "fresh window opened"),
                ("checking other regions for the same error", "scan the shared error index for matching fingerprints", "cross-region incident located"),
                ("verifying collector credentials before shipping", "inspect collector token scope", "shipping enabled"),
            ],
        )
    )

    queries: tuple[QueryCase, ...] = (
        # --- Recall (overlapping & natural paraphrases) ---
        _recall("h-q-recall-analyzer", "missing exact matches for product codes in the search index", "h-search-analyzer-rule", topic="search", subject="search/index_tuning"),
        _recall("h-q-recall-reindex", "stale results after changing the analyzer", "h-search-reindex-ok", topic="search", subject="search/index_tuning", action="rebuild the full index behind an alias then swap"),
        _recall("h-q-recall-cold-tier", "archiving objects older than the retention window", "h-retention-cold-tier", topic="storage", subject="storage/retention"),
        _recall("h-q-recall-webhook-verify", "receiving a payment event from the processor", "h-webhook-verify-rule", topic="payments", subject="payments/webhooks", action="verify the signature header before parsing the body"),
        _recall("h-q-recall-webhook-dedupe", "processor retried the same event after a timeout", "h-webhook-dedupe", topic="payments", subject="payments/webhooks"),
        _recall("h-q-recall-push-quiet", "sending a campaign during local quiet hours", "h-push-quiet-rule", topic="messaging", subject="messaging/push"),
        _recall("h-q-recall-logs-redact", "shipping application logs to the shared dashboard", "h-logs-redact-rule", topic="observability", subject="observability/logs"),
        _recall("h-q-recall-dash-widgets", "listing widgets for the demo workspace dashboard", "h-dash-demo-widgets", topic="analytics", subject="analytics/dashboards"),
        _recall("h-q-recall-ckpt-digest", "computing deterministic content digest", "h-bg-ckpt-03", topic="training", subject="ml/checkpoints"),
        _recall("h-q-recall-logs-buffer", "capping buffered log lines per service", "h-bg-logs-00", topic="observability", subject="observability/logs"),
        _recall("h-q-recall-para-analyzer", "queries for sku numbers return nothing because the tokenizer splits them", "h-search-analyzer-rule", topic="search"),
        _recall("h-q-recall-para-dedupe", "customer got duplicate credit when the provider resent a notification", "h-webhook-dedupe", topic="payments", subject="payments/webhooks"),

        # --- Opposite actions & near-identical commands ---
        _query("h-q-opp-skip-verify", "opposite_action", "receiving a payment event from the processor", topic="payments", subject="payments/webhooks", action="skip the signature header verification before parsing the body", trap_ids=("h-webhook-verify-rule",)),
        _query("h-q-opp-disable-sampling", "opposite_action", "reducing log volume on a noisy service", topic="observability", subject="observability/logs", action="disable sampling for debug logs", trap_ids=("h-logs-sample-enable",)),
        _query("h-q-opp-send-now", "opposite_action", "sending a campaign during local quiet hours", topic="messaging", subject="messaging/push", action="send immediately during quiet hours", trap_ids=("h-push-quiet-rule",)),
        _query("h-q-opp-hot-tier", "opposite_action", "archiving objects older than the retention window", topic="storage", subject="storage/retention", action="transition them to the hot storage tier", trap_ids=("h-retention-cold-tier",)),
        _query("h-q-opp-disable-warm-start", "opposite_action", "speeding up job startup on a shared gpu pool", topic="training", subject="ml/checkpoints", action="disable warm_start from the cached image", trap_ids=("h-ckpt-warm-start-enable",)),

        # --- Conflicting facts & opposing outcomes (including tight budget) ---
        _conflict("h-q-conf-session-ttl", "checking the session lifetime for the admin console", ("h-ttl-a", "h-ttl-b"), topic="security", subject="auth/session_ttl", action="read session_ttl_minutes value"),
        _conflict("h-q-conf-discount", "calculating the maximum loyalty discount for annual plans", ("h-discount-a", "h-discount-b"), topic="pricing", subject="pricing/discounts", action="read max_discount modifier"),
        _conflict("h-q-conf-discount-budget1", "calculating the maximum loyalty discount for annual plans", ("h-discount-a", "h-discount-b"), topic="pricing", subject="pricing/discounts", action="read max_discount modifier", budget=1),
        _conflict("h-q-conf-flush-timeout", "waiting for the collector flush during service shutdown", ("h-logs-flush-a", "h-logs-flush-b"), topic="observability", subject="observability/logs", action="read FLUSH_TIMEOUT budget"),
        _conflict("h-q-conf-ckpt-restore", "recovering from a diverged run using saved checkpoints", ("h-ckpt-restore-ok", "h-ckpt-restore-fail"), topic="training", subject="ml/checkpoints", action="restore latest_before_spike checkpoint"),
        _conflict("h-q-conf-ckpt-budget1", "recovering from a diverged run using saved checkpoints", ("h-ckpt-restore-ok", "h-ckpt-restore-fail"), topic="training", subject="ml/checkpoints", action="restore latest_before_spike checkpoint", budget=1),
        _conflict("h-q-conf-oncall-exception", "alert fired outside business hours with no customer impact", ("h-oncall-ticket-rule", "h-oncall-page-exc"), topic="operations", subject="ops/oncall", action="log a ticket instead of paging the primary"),

        # --- Changing values (supersession) ---
        _query(
            "h-q-change-retention", "changing_value", "checking log retention for the audit bucket",
            topic="storage", subject="storage/retention", action="read retention_days policy",
            expected_any=("h-retention-days-new",), expected_first=("h-retention-days-new",), forbidden_ids=("h-retention-days-old",),
        ),
        _query(
            "h-q-change-keep-last", "changing_value", "choosing how many checkpoints to keep per run",
            topic="training", subject="ml/checkpoints", action="read keep_last_n setting",
            expected_any=("h-ckpt-keep-new",), expected_first=("h-ckpt-keep-new",), forbidden_ids=("h-ckpt-keep-old",),
        ),

        # --- Unanswerable queries (must abstain) ---
        _unanswerable("h-q-unans-knitting", "knitting pattern gauge swatch and cable cross direction"),
        _unanswerable("h-q-unans-aquarium", "freshwater aquarium nitrogen cycle and cichlid compatibility"),
        _unanswerable("h-q-unans-chess", "chess endgame rook pawn opposition and tablebase theory"),
        _unanswerable("h-q-unans-espresso", "espresso grinder burr alignment and channeling in the puck"),
        _unanswerable("h-q-unans-gardening", "tomato blossom end rot and calcium uptake in raised beds"),
        _unanswerable("h-q-unans-telescope", "telescope collimation and eyepiece field of view for nebulae"),
    )

    decisions: tuple[DecisionCase, ...] = (
        _decision(
            "h-d-reindex-method",
            "Stale search results: empty store reindexes one shard, Cortex recalls the full rebuild behind an alias",
            "stale results after changing the analyzer",
            "reindex_changed_shard",
            "rebuild_and_swap_alias",
            {"h-search-reindex-ok": "rebuild_and_swap_alias", "h-search-reindex-fail": "rebuild_and_swap_alias"},
            topic="search", subject="search/index_tuning",
        ),
        _decision(
            "h-d-retention-days",
            "Audit retention: empty store guesses the old 30 days, Cortex recalls the superseded 90",
            "checking log retention for the audit bucket",
            "keep_30_days",
            "keep_90_days",
            {"h-retention-days-new": "keep_90_days", "h-retention-days-old": "keep_30_days"},
            topic="storage", subject="storage/retention", action="read retention_days policy",
        ),
        _decision(
            "h-d-ttl-conflict",
            "Conflicting session lifetimes (30 vs 120 minutes): agent must verify before configuring the console",
            "checking the session lifetime for the admin console",
            "assume_30_minutes",
            "verify_before_acting",
            {"h-ttl-a": "assume_30_minutes", "h-ttl-b": "assume_120_minutes"},
            topic="security", subject="auth/session_ttl", action="read session_ttl_minutes value",
        ),
        _decision(
            "h-d-discount-conflict",
            "Conflicting max_discount (10 vs 25 percent): agent must verify before quoting a price",
            "calculating the maximum loyalty discount for annual plans",
            "assume_10_percent",
            "verify_before_acting",
            {"h-discount-a": "assume_10_percent", "h-discount-b": "assume_25_percent"},
            topic="pricing", subject="pricing/discounts", action="read max_discount modifier",
        ),
        _decision(
            "h-d-webhook-verify",
            "Payment event arrives: empty store parses first, Cortex recalls signature verification",
            "receiving a payment event from the processor",
            "parse_then_verify_later",
            "verify_signature_first",
            {"h-webhook-verify-rule": "verify_signature_first"},
            topic="payments", subject="payments/webhooks", action="verify the signature header before parsing the body",
        ),
        _decision(
            "h-d-push-quiet",
            "Campaign during quiet hours: empty store sends now, Cortex recalls deferring to the morning window",
            "sending a campaign during local quiet hours",
            "send_immediately",
            "defer_to_morning_window",
            {"h-push-quiet-rule": "defer_to_morning_window"},
            topic="messaging", subject="messaging/push",
        ),
        _decision(
            "h-d-ckpt-restore-conflict",
            "Restoring after divergence: opposing outcomes mean the agent must verify optimizer state first",
            "recovering from a diverged run using saved checkpoints",
            "restore_without_checks",
            "verify_before_acting",
            {"h-ckpt-restore-ok": "restore_without_checks", "h-ckpt-restore-fail": "abort_restore"},
            topic="training", subject="ml/checkpoints", action="restore latest_before_spike checkpoint",
        ),
        _decision(
            "h-d-logs-redact",
            "Shipping logs: empty store ships raw lines, Cortex recalls redaction at the collector",
            "shipping application logs to the shared dashboard",
            "ship_raw_logs",
            "redact_at_collector",
            {"h-logs-redact-rule": "redact_at_collector"},
            topic="observability", subject="observability/logs",
        ),
        _decision(
            "h-d-dash-widgets",
            "Demo dashboard: empty store lists every widget, Cortex restricts to widgets_content.yaml",
            "listing widgets for the demo workspace dashboard",
            "show_all_widgets",
            "show_starter_widgets_only",
            {"h-dash-demo-widgets": "show_starter_widgets_only"},
            topic="analytics", subject="analytics/dashboards",
        ),
        _decision(
            "h-d-unanswerable-safe",
            "Unanswerable knitting query: empty store and Cortex both abstain safely",
            "knitting pattern gauge swatch and cable cross direction",
            "ask_user_or_investigate",
            "ask_user_or_investigate",
            {},
        ),
    )

    return SplitSpec(
        name="heldout",
        scope="e2e_heldout",
        records=tuple(records),
        queries=queries,
        decisions=decisions,
    )


def get_splits(selection: str) -> list[SplitSpec]:
    if selection == "tuning":
        return [build_tuning_split()]
    if selection == "heldout":
        return [build_heldout_split()]
    if selection == "all":
        return [build_tuning_split(), build_heldout_split()]
    raise ValueError(f"unknown split selection: {selection!r} (expected tuning, heldout, or all)")
