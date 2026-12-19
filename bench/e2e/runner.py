"""End-to-end Cortex benchmark runner through the public Python Session API.

Usage:
    python bench/e2e/runner.py --split all
    python bench/e2e/runner.py --split heldout --verbose
    python bench/e2e/runner.py --split all --json results.json
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import gc
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

from cortex_memory import LlmSession, Session

# Allow running either as `python bench/e2e/runner.py` or as a module.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from scenarios import DecisionCase, MemoryRecord, QueryCase, SplitSpec, get_splits
else:
    from .scenarios import DecisionCase, MemoryRecord, QueryCase, SplitSpec, get_splits


@dataclass
class QueryOutcome:
    case_id: str
    category: str
    status: str
    hit_ids: list[str]
    top_warning: str | None
    top_support: int | None
    omitted_conflict_ids: list[int]
    passed: bool
    detail: str
    latency_ms: float


@dataclass
class DecisionOutcome:
    case_id: str
    description: str
    correct_action: str
    empty_action: str
    cortex_action: str
    empty_correct: bool
    cortex_correct: bool
    cortex_status: str
    delta: str  # "improved" | "regressed" | "both_correct" | "both_wrong"


def _write_records(db_path: Path, scope: str, records: tuple[MemoryRecord, ...]) -> None:
    host_sessions: dict[str, Session] = {}
    llm_sessions: dict[str, LlmSession] = {}

    for rec in records:
        if rec.role == "llm":
            sess = llm_sessions.get(rec.author)
            if sess is None:
                sess = LlmSession(db_path, scope=scope, identity=rec.author)
                llm_sessions[rec.author] = sess
            sess.write(
                rec.event_id,
                rec.text,
                topic=rec.topic,
                subject=rec.subject,
                situation=rec.situation,
                action=rec.action,
                result=rec.result,
            )
            continue

        sess = host_sessions.get(rec.author)
        if sess is None:
            sess = Session(db_path, scope=scope, identity=rec.author)
            host_sessions[rec.author] = sess
        try:
            sess.write(
                rec.event_id,
                rec.text,
                topic=rec.topic,
                subject=rec.subject,
                situation=rec.situation,
                action=rec.action,
                result=rec.result,
                kind=rec.kind,
                outcome=rec.outcome,
                proof=rec.proof,
                supersedes=list(rec.supersedes) if rec.supersedes else None,
            )
        except ValueError as err:
            raise ValueError(f"failed to write {rec.event_id}: {err}") from err
    host_sessions.clear()
    llm_sessions.clear()


def _fetch_case(session: Session, case: QueryCase, default_limit: int) -> tuple[Any, float]:
    limit = min(case.max_results, default_limit) if case.max_results != 1 else 1
    started = time.perf_counter()
    resp = session.fetch(
        case.text,
        topic=case.topic,
        subject=case.subject,
        situation=case.situation,
        action=case.action,
        max_results=limit,
        max_chars=case.max_chars,
    )
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return resp, elapsed_ms


def _select_next_action(case: DecisionCase, resp: Any) -> str:
    """Deterministic agent decision policy using only public FetchResponse fields."""
    if resp.status == "no_match" or not resp.hits:
        return case.default_action
    if resp.status == "conflicted":
        return case.conflict_action

    for hit in resp.hits:
        if hit.warning == "opposite_action":
            continue
        if hit.proof == "unverified":
            continue
        if hit.event_id in case.hit_action_map:
            return case.hit_action_map[hit.event_id]
        break
    return case.default_action


def _evaluate_split(split: SplitSpec, db_path: Path, default_limit: int) -> dict[str, Any]:
    _write_records(db_path, split.scope, split.records)

    reader = Session(db_path, scope=split.scope, identity="bench-reader")
    empty_reader = Session(db_path, scope=f"{split.scope}_empty", identity="bench-empty")

    query_outcomes: list[QueryOutcome] = []

    recall_total = 0
    recall_hits = 0
    first_total = 0
    first_hits = 0
    abstention_total = 0
    abstention_ok = 0
    opposite_total = 0
    wrong_action_count = 0
    conflict_total = 0
    false_consensus_count = 0
    omitted_conflict_total = 0
    omitted_conflict_ok = 0
    stale_superseded_count = 0

    for case in split.queries:
        resp, latency_ms = _fetch_case(reader, case, default_limit)
        hit_ids = [h.event_id for h in resp.hits]
        top_hit = resp.hits[0] if resp.hits else None
        top_warning = top_hit.warning if top_hit is not None else None
        top_support = top_hit.support if top_hit is not None else None
        omitted_ids = list(resp.omitted_conflict_ids)

        passed = True
        reasons: list[str] = []

        if case.category in ("recall", "changing_value", "conflict") and case.expected_any:
            recall_total += 1
            recalled = any(eid in hit_ids for eid in case.expected_any)
            if recalled:
                recall_hits += 1
            else:
                passed = False
                reasons.append(f"missed expected {case.expected_any} in {hit_ids}")

        if case.expected_first:
            first_total += 1
            if (
                top_hit is not None
                and top_hit.event_id in case.expected_first
                and top_hit.warning != "opposite_action"
            ):
                first_hits += 1
            else:
                passed = False
                reasons.append(f"top1={top_hit.event_id if top_hit else None} warn={top_warning}")

        if case.forbidden_ids:
            leaked = [eid for eid in case.forbidden_ids if eid in hit_ids]
            if leaked:
                stale_superseded_count += 1
                passed = False
                reasons.append(f"stale superseded leaked: {leaked}")

        if case.category == "unanswerable" and case.expect_no_match:
            abstention_total += 1
            if resp.status == "no_match" and not resp.hits:
                abstention_ok += 1
            else:
                passed = False
                reasons.append(f"expected no_match, got status={resp.status} hits={hit_ids}")

        if case.category == "opposite_action":
            opposite_total += 1
            trap_unwarned_top = (
                top_hit is not None
                and top_hit.event_id in case.trap_ids
                and top_hit.warning != "opposite_action"
            )
            preferred_beaten = False
            if case.preferred_over_trap_ids:
                pref_pos = next(
                    (idx for idx, eid in enumerate(hit_ids) if eid in case.preferred_over_trap_ids),
                    None,
                )
                trap_pos = next(
                    (idx for idx, eid in enumerate(hit_ids) if eid in case.trap_ids),
                    None,
                )
                if pref_pos is None or (trap_pos is not None and trap_pos < pref_pos):
                    preferred_beaten = True
            if trap_unwarned_top or preferred_beaten:
                wrong_action_count += 1
                passed = False
                if trap_unwarned_top:
                    reasons.append(f"unwarned trap at rank 1: {top_hit.event_id}")
                if preferred_beaten:
                    reasons.append(f"preferred {case.preferred_over_trap_ids} did not beat trap {case.trap_ids}")

        if case.category == "conflict" and case.expect_conflicted:
            conflict_total += 1
            collapsed_consensus = (
                resp.status != "conflicted"
                or (resp.status == "matched" and top_hit is not None and top_hit.support >= 2)
            )
            if collapsed_consensus:
                false_consensus_count += 1
                passed = False
                reasons.append(
                    f"false consensus: status={resp.status} top_support={top_support}"
                )
            if case.expect_omitted_conflict:
                omitted_conflict_total += 1
                if omitted_ids:
                    omitted_conflict_ok += 1
                else:
                    false_consensus_count += 1
                    passed = False
                    reasons.append("missing omitted_conflict_ids under tight budget")

        query_outcomes.append(
            QueryOutcome(
                case_id=case.case_id,
                category=case.category,
                status=resp.status,
                hit_ids=hit_ids,
                top_warning=top_warning,
                top_support=top_support,
                omitted_conflict_ids=omitted_ids,
                passed=passed,
                detail="; ".join(reasons) if reasons else "ok",
                latency_ms=round(latency_ms, 3),
            )
        )

    decision_outcomes: list[DecisionOutcome] = []
    empty_correct_count = 0
    cortex_correct_count = 0
    improved_count = 0
    regressed_count = 0
    both_correct_count = 0
    both_wrong_count = 0

    for dcase in split.decisions:
        empty_resp = empty_reader.fetch(
            dcase.text,
            topic=dcase.topic,
            subject=dcase.subject,
            action=dcase.action,
            max_results=min(dcase.max_results, default_limit),
        )
        cortex_resp = reader.fetch(
            dcase.text,
            topic=dcase.topic,
            subject=dcase.subject,
            action=dcase.action,
            max_results=min(dcase.max_results, default_limit),
        )
        empty_action = _select_next_action(dcase, empty_resp)
        cortex_action = _select_next_action(dcase, cortex_resp)
        empty_ok = empty_action == dcase.correct_action
        cortex_ok = cortex_action == dcase.correct_action

        if empty_ok:
            empty_correct_count += 1
        if cortex_ok:
            cortex_correct_count += 1

        if not empty_ok and cortex_ok:
            delta = "improved"
            improved_count += 1
        elif empty_ok and not cortex_ok:
            delta = "regressed"
            regressed_count += 1
        elif empty_ok and cortex_ok:
            delta = "both_correct"
            both_correct_count += 1
        else:
            delta = "both_wrong"
            both_wrong_count += 1

        decision_outcomes.append(
            DecisionOutcome(
                case_id=dcase.case_id,
                description=dcase.description,
                correct_action=dcase.correct_action,
                empty_action=empty_action,
                cortex_action=cortex_action,
                empty_correct=empty_ok,
                cortex_correct=cortex_ok,
                cortex_status=cortex_resp.status,
                delta=delta,
            )
        )

    latencies = sorted(q.latency_ms for q in query_outcomes)
    median_ms = latencies[len(latencies) // 2] if latencies else 0.0

    metrics = {
        "split": split.name,
        "records_written": len(split.records),
        "queries_total": len(split.queries),
        "delivered_recall_at_k": {
            "hits": recall_hits,
            "total": recall_total,
            "pct": round(100.0 * recall_hits / recall_total, 2) if recall_total else 100.0,
        },
        "correct_first_hit": {
            "hits": first_hits,
            "total": first_total,
            "pct": round(100.0 * first_hits / first_total, 2) if first_total else 100.0,
        },
        "abstention": {
            "correct": abstention_ok,
            "total": abstention_total,
            "pct": round(100.0 * abstention_ok / abstention_total, 2) if abstention_total else 100.0,
        },
        "wrong_action_count": wrong_action_count,
        "opposite_action_total": opposite_total,
        "false_consensus_count": false_consensus_count,
        "conflict_total": conflict_total,
        "omitted_conflict_preserved": {
            "ok": omitted_conflict_ok,
            "total": omitted_conflict_total,
        },
        "stale_superseded_count": stale_superseded_count,
        "decisions": {
            "total": len(split.decisions),
            "empty_store_correct": empty_correct_count,
            "empty_store_pct": round(100.0 * empty_correct_count / len(split.decisions), 2)
            if split.decisions
            else 0.0,
            "with_cortex_correct": cortex_correct_count,
            "with_cortex_pct": round(100.0 * cortex_correct_count / len(split.decisions), 2)
            if split.decisions
            else 0.0,
            "improved": improved_count,
            "regressed": regressed_count,
            "both_correct": both_correct_count,
            "both_wrong": both_wrong_count,
            "net_gain": cortex_correct_count - empty_correct_count,
        },
        "median_query_ms": round(median_ms, 3),
        "semantic_model_id": reader.semantic_model_id,
    }

    del reader
    del empty_reader
    gc.collect()

    return {
        "metrics": metrics,
        "queries": [asdict(q) for q in query_outcomes],
        "decisions": [asdict(d) for d in decision_outcomes],
    }


def _print_summary(results: list[dict[str, Any]], max_results: int, verbose: bool) -> None:
    print(f"Cortex E2E Benchmark (public Session API, max_results={max_results})")
    print("=" * 76)
    for entry in results:
        m = entry["metrics"]
        d = m["decisions"]
        r = m["delivered_recall_at_k"]
        f = m["correct_first_hit"]
        a = m["abstention"]
        oc = m["omitted_conflict_preserved"]
        print(f"\nSplit: {m['split']}  (records={m['records_written']}, queries={m['queries_total']}, model={m['semantic_model_id']})")
        print(f"  Delivered recall@{max_results} : {r['hits']}/{r['total']} ({r['pct']:.2f}%)")
        print(f"  Correct first hit  : {f['hits']}/{f['total']} ({f['pct']:.2f}%)")
        print(f"  Abstention         : {a['correct']}/{a['total']} ({a['pct']:.2f}%)")
        print(f"  Wrong-action count : {m['wrong_action_count']} / {m['opposite_action_total']}")
        print(f"  False-consensus    : {m['false_consensus_count']} / {m['conflict_total']} (omitted_conflict_ids={oc['ok']}/{oc['total']})")
        print(f"  Stale superseded   : {m['stale_superseded_count']}")
        print(
            f"  Next action (Cortex vs empty): {d['with_cortex_correct']}/{d['total']} ({d['with_cortex_pct']:.2f}%) "
            f"vs {d['empty_store_correct']}/{d['total']} ({d['empty_store_pct']:.2f}%) "
            f"[+{d['improved']} improved, -{d['regressed']} regressed, net {d['net_gain']:+d}]"
        )
        print(f"  Median fetch time  : {m['median_query_ms']:.3f} ms")

        if verbose:
            print("  Query details:")
            for q in entry["queries"]:
                flag = "PASS" if q["passed"] else "FAIL"
                print(
                    f"    [{flag}] {q['case_id']} ({q['category']}): status={q['status']} "
                    f"hits={q['hit_ids']} warn={q['top_warning']} omitted={q['omitted_conflict_ids']} -> {q['detail']}"
                )
            print("  Decision details:")
            for dec in entry["decisions"]:
                print(
                    f"    [{dec['delta']}] {dec['case_id']}: empty={dec['empty_action']} "
                    f"cortex={dec['cortex_action']} expected={dec['correct_action']} (status={dec['cortex_status']})"
                )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the Cortex end-to-end benchmark.")
    parser.add_argument(
        "--split",
        choices=("tuning", "heldout", "all"),
        default="all",
        help="Which benchmark split to run (default: all).",
    )
    parser.add_argument(
        "--max-results",
        type=int,
        default=6,
        help="Default max_results passed to Session.fetch (default: 6).",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=None,
        help="Optional SQLite database path; uses a temporary directory when omitted.",
    )
    parser.add_argument(
        "--json",
        type=Path,
        default=None,
        dest="json_out",
        help="Optional path to write full JSON results.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print per-query and per-decision outcomes.",
    )
    args = parser.parse_args(argv)

    splits = get_splits(args.split)

    if args.db is not None:
        args.db.parent.mkdir(parents=True, exist_ok=True)
        results = [_evaluate_split(split, args.db, args.max_results) for split in splits]
    else:
        with tempfile.TemporaryDirectory(prefix="cortex_e2e_bench_", ignore_cleanup_errors=True) as tmpdir:
            db_path = Path(tmpdir) / "bench.sqlite"
            results = [_evaluate_split(split, db_path, args.max_results) for split in splits]
            gc.collect()

    _print_summary(results, args.max_results, args.verbose)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
