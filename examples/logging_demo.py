"""Structured logging, store inspection, and debugging summary demo for Cortex.

Demonstrates:
1. Opening a ``Cortex`` store with an opt-in ``MemoryLogger``.
2. Logging ``remember`` decisions (saved, skipped, suppressed, saved_unverified).
3. Logging ``fetch`` calls across hit, miss, opposite-action warning, and conflict paths.
4. Logging ``record_feedback`` (helped + hurt) and automatic synonym learning.
5. Capturing a live read-only store snapshot via ``logger.log_snapshot(...)`` and ``dump_memories(...)``.
6. Summarizing the JSONL log with ``summarize_log(...).format_report()``.
"""

from __future__ import annotations

from pathlib import Path
import sys

from cortex_memory import (
    CaptureReason,
    Cortex,
    FeedbackVerdict,
    FetchStatus,
    LogConfig,
    MemoryKind,
    MemoryLogger,
    Outcome,
    ProofLevel,
    summarize_log,
)


def clean_demo_files(db_path: Path, log_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    for candidate in (
        db_path,
        Path(f"{db_path}-wal"),
        Path(f"{db_path}-shm"),
        Path(f"{db_path}-journal"),
        log_path,
    ):
        if candidate.exists():
            candidate.unlink()
    for pattern in (
        f"{db_path.stem}.*.atoms*",
        f"{db_path.name}.*.atoms*",
        f"{db_path.stem}.*.sem*",
        f"{db_path.name}.*.sem*",
        f"{db_path.stem}.*.lock",
        f"{db_path.name}.*.lock",
    ):
        for sidecar in db_path.parent.glob(pattern):
            sidecar.unlink()


def main(db_path: Path, log_path: Path) -> None:
    clean_demo_files(db_path, log_path)
    streamed_ops: list[str] = []

    config = LogConfig(
        path=log_path,
        sink=lambda ev: streamed_ops.append(str(ev.get("op"))),
        include_hit_details=False,
    )

    with MemoryLogger(config) as logger:
        with Cortex(db_path, default_scope="logging-demo", logger=logger) as store:
            with store.session("runner-a") as session:
                # 1. Remember decisions: saved, skipped, suppressed, saved_unverified.
                saved = session.remember(
                    "openssl-fix-v2",
                    "cortex build fails with missing openssl headers on v2; install libssl-dev so cargo compile succeeds",
                    episode_id="ep-1",
                    capture_reason=CaptureReason.SUCCESSFUL_PROCEDURE,
                    topic="build",
                    subject="cortex",
                    situation="missing openssl headers",
                    action="install libssl-dev",
                    result="cargo compile succeeds",
                    kind=MemoryKind.EXPERIENCE,
                    outcome=Outcome.WORKED,
                    proof=ProofLevel.DIRECT_OBSERVATION,
                )
                assert saved.saved, saved

                skipped = session.remember(
                    "telemetry-1",
                    "worker cpu 14% memory 1.2GB",
                    episode_id="ep-1",
                    capture_reason=CaptureReason.ROUTINE_TELEMETRY,
                )
                assert skipped.skipped, skipped

                suppressed = session.remember(
                    "openssl-fix-repeat",
                    "cortex build fails with missing openssl headers on v2; install libssl-dev so cargo compile succeeds",
                    episode_id="ep-1",
                    capture_reason=CaptureReason.REPEATED_OBSERVATION,
                    topic="build",
                    subject="cortex",
                    situation="missing openssl headers",
                    action="install libssl-dev",
                    result="cargo compile succeeds",
                )
                assert suppressed.suppressed, suppressed

                speculative = session.remember(
                    "spec-cache-hint",
                    "cortex slow cold link: clearing cargo target dir might speed up build",
                    episode_id="ep-1",
                    capture_reason=CaptureReason.SPECULATIVE_NOTE,
                    topic="build",
                    subject="cortex",
                    situation="slow cold link",
                    action="clear cargo target dir",
                )
                assert speculative.disposition == "saved_unverified", speculative

                # Store a rule with a clear operation for opposite-action detection.
                session.remember(
                    "valve-open-rule",
                    "boiler overpressure alarm on furnace-a; open relief valve so pressure drops safely",
                    episode_id="ep-2",
                    capture_reason=CaptureReason.SUCCESSFUL_PROCEDURE,
                    topic="safety",
                    subject="furnace-a",
                    situation="boiler overpressure alarm",
                    action="open relief valve",
                    result="pressure drops safely",
                    kind=MemoryKind.EXPERIENCE,
                    outcome=Outcome.WORKED,
                    proof=ProofLevel.DIRECT_OBSERVATION,
                )

                # 2. Fetch: clean match.
                hit_resp = session.fetch(
                    "missing openssl headers",
                    topic="build",
                    subject="cortex",
                    action="install libssl-dev",
                )
                assert hit_resp.status == FetchStatus.MATCHED, hit_resp

                # 3. Fetch: miss (no_match).
                miss_resp = session.fetch(
                    "quantum toaster banana xylophone",
                    topic="kitchen",
                    subject="toaster",
                )
                assert miss_resp.status == FetchStatus.NO_MATCH, miss_resp

                # 4. Fetch: opposite-action warning ("close" vs stored "open").
                opp_resp = session.fetch(
                    "boiler overpressure alarm",
                    topic="safety",
                    subject="furnace-a",
                    action="close relief valve",
                )
                assert any(h.warning == "opposite_action" for h in opp_resp.hits), opp_resp

                # 5. Fetch: conflict (add a contradicting exception for the same situation/action).
                session.remember(
                    "openssl-exc-v3",
                    "cortex build fails with missing openssl headers on v3; install libssl-dev fails with linker mismatch",
                    episode_id="ep-3",
                    capture_reason=CaptureReason.EXCEPTION,
                    topic="build",
                    subject="cortex",
                    situation="missing openssl headers",
                    action="install libssl-dev",
                    result="fails linker mismatch",
                    kind=MemoryKind.EXCEPTION,
                    outcome=Outcome.FAILED,
                    proof=ProofLevel.DIRECT_OBSERVATION,
                )
                conflict_resp = session.fetch(
                    "missing openssl headers",
                    topic="build",
                    subject="cortex",
                    action="install libssl-dev",
                )
                assert conflict_resp.status == FetchStatus.CONFLICTED, conflict_resp

                # 6. Record feedback: one helped (with attribution) and one hurt.
                session.write(
                    "openssl-outcome-ok",
                    "cortex missing openssl headers resolved after install libssl-dev so cargo compile succeeds",
                    topic="build",
                    subject="cortex",
                    situation="missing openssl headers",
                    action="install libssl-dev",
                    result="cargo compile succeeds",
                    kind=MemoryKind.OBSERVATION,
                    outcome=Outcome.WORKED,
                    proof=ProofLevel.DIRECT_OBSERVATION,
                )
                session.record_feedback(
                    decision_id="dec-1",
                    memory_event_id="openssl-fix-v2",
                    outcome_event_id="openssl-outcome-ok",
                    verdict=FeedbackVerdict.HELPED,
                    note="Worked on first attempt.",
                    attribution=hit_resp.attribution_for("openssl-fix-v2"),
                )

                session.write(
                    "spec-outcome-fail",
                    "cortex slow cold link: clear cargo target dir made rebuild took longer without fixing link time",
                    topic="build",
                    subject="cortex",
                    situation="slow cold link",
                    action="clear cargo target dir",
                    result="rebuild took longer",
                    kind=MemoryKind.OBSERVATION,
                    outcome=Outcome.FAILED,
                    proof=ProofLevel.DIRECT_OBSERVATION,
                )
                session.record_feedback(
                    decision_id="dec-2",
                    memory_event_id="spec-cache-hint",
                    outcome_event_id="spec-outcome-fail",
                    verdict=FeedbackVerdict.HURT,
                    note="Speculative note wasted rebuild time.",
                )

                # 7. Inspect live store strictly read-only and log a snapshot.
                snapshot = logger.log_snapshot(session, include_memories=True, memory_limit=10)
                dumped = session.dump_memories(limit=5, topic="build")
                assert dumped and all(m.topic == "build" for m in dumped)

    print(snapshot.format_report())
    print("")
    summary = summarize_log(log_path)
    print(summary.format_report())
    print("")
    print(
        f"Streamed {len(streamed_ops)} callback events; "
        f"logger_errors={logger.error_count}; dumped_build_memories={len(dumped)}"
    )


if __name__ == "__main__":
    base = Path("local-data")
    db = Path(sys.argv[1]) if len(sys.argv) > 1 else base / "logging-demo.sqlite"
    log = Path(sys.argv[2]) if len(sys.argv) > 2 else base / "logging-demo.jsonl"
    main(db, log)
