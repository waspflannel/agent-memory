"""Idiomatic quickstart for the Cortex Python framework API.

Demonstrates:
1. Opening a scoped ``Cortex`` store with a context manager (explicit close lifecycle).
2. Recording an experience through deterministic write admission (``remember``).
3. Querying via hybrid lexical/semantic retrieval (``fetch``).
4. Recording append-only outcome feedback linked to the retrieved memory's attribution.
5. Verifying clean closure and typed exception handling.
"""

from __future__ import annotations

from pathlib import Path
import sys

from cortex_memory import (
    CaptureReason,
    Cortex,
    FeedbackVerdict,
    FetchStatus,
    MemoryKind,
    Outcome,
    ProofLevel,
    SessionClosedError,
)


def clean_store_files(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    for candidate in (
        path,
        Path(f"{path}-wal"),
        Path(f"{path}-shm"),
        Path(f"{path}-journal"),
    ):
        if candidate.exists():
            candidate.unlink()
    for pattern in (
        f"{path.stem}.*.atoms*",
        f"{path.name}.*.atoms*",
        f"{path.stem}.*.sem*",
        f"{path.name}.*.sem*",
        f"{path.stem}.*.lock",
        f"{path.name}.*.lock",
    ):
        for sidecar in path.parent.glob(pattern):
            sidecar.unlink()


def main(path: Path) -> None:
    clean_store_files(path)

    with Cortex(path, default_scope="quickstart") as store:
        with store.session("builder") as session:
            # 1. Remember a successful procedure via write admission.
            decision = session.remember(
                "openssl-headers-fix",
                "cortex cargo build fails with missing openssl headers; install libssl-dev so cargo compile succeeds",
                episode_id="ep-build-001",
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
            assert decision.saved, decision
            print(
                f"Remembered: id={decision.event_id} pos={decision.position} "
                f"disposition={decision.disposition} reason={decision.reason}"
            )

            # Routine telemetry in the same API is skipped deterministically.
            skipped = session.remember(
                "heartbeat-1",
                "build worker idle at 12% cpu",
                episode_id="ep-build-001",
                capture_reason=CaptureReason.ROUTINE_TELEMETRY,
            )
            assert skipped.skipped, skipped
            print(f"Admission gate skipped telemetry: disposition={skipped.disposition}")

            # 2. Fetch relevant memory for a new task.
            response = session.fetch(
                "missing openssl headers",
                topic="build",
                subject="cortex",
                action="install libssl-dev",
            )
            assert response.status == FetchStatus.MATCHED, response
            assert response.hits and response.hits[0].event_id == "openssl-headers-fix", response
            top = response.hits[0]
            print(
                f"Fetched: status={response.status} top={top.event_id} "
                f"tier={top.tier} match_kind={top.match_kind} sim={top.similarity_pct}%"
            )

            # 3. Record the observed outcome and link feedback with retrieval attribution.
            outcome_pos = session.write(
                "openssl-headers-outcome-1",
                "after missing openssl headers on cortex runner, install libssl-dev made cargo compile succeeds",
                topic="build",
                subject="cortex",
                situation="missing openssl headers",
                action="install libssl-dev",
                result="cargo compile succeeded",
                kind=MemoryKind.OBSERVATION,
                outcome=Outcome.WORKED,
                proof=ProofLevel.DIRECT_OBSERVATION,
            )
            feedback = session.record_feedback(
                decision_id="dec-build-001",
                memory_event_id=top.event_id,
                outcome_event_id="openssl-headers-outcome-1",
                verdict=FeedbackVerdict.HELPED,
                note="Resolved the OpenSSL header error on the first retry.",
                attribution=response.attribution_for(top.event_id),
            )
            summary = session.feedback_summary(top.event_id)
            assert summary.helped == 1, summary
            print(
                f"Feedback recorded (outcome pos={outcome_pos}): verdict={feedback.verdict} "
                f"summary=(helped={summary.helped}, hurt={summary.hurt}, total={summary.total})"
            )

        # Exiting the `with` block closes the session explicitly.
        assert session.closed
        try:
            session.get("openssl-headers-fix")
            raise AssertionError("Expected SessionClosedError after session.close()")
        except SessionClosedError as err:
            print(f"Verified closed session guard: {err}")

    assert store.closed
    print("Quickstart completed cleanly.")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("local-data/quickstart.sqlite"))
