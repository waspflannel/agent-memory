"""Run twice against the same file to see coexistence, correction, and idempotent handoff."""

from pathlib import Path
import sys

from cortex_memory import Session


def main(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    topic = "workshop"
    subject = "workshop/press-b/input-units"
    trial_1_text = "workshop press-b input units measured at 2 on cold start"
    trial_2_text = "workshop press-b input units measured at 3 on warm run"
    trial_3_text = "workshop press-b input units calibrated to 3 after warm-up check"

    scout = Session(path, scope="workshop", identity="scout")
    observer = Session(path, scope="workshop", identity="observer")
    reviewer = Session(path, scope="workshop", identity="reviewer")

    if not scout.recall(subject):
        pos_1 = scout.write(
            "trial-1",
            trial_1_text,
            topic=topic,
            subject=subject,
            kind="observation",
            outcome="partial",
            proof="direct_observation",
            payload=b"2",
        )
        pos_2 = observer.write(
            "trial-2",
            trial_2_text,
            topic=topic,
            subject=subject,
            kind="observation",
            outcome="worked",
            proof="direct_observation",
            payload=b"3",
        )
        coexisting = scout.recall(subject)
        assert [e.event_id for e in coexisting] == ["trial-1", "trial-2"], coexisting
        print(
            f"Coexisting observations before correction (positions {pos_1}, {pos_2}):",
            [(e.event_id, bytes(e.payload)) for e in coexisting],
        )

        pos_3 = reviewer.write(
            "trial-3",
            trial_3_text,
            topic=topic,
            subject=subject,
            kind="fact",
            outcome="worked",
            proof="verified",
            supersedes=["trial-1", "trial-2"],
            payload=b"3",
        )
        print(f"Recorded explicit correction trial-3 at position {pos_3}.")
    else:
        first_existing = scout.get("trial-1")
        assert first_existing is not None
        retry_pos = scout.write(
            "trial-1",
            trial_1_text,
            topic=topic,
            subject=subject,
            kind="observation",
            outcome="partial",
            proof="direct_observation",
            payload=b"2",
        )
        assert retry_pos == first_existing.position, (retry_pos, first_existing.position)
        print(
            f"Reopened the workshop. Idempotent retry of trial-1 returned position {retry_pos}; "
            "no new reports added."
        )

    first = scout.get("trial-1")
    second = scout.get("trial-2")
    assert first is not None and second is not None

    at_first = scout.recall(subject, as_of=first.position)
    at_second = scout.recall(subject, as_of=second.position)
    current = scout.recall(subject)
    history = scout.history(subject)

    assert [e.event_id for e in at_first] == ["trial-1"], at_first
    assert [e.event_id for e in at_second] == ["trial-1", "trial-2"], at_second
    assert [e.event_id for e in current] == ["trial-3"], current
    assert len(history) == 3, history

    print("Active at trial-1:", [(e.event_id, bytes(e.payload)) for e in at_first])
    print("Active at trial-2 (coexisting):", [(e.event_id, bytes(e.payload)) for e in at_second])
    print("Current active recall:", [(e.event_id, bytes(e.payload)) for e in current])
    print("Full history:")
    for event in history:
        print(
            f"  pos={event.position} author={event.author} id={event.event_id} "
            f"supersedes={list(event.supersedes)} payload={bytes(event.payload)!r} text={event.text!r}"
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("local-data/handoff-v2.sqlite"))
