"""End-to-end Phase 1 (Gear 1) verification walkthrough for Cortex binary memory."""

from pathlib import Path
import sys
import threading

from cortex_memory import LlmSession, Session, benchmark_gear1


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
        f"{path.stem}.*.atoms",
        f"{path.name}.*.atoms",
        f"{path.stem}.*.sem",
        f"{path.name}.*.sem",
    ):
        for sidecar in path.parent.glob(pattern):
            sidecar.unlink()


def run_demo(path: Path) -> None:
    clean_store_files(path)
    scope = "demo"
    host = Session(path, scope=scope, identity="host")

    # 1. Conflict coexistence + masked recall
    print("1. Conflict coexistence + masked recall")
    host.write(
        "openssl-fix-v2",
        "cortex build fails with missing openssl headers on v2; install libssl-dev so cargo compile succeeds",
        topic="build",
        subject="cortex",
        situation="missing openssl headers",
        action="install libssl-dev",
        result="cargo compile succeeds",
        kind="experience",
        outcome="worked",
        proof="direct_observation",
    )
    host.write(
        "openssl-exc-v3",
        "cortex build fails with missing openssl headers on v3; install libssl-dev fails with linker mismatch",
        topic="build",
        subject="cortex",
        situation="missing openssl headers",
        action="install libssl-dev",
        result="fails linker mismatch",
        kind="exception",
        outcome="failed",
        proof="direct_observation",
    )
    host.write(
        "git-merge-rule",
        "build-runner git workflow requires merge commits instead of squash or rebase when landing branches",
        topic="git_workflow",
        subject="build-runner",
        situation="landing branches",
        action="merge commits",
        result="git workflow",
        kind="rule",
        outcome="worked",
        proof="verified",
    )

    coexisting_cortex = host.recall("cortex")
    assert {e.event_id for e in coexisting_cortex} == {"openssl-fix-v2", "openssl-exc-v3"}, (
        coexisting_cortex
    )

    build_hits = host.read("missing openssl", topic="build", mask_result=True, limit=8)
    build_ids = {h.event.event_id for h in build_hits}
    assert "openssl-fix-v2" in build_ids, build_hits
    assert "openssl-exc-v3" in build_ids, build_hits
    assert "git-merge-rule" not in build_ids, build_hits
    assert all(h.event.topic == "build" for h in build_hits), build_hits
    assert all(not h.widened for h in build_hits), build_hits
    for h in build_hits:
        print(
            f"  hit id={h.event.event_id} topic={h.event.topic} kind={h.kind} "
            f"outcome={h.outcome} dist={h.distance} widened={h.widened}"
        )

    # 2. Plain-text untagged write + forgiving read
    print("\n2. Plain-text untagged write + forgiving read")
    host.write("m1", "atlas stands on the north most ridge")
    atlas_hits = host.read("where is atlas?", topic="geography", limit=8)
    m1_hit = next((h for h in atlas_hits if h.event.event_id == "m1"), None)
    assert m1_hit is not None, atlas_hits
    assert m1_hit.event.text == "atlas stands on the north most ridge"
    assert m1_hit.widened is True, m1_hit
    print(
        f"  hit id={m1_hit.event.event_id} text={m1_hit.event.text!r} "
        f"dist={m1_hit.distance} widened={m1_hit.widened}"
    )

    # 3. Anti-poisoning checks
    print("\n3. Anti-poisoning checks")
    llm = LlmSession(path, scope=scope, identity="assistant")
    try:
        llm.write(
            "llm-poison-1",
            "atlas stands on the north most ridge",
            subject="press-b",
        )
        raise AssertionError("Expected ValueError for hallucinated subject='press-b'")
    except ValueError as err:
        print(f"  Rejected ungrounded LLM write: {err}")
    assert host.get("llm-poison-1") is None, "Rejected LLM write must persist 0 bytes"

    llm.write(
        "llm-note-1",
        "atlas is rumored to have a lighthouse on the north most ridge",
        subject="atlas",
    )
    mixed_hits = host.read("atlas north ridge", limit=8)
    llm_hit = next((h for h in mixed_hits if h.event.event_id == "llm-note-1"), None)
    host_hit = next((h for h in mixed_hits if h.event.event_id == "m1"), None)
    assert llm_hit is not None, mixed_hits
    assert llm_hit.proof == "unverified", llm_hit
    assert llm_hit.kind == "note", llm_hit
    assert host_hit is not None, "Host observation must remain active alongside LLM note"
    assert host_hit.proof == "direct_observation", host_hit

    verified_only = host.read("atlas north ridge", min_proof="direct_observation", limit=8)
    verified_ids = {h.event.event_id for h in verified_only}
    assert "m1" in verified_ids and "llm-note-1" not in verified_ids, verified_only
    print(
        f"  Accepted LLM note id={llm_hit.event.event_id} kind={llm_hit.kind} "
        f"proof={llm_hit.proof}; Host observation m1 remains active (proof={host_hit.proof})"
    )

    # 4. Concurrent supersession race + historical as_of
    print("\n4. Concurrent supersession race + historical as_of")
    race_subject = "calibration/press-b/rate"
    pos_trial_1 = host.write(
        "trial-1",
        "calibration press-b rate measured at 2 units",
        topic="calibration",
        subject=race_subject,
        kind="observation",
        outcome="partial",
        proof="direct_observation",
    )

    barrier = threading.Barrier(2)
    results_lock = threading.Lock()
    successes: list[tuple[str, int]] = []
    value_errors: list[tuple[str, str]] = []
    unexpected_errors: list[tuple[str, Exception]] = []

    def racer(worker_id: str, event_id: str, units: int) -> None:
        worker = Session(path, scope=scope, identity=worker_id)
        try:
            barrier.wait(timeout=10.0)
            pos = worker.write(
                event_id,
                f"calibration press-b rate corrected by {worker_id} to {units} units",
                topic="calibration",
                subject=race_subject,
                kind="fact",
                outcome="worked",
                proof="verified",
                supersedes=["trial-1"],
            )
            with results_lock:
                successes.append((event_id, pos))
        except ValueError as err:
            with results_lock:
                value_errors.append((event_id, str(err)))
        except Exception as err:  # pragma: no cover - defensive check
            with results_lock:
                unexpected_errors.append((event_id, err))

    t1 = threading.Thread(target=racer, args=("worker-a", "trial-2a", 3))
    t2 = threading.Thread(target=racer, args=("worker-b", "trial-2b", 4))
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    assert not unexpected_errors, unexpected_errors
    assert len(successes) == 1, (successes, value_errors)
    assert len(value_errors) == 1, (successes, value_errors)
    assert "supersed" in value_errors[0][1].lower(), value_errors[0]

    winner_id, winner_pos = successes[0]
    loser_id, loser_err = value_errors[0]
    at_trial_1 = host.recall(race_subject, as_of=pos_trial_1)
    current_race = host.recall(race_subject)
    assert [e.event_id for e in at_trial_1] == ["trial-1"], at_trial_1
    assert [e.event_id for e in current_race] == [winner_id], current_race
    print(
        f"  Winner={winner_id} (pos={winner_pos}); Loser={loser_id} rejected ({loser_err}); "
        f"as_of({pos_trial_1})={[e.event_id for e in at_trial_1]}, "
        f"current={[e.event_id for e in current_race]}"
    )

    # 5. Disposable index rebuild
    print("\n5. Disposable index rebuild")
    before_hits = host.read("missing openssl", topic="build", mask_result=True, limit=8)
    assert len(before_hits) >= 2, before_hits
    before_sig = [(h.event.event_id, h.distance, h.atom_hex) for h in before_hits]

    sidecar = host.sidecar_path
    if sidecar is not None:
        sidecar_file = Path(sidecar)
        if sidecar_file.exists():
            sidecar_file.unlink()
        assert not sidecar_file.exists(), sidecar_file

    rebuilt_count = host.rebuild_index()
    assert rebuilt_count > 0, rebuilt_count

    after_hits = host.read("missing openssl", topic="build", mask_result=True, limit=8)
    after_sig = [(h.event.event_id, h.distance, h.atom_hex) for h in after_hits]
    assert after_sig == before_sig, (before_sig, after_sig)
    print(
        f"  Deleted sidecar ({sidecar}), rebuilt {rebuilt_count} atoms from SQLite, "
        f"and verified {len(after_sig)} identical search hits."
    )

    # 6. Gear 1 latency check (100,000 synthetic 48-byte atoms)
    print("\n6. Gear 1 latency check (100,000 synthetic 48-byte atoms)")
    stats = benchmark_gear1(count=100_000, queries=100)
    print(
        f"  count={stats['count']} build_ms={stats['build_ms']:.2f} "
        f"fast_lane_p95_ms={stats['fast_lane_p95_ms']:.3f} (hits={stats['fast_lane_hits']}) "
        f"fuzzy_scan_p95_ms={stats['fuzzy_scan_p95_ms']:.3f} (hits={stats['fuzzy_hits']})"
    )
    assert stats["count"] == 100_000, stats
    assert stats["fast_lane_hits"] > 0, stats
    assert stats["fuzzy_hits"] > 0, stats
    assert stats["fast_lane_p95_ms"] < 5.0, stats
    assert stats["fuzzy_scan_p95_ms"] < 5.0, stats

    # 7. Hybrid fetch(): conflict pairing, origin dedup, anti-poisoning, abstention, and get() zoom
    print("\n7. Hybrid fetch(): conflict pairing, origin dedup, anti-poisoning, abstention, and get() zoom")
    res_conflict = host.fetch(
        "missing openssl headers",
        topic="build",
        subject="cortex",
        action="install libssl-dev",
    )
    assert res_conflict.status == "conflicted", res_conflict
    assert not res_conflict.widened, res_conflict
    assert [h.event_id for h in res_conflict.hits[:2]] == [
        "openssl-fix-v2",
        "openssl-exc-v3",
    ], res_conflict.hits
    assert res_conflict.hits[0].tier == "strong", res_conflict.hits[0]
    assert res_conflict.hits[0].match_kind == "lexical", res_conflict.hits[0]
    assert res_conflict.hits[1].paired_with == "openssl-fix-v2", res_conflict.hits[1]
    print(
        f"  conflict: status={res_conflict.status} hits={[(h.event_id, h.tier, h.paired_with) for h in res_conflict.hits]}"
    )

    # Origin dedup: distinct host identity increments support to 2; repeat from same host does not inflate hits or support.
    host2 = Session(path, scope=scope, identity="host-2")
    host2.write(
        "openssl-fix-v2-h2",
        "cortex build fails with missing openssl headers on v2; install libssl-dev so cargo compile succeeds (confirmed by host-2)",
        topic="build",
        subject="cortex",
        situation="missing openssl headers",
        action="install libssl-dev",
        result="cargo compile succeeds",
        kind="experience",
        outcome="worked",
        proof="direct_observation",
    )
    host.write(
        "openssl-fix-v2-dup",
        "cortex build fails with missing openssl headers on v2; install libssl-dev so cargo compile succeeds (repeat)",
        topic="build",
        subject="cortex",
        situation="missing openssl headers",
        action="install libssl-dev",
        result="cargo compile succeeds",
        kind="experience",
        outcome="worked",
        proof="direct_observation",
    )
    res_dedup = host.fetch(
        "missing openssl headers",
        topic="build",
        subject="cortex",
        action="install libssl-dev",
    )
    assert res_dedup.status == "conflicted", res_dedup
    worked_hits = [h for h in res_dedup.hits if h.outcome == "worked"]
    exc_hits = [h for h in res_dedup.hits if h.kind == "exception"]
    assert len(worked_hits) == 1, res_dedup.hits
    assert worked_hits[0].support == 2, worked_hits[0]
    assert len(exc_hits) == 1, res_dedup.hits
    assert exc_hits[0].paired_with == worked_hits[0].event_id, (worked_hits[0], exc_hits[0])
    print(
        f"  dedup: rep={worked_hits[0].event_id} support={worked_hits[0].support} "
        f"paired_exception={exc_hits[0].event_id}"
    )

    # Anti-poisoning: unverified LLM note neither outranks host verified rule nor flips status to conflicted.
    llm.write(
        "llm-git-note",
        "build-runner landing branches merge commits might fail if history is messy",
        topic="git_workflow",
        subject="build-runner",
        situation="landing branches",
        action="merge commits",
    )
    res_trust = llm.fetch(
        "landing branches",
        topic="git_workflow",
        subject="build-runner",
        action="merge commits",
    )
    assert res_trust.status == "matched", res_trust
    assert res_trust.hits[0].event_id == "git-merge-rule", res_trust.hits
    assert res_trust.hits[0].proof == "verified", res_trust.hits[0]
    print(
        f"  anti-poisoning: status={res_trust.status} top={res_trust.hits[0].event_id} "
        f"proof={res_trust.hits[0].proof}"
    )

    # Abstention on an unrelated query.
    res_none = host.fetch("quantum toaster banana xylophone")
    assert res_none.status == "no_match", res_none
    assert res_none.hits == [], res_none
    assert not res_none.widened, res_none
    assert not res_none.truncated, res_none
    print(f"  abstention: status={res_none.status} hits={len(res_none.hits)}")

    # Budget-clipped snippet + get(hit.event_id) zoom.
    res_clip = llm.fetch(
        "landing branches",
        topic="git_workflow",
        subject="build-runner",
        action="merge commits",
        snippet_chars=48,
    )
    assert res_clip.status == "matched", res_clip
    clipped_hit = res_clip.hits[0]
    assert clipped_hit.text_truncated is True, clipped_hit
    assert len(clipped_hit.snippet) == 48, clipped_hit
    zoomed = llm.get(clipped_hit.event_id)
    assert zoomed is not None, clipped_hit
    assert zoomed.text.startswith(clipped_hit.snippet), (zoomed.text, clipped_hit.snippet)
    assert len(zoomed.text) > len(clipped_hit.snippet), (zoomed.text, clipped_hit.snippet)
    print(
        f"  zoom: id={clipped_hit.event_id} snippet_len={len(clipped_hit.snippet)} "
        f"full_len={len(zoomed.text)}"
    )

    # 8. Semantic fallback: zero-overlap synonyms, wrong-action veto, abstention, and .sem backfill/version rebuild
    print(
        "\n8. Semantic fallback: zero-overlap synonyms, wrong-action veto, "
        "abstention, and .sem backfill/version rebuild"
    )
    stored_sit = "freezing winter ice storm"
    stored_act = "switch battery power voltage"
    host.write(
        "power-sag-fix",
        f"rover {stored_sit}; {stored_act} so voltage stabilized",
        topic="power",
        subject="rover",
        situation=stored_sit,
        action=stored_act,
        result="voltage stabilized",
        kind="experience",
        outcome="worked",
        proof="direct_observation",
    )
    host.write(
        "power-sag-trap",
        f"rover {stored_sit}; format filesystem partition so system failed to boot",
        topic="power",
        subject="rover",
        situation=stored_sit,
        action="format filesystem partition",
        result="system failed to boot",
        kind="experience",
        outcome="failed",
        proof="direct_observation",
    )

    syn_sit = "subzero snowy frost blizzard"
    syn_act = "toggle electrical current energy"
    assert set(syn_sit.split()).isdisjoint(set(stored_sit.split())), (syn_sit, stored_sit)
    assert set(syn_act.split()).isdisjoint(set(stored_act.split())), (syn_act, stored_act)

    resp_sem = host.fetch(
        syn_sit,
        topic="power",
        subject="rover",
        action=syn_act,
    )
    assert resp_sem.status == "matched", resp_sem
    assert resp_sem.hits, resp_sem
    assert resp_sem.hits[0].event_id == "power-sag-fix", resp_sem.hits
    assert resp_sem.hits[0].match_kind == "semantic", resp_sem.hits[0]
    assert resp_sem.hits[0].tier == "partial", resp_sem.hits[0]
    assert all(h.tier != "strong" for h in resp_sem.hits), resp_sem.hits
    assert resp_sem.hits[0].event_id != "power-sag-trap", resp_sem.hits
    trap_positions = [i for i, h in enumerate(resp_sem.hits) if h.event_id == "power-sag-trap"]
    assert not trap_positions or trap_positions[0] > 0, resp_sem.hits
    print(
        f"  synonym fallback: status={resp_sem.status} top={resp_sem.hits[0].event_id} "
        f"match_kind={resp_sem.hits[0].match_kind} tier={resp_sem.hits[0].tier} "
        f"sim={resp_sem.hits[0].similarity_pct}% trap_present={bool(trap_positions)}"
    )

    # Anti-poisoning across fallback boundary: an unverified LLM note matching the query
    # lexically must not shadow a host-trusted semantic match.
    llm.write(
        "llm-blizzard-note",
        f"rover {syn_sit} might clear if you {syn_act}",
        topic="power",
        subject="rover",
        situation=syn_sit,
        action=syn_act,
    )
    resp_sem_trust = llm.fetch(
        syn_sit,
        topic="power",
        subject="rover",
        action=syn_act,
    )
    assert resp_sem_trust.status == "matched", resp_sem_trust
    assert resp_sem_trust.hits[0].event_id == "power-sag-fix", resp_sem_trust.hits
    assert resp_sem_trust.hits[0].match_kind == "semantic", resp_sem_trust.hits[0]
    assert resp_sem_trust.hits[0].proof == "direct_observation", resp_sem_trust.hits[0]
    print(
        f"  cross-mode anti-poisoning: top={resp_sem_trust.hits[0].event_id} "
        f"match_kind={resp_sem_trust.hits[0].match_kind} proof={resp_sem_trust.hits[0].proof}"
    )

    resp_lex = host.fetch(
        "freezing winter ice storm",
        topic="power",
        subject="rover",
        action=stored_act,
    )
    assert resp_lex.status == "matched", resp_lex
    assert resp_lex.hits[0].event_id == "power-sag-fix", resp_lex.hits
    assert resp_lex.hits[0].match_kind == "lexical", resp_lex.hits[0]
    assert resp_lex.hits[0].tier == "strong", resp_lex.hits[0]
    print(
        f"  lexical hit: status={resp_lex.status} top={resp_lex.hits[0].event_id} "
        f"match_kind={resp_lex.hits[0].match_kind} tier={resp_lex.hits[0].tier}"
    )

    resp_oov = host.fetch("cinnamon brioche orchid sonata nebula")
    assert resp_oov.status == "no_match", resp_oov
    assert resp_oov.hits == [], resp_oov
    print(f"  semantic abstention: status={resp_oov.status} hits={len(resp_oov.hits)}")

    # Realistic technical zero-overlap synonym pair under tuned sem_* cutoffs
    tech_stored_sit = "database deadlock froze concurrent transaction"
    tech_query_sit = "storage mutual freeze halted parallel query"
    assert set(tech_stored_sit.split()).isdisjoint(set(tech_query_sit.split())), (
        tech_stored_sit,
        tech_query_sit,
    )
    host.write(
        "db-deadlock-fix",
        f"orders {tech_stored_sit}; abort conflicting worker so orders recovered",
        topic="db",
        subject="orders",
        situation=tech_stored_sit,
        action="abort conflicting worker",
        result="orders recovered",
        kind="experience",
        outcome="worked",
        proof="direct_observation",
    )
    resp_tech_sem = host.fetch(
        tech_query_sit,
        topic="db",
        subject="orders",
    )
    assert resp_tech_sem.status == "matched", resp_tech_sem
    assert resp_tech_sem.hits[0].event_id == "db-deadlock-fix", resp_tech_sem.hits
    assert resp_tech_sem.hits[0].match_kind == "semantic", resp_tech_sem.hits[0]
    assert resp_tech_sem.hits[0].tier == "partial", resp_tech_sem.hits[0]
    print(
        f"  technical synonym fallback: status={resp_tech_sem.status} "
        f"top={resp_tech_sem.hits[0].event_id} match_kind={resp_tech_sem.hits[0].match_kind} "
        f"tier={resp_tech_sem.hits[0].tier} sim={resp_tech_sem.hits[0].similarity_pct}%"
    )

    # .sem backfill when deleted + rebuild on model_id mismatch
    assert host.semantic_sidecar_path is not None, "Expected semantic sidecar path"
    assert host.semantic_model_id is not None, "Expected semantic model_id"
    sem_file = Path(host.semantic_sidecar_path)
    assert sem_file.exists(), sem_file

    sem_file.unlink()
    assert not sem_file.exists(), sem_file
    reopened = Session(path, scope=scope, identity="host")
    assert sem_file.exists(), "Expected .sem sidecar to be backfilled on reopen"
    resp_backfill = reopened.fetch(
        syn_sit,
        topic="power",
        subject="rover",
        action=syn_act,
    )
    assert resp_backfill.status == "matched", resp_backfill
    assert resp_backfill.hits[0].event_id == "power-sag-fix", resp_backfill.hits
    assert resp_backfill.hits[0].match_kind == "semantic", resp_backfill.hits[0]

    raw = bytearray(sem_file.read_bytes())
    model_id_len = int.from_bytes(raw[24:26], "little")
    assert model_id_len > 0, model_id_len
    last_idx = 26 + model_id_len - 1
    raw[last_idx] = ord("0") if raw[last_idx] != ord("0") else ord("1")
    sem_file.write_bytes(bytes(raw))
    corrupted_id = bytes(raw[26 : 26 + model_id_len]).decode("utf-8")
    assert corrupted_id != reopened.semantic_model_id, (corrupted_id, reopened.semantic_model_id)

    rebuilt = Session(path, scope=scope, identity="host")
    rebuilt_raw = sem_file.read_bytes()
    rebuilt_len = int.from_bytes(rebuilt_raw[24:26], "little")
    rebuilt_id = rebuilt_raw[26 : 26 + rebuilt_len].decode("utf-8")
    assert rebuilt_id == rebuilt.semantic_model_id, (rebuilt_id, rebuilt.semantic_model_id)
    resp_rebuilt = rebuilt.fetch(
        syn_sit,
        topic="power",
        subject="rover",
        action=syn_act,
    )
    assert resp_rebuilt.status == "matched", resp_rebuilt
    assert resp_rebuilt.hits[0].event_id == "power-sag-fix", resp_rebuilt.hits
    assert resp_rebuilt.hits[0].match_kind == "semantic", resp_rebuilt.hits[0]
    assert resp_rebuilt.hits[0].tier == "partial", resp_rebuilt.hits[0]
    print(
        f"  .sem backfill & model_id rebuild ok: model_id={rebuilt.semantic_model_id} "
        f"top={resp_rebuilt.hits[0].event_id} match_kind={resp_rebuilt.hits[0].match_kind}"
    )

    print("\nAll 8 scenarios passed.")


if __name__ == "__main__":
    run_demo(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("local-data/binary-demo.sqlite"))
