"""Scoped host and untrusted-LLM memory sessions."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import os
from pathlib import Path
import time
from typing import Any

from ._native import (
    ConstraintRecord,
    Event,
    FeedbackRecord,
    FeedbackSummary,
    FetchResponse,
    LlmSession as _NativeLlmSession,
    PublicationDiagnostics,
    RememberDecision,
    RetrievalAttribution,
    SearchHit,
    Session as _NativeSession,
    TermRelationship,
)
from .logging import (
    LogConfig,
    MemoryEntry,
    MemoryLogger,
    StoreSnapshot,
    build_memory_entries,
    inspect_session,
    resolve_logger,
)
from .models import (
    CaptureReason,
    FeedbackVerdict,
    MemoryKind,
    Outcome,
    ProofLevel,
    SemanticScoring,
    TermEvidenceSource,
)

PathLike = str | os.PathLike[str]
ConstraintInput = ConstraintRecord | Mapping[str, Any]
AttributionInput = RetrievalAttribution | Mapping[str, Any]
LoggerInput = MemoryLogger | LogConfig | PathLike | None


class Session:
    """Host-trusted scoped memory session backed by a local SQLite journal and binary/semantic indexes.

    Supports explicit lifecycle management via :meth:`close` and the context
    manager protocol (``with Session(...) as session:``).
    """

    __slots__ = (
        "_inner",
        "_path",
        "_scope",
        "_identity",
        "_logger",
        "_owns_logger",
        "__weakref__",
    )

    def __init__(
        self,
        path: PathLike,
        *,
        scope: str,
        identity: str,
        origin_id: str | None = None,
        lineage_id: str | None = None,
        writer_endpoint: str | None = None,
        logger: LoggerInput = None,
    ) -> None:
        raw_path = os.fspath(path)
        resolved_logger, owns_logger = resolve_logger(logger)
        try:
            inner = _NativeSession(
                raw_path,
                scope=scope,
                identity=identity,
                origin_id=origin_id,
                lineage_id=lineage_id,
                writer_endpoint=writer_endpoint,
            )
        except Exception:
            if owns_logger and resolved_logger is not None:
                resolved_logger.close()
            raise

        self._path = Path(raw_path)
        self._scope = scope
        self._identity = identity
        self._inner = inner
        self._logger: MemoryLogger | None = resolved_logger
        self._owns_logger = owns_logger

    @property
    def path(self) -> Path:
        """Filesystem path to the backing SQLite store."""
        return self._path

    @property
    def scope(self) -> str:
        """Namespace scope bound to this session."""
        return self._scope

    @property
    def identity(self) -> str:
        """Author identity bound to this session."""
        return self._identity

    @property
    def logger(self) -> MemoryLogger | None:
        """Optional :class:`MemoryLogger` attached to this session."""
        return self._logger

    @property
    def closed(self) -> bool:
        """Whether this session has been closed."""
        return self._inner.closed

    @property
    def origin_id(self) -> str:
        """Canonical origin identifier for provenance and support counting."""
        return self._inner.origin_id

    @property
    def lineage_id(self) -> str | None:
        """Optional lineage identifier grouping derived agents or runs."""
        return self._inner.lineage_id

    @property
    def sidecar_path(self) -> str | None:
        """Path to the binary atom index sidecar (``None`` for ``:memory:``)."""
        return self._inner.sidecar_path

    @property
    def semantic_sidecar_path(self) -> str | None:
        """Path to the semantic sidecar (``None`` for ``:memory:`` or when disabled)."""
        return self._inner.semantic_sidecar_path

    @property
    def semantic_model_id(self) -> str | None:
        """Fingerprint of the loaded local embedding model, if semantic indexing is active."""
        return self._inner.semantic_model_id

    @property
    def writer_endpoint(self) -> str | None:
        """Optional multi-process ``WriterServer`` endpoint currently configured."""
        return self._inner.writer_endpoint

    def set_writer_endpoint(self, endpoint: str | None) -> None:
        """Configure or clear the remote :class:`WriterServer` endpoint for writes."""
        self._inner.set_writer_endpoint(endpoint)

    def close(self) -> None:
        """Release the underlying SQLite connection, shared scope handle, and any owned logger.

        Calling ``close()`` more than once is a safe no-op.
        """
        try:
            self._inner.close()
        finally:
            if self._owns_logger and self._logger is not None:
                self._logger.close()

    def __enter__(self) -> Session:
        self._inner.__enter__()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        try:
            return self._inner.__exit__(exc_type, exc_val, exc_tb)
        finally:
            if self._owns_logger and self._logger is not None:
                self._logger.close()

    def __repr__(self) -> str:
        state = "closed" if self.closed else "open"
        return (
            f"Session(path={str(self._path)!r}, scope={self._scope!r}, "
            f"identity={self._identity!r}, state={state!r})"
        )

    def write(
        self,
        event_id: str,
        text: str,
        *,
        topic: str | None = None,
        subject: str | None = None,
        situation: str | None = None,
        action: str | None = None,
        result: str | None = None,
        kind: MemoryKind | str | None = None,
        outcome: Outcome | str | None = None,
        proof: ProofLevel | str | None = None,
        supersedes: Sequence[str] | None = None,
        payload: bytes | None = None,
        valid_from: int | None = None,
        valid_until: int | None = None,
        constraint: ConstraintInput | None = None,
    ) -> int:
        """Durably append an event to the scoped memory journal and return its journal position."""
        logger = self._logger
        if logger is None:
            return self._inner.write(
                event_id,
                text,
                topic=topic,
                subject=subject,
                situation=situation,
                action=action,
                result=result,
                kind=kind,
                outcome=outcome,
                proof=proof,
                supersedes=list(supersedes) if supersedes is not None else None,
                payload=payload,
                valid_from=valid_from,
                valid_until=valid_until,
                constraint=constraint,
            )

        t0 = time.perf_counter()
        sup_list = list(supersedes) if supersedes is not None else None
        try:
            pos = self._inner.write(
                event_id,
                text,
                topic=topic,
                subject=subject,
                situation=situation,
                action=action,
                result=result,
                kind=kind,
                outcome=outcome,
                proof=proof,
                supersedes=sup_list,
                payload=payload,
                valid_from=valid_from,
                valid_until=valid_until,
                constraint=constraint,
            )
        except BaseException as exc:
            logger.log_write(
                scope=self._scope,
                identity=self._identity,
                session_kind="host",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                event_id=event_id,
                text=text,
                topic=topic,
                subject=subject,
                situation=situation,
                action=action,
                result=result,
                kind=kind,
                outcome=outcome,
                proof=proof,
                supersedes=sup_list,
                valid_from=valid_from,
                valid_until=valid_until,
                has_constraint=constraint is not None,
                error=exc,
            )
            raise

        logger.log_write(
            scope=self._scope,
            identity=self._identity,
            session_kind="host",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            event_id=event_id,
            text=text,
            topic=topic,
            subject=subject,
            situation=situation,
            action=action,
            result=result,
            kind=kind,
            outcome=outcome,
            proof=proof,
            supersedes=sup_list,
            valid_from=valid_from,
            valid_until=valid_until,
            has_constraint=constraint is not None,
            position=pos,
        )
        return pos

    def write_batch(self, items: Iterable[Mapping[str, Any]]) -> list[int]:
        """Durably commit an atomic batch of event dicts and return their journal positions."""
        logger = self._logger
        if logger is None:
            return self._inner.write_batch(items)

        t0 = time.perf_counter()
        batch_items: list[Any] | None = None
        try:
            batch_items = list(items)
            positions = self._inner.write_batch(batch_items)
        except BaseException as exc:
            logger.log_write_batch(
                scope=self._scope,
                identity=self._identity,
                session_kind="host",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                items=batch_items,
                error=exc,
            )
            raise

        logger.log_write_batch(
            scope=self._scope,
            identity=self._identity,
            session_kind="host",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            items=batch_items,
            positions=positions,
        )
        return positions

    def remember(
        self,
        event_id: str,
        text: str,
        *,
        episode_id: str,
        capture_reason: CaptureReason | str,
        topic: str | None = None,
        subject: str | None = None,
        situation: str | None = None,
        action: str | None = None,
        result: str | None = None,
        kind: MemoryKind | str | None = None,
        outcome: Outcome | str | None = None,
        proof: ProofLevel | str | None = None,
        supersedes: Sequence[str] | None = None,
        payload: bytes | None = None,
        valid_from: int | None = None,
        valid_until: int | None = None,
        constraint: ConstraintInput | None = None,
    ) -> RememberDecision:
        """Evaluate deterministic write-admission policy and conditionally persist a memory."""
        logger = self._logger
        if logger is None:
            return self._inner.remember(
                event_id,
                text,
                episode_id=episode_id,
                capture_reason=capture_reason,
                topic=topic,
                subject=subject,
                situation=situation,
                action=action,
                result=result,
                kind=kind,
                outcome=outcome,
                proof=proof,
                supersedes=list(supersedes) if supersedes is not None else None,
                payload=payload,
                valid_from=valid_from,
                valid_until=valid_until,
                constraint=constraint,
            )

        t0 = time.perf_counter()
        sup_list = list(supersedes) if supersedes is not None else None
        try:
            decision = self._inner.remember(
                event_id,
                text,
                episode_id=episode_id,
                capture_reason=capture_reason,
                topic=topic,
                subject=subject,
                situation=situation,
                action=action,
                result=result,
                kind=kind,
                outcome=outcome,
                proof=proof,
                supersedes=sup_list,
                payload=payload,
                valid_from=valid_from,
                valid_until=valid_until,
                constraint=constraint,
            )
        except BaseException as exc:
            logger.log_remember(
                scope=self._scope,
                identity=self._identity,
                session_kind="host",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                event_id=event_id,
                text=text,
                episode_id=episode_id,
                capture_reason=capture_reason,
                topic=topic,
                subject=subject,
                situation=situation,
                action=action,
                result=result,
                kind=kind,
                outcome=outcome,
                proof=proof,
                supersedes=sup_list,
                valid_from=valid_from,
                valid_until=valid_until,
                has_constraint=constraint is not None,
                error=exc,
            )
            raise

        logger.log_remember(
            scope=self._scope,
            identity=self._identity,
            session_kind="host",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            event_id=event_id,
            text=text,
            episode_id=episode_id,
            capture_reason=capture_reason,
            topic=topic,
            subject=subject,
            situation=situation,
            action=action,
            result=result,
            kind=kind,
            outcome=outcome,
            proof=proof,
            supersedes=sup_list,
            valid_from=valid_from,
            valid_until=valid_until,
            has_constraint=constraint is not None,
            decision=decision,
        )
        return decision

    def read(
        self,
        text: str,
        *,
        topic: str | None = None,
        subject: str | None = None,
        situation: str | None = None,
        action: str | None = None,
        result: str | None = None,
        mask_result: bool = True,
        limit: int = 8,
        as_of: int | None = None,
        min_proof: ProofLevel | str | None = None,
        kind: MemoryKind | str | None = None,
        include_retired: bool = False,
    ) -> list[SearchHit]:
        """Run a low-level Gear 1 binary atom search over active memories."""
        return self._inner.read(
            text,
            topic=topic,
            subject=subject,
            situation=situation,
            action=action,
            result=result,
            mask_result=mask_result,
            limit=limit,
            as_of=as_of,
            min_proof=min_proof,
            kind=kind,
            include_retired=include_retired,
        )

    def fetch(
        self,
        text: str = "",
        *,
        topic: str | None = None,
        subject: str | None = None,
        situation: str | None = None,
        action: str | None = None,
        max_results: int = 10,
        max_chars: int = 2800,
        snippet_chars: int = 240,
        as_of: int | None = None,
        min_proof: ProofLevel | str | None = None,
        kind: MemoryKind | str | None = None,
        include_retired: bool = False,
        semantic_scoring: SemanticScoring | str | None = None,
        constraint: ConstraintInput | None = None,
    ) -> FetchResponse:
        """Run hybrid lexical + semantic retrieval with constraint verification and conflict pairing."""
        logger = self._logger
        if logger is None:
            return self._inner.fetch(
                text,
                topic=topic,
                subject=subject,
                situation=situation,
                action=action,
                max_results=max_results,
                max_chars=max_chars,
                snippet_chars=snippet_chars,
                as_of=as_of,
                min_proof=min_proof,
                kind=kind,
                include_retired=include_retired,
                semantic_scoring=semantic_scoring,
                constraint=constraint,
            )

        t0 = time.perf_counter()
        try:
            response = self._inner.fetch(
                text,
                topic=topic,
                subject=subject,
                situation=situation,
                action=action,
                max_results=max_results,
                max_chars=max_chars,
                snippet_chars=snippet_chars,
                as_of=as_of,
                min_proof=min_proof,
                kind=kind,
                include_retired=include_retired,
                semantic_scoring=semantic_scoring,
                constraint=constraint,
            )
        except BaseException as exc:
            logger.log_fetch(
                scope=self._scope,
                identity=self._identity,
                session_kind="host",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                text=text,
                topic=topic,
                subject=subject,
                situation=situation,
                action=action,
                max_results=max_results,
                max_chars=max_chars,
                snippet_chars=snippet_chars,
                as_of=as_of,
                min_proof=min_proof,
                kind=kind,
                include_retired=include_retired,
                semantic_scoring=semantic_scoring,
                constraint=constraint,
                error=exc,
            )
            raise

        logger.log_fetch(
            scope=self._scope,
            identity=self._identity,
            session_kind="host",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            text=text,
            topic=topic,
            subject=subject,
            situation=situation,
            action=action,
            max_results=max_results,
            max_chars=max_chars,
            snippet_chars=snippet_chars,
            as_of=as_of,
            min_proof=min_proof,
            kind=kind,
            include_retired=include_retired,
            semantic_scoring=semantic_scoring,
            constraint=constraint,
            response=response,
        )
        return response

    def get(self, event_id: str) -> Event | None:
        """Fetch a single event by its exact ``event_id`` within this scope."""
        return self._inner.get(event_id)

    def recall(self, subject: str, *, as_of: int | None = None) -> list[Event]:
        """Return active (non-superseded) events for an exact ``subject``, optionally at ``as_of``."""
        logger = self._logger
        if logger is None:
            return self._inner.recall(subject, as_of=as_of)

        t0 = time.perf_counter()
        try:
            events = self._inner.recall(subject, as_of=as_of)
        except BaseException as exc:
            logger.log_recall(
                scope=self._scope,
                identity=self._identity,
                session_kind="host",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                subject=subject,
                as_of=as_of,
                error=exc,
            )
            raise

        logger.log_recall(
            scope=self._scope,
            identity=self._identity,
            session_kind="host",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            subject=subject,
            as_of=as_of,
            events=events,
        )
        return events

    def history(self, subject: str, *, as_of: int | None = None) -> list[Event]:
        """Return the full chronological history for ``subject`` including superseded events."""
        return self._inner.history(subject, as_of=as_of)

    def rebuild_index(self) -> int:
        """Rebuild the disposable binary and semantic sidecar indexes from the SQLite journal."""
        return self._inner.rebuild_index()

    def operation_index_stats(self) -> dict[str, int]:
        """Return memory and posting statistics for the in-RAM canonical operation index."""
        return self._inner.operation_index_stats()

    def learn_term_equivalence(
        self,
        term_a: str,
        term_b: str,
        *,
        source: TermEvidenceSource | str = "outcome",
        evidence_event_id: str | None = None,
        note: str | None = None,
    ) -> TermRelationship:
        """Record supporting evidence for a scoped equivalence between ``term_a`` and ``term_b``."""
        return self._inner.learn_term_equivalence(
            term_a,
            term_b,
            source=source,
            evidence_event_id=evidence_event_id,
            note=note,
        )

    def add_term_exception(
        self,
        term_a: str,
        term_b: str,
        context: str,
        *,
        reason: str | None = None,
        evidence_event_id: str | None = None,
    ) -> TermRelationship:
        """Block a learned term equivalence from firing when ``context`` matches the query."""
        return self._inner.add_term_exception(
            term_a,
            term_b,
            context,
            reason=reason,
            evidence_event_id=evidence_event_id,
        )

    def remove_term_exception(
        self,
        term_a: str,
        term_b: str,
        context: str,
    ) -> TermRelationship:
        """Remove a previously recorded context exception from a term equivalence."""
        return self._inner.remove_term_exception(term_a, term_b, context)

    def withdraw_term_equivalence(
        self,
        term_a: str,
        term_b: str,
        *,
        reason: str | None = None,
    ) -> TermRelationship:
        """Withdraw a scoped term equivalence so it no longer expands queries."""
        return self._inner.withdraw_term_equivalence(term_a, term_b, reason=reason)

    def get_term_equivalence(
        self,
        term_a: str,
        term_b: str,
    ) -> TermRelationship | None:
        """Look up the scoped term relationship between ``term_a`` and ``term_b``."""
        return self._inner.get_term_equivalence(term_a, term_b)

    def list_term_equivalences(
        self,
        *,
        include_candidates: bool = False,
        include_withdrawn: bool = False,
        flagged_only: bool = False,
    ) -> list[TermRelationship]:
        """List scoped term equivalences matching the requested lifecycle filters."""
        return self._inner.list_term_equivalences(
            include_candidates=include_candidates,
            include_withdrawn=include_withdrawn,
            flagged_only=flagged_only,
        )

    def record_feedback(
        self,
        decision_id: str,
        memory_event_id: str,
        outcome_event_id: str,
        verdict: FeedbackVerdict | str,
        *,
        note: str | None = None,
        attribution: AttributionInput | None = None,
    ) -> FeedbackRecord:
        """Append outcome feedback linking a decision, retrieved memory, and observed outcome."""
        logger = self._logger
        if logger is None:
            return self._inner.record_feedback(
                decision_id,
                memory_event_id,
                outcome_event_id,
                verdict,
                note=note,
                attribution=attribution,
            )

        t0 = time.perf_counter()
        try:
            record = self._inner.record_feedback(
                decision_id,
                memory_event_id,
                outcome_event_id,
                verdict,
                note=note,
                attribution=attribution,
            )
        except BaseException as exc:
            logger.log_record_feedback(
                scope=self._scope,
                identity=self._identity,
                session_kind="host",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                decision_id=decision_id,
                memory_event_id=memory_event_id,
                outcome_event_id=outcome_event_id,
                verdict=verdict,
                note=note,
                attribution=attribution,
                error=exc,
            )
            raise

        logger.log_record_feedback(
            scope=self._scope,
            identity=self._identity,
            session_kind="host",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            decision_id=decision_id,
            memory_event_id=memory_event_id,
            outcome_event_id=outcome_event_id,
            verdict=verdict,
            note=note,
            attribution=attribution,
            feedback=record,
        )
        return record

    def list_feedback(
        self,
        *,
        memory_event_id: str | None = None,
        decision_id: str | None = None,
        outcome_event_id: str | None = None,
        verdict: FeedbackVerdict | str | None = None,
    ) -> list[FeedbackRecord]:
        """List append-only outcome feedback rows matching optional filters."""
        return self._inner.list_feedback(
            memory_event_id=memory_event_id,
            decision_id=decision_id,
            outcome_event_id=outcome_event_id,
            verdict=verdict,
        )

    def feedback_summary(self, memory_event_id: str | None = None) -> FeedbackSummary:
        """Aggregate outcome feedback counts and independent-origin counts for a memory or scope."""
        return self._inner.feedback_summary(memory_event_id)

    def publication_diagnostics(self) -> PublicationDiagnostics:
        """Return live index publication and recovery diagnostics for this scope."""
        return self._inner.publication_diagnostics()

    def reconcile_publication(self) -> PublicationDiagnostics:
        """Explicitly reconcile any pending post-commit journal tail into RAM and sidecar indexes."""
        return self._inner.reconcile_publication()

    def reset_publication_diagnostics(self) -> None:
        """Reset cumulative publication failure and recovery counters for this scope."""
        self._inner.reset_publication_diagnostics()

    def inspect_store(
        self,
        *,
        include_memories: bool = False,
        memory_limit: int = 20,
        topic: str | None = None,
        subject: str | None = None,
        include_retired: bool = False,
    ) -> StoreSnapshot:
        """Inspect this scope's live store strictly read-only without disturbing index or publication state."""
        return inspect_session(
            self,
            include_memories=include_memories,
            memory_limit=memory_limit,
            topic=topic,
            subject=subject,
            include_retired=include_retired,
        )

    def dump_memories(
        self,
        *,
        limit: int | None = 50,
        topic: str | None = None,
        subject: str | None = None,
        include_retired: bool = False,
    ) -> list[MemoryEntry]:
        """Return recent or filtered stored memories from this scope strictly read-only."""
        rows = self._inner._dump_memories(
            limit=limit,
            topic=topic,
            subject=subject,
            include_retired=include_retired,
        )
        return build_memory_entries(rows)


class LlmSession:
    """Restricted untrusted-LLM session that enforces anti-poisoning write guards.

    Writes are forced to ``kind="note"`` and ``proof="unverified"``, require
    grounded tags, and cannot supersede host-verified events. Supports explicit
    :meth:`close` and ``with LlmSession(...) as session:``.
    """

    __slots__ = (
        "_inner",
        "_path",
        "_scope",
        "_identity",
        "_logger",
        "_owns_logger",
        "__weakref__",
    )

    def __init__(
        self,
        path: PathLike,
        *,
        scope: str,
        identity: str,
        origin_id: str | None = None,
        lineage_id: str | None = None,
        writer_endpoint: str | None = None,
        logger: LoggerInput = None,
    ) -> None:
        raw_path = os.fspath(path)
        resolved_logger, owns_logger = resolve_logger(logger)
        try:
            inner = _NativeLlmSession(
                raw_path,
                scope=scope,
                identity=identity,
                origin_id=origin_id,
                lineage_id=lineage_id,
                writer_endpoint=writer_endpoint,
            )
        except Exception:
            if owns_logger and resolved_logger is not None:
                resolved_logger.close()
            raise

        self._path = Path(raw_path)
        self._scope = scope
        self._identity = identity
        self._inner = inner
        self._logger: MemoryLogger | None = resolved_logger
        self._owns_logger = owns_logger

    @property
    def path(self) -> Path:
        """Filesystem path to the backing SQLite store."""
        return self._path

    @property
    def scope(self) -> str:
        """Namespace scope bound to this session."""
        return self._scope

    @property
    def identity(self) -> str:
        """Author identity bound to this session."""
        return self._identity

    @property
    def logger(self) -> MemoryLogger | None:
        """Optional :class:`MemoryLogger` attached to this session."""
        return self._logger

    @property
    def closed(self) -> bool:
        """Whether this session has been closed."""
        return self._inner.closed

    @property
    def origin_id(self) -> str:
        """Canonical origin identifier for provenance and support counting."""
        return self._inner.origin_id

    @property
    def lineage_id(self) -> str | None:
        """Optional lineage identifier grouping derived agents or runs."""
        return self._inner.lineage_id

    @property
    def writer_endpoint(self) -> str | None:
        """Optional multi-process ``WriterServer`` endpoint currently configured."""
        return self._inner.writer_endpoint

    def set_writer_endpoint(self, endpoint: str | None) -> None:
        """Configure or clear the remote :class:`WriterServer` endpoint for writes."""
        self._inner.set_writer_endpoint(endpoint)

    def close(self) -> None:
        """Release the underlying SQLite connection, shared scope handle, and any owned logger."""
        try:
            self._inner.close()
        finally:
            if self._owns_logger and self._logger is not None:
                self._logger.close()

    def __enter__(self) -> LlmSession:
        self._inner.__enter__()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        try:
            return self._inner.__exit__(exc_type, exc_val, exc_tb)
        finally:
            if self._owns_logger and self._logger is not None:
                self._logger.close()

    def __repr__(self) -> str:
        state = "closed" if self.closed else "open"
        return (
            f"LlmSession(path={str(self._path)!r}, scope={self._scope!r}, "
            f"identity={self._identity!r}, state={state!r})"
        )

    def write(
        self,
        event_id: str,
        text: str,
        *,
        topic: str | None = None,
        subject: str | None = None,
        situation: str | None = None,
        action: str | None = None,
        result: str | None = None,
    ) -> int:
        """Append a grounded, unverified LLM note and return its journal position."""
        logger = self._logger
        if logger is None:
            return self._inner.write(
                event_id,
                text,
                topic=topic,
                subject=subject,
                situation=situation,
                action=action,
                result=result,
            )

        t0 = time.perf_counter()
        try:
            pos = self._inner.write(
                event_id,
                text,
                topic=topic,
                subject=subject,
                situation=situation,
                action=action,
                result=result,
            )
        except BaseException as exc:
            logger.log_write(
                scope=self._scope,
                identity=self._identity,
                session_kind="llm",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                event_id=event_id,
                text=text,
                topic=topic,
                subject=subject,
                situation=situation,
                action=action,
                result=result,
                kind="note",
                proof="unverified",
                error=exc,
            )
            raise

        logger.log_write(
            scope=self._scope,
            identity=self._identity,
            session_kind="llm",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            event_id=event_id,
            text=text,
            topic=topic,
            subject=subject,
            situation=situation,
            action=action,
            result=result,
            kind="note",
            proof="unverified",
            position=pos,
        )
        return pos

    def write_batch(self, items: Iterable[Mapping[str, Any]]) -> list[int]:
        """Atomically commit a batch of grounded, unverified LLM notes."""
        logger = self._logger
        if logger is None:
            return self._inner.write_batch(items)

        t0 = time.perf_counter()
        batch_items: list[Any] | None = None
        try:
            batch_items = list(items)
            positions = self._inner.write_batch(batch_items)
        except BaseException as exc:
            logger.log_write_batch(
                scope=self._scope,
                identity=self._identity,
                session_kind="llm",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                items=batch_items,
                error=exc,
            )
            raise

        logger.log_write_batch(
            scope=self._scope,
            identity=self._identity,
            session_kind="llm",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            items=batch_items,
            positions=positions,
        )
        return positions

    def read(
        self,
        text: str,
        *,
        topic: str | None = None,
        subject: str | None = None,
        limit: int = 8,
    ) -> list[SearchHit]:
        """Run a low-level Gear 1 binary atom search over active memories."""
        return self._inner.read(text, topic=topic, subject=subject, limit=limit)

    def fetch(
        self,
        text: str = "",
        *,
        topic: str | None = None,
        subject: str | None = None,
        situation: str | None = None,
        action: str | None = None,
        max_results: int = 10,
        max_chars: int = 2800,
        snippet_chars: int = 240,
        semantic_scoring: SemanticScoring | str | None = None,
        constraint: ConstraintInput | None = None,
    ) -> FetchResponse:
        """Run hybrid lexical + semantic retrieval with anti-poisoning trust ordering."""
        logger = self._logger
        if logger is None:
            return self._inner.fetch(
                text,
                topic=topic,
                subject=subject,
                situation=situation,
                action=action,
                max_results=max_results,
                max_chars=max_chars,
                snippet_chars=snippet_chars,
                semantic_scoring=semantic_scoring,
                constraint=constraint,
            )

        t0 = time.perf_counter()
        try:
            response = self._inner.fetch(
                text,
                topic=topic,
                subject=subject,
                situation=situation,
                action=action,
                max_results=max_results,
                max_chars=max_chars,
                snippet_chars=snippet_chars,
                semantic_scoring=semantic_scoring,
                constraint=constraint,
            )
        except BaseException as exc:
            logger.log_fetch(
                scope=self._scope,
                identity=self._identity,
                session_kind="llm",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                text=text,
                topic=topic,
                subject=subject,
                situation=situation,
                action=action,
                max_results=max_results,
                max_chars=max_chars,
                snippet_chars=snippet_chars,
                semantic_scoring=semantic_scoring,
                constraint=constraint,
                error=exc,
            )
            raise

        logger.log_fetch(
            scope=self._scope,
            identity=self._identity,
            session_kind="llm",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            text=text,
            topic=topic,
            subject=subject,
            situation=situation,
            action=action,
            max_results=max_results,
            max_chars=max_chars,
            snippet_chars=snippet_chars,
            semantic_scoring=semantic_scoring,
            constraint=constraint,
            response=response,
        )
        return response

    def get(self, event_id: str) -> Event | None:
        """Fetch a single event by its exact ``event_id`` within this scope."""
        return self._inner.get(event_id)

    def get_term_equivalence(
        self,
        term_a: str,
        term_b: str,
    ) -> TermRelationship | None:
        """Inspect a scoped term relationship (read-only for LLM sessions)."""
        return self._inner.get_term_equivalence(term_a, term_b)

    def list_term_equivalences(
        self,
        *,
        include_candidates: bool = False,
        include_withdrawn: bool = False,
        flagged_only: bool = False,
    ) -> list[TermRelationship]:
        """List scoped term equivalences matching the requested lifecycle filters."""
        return self._inner.list_term_equivalences(
            include_candidates=include_candidates,
            include_withdrawn=include_withdrawn,
            flagged_only=flagged_only,
        )

    def publication_diagnostics(self) -> PublicationDiagnostics:
        """Return live index publication and recovery diagnostics for this scope."""
        return self._inner.publication_diagnostics()

    def reconcile_publication(self) -> PublicationDiagnostics:
        """Explicitly reconcile any pending post-commit journal tail into RAM and sidecar indexes."""
        return self._inner.reconcile_publication()

    def reset_publication_diagnostics(self) -> None:
        """Reset cumulative publication failure and recovery counters for this scope."""
        self._inner.reset_publication_diagnostics()


__all__ = ["LlmSession", "Session"]
