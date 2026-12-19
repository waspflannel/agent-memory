"""Structured opt-in logging, live store inspection, and JSONL debugging reports for Cortex."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import TYPE_CHECKING, Any, TextIO

from . import _native
from .errors import PublicationPendingError

if TYPE_CHECKING:
    from .session import Session
    from .store import Cortex

PathLike = str | os.PathLike[str]
LogSink = Callable[[dict[str, Any]], None]
LoggerInput = "MemoryLogger | LogConfig | PathLike | None"

_MAX_BATCH_LOG_IDS = 50
_MAX_BATCH_LOG_TOPICS = 20
_MAX_SYNONYM_SAMPLES = 10


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _clip_text(value: str | None, max_chars: int | None) -> str | None:
    if value is None or max_chars is None:
        return value
    if len(value) <= max_chars:
        return value
    if max_chars <= 3:
        return value[:max_chars]
    return f"{value[: max_chars - 3]}..."


def _safe_file_size(path: str | Path | None) -> int | None:
    if path is None:
        return None
    raw = str(path)
    if not raw or raw == ":memory:" or raw.startswith("file::memory:") or "mode=memory" in raw:
        return None
    try:
        return os.path.getsize(raw)
    except OSError:
        return None


def _enum_str(value: Any) -> str | None:
    if value is None:
        return None
    return str(value)


def _serialize_constraint(constraint: Any) -> dict[str, Any] | None:
    if constraint is None:
        return None
    if hasattr(constraint, "to_dict"):
        try:
            return dict(constraint.to_dict())
        except Exception:
            return None
    if isinstance(constraint, Mapping):
        return {str(k): v for k, v in constraint.items()}
    return None


def _serialize_attribution(attribution: Any, max_text_chars: int | None) -> dict[str, Any] | None:
    if attribution is None:
        return None
    if hasattr(attribution, "to_dict"):
        data = attribution.to_dict()
    elif isinstance(attribution, Mapping):
        data = attribution
    else:
        return None
    applied = data.get("applied_terms") or []
    return {
        "query_text": _clip_text(data.get("query_text"), max_text_chars),
        "query_topic": data.get("query_topic"),
        "query_subject": data.get("query_subject"),
        "memory_event_id": data.get("memory_event_id"),
        "match_kind": data.get("match_kind"),
        "applied_terms": [list(pair) for pair in applied if isinstance(pair, (list, tuple)) and len(pair) == 2],
    }


def _serialize_error(exc: BaseException) -> dict[str, Any]:
    err: dict[str, Any] = {
        "type": type(exc).__name__,
        "message": str(exc),
    }
    if isinstance(exc, PublicationPendingError):
        err["status"] = getattr(exc, "status", "committed_publication_pending")
        err["committed"] = getattr(exc, "committed", True)
        err["published"] = getattr(exc, "published", False)
        err["positions"] = list(getattr(exc, "positions", []))
        err["event_ids"] = list(getattr(exc, "event_ids", []))
        err["detail"] = getattr(exc, "detail", "")
    return err


def _percentile(sorted_values: Sequence[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    rank = max(1, math.ceil((pct / 100.0) * len(sorted_values)))
    return float(sorted_values[min(rank - 1, len(sorted_values) - 1)])


# ---------------------------------------------------------------------------
# Logger configuration & structured JSONL / callback writer
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LogConfig:
    """Configuration for :class:`MemoryLogger`.

    Attributes:
        path: Optional path to a JSONL file (parent directories are created on open).
        sink: Optional callback invoked with each structured event dictionary.
        max_bytes: Optional file rotation threshold in bytes (rotated when exceeded).
        backup_count: Number of rotated backup files to retain (``path.1`` .. ``path.N``).
        flush_every: Flush the buffered file stream every *N* events (``1`` flushes every
            event; ``0`` relies on Python buffering until :meth:`flush` / :meth:`close`).
        include_hit_details: When ``True``, include full hit text/fields/breakdowns in
            ``fetch`` and ``recall`` events.
        max_text_chars: Maximum characters retained for logged text fields (``None`` for
            no clipping).
    """

    path: PathLike | None = None
    sink: LogSink | None = None
    max_bytes: int | None = None
    backup_count: int = 3
    flush_every: int = 1
    include_hit_details: bool = False
    max_text_chars: int | None = 512

    def __post_init__(self) -> None:
        if self.max_bytes is not None and self.max_bytes <= 0:
            raise ValueError("max_bytes must be a positive integer or None")
        if self.backup_count < 0:
            raise ValueError("backup_count must be >= 0")
        if self.flush_every < 0:
            raise ValueError("flush_every must be >= 0")
        if self.max_text_chars is not None and self.max_text_chars < 0:
            raise ValueError("max_text_chars must be >= 0 or None")
        if self.sink is not None and not callable(self.sink):
            raise TypeError("sink must be callable or None")


class MemoryLogger:
    """Thread-safe, opt-in structured JSONL and callback logger for Cortex operations.

    All file I/O and sink errors are swallowed and counted in :attr:`error_count` so
    logging never alters memory semantics or raises into callers.
    """

    __slots__ = (
        "_config",
        "_path",
        "_lock",
        "_file",
        "_bytes_written",
        "_pending_flush",
        "_closed",
        "_event_count",
        "_error_count",
    )

    def __init__(
        self,
        config: LogConfig | PathLike | None = None,
        *,
        sink: LogSink | None = None,
        max_bytes: int | None = None,
        backup_count: int = 3,
        flush_every: int = 1,
        include_hit_details: bool = False,
        max_text_chars: int | None = 512,
    ) -> None:
        if isinstance(config, LogConfig):
            if (
                sink is not None
                or max_bytes is not None
                or backup_count != 3
                or flush_every != 1
                or include_hit_details
                or max_text_chars != 512
            ):
                raise ValueError(
                    "pass either a LogConfig instance or keyword options, not both"
                )
            resolved = config
        else:
            resolved = LogConfig(
                path=config,
                sink=sink,
                max_bytes=max_bytes,
                backup_count=backup_count,
                flush_every=flush_every,
                include_hit_details=include_hit_details,
                max_text_chars=max_text_chars,
            )

        self._config = resolved
        self._path: Path | None = Path(os.fspath(resolved.path)) if resolved.path is not None else None
        self._lock = threading.Lock()
        self._file: TextIO | None = None
        self._bytes_written = 0
        self._pending_flush = 0
        self._closed = False
        self._event_count = 0
        self._error_count = 0

    @property
    def config(self) -> LogConfig:
        """Immutable configuration bound to this logger."""
        return self._config

    @property
    def path(self) -> Path | None:
        """Configured JSONL output path, or ``None`` for sink-only logging."""
        return self._path

    @property
    def closed(self) -> bool:
        """Whether this logger has been closed."""
        with self._lock:
            return self._closed

    @property
    def event_count(self) -> int:
        """Total number of events accepted for logging."""
        with self._lock:
            return self._event_count

    @property
    def error_count(self) -> int:
        """Count of swallowed logging I/O or callback sink errors."""
        with self._lock:
            return self._error_count

    def _ensure_file_open_locked(self) -> TextIO | None:
        if self._path is None or self._closed:
            return None
        if self._file is not None:
            return self._file
        if self._path.parent and str(self._path.parent) not in ("", "."):
            self._path.parent.mkdir(parents=True, exist_ok=True)
        existing_size = self._path.stat().st_size if self._path.exists() else 0
        self._file = self._path.open("a", encoding="utf-8", buffering=8192)
        self._bytes_written = existing_size
        return self._file

    def _rotate_locked(self) -> None:
        if self._path is None:
            return
        if self._file is not None:
            try:
                self._file.flush()
            finally:
                self._file.close()
                self._file = None

        backups = self._config.backup_count
        if backups > 0:
            for idx in range(backups - 1, 0, -1):
                src = Path(f"{self._path}.{idx}")
                dst = Path(f"{self._path}.{idx + 1}")
                if src.exists():
                    os.replace(src, dst)
            if self._path.exists():
                os.replace(self._path, Path(f"{self._path}.1"))
        elif self._path.exists():
            self._path.unlink()

        self._bytes_written = 0
        self._pending_flush = 0

    def emit(self, record: dict[str, Any]) -> None:
        """Write a structured event record to the configured JSONL file and/or callback sink."""
        if "ts" not in record:
            record["ts"] = _utc_now_iso()

        sink = self._config.sink
        with self._lock:
            if self._closed:
                return
            self._event_count += 1
            if self._path is not None:
                try:
                    line = json.dumps(
                        record,
                        ensure_ascii=False,
                        separators=(",", ":"),
                        default=str,
                    ) + "\n"
                    line_bytes = len(line.encode("utf-8"))
                    handle = self._ensure_file_open_locked()
                    if handle is not None:
                        max_bytes = self._config.max_bytes
                        if (
                            max_bytes is not None
                            and self._bytes_written > 0
                            and self._bytes_written + line_bytes > max_bytes
                        ):
                            self._rotate_locked()
                            handle = self._ensure_file_open_locked()
                        if handle is not None:
                            handle.write(line)
                            self._bytes_written += line_bytes
                            self._pending_flush += 1
                            flush_every = self._config.flush_every
                            if flush_every > 0 and self._pending_flush >= flush_every:
                                handle.flush()
                                self._pending_flush = 0
                except Exception:
                    self._error_count += 1

        if sink is not None:
            try:
                sink(record)
            except Exception:
                with self._lock:
                    self._error_count += 1

    def flush(self) -> None:
        """Flush buffered JSONL writes to disk."""
        with self._lock:
            if self._file is not None:
                try:
                    self._file.flush()
                    self._pending_flush = 0
                except Exception:
                    self._error_count += 1

    def close(self) -> None:
        """Flush and close the underlying JSONL file handle (safe to call repeatedly)."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._file is not None:
                try:
                    self._file.flush()
                except Exception:
                    self._error_count += 1
                try:
                    self._file.close()
                except Exception:
                    self._error_count += 1
                self._file = None
                self._pending_flush = 0

    def __enter__(self) -> MemoryLogger:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        self.close()
        return False

    def __repr__(self) -> str:
        state = "closed" if self.closed else "open"
        return (
            f"MemoryLogger(path={str(self._path) if self._path is not None else None!r}, "
            f"has_sink={self._config.sink is not None}, state={state!r})"
        )

    # -- Operation logging helpers -----------------------------------------

    def log_fetch(
        self,
        *,
        scope: str,
        identity: str,
        session_kind: str,
        elapsed_ms: float,
        text: str,
        topic: str | None,
        subject: str | None,
        situation: str | None,
        action: str | None,
        max_results: int,
        max_chars: int,
        snippet_chars: int,
        as_of: int | None = None,
        min_proof: Any = None,
        kind: Any = None,
        include_retired: bool = False,
        semantic_scoring: Any = None,
        constraint: Any = None,
        response: Any | None = None,
        error: BaseException | None = None,
    ) -> None:
        """Emit a structured ``op="fetch"`` event."""
        try:
            max_chars_cfg = self._config.max_text_chars
            filters: dict[str, Any] = {}
            if as_of is not None:
                filters["as_of"] = as_of
            if min_proof is not None:
                filters["min_proof"] = _enum_str(min_proof)
            if kind is not None:
                filters["kind"] = _enum_str(kind)
            if include_retired:
                filters["include_retired"] = True
            if semantic_scoring is not None:
                filters["semantic_scoring"] = _enum_str(semantic_scoring)
            if constraint is not None:
                filters["constraint"] = _serialize_constraint(constraint)

            record: dict[str, Any] = {
                "ts": _utc_now_iso(),
                "op": "fetch",
                "scope": scope,
                "identity": identity,
                "session_kind": session_kind,
                "elapsed_ms": round(elapsed_ms, 3),
                "request": {
                    "text": _clip_text(text, max_chars_cfg),
                    "topic": topic,
                    "subject": subject,
                    "situation": _clip_text(situation, max_chars_cfg),
                    "action": _clip_text(action, max_chars_cfg),
                    "max_results": max_results,
                    "max_chars": max_chars,
                    "snippet_chars": snippet_chars,
                    "filters": filters,
                },
            }

            if response is not None:
                hits_out: list[dict[str, Any]] = []
                semantic_fired = False
                applied_terms_set: list[list[str]] = []
                seen_terms: set[tuple[str, str]] = set()
                has_opposite_action = False
                has_paired_conflict = False
                include_details = self._config.include_hit_details

                for hit in response.hits:
                    hit_opposite = hit.warning == "opposite_action"
                    hit_conflict = hit.paired_with is not None or bool(hit.exception_ids)
                    if hit_opposite:
                        has_opposite_action = True
                    if hit_conflict:
                        has_paired_conflict = True
                    if hit.match_kind == "semantic":
                        semantic_fired = True

                    hit_terms: list[list[str]] = []
                    for pair in hit.attribution.applied_terms:
                        key = (str(pair[0]), str(pair[1]))
                        hit_terms.append([key[0], key[1]])
                        if key not in seen_terms:
                            seen_terms.add(key)
                            applied_terms_set.append([key[0], key[1]])

                    hit_summary: dict[str, Any] = {
                        "event_id": hit.event_id,
                        "position": hit.position,
                        "tier": hit.tier,
                        "match_kind": hit.match_kind,
                        "similarity_pct": hit.similarity_pct,
                        "eff_dist": hit.why.eff_dist,
                        "kind": hit.kind,
                        "outcome": hit.outcome,
                        "proof": hit.proof,
                        "support": hit.support,
                        "verify_status": hit.verify_status,
                        "verify_reason": hit.verify_reason,
                        "warning": hit.warning,
                        "opposite_action": hit_opposite,
                        "paired_with": hit.paired_with,
                        "conflict": hit_conflict,
                    }
                    if hit_terms:
                        hit_summary["applied_terms"] = hit_terms
                    if include_details:
                        hit_summary["details"] = {
                            "topic": hit.topic,
                            "subject": hit.subject,
                            "situation": _clip_text(hit.situation, max_chars_cfg),
                            "action": _clip_text(hit.action, max_chars_cfg),
                            "result": _clip_text(hit.result, max_chars_cfg),
                            "snippet": _clip_text(hit.snippet, max_chars_cfg),
                            "text_truncated": hit.text_truncated,
                            "origin_id": hit.origin_id,
                            "lineage_id": hit.lineage_id,
                            "valid_from": hit.valid_from,
                            "valid_until": hit.valid_until,
                            "exception_ids": list(hit.exception_ids),
                            "constraint": _serialize_constraint(hit.constraint),
                            "why": {
                                "eff_dist": hit.why.eff_dist,
                                "situation_bits": hit.why.situation_bits,
                                "action_bits": hit.why.action_bits,
                                "topic_matched": hit.why.topic_matched,
                                "subject_matched": hit.why.subject_matched,
                                "widened": hit.why.widened,
                            },
                        }
                    hits_out.append(hit_summary)

                omitted = list(response.omitted_conflict_ids)
                record["response"] = {
                    "status": response.status,
                    "hit_count": len(hits_out),
                    "widened": response.widened,
                    "truncated": response.truncated,
                    "indexed_through": response.indexed_through,
                    "omitted_conflict_ids": omitted,
                    "conflict": (
                        response.status == "conflicted"
                        or bool(omitted)
                        or has_paired_conflict
                    ),
                    "opposite_action": has_opposite_action,
                    "semantic_fired": semantic_fired,
                    "synonym_expansion_fired": bool(applied_terms_set),
                    "applied_terms": applied_terms_set,
                    "hits": hits_out,
                }
            if error is not None:
                record["error"] = _serialize_error(error)
            self.emit(record)
        except Exception:
            with self._lock:
                self._error_count += 1

    def log_recall(
        self,
        *,
        scope: str,
        identity: str,
        session_kind: str,
        elapsed_ms: float,
        subject: str,
        as_of: int | None,
        events: Sequence[Any] | None = None,
        error: BaseException | None = None,
    ) -> None:
        """Emit a structured ``op="recall"`` event."""
        try:
            max_chars_cfg = self._config.max_text_chars
            record: dict[str, Any] = {
                "ts": _utc_now_iso(),
                "op": "recall",
                "scope": scope,
                "identity": identity,
                "session_kind": session_kind,
                "elapsed_ms": round(elapsed_ms, 3),
                "request": {
                    "subject": subject,
                    "as_of": as_of,
                },
            }
            if events is not None:
                resp: dict[str, Any] = {
                    "hit_count": len(events),
                    "event_ids": [ev.event_id for ev in events],
                    "positions": [ev.position for ev in events],
                }
                if self._config.include_hit_details:
                    resp["events"] = [
                        {
                            "event_id": ev.event_id,
                            "position": ev.position,
                            "topic": ev.topic,
                            "subject": ev.subject,
                            "author": ev.author,
                            "text": _clip_text(ev.text, max_chars_cfg),
                        }
                        for ev in events
                    ]
                record["response"] = resp
            if error is not None:
                record["error"] = _serialize_error(error)
            self.emit(record)
        except Exception:
            with self._lock:
                self._error_count += 1

    def log_remember(
        self,
        *,
        scope: str,
        identity: str,
        session_kind: str,
        elapsed_ms: float,
        event_id: str,
        text: str,
        episode_id: str,
        capture_reason: Any,
        topic: str | None,
        subject: str | None,
        situation: str | None,
        action: str | None,
        result: str | None,
        kind: Any,
        outcome: Any,
        proof: Any,
        supersedes: Sequence[str] | None,
        valid_from: int | None,
        valid_until: int | None,
        has_constraint: bool,
        decision: Any | None = None,
        error: BaseException | None = None,
    ) -> None:
        """Emit a structured ``op="remember"`` event."""
        try:
            max_chars_cfg = self._config.max_text_chars
            record: dict[str, Any] = {
                "ts": _utc_now_iso(),
                "op": "remember",
                "scope": scope,
                "identity": identity,
                "session_kind": session_kind,
                "elapsed_ms": round(elapsed_ms, 3),
                "request": {
                    "event_id": event_id,
                    "episode_id": episode_id,
                    "capture_reason": _enum_str(capture_reason),
                    "topic": topic,
                    "subject": subject,
                    "situation": _clip_text(situation, max_chars_cfg),
                    "action": _clip_text(action, max_chars_cfg),
                    "result": _clip_text(result, max_chars_cfg),
                    "kind": _enum_str(kind),
                    "outcome": _enum_str(outcome),
                    "proof": _enum_str(proof),
                    "supersedes": list(supersedes) if supersedes is not None else None,
                    "valid_from": valid_from,
                    "valid_until": valid_until,
                    "has_constraint": has_constraint,
                    "text": _clip_text(text, max_chars_cfg),
                },
            }
            if decision is not None:
                record["outcome"] = {
                    "disposition": decision.disposition,
                    "reason": decision.reason,
                    "event_id": decision.event_id,
                    "position": decision.position,
                    "commit_status": decision.commit_status,
                    "saved": decision.saved,
                }
            if error is not None:
                record["error"] = _serialize_error(error)
            self.emit(record)
        except Exception:
            with self._lock:
                self._error_count += 1

    def log_write(
        self,
        *,
        scope: str,
        identity: str,
        session_kind: str,
        elapsed_ms: float,
        event_id: str,
        text: str,
        topic: str | None,
        subject: str | None,
        situation: str | None,
        action: str | None,
        result: str | None,
        kind: Any = None,
        outcome: Any = None,
        proof: Any = None,
        supersedes: Sequence[str] | None = None,
        valid_from: int | None = None,
        valid_until: int | None = None,
        has_constraint: bool = False,
        position: int | None = None,
        error: BaseException | None = None,
    ) -> None:
        """Emit a structured ``op="write"`` event."""
        try:
            max_chars_cfg = self._config.max_text_chars
            record: dict[str, Any] = {
                "ts": _utc_now_iso(),
                "op": "write",
                "scope": scope,
                "identity": identity,
                "session_kind": session_kind,
                "elapsed_ms": round(elapsed_ms, 3),
                "request": {
                    "event_id": event_id,
                    "topic": topic,
                    "subject": subject,
                    "situation": _clip_text(situation, max_chars_cfg),
                    "action": _clip_text(action, max_chars_cfg),
                    "result": _clip_text(result, max_chars_cfg),
                    "kind": _enum_str(kind),
                    "outcome": _enum_str(outcome),
                    "proof": _enum_str(proof),
                    "supersedes": list(supersedes) if supersedes is not None else None,
                    "valid_from": valid_from,
                    "valid_until": valid_until,
                    "has_constraint": has_constraint,
                    "text": _clip_text(text, max_chars_cfg),
                },
            }
            if position is not None:
                record["outcome"] = {
                    "disposition": "saved_unverified" if session_kind == "llm" else "saved",
                    "event_id": event_id,
                    "position": position,
                }
            if error is not None:
                record["error"] = _serialize_error(error)
            self.emit(record)
        except Exception:
            with self._lock:
                self._error_count += 1

    def log_write_batch(
        self,
        *,
        scope: str,
        identity: str,
        session_kind: str,
        elapsed_ms: float,
        items: Sequence[Any] | None,
        positions: Sequence[int] | None = None,
        error: BaseException | None = None,
    ) -> None:
        """Emit a structured ``op="write_batch"`` event."""
        try:
            batch_size = len(items) if items is not None else 0
            event_ids: list[str] = []
            topics_set: set[str] = set()
            if items is not None:
                for item in items:
                    if isinstance(item, Mapping):
                        ev_id = item.get("event_id")
                        if ev_id is not None and len(event_ids) < _MAX_BATCH_LOG_IDS:
                            event_ids.append(str(ev_id))
                        t = item.get("topic")
                        if t is not None and len(topics_set) < _MAX_BATCH_LOG_TOPICS:
                            topics_set.add(str(t))

            req: dict[str, Any] = {
                "batch_size": batch_size,
                "event_ids": event_ids,
                "topics": sorted(topics_set),
            }
            if batch_size > _MAX_BATCH_LOG_IDS:
                req["event_ids_truncated"] = True

            record: dict[str, Any] = {
                "ts": _utc_now_iso(),
                "op": "write_batch",
                "scope": scope,
                "identity": identity,
                "session_kind": session_kind,
                "elapsed_ms": round(elapsed_ms, 3),
                "request": req,
            }
            if positions is not None:
                record["outcome"] = {
                    "disposition": "saved_unverified" if session_kind == "llm" else "saved",
                    "written_count": len(positions),
                    "first_position": positions[0] if positions else None,
                    "last_position": positions[-1] if positions else None,
                }
            if error is not None:
                record["error"] = _serialize_error(error)
            self.emit(record)
        except Exception:
            with self._lock:
                self._error_count += 1

    def log_record_feedback(
        self,
        *,
        scope: str,
        identity: str,
        session_kind: str,
        elapsed_ms: float,
        decision_id: str,
        memory_event_id: str,
        outcome_event_id: str,
        verdict: Any,
        note: str | None,
        attribution: Any,
        feedback: Any | None = None,
        error: BaseException | None = None,
    ) -> None:
        """Emit a structured ``op="record_feedback"`` event."""
        try:
            max_chars_cfg = self._config.max_text_chars
            record: dict[str, Any] = {
                "ts": _utc_now_iso(),
                "op": "record_feedback",
                "scope": scope,
                "identity": identity,
                "session_kind": session_kind,
                "elapsed_ms": round(elapsed_ms, 3),
                "request": {
                    "decision_id": decision_id,
                    "memory_event_id": memory_event_id,
                    "outcome_event_id": outcome_event_id,
                    "verdict": _enum_str(verdict),
                    "note": _clip_text(note, max_chars_cfg),
                    "attribution": _serialize_attribution(attribution, max_chars_cfg),
                },
            }
            if feedback is not None:
                term_learning = (
                    feedback.term_learning.to_dict()
                    if feedback.term_learning is not None
                    else None
                )
                record["outcome"] = {
                    "feedback_id": feedback.id,
                    "memory_position": feedback.memory_position,
                    "outcome_position": feedback.outcome_position,
                    "verdict": feedback.verdict,
                    "effective_origin": feedback.effective_origin,
                    "term_learning": term_learning,
                }
            if error is not None:
                record["error"] = _serialize_error(error)
            self.emit(record)
        except Exception:
            with self._lock:
                self._error_count += 1

    def log_snapshot(
        self,
        source: Session | Cortex,
        *,
        scope: str | None = None,
        include_memories: bool = False,
        memory_limit: int = 20,
        topic: str | None = None,
        subject: str | None = None,
        include_retired: bool = False,
    ) -> StoreSnapshot:
        """Inspect a live :class:`Session` or :class:`Cortex` store and log an ``op="snapshot"`` event."""
        t0 = time.perf_counter()
        if hasattr(source, "default_scope"):
            snapshot = source.inspect_store(
                scope=scope,
                include_memories=include_memories,
                memory_limit=memory_limit,
                topic=topic,
                subject=subject,
                include_retired=include_retired,
            )
        else:
            if scope is not None and scope != source.scope:
                raise ValueError(
                    f"scope {scope!r} does not match session scope {source.scope!r}"
                )
            snapshot = source.inspect_store(
                include_memories=include_memories,
                memory_limit=memory_limit,
                topic=topic,
                subject=subject,
                include_retired=include_retired,
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        try:
            self.emit(
                {
                    "ts": snapshot.captured_at,
                    "op": "snapshot",
                    "scope": snapshot.scope,
                    "elapsed_ms": round(elapsed_ms, 3),
                    "snapshot": snapshot.to_dict(),
                }
            )
        except Exception:
            with self._lock:
                self._error_count += 1
        return snapshot


def resolve_logger(
    logger: MemoryLogger | LogConfig | PathLike | None,
) -> tuple[MemoryLogger | None, bool]:
    """Normalize a user-supplied logger argument into ``(logger, owned)``.

    Existing :class:`MemoryLogger` instances are borrowed (``owned=False``) so the
    caller retains explicit close ownership. Paths and :class:`LogConfig` instances
    construct a logger owned by the receiving store or session (``owned=True``).
    """
    if logger is None:
        return None, False
    if isinstance(logger, MemoryLogger):
        return logger, False
    if isinstance(logger, (LogConfig, str, os.PathLike)):
        return MemoryLogger(logger), True
    raise TypeError(
        "logger must be a MemoryLogger, LogConfig, path-like, or None; "
        f"got {type(logger).__name__}"
    )


# ---------------------------------------------------------------------------
# Live store inspection models & read-only builders
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class MemoryEntry:
    """Read-only representation of a stored memory returned by ``dump_memories``."""

    position: int
    event_id: str
    topic: str
    subject: str
    situation: str
    action: str
    result: str
    kind: str
    outcome: str
    proof: str
    retired: bool
    superseded_by: str | None
    author: str
    origin_id: str
    lineage_id: str | None
    episode_id: str | None
    capture_reason: str | None
    valid_from: int | None
    valid_until: int | None
    text: str
    constraint: dict[str, Any] | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "position": self.position,
            "event_id": self.event_id,
            "topic": self.topic,
            "subject": self.subject,
            "situation": self.situation,
            "action": self.action,
            "result": self.result,
            "kind": self.kind,
            "outcome": self.outcome,
            "proof": self.proof,
            "retired": self.retired,
            "superseded_by": self.superseded_by,
            "author": self.author,
            "origin_id": self.origin_id,
            "lineage_id": self.lineage_id,
            "episode_id": self.episode_id,
            "capture_reason": self.capture_reason,
            "valid_from": self.valid_from,
            "valid_until": self.valid_until,
            "text": self.text,
            "constraint": self.constraint,
        }


@dataclass(frozen=True, slots=True)
class SynonymSummary:
    """Counts and sample pairs for learned term equivalences in a scope."""

    candidate_count: int
    confirmed_count: int
    withdrawn_count: int
    flagged_count: int
    sample_candidates: list[dict[str, Any]] = field(default_factory=list)
    sample_confirmed: list[dict[str, Any]] = field(default_factory=list)
    sample_flagged: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_count": self.candidate_count,
            "confirmed_count": self.confirmed_count,
            "withdrawn_count": self.withdrawn_count,
            "flagged_count": self.flagged_count,
            "sample_candidates": list(self.sample_candidates),
            "sample_confirmed": list(self.sample_confirmed),
            "sample_flagged": list(self.sample_flagged),
        }


@dataclass(frozen=True, slots=True)
class FeedbackTotals:
    """Scope-level outcome feedback counts reconstructed from SQLite."""

    helped: int
    hurt: int
    irrelevant: int
    inconclusive: int
    total: int
    helped_origins: int
    hurt_origins: int
    distinct_origins: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "helped": self.helped,
            "hurt": self.hurt,
            "irrelevant": self.irrelevant,
            "inconclusive": self.inconclusive,
            "total": self.total,
            "helped_origins": self.helped_origins,
            "hurt_origins": self.hurt_origins,
            "distinct_origins": self.distinct_origins,
        }


@dataclass(frozen=True, slots=True)
class StorageDiagnostics:
    """Publication state and on-disk sidecar sizes for a scope."""

    indexed_through: int
    publication_pending: bool
    pending_through: int
    publication_failures: int
    recovery_attempts: int
    recovery_successes: int
    recovery_failures: int
    retry_reconciliations: int
    last_error: str | None
    db_bytes: int | None
    atoms_sidecar_path: str | None
    atoms_sidecar_bytes: int | None
    semantic_sidecar_path: str | None
    semantic_sidecar_bytes: int | None
    semantic_model_id: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "indexed_through": self.indexed_through,
            "publication_pending": self.publication_pending,
            "pending_through": self.pending_through,
            "publication_failures": self.publication_failures,
            "recovery_attempts": self.recovery_attempts,
            "recovery_successes": self.recovery_successes,
            "recovery_failures": self.recovery_failures,
            "retry_reconciliations": self.retry_reconciliations,
            "last_error": self.last_error,
            "db_bytes": self.db_bytes,
            "atoms_sidecar_path": self.atoms_sidecar_path,
            "atoms_sidecar_bytes": self.atoms_sidecar_bytes,
            "semantic_sidecar_path": self.semantic_sidecar_path,
            "semantic_sidecar_bytes": self.semantic_sidecar_bytes,
            "semantic_model_id": self.semantic_model_id,
        }


@dataclass(frozen=True, slots=True)
class StoreSnapshot:
    """Point-in-time read-only snapshot of a Cortex scope."""

    scope: str
    path: str
    captured_at: str
    total_memories: int
    active_memories: int
    retired_memories: int
    by_topic: dict[str, int]
    by_subject: dict[str, int]
    by_kind: dict[str, int]
    by_outcome: dict[str, int]
    by_proof: dict[str, int]
    synonyms: SynonymSummary
    feedback: FeedbackTotals
    storage: StorageDiagnostics
    memories: list[MemoryEntry] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "scope": self.scope,
            "path": self.path,
            "captured_at": self.captured_at,
            "total_memories": self.total_memories,
            "active_memories": self.active_memories,
            "retired_memories": self.retired_memories,
            "by_topic": dict(self.by_topic),
            "by_subject": dict(self.by_subject),
            "by_kind": dict(self.by_kind),
            "by_outcome": dict(self.by_outcome),
            "by_proof": dict(self.by_proof),
            "synonyms": self.synonyms.to_dict(),
            "feedback": self.feedback.to_dict(),
            "storage": self.storage.to_dict(),
            "memories": [m.to_dict() for m in self.memories],
        }

    def format_report(self) -> str:
        """Render a concise human-readable inspection summary."""
        lines = [
            f"Cortex Store Snapshot (scope={self.scope!r}, path={self.path!r})",
            f"  Captured: {self.captured_at}",
            (
                f"  Memories: total={self.total_memories}, active={self.active_memories}, "
                f"retired={self.retired_memories}"
            ),
        ]
        if self.by_topic:
            topics = ", ".join(
                f"{k or '(untagged)'}={v}"
                for k, v in sorted(self.by_topic.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
            )
            lines.append(f"  Topics (active): {topics}")
        if self.by_subject:
            subjects = ", ".join(
                f"{k or '(untagged)'}={v}"
                for k, v in sorted(self.by_subject.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
            )
            lines.append(f"  Subjects (active): {subjects}")
        if self.by_kind:
            lines.append(
                "  Kinds (active): "
                + ", ".join(f"{k}={v}" for k, v in sorted(self.by_kind.items()))
            )
        if self.by_outcome:
            lines.append(
                "  Outcomes (active): "
                + ", ".join(f"{k}={v}" for k, v in sorted(self.by_outcome.items()))
            )
        if self.by_proof:
            lines.append(
                "  Proofs (active): "
                + ", ".join(f"{k}={v}" for k, v in sorted(self.by_proof.items()))
            )
        lines.append(
            "  Synonyms: "
            f"confirmed={self.synonyms.confirmed_count}, "
            f"candidate={self.synonyms.candidate_count}, "
            f"flagged={self.synonyms.flagged_count}, "
            f"withdrawn={self.synonyms.withdrawn_count}"
        )
        lines.append(
            "  Feedback: "
            f"total={self.feedback.total}, helped={self.feedback.helped}, "
            f"hurt={self.feedback.hurt}, irrelevant={self.feedback.irrelevant}, "
            f"inconclusive={self.feedback.inconclusive}"
        )
        lines.append(
            "  Storage: "
            f"indexed_through={self.storage.indexed_through}, "
            f"publication_pending={self.storage.publication_pending}, "
            f"retry_reconciliations={self.storage.retry_reconciliations}, "
            f"db_bytes={self.storage.db_bytes}, "
            f"atoms_bytes={self.storage.atoms_sidecar_bytes}, "
            f"sem_bytes={self.storage.semantic_sidecar_bytes}"
        )
        if self.memories:
            lines.append(f"  Sample Memories ({len(self.memories)}):")
            for mem in self.memories[:10]:
                status = " [retired]" if mem.retired else ""
                lines.append(
                    f"    #{mem.position} {mem.event_id}{status} "
                    f"[{mem.topic or '-'}/{mem.subject or '-'} "
                    f"{mem.kind}/{mem.outcome}/{mem.proof}]: {_clip_text(mem.text, 96)}"
                )
        return "\n".join(lines)


def build_memory_entries(rows: Sequence[Mapping[str, Any]]) -> list[MemoryEntry]:
    """Convert raw native dump rows into typed :class:`MemoryEntry` instances."""
    return [
        MemoryEntry(
            position=int(row["position"]),
            event_id=str(row["event_id"]),
            topic=str(row["topic"]),
            subject=str(row["subject"]),
            situation=str(row["situation"]),
            action=str(row["action"]),
            result=str(row["result"]),
            kind=str(row["kind"]),
            outcome=str(row["outcome"]),
            proof=str(row["proof"]),
            retired=bool(row["retired"]),
            superseded_by=row["superseded_by"],
            author=str(row["author"]),
            origin_id=str(row["origin_id"]),
            lineage_id=row["lineage_id"],
            episode_id=row["episode_id"],
            capture_reason=row["capture_reason"],
            valid_from=row["valid_from"],
            valid_until=row["valid_until"],
            text=str(row["text"]),
            constraint=_serialize_constraint(row["constraint"]),
        )
        for row in rows
    ]


def _summarize_synonyms(relationships: Sequence[Any]) -> SynonymSummary:
    candidates: list[dict[str, Any]] = []
    confirmed: list[dict[str, Any]] = []
    flagged: list[dict[str, Any]] = []
    candidate_count = 0
    confirmed_count = 0
    withdrawn_count = 0
    flagged_count = 0

    for rel in relationships:
        status = rel.status
        if status == "candidate":
            candidate_count += 1
            if len(candidates) < _MAX_SYNONYM_SAMPLES:
                candidates.append(
                    {"term_a": rel.term_a, "term_b": rel.term_b, "support": rel.support}
                )
        elif status == "confirmed":
            confirmed_count += 1
            if len(confirmed) < _MAX_SYNONYM_SAMPLES:
                confirmed.append(
                    {
                        "term_a": rel.term_a,
                        "term_b": rel.term_b,
                        "support": rel.support,
                        "confirmed_by_correction": rel.confirmed_by_correction,
                    }
                )
        elif status == "withdrawn":
            withdrawn_count += 1

        if rel.needs_inspection:
            flagged_count += 1
            if len(flagged) < _MAX_SYNONYM_SAMPLES:
                flagged.append(
                    {
                        "term_a": rel.term_a,
                        "term_b": rel.term_b,
                        "status": status,
                        "hurt_count": rel.hurt_count,
                        "hurt_origins": rel.hurt_origins,
                        "inspection_reason": rel.inspection_reason,
                    }
                )

    return SynonymSummary(
        candidate_count=candidate_count,
        confirmed_count=confirmed_count,
        withdrawn_count=withdrawn_count,
        flagged_count=flagged_count,
        sample_candidates=candidates,
        sample_confirmed=confirmed,
        sample_flagged=flagged,
    )


def _build_feedback_totals(summary: Any) -> FeedbackTotals:
    return FeedbackTotals(
        helped=int(summary.helped),
        hurt=int(summary.hurt),
        irrelevant=int(summary.irrelevant),
        inconclusive=int(summary.inconclusive),
        total=int(summary.total),
        helped_origins=int(summary.helped_origins),
        hurt_origins=int(summary.hurt_origins),
        distinct_origins=int(summary.distinct_origins),
    )


def _build_storage_diagnostics(
    *,
    db_path: Path,
    pub: Any | None,
    fallback_max_position: int,
    atoms_sidecar_path: str | None,
    semantic_sidecar_path: str | None,
    semantic_model_id: str | None,
) -> StorageDiagnostics:
    if pub is not None:
        indexed_through = int(pub.indexed_through)
        publication_pending = bool(pub.publication_pending)
        pending_through = int(pub.pending_through)
        publication_failures = int(pub.publication_failures)
        recovery_attempts = int(pub.recovery_attempts)
        recovery_successes = int(pub.recovery_successes)
        recovery_failures = int(pub.recovery_failures)
        retry_reconciliations = int(pub.retry_reconciliations)
        last_error = pub.last_error
    else:
        indexed_through = int(fallback_max_position)
        publication_pending = False
        pending_through = 0
        publication_failures = 0
        recovery_attempts = 0
        recovery_successes = 0
        recovery_failures = 0
        retry_reconciliations = 0
        last_error = None

    return StorageDiagnostics(
        indexed_through=indexed_through,
        publication_pending=publication_pending,
        pending_through=pending_through,
        publication_failures=publication_failures,
        recovery_attempts=recovery_attempts,
        recovery_successes=recovery_successes,
        recovery_failures=recovery_failures,
        retry_reconciliations=retry_reconciliations,
        last_error=last_error,
        db_bytes=_safe_file_size(db_path),
        atoms_sidecar_path=atoms_sidecar_path,
        atoms_sidecar_bytes=_safe_file_size(atoms_sidecar_path),
        semantic_sidecar_path=semantic_sidecar_path,
        semantic_sidecar_bytes=_safe_file_size(semantic_sidecar_path),
        semantic_model_id=semantic_model_id,
    )


def inspect_session(
    session: Session,
    *,
    include_memories: bool = False,
    memory_limit: int = 20,
    topic: str | None = None,
    subject: str | None = None,
    include_retired: bool = False,
) -> StoreSnapshot:
    """Build a strictly read-only :class:`StoreSnapshot` from an open host :class:`Session`."""
    inv = session._inner._inspect_inventory()
    rels = session._inner.list_term_equivalences(
        include_candidates=True,
        include_withdrawn=True,
    )
    fb = session._inner.feedback_summary(None)
    pub = session._inner.publication_diagnostics()
    memories = (
        build_memory_entries(
            session._inner._dump_memories(
                limit=memory_limit,
                topic=topic,
                subject=subject,
                include_retired=include_retired,
            )
        )
        if include_memories
        else []
    )
    return StoreSnapshot(
        scope=session.scope,
        path=str(session.path),
        captured_at=_utc_now_iso(),
        total_memories=int(inv["total_memories"]),
        active_memories=int(inv["active_memories"]),
        retired_memories=int(inv["retired_memories"]),
        by_topic=dict(inv["by_topic"]),
        by_subject=dict(inv["by_subject"]),
        by_kind=dict(inv["by_kind"]),
        by_outcome=dict(inv["by_outcome"]),
        by_proof=dict(inv["by_proof"]),
        synonyms=_summarize_synonyms(rels),
        feedback=_build_feedback_totals(fb),
        storage=_build_storage_diagnostics(
            db_path=session.path,
            pub=pub,
            fallback_max_position=int(inv["max_position"]),
            atoms_sidecar_path=session.sidecar_path,
            semantic_sidecar_path=session.semantic_sidecar_path,
            semantic_model_id=session.semantic_model_id,
        ),
        memories=memories,
    )


def inspect_store_path(
    path: PathLike,
    scope: str,
    *,
    include_memories: bool = False,
    memory_limit: int = 20,
    topic: str | None = None,
    subject: str | None = None,
    include_retired: bool = False,
) -> StoreSnapshot:
    """Build a strictly read-only :class:`StoreSnapshot` directly from a store file on disk."""
    db_path = Path(os.fspath(path))
    raw = _native._inspect_store_readonly(db_path, scope)
    inv = raw["inventory"]
    memories = (
        dump_store_path(
            db_path,
            scope,
            limit=memory_limit,
            topic=topic,
            subject=subject,
            include_retired=include_retired,
        )
        if include_memories
        else []
    )
    return StoreSnapshot(
        scope=scope,
        path=str(db_path),
        captured_at=_utc_now_iso(),
        total_memories=int(inv["total_memories"]),
        active_memories=int(inv["active_memories"]),
        retired_memories=int(inv["retired_memories"]),
        by_topic=dict(inv["by_topic"]),
        by_subject=dict(inv["by_subject"]),
        by_kind=dict(inv["by_kind"]),
        by_outcome=dict(inv["by_outcome"]),
        by_proof=dict(inv["by_proof"]),
        synonyms=_summarize_synonyms(raw["synonyms"]),
        feedback=_build_feedback_totals(raw["feedback"]),
        storage=_build_storage_diagnostics(
            db_path=db_path,
            pub=raw["publication"],
            fallback_max_position=int(inv["max_position"]),
            atoms_sidecar_path=raw["atoms_sidecar_path"],
            semantic_sidecar_path=raw["semantic_sidecar_path"],
            semantic_model_id=None,
        ),
        memories=memories,
    )


def dump_store_path(
    path: PathLike,
    scope: str,
    *,
    limit: int | None = 50,
    topic: str | None = None,
    subject: str | None = None,
    include_retired: bool = False,
) -> list[MemoryEntry]:
    """Read-only dump of recent or filtered memories directly from a store file on disk."""
    rows = _native._dump_memories_readonly(
        Path(os.fspath(path)),
        scope,
        limit=limit,
        topic=topic,
        subject=subject,
        include_retired=include_retired,
    )
    return build_memory_entries(rows)


# ---------------------------------------------------------------------------
# Log summarization & debugging report
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class OpLatencyStats:
    """Call volume, error count, and latency percentiles for one operation type."""

    op: str
    count: int
    errors: int
    p50_ms: float
    p95_ms: float
    max_ms: float
    mean_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "op": self.op,
            "count": self.count,
            "errors": self.errors,
            "p50_ms": self.p50_ms,
            "p95_ms": self.p95_ms,
            "max_ms": self.max_ms,
            "mean_ms": self.mean_ms,
        }


@dataclass(frozen=True, slots=True)
class SlowFetchEntry:
    """Summary of a slow ``fetch`` call captured in the log."""

    ts: str
    scope: str
    elapsed_ms: float
    query_text: str
    topic: str | None
    subject: str | None
    status: str
    hit_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "ts": self.ts,
            "scope": self.scope,
            "elapsed_ms": self.elapsed_ms,
            "query_text": self.query_text,
            "topic": self.topic,
            "subject": self.subject,
            "status": self.status,
            "hit_count": self.hit_count,
        }


@dataclass(frozen=True, slots=True)
class FetchWarningExample:
    """Example ``fetch`` event with a conflict or ``opposite_action`` warning."""

    ts: str
    scope: str
    query_text: str
    topic: str | None
    subject: str | None
    status: str
    hit_ids: list[str]
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ts": self.ts,
            "scope": self.scope,
            "query_text": self.query_text,
            "topic": self.topic,
            "subject": self.subject,
            "status": self.status,
            "hit_ids": list(self.hit_ids),
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True, slots=True)
class HurtFeedbackEntry:
    """Logged ``record_feedback`` entry with a ``hurt`` verdict."""

    ts: str
    scope: str
    decision_id: str
    memory_event_id: str
    outcome_event_id: str
    note: str | None
    flagged_terms: list[tuple[str, str]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ts": self.ts,
            "scope": self.scope,
            "decision_id": self.decision_id,
            "memory_event_id": self.memory_event_id,
            "outcome_event_id": self.outcome_event_id,
            "note": self.note,
            "flagged_terms": [list(p) for p in self.flagged_terms],
        }


@dataclass(frozen=True, slots=True)
class LearnedSynonymEvent:
    """Logged synonym learning or inspection-flag event produced during feedback."""

    ts: str
    scope: str
    action: str
    term_a: str | None
    term_b: str | None
    support: int | None
    reason: str | None
    flagged_terms: list[tuple[str, str]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ts": self.ts,
            "scope": self.scope,
            "action": self.action,
            "term_a": self.term_a,
            "term_b": self.term_b,
            "support": self.support,
            "reason": self.reason,
            "flagged_terms": [list(p) for p in self.flagged_terms],
        }


@dataclass(frozen=True, slots=True)
class LogSummary:
    """Aggregated debugging diagnostics derived from a Cortex JSONL event log."""

    path: str | None
    total_lines: int
    parsed_events: int
    malformed_lines: int
    ops: dict[str, OpLatencyStats]
    total_fetches: int
    fetch_hits: int
    fetch_no_match: int
    fetch_miss_rate: float
    semantic_fetches: int
    synonym_fetches: int
    top_missed_queries: list[tuple[str, int]]
    conflict_count: int
    conflict_examples: list[FetchWarningExample]
    opposite_action_count: int
    opposite_action_examples: list[FetchWarningExample]
    write_dispositions: dict[str, int]
    top_skip_reasons: list[tuple[str, int]]
    feedback_verdicts: dict[str, int]
    hurt_feedback: list[HurtFeedbackEntry]
    learned_synonyms: list[LearnedSynonymEvent]
    flagged_synonyms: list[LearnedSynonymEvent]
    top_slow_fetches: list[SlowFetchEntry]
    latest_snapshot: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "total_lines": self.total_lines,
            "parsed_events": self.parsed_events,
            "malformed_lines": self.malformed_lines,
            "ops": {name: stat.to_dict() for name, stat in self.ops.items()},
            "total_fetches": self.total_fetches,
            "fetch_hits": self.fetch_hits,
            "fetch_no_match": self.fetch_no_match,
            "fetch_miss_rate": self.fetch_miss_rate,
            "semantic_fetches": self.semantic_fetches,
            "synonym_fetches": self.synonym_fetches,
            "top_missed_queries": [[q, c] for q, c in self.top_missed_queries],
            "conflict_count": self.conflict_count,
            "conflict_examples": [ex.to_dict() for ex in self.conflict_examples],
            "opposite_action_count": self.opposite_action_count,
            "opposite_action_examples": [ex.to_dict() for ex in self.opposite_action_examples],
            "write_dispositions": dict(self.write_dispositions),
            "top_skip_reasons": [[r, c] for r, c in self.top_skip_reasons],
            "feedback_verdicts": dict(self.feedback_verdicts),
            "hurt_feedback": [h.to_dict() for h in self.hurt_feedback],
            "learned_synonyms": [s.to_dict() for s in self.learned_synonyms],
            "flagged_synonyms": [s.to_dict() for s in self.flagged_synonyms],
            "top_slow_fetches": [s.to_dict() for s in self.top_slow_fetches],
            "latest_snapshot": self.latest_snapshot,
        }

    def format_report(self) -> str:
        """Render a human-readable diagnostic report highlighting areas to improve."""
        lines: list[str] = []
        source_label = self.path if self.path is not None else "<in-memory>"
        lines.append(f"=== Cortex Log Summary: {source_label} ===")
        lines.append(
            f"Events: {self.parsed_events} parsed "
            f"(lines={self.total_lines}, malformed={self.malformed_lines})"
        )

        lines.append("")
        lines.append("Operations & Latency (ms):")
        if not self.ops:
            lines.append("  (none)")
        else:
            lines.append(
                f"  {'op':<18} {'count':>6} {'err':>5} {'p50':>8} {'p95':>8} {'max':>8}"
            )
            for name in sorted(self.ops):
                s = self.ops[name]
                lines.append(
                    f"  {s.op:<18} {s.count:>6} {s.errors:>5} "
                    f"{s.p50_ms:>8.3f} {s.p95_ms:>8.3f} {s.max_ms:>8.3f}"
                )

        lines.append("")
        miss_pct = self.fetch_miss_rate * 100.0
        lines.append("Fetch Quality:")
        lines.append(
            f"  total={self.total_fetches}, hits={self.fetch_hits}, "
            f"no_match={self.fetch_no_match} ({miss_pct:.1f}% miss rate), "
            f"semantic_hits={self.semantic_fetches}, synonym_expanded={self.synonym_fetches}"
        )
        if self.top_missed_queries:
            lines.append("  Top missed queries:")
            for query_label, count in self.top_missed_queries:
                lines.append(f"    [{count}x] {query_label}")

        lines.append("")
        lines.append("Warnings & Conflicts:")
        lines.append(
            f"  conflicts={self.conflict_count}, opposite_action={self.opposite_action_count}"
        )
        if self.conflict_examples:
            lines.append("  Conflict examples:")
            for ex in self.conflict_examples:
                ctx = _format_query_label(ex.query_text, ex.topic, ex.subject)
                lines.append(f"    - {ctx} -> status={ex.status} hits={ex.hit_ids}")
        if self.opposite_action_examples:
            lines.append("  Opposite-action examples:")
            for ex in self.opposite_action_examples:
                ctx = _format_query_label(ex.query_text, ex.topic, ex.subject)
                reasons = "; ".join(ex.warnings) if ex.warnings else "opposite_action"
                lines.append(f"    - {ctx} -> hits={ex.hit_ids} ({reasons})")

        lines.append("")
        lines.append("Write Admission:")
        wd = self.write_dispositions
        lines.append(
            f"  saved={wd.get('saved', 0)}, "
            f"saved_unverified={wd.get('saved_unverified', 0)}, "
            f"skipped={wd.get('skipped', 0)}, "
            f"suppressed={wd.get('suppressed', 0)}, "
            f"errors={wd.get('error', 0)}"
        )
        if self.top_skip_reasons:
            lines.append("  Top skip/suppress reasons:")
            for reason, count in self.top_skip_reasons:
                lines.append(f"    [{count}x] {reason}")

        lines.append("")
        lines.append("Feedback & Synonym Learning:")
        fv = self.feedback_verdicts
        lines.append(
            f"  helped={fv.get('helped', 0)}, hurt={fv.get('hurt', 0)}, "
            f"irrelevant={fv.get('irrelevant', 0)}, inconclusive={fv.get('inconclusive', 0)}, "
            f"errors={fv.get('error', 0)}"
        )
        if self.hurt_feedback:
            lines.append("  Hurt feedback entries:")
            for h in self.hurt_feedback:
                note = f" note={h.note!r}" if h.note else ""
                flagged = (
                    f" flagged={[f'{a}=={b}' for a, b in h.flagged_terms]}"
                    if h.flagged_terms
                    else ""
                )
                lines.append(
                    f"    - decision={h.decision_id} memory={h.memory_event_id} "
                    f"outcome={h.outcome_event_id}{note}{flagged}"
                )
        if self.learned_synonyms:
            lines.append("  Learned/confirmed synonyms:")
            for syn in self.learned_synonyms:
                sup = f" support={syn.support}" if syn.support is not None else ""
                lines.append(
                    f"    - [{syn.action}] {syn.term_a} <-> {syn.term_b}{sup}"
                )
        if self.flagged_synonyms:
            lines.append("  Flagged synonyms needing inspection:")
            for syn in self.flagged_synonyms:
                pairs = ", ".join(f"{a} <-> {b}" for a, b in syn.flagged_terms) or (
                    f"{syn.term_a} <-> {syn.term_b}"
                )
                lines.append(f"    - {pairs}")

        lines.append("")
        lines.append("Slowest Fetches:")
        if not self.top_slow_fetches:
            lines.append("  (none)")
        else:
            for slow in self.top_slow_fetches:
                ctx = _format_query_label(slow.query_text, slow.topic, slow.subject)
                lines.append(
                    f"  {slow.elapsed_ms:>8.3f} ms | {slow.status:<10} "
                    f"hits={slow.hit_count} | {ctx}"
                )

        if self.latest_snapshot is not None:
            snap = self.latest_snapshot
            storage = snap.get("storage") if isinstance(snap.get("storage"), Mapping) else {}
            syns = snap.get("synonyms") if isinstance(snap.get("synonyms"), Mapping) else {}
            lines.append("")
            lines.append("Latest Store Snapshot:")
            lines.append(
                f"  scope={snap.get('scope')!r} "
                f"active={snap.get('active_memories')} retired={snap.get('retired_memories')} "
                f"synonyms(confirmed={syns.get('confirmed_count')}, "
                f"candidate={syns.get('candidate_count')}, "
                f"flagged={syns.get('flagged_count')}) "
                f"indexed_through={storage.get('indexed_through')} "
                f"pending={storage.get('publication_pending')}"
            )

        return "\n".join(lines)


def _format_query_label(text: str, topic: str | None, subject: str | None) -> str:
    tags: list[str] = []
    if topic:
        tags.append(f"topic={topic}")
    if subject:
        tags.append(f"subject={subject}")
    prefix = f"[{' '.join(tags)}] " if tags else ""
    clipped = _clip_text(text, 80) or ""
    return f"{prefix}{clipped!r}"


def _parse_term_pairs(raw: Any) -> list[tuple[str, str]]:
    if not isinstance(raw, list):
        return []
    pairs: list[tuple[str, str]] = []
    for item in raw:
        if isinstance(item, (list, tuple)) and len(item) == 2:
            pairs.append((str(item[0]), str(item[1])))
    return pairs


class _LogAggregator:
    """Stateful single-pass aggregator for Cortex JSONL event dictionaries."""

    def __init__(self, *, path: str | None, top_k: int, max_examples: int) -> None:
        self._path = path
        self._top_k = max(1, top_k)
        self._max_examples = max(1, max_examples)

        self.total_lines = 0
        self.parsed_events = 0
        self.malformed_lines = 0

        self._op_latencies: dict[str, list[float]] = {}
        self._op_counts: Counter[str] = Counter()
        self._op_errors: Counter[str] = Counter()

        self._total_fetches = 0
        self._fetch_hits = 0
        self._fetch_no_match = 0
        self._semantic_fetches = 0
        self._synonym_fetches = 0
        self._missed_queries: Counter[str] = Counter()

        self._conflict_count = 0
        self._conflict_examples: list[FetchWarningExample] = []
        self._opposite_action_count = 0
        self._opposite_action_examples: list[FetchWarningExample] = []
        self._all_fetches: list[SlowFetchEntry] = []

        self._write_dispositions: Counter[str] = Counter()
        self._skip_reasons: Counter[str] = Counter()

        self._feedback_verdicts: Counter[str] = Counter()
        self._hurt_feedback: list[HurtFeedbackEntry] = []
        self._learned_synonyms: list[LearnedSynonymEvent] = []
        self._flagged_synonyms: list[LearnedSynonymEvent] = []

        self._latest_snapshot: dict[str, Any] | None = None

    def consume(self, event: Mapping[str, Any]) -> None:
        op_raw = event.get("op")
        if not isinstance(op_raw, str) or not op_raw:
            self.malformed_lines += 1
            return
        self.parsed_events += 1
        op = op_raw
        self._op_counts[op] += 1

        has_error = isinstance(event.get("error"), Mapping)
        if has_error:
            self._op_errors[op] += 1

        elapsed_raw = event.get("elapsed_ms")
        elapsed_ms = float(elapsed_raw) if isinstance(elapsed_raw, (int, float)) else 0.0
        self._op_latencies.setdefault(op, []).append(elapsed_ms)

        if op == "fetch":
            self._consume_fetch(event, elapsed_ms)
        elif op in ("remember", "write", "write_batch"):
            self._consume_write(event, has_error)
        elif op == "record_feedback":
            self._consume_feedback(event, has_error)
        elif op == "snapshot":
            snap = event.get("snapshot")
            if isinstance(snap, Mapping):
                self._latest_snapshot = dict(snap)

    def _consume_fetch(self, event: Mapping[str, Any], elapsed_ms: float) -> None:
        req = event.get("request")
        resp = event.get("response")
        req_map = req if isinstance(req, Mapping) else {}
        resp_map = resp if isinstance(resp, Mapping) else None

        ts = str(event.get("ts") or "")
        scope = str(event.get("scope") or "")
        query_text = str(req_map.get("text") or "")
        topic = req_map.get("topic") if isinstance(req_map.get("topic"), str) else None
        subject = req_map.get("subject") if isinstance(req_map.get("subject"), str) else None

        self._total_fetches += 1
        if resp_map is None:
            return

        status = str(resp_map.get("status") or "")
        hits_raw = resp_map.get("hits")
        hits = hits_raw if isinstance(hits_raw, list) else []
        hit_count = int(resp_map.get("hit_count", len(hits)))

        if status == "no_match":
            self._fetch_no_match += 1
            self._missed_queries[_format_query_label(query_text, topic, subject)] += 1
        else:
            self._fetch_hits += 1

        if resp_map.get("semantic_fired") is True:
            self._semantic_fetches += 1
        if resp_map.get("synonym_expansion_fired") is True:
            self._synonym_fetches += 1

        hit_ids = [
            str(h.get("event_id"))
            for h in hits
            if isinstance(h, Mapping) and h.get("event_id") is not None
        ]
        hit_warnings: list[str] = []
        for h in hits:
            if not isinstance(h, Mapping):
                continue
            reason = h.get("verify_reason")
            warning = h.get("warning")
            if isinstance(reason, str) and reason:
                hit_warnings.append(f"{h.get('event_id')}: {reason}")
            elif isinstance(warning, str) and warning:
                hit_warnings.append(f"{h.get('event_id')}: {warning}")

        is_conflict = bool(resp_map.get("conflict")) or status == "conflicted"
        if is_conflict:
            self._conflict_count += 1
            if len(self._conflict_examples) < self._max_examples:
                self._conflict_examples.append(
                    FetchWarningExample(
                        ts=ts,
                        scope=scope,
                        query_text=query_text,
                        topic=topic,
                        subject=subject,
                        status=status,
                        hit_ids=hit_ids,
                        warnings=hit_warnings,
                    )
                )

        is_opposite = bool(resp_map.get("opposite_action")) or any(
            isinstance(h, Mapping) and (h.get("opposite_action") or h.get("warning") == "opposite_action")
            for h in hits
        )
        if is_opposite:
            self._opposite_action_count += 1
            if len(self._opposite_action_examples) < self._max_examples:
                self._opposite_action_examples.append(
                    FetchWarningExample(
                        ts=ts,
                        scope=scope,
                        query_text=query_text,
                        topic=topic,
                        subject=subject,
                        status=status,
                        hit_ids=hit_ids,
                        warnings=hit_warnings,
                    )
                )

        self._all_fetches.append(
            SlowFetchEntry(
                ts=ts,
                scope=scope,
                elapsed_ms=elapsed_ms,
                query_text=query_text,
                topic=topic,
                subject=subject,
                status=status,
                hit_count=hit_count,
            )
        )

    def _consume_write(self, event: Mapping[str, Any], has_error: bool) -> None:
        if has_error:
            self._write_dispositions["error"] += 1
            return
        outcome = event.get("outcome")
        if not isinstance(outcome, Mapping):
            return
        disposition = str(outcome.get("disposition") or "saved")
        self._write_dispositions[disposition] += 1
        if disposition in ("skipped", "suppressed"):
            reason = outcome.get("reason")
            if isinstance(reason, str) and reason:
                self._skip_reasons[reason] += 1

    def _consume_feedback(self, event: Mapping[str, Any], has_error: bool) -> None:
        if has_error:
            self._feedback_verdicts["error"] += 1
            return
        req = event.get("request")
        outcome = event.get("outcome")
        req_map = req if isinstance(req, Mapping) else {}
        out_map = outcome if isinstance(outcome, Mapping) else {}

        ts = str(event.get("ts") or "")
        scope = str(event.get("scope") or "")
        verdict = str(out_map.get("verdict") or req_map.get("verdict") or "")
        if verdict:
            self._feedback_verdicts[verdict] += 1

        tl = out_map.get("term_learning")
        tl_map = tl if isinstance(tl, Mapping) else None
        flagged_pairs = _parse_term_pairs(tl_map.get("flagged_terms")) if tl_map is not None else []

        if verdict == "hurt":
            note_val = req_map.get("note")
            self._hurt_feedback.append(
                HurtFeedbackEntry(
                    ts=ts,
                    scope=scope,
                    decision_id=str(req_map.get("decision_id") or ""),
                    memory_event_id=str(req_map.get("memory_event_id") or ""),
                    outcome_event_id=str(req_map.get("outcome_event_id") or ""),
                    note=note_val if isinstance(note_val, str) else None,
                    flagged_terms=flagged_pairs,
                )
            )

        if tl_map is not None:
            action = str(tl_map.get("action") or "")
            if action in ("candidate", "confirmed", "flagged"):
                syn_event = LearnedSynonymEvent(
                    ts=ts,
                    scope=scope,
                    action=action,
                    term_a=tl_map.get("term_a") if isinstance(tl_map.get("term_a"), str) else None,
                    term_b=tl_map.get("term_b") if isinstance(tl_map.get("term_b"), str) else None,
                    support=int(tl_map["support"]) if isinstance(tl_map.get("support"), int) else None,
                    reason=tl_map.get("reason") if isinstance(tl_map.get("reason"), str) else None,
                    flagged_terms=flagged_pairs,
                )
                if action == "flagged":
                    self._flagged_synonyms.append(syn_event)
                else:
                    self._learned_synonyms.append(syn_event)

    def build(self) -> LogSummary:
        ops: dict[str, OpLatencyStats] = {}
        for op_name, count in self._op_counts.items():
            latencies = sorted(self._op_latencies.get(op_name, []))
            mean_ms = (sum(latencies) / len(latencies)) if latencies else 0.0
            ops[op_name] = OpLatencyStats(
                op=op_name,
                count=count,
                errors=self._op_errors.get(op_name, 0),
                p50_ms=round(_percentile(latencies, 50.0), 3),
                p95_ms=round(_percentile(latencies, 95.0), 3),
                max_ms=round(latencies[-1], 3) if latencies else 0.0,
                mean_ms=round(mean_ms, 3),
            )

        miss_rate = (
            self._fetch_no_match / self._total_fetches if self._total_fetches > 0 else 0.0
        )
        slow_fetches = sorted(
            self._all_fetches,
            key=lambda entry: entry.elapsed_ms,
            reverse=True,
        )[: self._top_k]

        write_dispositions = {
            "saved": self._write_dispositions.get("saved", 0),
            "saved_unverified": self._write_dispositions.get("saved_unverified", 0),
            "skipped": self._write_dispositions.get("skipped", 0),
            "suppressed": self._write_dispositions.get("suppressed", 0),
            "error": self._write_dispositions.get("error", 0),
        }
        for key, value in self._write_dispositions.items():
            if key not in write_dispositions:
                write_dispositions[key] = value

        feedback_verdicts = {
            "helped": self._feedback_verdicts.get("helped", 0),
            "hurt": self._feedback_verdicts.get("hurt", 0),
            "irrelevant": self._feedback_verdicts.get("irrelevant", 0),
            "inconclusive": self._feedback_verdicts.get("inconclusive", 0),
            "error": self._feedback_verdicts.get("error", 0),
        }

        return LogSummary(
            path=self._path,
            total_lines=self.total_lines,
            parsed_events=self.parsed_events,
            malformed_lines=self.malformed_lines,
            ops=ops,
            total_fetches=self._total_fetches,
            fetch_hits=self._fetch_hits,
            fetch_no_match=self._fetch_no_match,
            fetch_miss_rate=round(miss_rate, 4),
            semantic_fetches=self._semantic_fetches,
            synonym_fetches=self._synonym_fetches,
            top_missed_queries=self._missed_queries.most_common(self._top_k),
            conflict_count=self._conflict_count,
            conflict_examples=self._conflict_examples,
            opposite_action_count=self._opposite_action_count,
            opposite_action_examples=self._opposite_action_examples,
            write_dispositions=write_dispositions,
            top_skip_reasons=self._skip_reasons.most_common(self._top_k),
            feedback_verdicts=feedback_verdicts,
            hurt_feedback=self._hurt_feedback,
            learned_synonyms=self._learned_synonyms,
            flagged_synonyms=self._flagged_synonyms,
            top_slow_fetches=slow_fetches,
            latest_snapshot=self._latest_snapshot,
        )


def summarize_events(
    events: Iterable[Mapping[str, Any]],
    *,
    top_k: int = 10,
    max_examples: int = 5,
) -> LogSummary:
    """Summarize an in-memory iterable of structured event dictionaries."""
    agg = _LogAggregator(path=None, top_k=top_k, max_examples=max_examples)
    for event in events:
        agg.total_lines += 1
        if isinstance(event, Mapping):
            agg.consume(event)
        else:
            agg.malformed_lines += 1
    return agg.build()


def summarize_log(
    path: PathLike,
    *,
    top_k: int = 10,
    max_examples: int = 5,
) -> LogSummary:
    """Read a JSONL log file and return a structured :class:`LogSummary`.

    Malformed, truncated, or non-object lines are counted in ``malformed_lines``
    and skipped without raising.
    """
    log_path = Path(os.fspath(path))
    agg = _LogAggregator(path=str(log_path), top_k=top_k, max_examples=max_examples)
    with log_path.open("r", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            stripped = raw_line.strip()
            if not stripped:
                continue
            agg.total_lines += 1
            try:
                parsed = json.loads(stripped)
            except ValueError:
                agg.malformed_lines += 1
                continue
            if not isinstance(parsed, dict):
                agg.malformed_lines += 1
                continue
            agg.consume(parsed)
    return agg.build()


__all__ = [
    "FeedbackTotals",
    "FetchWarningExample",
    "HurtFeedbackEntry",
    "LearnedSynonymEvent",
    "LogConfig",
    "LogSummary",
    "MemoryEntry",
    "MemoryLogger",
    "OpLatencyStats",
    "SlowFetchEntry",
    "StorageDiagnostics",
    "StoreSnapshot",
    "SynonymSummary",
    "summarize_events",
    "summarize_log",
]
