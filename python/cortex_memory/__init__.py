"""Cortex: a local, scoped binary memory journal and hybrid retrieval framework.

Quick start::

    from cortex_memory import CaptureReason, Cortex, FeedbackVerdict, MemoryKind, Outcome

    with Cortex("memory.sqlite", default_scope="app") as store:
        with store.session("agent-host") as session:
            decision = session.remember(
                "evt-1",
                "cortex build fails with missing openssl headers; install libssl-dev so cargo compile succeeds",
                episode_id="ep-1",
                capture_reason=CaptureReason.SUCCESSFUL_PROCEDURE,
                topic="build",
                subject="cortex",
                situation="missing openssl headers",
                action="install libssl-dev",
                result="cargo compile succeeds",
                kind=MemoryKind.EXPERIENCE,
                outcome=Outcome.WORKED,
            )
            response = session.fetch("missing openssl headers", topic="build", subject="cortex")
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version as _pkg_version

from . import _native
from .bench import (
    benchmark_fetch,
    benchmark_fetch_modes,
    benchmark_gear1,
    reset_write_profile,
    set_write_profiling,
    write_profile_snapshot,
)
from .errors import (
    CortexError,
    PublicationPendingError,
    SessionClosedError,
    StorageError,
    ValidationError,
)
from .logging import (
    FeedbackTotals,
    FetchWarningExample,
    HurtFeedbackEntry,
    LearnedSynonymEvent,
    LogConfig,
    LogSummary,
    MemoryEntry,
    MemoryLogger,
    OpLatencyStats,
    SlowFetchEntry,
    StorageDiagnostics,
    StoreSnapshot,
    SynonymSummary,
    summarize_events,
    summarize_log,
)
from .models import (
    AutoTermOutcome,
    CaptureReason,
    ComparisonOp,
    ConstraintRecord,
    ConstraintSource,
    Direction,
    Event,
    FeedbackRecord,
    FeedbackSummary,
    FeedbackVerdict,
    FetchHit,
    FetchResponse,
    FetchStatus,
    MatchKind,
    MatchTier,
    MemoryKind,
    NumericConstraint,
    Outcome,
    PartBreakdown,
    Polarity,
    ProofLevel,
    PublicationDiagnostics,
    RememberDecision,
    RememberDisposition,
    RetrievalAttribution,
    SearchHit,
    SemanticScoring,
    TermEvidence,
    TermEvidenceSource,
    TermException,
    TermRelationship,
    TermRelationshipStatus,
)
from .server import WriterServer
from .session import LlmSession, Session
from .store import Cortex, MemoryStore

# Wire the Python exception hierarchy into the compiled Rust extension so every
# native error raises a typed CortexError (while remaining ValueError/RuntimeError).
_native._register_exceptions(
    ValidationError,
    StorageError,
    PublicationPendingError,
    SessionClosedError,
)

# Keep internal verification hooks importable for existing probes without polluting __all__.
_set_publication_fault_injection = _native._set_publication_fault_injection
_clear_publication_fault_injection = _native._clear_publication_fault_injection

try:
    __version__ = _pkg_version("cortex-memory")
except PackageNotFoundError:
    __version__ = "0.1.0"

__all__ = [
    "__version__",
    # Store, sessions, and multi-process writer server
    "Cortex",
    "MemoryStore",
    "Session",
    "LlmSession",
    "WriterServer",
    # Exceptions
    "CortexError",
    "ValidationError",
    "StorageError",
    "SessionClosedError",
    "PublicationPendingError",
    # Typed enums
    "MemoryKind",
    "Outcome",
    "ProofLevel",
    "CaptureReason",
    "RememberDisposition",
    "FeedbackVerdict",
    "FetchStatus",
    "MatchTier",
    "MatchKind",
    "SemanticScoring",
    "Polarity",
    "ComparisonOp",
    "ConstraintSource",
    "TermEvidenceSource",
    "TermRelationshipStatus",
    # Native record models
    "Event",
    "SearchHit",
    "PartBreakdown",
    "FetchHit",
    "FetchResponse",
    "RememberDecision",
    "FeedbackRecord",
    "FeedbackSummary",
    "ConstraintRecord",
    "Direction",
    "NumericConstraint",
    "TermRelationship",
    "TermEvidence",
    "TermException",
    "RetrievalAttribution",
    "AutoTermOutcome",
    "PublicationDiagnostics",
    # Benchmarks and write profiling
    "benchmark_gear1",
    "benchmark_fetch",
    "benchmark_fetch_modes",
    "set_write_profiling",
    "reset_write_profile",
    "write_profile_snapshot",
    # Structured logging, store inspection, and debugging reports
    "LogConfig",
    "MemoryLogger",
    "StoreSnapshot",
    "MemoryEntry",
    "SynonymSummary",
    "FeedbackTotals",
    "StorageDiagnostics",
    "LogSummary",
    "OpLatencyStats",
    "SlowFetchEntry",
    "FetchWarningExample",
    "HurtFeedbackEntry",
    "LearnedSynonymEvent",
    "summarize_log",
    "summarize_events",
]
