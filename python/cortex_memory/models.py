"""Typed enums and native record models exposed by Cortex."""

from __future__ import annotations

from enum import Enum

from ._native import (
    AutoTermOutcome,
    ConstraintRecord,
    Direction,
    Event,
    FeedbackRecord,
    FeedbackSummary,
    FetchHit,
    FetchResponse,
    NumericConstraint,
    PartBreakdown,
    PublicationDiagnostics,
    RememberDecision,
    RetrievalAttribution,
    SearchHit,
    TermEvidence,
    TermException,
    TermRelationship,
)


class _StrEnum(str, Enum):
    """Python 3.10+ compatible string enum whose members compare equal to strings."""

    def __str__(self) -> str:
        return self.value


class MemoryKind(_StrEnum):
    """Classification of a memory event."""

    OBSERVATION = "observation"
    FACT = "fact"
    EXPERIENCE = "experience"
    RULE = "rule"
    EXCEPTION = "exception"
    QUESTION = "question"
    NOTE = "note"


class Outcome(_StrEnum):
    """Observed outcome recorded on a memory event."""

    UNKNOWN = "unknown"
    WORKED = "worked"
    FAILED = "failed"
    PARTIAL = "partial"


class ProofLevel(_StrEnum):
    """Trust and verification level of a memory event."""

    UNVERIFIED = "unverified"
    DIRECT_OBSERVATION = "direct_observation"
    MULTI_SOURCE = "multi_source"
    VERIFIED = "verified"


class CaptureReason(_StrEnum):
    """Host-supplied admission reason for :meth:`Session.remember`."""

    SUCCESSFUL_PROCEDURE = "successful_procedure"
    FAILED_ACTION = "failed_action"
    CORRECTION = "correction"
    EXCEPTION = "exception"
    CHANGED_FACT = "changed_fact"
    USER_INSTRUCTION = "user_instruction"
    INDEPENDENT_CONFIRMATION = "independent_confirmation"
    REPEATED_OBSERVATION = "repeated_observation"
    INTERMEDIATE_NAVIGATION = "intermediate_navigation"
    ROUTINE_TELEMETRY = "routine_telemetry"
    UNSUPPORTED_GUESS = "unsupported_guess"
    SPECULATIVE_NOTE = "speculative_note"


class RememberDisposition(_StrEnum):
    """Admission disposition returned in :attr:`RememberDecision.disposition`."""

    SAVED = "saved"
    SUPPRESSED = "suppressed"
    SKIPPED = "skipped"
    SAVED_UNVERIFIED = "saved_unverified"


class FeedbackVerdict(_StrEnum):
    """Outcome verdict passed to :meth:`Session.record_feedback`."""

    HELPED = "helped"
    HURT = "hurt"
    IRRELEVANT = "irrelevant"
    INCONCLUSIVE = "inconclusive"


class FetchStatus(_StrEnum):
    """Top-level result status returned in :attr:`FetchResponse.status`."""

    MATCHED = "matched"
    CONFLICTED = "conflicted"
    NO_MATCH = "no_match"


class MatchTier(_StrEnum):
    """Confidence tier of an individual :class:`FetchHit`."""

    WEAK = "weak"
    PARTIAL = "partial"
    STRONG = "strong"


class MatchKind(_StrEnum):
    """Retrieval lane that produced a :class:`FetchHit`."""

    LEXICAL = "lexical"
    SEMANTIC = "semantic"


class SemanticScoring(_StrEnum):
    """Semantic scoring mode for :meth:`Session.fetch`."""

    HAMMING = "hamming"
    ASYMMETRIC = "asymmetric"


class Polarity(_StrEnum):
    """Directive polarity on a :class:`ConstraintRecord`."""

    DO = "do"
    DO_NOT = "do_not"


class ComparisonOp(_StrEnum):
    """Numeric comparison operator on a :class:`NumericConstraint`."""

    EQ = "="
    NE = "!="
    LT = "<"
    LE = "<="
    GT = ">"
    GE = ">="


class ConstraintSource(_StrEnum):
    """Origin of a :class:`ConstraintRecord`."""

    HOST = "host"
    EXTRACTED = "extracted"


class TermEvidenceSource(_StrEnum):
    """Evidence type supporting a learned term equivalence."""

    OUTCOME = "outcome"
    CORRECTION = "correction"


class TermRelationshipStatus(_StrEnum):
    """Lifecycle status of a scoped :class:`TermRelationship`."""

    CANDIDATE = "candidate"
    CONFIRMED = "confirmed"
    WITHDRAWN = "withdrawn"


__all__ = [
    "AutoTermOutcome",
    "CaptureReason",
    "ComparisonOp",
    "ConstraintRecord",
    "ConstraintSource",
    "Direction",
    "Event",
    "FeedbackRecord",
    "FeedbackSummary",
    "FeedbackVerdict",
    "FetchHit",
    "FetchResponse",
    "FetchStatus",
    "MatchKind",
    "MatchTier",
    "MemoryKind",
    "NumericConstraint",
    "Outcome",
    "PartBreakdown",
    "Polarity",
    "ProofLevel",
    "PublicationDiagnostics",
    "RememberDecision",
    "RememberDisposition",
    "RetrievalAttribution",
    "SearchHit",
    "SemanticScoring",
    "TermEvidence",
    "TermEvidenceSource",
    "TermException",
    "TermRelationship",
    "TermRelationshipStatus",
]
