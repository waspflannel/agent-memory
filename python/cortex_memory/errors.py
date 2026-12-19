"""Public exception hierarchy for Cortex.

Each concrete error class also inherits from the standard Python exception type
(`ValueError` or `RuntimeError`) so callers can catch either the typed Cortex
exception or standard built-in exceptions.
"""

from __future__ import annotations


class CortexError(Exception):
    """Base exception for all Cortex memory framework errors."""


class ValidationError(CortexError, ValueError):
    """Raised when an input fails validation or violates journal invariants.

    Examples include invalid slugs, ungrounded untrusted writes, reused event IDs,
    unknown supersession targets, concurrent supersession races, and conflicting
    outcome feedback.
    """


class StorageError(CortexError, RuntimeError):
    """Raised when SQLite storage, sidecar I/O, or writer IPC fails."""


class SessionClosedError(CortexError, RuntimeError):
    """Raised when an operation is attempted on a closed store, session, or server."""


class PublicationPendingError(CortexError, RuntimeError):
    """Raised when a write durably committed to SQLite, but post-commit index
    publication and immediate tail reconciliation failed.

    The journal commit succeeded and can be reconciled explicitly via
    ``reconcile_publication()`` or safely retried idempotently.

    Attributes:
        scope: Scope name of the committed write(s).
        positions: Durably committed journal positions.
        event_ids: Durably committed event identifiers.
        detail: Diagnostic detail describing the publication failure.
        status: Always ``"committed_publication_pending"``.
        committed: Always ``True``.
        published: Always ``False``.
    """

    scope: str
    positions: list[int]
    event_ids: list[str]
    detail: str
    status: str
    committed: bool
    published: bool


__all__ = [
    "CortexError",
    "PublicationPendingError",
    "SessionClosedError",
    "StorageError",
    "ValidationError",
]
