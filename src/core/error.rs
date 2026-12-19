//! Error types and commit outcome classifications for Cortex operations.

use crate::core::compiler::ValidationError;

/// Explicit three-way outcome classification for durable write operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CommitOutcomeStatus {
    /// Rejected before SQLite commit; zero rows were persisted.
    RejectedBeforeCommit,
    /// Durably committed to SQLite and published/reconciled into the scope index.
    CommittedAndPublished,
    /// Durably committed to SQLite, but publication and immediate tail reconciliation
    /// failed; the write is saved and can be safely reconciled or retried idempotently.
    CommittedPublicationPending,
}

impl CommitOutcomeStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::RejectedBeforeCommit => "rejected_before_commit",
            Self::CommittedAndPublished => "committed_and_published",
            Self::CommittedPublicationPending => "committed_publication_pending",
        }
    }
}

/// Distinct error payload returned when SQLite durably committed a write (or atomic batch),
/// but post-commit index publication and immediate journal-tail reconciliation both failed.
///
/// Carries the exact committed journal positions and event IDs in input order so callers
/// know the write is durably saved and can reconcile or safely retry with the same IDs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PublicationPendingError {
    pub scope: String,
    pub event_ids: Vec<String>,
    pub positions: Vec<i64>,
    pub detail: String,
}

impl std::fmt::Display for PublicationPendingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "committed to journal with publication pending (scope={:?}, positions={:?}, event_ids={:?}): {}",
            self.scope, self.positions, self.event_ids, self.detail
        )
    }
}

impl std::error::Error for PublicationPendingError {}

#[derive(Debug)]
pub enum Error {
    Storage(rusqlite::Error),
    ReusedId,
    UnknownTarget { target: String },
    AlreadySuperseded { target: String, by: String },
    FeedbackConflict { decision_id: String, memory_event_id: String },
    Validation(ValidationError),
    PublicationPending(PublicationPendingError),
}

impl Error {
    /// Classify a write error as either `CommittedPublicationPending` (durably saved)
    /// or `RejectedBeforeCommit` (nothing saved).
    pub fn commit_outcome_status(&self) -> CommitOutcomeStatus {
        match self {
            Self::PublicationPending(_) => CommitOutcomeStatus::CommittedPublicationPending,
            _ => CommitOutcomeStatus::RejectedBeforeCommit,
        }
    }

    /// Returns `true` if the write was durably committed in SQLite despite returning an error.
    pub fn is_committed(&self) -> bool {
        matches!(self, Self::PublicationPending(_))
    }

    /// Returns committed journal positions when `self` is `Error::PublicationPending`.
    pub fn committed_positions(&self) -> Option<&[i64]> {
        match self {
            Self::PublicationPending(err) => Some(&err.positions),
            _ => None,
        }
    }

    /// Returns committed event IDs when `self` is `Error::PublicationPending`.
    pub fn committed_event_ids(&self) -> Option<&[String]> {
        match self {
            Self::PublicationPending(err) => Some(&err.event_ids),
            _ => None,
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Storage(error) => error.fmt(f),
            Self::ReusedId => f.write_str("event ID already used for different evidence"),
            Self::UnknownTarget { target } => {
                write!(f, "supersede target {target:?} does not exist in this scope")
            }
            Self::AlreadySuperseded { target, by } => {
                write!(f, "target {target:?} was already superseded by {by:?}")
            }
            Self::FeedbackConflict {
                decision_id,
                memory_event_id,
            } => {
                write!(
                    f,
                    "outcome feedback already recorded for decision {decision_id:?} and memory {memory_event_id:?} with different values"
                )
            }
            Self::Validation(error) => error.fmt(f),
            Self::PublicationPending(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Storage(error) => Some(error),
            Self::Validation(error) => Some(error),
            Self::PublicationPending(error) => Some(error),
            Self::ReusedId
            | Self::UnknownTarget { .. }
            | Self::AlreadySuperseded { .. }
            | Self::FeedbackConflict { .. } => None,
        }
    }
}

impl From<rusqlite::Error> for Error {
    fn from(error: rusqlite::Error) -> Self {
        Self::Storage(error)
    }
}

impl From<ValidationError> for Error {
    fn from(error: ValidationError) -> Self {
        Self::Validation(error)
    }
}

