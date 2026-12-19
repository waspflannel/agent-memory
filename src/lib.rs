//! Cortex: a local, scoped binary memory journal and hybrid retrieval framework.
//!
//! Positions measure durable commit order within one SQLite store.

pub mod core;
pub mod retrieval;
pub mod storage;
pub mod write;

#[cfg(feature = "python")]
mod bindings;

// Public crate-root re-exports for ergonomic Rust usage.
pub use crate::core::atom::{Atom, AtomMask, MemoryKind, Meta, Outcome, ProofLevel};
pub use crate::core::compiler::{
    DeterministicSplitter, FetchQuery, MemorySplitter, ReadQuery, SessionRole, SplitProposal,
    ValidationError, WriteRequest,
};
pub use crate::core::error::{CommitOutcomeStatus, Error, PublicationPendingError};
pub use crate::core::session::Session;
pub use crate::core::types::{Event, FetchHit, FetchResponse, PartBreakdown, SearchHit};
pub use crate::retrieval::constraints::{
    ComparisonOp, ConstraintRecord, ConstraintSource, Direction, NumericConstraint, Polarity,
    VerifyDecision, VerifyStatus,
};
pub use crate::retrieval::index::OperationIndexStats;
pub use crate::retrieval::semantic::SemanticScoreMode;
pub use crate::retrieval::terms::{
    AutoTermOutcome, RetrievalAttribution, TermEvidence, TermEvidenceSource, TermException,
    TermRelationship, TermRelationshipStatus,
};
pub use crate::storage::diagnostics::{
    PublicationDiagnostics, PublicationFaultStage, WriteProfileSnapshot,
    clear_publication_fault_injection, reset_write_profile, set_publication_fault_injection,
    set_write_profiling_enabled, write_profile_snapshot,
};
pub use crate::storage::writer_ipc::{WriterServer, WriterServerHandle, WriterServerStats};
pub use crate::write::admission::{
    CaptureReason, RememberDecision, RememberDisposition, RememberRequest,
};
pub use crate::write::feedback::{
    FeedbackRecord, FeedbackRequest, FeedbackSummary, FeedbackVerdict,
    MIN_USEFULNESS_TIEBREAK_ORIGINS,
};
