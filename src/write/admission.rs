//! Deterministic write admission policy for host-facing `Session::remember(...)`.
//!
//! Strictly domain-agnostic and offline. Evaluates host-supplied `episode_id` and
//! `CaptureReason` without using approximate SimHash similarity to discard evidence.

use crate::core::compiler::{ValidationError, WriteRequest};

/// Host-supplied reason explaining why an observation is being submitted to `Session::remember`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CaptureReason {
    /// Newly observed successful procedure or action outcome.
    SuccessfulProcedure,
    /// Failed action with an observed consequence.
    FailedAction,
    /// Explicit correction of a prior belief, fact, or procedure.
    Correction,
    /// Discovered exception or edge case to an existing rule or pattern.
    Exception,
    /// Changed fact, quantity, or constraint.
    ChangedFact,
    /// Durable user instruction or preference.
    UserInstruction,
    /// Independent confirmation of an existing observation or procedure.
    IndependentConfirmation,
    /// Repeated unchanged observation from the same episode (suppressed).
    RepeatedObservation,
    /// Intermediate navigation step (skipped).
    IntermediateNavigation,
    /// Routine telemetry or heartbeat state (skipped).
    RoutineTelemetry,
    /// Unsupported explanation, speculation, or guess (skipped).
    UnsupportedGuess,
    /// Explicitly requested speculative note (saved with `proof = unverified`).
    SpeculativeNote,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AdmissionAction {
    Save,
    SaveUnverified,
    SuppressRepeated,
    Skip,
}

impl CaptureReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::SuccessfulProcedure => "successful_procedure",
            Self::FailedAction => "failed_action",
            Self::Correction => "correction",
            Self::Exception => "exception",
            Self::ChangedFact => "changed_fact",
            Self::UserInstruction => "user_instruction",
            Self::IndependentConfirmation => "independent_confirmation",
            Self::RepeatedObservation => "repeated_observation",
            Self::IntermediateNavigation => "intermediate_navigation",
            Self::RoutineTelemetry => "routine_telemetry",
            Self::UnsupportedGuess => "unsupported_guess",
            Self::SpeculativeNote => "speculative_note",
        }
    }

    pub fn from_str_name(raw: &str) -> Result<Self, ValidationError> {
        let normalized = raw.trim().to_ascii_lowercase().replace(['-', ' '], "_");
        match normalized.as_str() {
            "successful_procedure" | "procedure" | "new_procedure" | "newly_observed_procedure" => {
                Ok(Self::SuccessfulProcedure)
            }
            "failed_action" | "failure" | "failed_action_consequence" => Ok(Self::FailedAction),
            "correction" => Ok(Self::Correction),
            "exception" | "discovered_exception" => Ok(Self::Exception),
            "changed_fact" | "changed_quantity" | "changed_constraint" | "state_change" => {
                Ok(Self::ChangedFact)
            }
            "user_instruction" | "user_preference" | "preference" | "durable_instruction" => {
                Ok(Self::UserInstruction)
            }
            "independent_confirmation" | "confirmation" => Ok(Self::IndependentConfirmation),
            "repeated_observation" | "unchanged_observation" | "duplicate_observation" => {
                Ok(Self::RepeatedObservation)
            }
            "intermediate_navigation" | "navigation" => Ok(Self::IntermediateNavigation),
            "routine_telemetry" | "telemetry" => Ok(Self::RoutineTelemetry),
            "unsupported_guess" | "unsupported_explanation" | "guess" | "speculation" => {
                Ok(Self::UnsupportedGuess)
            }
            "speculative_note" | "explicit_speculative_note" => Ok(Self::SpeculativeNote),
            _ => Err(ValidationError::InvalidCaptureReason {
                value: raw.to_owned(),
            }),
        }
    }

    pub(crate) fn default_action(self) -> AdmissionAction {
        match self {
            Self::SuccessfulProcedure
            | Self::FailedAction
            | Self::Correction
            | Self::Exception
            | Self::ChangedFact
            | Self::UserInstruction
            | Self::IndependentConfirmation => AdmissionAction::Save,
            Self::SpeculativeNote => AdmissionAction::SaveUnverified,
            Self::RepeatedObservation => AdmissionAction::SuppressRepeated,
            Self::IntermediateNavigation | Self::RoutineTelemetry | Self::UnsupportedGuess => {
                AdmissionAction::Skip
            }
        }
    }
}

/// Disposition returned by `Session::remember(...)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RememberDisposition {
    Saved,
    Suppressed,
    Skipped,
    SavedUnverified,
}

impl RememberDisposition {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Saved => "saved",
            Self::Suppressed => "suppressed",
            Self::Skipped => "skipped",
            Self::SavedUnverified => "saved_unverified",
        }
    }
}

/// Host-facing request for `Session::remember(...)`: the standard write fields plus
/// the host-supplied `episode_id` and `capture_reason`.
#[derive(Debug, Clone)]
pub struct RememberRequest<'a> {
    pub write: WriteRequest<'a>,
    pub episode_id: &'a str,
    pub capture_reason: CaptureReason,
}

/// Structured admission decision returned by `Session::remember(...)`.
#[cfg_attr(
    feature = "python",
    pyo3::pyclass(frozen, get_all, module = "cortex_memory")
)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RememberDecision {
    /// One of `"saved"`, `"suppressed"`, `"skipped"`, or `"saved_unverified"`.
    pub disposition: String,
    /// Deterministic policy reason (for example `"successful_procedure"`,
    /// `"duplicate_in_episode"`, `"duplicate_event_id"`, `"routine_telemetry"`,
    /// `"unsupported_guess"`, or `"speculative_note"`).
    pub reason: String,
    /// Resulting event ID when saved, existing event ID when suppressed as a duplicate,
    /// or `None` when skipped or suppressed without an existing match.
    pub event_id: Option<String>,
    /// Resulting journal position when saved, existing position when suppressed as a duplicate,
    /// or `None` when skipped or suppressed without an existing match.
    pub position: Option<i64>,
    /// Validated host-supplied episode identifier.
    pub episode_id: String,
    /// Canonical host-supplied capture reason.
    pub capture_reason: String,
    /// Commit/publication outcome: `"committed_and_published"` when the event is durably
    /// committed and visible in the index, or `"not_committed"` when skipped / suppressed
    /// without an existing match.
    pub commit_status: String,
}

impl RememberDecision {
    pub fn is_saved(&self) -> bool {
        matches!(
            self.disposition.as_str(),
            "saved" | "saved_unverified"
        )
    }

    pub fn is_suppressed(&self) -> bool {
        self.disposition == "suppressed"
    }

    pub fn is_skipped(&self) -> bool {
        self.disposition == "skipped"
    }
}
