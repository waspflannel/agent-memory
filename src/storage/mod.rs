//! Durable SQLite journal, shared per-scope sidecar coordination, group commit,
//! diagnostics, and multi-process writer IPC.

pub(crate) mod coordinator;
pub mod diagnostics;
pub(crate) mod journal;
pub(crate) mod reconcile;
pub(crate) mod scope;
pub mod writer_ipc;

pub(crate) use coordinator::DbCoordinator;
pub use diagnostics::{
    PublicationDiagnostics, PublicationFaultStage, WriteProfileSnapshot,
    clear_publication_fault_injection, reset_write_profile, set_publication_fault_injection,
    set_write_profiling_enabled, write_profile_snapshot,
};
pub(crate) use diagnostics::{
    record_embed_ns, record_ipc_roundtrip_ns, record_validate_compile_ns, record_write_call,
    write_profiling_enabled,
};
pub(crate) use journal::{
    PreparedWrite, WriteCommitStatus, WriteOutcome, check_existing_event_id,
    commit_direct_on_connection, find_exact_episode_duplicate, install_busy_handler,
    load_supersedes, normalize_stored_origin, read_event_row, unpack_meta,
};
pub(crate) use scope::SharedScope;
pub use writer_ipc::{WriterServer, WriterServerHandle, WriterServerStats};
