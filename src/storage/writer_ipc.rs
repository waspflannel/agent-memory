//! Optional single-process local durable writer over loopback TCP IPC.
//!
//! Direct embedded writes remain the default deployment for single-process hosts.
//! When multiple separate worker processes write heavily to the same SQLite store
//! on Windows, routing writes through one `WriterServer` eliminates cross-process
//! SQLite `BEGIN IMMEDIATE` contention and sidecar lock convoys by coalescing
//! separate-process batches into the server's `DbCoordinator` durable group-commit
//! queue (`PRAGMA synchronous = FULL`).
//!
//! Durability invariants:
//! - The server acknowledges a request ONLY after `DbCoordinator::submit_writes`
//!   completes its durable `PRAGMA synchronous = FULL` SQLite commit.
//! - Clients retain their original `event_id`s and can safely retry after any
//!   disconnect or server restart; SQLite's `UNIQUE(scope, event_id)` idempotency
//!   returns original committed positions without duplicating rows.
//! - Clients continue using existing SQLite WAL + journal-tail synchronization
//!   (`ensure_synced_for_read`) for all reads (`read`, `fetch`, `get`, `recall`).

use crate::core::atom::Atom;
use crate::retrieval::constraints::resolve_indexed_operations;
use crate::retrieval::semantic::{SemanticBands, SemanticEncoder};
use crate::storage::{
    DbCoordinator, PreparedWrite, PublicationDiagnostics, SharedScope, WriteCommitStatus,
    WriteOutcome, install_busy_handler, record_ipc_roundtrip_ns, unpack_meta,
    write_profiling_enabled,
};
use crate::{Error, PublicationPendingError};
use rusqlite::Connection;
use std::collections::HashMap;
use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const PROTOCOL_MAGIC: &[u8; 4] = b"CWR1";
const MAX_FRAME_BYTES: usize = 64 * 1024 * 1024;
const OP_SUBMIT_WRITES: u8 = 1;
const OP_PING: u8 = 2;
const OP_RECONCILE_SCOPE: u8 = 3;
const OP_GET_DIAGNOSTICS: u8 = 4;

const RESP_OK: u8 = 0;
const RESP_ERR_REUSED_ID: u8 = 1;
const RESP_ERR_UNKNOWN_TARGET: u8 = 2;
const RESP_ERR_ALREADY_SUPERSEDED: u8 = 3;
const RESP_ERR_STORAGE: u8 = 4;
const RESP_ERR_PUBLICATION_PENDING: u8 = 5;

const HANDSHAKE_OK: u8 = 0;
const HANDSHAKE_AUTH_FAILED: u8 = 1;

static TOKEN_SEQ: AtomicU64 = AtomicU64::new(1);

fn io_storage_err(err: impl std::fmt::Display) -> Error {
    Error::Storage(rusqlite::Error::SqliteFailure(
        rusqlite::ffi::Error::new(rusqlite::ffi::SQLITE_IOERR),
        Some(err.to_string()),
    ))
}

fn generate_auth_token() -> String {
    let pid = u64::from(std::process::id());
    let seq = TOKEN_SEQ.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    // SplitMix64 mixing of process/time/sequence entropy for local loopback session auth.
    let mut x = (nanos as u64) ^ pid.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ seq;
    let mix = |v: u64| -> u64 {
        let mut z = v.wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    };
    let hi = mix(x);
    x = hi ^ ((nanos >> 64) as u64) ^ (seq.wrapping_mul(0x517c_c1b7_2722_0a95));
    let lo = mix(x);
    format!("{hi:016x}{lo:016x}")
}

/// Parse an endpoint string `"127.0.0.1:<port>"` or `"127.0.0.1:<port>#<token>"`.
pub(crate) fn parse_writer_endpoint(endpoint: &str) -> Result<(SocketAddr, String), Error> {
    let trimmed = endpoint.trim();
    if trimmed.is_empty() {
        return Err(io_storage_err("writer_endpoint must not be empty"));
    }
    let (addr_part, token) = match trimmed.split_once('#') {
        Some((a, t)) => (a.trim(), t.trim().to_owned()),
        None => (trimmed, String::new()),
    };
    let addr: SocketAddr = addr_part
        .parse()
        .map_err(|e| io_storage_err(format!("invalid writer_endpoint {addr_part:?}: {e}")))?;
    if !addr.ip().is_loopback() {
        return Err(io_storage_err(format!(
            "writer_endpoint must use a loopback address (got {addr})"
        )));
    }
    Ok((addr, token))
}

// ---------------------------------------------------------------------------
// Compact binary wire codecs (zero external serialization dependencies)
// ---------------------------------------------------------------------------

struct WriterBuf(Vec<u8>);

impl WriterBuf {
    fn with_capacity(cap: usize) -> Self {
        Self(Vec::with_capacity(cap))
    }

    fn push_u8(&mut self, v: u8) {
        self.0.push(v);
    }

    fn push_u16(&mut self, v: u16) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }

    fn push_u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }

    fn push_u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }

    fn push_i64(&mut self, v: i64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }

    fn push_bytes(&mut self, bytes: &[u8]) {
        self.push_u32(bytes.len() as u32);
        self.0.extend_from_slice(bytes);
    }

    fn push_str(&mut self, s: &str) {
        self.push_bytes(s.as_bytes());
    }

    fn push_opt_str(&mut self, s: Option<&str>) {
        match s {
            Some(v) => {
                self.push_u8(1);
                self.push_str(v);
            }
            None => self.push_u8(0),
        }
    }

    fn push_opt_i64(&mut self, v: Option<i64>) {
        match v {
            Some(val) => {
                self.push_u8(1);
                self.push_i64(val);
            }
            None => self.push_u8(0),
        }
    }
}

struct ReaderBuf<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ReaderBuf<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn take(&mut self, n: usize) -> io::Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "frame offset overflow"))?;
        if end > self.data.len() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated writer IPC frame",
            ));
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> io::Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn read_u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn read_u64(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn read_i64(&mut self) -> io::Result<i64> {
        Ok(i64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn read_bytes(&mut self) -> io::Result<Vec<u8>> {
        let len = self.read_u32()? as usize;
        Ok(self.take(len)?.to_vec())
    }

    fn read_string(&mut self) -> io::Result<String> {
        let len = self.read_u32()? as usize;
        let bytes = self.take(len)?;
        std::str::from_utf8(bytes)
            .map(str::to_owned)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
    }

    fn read_opt_string(&mut self) -> io::Result<Option<String>> {
        match self.read_u8()? {
            0 => Ok(None),
            1 => Ok(Some(self.read_string()?)),
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid option tag",
            )),
        }
    }

    fn read_opt_i64(&mut self) -> io::Result<Option<i64>> {
        match self.read_u8()? {
            0 => Ok(None),
            1 => Ok(Some(self.read_i64()?)),
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid option tag",
            )),
        }
    }
}

fn write_framed(stream: &mut TcpStream, body: &[u8]) -> io::Result<()> {
    if body.len() > MAX_FRAME_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "writer IPC frame exceeds maximum size",
        ));
    }
    let len_bytes = (body.len() as u32).to_le_bytes();
    let mut framed = Vec::with_capacity(4 + body.len());
    framed.extend_from_slice(&len_bytes);
    framed.extend_from_slice(body);
    stream.write_all(&framed)
}

fn read_framed_cancellable(stream: &mut TcpStream, shutdown: &AtomicBool) -> io::Result<Vec<u8>> {
    let mut len_buf = [0u8; 4];
    let mut got = 0usize;
    while got < 4 {
        if shutdown.load(Ordering::Acquire) {
            return Err(io::Error::new(
                io::ErrorKind::ConnectionAborted,
                "writer server shutting down",
            ));
        }
        match stream.read(&mut len_buf[got..]) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "client disconnected",
                ));
            }
            Ok(n) => got += n,
            Err(err)
                if matches!(
                    err.kind(),
                    io::ErrorKind::WouldBlock
                        | io::ErrorKind::TimedOut
                        | io::ErrorKind::Interrupted
                ) =>
            {
                continue;
            }
            Err(err) => return Err(err),
        }
    }
    let len = u32::from_le_bytes(len_buf) as usize;
    if len == 0 || len > MAX_FRAME_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid writer IPC frame length: {len}"),
        ));
    }
    let mut body = vec![0u8; len];
    let mut body_got = 0usize;
    while body_got < len {
        match stream.read(&mut body[body_got..]) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "truncated writer IPC frame",
                ));
            }
            Ok(n) => body_got += n,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err)
                if matches!(err.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut)
                    && !shutdown.load(Ordering::Acquire) =>
            {
                continue;
            }
            Err(err) => return Err(err),
        }
    }
    Ok(body)
}

fn read_framed(stream: &mut TcpStream) -> io::Result<Vec<u8>> {
    let mut len_buf = [0u8; 4];
    stream.read_exact(&mut len_buf)?;
    let len = u32::from_le_bytes(len_buf) as usize;
    if len == 0 || len > MAX_FRAME_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid writer IPC frame length: {len}"),
        ));
    }
    let mut body = vec![0u8; len];
    stream.read_exact(&mut body)?;
    Ok(body)
}

fn encode_submit_request(
    scope: &str,
    writes: &[PreparedWrite],
    atomic_batch: bool,
) -> Vec<u8> {
    let est = 64 + scope.len() + writes.len() * 320;
    let mut buf = WriterBuf::with_capacity(est);
    buf.push_u8(OP_SUBMIT_WRITES);
    buf.push_str(scope);
    buf.push_u8(u8::from(atomic_batch));
    buf.push_u32(writes.len() as u32);
    for w in writes {
        buf.push_str(&w.event_id);
        buf.push_str(&w.text);
        buf.push_bytes(&w.payload);
        buf.push_str(&w.topic);
        buf.push_str(&w.subject);
        buf.push_str(&w.situation);
        buf.push_str(&w.action);
        buf.push_str(&w.result);
        buf.push_u16(w.meta.pack());
        buf.0.extend_from_slice(w.atom_template.as_bytes());
        buf.push_str(&w.author);
        buf.push_str(&w.origin_id);
        buf.push_opt_str(w.lineage_id.as_deref());
        buf.push_str(&w.episode_id);
        buf.push_str(&w.capture_reason);
        buf.push_u8(u8::from(w.dedup_in_episode));
        buf.push_opt_i64(w.valid_from);
        buf.push_opt_i64(w.valid_until);
        buf.push_str(&w.constraint_json);
        buf.push_u32(w.unique_supersedes.len() as u32);
        for sup in &w.unique_supersedes {
            buf.push_str(sup);
        }
        match w.sem_entry {
            Some((bands, flags)) => {
                buf.push_u8(1);
                buf.push_u8(flags);
                for word in bands.situation {
                    buf.push_u64(word);
                }
                for word in bands.action {
                    buf.push_u64(word);
                }
            }
            None => buf.push_u8(0),
        }
    }
    buf.0
}

fn decode_submit_request(
    body: &[u8],
    use_client_sem: bool,
    server_encoder: Option<&Arc<SemanticEncoder>>,
) -> io::Result<(String, bool, Vec<PreparedWrite>)> {
    let mut r = ReaderBuf::new(body);
    let op = r.read_u8()?;
    if op != OP_SUBMIT_WRITES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unexpected op code: {op}"),
        ));
    }
    let scope = r.read_string()?;
    let atomic_batch = r.read_u8()? != 0;
    let count = r.read_u32()? as usize;
    let mut writes = Vec::with_capacity(count);
    let mut need_embed_indices: Vec<usize> = Vec::new();

    for idx in 0..count {
        let event_id = r.read_string()?;
        let text = r.read_string()?;
        let payload = r.read_bytes()?;
        let topic = r.read_string()?;
        let subject = r.read_string()?;
        let situation = r.read_string()?;
        let action = r.read_string()?;
        let result = r.read_string()?;
        let meta_raw = u16::from_le_bytes(r.take(2)?.try_into().unwrap());
        let meta = unpack_meta(i64::from(meta_raw));
        let atom_bytes = r.take(48)?;
        let atom_template = Atom::from_bytes(atom_bytes)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "invalid atom bytes"))?;
        let author = r.read_string()?;
        let origin_id = r.read_string()?;
        let lineage_id = r.read_opt_string()?;
        let episode_id = r.read_string()?;
        let capture_reason = r.read_string()?;
        let dedup_in_episode = r.read_u8()? != 0;
        let valid_from = r.read_opt_i64()?;
        let valid_until = r.read_opt_i64()?;
        let constraint_json = r.read_string()?;
        let sup_count = r.read_u32()? as usize;
        let mut unique_supersedes = Vec::with_capacity(sup_count);
        for _ in 0..sup_count {
            unique_supersedes.push(r.read_string()?);
        }
        let client_sem = match r.read_u8()? {
            0 => None,
            1 => {
                let flags = r.read_u8()?;
                let sit = [r.read_u64()?, r.read_u64()?, r.read_u64()?, r.read_u64()?];
                let act = [r.read_u64()?, r.read_u64()?, r.read_u64()?, r.read_u64()?];
                Some((
                    SemanticBands {
                        situation: sit,
                        action: act,
                    },
                    flags,
                ))
            }
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid sem_entry tag",
                ));
            }
        };

        let operations = resolve_indexed_operations(&constraint_json, &situation, &action, &text);
        let sem_entry = if use_client_sem {
            if client_sem.is_none() && server_encoder.is_some() {
                need_embed_indices.push(idx);
            }
            client_sem
        } else {
            if server_encoder.is_some() {
                need_embed_indices.push(idx);
            }
            None
        };

        writes.push(PreparedWrite {
            event_id,
            text,
            payload,
            topic,
            subject,
            situation,
            action,
            result,
            meta,
            atom_template,
            author,
            origin_id,
            lineage_id,
            episode_id,
            capture_reason,
            dedup_in_episode,
            valid_from,
            valid_until,
            constraint_json,
            operations,
            unique_supersedes,
            sem_entry,
        });
    }

    if !need_embed_indices.is_empty() {
        if let Some(enc) = server_encoder {
            let pairs: Vec<(&str, &str)> = need_embed_indices
                .iter()
                .map(|&i| {
                    let w = &writes[i];
                    let sit = if !w.situation.is_empty() {
                        w.situation.as_str()
                    } else {
                        w.text.trim()
                    };
                    (sit, w.action.as_str())
                })
                .collect();
            let embedded = enc.embed_batch(&pairs);
            for (idx, sem) in need_embed_indices.into_iter().zip(embedded) {
                writes[idx].sem_entry = Some(sem);
            }
        }
    }

    Ok((scope, atomic_batch, writes))
}

fn encode_submit_response(res: Result<Vec<WriteOutcome>, Error>) -> Vec<u8> {
    match res {
        Ok(outcomes) => {
            let mut buf = WriterBuf::with_capacity(8 + outcomes.len() * 32);
            buf.push_u8(RESP_OK);
            buf.push_u32(outcomes.len() as u32);
            for o in outcomes {
                buf.push_i64(o.position);
                let st = match o.status {
                    WriteCommitStatus::Inserted => 0,
                    WriteCommitStatus::DuplicateEventId => 1,
                    WriteCommitStatus::DuplicateInEpisode => 2,
                };
                buf.push_u8(st);
                buf.push_str(&o.event_id);
            }
            buf.0
        }
        Err(Error::ReusedId) => vec![RESP_ERR_REUSED_ID],
        Err(Error::UnknownTarget { target }) => {
            let mut buf = WriterBuf::with_capacity(8 + target.len());
            buf.push_u8(RESP_ERR_UNKNOWN_TARGET);
            buf.push_str(&target);
            buf.0
        }
        Err(Error::AlreadySuperseded { target, by }) => {
            let mut buf = WriterBuf::with_capacity(12 + target.len() + by.len());
            buf.push_u8(RESP_ERR_ALREADY_SUPERSEDED);
            buf.push_str(&target);
            buf.push_str(&by);
            buf.0
        }
        Err(Error::PublicationPending(pending)) => {
            let mut buf = WriterBuf::with_capacity(
                32 + pending.scope.len() + pending.detail.len() + pending.positions.len() * 32,
            );
            buf.push_u8(RESP_ERR_PUBLICATION_PENDING);
            buf.push_str(&pending.scope);
            buf.push_str(&pending.detail);
            buf.push_u32(pending.positions.len() as u32);
            for (pos, id) in pending.positions.iter().zip(pending.event_ids.iter()) {
                buf.push_i64(*pos);
                buf.push_str(id);
            }
            buf.0
        }
        Err(other) => {
            let msg = other.to_string();
            let mut buf = WriterBuf::with_capacity(8 + msg.len());
            buf.push_u8(RESP_ERR_STORAGE);
            buf.push_str(&msg);
            buf.0
        }
    }
}

fn encode_scope_request(op: u8, scope: &str) -> Vec<u8> {
    let mut buf = WriterBuf::with_capacity(8 + scope.len());
    buf.push_u8(op);
    buf.push_str(scope);
    buf.0
}

fn decode_scope_request(body: &[u8]) -> io::Result<String> {
    let mut r = ReaderBuf::new(body);
    let _op = r.read_u8()?;
    r.read_string()
}

fn encode_diagnostics_response(res: Result<PublicationDiagnostics, Error>) -> Vec<u8> {
    match res {
        Ok(d) => {
            let mut buf = WriterBuf::with_capacity(128 + d.scope.len());
            buf.push_u8(RESP_OK);
            buf.push_str(&d.scope);
            buf.push_u8(u8::from(d.publication_pending));
            buf.push_i64(d.pending_through);
            buf.push_i64(d.indexed_through);
            buf.push_u64(d.publication_failures);
            buf.push_u64(d.recovery_attempts);
            buf.push_u64(d.recovery_successes);
            buf.push_u64(d.recovery_failures);
            buf.push_u64(d.retry_reconciliations);
            buf.push_opt_str(d.last_error.as_deref());
            buf.push_u32(d.last_pending_positions.len() as u32);
            for pos in &d.last_pending_positions {
                buf.push_i64(*pos);
            }
            buf.push_u32(d.last_pending_event_ids.len() as u32);
            for id in &d.last_pending_event_ids {
                buf.push_str(id);
            }
            buf.0
        }
        Err(err) => {
            let msg = err.to_string();
            let mut buf = WriterBuf::with_capacity(8 + msg.len());
            buf.push_u8(RESP_ERR_STORAGE);
            buf.push_str(&msg);
            buf.0
        }
    }
}

fn decode_diagnostics_response(body: &[u8]) -> Result<PublicationDiagnostics, Error> {
    let mut r = ReaderBuf::new(body);
    let tag = r.read_u8().map_err(io_storage_err)?;
    match tag {
        RESP_OK => {
            let scope = r.read_string().map_err(io_storage_err)?;
            let publication_pending = r.read_u8().map_err(io_storage_err)? != 0;
            let pending_through = r.read_i64().map_err(io_storage_err)?;
            let indexed_through = r.read_i64().map_err(io_storage_err)?;
            let publication_failures = r.read_u64().map_err(io_storage_err)?;
            let recovery_attempts = r.read_u64().map_err(io_storage_err)?;
            let recovery_successes = r.read_u64().map_err(io_storage_err)?;
            let recovery_failures = r.read_u64().map_err(io_storage_err)?;
            let retry_reconciliations = r.read_u64().map_err(io_storage_err)?;
            let last_error = r.read_opt_string().map_err(io_storage_err)?;
            let pos_count = r.read_u32().map_err(io_storage_err)? as usize;
            let mut last_pending_positions = Vec::with_capacity(pos_count);
            for _ in 0..pos_count {
                last_pending_positions.push(r.read_i64().map_err(io_storage_err)?);
            }
            let id_count = r.read_u32().map_err(io_storage_err)? as usize;
            let mut last_pending_event_ids = Vec::with_capacity(id_count);
            for _ in 0..id_count {
                last_pending_event_ids.push(r.read_string().map_err(io_storage_err)?);
            }
            Ok(PublicationDiagnostics {
                scope,
                publication_pending,
                pending_through,
                indexed_through,
                publication_failures,
                recovery_attempts,
                recovery_successes,
                recovery_failures,
                retry_reconciliations,
                last_error,
                last_pending_positions,
                last_pending_event_ids,
            })
        }
        RESP_ERR_STORAGE => {
            let msg = r.read_string().map_err(io_storage_err)?;
            Err(io_storage_err(msg))
        }
        other => Err(io_storage_err(format!(
            "unknown writer IPC diagnostics response tag {other}"
        ))),
    }
}

fn decode_submit_response(body: &[u8]) -> Result<Vec<WriteOutcome>, Error> {
    let mut r = ReaderBuf::new(body);
    let tag = r.read_u8().map_err(io_storage_err)?;
    match tag {
        RESP_OK => {
            let count = r.read_u32().map_err(io_storage_err)? as usize;
            let mut outcomes = Vec::with_capacity(count);
            for _ in 0..count {
                let position = r.read_i64().map_err(io_storage_err)?;
                let status = match r.read_u8().map_err(io_storage_err)? {
                    0 => WriteCommitStatus::Inserted,
                    1 => WriteCommitStatus::DuplicateEventId,
                    2 => WriteCommitStatus::DuplicateInEpisode,
                    other => {
                        return Err(io_storage_err(format!(
                            "unknown WriteCommitStatus tag {other}"
                        )));
                    }
                };
                let event_id = r.read_string().map_err(io_storage_err)?;
                outcomes.push(WriteOutcome {
                    position,
                    event_id,
                    status,
                });
            }
            Ok(outcomes)
        }
        RESP_ERR_REUSED_ID => Err(Error::ReusedId),
        RESP_ERR_UNKNOWN_TARGET => {
            let target = r.read_string().map_err(io_storage_err)?;
            Err(Error::UnknownTarget { target })
        }
        RESP_ERR_ALREADY_SUPERSEDED => {
            let target = r.read_string().map_err(io_storage_err)?;
            let by = r.read_string().map_err(io_storage_err)?;
            Err(Error::AlreadySuperseded { target, by })
        }
        RESP_ERR_PUBLICATION_PENDING => {
            let scope = r.read_string().map_err(io_storage_err)?;
            let detail = r.read_string().map_err(io_storage_err)?;
            let count = r.read_u32().map_err(io_storage_err)? as usize;
            let mut positions = Vec::with_capacity(count);
            let mut event_ids = Vec::with_capacity(count);
            for _ in 0..count {
                positions.push(r.read_i64().map_err(io_storage_err)?);
                event_ids.push(r.read_string().map_err(io_storage_err)?);
            }
            Err(Error::PublicationPending(PublicationPendingError {
                scope,
                event_ids,
                positions,
                detail,
            }))
        }
        RESP_ERR_STORAGE => {
            let msg = r.read_string().map_err(io_storage_err)?;
            Err(io_storage_err(msg))
        }
        other => Err(io_storage_err(format!(
            "unknown writer IPC response tag {other}"
        ))),
    }
}

// ---------------------------------------------------------------------------
// Client connection (held per Session when `writer_endpoint` is configured)
// ---------------------------------------------------------------------------

pub(crate) struct WriterClient {
    endpoint: String,
    addr: SocketAddr,
    token: String,
    client_model_id: String,
    stream: Option<TcpStream>,
}

impl WriterClient {
    pub(crate) fn connect(endpoint: &str, client_model_id: Option<&str>) -> Result<Self, Error> {
        let (addr, token) = parse_writer_endpoint(endpoint)?;
        let mut client = Self {
            endpoint: endpoint.trim().to_owned(),
            addr,
            token,
            client_model_id: client_model_id.unwrap_or("").to_owned(),
            stream: None,
        };
        client.ensure_connected()?;
        Ok(client)
    }

    pub(crate) fn endpoint(&self) -> &str {
        &self.endpoint
    }

    fn open_stream(&self) -> Result<TcpStream, Error> {
        let mut stream = TcpStream::connect_timeout(&self.addr, Duration::from_secs(5))
            .map_err(|e| io_storage_err(format!("failed to connect to writer {}: {e}", self.addr)))?;
        let _ = stream.set_nodelay(true);
        let _ = stream.set_read_timeout(Some(Duration::from_secs(60)));
        let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));

        // Handshake: MAGIC(4) + token_len(2) + token + model_id_len(2) + model_id
        let token_bytes = self.token.as_bytes();
        let model_bytes = self.client_model_id.as_bytes();
        let mut hs = Vec::with_capacity(8 + token_bytes.len() + model_bytes.len());
        hs.extend_from_slice(PROTOCOL_MAGIC);
        hs.extend_from_slice(&(token_bytes.len() as u16).to_le_bytes());
        hs.extend_from_slice(token_bytes);
        hs.extend_from_slice(&(model_bytes.len() as u16).to_le_bytes());
        hs.extend_from_slice(model_bytes);
        stream
            .write_all(&hs)
            .map_err(|e| io_storage_err(format!("writer handshake write failed: {e}")))?;

        let mut reply = [0u8; 3];
        stream
            .read_exact(&mut reply)
            .map_err(|e| io_storage_err(format!("writer handshake read failed: {e}")))?;
        if reply[0] != HANDSHAKE_OK {
            return Err(io_storage_err("writer server rejected authentication token"));
        }
        let srv_model_len = u16::from_le_bytes([reply[1], reply[2]]) as usize;
        if srv_model_len > 0 {
            let mut discard = vec![0u8; srv_model_len];
            stream
                .read_exact(&mut discard)
                .map_err(|e| io_storage_err(format!("writer handshake model read failed: {e}")))?;
        }
        Ok(stream)
    }

    fn ensure_connected(&mut self) -> Result<&mut TcpStream, Error> {
        if self.stream.is_none() {
            self.stream = Some(self.open_stream()?);
        }
        Ok(self.stream.as_mut().expect("stream initialized"))
    }

    /// Submit prepared writes durably to the local writer server.
    ///
    /// On a stale idle connection that fails before sending, reconnects once.
    /// If the connection breaks after sending (outcome unknown), drops the stream
    /// and returns `Error::Storage` so the caller never mistakes an in-flight write
    /// for committed; retrying with the same `event_id`s is 100% idempotent.
    pub(crate) fn submit_writes(
        &mut self,
        scope: &str,
        writes: &[PreparedWrite],
        atomic_batch: bool,
    ) -> Result<Vec<WriteOutcome>, Error> {
        if writes.is_empty() {
            return Ok(Vec::new());
        }
        let prof = write_profiling_enabled();
        let t0 = prof.then(Instant::now);
        let req_body = encode_submit_request(scope, writes, atomic_batch);

        // Try sending on existing warm socket; if the initial write fails on a stale socket,
        // reconnect once and retry sending.
        let mut had_warm_stream = self.stream.is_some();
        let resp_body = loop {
            let stream = self.ensure_connected()?;
            if let Err(write_err) = write_framed(stream, &req_body) {
                self.stream = None;
                if had_warm_stream {
                    had_warm_stream = false;
                    continue;
                }
                return Err(io_storage_err(format!(
                    "writer IPC send failed (retry safely with original event IDs): {write_err}"
                )));
            }
            match read_framed(stream) {
                Ok(body) => break body,
                Err(read_err) => {
                    self.stream = None;
                    return Err(io_storage_err(format!(
                        "writer IPC disconnected before acknowledgement (retry safely with original event IDs): {read_err}"
                    )));
                }
            }
        };

        if let Some(t) = t0 {
            record_ipc_roundtrip_ns(t.elapsed().as_nanos().min(u64::MAX as u128) as u64);
        }
        decode_submit_response(&resp_body)
    }

    fn send_simple_request(&mut self, req_body: &[u8]) -> Result<Vec<u8>, Error> {
        let mut had_warm_stream = self.stream.is_some();
        loop {
            let stream = self.ensure_connected()?;
            if let Err(write_err) = write_framed(stream, req_body) {
                self.stream = None;
                if had_warm_stream {
                    had_warm_stream = false;
                    continue;
                }
                return Err(io_storage_err(format!("writer IPC send failed: {write_err}")));
            }
            match read_framed(stream) {
                Ok(body) => return Ok(body),
                Err(read_err) => {
                    self.stream = None;
                    return Err(io_storage_err(format!(
                        "writer IPC read failed: {read_err}"
                    )));
                }
            }
        }
    }

    pub(crate) fn reconcile_scope(&mut self, scope: &str) -> Result<PublicationDiagnostics, Error> {
        let req_body = encode_scope_request(OP_RECONCILE_SCOPE, scope);
        let resp_body = self.send_simple_request(&req_body)?;
        decode_diagnostics_response(&resp_body)
    }

    pub(crate) fn publication_diagnostics(
        &mut self,
        scope: &str,
    ) -> Result<PublicationDiagnostics, Error> {
        let req_body = encode_scope_request(OP_GET_DIAGNOSTICS, scope);
        let resp_body = self.send_simple_request(&req_body)?;
        decode_diagnostics_response(&resp_body)
    }
}

// ---------------------------------------------------------------------------
// Single local WriterServer (owns the durable SQLite group-commit coordinator)
// ---------------------------------------------------------------------------

#[derive(Debug, Default)]
struct ServerCounters {
    total_requests: AtomicU64,
    total_memories: AtomicU64,
    active_connections: AtomicU64,
    publication_pending_responses: AtomicU64,
    reconcile_requests: AtomicU64,
}

#[derive(Debug, Clone, Copy)]
pub struct WriterServerStats {
    pub total_requests: u64,
    pub total_memories: u64,
    pub active_connections: u64,
    pub publication_pending_responses: u64,
    pub reconcile_requests: u64,
}

struct ServerShared {
    db_path: PathBuf,
    coord: Arc<DbCoordinator>,
    token: String,
    server_model_id: String,
    server_encoder: Option<Arc<SemanticEncoder>>,
    shutdown: AtomicBool,
    counters: ServerCounters,
    scope_cache: Mutex<HashMap<String, Arc<SharedScope>>>,
    next_conn_id: AtomicU64,
    active_streams: Mutex<HashMap<u64, TcpStream>>,
}

impl ServerShared {
    fn get_or_open_scope(&self, db: &Connection, scope: &str) -> Result<Arc<SharedScope>, Error> {
        {
            let map = self.scope_cache.lock().unwrap();
            if let Some(existing) = map.get(scope) {
                return Ok(Arc::clone(existing));
            }
        }
        let shared = self.coord.get_or_open_scope(db, &self.db_path, scope)?;
        let mut map = self.scope_cache.lock().unwrap();
        map.entry(scope.to_owned())
            .or_insert_with(|| Arc::clone(&shared));
        Ok(shared)
    }
}

fn handle_client_connection(mut stream: TcpStream, shared: Arc<ServerShared>) {
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));

    // 1. Read and validate handshake.
    let mut magic = [0u8; 4];
    if stream.read_exact(&mut magic).is_err() || &magic != PROTOCOL_MAGIC {
        return;
    }
    let mut len_buf = [0u8; 2];
    if stream.read_exact(&mut len_buf).is_err() {
        return;
    }
    let tok_len = u16::from_le_bytes(len_buf) as usize;
    if tok_len > 1024 {
        return;
    }
    let mut tok_bytes = vec![0u8; tok_len];
    if tok_len > 0 && stream.read_exact(&mut tok_bytes).is_err() {
        return;
    }
    if stream.read_exact(&mut len_buf).is_err() {
        return;
    }
    let model_len = u16::from_le_bytes(len_buf) as usize;
    if model_len > 1024 {
        return;
    }
    let mut model_bytes = vec![0u8; model_len];
    if model_len > 0 && stream.read_exact(&mut model_bytes).is_err() {
        return;
    }

    let token_ok = shared.token.is_empty() || tok_bytes == shared.token.as_bytes();
    let srv_model_bytes = shared.server_model_id.as_bytes();
    let mut hs_reply = Vec::with_capacity(3 + srv_model_bytes.len());
    hs_reply.push(if token_ok {
        HANDSHAKE_OK
    } else {
        HANDSHAKE_AUTH_FAILED
    });
    hs_reply.extend_from_slice(&(srv_model_bytes.len() as u16).to_le_bytes());
    hs_reply.extend_from_slice(srv_model_bytes);
    if stream.write_all(&hs_reply).is_err() || !token_ok {
        return;
    }

    let use_client_sem =
        !shared.server_model_id.is_empty() && model_bytes == shared.server_model_id.as_bytes();

    // Per-connection read handle used only when lazily opening a new scope on first request.
    let Ok(mut conn_db) = Connection::open(&shared.db_path) else {
        return;
    };
    let _ = install_busy_handler(&mut conn_db);

    let conn_id = shared.next_conn_id.fetch_add(1, Ordering::Relaxed);
    if let Ok(cloned) = stream.try_clone() {
        shared.active_streams.lock().unwrap().insert(conn_id, cloned);
    }

    // Use a short read timeout in the idle frame loop so `WriterServer::shutdown()`
    // exits promptly on Windows Winsock2 even if idle client sockets remain open.
    let _ = stream.set_read_timeout(Some(Duration::from_millis(100)));

    shared
        .counters
        .active_connections
        .fetch_add(1, Ordering::Relaxed);

    while !shared.shutdown.load(Ordering::Acquire) {
        let body = match read_framed_cancellable(&mut stream, &shared.shutdown) {
            Ok(b) => b,
            Err(_) => break,
        };
        if body[0] == OP_PING {
            let _ = write_framed(&mut stream, &[RESP_OK]);
            continue;
        }
        if body[0] == OP_RECONCILE_SCOPE {
            shared
                .counters
                .reconcile_requests
                .fetch_add(1, Ordering::Relaxed);
            let resp_bytes = match decode_scope_request(&body) {
                Ok(scope) => {
                    let res = shared
                        .get_or_open_scope(&conn_db, &scope)
                        .and_then(|shared_scope| {
                            shared_scope.reconcile_publication(&conn_db)?;
                            Ok(shared_scope.publication_diagnostics())
                        });
                    encode_diagnostics_response(res)
                }
                Err(err) => encode_diagnostics_response(Err(io_storage_err(err))),
            };
            if write_framed(&mut stream, &resp_bytes).is_err() {
                break;
            }
            continue;
        }
        if body[0] == OP_GET_DIAGNOSTICS {
            let resp_bytes = match decode_scope_request(&body) {
                Ok(scope) => {
                    let cached = {
                        let map = shared.scope_cache.lock().unwrap();
                        map.get(&scope).cloned()
                    };
                    let res = match cached {
                        Some(shared_scope) => Ok(shared_scope.publication_diagnostics()),
                        None => shared
                            .get_or_open_scope(&conn_db, &scope)
                            .map(|s| s.publication_diagnostics()),
                    };
                    encode_diagnostics_response(res)
                }
                Err(err) => encode_diagnostics_response(Err(io_storage_err(err))),
            };
            if write_framed(&mut stream, &resp_bytes).is_err() {
                break;
            }
            continue;
        }
        let decoded = decode_submit_request(&body, use_client_sem, shared.server_encoder.as_ref());
        let resp_bytes = match decoded {
            Ok((scope, atomic_batch, writes)) => {
                let count = writes.len() as u64;
                shared
                    .counters
                    .total_requests
                    .fetch_add(1, Ordering::Relaxed);
                shared
                    .counters
                    .total_memories
                    .fetch_add(count, Ordering::Relaxed);
                let res = shared
                    .get_or_open_scope(&conn_db, &scope)
                    .and_then(|shared_scope| {
                        shared
                            .coord
                            .submit_writes(shared_scope, writes, atomic_batch)
                    });
                if matches!(res, Err(Error::PublicationPending(_))) {
                    shared
                        .counters
                        .publication_pending_responses
                        .fetch_add(1, Ordering::Relaxed);
                }
                encode_submit_response(res)
            }
            Err(err) => encode_submit_response(Err(io_storage_err(err))),
        };
        if write_framed(&mut stream, &resp_bytes).is_err() {
            break;
        }
    }

    shared.active_streams.lock().unwrap().remove(&conn_id);
    shared
        .counters
        .active_connections
        .fetch_sub(1, Ordering::Relaxed);
}

/// Optional single-process durable writer server for multi-process Windows/Linux deployments.
pub struct WriterServer {
    listener: TcpListener,
    bound_addr: SocketAddr,
    endpoint: String,
    shared: Arc<ServerShared>,
}

/// Handle to a background `WriterServer` thread.
pub struct WriterServerHandle {
    bound_addr: SocketAddr,
    endpoint: String,
    shared: Arc<ServerShared>,
    accept_thread: Option<JoinHandle<()>>,
}

impl WriterServer {
    /// Bind a local loopback writer server for `db_path`.
    /// `bind_addr` must be a loopback `ip:port` such as `"127.0.0.1:0"` (ephemeral port).
    pub fn bind(db_path: impl AsRef<Path>, bind_addr: &str) -> Result<Self, Error> {
        let addr: SocketAddr = bind_addr
            .trim()
            .parse()
            .map_err(|e| io_storage_err(format!("invalid bind_addr {bind_addr:?}: {e}")))?;
        if !addr.ip().is_loopback() {
            return Err(io_storage_err(format!(
                "WriterServer only binds loopback addresses (got {addr})"
            )));
        }

        let db_path = db_path.as_ref().to_path_buf();
        let (coord, _init_db) = DbCoordinator::for_path(&db_path)?;
        if coord.is_memory {
            return Err(io_storage_err(
                "WriterServer requires a file-backed SQLite database",
            ));
        }

        let listener = TcpListener::bind(addr)
            .map_err(|e| io_storage_err(format!("failed to bind WriterServer on {addr}: {e}")))?;
        let bound_addr = listener
            .local_addr()
            .map_err(|e| io_storage_err(format!("failed to read local_addr: {e}")))?;
        let token = generate_auth_token();
        let endpoint = format!("{bound_addr}#{token}");

        let server_encoder = SemanticEncoder::default_global().ok().cloned();
        let server_model_id = server_encoder
            .as_ref()
            .map(|e| e.model_id().to_owned())
            .unwrap_or_default();

        let shared = Arc::new(ServerShared {
            db_path,
            coord,
            token,
            server_model_id,
            server_encoder,
            shutdown: AtomicBool::new(false),
            counters: ServerCounters::default(),
            scope_cache: Mutex::new(HashMap::new()),
            next_conn_id: AtomicU64::new(1),
            active_streams: Mutex::new(HashMap::new()),
        });

        Ok(Self {
            listener,
            bound_addr,
            endpoint,
            shared,
        })
    }

    pub fn endpoint(&self) -> &str {
        &self.endpoint
    }

    pub fn bound_addr(&self) -> SocketAddr {
        self.bound_addr
    }

    pub fn stats(&self) -> WriterServerStats {
        WriterServerStats {
            total_requests: self.shared.counters.total_requests.load(Ordering::Relaxed),
            total_memories: self.shared.counters.total_memories.load(Ordering::Relaxed),
            active_connections: self
                .shared
                .counters
                .active_connections
                .load(Ordering::Relaxed),
            publication_pending_responses: self
                .shared
                .counters
                .publication_pending_responses
                .load(Ordering::Relaxed),
            reconcile_requests: self
                .shared
                .counters
                .reconcile_requests
                .load(Ordering::Relaxed),
        }
    }

    pub fn publication_diagnostics(&self, scope: &str) -> Option<PublicationDiagnostics> {
        let map = self.shared.scope_cache.lock().unwrap();
        map.get(scope).map(|s| s.publication_diagnostics())
    }

    /// Run the accept loop on the current thread until `shutdown()` is triggered.
    pub fn serve(&self) -> Result<(), Error> {
        run_accept_loop(&self.listener, &self.shared);
        Ok(())
    }

    /// Start the accept loop on a dedicated background thread and return a shutdown handle.
    pub fn start_background(self) -> WriterServerHandle {
        let listener = self.listener;
        let shared = Arc::clone(&self.shared);
        let handle = thread::Builder::new()
            .name("cortex-writer-accept".into())
            .spawn(move || {
                run_accept_loop(&listener, &shared);
            })
            .expect("spawn cortex writer accept thread");
        WriterServerHandle {
            bound_addr: self.bound_addr,
            endpoint: self.endpoint,
            shared: self.shared,
            accept_thread: Some(handle),
        }
    }
}

fn run_accept_loop(listener: &TcpListener, shared: &Arc<ServerShared>) {
    let mut workers: Vec<JoinHandle<()>> = Vec::new();
    for incoming in listener.incoming() {
        if shared.shutdown.load(Ordering::Acquire) {
            break;
        }
        match incoming {
            Ok(stream) => {
                if shared.shutdown.load(Ordering::Acquire) {
                    break;
                }
                let s = Arc::clone(shared);
                if let Ok(h) = thread::Builder::new()
                    .name("cortex-writer-client".into())
                    .spawn(move || handle_client_connection(stream, s))
                {
                    workers.push(h);
                }
            }
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
        // Reap finished client threads opportunistically.
        workers.retain(|h| !h.is_finished());
    }
    for h in workers {
        let _ = h.join();
    }
}

impl WriterServerHandle {
    pub fn endpoint(&self) -> &str {
        &self.endpoint
    }

    pub fn stats(&self) -> WriterServerStats {
        WriterServerStats {
            total_requests: self.shared.counters.total_requests.load(Ordering::Relaxed),
            total_memories: self.shared.counters.total_memories.load(Ordering::Relaxed),
            active_connections: self
                .shared
                .counters
                .active_connections
                .load(Ordering::Relaxed),
            publication_pending_responses: self
                .shared
                .counters
                .publication_pending_responses
                .load(Ordering::Relaxed),
            reconcile_requests: self
                .shared
                .counters
                .reconcile_requests
                .load(Ordering::Relaxed),
        }
    }

    pub fn publication_diagnostics(&self, scope: &str) -> Option<PublicationDiagnostics> {
        let map = self.shared.scope_cache.lock().unwrap();
        map.get(scope).map(|s| s.publication_diagnostics())
    }

    pub fn shutdown(&mut self) {
        if self.shared.shutdown.swap(true, Ordering::AcqRel) {
            return;
        }
        // Close all active client streams so idle read loops exit immediately instead of
        // waiting on their read timeout.
        {
            let streams = self.shared.active_streams.lock().unwrap();
            for s in streams.values() {
                let _ = s.shutdown(std::net::Shutdown::Both);
            }
        }
        // Wake blocking `listener.accept()`.
        let _ = TcpStream::connect_timeout(&self.bound_addr, Duration::from_millis(200));
        if let Some(handle) = self.accept_thread.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for WriterServerHandle {
    fn drop(&mut self) {
        self.shutdown();
    }
}
