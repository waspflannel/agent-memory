use std::fs::{self, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

use super::{ScopeIndex, SidecarAppendOutcome, SidecarDiskState, SortedBlock, atom_sort_key};
use crate::core::atom::{ATOM_VERSION, Atom};

pub(super) const SIDECAR_MAGIC: &[u8; 8] = b"CRTXIDX1";
pub(super) const SIDECAR_HEADER_LEN: usize = 32;
pub(super) const ATOM_BYTES: usize = 48;
const ATOM_DELTA_MAGIC: &[u8; 4] = b"ADLT";
const ATOM_DELTA_HEADER_LEN: usize = 16;
const ATOM_DELTA_CHECKSUM_LEN: usize = 8;

static TMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

impl ScopeIndex {
    fn inspect_delta_tail_in_file(
        file: &mut fs::File,
        from_offset: u64,
        file_len: u64,
    ) -> Option<(i64, usize)> {
        use std::io::{Seek, SeekFrom};
        if file_len < from_offset {
            return None;
        }
        if file_len == from_offset {
            return Some((0, 0));
        }
        let tail_len = usize::try_from(file_len - from_offset).ok()?;
        file.seek(SeekFrom::Start(from_offset)).ok()?;
        let mut data = vec![0u8; tail_len];
        file.read_exact(&mut data).ok()?;

        let mut cursor = 0usize;
        let mut max_pos = 0i64;
        let mut count = 0usize;
        while cursor < data.len() {
            let remaining = data.len() - cursor;
            if remaining < ATOM_DELTA_HEADER_LEN + ATOM_DELTA_CHECKSUM_LEN {
                return None;
            }
            if &data[cursor..cursor + 4] != ATOM_DELTA_MAGIC {
                return None;
            }
            let position = i64::from_le_bytes(data[cursor + 4..cursor + 12].try_into().ok()?);
            let has_atom = data[cursor + 12];
            let retire_count =
                u16::from_le_bytes(data[cursor + 13..cursor + 15].try_into().ok()?) as usize;
            let reserved = data[cursor + 15];
            if position < 0 || has_atom > 1 || reserved != 0 {
                return None;
            }
            let atom_bytes = if has_atom == 1 { ATOM_BYTES } else { 0 };
            let body_len = atom_bytes.checked_add(retire_count.checked_mul(16)?)?;
            let payload_end = cursor
                .checked_add(ATOM_DELTA_HEADER_LEN)?
                .checked_add(body_len)?;
            let frame_end = payload_end.checked_add(ATOM_DELTA_CHECKSUM_LEN)?;
            if frame_end > data.len() {
                return None;
            }
            let expected_cksum =
                u64::from_le_bytes(data[payload_end..frame_end].try_into().ok()?);
            if fnv1a_64(&data[cursor..payload_end]) != expected_cksum {
                return None;
            }
            max_pos = max_pos.max(position);
            count += 1;
            cursor = frame_end;
        }
        Some((max_pos, count))
    }

    /// Walk ONLY the 32-byte `.atoms` header and block counts on an already-open file
    /// to discover `(base_through, base_end_offset, base_atom_count)` without reading atom payloads.
    fn inspect_base_layout_in_file(
        file: &mut fs::File,
        file_len: u64,
    ) -> Option<(i64, u64, usize)> {
        use std::io::{Seek, SeekFrom};
        if file_len < SIDECAR_HEADER_LEN as u64 {
            return None;
        }
        file.seek(SeekFrom::Start(0)).ok()?;
        let mut hdr = [0u8; SIDECAR_HEADER_LEN];
        file.read_exact(&mut hdr).ok()?;
        if &hdr[0..8] != SIDECAR_MAGIC || hdr[8] != ATOM_VERSION || hdr[9..12] != [0, 0, 0] {
            return None;
        }
        let base_through = i64::from_le_bytes(hdr[12..20].try_into().ok()?);
        if base_through < 0 {
            return None;
        }
        let retired_count = u32::from_le_bytes(hdr[20..24].try_into().ok()?) as u64;
        let block_count = u32::from_le_bytes(hdr[24..28].try_into().ok()?) as usize;
        let hot_count = u32::from_le_bytes(hdr[28..32].try_into().ok()?) as u64;

        let mut offset = (SIDECAR_HEADER_LEN as u64).checked_add(retired_count.checked_mul(16)?)?;
        if offset > file_len {
            return None;
        }
        let mut base_atoms = usize::try_from(hot_count).ok()?;
        let mut count_buf = [0u8; 4];
        for _ in 0..block_count {
            if offset.checked_add(4)? > file_len {
                return None;
            }
            file.seek(SeekFrom::Start(offset)).ok()?;
            file.read_exact(&mut count_buf).ok()?;
            let atom_count = u32::from_le_bytes(count_buf) as u64;
            offset = offset
                .checked_add(4)?
                .checked_add(atom_count.checked_mul(ATOM_BYTES as u64)?)?;
            if offset > file_len {
                return None;
            }
            base_atoms = base_atoms.checked_add(usize::try_from(atom_count).ok()?)?;
        }
        offset = offset.checked_add(hot_count.checked_mul(ATOM_BYTES as u64)?)?;
        if offset > file_len {
            return None;
        }
        Some((base_through, offset, base_atoms))
    }

    /// Inspect an already-open `.atoms` sidecar file using cached cursor metadata when possible,
    /// transparently handling both cross-process delta appends and cross-process compactions
    /// on the exact same open handle.
    pub fn inspect_open_file(
        file: &mut fs::File,
        expected_len: Option<u64>,
        prev_through: i64,
        prev_appended: usize,
        prev_total: usize,
    ) -> Option<SidecarDiskState> {
        let file_len = file.metadata().ok()?.len();
        if file_len < SIDECAR_HEADER_LEN as u64 {
            return None;
        }
        if let Some(exp) = expected_len {
            if file_len == exp {
                return Some(SidecarDiskState {
                    disk_through: prev_through,
                    appended_records: prev_appended,
                    total_records: prev_total,
                    file_len,
                    header_reloaded: false,
                });
            }
            if file_len > exp {
                if let Some((tail_max, tail_count)) =
                    Self::inspect_delta_tail_in_file(file, exp, file_len)
                {
                    return Some(SidecarDiskState {
                        disk_through: prev_through.max(tail_max),
                        appended_records: prev_appended.saturating_add(tail_count),
                        total_records: prev_total.saturating_add(tail_count),
                        file_len,
                        header_reloaded: false,
                    });
                }
            }
        }

        // Another process compacted or cursor was uninitialized: read base header + any tail deltas.
        let (base_through, base_end, base_atoms) =
            Self::inspect_base_layout_in_file(file, file_len)?;
        let (tail_max, tail_count) = Self::inspect_delta_tail_in_file(file, base_end, file_len)?;
        Some(SidecarDiskState {
            disk_through: base_through.max(tail_max),
            appended_records: tail_count,
            total_records: base_atoms.saturating_add(tail_count),
            file_len,
            header_reloaded: true,
        })
    }

    /// Append delta frames to an append-opened `.atoms` file handle in one write syscall.
    /// Returns `Ok(Some(bytes_written))` on success, or `Ok(None)` if a frame cannot be encoded as delta.
    pub fn append_deltas_to_open_file(
        file: &mut fs::File,
        frames: &[(i64, Option<&Atom>, &[(u64, u64)])],
    ) -> io::Result<Option<u64>> {
        if frames.is_empty() {
            return Ok(Some(0));
        }
        let mut buf = Vec::with_capacity(
            frames.len() * (ATOM_DELTA_HEADER_LEN + ATOM_BYTES + ATOM_DELTA_CHECKSUM_LEN),
        );
        for &(position, atom, retires) in frames {
            if !Self::encode_delta_frame_into(position, atom, retires, &mut buf) {
                return Ok(None);
            }
        }
        file.write_all(&buf)?;
        Ok(Some(buf.len() as u64))
    }

    fn encode_delta_frame_into(
        position: i64,
        atom: Option<&Atom>,
        retires: &[(u64, u64)],
        out: &mut Vec<u8>,
    ) -> bool {
        if retires.len() > u16::MAX as usize {
            return false;
        }
        let start = out.len();
        let has_atom = u8::from(atom.is_some());
        let body_len = (if atom.is_some() { ATOM_BYTES } else { 0 }) + retires.len() * 16;
        out.reserve(ATOM_DELTA_HEADER_LEN + body_len + ATOM_DELTA_CHECKSUM_LEN);
        out.extend_from_slice(ATOM_DELTA_MAGIC);
        out.extend_from_slice(&position.to_le_bytes());
        out.push(has_atom);
        out.extend_from_slice(&(retires.len() as u16).to_le_bytes());
        out.push(0u8);
        if let Some(a) = atom {
            out.extend_from_slice(a.as_bytes());
        }
        for &(target, by_pos) in retires {
            out.extend_from_slice(&target.to_le_bytes());
            out.extend_from_slice(&by_pos.to_le_bytes());
        }
        let checksum = fnv1a_64(&out[start..]);
        out.extend_from_slice(&checksum.to_le_bytes());
        true
    }

    /// Inspect checksum-valid `ADLT` delta frames appended to `path` starting at `from_offset`.
    /// Returns `Some((max_pos, frame_count, file_len))` if all bytes in `from_offset..file_len`
    /// form valid delta frames.
    pub fn inspect_delta_tail(path: &Path, from_offset: u64) -> Option<(i64, usize, u64)> {
        use std::io::{Seek, SeekFrom};
        let mut file = fs::File::open(path).ok()?;
        let file_len = file.metadata().ok()?.len();
        if file_len <= from_offset {
            return None;
        }
        let tail_len = usize::try_from(file_len - from_offset).ok()?;
        file.seek(SeekFrom::Start(from_offset)).ok()?;
        let mut data = vec![0u8; tail_len];
        file.read_exact(&mut data).ok()?;

        let mut cursor = 0usize;
        let mut max_pos = 0i64;
        let mut count = 0usize;
        while cursor < data.len() {
            let remaining = data.len() - cursor;
            if remaining < ATOM_DELTA_HEADER_LEN + ATOM_DELTA_CHECKSUM_LEN {
                return None;
            }
            if &data[cursor..cursor + 4] != ATOM_DELTA_MAGIC {
                return None;
            }
            let position = i64::from_le_bytes(data[cursor + 4..cursor + 12].try_into().ok()?);
            let has_atom = data[cursor + 12];
            let retire_count =
                u16::from_le_bytes(data[cursor + 13..cursor + 15].try_into().ok()?) as usize;
            let reserved = data[cursor + 15];
            if position < 0 || has_atom > 1 || reserved != 0 {
                return None;
            }
            let atom_bytes = if has_atom == 1 { ATOM_BYTES } else { 0 };
            let body_len = atom_bytes.checked_add(retire_count.checked_mul(16)?)?;
            let payload_end = cursor
                .checked_add(ATOM_DELTA_HEADER_LEN)?
                .checked_add(body_len)?;
            let frame_end = payload_end.checked_add(ATOM_DELTA_CHECKSUM_LEN)?;
            if frame_end > data.len() {
                return None;
            }
            let expected_cksum =
                u64::from_le_bytes(data[payload_end..frame_end].try_into().ok()?);
            if fnv1a_64(&data[cursor..payload_end]) != expected_cksum {
                return None;
            }
            max_pos = max_pos.max(position);
            count += 1;
            cursor = frame_end;
        }
        if count == 0 {
            return None;
        }
        Some((max_pos, count, file_len))
    }

    /// Append a batch of delta frames in one single file open + write syscall.
    /// When `expected_len` is `Some(len)` and the file's current length differs,
    /// returns `Ok(SidecarAppendOutcome::LengthChanged(actual_len))` without writing.
    pub fn append_deltas_batch(
        &mut self,
        frames: &[(i64, Option<&Atom>, &[(u64, u64)])],
        expected_len: Option<u64>,
    ) -> io::Result<SidecarAppendOutcome> {
        if frames.is_empty() {
            return Ok(SidecarAppendOutcome::NeedsSnapshot);
        }
        let Some(ref path) = self.sidecar_path else {
            return Ok(SidecarAppendOutcome::NeedsSnapshot);
        };
        let mut buf = Vec::with_capacity(
            frames.len() * (ATOM_DELTA_HEADER_LEN + ATOM_BYTES + ATOM_DELTA_CHECKSUM_LEN),
        );
        for &(position, atom, retires) in frames {
            if !Self::encode_delta_frame_into(position, atom, retires, &mut buf) {
                return Ok(SidecarAppendOutcome::NeedsSnapshot);
            }
        }
        let mut file = match OpenOptions::new().append(true).open(path) {
            Ok(f) => f,
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                return Ok(SidecarAppendOutcome::NeedsSnapshot);
            }
            Err(err) => return Err(err),
        };
        let current_len = match file.metadata() {
            Ok(m) if m.len() >= SIDECAR_HEADER_LEN as u64 => m.len(),
            _ => return Ok(SidecarAppendOutcome::NeedsSnapshot),
        };
        if let Some(exp) = expected_len {
            if current_len != exp {
                return Ok(SidecarAppendOutcome::LengthChanged(current_len));
            }
        }
        file.write_all(&buf)?;
        self.appended_records += frames.len();
        self.sidecar_has_base = true;
        Ok(SidecarAppendOutcome::Appended(current_len + buf.len() as u64))
    }

    pub fn append_delta(
        &mut self,
        position: i64,
        atom: Option<&Atom>,
        retires: &[(u64, u64)],
    ) -> io::Result<()> {
        let Some(_) = self.sidecar_path else {
            return Ok(());
        };
        if !self.sidecar_has_base || self.needs_compaction() || retires.len() > u16::MAX as usize {
            return self.save_sidecar();
        }
        match self.append_deltas_batch(&[(position, atom, retires)], None)? {
            SidecarAppendOutcome::Appended(_) => Ok(()),
            SidecarAppendOutcome::LengthChanged(_) | SidecarAppendOutcome::NeedsSnapshot => {
                self.save_sidecar()
            }
        }
    }

    pub fn save_sidecar(&mut self) -> io::Result<()> {
        self.save_sidecar_with_meta().map(|_| ())
    }

    /// Write a clean compacted `.atoms` snapshot and return `Some((file_len, header_hash))`.
    pub fn save_sidecar_with_meta(&mut self) -> io::Result<Option<(u64, u64)>> {
        let Some(ref path) = self.sidecar_path else {
            return Ok(None);
        };
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }

        let buf = self.encode_sidecar()?;
        let header_hash = fnv1a_64(&buf[..SIDECAR_HEADER_LEN]);
        let file_len = buf.len() as u64;
        let tmp_path = temp_sidecar_path(path);
        fs::write(&tmp_path, &buf)?;

        let res = match fs::rename(&tmp_path, path) {
            Ok(()) => Ok(()),
            Err(_) => {
                // On Windows, replacing an existing file via rename can fail if briefly locked
                // or not overwritten; fall back to removing/retrying and direct overwrite.
                let _ = fs::remove_file(path);
                if fs::rename(&tmp_path, path).is_ok() {
                    Ok(())
                } else {
                    let write_res = fs::write(path, &buf);
                    let _ = fs::remove_file(&tmp_path);
                    write_res
                }
            }
        };
        res?;
        self.appended_records = 0;
        self.needs_compact = false;
        self.sidecar_has_base = true;
        Ok(Some((file_len, header_hash)))
    }

    fn encode_sidecar(&self) -> io::Result<Vec<u8>> {
        let retired_count = u32::try_from(self.retired_at.len())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "too many retired entries"))?;
        let block_count = u32::try_from(self.sorted_blocks.len())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "too many sorted blocks"))?;
        let hot_count = u32::try_from(self.hot_buffer.len())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "too many hot atoms"))?;

        let block_bytes: usize = self
            .sorted_blocks
            .iter()
            .map(|b| 4 + b.atoms.len() * ATOM_BYTES)
            .sum();
        let total_size = SIDECAR_HEADER_LEN
            + self.retired_at.len() * 16
            + block_bytes
            + self.hot_buffer.len() * ATOM_BYTES;

        let mut buf = Vec::with_capacity(total_size);
        buf.extend_from_slice(SIDECAR_MAGIC);
        buf.push(ATOM_VERSION);
        buf.extend_from_slice(&[0u8; 3]);
        buf.extend_from_slice(&self.indexed_through.to_le_bytes());
        buf.extend_from_slice(&retired_count.to_le_bytes());
        buf.extend_from_slice(&block_count.to_le_bytes());
        buf.extend_from_slice(&hot_count.to_le_bytes());

        let mut retired_pairs: Vec<(u64, u64)> =
            self.retired_at.iter().map(|(&k, &v)| (k, v)).collect();
        retired_pairs.sort_unstable_by_key(|&(target, _)| target);
        for (target, by_pos) in retired_pairs {
            buf.extend_from_slice(&target.to_le_bytes());
            buf.extend_from_slice(&by_pos.to_le_bytes());
        }

        for block in &self.sorted_blocks {
            let count = u32::try_from(block.atoms.len())
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "sorted block too large"))?;
            buf.extend_from_slice(&count.to_le_bytes());
            for atom in &block.atoms {
                buf.extend_from_slice(atom.as_bytes());
            }
        }

        for atom in &self.hot_buffer {
            buf.extend_from_slice(atom.as_bytes());
        }

        Ok(buf)
    }

    pub(super) fn decode_sidecar(data: &[u8], sidecar_path: Option<PathBuf>) -> Option<(Self, Option<usize>)> {
        if data.len() < SIDECAR_HEADER_LEN {
            return None;
        }
        if &data[0..8] != SIDECAR_MAGIC {
            return None;
        }
        if data[8] != ATOM_VERSION {
            return None;
        }
        if data[9..12] != [0, 0, 0] {
            return None;
        }

        let indexed_through = i64::from_le_bytes(data[12..20].try_into().ok()?);
        if indexed_through < 0 {
            return None;
        }
        let retired_count = u32::from_le_bytes(data[20..24].try_into().ok()?) as usize;
        let block_count = u32::from_le_bytes(data[24..28].try_into().ok()?) as usize;
        let hot_count = u32::from_le_bytes(data[28..32].try_into().ok()?) as usize;

        let mut cursor = SIDECAR_HEADER_LEN;
        let mut index = Self::new(sidecar_path);
        index.indexed_through = indexed_through;

        let retired_bytes = retired_count.checked_mul(16)?;
        let retired_end = cursor.checked_add(retired_bytes)?;
        if retired_end > data.len() {
            return None;
        }
        index.retired_at.reserve(retired_count);
        for chunk in data[cursor..retired_end].chunks_exact(16) {
            let target = u64::from_le_bytes(chunk[0..8].try_into().ok()?);
            let by_pos = u64::from_le_bytes(chunk[8..16].try_into().ok()?);
            index.retire(target, by_pos);
        }
        cursor = retired_end;

        // Validate minimum bytes needed for block headers before reserving.
        if cursor.checked_add(block_count.checked_mul(4)?)? > data.len() {
            return None;
        }
        let mut min_jid = u64::MAX;
        let mut max_jid = 0u64;
        let mut has_base_atoms = false;

        index.sorted_blocks.reserve(block_count);
        for _ in 0..block_count {
            let header_end = cursor.checked_add(4)?;
            let count_bytes: [u8; 4] = data.get(cursor..header_end)?.try_into().ok()?;
            let atom_count = u32::from_le_bytes(count_bytes) as usize;
            cursor = header_end;

            let atoms_bytes = atom_count.checked_mul(ATOM_BYTES)?;
            let atoms_end = cursor.checked_add(atoms_bytes)?;
            if atoms_end > data.len() {
                return None;
            }
            let mut atoms = Vec::with_capacity(atom_count);
            for raw in data[cursor..atoms_end].chunks_exact(ATOM_BYTES) {
                let atom = Atom::from_bytes(raw)?;
                let jid = atom.journal_id();
                if jid < min_jid {
                    min_jid = jid;
                }
                if jid > max_jid {
                    max_jid = jid;
                }
                atoms.push(atom);
            }
            if !atoms.is_empty() {
                has_base_atoms = true;
            }
            if !atoms.is_sorted_by_key(atom_sort_key) {
                return None;
            }
            index.sorted_blocks.push(SortedBlock { atoms });
            cursor = atoms_end;
        }

        let hot_bytes = hot_count.checked_mul(ATOM_BYTES)?;
        let hot_end = cursor.checked_add(hot_bytes)?;
        if hot_end > data.len() {
            return None;
        }
        index.hot_buffer.reserve(hot_count);
        for raw in data[cursor..hot_end].chunks_exact(ATOM_BYTES) {
            let atom = Atom::from_bytes(raw)?;
            let jid = atom.journal_id();
            if jid < min_jid {
                min_jid = jid;
            }
            if jid > max_jid {
                max_jid = jid;
            }
            index.hot_buffer.push(atom);
        }
        if !index.hot_buffer.is_empty() {
            has_base_atoms = true;
            index.hot_buffer_jid_sorted = index
                .hot_buffer
                .windows(2)
                .all(|pair| pair[0].journal_id() <= pair[1].journal_id());
        }
        if has_base_atoms {
            index.min_journal_id = Some(min_jid);
            index.max_journal_id = Some(max_jid);
        }
        cursor = hot_end;

        let mut truncate_to: Option<usize> = None;
        while cursor < data.len() {
            let remaining = data.len() - cursor;
            if remaining < ATOM_DELTA_HEADER_LEN + ATOM_DELTA_CHECKSUM_LEN {
                truncate_to = Some(cursor);
                break;
            }
            if &data[cursor..cursor + 4] != ATOM_DELTA_MAGIC {
                truncate_to = Some(cursor);
                break;
            }
            let position = i64::from_le_bytes(data[cursor + 4..cursor + 12].try_into().ok()?);
            let has_atom = data[cursor + 12];
            let retire_count =
                u16::from_le_bytes(data[cursor + 13..cursor + 15].try_into().ok()?) as usize;
            let reserved = data[cursor + 15];
            if position < 0 || has_atom > 1 || reserved != 0 {
                truncate_to = Some(cursor);
                break;
            }

            let atom_bytes = if has_atom == 1 { ATOM_BYTES } else { 0 };
            let Some(retire_bytes) = retire_count.checked_mul(16) else {
                truncate_to = Some(cursor);
                break;
            };
            let Some(body_len) = atom_bytes.checked_add(retire_bytes) else {
                truncate_to = Some(cursor);
                break;
            };
            let Some(payload_end) = cursor
                .checked_add(ATOM_DELTA_HEADER_LEN)
                .and_then(|v| v.checked_add(body_len))
            else {
                truncate_to = Some(cursor);
                break;
            };
            let Some(frame_end) = payload_end.checked_add(ATOM_DELTA_CHECKSUM_LEN) else {
                truncate_to = Some(cursor);
                break;
            };
            if frame_end > data.len() {
                truncate_to = Some(cursor);
                break;
            }

            let expected_cksum =
                u64::from_le_bytes(data[payload_end..frame_end].try_into().ok()?);
            if fnv1a_64(&data[cursor..payload_end]) != expected_cksum {
                truncate_to = Some(cursor);
                break;
            }

            let mut body_cursor = cursor + ATOM_DELTA_HEADER_LEN;
            let parsed_atom = if has_atom == 1 {
                let Some(atom) = Atom::from_bytes(&data[body_cursor..body_cursor + ATOM_BYTES])
                else {
                    truncate_to = Some(cursor);
                    break;
                };
                body_cursor += ATOM_BYTES;
                Some(atom)
            } else {
                None
            };

            if position <= index.indexed_through {
                return None;
            }

            if let Some(atom) = parsed_atom {
                index.push(atom, position);
            }
            for chunk in data[body_cursor..payload_end].chunks_exact(16) {
                let target = u64::from_le_bytes(chunk[0..8].try_into().ok()?);
                let by_pos = u64::from_le_bytes(chunk[8..16].try_into().ok()?);
                index.retire(target, by_pos);
            }
            if position > index.indexed_through {
                index.indexed_through = position;
            }
            index.appended_records += 1;
            cursor = frame_end;
        }

        index.sidecar_has_base = true;
        Some((index, truncate_to))
    }
}

pub(super) fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn temp_sidecar_path(path: &Path) -> PathBuf {
    let seq = TMP_FILE_COUNTER.fetch_add(1, AtomicOrdering::Relaxed);
    let pid = std::process::id();
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("cortex.atoms");
    let tmp_name = format!("{name}.tmp.{pid}.{seq}");
    match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(tmp_name),
        _ => PathBuf::from(tmp_name),
    }
}

