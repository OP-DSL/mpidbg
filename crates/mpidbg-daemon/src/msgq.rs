//! MPI message-queue extraction for one rank (`WI-011`).
//!
//! Two sources, merged into one `MsgQueueWire`:
//! 1. The MPI library's own debugger plugin (`mqs_*` interface, Open MPI `libompi_dbg_msgq.so`,
//!    MPICH `libtvmpich.so`) `dlopen()`ed into this (Apache-2.0, `ADR-002`) daemon. We act as the
//!    host debugger: types/field offsets come from the MPI library's DWARF, symbols from its ELF
//!    tables, and target memory from `/proc/<pid>/mem` (no GDB round trips).
//! 2. The `PMPI` tracker shared-memory table (`run --msgq`), which also knows which operations the
//!    rank is *waiting* on and per-channel counters (unexpected-message derivation).

use mpidbg_protocol::{
    CartWire, CollectiveCallWire, CommInfoWire, MsgChannelWire, MsgOpClass, MsgOpStatus, MsgOpWire,
    MsgQueueWire, MsgWait, P2pCallWire, StackFrameWire, WinWire,
};
use std::path::{Path, PathBuf};

/// Shared-memory prefix of the tracker's per-process tables for `session_id`.
pub fn tracker_prefix(session_id: &str) -> String {
    format!("/dev/shm/mpidbg-msgq-{session_id}-")
}

/// Normalizes an MPI binding frame name (`PMPI_Ssend`, `mpi_ssend_`, `mpi_recv_f08_`, `MPI_SSEND`)
/// to `MPI_Ssend`.
pub fn normalize_mpi_call(func: &str) -> Option<String> {
    let f = func.trim_start_matches('_');
    let lower = f.to_ascii_lowercase();
    let rest = lower
        .strip_prefix("pmpi_")
        .or_else(|| lower.strip_prefix("mpi_"))?;
    let rest = rest.trim_end_matches('_');
    let rest = rest
        .strip_suffix("_f08ts")
        .or_else(|| rest.strip_suffix("_f08"))
        .unwrap_or(rest);
    if rest.is_empty() || rest.contains("..") {
        return None;
    }
    let mut out = String::from("MPI_");
    let mut cs = rest.chars();
    out.extend(cs.next().map(|c| c.to_ascii_uppercase()));
    out.extend(cs);
    Some(out)
}

/// Calls in which a rank cannot make progress on its own.
pub fn is_blocking_mpi_call(call: &str) -> bool {
    matches!(
        call,
        "MPI_Send"
            | "MPI_Ssend"
            | "MPI_Bsend"
            | "MPI_Rsend"
            | "MPI_Recv"
            | "MPI_Sendrecv"
            | "MPI_Sendrecv_replace"
            | "MPI_Probe"
            | "MPI_Mprobe"
            | "MPI_Mrecv"
            | "MPI_Wait"
            | "MPI_Waitall"
            | "MPI_Waitany"
            | "MPI_Waitsome"
            | "MPI_Barrier"
            | "MPI_Bcast"
            | "MPI_Reduce"
            | "MPI_Allreduce"
            | "MPI_Gather"
            | "MPI_Gatherv"
            | "MPI_Scatter"
            | "MPI_Scatterv"
            | "MPI_Allgather"
            | "MPI_Allgatherv"
            | "MPI_Alltoall"
            | "MPI_Alltoallv"
            | "MPI_Alltoallw"
            | "MPI_Reduce_scatter"
            | "MPI_Reduce_scatter_block"
            | "MPI_Scan"
            | "MPI_Exscan"
            | "MPI_Finalize"
    )
}

/// The outermost (closest to user code) blocking MPI call on a stack, innermost frame first.
pub fn blocked_in_from_frames(frames: &[StackFrameWire]) -> Option<String> {
    frames
        .iter()
        .filter_map(|f| normalize_mpi_call(&f.func))
        .rfind(|c| is_blocking_mpi_call(c))
}

// ------------------------------------------------------------------------------- PMPI tracker

const MQT_MAGIC: u64 = 0x4d50_4442_5155_4555;
const MQT_MAX_COMMS: usize = 64;
const MQT_MAX_OPS: usize = 512;
const MQT_MAX_CHAN: usize = 2048;
const HDR: usize = 64;
const COMMS_OFF: usize = HDR;
const OPS_OFF: usize = COMMS_OFF + MQT_MAX_COMMS * 64;
const SENT_OFF: usize = OPS_OFF + MQT_MAX_OPS * 64;
const RECVD_OFF: usize = SENT_OFF + MQT_MAX_CHAN * 32;
const TOPO_OFF: usize = RECVD_OFF + MQT_MAX_CHAN * 32;
const MQT_MAX_WINS: usize = 32;
const MQT_MAX_DIMS: usize = 4;
const WINS_OFF: usize = TOPO_OFF + MQT_MAX_COMMS * 64;
const COLL_OFF: usize = WINS_OFF + MQT_MAX_WINS * 64;
const SHM_SIZE: usize = WINS_OFF + MQT_MAX_WINS * 64;
/// Ring of the last collective calls (`WI-042`, tracker version 4): 256-byte header, 64 records of 128 bytes.
const HIST_OFF: usize = COLL_OFF + 128;
/// Header of the ring: call counter and the executable's path (for `addr2line`).
const HIST_HDR: usize = 256;
const MQT_HIST: usize = 64;
/// Ring of the last point-to-point calls (`WI-042`, tracker version 6, 256 records from version 8): 8-byte header, 64-byte records.
const P2P_OFF: usize = HIST_OFF + HIST_HDR + MQT_HIST * 128;
const MQT_P2P: usize = 256;
/// Call chain of each history record (`WI-070`, tracker version 7): 8-byte header, 64 records of 64 bytes.
const CPATH_OFF: usize = P2P_OFF + 8 + MQT_P2P * 64;
const MQT_CPATH_DEPTH: usize = 7;
/// Epoch and matched source/tag of each point-to-point call (`WI-062`, tracker version 8): 8-byte header, one 16-byte
/// record per p2p record.
const PMETA_OFF: usize = CPATH_OFF + 8 + MQT_HIST * 64;

fn u32_at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}
fn i32_at(b: &[u8], o: usize) -> i32 {
    u32_at(b, o) as i32
}
fn u64_at(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}
fn i64_at(b: &[u8], o: usize) -> i64 {
    u64_at(b, o) as i64
}
fn cstr(b: &[u8]) -> String {
    let end = b.iter().position(|c| *c == 0).unwrap_or(b.len());
    String::from_utf8_lossy(&b[..end]).into_owned()
}

/// `file.c:LINE` for offsets in the executable `exe`.
/// Uses native Rust DWARF 4/5 symbolization (`mpidbg-unwind`) first so Cray/LLVM DWARF 5 works
/// without external tools, falling back to `addr2line` and DWARF-capable GDB (`WI-071`).
pub fn symbolize(exe: &str, offsets: &[u64]) -> std::collections::HashMap<u64, String> {
    let mut out = std::collections::HashMap::new();
    let mut uniq: Vec<u64> = offsets.to_vec();
    uniq.sort_unstable();
    uniq.dedup();
    if exe.is_empty() || uniq.is_empty() {
        return out;
    }
    if let Ok(elf) = mpidbg_unwind::CachedElfModule::load(Path::new(exe)) {
        for &off in &uniq {
            let frames = elf.symbolize_svma(off, off, 0);
            if let Some(fr) = frames.iter().find(|f| f.file.is_some() && f.line.is_some()) {
                if let (Some(f), Some(ln)) =
                    (fr.fullname.as_deref().or(fr.file.as_deref()), fr.line)
                {
                    let short = elf.short_source_name(f);
                    out.insert(off, format!("{short}:{ln}"));
                }
            }
        }
    }
    let missing_after_rust: Vec<u64> = uniq
        .iter()
        .copied()
        .filter(|o| !out.contains_key(o))
        .collect();
    if missing_after_rust.is_empty() {
        return out;
    }
    let res = std::process::Command::new("addr2line")
        .arg("-e")
        .arg(exe)
        .args(missing_after_rust.iter().map(|o| format!("0x{o:x}")))
        .output();
    if let Ok(o) = res {
        let text = String::from_utf8_lossy(&o.stdout);
        for (off, line) in missing_after_rust.iter().zip(text.lines()) {
            let line = line.split(" (").next().unwrap_or(line).trim();
            if line.starts_with('?') || !line.contains(':') {
                continue;
            }
            let (file, ln) = line.rsplit_once(':').unwrap_or((line, ""));
            let base = file.rsplit('/').next().unwrap_or(file);
            out.insert(*off, format!("{base}:{ln}"));
        }
    }
    // Old binutils cannot read DWARF 5 (Cray/LLVM default): ask a DWARF-capable GDB (`WI-071`).
    let missing: Vec<u64> = uniq
        .iter()
        .copied()
        .filter(|o| !out.contains_key(o))
        .collect();
    if !missing.is_empty() {
        let exe_path = Path::new(exe);
        let dwarf = mpidbg_unwind::dwarf_level_for_gdb(exe_path);
        let gdb_prog = mpidbg_gdbmi::select_gdb_for_exe(exe_path, dwarf).program;
        let mut cmd = std::process::Command::new(&gdb_prog);
        cmd.args(["-batch", "-nx", "-q"]);
        for o in &missing {
            cmd.arg("-ex").arg(format!("info line *0x{o:x}"));
        }
        if let Ok(o) = cmd.arg(exe).output() {
            let text = String::from_utf8_lossy(&o.stdout);
            let answers = text
                .lines()
                .filter(|l| l.starts_with("Line ") || l.starts_with("No line number"));
            for (off, line) in missing.iter().zip(answers) {
                // `Line 17 of "pm_bcast_root.c" starts at address ...`
                if let Some(rest) = line.strip_prefix("Line ") {
                    let n = rest.split_whitespace().next().unwrap_or("");
                    let file = rest.split('"').nth(1).unwrap_or("");
                    let base = file.rsplit('/').next().unwrap_or(file);
                    if !base.is_empty() && !n.is_empty() {
                        out.insert(*off, format!("{base}:{n}"));
                    }
                }
            }
        }
    }
    out
}

/// Reads a consistent copy of a tracker table (seqlock retry).
fn read_tracker_bytes(path: &Path) -> Option<Vec<u8>> {
    // `/dev/shm` is world-writable and the file name is predictable: only believe a file this user owns.
    if !crate::node_manager::is_own_regular_file(path) {
        return None;
    }
    for _ in 0..50 {
        let b = std::fs::read(path).ok()?;
        if b.len() < SHM_SIZE || u64_at(&b, 0) != MQT_MAGIC {
            return None;
        }
        let s1 = u32_at(&b, 24);
        if s1.is_multiple_of(2) {
            let again = std::fs::read(path).ok()?;
            if u32_at(&again, 24) == s1 {
                return Some(b);
            }
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    std::fs::read(path).ok()
}

/// Parses a tracker table into a queue snapshot.
pub fn read_tracker(path: &Path) -> Option<MsgQueueWire> {
    let b = read_tracker_bytes(path)?;
    let world_size = i32_at(&b, 16);
    let n_comms = (u32_at(&b, 28) as usize).min(MQT_MAX_COMMS);
    let blocked = cstr(&b[32..64]);
    let comms: Vec<(String, i64, u64)> = (0..n_comms)
        .map(|i| {
            let o = COMMS_OFF + i * 64;
            (
                cstr(&b[o + 16..o + 64]),
                i64::from(i32_at(&b, o + 8)),
                u64_at(&b, o),
            )
        })
        .collect();
    let comm_of = |slot: i32| -> (String, u64) {
        usize::try_from(slot)
            .ok()
            .and_then(|s| comms.get(s))
            .map(|c| (c.0.clone(), c.2))
            .unwrap_or_else(|| ("?".into(), 0))
    };
    let mut ops: Vec<(u64, MsgOpWire)> = Vec::new();
    for i in 0..MQT_MAX_OPS {
        let o = OPS_OFF + i * 64;
        let kind = u32_at(&b, o);
        if kind == 0 {
            continue;
        }
        let wait = match u32_at(&b, o + 4) {
            1 => MsgWait::All,
            2 => MsgWait::Any,
            _ => MsgWait::None,
        };
        let mode = u32_at(&b, o + 40);
        let blocking = u32_at(&b, o + 44) != 0;
        let (comm, comm_id) = comm_of(i32_at(&b, o + 20));
        let mut detail = match (kind, mode) {
            (1, 1) => "synchronous".to_string(),
            (1, 2) => "buffered".into(),
            (1, 3) => "ready".into(),
            (_, 4) => "probe".into(),
            _ => String::new(),
        };
        let req = u64_at(&b, o + 32);
        if !blocking && req != 0 {
            if !detail.is_empty() {
                detail.push_str(", ");
            }
            detail.push_str(&format!("request 0x{req:x}"));
        }
        ops.push((
            u64_at(&b, o + 48),
            MsgOpWire {
                class: if kind == 1 {
                    MsgOpClass::PendingSend
                } else {
                    MsgOpClass::PostedRecv
                },
                status: MsgOpStatus::Pending,
                comm,
                comm_id,
                peer: i64::from(i32_at(&b, o + 8)),
                peer_local: i64::from(i32_at(&b, o + 12)),
                tag: i64::from(i32_at(&b, o + 16)),
                bytes: u64_at(&b, o + 24) as i64,
                count: 1,
                wait,
                detail,
            },
        ));
    }
    ops.sort_by_key(|(seq, _)| *seq);
    let chans = |off: usize| -> Vec<MsgChannelWire> {
        (0..MQT_MAX_CHAN)
            .filter_map(|i| {
                let o = off + i * 32;
                let count = u64_at(&b, o + 16);
                (count > 0).then(|| {
                    let id = u64_at(&b, o);
                    MsgChannelWire {
                        comm_id: id,
                        comm: comms
                            .iter()
                            .find(|c| c.2 == id)
                            .map(|c| c.0.clone())
                            .unwrap_or_default(),
                        peer: i32_at(&b, o + 8).max(0) as u32,
                        tag: i64::from(i32_at(&b, o + 12)),
                        count,
                        bytes: u64_at(&b, o + 24),
                    }
                })
            })
            .collect()
    };
    let (sent, received) = (chans(SENT_OFF), chans(RECVD_OFF));
    let comm_info: Vec<CommInfoWire> = comms
        .iter()
        .enumerate()
        .map(|(i, (name, size, id))| {
            let o = TOPO_OFF + i * 64;
            let nd = usize::try_from(i32_at(&b, o + 4))
                .unwrap_or(0)
                .min(MQT_MAX_DIMS);
            let ints = |base: usize| -> Vec<i64> {
                (0..nd)
                    .map(|d| i64::from(i32_at(&b, o + base + d * 4)))
                    .collect()
            };
            CommInfoWire {
                id: *id,
                name: name.clone(),
                size: *size,
                local_rank: i64::from(i32_at(&b, o)),
                cart: (nd > 0).then(|| CartWire {
                    dims: ints(8),
                    periods: ints(8 + MQT_MAX_DIMS * 4)
                        .into_iter()
                        .map(|p| p != 0)
                        .collect(),
                    coords: ints(8 + 2 * MQT_MAX_DIMS * 4),
                }),
            }
        })
        .collect();
    let windows: Vec<WinWire> = (0..MQT_MAX_WINS)
        .filter_map(|i| {
            let o = WINS_OFF + i * 64;
            (i32_at(&b, o + 24) != 0).then(|| WinWire {
                name: cstr(&b[o + 32..o + 64]),
                comm: comm_of(i32_at(&b, o + 16)).0,
                base: u64_at(&b, o),
                size: u64_at(&b, o + 8),
                disp_unit: i64::from(i32_at(&b, o + 20)),
            })
        })
        .collect();
    let mut active_collective = None;
    let mut mpi_error = None;
    if b.len() >= COLL_OFF + 128 {
        let active = u32_at(&b, COLL_OFF) != 0;
        let comm_slot = i32_at(&b, COLL_OFF + 4);
        let root = i32_at(&b, COLL_OFF + 8);
        let dt_size = i32_at(&b, COLL_OFF + 12);
        let count = i64_at(&b, COLL_OFF + 16);
        let coll_seq = u32_at(&b, COLL_OFF + 24);
        let call = cstr(&b[COLL_OFF + 32..COLL_OFF + 64]);
        let err_msg = cstr(&b[COLL_OFF + 64..COLL_OFF + 128]);
        if !err_msg.is_empty() {
            mpi_error = Some(err_msg);
        }
        if active && !call.is_empty() {
            let (comm, comm_id) = comm_of(comm_slot);
            let comm_size = usize::try_from(comm_slot)
                .ok()
                .and_then(|s| comms.get(s))
                .map(|c| c.1)
                .unwrap_or_else(|| i64::from(world_size));
            active_collective = Some(CollectiveCallWire {
                call,
                comm,
                comm_id,
                comm_size,
                root,
                datatype_bytes: i64::from(dt_size),
                count,
                seq: coll_seq,
                ..Default::default()
            });
        }
    }
    let mut coll_history = Vec::new();
    if b.len() >= HIST_OFF + HIST_HDR + MQT_HIST * 128 {
        let total = u32_at(&b, HIST_OFF) as usize;
        let exe = cstr(&b[HIST_OFF + 8..HIST_OFF + HIST_HDR]);
        let start = total.saturating_sub(MQT_HIST);
        let has_chains =
            b.len() >= CPATH_OFF + 8 + MQT_HIST * 64 && u32_at(&b, CPATH_OFF) as usize == total;
        let mut offs = Vec::new();
        for i in start..total {
            let o = HIST_OFF + HIST_HDR + (i % MQT_HIST) * 128;
            if u32_at(&b, o) == 0 {
                continue;
            }
            let comm_id = u64_at(&b, o + 16);
            let (comm, comm_size) = comms
                .iter()
                .find(|c| c.2 == comm_id)
                .map(|c| (c.0.clone(), c.1))
                .unwrap_or_default();
            let ret_off = u64_at(&b, o + 32);
            if ret_off != 0 {
                offs.push(ret_off);
            }
            // The call chain, when the tracker records one (`WI-070`).
            let mut chain = Vec::new();
            if has_chains {
                let co = CPATH_OFF + 8 + (i % MQT_HIST) * 64;
                if u32_at(&b, co) != 0 {
                    let depth = (u32_at(&b, co + 4) as usize).min(MQT_CPATH_DEPTH);
                    for k in 0..depth {
                        let a = u64_at(&b, co + 8 + k * 8);
                        if a != 0 {
                            chain.push(a);
                            offs.push(a);
                        }
                    }
                }
            }
            coll_history.push((
                (ret_off, chain),
                CollectiveCallWire {
                    call: cstr(&b[o + 40..o + 72]),
                    comm,
                    comm_id,
                    comm_size,
                    root: i32_at(&b, o + 8),
                    datatype_bytes: i64::from(i32_at(&b, o + 12)),
                    count: i64_at(&b, o + 24),
                    seq: u32_at(&b, o + 4),
                    datatype_name: cstr(&b[o + 72..o + 104]),
                    op: cstr(&b[o + 104..o + 128]),
                    location: String::new(),
                    path: Vec::new(),
                },
            ));
        }
        let names = symbolize(&exe, &offs);
        for ((off, chain), c) in coll_history.iter_mut() {
            if let Some(l) = names.get(off) {
                c.location = l.clone();
            }
            c.path = chain.iter().filter_map(|a| names.get(a).cloned()).collect();
        }
    }
    let coll_history: Vec<CollectiveCallWire> = coll_history.into_iter().map(|(_, c)| c).collect();
    let mut p2p_history = Vec::new();
    let mut p2p_total = 0u32;
    if b.len() >= P2P_OFF + 8 + MQT_P2P * 64 {
        p2p_total = u32_at(&b, P2P_OFF);
        let total = p2p_total as usize;
        let exe = cstr(&b[HIST_OFF + 8..HIST_OFF + HIST_HDR]);
        let has_meta =
            b.len() >= PMETA_OFF + 8 + MQT_P2P * 16 && u32_at(&b, PMETA_OFF) as usize == total;
        let mut offs = Vec::new();
        let mut recs = Vec::new();
        for i in total.saturating_sub(MQT_P2P)..total {
            let o = P2P_OFF + 8 + (i % MQT_P2P) * 64;
            if u32_at(&b, o) == 0 {
                continue;
            }
            let ret_off = u64_at(&b, o + 32);
            if ret_off != 0 {
                offs.push(ret_off);
            }
            let (mut epoch, mut matched_src, mut matched_tag) = (0, None, None);
            if has_meta {
                let mo = PMETA_OFF + 8 + (i % MQT_P2P) * 16;
                epoch = u32_at(&b, mo);
                let (src, tag) = (i32_at(&b, mo + 4), i32_at(&b, mo + 8));
                matched_src = (src >= 0).then_some(src);
                matched_tag = (tag >= 0).then_some(tag);
            }
            recs.push((
                ret_off,
                P2pCallWire {
                    send: u32_at(&b, o + 4) != 0,
                    peer: i32_at(&b, o + 8),
                    tag: i32_at(&b, o + 12),
                    comm_id: u64_at(&b, o + 16),
                    count: i64_at(&b, o + 24),
                    datatype_name: cstr(&b[o + 40..o + 64]),
                    location: String::new(),
                    epoch,
                    matched_src,
                    matched_tag,
                },
            ));
        }
        let names = symbolize(&exe, &offs);
        for (off, c) in recs {
            let mut c = c;
            if let Some(l) = names.get(&off) {
                c.location = l.clone();
            }
            p2p_history.push(c);
        }
    }
    let mut notes = Vec::new();
    if let Some(err) = &mpi_error {
        notes.push(format!("MPI_ERROR: {err}"));
    }
    Some(MsgQueueWire {
        comm_info,
        windows,
        sources: vec!["PMPI tracker".into()],
        blocked_in: (!blocked.is_empty()).then_some(blocked),
        comms,
        ops: ops.into_iter().map(|(_, o)| o).collect(),
        sent,
        received,
        world_size: u32::try_from(world_size).ok().filter(|w| *w > 0),
        notes,
        active_collective,
        mpi_error,
        coll_history,
        p2p_history,
        p2p_total,
    })
}

/// Combines tracker and `mqs` DLL views of the same rank. Tracker operations carry the wait
/// semantics; DLL entries refine their status (matched/complete) and add entries the tracker did
/// not see (e.g. Fortran bindings that bypass the C `PMPI` layer).
pub fn merge_sources(tracker: Option<MsgQueueWire>, dll: Option<MsgQueueWire>) -> MsgQueueWire {
    match (tracker, dll) {
        (Some(t), None) => t,
        (None, Some(d)) => d,
        (None, None) => MsgQueueWire::default(),
        (Some(mut t), Some(d)) => {
            // Map DLL communicator ids onto the tracker's (by name, then size for the world).
            let map_id = |name: &str, size: i64| -> Option<u64> {
                t.comms
                    .iter()
                    .find(|c| c.0 == name && c.1 == size)
                    .or_else(|| t.comms.iter().find(|c| c.0 == name))
                    .map(|c| c.2)
            };
            let mut extra = Vec::new();
            for mut op in d.ops {
                let size = d
                    .comms
                    .iter()
                    .find(|c| c.2 == op.comm_id)
                    .map(|c| c.1)
                    .unwrap_or(0);
                if let Some(id) = map_id(&op.comm, size) {
                    op.comm_id = id;
                }
                // Same request object (nonblocking ops: `MPI_Request` is the request address), else
                // same signature.
                let addr = request_addr(&op.detail);
                let pos = t
                    .ops
                    .iter()
                    .position(|o| addr.is_some() && request_addr(&o.detail) == addr)
                    .or_else(|| {
                        t.ops.iter().position(|o| {
                            o.class == op.class
                                && o.peer == op.peer
                                && o.tag == op.tag
                                && o.comm_id == op.comm_id
                        })
                    });
                match pos.map(|i| &mut t.ops[i]) {
                    Some(o) => {
                        // The tracker knows the call has not returned; Open MPI marks a request
                        // `req_complete` as soon as a thread waits on it, so only take "matched".
                        if op.status == MsgOpStatus::Matched {
                            o.status = op.status;
                        }
                        if !op.detail.is_empty() {
                            o.detail = if o.detail.is_empty() {
                                op.detail
                            } else {
                                format!("{}; {}", o.detail, op.detail)
                            };
                        }
                    }
                    None => extra.push(op),
                }
            }
            t.ops.extend(extra);
            t.sources.extend(d.sources);
            t.notes.extend(d.notes);
            if t.blocked_in.is_none() {
                t.blocked_in = d.blocked_in;
            }
            t
        }
    }
}

/// Request address mentioned in a detail string (`request 0x..`, `Send: 0x..`, `Receive: 0x..`).
fn request_addr(detail: &str) -> Option<u64> {
    detail.split([' ', ';', ',']).find_map(|w| {
        w.strip_prefix("0x")
            .and_then(|h| u64::from_str_radix(h, 16).ok())
    })
}

// ------------------------------------------------------------------------------- mqs DLL host

#[cfg(target_os = "linux")]
pub use host::extract_with_dll;

#[cfg(target_os = "linux")]
mod host {
    use super::*;
    use libc::{c_char, c_int, c_void};
    use mpidbg_unwind::dwarf_types::{
        cached_type_index, mapped_modules, resolve_symbol, TypeIndex, TypeLayout,
    };
    use mpidbg_unwind::ProcMaps;
    use std::collections::HashMap;
    use std::ffi::{CStr, CString};
    use std::fs::File;
    use std::os::unix::fs::FileExt;
    use std::sync::{Arc, Mutex, OnceLock};

    const MQS_OK: c_int = 0;
    const MQS_NO_INFORMATION: c_int = 1;

    #[repr(C)]
    struct TypeSizes {
        short_size: c_int,
        int_size: c_int,
        long_size: c_int,
        long_long_size: c_int,
        pointer_size: c_int,
        bool_size: c_int,
        size_t_size: c_int,
    }

    #[repr(C)]
    struct MqsCommunicator {
        unique_id: u64,
        local_rank: i64,
        size: i64,
        name: [c_char; 64],
    }

    #[repr(C)]
    struct MqsPendingOperation {
        status: c_int,
        desired_local_rank: i64,
        desired_global_rank: i64,
        tag_wild: c_int,
        desired_tag: i64,
        desired_length: i64,
        system_buffer: c_int,
        buffer: u64,
        actual_local_rank: i64,
        actual_global_rank: i64,
        actual_tag: i64,
        actual_length: i64,
        extra_text: [[c_char; 64]; 5],
    }

    #[repr(C)]
    struct BasicCallbacks {
        malloc: unsafe extern "C" fn(usize) -> *mut c_void,
        free: unsafe extern "C" fn(*mut c_void),
        dprints: unsafe extern "C" fn(*const c_char),
        errorstring: unsafe extern "C" fn(c_int) -> *const c_char,
        put_image_info: unsafe extern "C" fn(*mut Image, *mut c_void),
        get_image_info: unsafe extern "C" fn(*mut Image) -> *mut c_void,
        put_process_info: unsafe extern "C" fn(*mut Process, *mut c_void),
        get_process_info: unsafe extern "C" fn(*mut Process) -> *mut c_void,
    }

    #[repr(C)]
    struct ImageCallbacks {
        get_type_sizes: unsafe extern "C" fn(*mut Process, *mut TypeSizes),
        find_function: unsafe extern "C" fn(*mut Image, *const c_char, c_int, *mut u64) -> c_int,
        find_symbol: unsafe extern "C" fn(*mut Image, *const c_char, *mut u64) -> c_int,
        find_type: unsafe extern "C" fn(*mut Image, *const c_char, c_int) -> *mut TypeLayout,
        field_offset: unsafe extern "C" fn(*mut TypeLayout, *const c_char) -> c_int,
        sizeof: unsafe extern "C" fn(*mut TypeLayout) -> c_int,
    }

    #[repr(C)]
    struct ProcessCallbacks {
        get_global_rank: unsafe extern "C" fn(*mut Process) -> c_int,
        get_image: unsafe extern "C" fn(*mut Process) -> *mut Image,
        fetch_data: unsafe extern "C" fn(*mut Process, u64, c_int, *mut c_void) -> c_int,
        target_to_host: unsafe extern "C" fn(*mut Process, *const c_void, *mut c_void, c_int),
    }

    /// `mqs_image`: one per process (symbol addresses are per-process under ASLR).
    struct Image {
        info: *mut c_void,
        process: *mut Process,
        types: Vec<Arc<TypeIndex>>,
        cache: HashMap<String, Option<Box<TypeLayout>>>,
    }

    /// `mqs_process`.
    struct Process {
        info: *mut c_void,
        image: *mut Image,
        rank: c_int,
        mem: File,
        maps: ProcMaps,
        modules: Vec<PathBuf>,
    }

    unsafe extern "C" fn cb_malloc(n: usize) -> *mut c_void {
        libc::malloc(n)
    }
    unsafe extern "C" fn cb_free(p: *mut c_void) {
        libc::free(p)
    }
    unsafe extern "C" fn cb_dprints(s: *const c_char) {
        if std::env::var_os("MPIDBG_MQS_DEBUG").is_some() && !s.is_null() {
            eprint!("[mqs] {}", CStr::from_ptr(s).to_string_lossy());
        }
    }
    unsafe extern "C" fn cb_errorstring(_c: c_int) -> *const c_char {
        c"mpidbg mqs host error".as_ptr()
    }
    unsafe extern "C" fn cb_put_image_info(i: *mut Image, info: *mut c_void) {
        (*i).info = info;
    }
    unsafe extern "C" fn cb_get_image_info(i: *mut Image) -> *mut c_void {
        (*i).info
    }
    unsafe extern "C" fn cb_put_process_info(p: *mut Process, info: *mut c_void) {
        (*p).info = info;
    }
    unsafe extern "C" fn cb_get_process_info(p: *mut Process) -> *mut c_void {
        (*p).info
    }
    unsafe extern "C" fn cb_type_sizes(_p: *mut Process, s: *mut TypeSizes) {
        *s = TypeSizes {
            short_size: 2,
            int_size: 4,
            long_size: 8,
            long_long_size: 8,
            pointer_size: 8,
            bool_size: 1,
            size_t_size: 8,
        };
    }
    unsafe fn lookup(i: *mut Image, name: *const c_char, out: *mut u64) -> c_int {
        if name.is_null() {
            return MQS_NO_INFORMATION;
        }
        let name = CStr::from_ptr(name).to_string_lossy();
        let p = &*(*i).process;
        match resolve_symbol(&p.maps, &p.modules, &name) {
            Some((addr, _)) => {
                if !out.is_null() {
                    *out = addr;
                }
                MQS_OK
            }
            None => MQS_NO_INFORMATION,
        }
    }
    unsafe extern "C" fn cb_find_function(
        i: *mut Image,
        n: *const c_char,
        _l: c_int,
        o: *mut u64,
    ) -> c_int {
        lookup(i, n, o)
    }
    unsafe extern "C" fn cb_find_symbol(i: *mut Image, n: *const c_char, o: *mut u64) -> c_int {
        lookup(i, n, o)
    }
    unsafe extern "C" fn cb_find_type(
        i: *mut Image,
        n: *const c_char,
        _l: c_int,
    ) -> *mut TypeLayout {
        if n.is_null() {
            return std::ptr::null_mut();
        }
        let name = CStr::from_ptr(n).to_string_lossy().into_owned();
        let img = &mut *i;
        let types = &img.types;
        let entry = img
            .cache
            .entry(name.clone())
            .or_insert_with(|| types.iter().find_map(|t| t.find(&name)).map(Box::new));
        match entry {
            Some(b) => &mut **b as *mut TypeLayout,
            None => std::ptr::null_mut(),
        }
    }
    unsafe extern "C" fn cb_field_offset(t: *mut TypeLayout, f: *const c_char) -> c_int {
        if t.is_null() || f.is_null() {
            return -1;
        }
        let f = CStr::from_ptr(f).to_string_lossy();
        (*t).fields
            .get(f.as_ref())
            .map(|o| *o as c_int)
            .unwrap_or(-1)
    }
    unsafe extern "C" fn cb_sizeof(t: *mut TypeLayout) -> c_int {
        if t.is_null() {
            0
        } else {
            (*t).size as c_int
        }
    }
    unsafe extern "C" fn cb_global_rank(p: *mut Process) -> c_int {
        (*p).rank
    }
    unsafe extern "C" fn cb_get_image(p: *mut Process) -> *mut Image {
        (*p).image
    }
    unsafe extern "C" fn cb_fetch(p: *mut Process, addr: u64, n: c_int, buf: *mut c_void) -> c_int {
        if n <= 0 || buf.is_null() {
            return MQS_OK;
        }
        let out = std::slice::from_raw_parts_mut(buf as *mut u8, n as usize);
        match (*p).mem.read_exact_at(out, addr) {
            Ok(()) => MQS_OK,
            Err(_) => {
                out.fill(0);
                MQS_NO_INFORMATION
            }
        }
    }
    unsafe extern "C" fn cb_to_host(_p: *mut Process, i: *const c_void, o: *mut c_void, n: c_int) {
        if n > 0 {
            std::ptr::copy_nonoverlapping(i as *const u8, o as *mut u8, n as usize);
        }
    }

    static BASIC: BasicCallbacks = BasicCallbacks {
        malloc: cb_malloc,
        free: cb_free,
        dprints: cb_dprints,
        errorstring: cb_errorstring,
        put_image_info: cb_put_image_info,
        get_image_info: cb_get_image_info,
        put_process_info: cb_put_process_info,
        get_process_info: cb_get_process_info,
    };
    static IMAGE_CB: ImageCallbacks = ImageCallbacks {
        get_type_sizes: cb_type_sizes,
        find_function: cb_find_function,
        find_symbol: cb_find_symbol,
        find_type: cb_find_type,
        field_offset: cb_field_offset,
        sizeof: cb_sizeof,
    };
    static PROC_CB: ProcessCallbacks = ProcessCallbacks {
        get_global_rank: cb_global_rank,
        get_image: cb_get_image,
        fetch_data: cb_fetch,
        target_to_host: cb_to_host,
    };

    type FnImg = unsafe extern "C" fn(*mut Image, *const ImageCallbacks) -> c_int;
    type FnImgQ = unsafe extern "C" fn(*mut Image, *mut *mut c_char) -> c_int;
    type FnProc = unsafe extern "C" fn(*mut Process, *const ProcessCallbacks) -> c_int;
    type FnProcQ = unsafe extern "C" fn(*mut Process, *mut *mut c_char) -> c_int;
    type FnP = unsafe extern "C" fn(*mut Process) -> c_int;
    type FnComm = unsafe extern "C" fn(*mut Process, *mut MqsCommunicator) -> c_int;
    type FnOpIt = unsafe extern "C" fn(*mut Process, c_int) -> c_int;
    type FnOp = unsafe extern "C" fn(*mut Process, *mut MqsPendingOperation) -> c_int;
    type FnInfo = unsafe extern "C" fn(*mut c_void);
    type FnErr = unsafe extern "C" fn(c_int) -> *mut c_char;

    struct Dll {
        name: String,
        error_string: FnErr,
        setup_image: FnImg,
        image_has_queues: FnImgQ,
        destroy_image_info: FnInfo,
        setup_process: FnProc,
        destroy_process_info: FnInfo,
        process_has_queues: FnProcQ,
        update_communicator_list: FnP,
        setup_communicator_iterator: FnP,
        get_communicator: FnComm,
        next_communicator: FnP,
        setup_operation_iterator: FnOpIt,
        next_operation: FnOp,
    }
    // SAFETY: function pointers into a library that stays loaded; calls are serialized by `LOCK`.
    unsafe impl Send for Dll {}
    unsafe impl Sync for Dll {}

    static LOCK: Mutex<()> = Mutex::new(());

    // The `sym!` macro transmutes `dlsym` pointers into the declared `extern "C"` fn types.
    #[allow(clippy::missing_transmute_annotations)]
    fn load_dll(path: &Path) -> Result<Arc<Dll>, String> {
        static DLLS: OnceLock<Mutex<HashMap<PathBuf, Arc<Dll>>>> = OnceLock::new();
        let dlls = DLLS.get_or_init(Default::default);
        if let Some(d) = dlls.lock().unwrap().get(path) {
            return Ok(d.clone());
        }
        let c = CString::new(path.as_os_str().as_encoded_bytes()).map_err(|e| e.to_string())?;
        // SAFETY: plain dlopen/dlsym; the handle is intentionally never closed.
        unsafe {
            let h = libc::dlopen(c.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
            if h.is_null() {
                let e = libc::dlerror();
                return Err(if e.is_null() {
                    "dlopen failed".into()
                } else {
                    CStr::from_ptr(e).to_string_lossy().into_owned()
                });
            }
            macro_rules! sym {
                ($n:literal) => {{
                    let p = libc::dlsym(h, concat!($n, "\0").as_ptr() as *const c_char);
                    if p.is_null() {
                        return Err(format!("{} lacks {}", path.display(), $n));
                    }
                    std::mem::transmute::<*mut c_void, _>(p)
                }};
            }
            let setup_basic: unsafe extern "C" fn(*const BasicCallbacks) =
                sym!("mqs_setup_basic_callbacks");
            setup_basic(&BASIC);
            let dll = Arc::new(Dll {
                name: path
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default(),
                error_string: sym!("mqs_dll_error_string"),
                setup_image: sym!("mqs_setup_image"),
                image_has_queues: sym!("mqs_image_has_queues"),
                destroy_image_info: sym!("mqs_destroy_image_info"),
                setup_process: sym!("mqs_setup_process"),
                destroy_process_info: sym!("mqs_destroy_process_info"),
                process_has_queues: sym!("mqs_process_has_queues"),
                update_communicator_list: sym!("mqs_update_communicator_list"),
                setup_communicator_iterator: sym!("mqs_setup_communicator_iterator"),
                get_communicator: sym!("mqs_get_communicator"),
                next_communicator: sym!("mqs_next_communicator"),
                setup_operation_iterator: sym!("mqs_setup_operation_iterator"),
                next_operation: sym!("mqs_next_operation"),
            });
            dlls.lock().unwrap().insert(path.to_path_buf(), dll.clone());
            Ok(dll)
        }
    }

    fn c_text(b: &[c_char]) -> String {
        let bytes: Vec<u8> = b
            .iter()
            .take_while(|c| **c != 0)
            .map(|c| *c as u8)
            .collect();
        String::from_utf8_lossy(&bytes).trim().to_string()
    }

    /// Locates the plugin: `MPIDBG_MQS_DLL`, the target's `MPIR_dll_name`, then well-known names
    /// next to the MPI library.
    fn find_dll(
        pid: u32,
        maps: &ProcMaps,
        modules: &[PathBuf],
        mem: &File,
    ) -> Option<(PathBuf, PathBuf)> {
        let (addr, mpilib) = resolve_symbol(maps, modules, "MPIR_dll_name")?;
        if let Some(p) = std::env::var_os("MPIDBG_MQS_DLL") {
            return Some((PathBuf::from(p), mpilib));
        }
        let mut buf = [0u8; 512];
        if mem.read_exact_at(&mut buf, addr).is_ok() {
            let inline = cstr(&buf);
            let path = if inline.starts_with('/') {
                Some(inline)
            } else {
                let ptr = u64::from_le_bytes(buf[..8].try_into().unwrap());
                let mut s = [0u8; 512];
                (ptr != 0 && mem.read_exact_at(&mut s, ptr).is_ok())
                    .then(|| cstr(&s))
                    .filter(|s| s.starts_with('/'))
            };
            if let Some(p) = path.map(PathBuf::from).filter(|p| p.is_file()) {
                return Some((p, mpilib));
            }
        }
        let dir = mpilib.parent()?;
        let _ = pid;
        [
            "openmpi/libompi_dbg_msgq.so",
            "libompi_dbg_msgq.so",
            "libtvmpich.so",
            "libtvmpich.so.12",
        ]
        .iter()
        .map(|n| dir.join(n))
        .find(|p| p.is_file())
        .map(|p| (p, mpilib))
    }

    /// Extracts the message queues of `pid` (MPI rank `rank`) through the MPI library's `mqs_*`
    /// plugin. `Ok(None)` when the process has no MPI debugger support at all.
    pub fn extract_with_dll(pid: u32, rank: u32) -> Result<Option<MsgQueueWire>, String> {
        let maps = ProcMaps::from_pid(pid).map_err(|e| format!("{e:#}"))?;
        let modules = mapped_modules(&maps);
        let mem =
            File::open(format!("/proc/{pid}/mem")).map_err(|e| format!("/proc/{pid}/mem: {e}"))?;
        let Some((dll_path, mpilib)) = find_dll(pid, &maps, &modules, &mem) else {
            return Ok(None);
        };
        let dll = load_dll(&dll_path)?;
        let mut types: Vec<Arc<TypeIndex>> = Vec::new();
        for m in std::iter::once(&mpilib).chain(modules.iter().filter(|m| **m != mpilib)) {
            let n = m
                .file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_default();
            if *m == mpilib || n.contains("mpi") || n.contains("open-pal") {
                if let Some(t) = cached_type_index(m) {
                    types.push(t);
                }
            }
        }
        let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut proc_ = Box::new(Process {
            info: std::ptr::null_mut(),
            image: std::ptr::null_mut(),
            rank: rank as c_int,
            mem,
            maps,
            modules,
        });
        let mut image = Box::new(Image {
            info: std::ptr::null_mut(),
            process: &mut *proc_,
            types,
            cache: HashMap::new(),
        });
        proc_.image = &mut *image;
        let pp: *mut Process = &mut *proc_;
        let ip: *mut Image = &mut *image;
        let src = format!("{} (mqs)", dll.name);
        // SAFETY: the plugin only receives pointers to `image` / `proc_`, which outlive every call,
        // and all calls into it are serialized by `LOCK`.
        unsafe {
            let err = |rc: c_int, msg: *mut c_char| -> String {
                let m = if !msg.is_null() {
                    CStr::from_ptr(msg).to_string_lossy().into_owned()
                } else {
                    let e = (dll.error_string)(rc);
                    if e.is_null() {
                        format!("mqs error {rc}")
                    } else {
                        CStr::from_ptr(e).to_string_lossy().into_owned()
                    }
                };
                format!(
                    "{}: {}",
                    dll.name,
                    m.replace("%s", &mpilib.display().to_string())
                )
            };
            let rc = (dll.setup_image)(ip, &IMAGE_CB);
            if rc != MQS_OK {
                return Err(err(rc, std::ptr::null_mut()));
            }
            let mut msg: *mut c_char = std::ptr::null_mut();
            let rc = (dll.image_has_queues)(ip, &mut msg);
            if rc != MQS_OK {
                let e = err(rc, msg);
                if !image.info.is_null() {
                    (dll.destroy_image_info)(image.info);
                }
                return Err(e);
            }
            let cleanup = |img: &Image, pr: &Process| {
                if !pr.info.is_null() {
                    (dll.destroy_process_info)(pr.info);
                }
                if !img.info.is_null() {
                    (dll.destroy_image_info)(img.info);
                }
            };
            let rc = (dll.setup_process)(pp, &PROC_CB);
            if rc != MQS_OK {
                let e = err(rc, std::ptr::null_mut());
                cleanup(&image, &proc_);
                return Err(e);
            }
            let mut msg: *mut c_char = std::ptr::null_mut();
            let rc = (dll.process_has_queues)(pp, &mut msg);
            if rc != MQS_OK {
                let e = err(rc, msg);
                cleanup(&image, &proc_);
                return Err(e);
            }
            let mut out = MsgQueueWire {
                sources: vec![src],
                ..Default::default()
            };
            (dll.update_communicator_list)(pp);
            (dll.setup_communicator_iterator)(pp);
            let mut unexpected_supported = false;
            for _ in 0..4096 {
                let mut comm: MqsCommunicator = std::mem::zeroed();
                if (dll.get_communicator)(pp, &mut comm) != MQS_OK {
                    break;
                }
                let mut name = c_text(&comm.name);
                if name.is_empty() {
                    name = format!("comm#{:x}", comm.unique_id);
                }
                out.comms.push((name.clone(), comm.size, comm.unique_id));
                for (class_id, class) in [
                    (0, MsgOpClass::PendingSend),
                    (1, MsgOpClass::PostedRecv),
                    (2, MsgOpClass::Unexpected),
                ] {
                    if (dll.setup_operation_iterator)(pp, class_id) != MQS_OK {
                        continue;
                    }
                    if class == MsgOpClass::Unexpected {
                        unexpected_supported = true;
                    }
                    for _ in 0..100_000 {
                        let mut op: MqsPendingOperation = std::mem::zeroed();
                        if (dll.next_operation)(pp, &mut op) != MQS_OK {
                            break;
                        }
                        let status = match op.status {
                            0 => MsgOpStatus::Pending,
                            1 => MsgOpStatus::Matched,
                            _ => MsgOpStatus::Complete,
                        };
                        let matched = status != MsgOpStatus::Pending;
                        let (peer, peer_local, tag, bytes) =
                            if matched && class == MsgOpClass::PostedRecv {
                                (
                                    op.actual_global_rank,
                                    op.actual_local_rank,
                                    op.actual_tag,
                                    op.actual_length,
                                )
                            } else {
                                (
                                    op.desired_global_rank,
                                    op.desired_local_rank,
                                    if op.tag_wild != 0 { -1 } else { op.desired_tag },
                                    op.desired_length,
                                )
                            };
                        let detail = op
                            .extra_text
                            .iter()
                            .map(|t| c_text(t))
                            // Open MPI truncates the datatype name to 4 bytes (`MPI_`); keep only
                            // the request address and transfer state.
                            .filter(|t| {
                                t.starts_with("Send")
                                    || t.starts_with("Receive")
                                    || t.starts_with("Data transfer")
                                    || t.starts_with("Unknown")
                            })
                            .collect::<Vec<_>>()
                            .join("; ");
                        // Some plugins fetch 32-bit ints without sign extension (-1 -> 0xffffffff).
                        let sx = |v: i64| {
                            if (0x8000_0000..=0xffff_ffff).contains(&v) {
                                v as u32 as i32 as i64
                            } else {
                                v
                            }
                        };
                        let (peer, peer_local, tag) = (sx(peer), sx(peer_local), sx(tag));
                        out.ops.push(MsgOpWire {
                            class,
                            status,
                            comm: name.clone(),
                            comm_id: comm.unique_id,
                            peer: if peer < 0 { -1 } else { peer },
                            peer_local: if peer_local < 0 { -1 } else { peer_local },
                            tag: if tag < 0 && op.tag_wild != 0 { -1 } else { tag },
                            bytes,
                            count: 1,
                            wait: MsgWait::None,
                            detail,
                        });
                    }
                }
                if (dll.next_communicator)(pp) != MQS_OK {
                    break;
                }
            }
            if !unexpected_supported {
                out.notes.push(format!(
                    "{} does not export the unexpected-message queue (run --msgq derives it)",
                    dll.name
                ));
            }
            cleanup(&image, &proc_);
            Ok(Some(out))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(f: &str) -> StackFrameWire {
        StackFrameWire {
            level: 0,
            addr: 0,
            func: f.into(),
            file: None,
            fullname: None,
            line: None,
        }
    }

    #[test]
    fn normalizes_c_and_fortran_bindings() {
        assert_eq!(
            normalize_mpi_call("PMPI_Ssend").as_deref(),
            Some("MPI_Ssend")
        );
        assert_eq!(normalize_mpi_call("mpi_recv_").as_deref(), Some("MPI_Recv"));
        assert_eq!(
            normalize_mpi_call("MPI_Waitall").as_deref(),
            Some("MPI_Waitall")
        );
        assert_eq!(normalize_mpi_call("main"), None);
    }

    #[test]
    fn blocked_call_is_the_outermost_blocking_mpi_frame() {
        let frames = vec![
            frame("opal_progress"),
            frame("ompi_request_default_wait"),
            frame("PMPI_Ssend"),
            frame("MPI_Ssend"),
            frame("deadlock_ssend_ring"),
            frame("main"),
        ];
        assert_eq!(
            blocked_in_from_frames(&frames).as_deref(),
            Some("MPI_Ssend")
        );
        assert_eq!(
            blocked_in_from_frames(&[frame("MPI_Comm_rank"), frame("main")]),
            None
        );
        assert_eq!(normalize_mpi_call("mpi_recv_").as_deref(), Some("MPI_Recv"));
        assert_eq!(
            normalize_mpi_call("mpi_recv_f08_").as_deref(),
            Some("MPI_Recv")
        );
        assert_eq!(
            normalize_mpi_call("pmpi_allreduce_f08_").as_deref(),
            Some("MPI_Allreduce")
        );
    }

    #[test]
    fn merge_prefers_tracker_wait_semantics_and_dll_status() {
        let op = |class, peer, wait| MsgOpWire {
            class,
            status: MsgOpStatus::Pending,
            comm: "MPI_COMM_WORLD".into(),
            comm_id: 9,
            peer,
            peer_local: peer,
            tag: 77,
            bytes: 4,
            count: 1,
            wait,
            detail: String::new(),
        };
        let t = MsgQueueWire {
            sources: vec!["PMPI tracker".into()],
            blocked_in: Some("MPI_Ssend".into()),
            comms: vec![("MPI_COMM_WORLD".into(), 4, 9)],
            ops: vec![op(MsgOpClass::PendingSend, 1, MsgWait::All)],
            ..Default::default()
        };
        let mut dsend = op(MsgOpClass::PendingSend, 1, MsgWait::None);
        dsend.comm_id = 0;
        dsend.detail = "Send: 0x1234".into();
        let mut drecv = op(MsgOpClass::PostedRecv, 3, MsgWait::None);
        drecv.comm_id = 0;
        let d = MsgQueueWire {
            sources: vec!["libompi_dbg_msgq.so (mqs)".into()],
            comms: vec![("MPI_COMM_WORLD".into(), 4, 0)],
            ops: vec![dsend, drecv],
            ..Default::default()
        };
        let m = merge_sources(Some(t), Some(d));
        assert_eq!(m.ops.len(), 2);
        assert_eq!(m.ops[0].wait, MsgWait::All);
        assert_eq!(m.ops[0].detail, "Send: 0x1234");
        assert_eq!(m.ops[1].comm_id, 9, "DLL comm ids mapped onto tracker ids");
        assert_eq!(m.sources.len(), 2);
    }
}
