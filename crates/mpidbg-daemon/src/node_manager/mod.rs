//! Compute-node rank manager (`NodeRankManager`) implementing `LocalCommandHandler`.
//!
//! Combines:
//! - Node-shared `NodeSymbolCache` (`mpidbg-unwind`) for fast zero-GDB stack traces across all local ranks.
//! - Lazy per-rank `GdbSession` (`mpidbg-gdbmi`) spawned on demand when breakpoints, single-stepping,
//!   or C/C++/Fortran/CUDA expression evaluations are requested.
//! - `PTRACE_SEIZE | PTRACE_O_TRACEEXEC` startup barrier for `--node-daemon` (`mpidbg run`).
//! - `/proc/<pid>/environ` discovery + `SIGSTOP` freeze for `--attach-slurm-job` (`mpidbg attach`).

use crate::proc_discover::{
    discover_pbs_job_ranks, discover_slurm_job_ranks, read_proc_state_char,
    wait_until_stopped_state, LocalRankProc,
};
use crate::rank_shim::{node_lock_path, node_socket_path};
use anyhow::{bail, Context, Result};
use mpidbg_coord::{resolve_cluster_host_ip, LocalCommandHandler, TreeNodeAgent};
use mpidbg_gdbmi::{
    escape_mi_string, BreakInsertStatus, GdbAsyncEvent, GdbChoice, GdbConfig, GdbError, GdbSession,
};
use mpidbg_protocol::{
    AggregatedPayload, BreakKind, BreakSpec, DownstreamCmd, FrameSelector, LocalVarWire, RankSet,
    StackFrameWire, StopReason, ThreadKind, ThreadScope, ThreadSel, ThreadStackWire,
};
use mpidbg_unwind::NodeSymbolCache;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::future::Future;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::UnixListener;
use tokio::sync::{Mutex, Notify, OnceCell};

mod attach;
mod dispatch;
mod gdb_pool;
mod lifecycle;
mod memory;
mod threads;

use dispatch::{drain_trace_records, plant_action_point, take_partial_trace};
use gdb_pool::{attach_parallelism, max_gdb_per_node_budget, AttachSigcontWatchdog};
use lifecycle::{
    is_informational_gdb_log, is_sigint_stop, ptrace_seize_traceexec, resume_after_silent_stop,
    spawn_orphan_guard, wait_for_exec_and_park_sigstop,
};
use memory::{
    ack_heap_shm_exit, classify_pointer_for_pid, heap_shm_is_finished, hostname_string,
    maybe_upgrade_sigsegv_to_heap_error, parse_gdb_pointer_addr, read_heap_error_file,
    read_heap_live_bytes_fast, read_heap_sample, read_node_memory_status, read_proc_rss_bytes,
};
use threads::{
    gdb_thread_stacks, has_stop_marker, list_task_ids, on_threads, thread_stacks_payload,
    ThreadFrames,
};

pub use attach::*;
pub use dispatch::ArcNodeRankManager;

struct ManagedRank {
    #[allow(dead_code)]
    rank: u32,
    pid: u32,
    #[allow(dead_code)]
    exe_path: PathBuf,
    paused_sigstop: bool,
    crash_trapped: bool,
    exited: bool,
    heap_exit_pushed: bool,
    /// `rr replay -s <port>` server this rank is debugged through (replay sessions, `WI-022`).
    rr_port: Option<u16>,
    /// Post-mortem ELF core file path (`mpidbg core`): static, read-only, `pid == 0`.
    core_path: Option<PathBuf>,
    /// Terminating signal reported by GDB when loading `core_path` (e.g. `SIGSEGV`).
    core_signal: Option<String>,
    swallow_initial_sigstop: Arc<AtomicBool>,
    /// Who the next `SIGINT` stop of the attached GDB belongs to (`SIGINT_USER`, ...; `BUG-031`).
    sigint_owner: Arc<AtomicU8>,
    gdb: Option<Arc<GdbSession>>,
    /// Last time `gdb` was used (for LRU eviction under `MPIDBG_MAX_GDB_PER_NODE`, `WI-089`).
    last_gdb_use: std::time::Instant,
    /// Last explicitly selected stack frame level on this rank, preserved across LRU eviction (`WI-102`).
    selected_frame_level: Option<u32>,
    /// Kernel thread id (LWP) of the thread that frame belongs to. GDB renumbers threads on every
    /// attach, so a re-attach selects this LWP before the level (PR 17 review: restoring only the
    /// level put the selection on the main thread when it had been made in a worker).
    selected_frame_lwp: Option<u32>,
    /// True if this rank's debugger is a vendor GPU debugger (`cuda-gdb` / `rocgdb`, never evicted).
    is_gpu: bool,
    /// `diff-run` counters and breakpoints live in this rank's GDB (convenience variables, not in
    /// `bkpt_global_to_gdb`) from `Trace Setup` until `Trace Collect`: evicting the GDB would destroy them.
    trace_active: bool,
    /// Maps Coordinator's global `BreakSpec::id` -> GDB's local breakpoint number.
    bkpt_global_to_gdb: HashMap<u32, u32>,
    bkpt_gdb_to_global: HashMap<u32, u32>,
    /// Global breakpoint ids GDB left *pending* on this rank (location not resolved).
    bkpt_pending: std::collections::HashSet<u32>,
    /// A short-lived GDB is reading this running rank's stack (`BUG-029`): the ptrace stop the process
    /// monitor sees is that GDB's, not the rank's.
    sampling: bool,
}

/// Why `sample_attached_rank` shows no stack.
const LEFT_ALONE: &str = "running, and stopping it to look would disturb it (an unfinished `next`, `step` or `finish`, or a GPU, replay or trace session); `interrupt` stops it";

/// A `SIGINT` stop is an `interrupt`: report it.
const SIGINT_USER: u8 = 0;
/// `sample_attached_rank` sent the signal and waits for the stop: it reads the stack and resumes the rank.
const SIGINT_SAMPLER: u8 = 1;
/// `sample_attached_rank` sent the signal but gave up on it: resume the rank when it arrives.
const SIGINT_LEFTOVER: u8 = 2;

/// One rank queried for message queues: (rank, pid, has PMPI tracker, has mqs DLL, GDB session).
type MsgqTarget = (u32, u32, bool, bool, Option<Arc<GdbSession>>);

/// Resolves `addr_expr` (an array, `&u(1,1)`, `loc(u)`, ...) to the address of its first element.
async fn eval_array_address(g: &GdbSession, addr_expr: &str) -> std::result::Result<u64, String> {
    let mut last = String::new();
    // C: `(unsigned long)(a)` decays an array to its address. Fortran frames reject the cast, so
    // `&u(1,1)` / `loc(u)` style expressions print "(type) 0xADDR ..." instead.
    let forms = [
        format!("(unsigned long)({addr_expr})"),
        format!("(unsigned long)&({addr_expr})"),
        addr_expr.to_string(),
        format!("&({addr_expr})"),
    ];
    for form in forms {
        match g.evaluate_expression_compat(&form).await {
            Ok(v) => {
                let t = v.split_whitespace().next().unwrap_or("");
                let parsed = t
                    .strip_prefix("0x")
                    .and_then(|h| u64::from_str_radix(h, 16).ok())
                    .or_else(|| t.parse::<u64>().ok())
                    .or_else(|| {
                        v.find("0x").and_then(|i| {
                            let h: String = v[i + 2..]
                                .chars()
                                .take_while(|c| c.is_ascii_hexdigit())
                                .collect();
                            u64::from_str_radix(&h, 16).ok()
                        })
                    });
                if let Some(a) = parsed {
                    return Ok(a);
                }
                last = format!("`{form}` evaluated to `{v}`, not an address");
            }
            Err(e) => last = e.to_string(),
        }
    }
    Err(last)
}

fn is_crash_guard_frame(f: &StackFrameWire) -> bool {
    let fn_name = f.func.as_str();
    fn_name.contains("crash_guard")
        || fn_name == "cg_write_crash_file_and_stop"
        || fn_name == "cg_stop_after_init"
        || fn_name == "__restore_rt"
        || fn_name == "__kernel_rt_sigreturn"
        || fn_name == "<signal handler called>"
        || f.file
            .as_deref()
            .is_some_and(|fl| fl.contains("crash_guard"))
        || f.fullname
            .as_deref()
            .is_some_and(|fl| fl.contains("libmpidbg_crash_guard"))
}

/// True when `path` is a regular file (not a symlink) owned by this user. The marker files `crash_guard.so` leaves
/// in the world-writable `/tmp` are named by pid, so another user on the node could pre-create one to forge a crash
/// or exit report (and the text of it would reach the digest). Only files this user owns are believed.
pub(crate) fn is_own_regular_file(path: &std::path::Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    match fs::symlink_metadata(path) {
        Ok(m) => m.file_type().is_file() && m.uid() == unsafe { libc::geteuid() },
        Err(_) => false,
    }
}

/// Reads a marker file written by `crash_guard.so`, if it exists and is trustworthy (see [`is_own_regular_file`]).
fn read_own_marker(path: &std::path::Path) -> Option<String> {
    if !is_own_regular_file(path) {
        return None;
    }
    fs::read_to_string(path).ok()
}

/// Reads at most `max` bytes of a file the heap tracker wrote (`.blocks`, `.gpu`, `.maps`, `mpidbg-heaperr-*.info`),
/// believing only a regular file owned by this user. These live in the world-writable `/tmp` or `/dev/shm` under names
/// derived from the pid, so another user on the node could pre-create one to forge a heap-error stop, to feed the
/// unwinder module paths of their choosing, or, with a FIFO, to hang the daemon while it holds the rank lock. The file
/// is opened without following a symlink and without blocking, and the owner and type are checked on the open
/// descriptor, so nothing swapped in between the check and the read can be used. The size cap bounds memory.
pub(crate) fn read_own_file(path: impl AsRef<std::path::Path>, max: u64) -> Option<Vec<u8>> {
    use std::io::Read;
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
    let f = fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC)
        .open(path.as_ref())
        .ok()?;
    let m = f.metadata().ok()?;
    if !m.file_type().is_file() || m.uid() != unsafe { libc::geteuid() } {
        return None;
    }
    let mut buf = Vec::new();
    f.take(max).read_to_end(&mut buf).ok()?;
    Some(buf)
}

/// [`read_own_file`] as text (lossy, since a `.maps` snapshot may name a path that is not UTF-8).
pub(crate) fn read_own_text(path: impl AsRef<std::path::Path>, max: u64) -> Option<String> {
    read_own_file(path, max).map(|b| String::from_utf8_lossy(&b).into_owned())
}

/// Upper bounds for the heap tracker's side files; each is far above what the shim writes.
const HEAP_ERR_FILE_MAX: u64 = 64 * 1024;
const HEAP_SIDE_FILE_MAX: u64 = 16 * 1024 * 1024;

/// Strips `libmpidbg_crash_guard.so` + signal-trampoline frames from the top of a trapped
/// rank's stack so frame `0` is the exact faulting user frame (`compute_flux_cell`, etc.).
/// What `crash_guard.so` left about a non-zero exit of process `pid` (`WI-042`): the status and the frame the exit was
/// called from, `<code>\n<exe>\n0x<offset>\n` in `/tmp/mpidbg-exit-<pid>.info`. The file is consumed.
fn take_exit_info(pid: u32) -> (Option<i32>, Option<StackFrameWire>) {
    let exit_file = PathBuf::from(format!("/tmp/mpidbg-exit-{pid}.info"));
    let info = read_own_marker(&exit_file);
    if info.is_some() {
        let _ = fs::remove_file(&exit_file);
    }
    let mut parts = info.as_deref().unwrap_or("").lines();
    // crash_guard writes `(unsigned)status`, so `exit(-1)` / `return -1;` arrive as 4294967295, which
    // `parse::<i32>` rejected: the code was lost and no return line resolved (PR 17 review).
    let code = parts
        .next()
        .and_then(|t| t.trim().parse::<i64>().ok())
        .map(|v| v as i32);
    let exe = parts.next().unwrap_or("").to_string();
    let off = parts
        .next()
        .and_then(|t| u64::from_str_radix(t.trim().trim_start_matches("0x"), 16).ok())
        .unwrap_or(0);
    // Resolve via native DWARF 4/5 symbolizer first (`WI-071`): works on Cray/LLVM DWARF 5
    // without spawning old binutils `addr2line` or GDB 8.2. When `main` returned non-zero,
    // `backtrace()` inside `on_exit()` only sees `_start`; fall back to `main`'s return line.
    let mut top_frame: Option<StackFrameWire> = None;
    if !exe.is_empty() {
        if let Ok(elf) = mpidbg_unwind::CachedElfModule::load(std::path::Path::new(&exe)) {
            if off != 0 {
                let frames = elf.symbolize_svma(off, off, 0);
                if let Some(fr) = frames
                    .into_iter()
                    .find(|f| f.file.is_some() && f.line.is_some() && f.func != "_start")
                {
                    top_frame = Some(fr);
                }
            }
            if top_frame.is_none() && code.is_some_and(|c| c != 0) {
                top_frame = elf.resolve_main_return_site(code);
            }
        }
    }
    if top_frame.is_none() && off != 0 {
        top_frame = crate::msgq::symbolize(&exe, &[off])
            .get(&off)
            .cloned()
            .and_then(|l| {
                let (f, n) = l.rsplit_once(':')?;
                Some(StackFrameWire {
                    level: 0,
                    addr: off,
                    func: "exit".into(),
                    file: Some(f.to_string()),
                    fullname: None,
                    line: n.parse().ok(),
                })
            });
    }
    (code, top_frame)
}

fn strip_crash_guard_frames(frames: Vec<StackFrameWire>) -> (usize, Vec<StackFrameWire>) {
    if let Some(last_cg_idx) = frames.iter().rposition(is_crash_guard_frame) {
        if last_cg_idx + 1 < frames.len() {
            let stripped_offset = last_cg_idx + 1;
            let trimmed: Vec<StackFrameWire> = frames
                .into_iter()
                .skip(stripped_offset)
                .enumerate()
                .map(|(idx, mut fr)| {
                    fr.level = idx as u32;
                    fr
                })
                .collect();
            return (stripped_offset, trimmed);
        }
    }
    (0, frames)
}

/// Returns the first frame *past* any `crash_guard.so` / sigreturn frames, or `None` when a
/// crash-guard frame was seen with nothing after it (so callers fall back to `fault_pc` instead
/// of reporting `syscall()`).
pub(super) fn top_frame_past_crash_guard(frames: Vec<StackFrameWire>) -> Option<StackFrameWire> {
    if let Some(last_cg_idx) = frames.iter().rposition(is_crash_guard_frame) {
        frames.into_iter().nth(last_cg_idx + 1)
    } else {
        frames.into_iter().next()
    }
}

/// Expands any `DW_TAG_inlined_subroutine` user frames omitted by GDB (e.g. older GDB or Cray/CCE
/// DWARF 5 builds, `WI-071`) using our native DWARF 4/5 `NodeSymbolCache`. Avoids duplicating
/// inlined frames that GDB already emitted at the same PC.
fn expand_missing_inlined_frames(
    pid: u32,
    frames: &mut Vec<StackFrameWire>,
    cache: &NodeSymbolCache,
) {
    let Ok(maps) = mpidbg_unwind::ProcMaps::from_pid(pid) else {
        return;
    };
    let mut expanded: Vec<StackFrameWire> = Vec::with_capacity(frames.len() + 4);
    let mut changed = false;
    for (idx, fr) in frames.iter().enumerate() {
        if fr.addr > 0x1000 && !mpidbg_core::is_system_or_mpi_func(&fr.func) {
            let prev_is_sig = idx > 0 && frames[idx - 1].func.contains("signal handler");
            let lookup_vaddr = if idx == 0 || prev_is_sig {
                fr.addr
            } else {
                fr.addr.saturating_sub(1)
            };
            if let Some((region, mod_path)) = maps.module_path_for(lookup_vaddr) {
                if let Ok(module) = cache.get_or_load(mod_path) {
                    let svma = module.vaddr_to_svma(lookup_vaddr, region);
                    let resolved = module.symbolize_svma(fr.addr, svma, 0);
                    if resolved.len() > 1 {
                        // Collect any inlined frames strictly inside `fr` not already present at `fr.addr`.
                        let mut to_insert = Vec::new();
                        for r in &resolved[..resolved.len() - 1] {
                            if r.func == fr.func {
                                break;
                            }
                            let already =
                                frames.iter().any(|g| g.addr == fr.addr && g.func == r.func);
                            if !already && mpidbg_core::is_user_frame(r) {
                                to_insert.push(r.clone());
                            }
                        }
                        if !to_insert.is_empty() {
                            expanded.extend(to_insert);
                            changed = true;
                        }
                    }
                }
            }
        }
        expanded.push(fr.clone());
    }
    if changed {
        for (i, f) in expanded.iter_mut().enumerate() {
            f.level = i as u32;
        }
        *frames = expanded;
    }
}

pub struct NodeRankManager {
    ranks: Mutex<HashMap<u32, ManagedRank>>,
    active_breaks: Mutex<HashMap<u32, BreakSpec>>,
    symbol_cache: NodeSymbolCache,
    agent_cell: OnceCell<TreeNodeAgent>,
    session_cleanup_files: Mutex<Vec<PathBuf>>,
    /// Serialises GDB attach per rank: commands overlap (the coordinator moves on after its reply
    /// timeout), and two attaches to one rank would fight over the ptrace tracer slot.
    attach_locks: Mutex<HashMap<u32, Arc<Mutex<()>>>>,
    /// GDB chosen per target executable (DWARF-version aware, cached: probing runs `gdb --version`).
    gdb_choice_by_exe: Mutex<HashMap<PathBuf, GdbChoice>>,
    /// Bounds simultaneous GDB spawns/attaches per node (`MPIDBG_GDB_ATTACH_PAR`, `WI-089`).
    gdb_spawn_sem: Arc<tokio::sync::Semaphore>,
    /// Maximum concurrently attached idle GDBs per node (`MPIDBG_MAX_GDB_PER_NODE`; `0` = unlimited).
    max_gdb_per_node: usize,
    /// Serializes LRU pool eviction checks so concurrent attaches do not double-evict.
    evict_lock: Mutex<()>,
    /// Number of GDB attaches currently in flight so `attached + in_flight <= max_gdb_per_node` (`WI-102`).
    in_flight_attaches: Arc<AtomicUsize>,
    /// Notified whenever an in-flight attach finishes (or fails) or a GDB is evicted (`WI-102`).
    attach_slot_notify: Arc<Notify>,
    /// Launch session id (`mpidbg run`), used to find heap-tracker / sanitizer files (`WI-018`).
    session_id: std::sync::OnceLock<String>,
    /// Pre-OOM node memory threshold (`run --mem-threshold`, `WI-081`).
    mem_threshold: Mutex<Option<mpidbg_protocol::MemThresholdWire>>,
    /// Ensures a single threshold crossing does not flood upward events.
    mem_threshold_fired: std::sync::atomic::AtomicBool,
    /// Ensures the GDB stack-unwinder fallback notice is emitted upward once per daemon.
    fast_unwinder_fallback_notified: std::sync::atomic::AtomicBool,
    /// Parent-death SIGCONT watchdog for `--attach-*` daemons (`WI-101`).
    attach_watchdog: Mutex<Option<AttachSigcontWatchdog>>,
}

/// Returns `true` when the fast out-of-process `ptrace` + `.eh_frame` unwinder is available
/// (Linux `x86_64` and Linux `aarch64`), unless `MPIDBG_FORCE_GDB_STACKS=1` forces the GDB
/// fallback path (`WI-090`).
fn fast_unwinder_available() -> bool {
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    {
        std::env::var_os("MPIDBG_FORCE_GDB_STACKS").is_none()
    }
    #[cfg(not(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    )))]
    {
        false
    }
}

/// Returns `true` when native top-frame stop sampling is available on this platform
/// (Linux `x86_64` and Linux `aarch64` via `.eh_frame` CFI + frame-pointer fallback).
fn top_frame_sampler_available() -> bool {
    cfg!(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))
}

impl NodeRankManager {
    pub(super) fn notify_fast_unwinder_fallback_once(&self, ranks: &[u32]) {
        if self
            .fast_unwinder_fallback_notified
            .swap(true, Ordering::AcqRel)
        {
            return;
        }
        let message = if cfg!(all(
            target_os = "linux",
            any(target_arch = "x86_64", target_arch = "aarch64")
        )) {
            "MPIDBG_FORCE_GDB_STACKS is set; using GDB backtraces instead of the fast native unwinder"
                .to_string()
        } else {
            format!(
                "fast native stack unwinder is Linux x86_64/aarch64-only (node is {}/{}); using GDB backtraces",
                std::env::consts::ARCH,
                std::env::consts::OS
            )
        };
        tracing::info!(
            arch = std::env::consts::ARCH,
            os = std::env::consts::OS,
            "{message}"
        );
        let rs: RankSet = ranks.iter().copied().collect();
        if !rs.is_empty() {
            self.emit_upward(rs, AggregatedPayload::Notice { message });
        }
    }
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn sample_local_stack(
    pid: u32,
    max_depth: usize,
    keep_stopped: bool,
    cache: &NodeSymbolCache,
) -> Vec<StackFrameWire> {
    mpidbg_unwind::sample_process_stack_opts(pid, max_depth, keep_stopped, cache)
        .unwrap_or_default()
}

#[cfg(not(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
)))]
fn sample_local_stack(
    _pid: u32,
    _max_depth: usize,
    _keep_stopped: bool,
    _cache: &NodeSymbolCache,
) -> Vec<StackFrameWire> {
    Vec::new()
}

#[cfg(test)]
mod trace_parse_tests {
    use super::*;
    use crate::node_manager::dispatch::is_c_family_location;

    #[test]
    fn top_frame_past_crash_guard_handles_init_hold_and_incomplete_crash_walk() {
        let mk = |level: u32, func: &str, file: Option<&str>| StackFrameWire {
            level,
            addr: 0x1000 + level as u64,
            func: func.into(),
            file: file.map(String::from),
            fullname: None,
            line: Some(10 + level),
        };
        // Crash walk ending at sigreturn leaves no user frame -> None so fault_pc fallback runs.
        let crash_only = vec![
            mk(0, "syscall", None),
            mk(1, "cg_write_crash_file_and_stop", None),
            mk(2, "__kernel_rt_sigreturn", None),
        ];
        assert_eq!(top_frame_past_crash_guard(crash_only), None);

        // Startup-hold walk past cg_stop_after_init and MPI_Init in crash_guard.c -> main.
        let init_hold = vec![
            mk(0, "syscall", None),
            mk(1, "cg_stop_after_init", None),
            mk(2, "MPI_Init", Some("crash_guard.c")),
            mk(3, "main", Some("app.c")),
        ];
        let tf = top_frame_past_crash_guard(init_hold).expect("expected user frame");
        assert_eq!(tf.func, "main");
    }

    #[test]
    fn drains_split_and_multiple_trace_records() {
        let mut buf = String::new();
        buf.push_str("noise\n@@MPIDBG_TRACE 3:i=4, val=");
        assert!(drain_trace_records(&mut buf).is_empty());
        buf.push_str("2.5@@MPIDBG_END@@\n@@MPIDBG_TRACE 3:i=5, val=3@@MPIDBG_END@@\n@@MPIDB");
        let recs = drain_trace_records(&mut buf);
        assert_eq!(
            recs,
            vec![
                (3, "i=4, val=2.5".to_string()),
                (3, "i=5, val=3".to_string())
            ]
        );
        buf.push_str("G_TRACE 7:x={a = 1}@@MPIDBG_END@@");
        assert_eq!(
            drain_trace_records(&mut buf),
            vec![(7, "x={a = 1}".to_string())]
        );
        assert!(buf.is_empty());
    }

    #[test]
    fn interrupted_trace_record_is_dropped() {
        let mut buf = "@@MPIDBG_TRACE 1:i=0, x=@@MPIDBG_TRACE 1:i=1, x=2@@MPIDBG_END@@".to_string();
        assert_eq!(
            drain_trace_records(&mut buf),
            vec![(1, "i=1, x=2".to_string())]
        );
    }

    #[test]
    fn partial_trace_records_and_location_languages() {
        let mut buf = "@@MPIDBG_TRACE 4:u(2,1)=".to_string();
        assert!(drain_trace_records(&mut buf).is_empty());
        assert_eq!(
            take_partial_trace(&mut buf),
            Some((4, "u(2,1)=".to_string()))
        );
        assert!(buf.is_empty());
        assert!(is_c_family_location("action_points.c:50"));
        assert!(is_c_family_location("/src/kernel.cu:7"));
        assert!(!is_c_family_location("fortran_deep.f90:57"));
        assert!(!is_c_family_location("relax"));
        assert!(!is_c_family_location("halo.F90:12"));
    }

    #[test]
    fn marker_files_are_believed_only_when_they_are_our_own_regular_files() {
        use std::os::unix::fs::symlink;
        let dir = std::env::temp_dir().join(format!("mpidbg-marker-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let own = dir.join("own.info");
        fs::write(&own, "SIGSEGV\nmeaning\n0x10\n").unwrap();
        assert!(is_own_regular_file(&own));
        assert_eq!(
            read_own_marker(&own).as_deref(),
            Some("SIGSEGV\nmeaning\n0x10\n")
        );
        // a missing file and a symlink (even to a file of ours) are not believed
        assert!(!is_own_regular_file(&dir.join("absent.info")));
        let link = dir.join("link.info");
        symlink(&own, &link).unwrap();
        assert!(!is_own_regular_file(&link));
        assert_eq!(read_own_marker(&link), None);
        // a directory is not a marker file
        assert!(!is_own_regular_file(&dir));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn heap_side_files_are_read_only_when_regular_own_and_never_block() {
        use std::os::unix::fs::symlink;
        let dir = std::env::temp_dir().join(format!("mpidbg-sidefile-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let own = dir.join("1.blocks");
        fs::write(&own, b"0123456789").unwrap();
        assert_eq!(
            read_own_file(&own, 1024).as_deref(),
            Some(&b"0123456789"[..])
        );
        // the cap bounds what is read
        assert_eq!(read_own_file(&own, 4).as_deref(), Some(&b"0123"[..]));
        assert_eq!(read_own_text(&own, 1024).as_deref(), Some("0123456789"));

        // a missing file, a symlink to a file of ours, and a directory are all refused
        assert_eq!(read_own_file(dir.join("absent"), 1024), None);
        let link = dir.join("link.blocks");
        symlink(&own, &link).unwrap();
        assert_eq!(read_own_file(&link, 1024), None);
        assert_eq!(read_own_file(&dir, 1024), None);

        // a FIFO planted at the name must not hang the reader (open(2) of a FIFO with no writer blocks
        // unless O_NONBLOCK is used) and is not a regular file either
        let fifo = dir.join("2.gpu");
        let c = std::ffi::CString::new(fifo.to_str().unwrap()).unwrap();
        assert_eq!(unsafe { libc::mkfifo(c.as_ptr(), 0o600) }, 0);
        assert_eq!(read_own_file(&fifo, 1024), None);

        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn wi102_in_flight_attach_cap_never_overshoots_max_gdb_per_node() {
        let mgr = Arc::new(NodeRankManager {
            ranks: Mutex::new(HashMap::new()),
            active_breaks: Mutex::new(HashMap::new()),
            symbol_cache: NodeSymbolCache::new(),
            agent_cell: OnceCell::new(),
            session_cleanup_files: Mutex::new(Vec::new()),
            attach_locks: Mutex::new(HashMap::new()),
            gdb_choice_by_exe: Mutex::new(HashMap::new()),
            gdb_spawn_sem: Arc::new(tokio::sync::Semaphore::new(6)),
            max_gdb_per_node: 2,
            evict_lock: Mutex::new(()),
            in_flight_attaches: Arc::new(AtomicUsize::new(0)),
            attach_slot_notify: Arc::new(Notify::new()),
            session_id: std::sync::OnceLock::new(),
            mem_threshold: Mutex::new(None),
            mem_threshold_fired: std::sync::atomic::AtomicBool::new(false),
            fast_unwinder_fallback_notified: std::sync::atomic::AtomicBool::new(false),
            attach_watchdog: Mutex::new(None),
        });

        let peak = Arc::new(AtomicUsize::new(0));
        let mut set = tokio::task::JoinSet::new();
        for rank in 0..6u32 {
            let m = Arc::clone(&mgr);
            let p = Arc::clone(&peak);
            set.spawn(async move {
                let guard = m.reserve_gdb_pool_slot(rank).await;
                let cur = m.in_flight_attaches.load(Ordering::SeqCst);
                p.fetch_max(cur, Ordering::SeqCst);
                tokio::time::sleep(Duration::from_millis(30)).await;
                drop(guard);
            });
        }
        while let Some(res) = set.join_next().await {
            res.unwrap();
        }
        assert!(
            peak.load(Ordering::SeqCst) <= 2,
            "in-flight attaches exceeded max_gdb_per_node=2 (peak={})",
            peak.load(Ordering::SeqCst)
        );
        assert_eq!(mgr.in_flight_attaches.load(Ordering::SeqCst), 0);
    }

    /// A failed GDB attach (a timeout force-kills GDB mid-attach) must not leave a rank that is meant
    /// to be running group-stopped by the SIGSTOP GDB sent while attaching (PR 17 review). A fake
    /// GDB stops the rank on `-target-attach` and then reports an error, which takes the same path.
    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn failed_attach_resumes_a_rank_that_was_running() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("mpidbg-fakegdb-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let fake = dir.join("gdb");
        fs::write(
            &fake,
            "#!/bin/bash\n\
             echo '(gdb) '\n\
             while IFS= read -r line; do\n\
               tok=\"${line%%[!0-9]*}\"; cmd=\"${line#\"$tok\"}\"\n\
               case \"$cmd\" in\n\
                 -target-attach*) kill -STOP \"${cmd##* }\"; echo \"${tok}^error,msg=\\\"simulated attach failure\\\"\" ;;\n\
                 *) echo \"${tok}^done\" ;;\n\
               esac\n\
               echo '(gdb) '\n\
             done\n",
        )
        .unwrap();
        fs::set_permissions(&fake, fs::Permissions::from_mode(0o755)).unwrap();

        let mut child = std::process::Command::new("sleep")
            .arg("30")
            .spawn()
            .unwrap();
        let pid = child.id();
        // Right after `spawn` the link can still name this test binary (the parent is released just before
        // the child's new image is in place); the fake GDB would then be registered for the wrong program.
        let me = fs::read_link("/proc/self/exe").unwrap();
        let mut exe = fs::read_link(format!("/proc/{pid}/exe")).unwrap();
        for _ in 0..200 {
            if exe != me {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
            exe = fs::read_link(format!("/proc/{pid}/exe")).unwrap();
        }
        let mgr = NodeRankManager::new(Vec::new());
        mgr.gdb_choice_by_exe.lock().await.insert(
            exe.clone(),
            GdbChoice {
                program: fake.clone(),
                major: None,
                note: None,
                capable: true,
            },
        );
        mgr.register_stopped_rank(0, pid, exe, StopReason::Interrupted)
            .await;
        // The rank runs: it is not held by mpidbg's SIGSTOP.
        mgr.ranks.lock().await.get_mut(&0).unwrap().paused_sigstop = false;

        assert!(mgr.ensure_gdb_for_rank(0).await.is_err());
        let mut state = read_proc_state_char(pid);
        for _ in 0..40 {
            if state != Some('T') {
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
            state = read_proc_state_char(pid);
        }
        let _ = child.kill();
        let _ = child.wait();
        let _ = fs::remove_dir_all(&dir);
        assert_ne!(
            state,
            Some('T'),
            "a running rank was left stopped after a failed GDB attach"
        );
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn wi102_attach_handshake_failure_resumes_frozen_ranks_with_sigcont() {
        // Spawn a real child process and point `attach_discovered_ranks_and_connect` at a
        // rejecting TCP listener (immediately closes on accept so the handshake fails AFTER
        // the rank was frozen with SIGSTOP).
        let mut child = std::process::Command::new("/bin/sleep")
            .arg("30")
            .spawn()
            .expect("spawn sleep");
        let cpid = child.id();

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let reject_task = tokio::spawn(async move {
            if let Ok((sock, _)) = listener.accept().await {
                drop(sock);
            }
        });

        let discovered = vec![LocalRankProc {
            rank: 0,
            pid: cpid,
            exe_path: PathBuf::from("/bin/sleep"),
        }];
        let res = attach_discovered_ranks_and_connect(
            addr,
            "localhost".into(),
            "127.0.0.1".into(),
            discovered,
            [0x42u8; 32],
        )
        .await;
        assert!(res.is_err(), "connect to rejecting listener must fail");
        let _ = reject_task.await;

        // Give the kernel a few milliseconds to process SIGCONT, then assert the rank is no
        // longer stopped (`'T'` / `'t'`).
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        let mut resumed = false;
        while std::time::Instant::now() < deadline {
            if let Some(st) = read_proc_state_char(cpid) {
                if st != 'T' && st != 't' {
                    resumed = true;
                    break;
                }
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let final_state = read_proc_state_char(cpid);
        let _ = child.kill();
        let _ = child.wait();
        assert!(
            resumed,
            "frozen rank pid={cpid} stayed stopped (state={final_state:?}) after attach handshake failure"
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn wi101_attach_watchdog_resumes_frozen_ranks_on_parent_death() {
        // Locate the built `mpidbg-daemon` binary next to `deps/`.
        let exe = std::env::current_exe().unwrap();
        let daemon_exe = exe
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("mpidbg-daemon");
        if !daemon_exe.is_file() {
            // Skips gracefully if running `cargo test --lib` before `--bins` is built.
            return;
        }
        let mut child = std::process::Command::new("/bin/sleep")
            .arg("30")
            .spawn()
            .expect("spawn sleep");
        let cpid = child.id();

        let wd = AttachSigcontWatchdog::spawn_with_exe(&daemon_exe, &[cpid])
            .expect("spawn attach watchdog");
        // Freeze the target child with SIGSTOP.
        unsafe {
            let _ = libc::kill(cpid as libc::pid_t, libc::SIGSTOP);
        }
        wait_until_stopped_state(cpid, Duration::from_millis(500));
        assert_eq!(read_proc_state_char(cpid), Some('T'));

        // Simulate abrupt daemon death (drop stdin pipe WITHOUT calling `disarm()`).
        let mut wd_child = wd.child;
        drop(wd.stdin);
        if let Some(ref mut wc) = wd_child {
            let _ = wc.wait();
        }

        // The watchdog must have sent SIGCONT so the target child leaves `'T'`.
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        let mut resumed = false;
        while std::time::Instant::now() < deadline {
            if let Some(st) = read_proc_state_char(cpid) {
                if st != 'T' && st != 't' {
                    resumed = true;
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let final_state = read_proc_state_char(cpid);
        let _ = child.kill();
        let _ = child.wait();
        assert!(
            resumed,
            "watchdog did not resume frozen pid={cpid} (state={final_state:?})"
        );
    }
}
