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

/// RAII slot reservation in the per-node GDB pool (`WI-102`), keeping `attached + in_flight`
/// within `max_gdb_per_node` even when multiple attaches fail, time out, or are cancelled.
struct InFlightAttachGuard {
    count: Option<Arc<AtomicUsize>>,
    notify: Option<Arc<Notify>>,
}

impl InFlightAttachGuard {
    fn inactive() -> Self {
        Self {
            count: None,
            notify: None,
        }
    }

    fn armed(count: Arc<AtomicUsize>, notify: Arc<Notify>) -> Self {
        Self {
            count: Some(count),
            notify: Some(notify),
        }
    }

    /// Releases the in-flight reservation after `mr.gdb = Some(...)` has been recorded under
    /// `NodeRankManager::ranks`.
    fn commit(mut self) {
        if let Some(c) = self.count.take() {
            c.fetch_sub(1, Ordering::SeqCst);
        }
        if let Some(n) = self.notify.take() {
            n.notify_waiters();
        }
    }
}

impl Drop for InFlightAttachGuard {
    fn drop(&mut self) {
        if let Some(c) = self.count.take() {
            c.fetch_sub(1, Ordering::SeqCst);
        }
        if let Some(n) = self.notify.take() {
            n.notify_waiters();
        }
    }
}

/// Holds the write end of a pipe to `mpidbg-daemon --attach-watchdog <pids...>` (`WI-101`).
/// If this attach daemon dies abruptly (`SIGKILL`, crash, OOM-kill) at any point — including the
/// freeze-to-handshake window — the kernel closes the pipe without the `'D'` disarm byte and the
/// watchdog immediately sends `SIGCONT` to every frozen rank.
struct AttachSigcontWatchdog {
    stdin: Option<std::process::ChildStdin>,
    child: Option<std::process::Child>,
}

impl AttachSigcontWatchdog {
    fn spawn(pids: &[u32]) -> Option<Self> {
        if pids.is_empty() {
            return None;
        }
        let exe = std::env::current_exe().ok()?;
        let daemon_exe = if exe.file_name().and_then(|n| n.to_str()) == Some("mpidbg-daemon") {
            exe
        } else {
            let sibling = exe.parent()?.parent()?.join("mpidbg-daemon");
            if sibling.is_file() {
                sibling
            } else {
                return None;
            }
        };
        Self::spawn_with_exe(&daemon_exe, pids)
    }

    fn spawn_with_exe(daemon_exe: &std::path::Path, pids: &[u32]) -> Option<Self> {
        use std::os::unix::process::CommandExt;
        use std::process::{Command, Stdio};
        let mut cmd = Command::new(daemon_exe);
        cmd.arg("--attach-watchdog")
            .arg("--")
            .args(pids.iter().map(|p| p.to_string()))
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        unsafe {
            cmd.pre_exec(|| {
                // Separate session so a SIGTERM/SIGKILL to the daemon's process group doesn't
                // kill the watchdog before it sees EOF and resumes the frozen ranks.
                let _ = libc::setsid();
                Ok(())
            });
        }
        let mut child = cmd.spawn().ok()?;
        let stdin = child.stdin.take();
        Some(Self {
            stdin,
            child: Some(child),
        })
    }

    /// Tells the watchdog that this daemon has already resumed/detached the target ranks cleanly.
    fn disarm(&mut self) {
        use std::io::Write;
        if let Some(mut s) = self.stdin.take() {
            let _ = s.write_all(b"D");
            let _ = s.flush();
        }
        if let Some(mut c) = self.child.take() {
            let _ = c.wait();
        }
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
    /// Parent-death SIGCONT watchdog for `--attach-*` daemons (`WI-101`).
    attach_watchdog: Mutex<Option<AttachSigcontWatchdog>>,
}

/// Returns `true` when the fast out-of-process `ptrace` + `.eh_frame` unwinder is available
/// (currently `linux` + `x86_64`), unless `MPIDBG_FORCE_GDB_STACKS=1` forces the GDB fallback path
/// (`WI-090`).
fn fast_unwinder_available() -> bool {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        std::env::var_os("MPIDBG_FORCE_GDB_STACKS").is_none()
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        false
    }
}

fn log_fast_unwinder_fallback_once() {
    static NOTICE_ONCE: std::sync::Once = std::sync::Once::new();
    NOTICE_ONCE.call_once(|| {
        tracing::info!(
            arch = std::env::consts::ARCH,
            os = std::env::consts::OS,
            "Fast ptrace/.eh_frame stack unwinder is x86_64-Linux-only; transparently falling back to GDB backtraces"
        );
    });
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn sample_local_stack(
    pid: u32,
    max_depth: usize,
    keep_stopped: bool,
    cache: &NodeSymbolCache,
) -> Vec<StackFrameWire> {
    mpidbg_unwind::sample_process_stack_opts(pid, max_depth, keep_stopped, cache)
        .unwrap_or_default()
}

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
fn sample_local_stack(
    _pid: u32,
    _max_depth: usize,
    _keep_stopped: bool,
    _cache: &NodeSymbolCache,
) -> Vec<StackFrameWire> {
    log_fast_unwinder_fallback_once();
    Vec::new()
}

impl NodeRankManager {
    pub fn new(cleanup_files: Vec<PathBuf>) -> Arc<Self> {
        let mgr = Arc::new(Self {
            ranks: Mutex::new(HashMap::new()),
            active_breaks: Mutex::new(HashMap::new()),
            symbol_cache: NodeSymbolCache::new(),
            agent_cell: OnceCell::new(),
            session_cleanup_files: Mutex::new(cleanup_files),
            attach_locks: Mutex::new(HashMap::new()),
            gdb_choice_by_exe: Mutex::new(HashMap::new()),
            gdb_spawn_sem: Arc::new(tokio::sync::Semaphore::new(attach_parallelism())),
            max_gdb_per_node: max_gdb_per_node_budget(),
            evict_lock: Mutex::new(()),
            in_flight_attaches: Arc::new(AtomicUsize::new(0)),
            attach_slot_notify: Arc::new(Notify::new()),
            session_id: std::sync::OnceLock::new(),
            mem_threshold: Mutex::new(None),
            mem_threshold_fired: std::sync::atomic::AtomicBool::new(false),
            attach_watchdog: Mutex::new(None),
        });
        Self::spawn_unattached_proc_monitor(Arc::clone(&mgr));
        mgr
    }

    /// Whether `rank`'s executable is a GPU binary whose vendor debugger was selected.
    async fn rank_needs_gpu_debugger(&self, rank: u32) -> bool {
        let pid = {
            let guard = self.ranks.lock().await;
            match guard.get(&rank) {
                Some(m) if m.gdb.is_none() && !m.exited => m.pid,
                _ => return false,
            }
        };
        let choice = self.gdb_choice_for_pid(pid).await;
        mpidbg_gdbmi::GdbFlavor::from_program_path(&choice.program)
            != mpidbg_gdbmi::GdbFlavor::GnuGdb
    }

    /// Picks the GDB for `pid`'s executable (cached per executable path).
    async fn gdb_choice_for_pid(&self, pid: u32) -> GdbChoice {
        let exe = fs::read_link(format!("/proc/{pid}/exe")).unwrap_or_default();
        if let Some(c) = self.gdb_choice_by_exe.lock().await.get(&exe) {
            return c.clone();
        }
        let exe_for_probe = exe.clone();
        let choice = tokio::task::spawn_blocking(move || {
            let dwarf = mpidbg_unwind::dwarf_level_for_gdb(&exe_for_probe);
            mpidbg_gdbmi::select_gdb_for_exe(&exe_for_probe, dwarf)
        })
        .await
        .unwrap_or_else(|_| GdbChoice {
            program: PathBuf::from("gdb"),
            major: None,
            note: None,
            capable: true,
        });
        if let Some(note) = &choice.note {
            eprintln!("mpidbg-daemon: {note}");
        }
        self.gdb_choice_by_exe
            .lock()
            .await
            .insert(exe, choice.clone());
        choice
    }

    /// `"<loc> (PENDING: <reason>)"` label for a breakpoint GDB could not resolve on `rank`.
    async fn pending_location_label(&self, rank: u32, loc: &str) -> String {
        let why = self
            .gdb_note_for_rank(rank)
            .await
            .unwrap_or_else(|| "location not found in loaded debug info".into());
        format!("{loc} (PENDING: {why})")
    }

    /// Diagnostic note for the GDB driving `rank` (why breakpoints may stay pending).
    async fn gdb_note_for_rank(&self, rank: u32) -> Option<String> {
        let pid = self.ranks.lock().await.get(&rank).map(|m| m.pid)?;
        let exe = fs::read_link(format!("/proc/{pid}/exe")).ok()?;
        self.gdb_choice_by_exe
            .lock()
            .await
            .get(&exe)
            .and_then(|c| (!c.capable).then(|| c.note.clone()).flatten())
    }

    pub fn set_agent(&self, agent: TreeNodeAgent) {
        let _ = self.agent_cell.set(agent);
    }

    /// Parsed ASan/UBSan findings written by `pid` into this session's sanitizer directory.
    fn sanitizer_reports_for_pid(&self, pid: u32) -> Vec<mpidbg_protocol::SanitizerReportWire> {
        let Some(sid) = self.session_id.get() else {
            return Vec::new();
        };
        let dir = crate::rank_shim::sanitizer_dir(sid);
        let mut out = Vec::new();
        for tool in ["asan", "ubsan"] {
            if let Ok(text) = fs::read_to_string(dir.join(format!("{tool}.{pid}"))) {
                out.extend(mpidbg_core::parse_sanitizer_log(&text));
            }
        }
        for cs_tool in ["memcheck", "racecheck", "initcheck", "synccheck"] {
            if let Ok(text) = fs::read_to_string(dir.join(format!("cs.{cs_tool}.{pid}.log"))) {
                out.extend(mpidbg_core::parse_compute_sanitizer_log(&text, cs_tool));
            }
        }
        out
    }

    fn emit_sanitizer_reports(&self, rank: u32, pid: u32) {
        for rep in self.sanitizer_reports_for_pid(pid) {
            self.emit_upward(
                RankSet::singleton(rank),
                AggregatedPayload::SanitizerReport(rep),
            );
        }
    }

    /// Reads the final exit heap/GPU stats from `/dev/shm` (`${MPIDBG_HEAP_PREFIX}<pid>` +
    /// `.gpu` + `.maps`) and pushes them upstream before the exit event so Slurm `proctrack/cgroup`
    /// step teardown cannot kill the daemon before the coordinator queries exit leaks.
    fn exit_heap_sample_for_pid(&self, pid: u32) -> Option<mpidbg_protocol::HeapSampleWire> {
        let sid = self.session_id.get()?;
        let path = format!("{}{pid}", crate::rank_shim::heap_prefix(sid));
        read_heap_sample(&path, pid, &self.symbol_cache)
    }

    fn emit_exit_heap_sample(&self, rank: u32, pid: u32) {
        let Some(sid) = self.session_id.get() else {
            return;
        };
        let path = format!("{}{pid}", crate::rank_shim::heap_prefix(sid));
        if let Some(sample) = read_heap_sample(&path, pid, &self.symbol_cache) {
            self.emit_upward(
                RankSet::singleton(rank),
                AggregatedPayload::HeapSample(sample),
            );
        }
        ack_heap_shm_exit(&path);
    }

    fn emit_upward(&self, ranks: RankSet, payload: AggregatedPayload) {
        if let Some(ag) = self.agent_cell.get() {
            ag.emit_async_event(ranks, payload);
        }
    }

    /// Monitors unattached running local processes every 40ms for normal exit OR
    /// crash-guard stop (`/tmp/mpidbg-crash-<pid>.info` from `WI-007`).
    fn spawn_unattached_proc_monitor(mgr: Arc<Self>) {
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(Duration::from_millis(40));
            let mut tick_count: u64 = 0;
            loop {
                ticker.tick().await;
                tick_count = tick_count.wrapping_add(1);
                let mut events: Vec<(u32, AggregatedPayload)> = Vec::new();
                {
                    let mut guard = mgr.ranks.lock().await;
                    for (&rank, mr) in guard.iter_mut() {
                        if mr.exited || mr.gdb.is_some() || mr.sampling {
                            continue;
                        }
                        match read_proc_state_char(mr.pid) {
                            None | Some('Z') | Some('X') => {
                                mr.exited = true;
                                mr.paused_sigstop = false;
                                // Push sanitizer findings and final exit heap/GPU stats before the
                                // exit event (Slurm `proctrack/cgroup` may tear down the node
                                // daemon right after the last rank exits).
                                for rep in mgr.sanitizer_reports_for_pid(mr.pid) {
                                    events.push((rank, AggregatedPayload::SanitizerReport(rep)));
                                }
                                if !mr.heap_exit_pushed {
                                    mr.heap_exit_pushed = true;
                                    if let Some(sample) = mgr.exit_heap_sample_for_pid(mr.pid) {
                                        events.push((rank, AggregatedPayload::HeapSample(sample)));
                                    }
                                    if let Some(sid) = mgr.session_id.get() {
                                        let p = format!(
                                            "{}{}",
                                            crate::rank_shim::heap_prefix(sid),
                                            mr.pid
                                        );
                                        ack_heap_shm_exit(&p);
                                    }
                                }
                                // `crash_guard.so` leaves the status of a non-zero exit and where it
                                // was called from (`WI-042`).
                                let (code, top_frame) = take_exit_info(mr.pid);
                                events.push((
                                    rank,
                                    AggregatedPayload::Stopped {
                                        reason: match code {
                                            Some(code) => StopReason::Exited { code },
                                            None => StopReason::ExitedNormally,
                                        },
                                        top_frame,
                                    },
                                ));
                            }
                            Some('T') | Some('t') if !mr.paused_sigstop => {
                                // Only treat an unattached `'T'` stop as a crash if `crash_guard.so`
                                // wrote `/tmp/mpidbg-crash-<pid>.info` (avoids racing with transient SIGCONT!).
                                // `crash_guard.so` froze the rank right after MPI_Init returned
                                // (`MPIDBG_STOP_AFTER_INIT`): report it as stopped, held like the
                                // startup hold (the next `continue` sends SIGCONT).
                                if fs::remove_file(format!("/tmp/mpidbg-init-{}", mr.pid)).is_ok() {
                                    mr.paused_sigstop = true;
                                    let cache = mgr.symbol_cache.clone();
                                    // Skip the freeze itself (syscall, crash_guard, MPI_Init wrappers).
                                    let (_, frames) = strip_crash_guard_frames(sample_local_stack(
                                        mr.pid, 16, true, &cache,
                                    ));
                                    let top_frame = frames.into_iter().next();
                                    events.push((
                                        rank,
                                        AggregatedPayload::Stopped {
                                            reason: StopReason::StartupHold,
                                            top_frame,
                                        },
                                    ));
                                    continue;
                                }
                                let heaperr_file =
                                    PathBuf::from(format!("/tmp/mpidbg-heaperr-{}.info", mr.pid));
                                if heaperr_file.exists() {
                                    let pid = mr.pid;
                                    let cache = mgr.symbol_cache.clone();
                                    if let Some((reason, top_frame)) =
                                        read_heap_error_file(pid, &cache)
                                    {
                                        mr.paused_sigstop = true;
                                        mr.crash_trapped = true;
                                        events.push((
                                            rank,
                                            AggregatedPayload::Stopped { reason, top_frame },
                                        ));
                                        continue;
                                    }
                                }
                                let crash_file =
                                    PathBuf::from(format!("/tmp/mpidbg-crash-{}.info", mr.pid));
                                if let Some(info) = read_own_marker(&crash_file) {
                                    let _ = fs::remove_file(&crash_file);
                                    mr.paused_sigstop = true;
                                    mr.crash_trapped = true;
                                    let mut parts = info.lines();
                                    let sig_name =
                                        parts.next().unwrap_or("SIGSEGV").trim().to_string();
                                    let meaning = parts
                                        .next()
                                        .unwrap_or("Fatal signal intercepted by crash_guard")
                                        .trim()
                                        .to_string();
                                    let fault_pc = parts.next().and_then(|s| {
                                        u64::from_str_radix(s.trim().trim_start_matches("0x"), 16)
                                            .ok()
                                    });
                                    let cache = mgr.symbol_cache.clone();
                                    let pid = mr.pid;
                                    let (_, frames) = strip_crash_guard_frames(sample_local_stack(
                                        pid, 16, true, &cache,
                                    ));
                                    let top_frame = frames.into_iter().next().or_else(|| {
                                        fault_pc.and_then(|pc| {
                                            mpidbg_unwind::symbolize_process_pc(pid, pc, &cache)
                                        })
                                    });
                                    let prefix = mgr
                                        .session_id
                                        .get()
                                        .map(|s| crate::rank_shim::heap_prefix(s));
                                    let reason = prefix
                                        .as_deref()
                                        .and_then(|p| {
                                            maybe_upgrade_sigsegv_to_heap_error(
                                                p,
                                                pid,
                                                &sig_name,
                                                &meaning,
                                                top_frame.as_ref(),
                                                &cache,
                                            )
                                        })
                                        .unwrap_or(StopReason::SignalReceived {
                                            signal_name: sig_name,
                                            meaning,
                                        });
                                    events.push((
                                        rank,
                                        AggregatedPayload::Stopped { reason, top_frame },
                                    ));
                                }
                            }
                            _ => {}
                        }
                    }
                }
                for (rank, payload) in events {
                    mgr.emit_upward(RankSet::singleton(rank), payload);
                }

                // Detect ranks currently parked in `heap_tracker_fini()` (`stats->pid == 0`),
                // symbolize & push their final exit heap/GPU stats upstream, and set the ACK bit
                // so the rank can finish exiting AFTER the coordinator receives its exit report
                // (prevents Slurm `proctrack/cgroup` from killing the daemon mid-symbolization).
                if let Some(sid) = mgr.session_id.get() {
                    let prefix = crate::rank_shim::heap_prefix(sid);
                    let candidates: Vec<(u32, u32)> = {
                        let guard = mgr.ranks.lock().await;
                        guard
                            .iter()
                            .filter(|(_, mr)| !mr.heap_exit_pushed)
                            .map(|(&r, mr)| (r, mr.pid))
                            .collect()
                    };
                    let mut finished_ready: Vec<(u32, u32, String)> = Vec::new();
                    for (r, pid) in candidates {
                        let path = format!("{prefix}{pid}");
                        if heap_shm_is_finished(&path) {
                            finished_ready.push((r, pid, path));
                        }
                    }
                    if !finished_ready.is_empty() {
                        {
                            let mut guard = mgr.ranks.lock().await;
                            for (r, _, _) in &finished_ready {
                                if let Some(mr) = guard.get_mut(r) {
                                    mr.heap_exit_pushed = true;
                                }
                            }
                        }
                        let cache = mgr.symbol_cache.clone();
                        let mut ack_paths = Vec::with_capacity(finished_ready.len());
                        for (r, pid, path) in finished_ready {
                            let path_c = path.clone();
                            let cache_c = cache.clone();
                            if let Ok(Some(sample)) = tokio::task::spawn_blocking(move || {
                                read_heap_sample(&path_c, pid, &cache_c)
                            })
                            .await
                            {
                                mgr.emit_upward(
                                    RankSet::singleton(r),
                                    AggregatedPayload::HeapSample(sample),
                                );
                            }
                            ack_paths.push(path);
                        }
                        // Brief pause so the tree agent's coalescer flushes the HeapSample frame
                        // over TCP before the ranks exit and Slurm tears down the step cgroup.
                        tokio::time::sleep(Duration::from_millis(25)).await;
                        for path in ack_paths {
                            ack_heap_shm_exit(&path);
                        }
                    }
                }

                // Pre-OOM node memory threshold check every ~120ms (`WI-081`).
                if tick_count.is_multiple_of(3)
                    && !mgr
                        .mem_threshold_fired
                        .load(std::sync::atomic::Ordering::Relaxed)
                {
                    let maybe_thresh = mgr.mem_threshold.lock().await.clone();
                    if let Some(thresh) = maybe_thresh {
                        let live_ranks: Vec<(u32, u32)> = {
                            let guard = mgr.ranks.lock().await;
                            guard
                                .iter()
                                .filter(|(_, mr)| !mr.exited && !mr.paused_sigstop)
                                .map(|(&r, mr)| (r, mr.pid))
                                .collect()
                        };
                        if !live_ranks.is_empty() {
                            let triggered = match thresh.kind {
                                mpidbg_protocol::MemThresholdKind::PercentTenths(tenths) => {
                                    read_node_memory_status().and_then(|(used, limit)| {
                                        (limit > 0
                                            && used.saturating_mul(1000)
                                                >= limit.saturating_mul(u64::from(tenths)))
                                        .then_some((used, limit))
                                    })
                                }
                                mpidbg_protocol::MemThresholdKind::Bytes(limit) => {
                                    let rss_sum: u64 = live_ranks
                                        .iter()
                                        .map(|(_, pid)| read_proc_rss_bytes(*pid))
                                        .sum();
                                    let used = if rss_sum > 0 {
                                        rss_sum
                                    } else if let Some(sid) = mgr.session_id.get() {
                                        let prefix = crate::rank_shim::heap_prefix(sid);
                                        live_ranks
                                            .iter()
                                            .filter_map(|(_, pid)| {
                                                read_heap_live_bytes_fast(&format!("{prefix}{pid}"))
                                            })
                                            .sum()
                                    } else {
                                        0
                                    };
                                    (used >= limit).then_some((used, limit))
                                }
                            };
                            if let Some((used_bytes, limit_bytes)) = triggered {
                                mgr.mem_threshold_fired
                                    .store(true, std::sync::atomic::Ordering::Relaxed);
                                let node = hostname_string();
                                let mut stop_events: Vec<(u32, Option<StackFrameWire>)> =
                                    Vec::new();
                                {
                                    let mut guard = mgr.ranks.lock().await;
                                    for &(rank, pid) in &live_ranks {
                                        if let Some(mr) = guard.get_mut(&rank) {
                                            if !thresh.warn_only {
                                                unsafe {
                                                    let _ = libc::kill(
                                                        pid as libc::pid_t,
                                                        libc::SIGSTOP,
                                                    );
                                                }
                                                wait_until_stopped_state(
                                                    pid,
                                                    Duration::from_millis(150),
                                                );
                                                mr.paused_sigstop = true;
                                                mr.crash_trapped = true;
                                            }
                                            let top = if !thresh.warn_only
                                                && fast_unwinder_available()
                                            {
                                                sample_local_stack(pid, 4, true, &mgr.symbol_cache)
                                                    .into_iter()
                                                    .next()
                                            } else {
                                                None
                                            };
                                            stop_events.push((rank, top));
                                        }
                                    }
                                }
                                for (rank, top_frame) in stop_events {
                                    mgr.emit_upward(
                                        RankSet::singleton(rank),
                                        AggregatedPayload::Stopped {
                                            reason: StopReason::MemoryThreshold {
                                                node: node.clone(),
                                                used_bytes,
                                                limit_bytes,
                                                threshold_label: thresh.label.clone(),
                                                warn_only: thresh.warn_only,
                                            },
                                            top_frame,
                                        },
                                    );
                                }
                            }
                        }
                    }
                }
            }
        });
    }

    pub async fn register_stopped_rank(
        &self,
        rank: u32,
        pid: u32,
        exe_path: PathBuf,
        reason: StopReason,
    ) -> Option<StackFrameWire> {
        let top_frame = {
            let cache = self.symbol_cache.clone();
            tokio::task::spawn_blocking(move || {
                sample_local_stack(pid, 2, true, &cache).into_iter().next()
            })
            .await
            .ok()
            .flatten()
        };
        tracing::debug!(
            rank,
            pid,
            top = ?top_frame.as_ref().map(|f| f.func.clone()),
            state = ?read_proc_state_char(pid),
            "registered stopped rank"
        );

        {
            let mut guard = self.ranks.lock().await;
            guard.insert(
                rank,
                ManagedRank {
                    rank,
                    pid,
                    exe_path,
                    paused_sigstop: true,
                    crash_trapped: false,
                    exited: false,
                    heap_exit_pushed: false,
                    rr_port: None,
                    swallow_initial_sigstop: Arc::new(AtomicBool::new(false)),
                    sigint_owner: Arc::new(AtomicU8::new(SIGINT_USER)),
                    gdb: None,
                    last_gdb_use: std::time::Instant::now(),
                    selected_frame_level: None,
                    selected_frame_lwp: None,
                    is_gpu: false,
                    trace_active: false,
                    bkpt_global_to_gdb: HashMap::new(),
                    bkpt_gdb_to_global: HashMap::new(),
                    bkpt_pending: std::collections::HashSet::new(),
                    sampling: false,
                },
            );
        }

        if let Some(ag) = self.agent_cell.get() {
            ag.add_local_ranks(&RankSet::singleton(rank));
            ag.emit_async_event(
                RankSet::singleton(rank),
                AggregatedPayload::Stopped {
                    reason,
                    top_frame: top_frame.clone(),
                },
            );
        }
        top_frame
    }

    /// Registers a rank whose process is an `rr replay` debug server (`WI-022`): no ptrace, GDB
    /// connects over the remote protocol and the rank starts stopped at the beginning of the trace.
    pub async fn register_replay_rank(
        self: &Arc<Self>,
        rank: u32,
        pid: u32,
        exe_path: PathBuf,
        port: u16,
    ) {
        {
            let mut guard = self.ranks.lock().await;
            guard.insert(
                rank,
                ManagedRank {
                    rank,
                    pid,
                    exe_path,
                    paused_sigstop: false,
                    crash_trapped: false,
                    exited: false,
                    heap_exit_pushed: false,
                    rr_port: Some(port),
                    swallow_initial_sigstop: Arc::new(AtomicBool::new(false)),
                    sigint_owner: Arc::new(AtomicU8::new(SIGINT_USER)),
                    gdb: None,
                    last_gdb_use: std::time::Instant::now(),
                    selected_frame_level: None,
                    selected_frame_lwp: None,
                    is_gpu: false,
                    trace_active: false,
                    bkpt_global_to_gdb: HashMap::new(),
                    bkpt_gdb_to_global: HashMap::new(),
                    bkpt_pending: std::collections::HashSet::new(),
                    sampling: false,
                },
            );
        }
        let top = match self.ensure_gdb_for_rank(rank).await {
            Ok(g) => g
                .stack_list_frames(Some(0), Some(1))
                .await
                .ok()
                .and_then(|f| f.into_iter().next()),
            Err(e) => {
                tracing::warn!(rank, "rr replay connect failed: {e:#}");
                None
            }
        };
        if let Some(ag) = self.agent_cell.get() {
            ag.add_local_ranks(&RankSet::singleton(rank));
            ag.emit_async_event(
                RankSet::singleton(rank),
                AggregatedPayload::Stopped {
                    reason: StopReason::StartupHold,
                    top_frame: top,
                },
            );
        }
    }

    /// Attaches GDB to every listed rank that has none yet, several at a time. A rank's GDB start-up
    /// (spawn, attach, symbol load from the shared filesystem) takes ~0.5 s or more, so doing 128 of
    /// them one after another per node dominated every first command at scale. Concurrency is
    /// `MPIDBG_GDB_ATTACH_PAR` (default: the CPUs available to the daemon, clamped to 4..=16). Failures are left for the per-rank call to report.
    async fn prefetch_gdbs(self: &Arc<Self>, ranks: &[u32]) {
        let par = attach_parallelism();
        let (missing, sample_pid): (Vec<u32>, Option<u32>) = {
            let guard = self.ranks.lock().await;
            let missing: Vec<u32> = ranks
                .iter()
                .copied()
                .filter(|r| guard.get(r).is_some_and(|m| m.gdb.is_none() && !m.exited))
                .collect();
            let pid = missing.first().and_then(|r| guard.get(r)).map(|m| m.pid);
            (missing, pid)
        };
        if missing.len() < 2 {
            return;
        }
        if let Some(pid) = sample_pid {
            // Cold shared libraries read by dozens of GDBs at once from Lustre/DVS take tens of
            // seconds (40 s for 64 GDBs on ARCHER2); one serial read first takes ~2 s.
            let t = std::time::Instant::now();
            let n = tokio::task::spawn_blocking(move || prewarm_mapped_files(pid))
                .await
                .unwrap_or(0);
            tracing::debug!(
                files = n,
                ms = t.elapsed().as_millis() as u64,
                "prewarmed mapped files"
            );
        }
        // When the per-node GDB pool is bounded below the requested rank count, do not eagerly
        // prefetch all ranks at once (which would immediately thrash LRU eviction); let per-rank
        // operations attach and evict sequentially through the pool (`WI-089`).
        if self.max_gdb_per_node > 0 && missing.len() > self.max_gdb_per_node {
            return;
        }
        let sem = Arc::new(tokio::sync::Semaphore::new(par));
        let mut set = tokio::task::JoinSet::new();
        for r in missing {
            let mgr = Arc::clone(self);
            let sem = Arc::clone(&sem);
            set.spawn(async move {
                if let Ok(_permit) = sem.acquire().await {
                    let _ = mgr.ensure_gdb_for_rank(r).await;
                }
            });
        }
        while set.join_next().await.is_some() {}
    }

    /// Ensures a live `GdbSession` is attached to `rank`, planting any active global breakpoints.
    /// Concurrent callers for the same rank wait for the first attach and share its result.
    async fn ensure_gdb_for_rank(self: &Arc<Self>, rank: u32) -> Result<Arc<GdbSession>> {
        let lock = Arc::clone(self.attach_locks.lock().await.entry(rank).or_default());
        let _attaching = lock.lock().await;
        self.ensure_gdb_for_rank_locked(rank).await
    }

    /// Reserves one slot in the per-node GDB pool (`attached + in_flight <= max_gdb_per_node`,
    /// `WI-089` / `WI-102`) before spawning GDB, evicting the least-recently-used idle, unpinned
    /// GDB session when needed. Ranks with active breakpoints/watchpoints, trapped faults, GPU
    /// debuggers, `rr` replay, `diff-run` counters, or running state are never evicted.
    ///
    /// Returns an RAII guard that decrements `in_flight_attaches` and wakes waiting attaches on
    /// drop (or on `.commit()` once `mr.gdb = Some(...)` has been stored under `self.ranks`).
    async fn reserve_gdb_pool_slot(&self, for_rank: u32) -> InFlightAttachGuard {
        if self.max_gdb_per_node == 0 {
            return InFlightAttachGuard::inactive();
        }
        let busy_wait_start = std::time::Instant::now();
        loop {
            let need_wait = {
                let _evicting = self.evict_lock.lock().await;
                let (active, in_flight, candidate, has_unpinned_busy) = {
                    let guard = self.ranks.lock().await;
                    let active = guard.values().filter(|m| m.gdb.is_some()).count();
                    let in_flight = self.in_flight_attaches.load(Ordering::SeqCst);
                    if active + in_flight < self.max_gdb_per_node {
                        self.in_flight_attaches.fetch_add(1, Ordering::SeqCst);
                        return InFlightAttachGuard::armed(
                            Arc::clone(&self.in_flight_attaches),
                            Arc::clone(&self.attach_slot_notify),
                        );
                    }
                    let is_unpinned = |m: &ManagedRank| {
                        m.rank != for_rank
                            && !m.exited
                            && !m.crash_trapped
                            && !m.is_gpu
                            && !m.trace_active
                            && m.rr_port.is_none()
                            && m.bkpt_global_to_gdb.is_empty()
                    };
                    let candidate = guard
                        .values()
                        .filter(|m| {
                            is_unpinned(m)
                                && m.gdb.as_ref().is_some_and(|g| Arc::strong_count(g) <= 2)
                                && read_proc_state_char(m.pid) == Some('t')
                        })
                        .min_by_key(|m| m.last_gdb_use)
                        .map(|m| (m.rank, m.pid));
                    let has_unpinned_busy = candidate.is_none()
                        && guard.values().any(|m| is_unpinned(m) && m.gdb.is_some());
                    (active, in_flight, candidate, has_unpinned_busy)
                };

                if let Some((v_rank, v_pid)) = candidate {
                    let v_lock =
                        Arc::clone(self.attach_locks.lock().await.entry(v_rank).or_default());
                    if let Ok(_v_guard) = v_lock.try_lock() {
                        let maybe_gdb = {
                            let mut guard = self.ranks.lock().await;
                            if let Some(mr) = guard.get_mut(&v_rank) {
                                if mr.gdb.as_ref().is_some_and(|g| Arc::strong_count(g) <= 2)
                                    && mr.bkpt_global_to_gdb.is_empty()
                                    && !mr.crash_trapped
                                    && !mr.trace_active
                                {
                                    mr.paused_sigstop = true;
                                    mr.gdb.take()
                                } else {
                                    None
                                }
                            } else {
                                None
                            }
                        };
                        if let Some(v_gdb) = maybe_gdb {
                            // Deliver SIGSTOP before detaching GDB so the rank stays frozen in
                            // group-stop rather than resuming freely when ptrace releases it.
                            unsafe {
                                let _ = libc::kill(v_pid as libc::pid_t, libc::SIGSTOP);
                            }
                            let _ = v_gdb.detach().await;
                            let _ = v_gdb.shutdown().await;
                            wait_until_stopped_state(v_pid, Duration::from_millis(100));
                            self.attach_slot_notify.notify_waiters();
                            tracing::debug!(
                                evicted_rank = v_rank,
                                for_rank,
                                cap = self.max_gdb_per_node,
                                "evicted idle GDB from node pool"
                            );
                            continue;
                        }
                    }
                    // Victim became busy; re-evaluate after brief wait.
                    true
                } else if (in_flight > 0 && active < self.max_gdb_per_node)
                    || (has_unpinned_busy && busy_wait_start.elapsed() < Duration::from_secs(10))
                {
                    // Either attaches in flight still hold the remaining slots below the cap (wait:
                    // once they commit they may become evictable, and `attached + in_flight` stays
                    // within `max_gdb_per_node`) or an unpinned GDB is finishing a call.
                    true
                } else {
                    // The cap is already full of pinned GDBs (breakpoints/fault/GPU/rr/diff-run), so
                    // this attach overshoots it whatever happens: allow the pinned override at once,
                    // concurrently with other attaches in flight. Waiting for those to drain first
                    // made every attach above the cap run one at a time (PR 17 review: 0.6 s per rank,
                    // minutes for `break` on 128 ranks per node with the default cap).
                    self.in_flight_attaches.fetch_add(1, Ordering::SeqCst);
                    return InFlightAttachGuard::armed(
                        Arc::clone(&self.in_flight_attaches),
                        Arc::clone(&self.attach_slot_notify),
                    );
                }
            };
            if need_wait {
                let _ = tokio::time::timeout(
                    Duration::from_millis(50),
                    self.attach_slot_notify.notified(),
                )
                .await;
            }
        }
    }

    /// Reads the stacks of a *running* rank with a GDB that attaches, looks and detaches, so the rank
    /// runs on (`BUG-029`). This is what the fast unwinder does on x86_64; `ensure_gdb_for_rank` would
    /// leave the rank stopped under GDB while the coordinator still counts it as running. Returns
    /// `None` when the rank is stopped or already has a GDB.
    ///
    /// Run it in a task of its own: a cancelled call would leave its GDB attached.
    async fn sample_running_rank(
        self: &Arc<Self>,
        rank: u32,
        max_depth: u32,
        threads: ThreadScope,
    ) -> Result<Option<ThreadFrames>> {
        let lock = Arc::clone(self.attach_locks.lock().await.entry(rank).or_default());
        let _attaching = lock.lock().await;
        let _spawn_permit = self
            .gdb_spawn_sem
            .acquire()
            .await
            .context("GDB spawn semaphore closed")?;
        let _slot = self.reserve_gdb_pool_slot(rank).await;
        // A rank that has just stopped itself is reported by the process monitor within a tick or two.
        let mut tries = 0;
        let pid = loop {
            {
                let mut guard = self.ranks.lock().await;
                let mr = guard.get_mut(&rank).context("rank missing")?;
                if mr.exited {
                    bail!("Rank {rank} has already exited");
                }
                if mr.gdb.is_some() || mr.paused_sigstop || mr.crash_trapped || mr.rr_port.is_some()
                {
                    return Ok(None);
                }
                if !matches!(read_proc_state_char(mr.pid), Some('T' | 't')) {
                    mr.sampling = true;
                    break mr.pid;
                }
            }
            tries += 1;
            if tries > 20 {
                bail!("Rank {rank} is stopped by something other than mpidbg");
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        };
        let res = self
            .sample_with_transient_gdb(pid, max_depth, threads)
            .await;
        // The stop `crash_guard.so` gives itself (marker file first, then SIGSTOP) can fall into the
        // attach, and GDB then consumes it. Give the rank time to stop by itself before doing it: a
        // second SIGSTOP on top of its own would stop it again after the next `continue`.
        for _ in 0..20 {
            if !has_stop_marker(pid) || read_proc_state_char(pid) == Some('T') {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let mut guard = self.ranks.lock().await;
        if let Some(mr) = guard.get_mut(&rank) {
            mr.sampling = false;
            // `paused_sigstop`: an `interrupt` arrived meanwhile and its SIGSTOP went the same way.
            if (mr.paused_sigstop || has_stop_marker(pid))
                && !matches!(read_proc_state_char(pid), Some('T') | None)
            {
                unsafe {
                    let _ = libc::kill(pid as libc::pid_t, libc::SIGSTOP);
                }
            }
        }
        res.map(Some)
    }

    /// Reads the stacks of a rank that runs under its own GDB (`BUG-031`): GDB lists no frames of a running
    /// program, so the rank is stopped, read and resumed without the stop being reported. Returns `None`
    /// if the rank is left alone because that would disturb it: it is in the middle of a step, which a
    /// signal would end, or under a GPU debugger, an `rr` replay or a `diff-run` trace.
    ///
    /// Run it in a task of its own: a cancelled call could leave the rank stopped.
    async fn sample_attached_rank(
        self: &Arc<Self>,
        rank: u32,
        g: Arc<GdbSession>,
        max_depth: u32,
        threads: ThreadScope,
    ) -> Result<Option<ThreadFrames>> {
        let lock = Arc::clone(self.attach_locks.lock().await.entry(rank).or_default());
        let _sampling = lock.lock().await;
        let (pid, owner) = {
            let guard = self.ranks.lock().await;
            let mr = guard.get(&rank).context("rank missing")?;
            if mr.exited
                || mr.is_gpu
                || mr.rr_port.is_some()
                || mr.trace_active
                || g.is_stepping()
                || !mr.gdb.as_ref().is_some_and(|cur| Arc::ptr_eq(cur, &g))
            {
                return Ok(None);
            }
            (mr.pid, Arc::clone(&mr.sigint_owner))
        };
        let tracepoints = self.gdb_tracepoint_ids(rank).await;
        let mut events = g.subscribe();
        owner.store(SIGINT_SAMPLER, Ordering::SeqCst);
        g.interrupt(Some(pid))?;
        let ours = tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                match events.recv().await {
                    Ok(GdbAsyncEvent::Stopped { reason, frame, .. }) => {
                        if is_sigint_stop(&reason, frame.as_ref()) {
                            break true;
                        }
                        // The event watcher resumes from these by itself: the signal is still to come.
                        let passing = match &reason {
                            StopReason::Interrupted => true,
                            StopReason::SignalReceived { signal_name, .. } => {
                                signal_name == "SIGCONT"
                            }
                            StopReason::BreakpointHit { bkpt_id } => tracepoints.contains(bkpt_id),
                            _ => false,
                        };
                        if !passing {
                            break false;
                        }
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Closed) => break false,
                    _ => {}
                }
            }
        })
        .await
        .unwrap_or(false);
        // Not our stop (yet): a breakpoint or a fault came first, or the program blocks the signal. The
        // event watcher takes care of the signal when it arrives, unless it has seen it just now.
        if !ours
            && owner
                .compare_exchange(
                    SIGINT_SAMPLER,
                    SIGINT_LEFTOVER,
                    Ordering::SeqCst,
                    Ordering::SeqCst,
                )
                .is_ok()
        {
            // A rank that stopped for a reason of its own is readable.
            return gdb_thread_stacks(&g, pid, max_depth, threads, &self.symbol_cache)
                .await
                .map(Some);
        }
        let res = gdb_thread_stacks(&g, pid, max_depth, threads, &self.symbol_cache).await;
        // The event watcher must have seen this stop before the next one can happen, or it would take
        // the next for this one.
        for _ in 0..200 {
            if owner.load(Ordering::SeqCst) != SIGINT_SAMPLER {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        // Only while it is still in our stop: a rank that something else has resumed may be in a stop of
        // its own by now, which is the user's.
        for attempt in 0..20u32 {
            match g.exec_continue().await {
                Ok(()) => break,
                Err(e) => tracing::debug!(rank, attempt, "resume after a sample failed: {e}"),
            }
            if !matches!(read_proc_state_char(pid), Some('t' | 'T')) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        res.map(Some)
    }

    /// The breakpoint numbers that the rank's GDB uses for tracepoints.
    async fn gdb_tracepoint_ids(&self, rank: u32) -> HashSet<u32> {
        let traces: HashSet<u32> = self
            .active_breaks
            .lock()
            .await
            .iter()
            .filter(|(_, b)| matches!(b.kind, BreakKind::Trace { .. }))
            .map(|(gid, _)| *gid)
            .collect();
        let guard = self.ranks.lock().await;
        guard
            .get(&rank)
            .into_iter()
            .flat_map(|mr| mr.bkpt_gdb_to_global.iter())
            .filter(|(_, gid)| traces.contains(gid))
            .map(|(lid, _)| *lid)
            .collect()
    }

    async fn sample_with_transient_gdb(
        &self,
        pid: u32,
        max_depth: u32,
        threads: ThreadScope,
    ) -> Result<ThreadFrames> {
        let choice = self.gdb_choice_for_pid(pid).await;
        // Host stacks only: a vendor debugger would also halt the GPU.
        let program = if mpidbg_gdbmi::GdbFlavor::from_program_path(&choice.program)
            == mpidbg_gdbmi::GdbFlavor::GnuGdb
        {
            choice.program
        } else {
            PathBuf::from("gdb")
        };
        let gdb = GdbSession::spawn(GdbConfig {
            program,
            ..GdbConfig::default()
        })
        .await?;
        let res = match gdb.attach(pid).await {
            Ok(()) => gdb_thread_stacks(&gdb, pid, max_depth, threads, &self.symbol_cache).await,
            Err(e) => Err(e).with_context(|| format!("GDB attach failed (pid {pid})")),
        };
        let detached = gdb.detach().await.is_ok();
        let _ = gdb.shutdown().await;
        if !detached {
            // A GDB killed while attached or attaching can leave the SIGSTOP it sent behind. SIGCONT to
            // a running process is harmless; a stop meant to last is restored by the caller.
            unsafe {
                let _ = libc::kill(pid as libc::pid_t, libc::SIGCONT);
            }
        }
        res
    }

    async fn ensure_gdb_for_rank_locked(self: &Arc<Self>, rank: u32) -> Result<Arc<GdbSession>> {
        let t_start = std::time::Instant::now();
        {
            let mut guard = self.ranks.lock().await;
            let Some(mr) = guard.get_mut(&rank) else {
                bail!("Rank {rank} not managed on this node");
            };
            if mr.exited {
                bail!("Rank {rank} has already exited");
            }
            if let Some(g) = &mr.gdb {
                mr.last_gdb_use = std::time::Instant::now();
                return Ok(Arc::clone(g));
            }
        }

        // Bound simultaneous GDB process spawns and reserve a strict slot in the node LRU pool.
        let _spawn_permit = self
            .gdb_spawn_sem
            .acquire()
            .await
            .context("GDB spawn semaphore closed")?;
        let slot_guard = self.reserve_gdb_pool_slot(rank).await;

        let (pid, had_sigstop, was_crash_trapped, saved_frame_level, saved_frame_lwp) = {
            let guard = self.ranks.lock().await;
            let mr = guard.get(&rank).context("rank missing")?;
            (
                mr.pid,
                mr.paused_sigstop,
                mr.crash_trapped,
                mr.selected_frame_level,
                mr.selected_frame_lwp,
            )
        };

        let (rr_port, rr_exe) = {
            let guard = self.ranks.lock().await;
            let mr = guard.get(&rank).context("rank missing")?;
            (mr.rr_port, mr.exe_path.clone())
        };
        let choice = if rr_port.is_some() {
            // rr 5.x advertises a target description (AVX-512, bfloat16) that GDB < ~11 cannot parse
            // ("Remote 'g' packet reply is too long"); `MPIDBG_RR_GDB` selects a newer GDB.
            GdbChoice {
                program: PathBuf::from(
                    std::env::var("MPIDBG_RR_GDB").unwrap_or_else(|_| "gdb".into()),
                ),
                major: None,
                note: None,
                capable: true,
            }
        } else {
            self.gdb_choice_for_pid(pid).await
        };
        let t_choice = t_start.elapsed();
        let gdb = GdbSession::spawn(GdbConfig {
            program: choice.program.clone(),
            ..GdbConfig::default()
        })
        .await?;
        let t_spawned = t_start.elapsed();
        if let Some(major) = choice.major {
            gdb.set_version_major(major);
        }
        if let Some(port) = rr_port {
            let exe = (rr_exe.as_os_str() != "-" && rr_exe.is_file()).then_some(rr_exe.as_path());
            if let Err(e) = gdb.connect_rr(port, exe).await {
                let _ = gdb.shutdown().await;
                return Err(e).with_context(|| {
                    format!("rr replay connect failed for rank {rank} (port {port})")
                });
            }
        } else if let Err(e) = gdb.attach(pid).await {
            let _ = gdb.shutdown().await;
            // A timed-out attach force-kills GDB mid-attach. The kernel then delivers the SIGSTOP GDB
            // sent while attaching and the rank group-stops, while this manager still believes it
            // runs (`paused_sigstop == false`), so the next `continue` would not resume it (PR 17
            // review). Resume a rank that was meant to be running; a held or crash-trapped rank
            // stays stopped as intended. SIGCONT to a running process is harmless.
            if !had_sigstop && !was_crash_trapped {
                unsafe {
                    let _ = libc::kill(pid as libc::pid_t, libc::SIGCONT);
                }
            }
            return Err(e)
                .with_context(|| format!("GDB attach failed for rank {rank} (pid {pid})"));
        }

        let t_attached = t_start.elapsed();
        // Ranks are parked in group-stop (`SIGSTOP`). GDB's default `SIGSTOP` disposition is
        // `stop print pass`; GDB >= 13-ish (seen with 16.3 on ARCHER2) re-reports the pending
        // group-stop on every `-exec-continue` and re-delivers it, so the rank never leaves `_start`.
        // `nopass` keeps the (swallowed) stop report but stops re-delivering it; older GDBs behave
        // identically. Interrupts use SIGINT, and crash_guard holds are detected via its crash file.
        // The rank is still in kernel *group-stop* from the startup/attach hold (or crash_guard's
        // self-SIGSTOP). A group-stop only ends with SIGCONT; while it is active every ptrace resume
        // re-enters it and GDB reports a fresh SIGSTOP (endlessly with GDB 16.3, which unlike
        // GDB 8.2/12 does not end it on attach). GDB now holds the rank in ptrace-stop, so SIGCONT
        // clears the group-stop without letting it run; GDB passes the SIGCONT silently.
        match gdb
            .raw_cmd("-interpreter-exec console \"handle SIGSTOP stop print nopass\"")
            .await
        {
            Ok(_) => {
                tracing::debug!(rank, pid, gdb = %choice.program.display(), "gdb attached; SIGSTOP nopass")
            }
            Err(e) => tracing::warn!(rank, pid, "could not set `handle SIGSTOP nopass`: {e}"),
        }
        // Explicit, version-independent SIGCONT disposition (GDB 16.3 reports it as a stop).
        if let Err(e) = gdb
            .raw_cmd("-interpreter-exec console \"handle SIGCONT nostop noprint pass\"")
            .await
        {
            tracing::warn!(rank, pid, "could not set `handle SIGCONT nostop`: {e}");
        }
        if had_sigstop || was_crash_trapped {
            let rc = unsafe { libc::kill(pid as libc::pid_t, libc::SIGCONT) };
            tracing::debug!(rank, pid, rc, "ended group-stop under GDB (SIGCONT)");
        }

        let t_handles = t_start.elapsed();
        // Restore the user's selected frame if this rank was evicted from the LRU pool (`WI-102`),
        // or auto-select the faulting user frame when held inside `crash_guard.so`.
        let mut restored_frame = None;
        let mut restored_lwp = None;
        if let Some(lvl) = saved_frame_level {
            // Select the thread the frame was chosen in (by LWP: GDB renumbers threads), then the
            // level; keep the selection only if both succeeded, or later commands would silently read
            // another thread's or another frame's variables.
            let thread_ok = match saved_frame_lwp {
                Some(lwp) => match gdb.thread_list().await {
                    Ok(threads) => match threads.iter().find(|(_, l, _)| *l == Some(lwp)) {
                        Some((id, _, _)) => gdb.select_thread(id).await.is_ok(),
                        None => false,
                    },
                    Err(_) => false,
                },
                None => true,
            };
            if thread_ok && (lvl == 0 || gdb.stack_select_frame(lvl).await.is_ok()) {
                restored_frame = Some(lvl);
                restored_lwp = saved_frame_lwp;
            }
        } else if was_crash_trapped {
            if let Ok(frames) = gdb.stack_list_frames(Some(0), Some(15)).await {
                let (offset, _) = strip_crash_guard_frames(frames);
                if offset > 0 {
                    let _ = gdb.raw_cmd(&format!("-stack-select-frame {offset}")).await;
                    restored_frame = Some(offset as u32);
                }
            }
        }

        // Subscribe AFTER `-target-attach` completes so the initial attach stop is already past!
        let mut ev_rx = gdb.subscribe();

        // Plant all active global breakpoints on this newly attached GDB instance
        let specs: Vec<BreakSpec> = self.active_breaks.lock().await.values().cloned().collect();
        let mut g2l = HashMap::new();
        let mut l2g = HashMap::new();
        let mut pending_ids = std::collections::HashSet::new();
        for sp in specs {
            if let Ok(st) = plant_action_point(&gdb, &sp).await {
                g2l.insert(sp.id, st.number);
                l2g.insert(st.number, sp.id);
                if st.pending {
                    pending_ids.insert(sp.id);
                }
            }
        }

        tracing::debug!(
            rank,
            choice_ms = t_choice.as_millis() as u64,
            spawn_ms = (t_spawned - t_choice).as_millis() as u64,
            attach_ms = (t_attached - t_spawned).as_millis() as u64,
            handles_ms = (t_handles - t_attached).as_millis() as u64,
            plant_ms = (t_start.elapsed() - t_handles).as_millis() as u64,
            setup_ms = (t_start.elapsed() - t_attached).as_millis() as u64,
            "gdb attach phases"
        );
        let gdb_arc = Arc::new(gdb);
        let swallow_flag = Arc::new(AtomicBool::new(had_sigstop));
        let sigint_owner = Arc::new(AtomicU8::new(SIGINT_USER));
        let is_gpu_flavor = mpidbg_gdbmi::GdbFlavor::from_program_path(&choice.program)
            != mpidbg_gdbmi::GdbFlavor::GnuGdb;
        {
            let mut guard = self.ranks.lock().await;
            if let Some(mr) = guard.get_mut(&rank) {
                mr.paused_sigstop = false;
                mr.swallow_initial_sigstop = Arc::clone(&swallow_flag);
                mr.sigint_owner = Arc::clone(&sigint_owner);
                mr.bkpt_global_to_gdb.extend(g2l);
                mr.bkpt_gdb_to_global.extend(l2g);
                mr.bkpt_pending.extend(pending_ids);
                mr.is_gpu = is_gpu_flavor;
                mr.last_gdb_use = std::time::Instant::now();
                mr.selected_frame_level = restored_frame;
                mr.selected_frame_lwp = restored_lwp;
                mr.gdb = Some(Arc::clone(&gdb_arc));
            }
            // Release the in-flight counter atomically while still holding `ranks` so the
            // attached slot handoff has zero double-counting or overshoot window (`WI-102`).
            slot_guard.commit();
        }

        let mgr_weak = Arc::downgrade(self);
        let gdb_watch = Arc::clone(&gdb_arc);
        tokio::spawn(async move {
            let mut trace_buf = String::new();
            // GDB's own view: last `*running` vs `*stopped` (dprintf failures stop silently).
            let mut gdb_running = false;
            loop {
                let ev = match ev_rx.recv().await {
                    Ok(ev) => ev,
                    // A burst of GDB notifications (breakpoints created or deleted by a sourced
                    // script) can overrun the channel: skip what was lost and keep watching.
                    Err(tokio::sync::broadcast::error::RecvError::Lagged(n)) => {
                        tracing::warn!(rank, lost = n, "gdb event channel lagged");
                        continue;
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                };
                match &ev {
                    GdbAsyncEvent::Running { .. } => {
                        gdb_running = true;
                        if let Some(mgr_r) = mgr_weak.upgrade() {
                            if let Some(mr) = mgr_r.ranks.lock().await.get_mut(&rank) {
                                mr.selected_frame_level = None;
                                mr.selected_frame_lwp = None;
                            }
                        }
                    }
                    GdbAsyncEvent::Stopped { .. } => gdb_running = false,
                    _ => {}
                }
                let Some(mgr) = mgr_weak.upgrade() else {
                    break;
                };
                match ev {
                    GdbAsyncEvent::LogOutput(text) => {
                        // A GDB error while it claims the rank is running means a tracepoint
                        // argument failed to evaluate (dprintf/command list) and GDB left the rank
                        // stopped *without* a `*stopped` record: record the failure, then resume
                        // so a bad trace expression can never hang the job.
                        if is_informational_gdb_log(&text) {
                            continue;
                        }
                        // Command-list path: a half-printed record + error = that tracepoint's
                        // `output` failed. The rank was already resumed after its silent stop, so
                        // only record the failure (a second resume could skip a real breakpoint).
                        if let Some((bkpt_id, partial)) = take_partial_trace(&mut trace_buf) {
                            mgr.emit_upward(
                                RankSet::singleton(rank),
                                AggregatedPayload::TraceHit {
                                    bkpt_id,
                                    values: format!("{partial}<error: {}>", text.trim()),
                                },
                            );
                            continue;
                        }
                        let trace_ids: Vec<u32> = mgr
                            .active_breaks
                            .lock()
                            .await
                            .values()
                            .filter(|b| matches!(b.kind, BreakKind::Trace { .. }))
                            .map(|b| b.id)
                            .collect();
                        // dprintf path: GDB evaluates all arguments before printing, so the failure
                        // shows only as an error while GDB claims the rank is running; it is in
                        // fact stopped without a `*stopped` record, so resume it.
                        if gdb_running && !trace_ids.is_empty() {
                            let bkpt_id = if trace_ids.len() == 1 {
                                trace_ids[0]
                            } else {
                                0
                            };
                            mgr.emit_upward(
                                RankSet::singleton(rank),
                                AggregatedPayload::TraceHit {
                                    bkpt_id,
                                    values: format!("<error: {}>", text.trim()),
                                },
                            );
                            resume_after_silent_stop(&gdb_watch, rank).await;
                        }
                    }
                    GdbAsyncEvent::ConsoleOutput(text) => {
                        trace_buf.push_str(&text);
                        for (bkpt_id, values) in drain_trace_records(&mut trace_buf) {
                            mgr.emit_upward(
                                RankSet::singleton(rank),
                                AggregatedPayload::TraceHit { bkpt_id, values },
                            );
                        }
                    }
                    GdbAsyncEvent::Stopped { reason, frame, .. } => {
                        tracing::debug!(
                            rank,
                            ?reason,
                            func = ?frame.as_ref().map(|f| f.func.clone()),
                            swallow = swallow_flag.load(Ordering::SeqCst),
                            "gdb stopped"
                        );
                        if is_sigint_stop(&reason, frame.as_ref()) {
                            match sigint_owner.swap(SIGINT_USER, Ordering::SeqCst) {
                                SIGINT_SAMPLER => continue,
                                // A step it has ended cannot be resumed: then report the stop, rather than
                                // run past the line the user is waiting for.
                                SIGINT_LEFTOVER if !gdb_watch.is_stepping() => {
                                    resume_after_silent_stop(&gdb_watch, rank).await;
                                    continue;
                                }
                                _ => {}
                            }
                        }
                        // User-requested interrupts on GDB-attached ranks use `SIGINT`. Any `SIGSTOP`
                        // arriving without a `crash_guard.so` info file is a leftover stop signal queued
                        // during pre-GDB startup/attach hold; resume transparently past it!
                        if matches!(
                            &reason,
                            StopReason::SignalReceived { signal_name, .. } if signal_name == "SIGCONT"
                        ) {
                            // Our own group-stop-ending SIGCONT: never a user-visible stop.
                            for attempt in 0..20u32 {
                                match gdb_watch.exec_continue().await {
                                    Ok(()) => break,
                                    Err(e) => {
                                        tracing::debug!(
                                            rank,
                                            attempt,
                                            "SIGCONT resume failed: {e}"
                                        );
                                        tokio::time::sleep(Duration::from_millis(25)).await;
                                    }
                                }
                            }
                            continue;
                        }
                        if matches!(
                            &reason,
                            StopReason::SignalReceived { signal_name, .. } if signal_name == "SIGSTOP"
                        ) {
                            let crash_file = PathBuf::from(format!("/tmp/mpidbg-crash-{pid}.info"));
                            let heaperr_file =
                                PathBuf::from(format!("/tmp/mpidbg-heaperr-{pid}.info"));
                            if !is_own_regular_file(&crash_file)
                                && !is_own_regular_file(&heaperr_file)
                                && swallow_flag.load(Ordering::SeqCst)
                            {
                                // GDB 16 may still be finishing its stop bookkeeping right after
                                // emitting `*stopped`; retry briefly instead of dropping the resume.
                                for attempt in 0..20u32 {
                                    match gdb_watch.exec_continue().await {
                                        Ok(()) => break,
                                        Err(e) => {
                                            tracing::debug!(
                                                rank,
                                                attempt,
                                                "swallow continue failed: {e}"
                                            );
                                            tokio::time::sleep(Duration::from_millis(25)).await;
                                        }
                                    }
                                }
                                continue;
                            }
                        }
                        swallow_flag.store(false, Ordering::SeqCst);

                        // A `silent` breakpoint (tracepoint command list) yields a bare `*stopped`
                        // with neither reason nor frame; GDB resumes it itself. Never report it.
                        // (GDB maps a missing `reason` to `Interrupted`; real interrupts arrive as
                        // `signal-received` SIGINT and always carry a frame.)
                        if matches!(reason, StopReason::Interrupted) && frame.is_none() {
                            resume_after_silent_stop(&gdb_watch, rank).await;
                            continue;
                        }
                        // Tracepoint hits resume inside GDB (`silent` + `continue` command list):
                        // never report them as stops.
                        if let StopReason::BreakpointHit { bkpt_id: lid } = &reason {
                            let gid = mgr
                                .ranks
                                .lock()
                                .await
                                .get(&rank)
                                .and_then(|m| m.bkpt_gdb_to_global.get(lid).copied());
                            if let Some(gid) = gid {
                                let is_trace = matches!(
                                    mgr.active_breaks.lock().await.get(&gid).map(|b| &b.kind),
                                    Some(BreakKind::Trace { .. })
                                );
                                if is_trace {
                                    resume_after_silent_stop(&gdb_watch, rank).await;
                                    continue;
                                }
                            }
                        }
                        let mut override_top_frame: Option<StackFrameWire> = None;
                        let mapped_reason = match reason {
                            StopReason::BreakpointHit { bkpt_id: lid } => {
                                let gid = mgr
                                    .ranks
                                    .lock()
                                    .await
                                    .get(&rank)
                                    .and_then(|m| m.bkpt_gdb_to_global.get(&lid).copied())
                                    .unwrap_or(lid);
                                StopReason::BreakpointHit { bkpt_id: gid }
                            }
                            StopReason::WatchpointTrigger {
                                bkpt_id: lid,
                                expr,
                                old,
                                new,
                                scope_exit,
                            } => {
                                let gid = mgr
                                    .ranks
                                    .lock()
                                    .await
                                    .get(&rank)
                                    .and_then(|m| m.bkpt_gdb_to_global.get(&lid).copied())
                                    .unwrap_or(lid);
                                StopReason::WatchpointTrigger {
                                    bkpt_id: gid,
                                    expr,
                                    old,
                                    new,
                                    scope_exit,
                                }
                            }
                            StopReason::ExitedNormally => {
                                let already_pushed = {
                                    let mut guard = mgr.ranks.lock().await;
                                    if let Some(mr) = guard.get_mut(&rank) {
                                        mr.exited = true;
                                        let was = mr.heap_exit_pushed;
                                        mr.heap_exit_pushed = true;
                                        was
                                    } else {
                                        false
                                    }
                                };
                                mgr.emit_sanitizer_reports(rank, pid);
                                if !already_pushed {
                                    mgr.emit_exit_heap_sample(rank, pid);
                                }
                                StopReason::ExitedNormally
                            }
                            StopReason::Exited { code } => {
                                mgr.emit_sanitizer_reports(rank, pid);
                                let already_pushed = {
                                    let mut guard = mgr.ranks.lock().await;
                                    if let Some(mr) = guard.get_mut(&rank) {
                                        mr.exited = true;
                                        let was = mr.heap_exit_pushed;
                                        mr.heap_exit_pushed = true;
                                        was
                                    } else {
                                        false
                                    }
                                };
                                if !already_pushed {
                                    mgr.emit_exit_heap_sample(rank, pid);
                                }
                                // where the exit was called from: a rank under gdb reports no frame of its own
                                // (`WI-042`, `WI-073`)
                                override_top_frame = take_exit_info(pid).1;
                                StopReason::Exited { code }
                            }
                            StopReason::SignalReceived {
                                signal_name,
                                meaning,
                            } => {
                                let heaperr_file =
                                    PathBuf::from(format!("/tmp/mpidbg-heaperr-{pid}.info"));
                                let crash_file =
                                    PathBuf::from(format!("/tmp/mpidbg-crash-{pid}.info"));
                                if signal_name == "SIGSTOP" && is_own_regular_file(&heaperr_file) {
                                    if let Some((hr, htop)) =
                                        read_heap_error_file(pid, &mgr.symbol_cache)
                                    {
                                        if let Some(mr) = mgr.ranks.lock().await.get_mut(&rank) {
                                            mr.crash_trapped = true;
                                        }
                                        override_top_frame = htop;
                                        hr
                                    } else {
                                        StopReason::Interrupted
                                    }
                                } else if signal_name == "SIGSTOP"
                                    && is_own_regular_file(&crash_file)
                                {
                                    let info = read_own_marker(&crash_file).unwrap_or_default();
                                    let _ = fs::remove_file(&crash_file);
                                    if let Some(mr) = mgr.ranks.lock().await.get_mut(&rank) {
                                        mr.crash_trapped = true;
                                    }
                                    let mut parts = info.lines();
                                    let cg_sig =
                                        parts.next().unwrap_or("SIGABRT").trim().to_string();
                                    let cg_msg = parts
                                        .next()
                                        .unwrap_or("Fatal event intercepted by crash_guard")
                                        .trim()
                                        .to_string();
                                    if let Ok(frames) =
                                        gdb_watch.stack_list_frames(Some(0), Some(15)).await
                                    {
                                        let (offset, trimmed) = strip_crash_guard_frames(frames);
                                        if offset > 0 {
                                            let _ = gdb_watch
                                                .raw_cmd(&format!("-stack-select-frame {offset}"))
                                                .await;
                                        }
                                        override_top_frame = trimmed.into_iter().next();
                                    }
                                    let prefix = mgr
                                        .session_id
                                        .get()
                                        .map(|s| crate::rank_shim::heap_prefix(s));
                                    prefix
                                        .as_deref()
                                        .and_then(|p| {
                                            maybe_upgrade_sigsegv_to_heap_error(
                                                p,
                                                pid,
                                                &cg_sig,
                                                &cg_msg,
                                                override_top_frame.as_ref(),
                                                &mgr.symbol_cache,
                                            )
                                        })
                                        .unwrap_or(StopReason::SignalReceived {
                                            signal_name: cg_sig,
                                            meaning: cg_msg,
                                        })
                                } else if signal_name == "SIGINT" || signal_name == "SIGSTOP" {
                                    StopReason::Interrupted
                                } else {
                                    StopReason::SignalReceived {
                                        signal_name,
                                        meaning,
                                    }
                                }
                            }
                            other => other,
                        };

                        let normalized_frame = override_top_frame.or(frame).map(|mut f| {
                            f.func = mpidbg_unwind::demangle_symbol(&f.func);
                            // cuda-gdb names device frames `kernel<<<(4,1,1),(64,1,1)>>>`.
                            if let Some(i) = f.func.find("<<<") {
                                f.func.truncate(i);
                            }
                            f
                        });
                        // Device focus (`WI-015`) goes up just before the stop it belongs to.
                        if gdb_watch.flavor() != mpidbg_gdbmi::GdbFlavor::GnuGdb
                            && !matches!(
                                mapped_reason,
                                StopReason::ExitedNormally | StopReason::Exited { .. }
                            )
                        {
                            if let Some(f) = gdb_watch.gpu_focus().await {
                                mgr.emit_upward(
                                    RankSet::singleton(rank),
                                    AggregatedPayload::GpuFocus(f),
                                );
                            }
                        }

                        mgr.emit_upward(
                            RankSet::singleton(rank),
                            AggregatedPayload::Stopped {
                                reason: mapped_reason,
                                top_frame: normalized_frame,
                            },
                        );
                    }
                    GdbAsyncEvent::TargetOutput(line) => {
                        mgr.emit_upward(
                            RankSet::singleton(rank),
                            AggregatedPayload::TargetOutput {
                                is_stderr: false,
                                line,
                            },
                        );
                    }
                    GdbAsyncEvent::Exited => break,
                    _ => {}
                }
            }
        });

        Ok(gdb_arc)
    }

    async fn cleanup_and_shutdown(&self, detach_cleanly: bool) {
        let entries: Vec<(u32, bool, Option<Arc<GdbSession>>, bool)> = {
            let mut guard = self.ranks.lock().await;
            guard
                .values_mut()
                .map(|mr| {
                    let g = mr.gdb.take();
                    let p = mr.paused_sigstop;
                    mr.paused_sigstop = false;
                    mr.exited = true;
                    (mr.pid, p, g, mr.rr_port.is_some())
                })
                .collect()
        };

        for (pid, was_paused_sigstop, maybe_gdb, is_rr) in entries {
            if is_rr {
                // `rr replay -s` exits (and reaps its replayed tracee) when the debugger goes away;
                // a bare SIGKILL would orphan the tracee, which keeps hardware perf counters busy and
                // hangs later replays. Escalate politely.
                if let Some(g) = maybe_gdb {
                    let _ = g.shutdown().await;
                }
                for sig in [None, Some(libc::SIGTERM), Some(libc::SIGKILL)] {
                    if let Some(s) = sig {
                        unsafe {
                            let _ = libc::kill(pid as libc::pid_t, s);
                        }
                    }
                    for _ in 0..20 {
                        if unsafe { libc::kill(pid as libc::pid_t, 0) } != 0 {
                            break;
                        }
                        tokio::time::sleep(Duration::from_millis(100)).await;
                    }
                    if unsafe { libc::kill(pid as libc::pid_t, 0) } != 0 {
                        break;
                    }
                }
                continue;
            }
            if detach_cleanly {
                let mut detach_failed = false;
                if let Some(g) = maybe_gdb {
                    detach_failed = g.detach().await.is_err();
                    let _ = g.shutdown().await;
                }
                // A failed (timed-out) detach force-kills GDB, and the kernel may then leave the rank
                // group-stopped by the SIGSTOP GDB had pending. This path exists to release the job
                // (and the attach watchdog is disarmed right after), so resume it unconditionally
                // (PR 17 review). A signal the rank was stopped by under GDB (SIGINT from `interrupt`,
                // SIGTRAP at a breakpoint) is delivered by the kernel when GDB dies and cannot be
                // withdrawn from here.
                if was_paused_sigstop || detach_failed {
                    unsafe {
                        let _ = libc::kill(pid as libc::pid_t, libc::SIGCONT);
                    }
                }
            } else {
                unsafe {
                    let _ = libc::kill(pid as libc::pid_t, libc::SIGKILL);
                }
                if let Some(g) = maybe_gdb {
                    let _ = g.shutdown().await;
                }
            }
        }

        let files: Vec<PathBuf> = self.session_cleanup_files.lock().await.drain(..).collect();
        for f in files {
            if f.is_dir() {
                let _ = fs::remove_dir_all(f);
            } else {
                let _ = fs::remove_file(f);
            }
        }
        // Heap-tracker counter files of this session (`/dev/shm/mpidbg-heap-<sid>-<pid>`).
        // ...and `PMPI` message-queue tracker tables (`/dev/shm/mpidbg-msgq-<sid>-<pid>`).
        if let Some(sid) = self.session_id.get() {
            for prefix in [
                crate::rank_shim::heap_prefix(sid),
                crate::msgq::tracker_prefix(sid),
            ] {
                if let Some(name_prefix) = std::path::Path::new(&prefix)
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                {
                    if let Ok(rd) = fs::read_dir("/dev/shm") {
                        for e in rd.flatten() {
                            if e.file_name().to_string_lossy().starts_with(&name_prefix) {
                                let _ = fs::remove_file(e.path());
                            }
                        }
                    }
                }
            }
        }
        if let Some(mut wd) = self.attach_watchdog.lock().await.take() {
            wd.disarm();
        }
    }
}

pub struct ArcNodeRankManager(pub Arc<NodeRankManager>);

impl LocalCommandHandler for ArcNodeRankManager {
    fn execute(
        &self,
        target_ranks: RankSet,
        cmd: DownstreamCmd,
    ) -> Pin<Box<dyn Future<Output = Vec<(RankSet, AggregatedPayload)>> + Send>> {
        let mgr = Arc::clone(&self.0);
        Box::pin(async move { execute_on_node(mgr, target_ranks, cmd).await })
    }
}

async fn execute_on_node(
    mgr: Arc<NodeRankManager>,
    target_ranks: RankSet,
    cmd: DownstreamCmd,
) -> Vec<(RankSet, AggregatedPayload)> {
    let ranks_vec: Vec<u32> = target_ranks.iter().collect();
    tracing::debug!(ranks = ?ranks_vec, cmd = %format!("{cmd:?}").chars().take(160).collect::<String>(), "execute_on_node");
    match cmd {
        DownstreamCmd::Ping { seq } => {
            vec![(target_ranks, AggregatedPayload::Pong { seq })]
        }
        DownstreamCmd::AttachRanks { rank_pids } => {
            for (rank, pid) in rank_pids {
                unsafe {
                    let _ = libc::kill(pid as libc::pid_t, libc::SIGSTOP);
                }
                wait_until_stopped_state(pid, Duration::from_millis(250));
                let exe = fs::read_link(format!("/proc/{pid}/exe")).unwrap_or_default();
                let _ = mgr
                    .register_stopped_rank(rank, pid, exe, StopReason::Interrupted)
                    .await;
            }
            vec![(target_ranks, AggregatedPayload::Ack)]
        }
        DownstreamCmd::InsertBreak(spec) => {
            mgr.active_breaks.lock().await.insert(spec.id, spec.clone());
            mgr.prefetch_gdbs(&ranks_vec).await;
            let par = attach_parallelism();
            let sem = Arc::new(tokio::sync::Semaphore::new(par));
            let mut set = tokio::task::JoinSet::new();
            for r in ranks_vec {
                let (mgr, spec, sem) = (Arc::clone(&mgr), spec.clone(), Arc::clone(&sem));
                set.spawn(async move {
                    let _permit = sem.acquire().await;
                    plant_on_rank(mgr, r, spec).await
                });
            }
            let mut out = Vec::new();
            while let Some(res) = set.join_next().await {
                if let Ok(item) = res {
                    out.push(item);
                }
            }
            out
        }
        DownstreamCmd::DeleteBreak { id } => {
            mgr.active_breaks.lock().await.remove(&id);
            for r in ranks_vec {
                let pair = {
                    let mut guard = mgr.ranks.lock().await;
                    if let Some(mr) = guard.get_mut(&r) {
                        mr.bkpt_pending.remove(&id);
                        if let Some(lid) = mr.bkpt_global_to_gdb.remove(&id) {
                            mr.bkpt_gdb_to_global.remove(&lid);
                            mr.gdb.clone().map(|g| (g, lid))
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                };
                if let Some((g, lid)) = pair {
                    let _ = g.break_delete(lid).await;
                }
            }
            vec![(target_ranks, AggregatedPayload::Ack)]
        }
        DownstreamCmd::Continue => {
            let has_global_breaks = !mgr.active_breaks.lock().await.is_empty();
            if has_global_breaks {
                mgr.prefetch_gdbs(&ranks_vec).await;
            }
            let mut out = Vec::new();
            for r in ranks_vec {
                // GPU binaries get their vendor debugger before running, so device exceptions
                // (illegal address, ...) are caught where they happen (`WI-015`).
                let gpu_eager = !has_global_breaks
                    && std::env::var_os("MPIDBG_GPU_LAZY").is_none()
                    && mgr.rank_needs_gpu_debugger(r).await;
                let is_replay = mgr
                    .ranks
                    .lock()
                    .await
                    .get(&r)
                    .is_some_and(|m| m.rr_port.is_some());
                if has_global_breaks || gpu_eager || is_replay {
                    let _ = mgr.ensure_gdb_for_rank(r).await;
                }
                let (maybe_gdb, pid, paused) = {
                    let mut guard = mgr.ranks.lock().await;
                    if let Some(mr) = guard.get_mut(&r) {
                        mr.selected_frame_level = None;
                        mr.selected_frame_lwp = None;
                        let p = mr.paused_sigstop;
                        if mr.gdb.is_none() {
                            mr.paused_sigstop = false;
                        }
                        (mr.gdb.clone(), mr.pid, p)
                    } else {
                        continue;
                    }
                };
                if let Some(g) = maybe_gdb {
                    match g.exec_continue().await {
                        Ok(()) => out.push((RankSet::singleton(r), AggregatedPayload::Running)),
                        Err(e) => out.push((
                            RankSet::singleton(r),
                            AggregatedPayload::Error {
                                message: e.to_string(),
                            },
                        )),
                    }
                } else {
                    let rc = if paused {
                        unsafe { libc::kill(pid as libc::pid_t, libc::SIGCONT) }
                    } else {
                        0
                    };
                    tracing::debug!(
                        rank = r,
                        pid,
                        paused,
                        sigcont_rc = rc,
                        state = ?read_proc_state_char(pid),
                        "continue (no gdb)"
                    );
                    out.push((RankSet::singleton(r), AggregatedPayload::Running));
                }
            }
            out
        }
        DownstreamCmd::Interrupt => {
            let mut out = Vec::new();
            for r in ranks_vec {
                let (maybe_gdb, pid) = {
                    let mut guard = mgr.ranks.lock().await;
                    let Some(mr) = guard.get_mut(&r) else {
                        continue;
                    };
                    if mr.gdb.is_none() {
                        mr.paused_sigstop = true;
                    }
                    (
                        mr.gdb.clone(),
                        if mr.rr_port.is_some() { 0 } else { mr.pid },
                    )
                };
                if let Some(g) = maybe_gdb {
                    // Not in the middle of a stack sample, whose own stop is never reported.
                    let lock = Arc::clone(mgr.attach_locks.lock().await.entry(r).or_default());
                    let _sampling = lock.lock().await;
                    if let Some(mr) = mgr.ranks.lock().await.get(&r) {
                        mr.sigint_owner.store(SIGINT_USER, Ordering::SeqCst);
                    }
                    let _ = g.interrupt((pid != 0).then_some(pid));
                    out.push((RankSet::singleton(r), AggregatedPayload::Ack));
                } else {
                    unsafe {
                        let _ = libc::kill(pid as libc::pid_t, libc::SIGSTOP);
                    }
                    wait_until_stopped_state(pid, Duration::from_millis(200));
                    let cache = mgr.symbol_cache.clone();
                    let top_frame = tokio::task::spawn_blocking(move || {
                        sample_local_stack(pid, 2, true, &cache).into_iter().next()
                    })
                    .await
                    .ok()
                    .flatten();
                    mgr.emit_upward(
                        RankSet::singleton(r),
                        AggregatedPayload::Stopped {
                            reason: StopReason::Interrupted,
                            top_frame,
                        },
                    );
                    out.push((RankSet::singleton(r), AggregatedPayload::Ack));
                }
            }
            out
        }
        DownstreamCmd::ReadArray { addr_expr, bytes } => {
            let mut out = Vec::new();
            for r in ranks_vec {
                let res: std::result::Result<Vec<u8>, String> = async {
                    let g = mgr
                        .ensure_gdb_for_rank(r)
                        .await
                        .map_err(|e| format!("{e:#}"))?;
                    let mut res = eval_array_address(&g, &addr_expr).await;
                    if res.is_err() && addr_expr.contains("::") {
                        // Fortran module variable (`mod::var`) while the selected frame is in C code (libc,
                        // the MPI library): GDB >= 12 then parses `::` as a C++ scope and finds no `mod`.
                        if g.raw_cmd("-gdb-set language fortran").await.is_ok() {
                            res = eval_array_address(&g, &addr_expr).await;
                            let _ = g.raw_cmd("-gdb-set language auto").await;
                        }
                    }
                    let addr = res?;
                    let data = g
                        .read_memory_bytes(addr, bytes as usize)
                        .await
                        .map_err(|e| e.to_string())?;
                    if data.len() != bytes as usize {
                        return Err(format!(
                            "read {} of {bytes} bytes at 0x{addr:x}",
                            data.len()
                        ));
                    }
                    Ok(data)
                }
                .await;
                out.push((
                    RankSet::singleton(r),
                    match res {
                        Ok(d) => AggregatedPayload::MemBytes(d),
                        Err(message) => AggregatedPayload::Error { message },
                    },
                ));
            }
            out
        }
        DownstreamCmd::Reverse(kind) => {
            let mut out = Vec::new();
            for r in ranks_vec {
                let is_replay = mgr
                    .ranks
                    .lock()
                    .await
                    .get(&r)
                    .is_some_and(|m| m.rr_port.is_some());
                if !is_replay {
                    out.push((
                        RankSet::singleton(r),
                        AggregatedPayload::Error {
                            message: "reverse execution needs a recorded session (`mpidbg replay <trace-dir>`)".into(),
                        },
                    ));
                    continue;
                }
                match mgr.ensure_gdb_for_rank(r).await {
                    Ok(g) => match g.exec_reverse(kind).await {
                        Ok(()) => {
                            if let Some(mr) = mgr.ranks.lock().await.get_mut(&r) {
                                mr.selected_frame_level = None;
                                mr.selected_frame_lwp = None;
                            }
                            out.push((RankSet::singleton(r), AggregatedPayload::Running));
                        }
                        Err(e) => out.push((
                            RankSet::singleton(r),
                            AggregatedPayload::Error {
                                message: e.to_string(),
                            },
                        )),
                    },
                    Err(e) => out.push((
                        RankSet::singleton(r),
                        AggregatedPayload::Error {
                            message: format!("{e:#}"),
                        },
                    )),
                }
            }
            out
        }
        DownstreamCmd::Next | DownstreamCmd::Step | DownstreamCmd::Finish => {
            let mut out = Vec::new();
            for r in ranks_vec {
                match mgr.ensure_gdb_for_rank(r).await {
                    Ok(g) => {
                        let res = match cmd {
                            DownstreamCmd::Next => g.exec_next().await,
                            DownstreamCmd::Step => g.exec_step().await,
                            DownstreamCmd::Finish => g.exec_finish().await,
                            _ => unreachable!(),
                        };
                        match res {
                            Ok(()) => {
                                if let Some(mr) = mgr.ranks.lock().await.get_mut(&r) {
                                    mr.selected_frame_level = None;
                                    mr.selected_frame_lwp = None;
                                }
                                out.push((RankSet::singleton(r), AggregatedPayload::Running));
                            }
                            Err(e) => out.push((
                                RankSet::singleton(r),
                                AggregatedPayload::Error {
                                    message: e.to_string(),
                                },
                            )),
                        }
                    }
                    Err(e) => out.push((
                        RankSet::singleton(r),
                        AggregatedPayload::Error {
                            message: format!("{e:#}"),
                        },
                    )),
                }
            }
            out
        }
        DownstreamCmd::FetchStacks { max_depth, threads } => {
            let mut gdb_targets = Vec::new();
            let mut fast_targets = Vec::new();
            let mut gdb_fallback_ranks = Vec::new();
            let mut attached_running = Vec::new();
            // Every rank gets an answer: the coordinator waits for one, and shows the reason.
            let mut no_stack: Vec<(u32, String)> = Vec::new();
            let mut sampled_running: Vec<(u32, u32, ThreadFrames)> = Vec::new();
            let use_fast = fast_unwinder_available();
            {
                let guard = mgr.ranks.lock().await;
                for &r in &ranks_vec {
                    if let Some(mr) = guard.get(&r) {
                        if let Some(g) = &mr.gdb {
                            let running = !mr.exited
                                && !matches!(read_proc_state_char(mr.pid), Some('t' | 'T') | None);
                            if running {
                                attached_running.push((r, Arc::clone(g), mr.pid));
                            } else {
                                gdb_targets.push((r, Arc::clone(g), mr.pid));
                            }
                        } else if !mr.exited {
                            if use_fast {
                                fast_targets.push((r, mr.pid, mr.paused_sigstop));
                            } else {
                                gdb_fallback_ranks.push((r, mr.pid));
                            }
                        }
                    }
                }
            }

            if !gdb_fallback_ranks.is_empty() {
                // Non-x86_64 (e.g. aarch64) fallback (`WI-090`): never silently return empty
                // stacks from the x86_64-only fast unwinder; attach GDB lazily (bounded by
                // `MPIDBG_GDB_ATTACH_PAR` / `MPIDBG_MAX_GDB_PER_NODE`) and collect real stacks.
                log_fast_unwinder_fallback_once();
                // A running rank is sampled by a GDB that lets go of it again (`BUG-029`); a stopped one
                // keeps its GDB for the commands that follow. Each sample is its own task: dropping
                // it half-way would leave the rank under a GDB nobody owns.
                let mut samples = Vec::new();
                for (r, pid) in gdb_fallback_ranks {
                    let m = Arc::clone(&mgr);
                    samples.push((
                        r,
                        pid,
                        tokio::spawn(
                            async move { m.sample_running_rank(r, max_depth, threads).await },
                        ),
                    ));
                }
                for (r, pid, task) in samples {
                    match task.await {
                        Ok(Ok(Some(per_thread))) => sampled_running.push((r, pid, per_thread)),
                        Ok(Ok(None)) => match mgr.ensure_gdb_for_rank(r).await {
                            Ok(g) => gdb_targets.push((r, g, pid)),
                            Err(e) => {
                                tracing::warn!(rank = r, error = %e, "GDB fallback stack attach failed");
                                no_stack.push((r, format!("{e:#}")));
                            }
                        },
                        Ok(Err(e)) => {
                            tracing::warn!(rank = r, error = %e, "sampling a running rank with GDB failed");
                            no_stack.push((r, format!("{e:#}")));
                        }
                        Err(e) => {
                            tracing::warn!(rank = r, error = %e, "stack sampling task failed");
                            no_stack.push((r, e.to_string()));
                        }
                    }
                }
            }

            // All at once, each in its own task (see above).
            let samples: Vec<_> = attached_running
                .into_iter()
                .map(|(r, g, pid)| {
                    let m = Arc::clone(&mgr);
                    let task = tokio::spawn(async move {
                        m.sample_attached_rank(r, g, max_depth, threads).await
                    });
                    (r, pid, task)
                })
                .collect();
            for (r, pid, task) in samples {
                match task.await {
                    Ok(Ok(Some(per_thread))) => sampled_running.push((r, pid, per_thread)),
                    Ok(Ok(None)) => no_stack.push((r, LEFT_ALONE.to_string())),
                    Ok(Err(e)) => {
                        tracing::warn!(rank = r, error = %e, "sampling a running rank failed");
                        no_stack.push((r, format!("{e:#}")));
                    }
                    Err(e) => {
                        tracing::warn!(rank = r, error = %e, "stack sampling task failed");
                        no_stack.push((r, e.to_string()));
                    }
                }
            }

            let mut out: Vec<(RankSet, AggregatedPayload)> = no_stack
                .into_iter()
                .map(|(r, message)| (RankSet::singleton(r), AggregatedPayload::Error { message }))
                .collect();
            for (r, pid, per_thread) in sampled_running {
                out.push((
                    RankSet::singleton(r),
                    thread_stacks_payload(pid, per_thread, threads),
                ));
            }
            if !fast_targets.is_empty() {
                let cache = mgr.symbol_cache.clone();
                let depth = max_depth as usize;
                if let Ok(sampled) = tokio::task::spawn_blocking(move || {
                    fast_targets
                        .into_iter()
                        .map(|(r, pid, keep_stopped)| {
                            let tids: Vec<u32> = if threads == ThreadScope::Main {
                                vec![pid]
                            } else {
                                list_task_ids(pid)
                            };
                            let per_thread: Vec<(u32, String, Vec<StackFrameWire>)> = tids
                                .into_iter()
                                .map(|tid| {
                                    let comm =
                                        fs::read_to_string(format!("/proc/{pid}/task/{tid}/comm"))
                                            .unwrap_or_default();
                                    (
                                        tid,
                                        comm.trim().to_string(),
                                        sample_local_stack(tid, depth, keep_stopped, &cache),
                                    )
                                })
                                .collect();
                            (r, pid, per_thread)
                        })
                        .collect::<Vec<_>>()
                })
                .await
                {
                    for (r, pid, per_thread) in sampled {
                        out.push((
                            RankSet::singleton(r),
                            thread_stacks_payload(pid, per_thread, threads),
                        ));
                    }
                }
            }

            for (r, g, pid) in gdb_targets {
                match gdb_thread_stacks(&g, pid, max_depth, threads, &mgr.symbol_cache).await {
                    Ok(per_thread) => out.push((
                        RankSet::singleton(r),
                        thread_stacks_payload(pid, per_thread, threads),
                    )),
                    Err(e) => out.push((
                        RankSet::singleton(r),
                        AggregatedPayload::Error {
                            message: format!("{e:#}"),
                        },
                    )),
                }
            }
            out
        }
        DownstreamCmd::SelectFrame { selector } => {
            let mut out = Vec::new();
            for r in ranks_vec {
                let pid = mgr.ranks.lock().await.get(&r).map(|m| m.pid).unwrap_or(0);
                match mgr.ensure_gdb_for_rank(r).await {
                    Ok(g) => match select_rank_frame(&g, pid, &selector).await {
                        Ok(mut frame) => {
                            let lwp = match g.current_thread_id().await {
                                Some(cur) => g.thread_list().await.ok().and_then(|ts| {
                                    ts.into_iter()
                                        .find(|(id, _, _)| *id == cur)
                                        .and_then(|t| t.1)
                                }),
                                None => None,
                            };
                            if let Some(mr) = mgr.ranks.lock().await.get_mut(&r) {
                                mr.selected_frame_level = Some(frame.level);
                                mr.selected_frame_lwp = lwp;
                            }
                            if frame.file.is_some() {
                                // Clear ASLR address when source location is known so identical
                                // frames across ranks collapse in-tree.
                                frame.addr = 0;
                            }
                            out.push((
                                RankSet::singleton(r),
                                AggregatedPayload::FrameSelected { frame },
                            ));
                        }
                        Err(message) => {
                            out.push((RankSet::singleton(r), AggregatedPayload::Error { message }))
                        }
                    },
                    Err(e) => out.push((
                        RankSet::singleton(r),
                        AggregatedPayload::Error {
                            message: format!("{e:#}"),
                        },
                    )),
                }
            }
            out
        }
        DownstreamCmd::ListLocals => {
            let mut out = Vec::new();
            for r in ranks_vec {
                let pid = mgr.ranks.lock().await.get(&r).map(|m| m.pid).unwrap_or(0);
                match mgr.ensure_gdb_for_rank(r).await {
                    Ok(g) => {
                        auto_select_user_frame_if_at_system_leaf(&g, pid).await;
                        match g.stack_list_variables().await {
                            Ok(vars) => {
                                let wire_vars = vars
                                    .into_iter()
                                    .map(|v| LocalVarWire {
                                        name: v.name,
                                        var_type: v.var_type,
                                        value: v.value,
                                        is_arg: v.is_arg,
                                    })
                                    .collect();
                                out.push((
                                    RankSet::singleton(r),
                                    AggregatedPayload::LocalsList { vars: wire_vars },
                                ));
                            }
                            Err(e) => out.push((
                                RankSet::singleton(r),
                                AggregatedPayload::Error {
                                    message: e.to_string(),
                                },
                            )),
                        }
                    }
                    Err(e) => out.push((
                        RankSet::singleton(r),
                        AggregatedPayload::Error {
                            message: format!("{e:#}"),
                        },
                    )),
                }
            }
            out
        }
        DownstreamCmd::EvaluateExpr { expr } => {
            let mut out = Vec::new();
            for r in ranks_vec {
                let pid = mgr.ranks.lock().await.get(&r).map(|m| m.pid).unwrap_or(0);
                match mgr.ensure_gdb_for_rank(r).await {
                    Ok(g) => {
                        let mut eval_res = g.evaluate_expression_compat(&expr).await;
                        if eval_res.is_err()
                            && auto_select_user_frame_if_at_system_leaf(&g, pid).await
                        {
                            eval_res = g.evaluate_expression_compat(&expr).await;
                        }
                        match eval_res {
                            Ok(value) => out.push((
                                RankSet::singleton(r),
                                AggregatedPayload::EvalResult {
                                    expr: expr.clone(),
                                    value,
                                },
                            )),
                            Err(e) => out.push((
                                RankSet::singleton(r),
                                AggregatedPayload::Error {
                                    message: e.to_string(),
                                },
                            )),
                        }
                    }
                    Err(e) => out.push((
                        RankSet::singleton(r),
                        AggregatedPayload::Error {
                            message: format!("{e:#}"),
                        },
                    )),
                }
            }
            out
        }
        DownstreamCmd::EvaluateStats {
            expr,
            world_size,
            bins,
        } => {
            // Each rank contributes a leaf summary; this node's aggregator and every tree level
            // above combine them (parallel Welford), so the coordinator gets one summary.
            let mut out = Vec::new();
            for r in ranks_vec {
                let pid = mgr.ranks.lock().await.get(&r).map(|m| m.pid).unwrap_or(0);
                let leaf = match mgr.ensure_gdb_for_rank(r).await {
                    Ok(g) => {
                        let mut eval_res = g.evaluate_expression_compat(&expr).await;
                        if eval_res.is_err()
                            && auto_select_user_frame_if_at_system_leaf(&g, pid).await
                        {
                            eval_res = g.evaluate_expression_compat(&expr).await;
                        }
                        match eval_res {
                            Ok(value) => {
                                mpidbg_core::leaf_from_value(&expr, r, &value, world_size, bins)
                            }
                            Err(e) => mpidbg_core::leaf_from_error(
                                &expr,
                                r,
                                &e.to_string(),
                                world_size,
                                bins,
                            ),
                        }
                    }
                    Err(e) => {
                        mpidbg_core::leaf_from_error(&expr, r, &format!("{e:#}"), world_size, bins)
                    }
                };
                out.push((RankSet::singleton(r), AggregatedPayload::VarStats(leaf)));
            }
            out
        }
        DownstreamCmd::OnThread { sel, cmd: inner } => {
            on_threads(&mgr, ranks_vec, sel, *inner).await
        }
        DownstreamCmd::SetMemThreshold { threshold } => {
            *mgr.mem_threshold.lock().await = threshold;
            mgr.mem_threshold_fired
                .store(false, std::sync::atomic::Ordering::Relaxed);
            vec![(target_ranks, AggregatedPayload::Ack)]
        }
        DownstreamCmd::InspectPointer { expr } => {
            let sid = mgr.session_id.get().cloned();
            let prefix = sid.as_deref().map(crate::rank_shim::heap_prefix);
            let par = {
                let p = attach_parallelism().max(1);
                if mgr.max_gdb_per_node > 0 {
                    p.min(mgr.max_gdb_per_node).max(1)
                } else {
                    p
                }
            };
            let sem = Arc::new(tokio::sync::Semaphore::new(par));
            let mut set = tokio::task::JoinSet::new();
            for r in ranks_vec {
                let mgr = Arc::clone(&mgr);
                let sem = Arc::clone(&sem);
                let pref = prefix.clone();
                let expr_c = expr.clone();
                set.spawn(async move {
                    let _permit = sem.acquire().await.ok()?;
                    let single = RankSet::singleton(r);
                    let pid = mgr.ranks.lock().await.get(&r).map(|m| m.pid).unwrap_or(0);
                    let g = match mgr.ensure_gdb_for_rank(r).await {
                        Ok(g) => g,
                        Err(e) => {
                            return Some((
                                single,
                                AggregatedPayload::Error {
                                    message: format!("{e:#}"),
                                },
                            ));
                        }
                    };
                    // Select the innermost user frame when stopped inside MPI / libc so local
                    // variables in user code resolve instead of failing with "No symbol" (`BUG-027`).
                    auto_select_user_frame_if_at_system_leaf(&g, pid).await;
                    // Evaluate pointer address numerically via GDB.
                    let cast_expr = format!("(unsigned long long)({expr_c})");
                    let raw_val = match g.evaluate_expression(&cast_expr).await {
                        Ok(v) => Ok(v),
                        Err(_) => g.evaluate_expression(&expr_c).await,
                    };
                    let addr = match raw_val {
                        Ok(v) => match parse_gdb_pointer_addr(&v) {
                            Some(a) => a,
                            None => {
                                return Some((
                                    single,
                                    AggregatedPayload::Error {
                                        message: format!("cannot parse pointer address from `{v}`"),
                                    },
                                ));
                            }
                        },
                        Err(e) => {
                            return Some((
                                single,
                                AggregatedPayload::Error {
                                    message: format!("{e:#}"),
                                },
                            ));
                        }
                    };
                    let cache = mgr.symbol_cache.clone();
                    let expr_for_fallback = expr_c.clone();
                    let info = tokio::task::spawn_blocking(move || {
                        classify_pointer_for_pid(pref.as_deref(), pid, &expr_c, addr, &cache)
                    })
                    .await
                    .unwrap_or_else(|_| mpidbg_protocol::PointerInfoWire {
                        expr: expr_for_fallback,
                        addr,
                        kind: "unmapped".into(),
                        dangling: true,
                        block_addr: None,
                        block_size: None,
                        offset: None,
                        detail: "classification failed".into(),
                        alloc_stack: Vec::new(),
                        free_stack: Vec::new(),
                    });
                    Some((single, AggregatedPayload::PointerInfo(info)))
                });
            }
            let mut out = Vec::new();
            while let Some(res) = set.join_next().await {
                if let Ok(Some(item)) = res {
                    out.push(item);
                }
            }
            out
        }
        DownstreamCmd::EnableHeapTracking { check_spec } => {
            let sid = mgr
                .session_id
                .get_or_init(|| format!("attach-{}", std::process::id()))
                .clone();
            let prefix = crate::rank_shim::heap_prefix(&sid);
            let self_exe = std::env::current_exe().unwrap_or_default();
            let Some(ht_so) =
                crate::rank_shim::locate_shim_lib(&self_exe, "libmpidbg_heap_tracker.so")
            else {
                return vec![(
                    target_ranks,
                    AggregatedPayload::Error {
                        message: "libmpidbg_heap_tracker.so not found next to mpidbg-daemon".into(),
                    },
                )];
            };
            let so_escaped = ht_so.display().to_string().replace('"', "\\\"");
            let prefix_escaped = prefix.replace('"', "\\\"");
            let check_escaped = check_spec.as_deref().unwrap_or("").replace('"', "\\\"");
            let call_timeout = std::time::Duration::from_secs(
                std::env::var("MPIDBG_INFERIOR_CALL_TIMEOUT_SECS")
                    .ok()
                    .and_then(|v| v.trim().parse::<u64>().ok())
                    .filter(|&s| s > 0)
                    .unwrap_or(6),
            );
            let par = {
                let p = attach_parallelism().max(1);
                if mgr.max_gdb_per_node > 0 {
                    p.min(mgr.max_gdb_per_node).max(1)
                } else {
                    p
                }
            };
            let sem = Arc::new(tokio::sync::Semaphore::new(par));
            let mut set = tokio::task::JoinSet::new();
            for r in ranks_vec {
                let mgr = Arc::clone(&mgr);
                let sem = Arc::clone(&sem);
                let so_escaped = so_escaped.clone();
                let prefix_escaped = prefix_escaped.clone();
                let check_escaped = check_escaped.clone();
                set.spawn(async move {
                    let _permit = sem.acquire().await.ok()?;
                    let single = RankSet::singleton(r);
                    let pid = mgr.ranks.lock().await.get(&r).map(|m| m.pid).unwrap_or(0);
                    let g = match mgr.ensure_gdb_for_rank(r).await {
                        Ok(g) => g,
                        Err(e) => {
                            return Some((
                                single,
                                AggregatedPayload::Error {
                                    message: format!("attach GDB for heap enable failed: {e}"),
                                },
                            ));
                        }
                    };
                    // Try dlopen first, then glibc's __libc_dlopen_mode (works even when target didn't link -ldl).
                    let dlopen_expr =
                        format!("((void*(*)(const char*, int))dlopen)(\"{so_escaped}\", 2)");
                    let mut dl_res =
                        evaluate_inferior_call_with_timeout(&mgr, r, &g, pid, &dlopen_expr, call_timeout)
                            .await;
                    let needs_fallback = match &dl_res {
                        Ok(v) => parse_gdb_pointer_addr(v).is_none_or(|a| a == 0),
                        Err(e) if e.contains("timed out") => false,
                        Err(_) => true,
                    };
                    if needs_fallback {
                        let fb_expr = format!(
                            "((void*(*)(const char*, int))__libc_dlopen_mode)(\"{so_escaped}\", 2)"
                        );
                        dl_res = evaluate_inferior_call_with_timeout(
                            &mgr,
                            r,
                            &g,
                            pid,
                            &fb_expr,
                            call_timeout,
                        )
                        .await;
                    }
                    match dl_res {
                        Ok(v) if parse_gdb_pointer_addr(&v).is_some_and(|a| a != 0) => {}
                        Ok(v) => {
                            return Some((
                                single,
                                AggregatedPayload::Error {
                                    message: format!("dlopen({so_escaped}) returned {v} (is target statically linked? link with `mpidbg heap-link-flags`)"),
                                },
                            ));
                        }
                        Err(e) => {
                            return Some((
                                single,
                                AggregatedPayload::Error {
                                    message: format!("dlopen inferior call failed: {e} (for static binaries link with `mpidbg heap-link-flags`)"),
                                },
                            ));
                        }
                    }
                    let init_expr = format!(
                        "((int(*)(const char*, const char*))mpidbg_heap_attach_init)(\"{prefix_escaped}\", \"{check_escaped}\")"
                    );
                    match evaluate_inferior_call_with_timeout(
                        &mgr,
                        r,
                        &g,
                        pid,
                        &init_expr,
                        call_timeout,
                    )
                    .await
                    {
                        Ok(v) => {
                            let patched = v.trim().parse::<i64>().unwrap_or(-1);
                            if patched < 0 {
                                Some((
                                    single,
                                    AggregatedPayload::Error {
                                        message: format!("mpidbg_heap_attach_init returned {v}"),
                                    },
                                ))
                            } else {
                                Some((
                                    single,
                                    AggregatedPayload::EvalResult {
                                        expr: "heap enable".into(),
                                        value: format!(
                                            "injected libmpidbg_heap_tracker.so ({patched} PLT/GOT slots patched); pre-attach allocations are untracked"
                                        ),
                                    },
                                ))
                            }
                        }
                        Err(e) => Some((
                            single,
                            AggregatedPayload::Error {
                                message: format!("mpidbg_heap_attach_init failed: {e}"),
                            },
                        )),
                    }
                });
            }
            let mut out = Vec::new();
            while let Some(res) = set.join_next().await {
                if let Ok(Some(item)) = res {
                    out.push(item);
                }
            }
            out
        }
        DownstreamCmd::HeapStats => {
            let sid = mgr.session_id.get().cloned();
            let prefix = sid.as_deref().map(crate::rank_shim::heap_prefix);
            let pids: Vec<(u32, u32)> = {
                let guard = mgr.ranks.lock().await;
                ranks_vec
                    .iter()
                    .filter_map(|r| guard.get(r).map(|m| (*r, m.pid)))
                    .collect()
            };
            let cache = mgr.symbol_cache.clone();
            tokio::task::spawn_blocking(move || {
                pids.into_iter()
                    .map(|(r, pid)| {
                        let sample = prefix
                            .as_deref()
                            .and_then(|p| read_heap_sample(&format!("{p}{pid}"), pid, &cache))
                            .or_else(|| {
                                let rss = read_proc_rss_bytes(pid);
                                (rss > 0).then(|| mpidbg_protocol::HeapSampleWire {
                                    live_bytes: 0,
                                    peak_bytes: 0,
                                    allocs: 0,
                                    frees: 0,
                                    finished: false,
                                    cum_alloc_bytes: 0,
                                    cum_free_bytes: 0,
                                    rss_bytes: rss,
                                    top_sites: Vec::new(),
                                    attached_after_start: false,
                                    gpu_memory: None,
                                    total_sites: 0,
                                })
                            });
                        let payload = sample
                            .map(AggregatedPayload::HeapSample)
                            .unwrap_or(AggregatedPayload::NoData);
                        (RankSet::singleton(r), payload)
                    })
                    .collect()
            })
            .await
            .unwrap_or_default()
        }
        DownstreamCmd::SanitizerReports => {
            let Some(sid) = mgr.session_id.get().cloned() else {
                return vec![(target_ranks, AggregatedPayload::NoData)];
            };
            let dir = crate::rank_shim::sanitizer_dir(&sid);
            let pids: Vec<(u32, u32)> = {
                let guard = mgr.ranks.lock().await;
                ranks_vec
                    .iter()
                    .filter_map(|r| guard.get(r).map(|m| (*r, m.pid)))
                    .collect()
            };
            let mut out = Vec::new();
            for (r, pid) in pids {
                let mut reports = Vec::new();
                for tool in ["asan", "ubsan"] {
                    if let Ok(text) = fs::read_to_string(dir.join(format!("{tool}.{pid}"))) {
                        reports.extend(mpidbg_core::parse_sanitizer_log(&text));
                    }
                }
                for cs_tool in ["memcheck", "racecheck", "initcheck", "synccheck"] {
                    if let Ok(text) =
                        fs::read_to_string(dir.join(format!("cs.{cs_tool}.{pid}.log")))
                    {
                        reports.extend(mpidbg_core::parse_compute_sanitizer_log(&text, cs_tool));
                    }
                }
                if reports.is_empty() {
                    out.push((RankSet::singleton(r), AggregatedPayload::NoData));
                }
                for rep in reports {
                    out.push((
                        RankSet::singleton(r),
                        AggregatedPayload::SanitizerReport(rep),
                    ));
                }
            }
            out
        }
        DownstreamCmd::MessageQueues => {
            let sid = mgr.session_id.get().cloned();
            let targets: Vec<MsgqTarget> = {
                let guard = mgr.ranks.lock().await;
                ranks_vec
                    .iter()
                    .filter_map(|r| {
                        guard
                            .get(r)
                            .map(|m| (*r, m.pid, m.exited, m.paused_sigstop, m.gdb.clone()))
                    })
                    .collect()
            };
            let mut out = Vec::new();
            for (r, pid, exited, paused, gdb) in targets {
                if exited {
                    // The tracker table outlives the process: hand back its final state (collective
                    // history, `WI-042`) so the coordinator can compare ranks after a completed job.
                    let payload = sid
                        .as_ref()
                        .map(|s| PathBuf::from(format!("{}{pid}", crate::msgq::tracker_prefix(s))))
                        .and_then(|p| crate::msgq::read_tracker(&p))
                        .map(AggregatedPayload::MsgQueues)
                        .unwrap_or(AggregatedPayload::NoData);
                    out.push((RankSet::singleton(r), payload));
                    continue;
                }
                // The blocking call from the stack when GDB holds the rank stopped (errors while
                // running are expected and ignored).
                let mut frame_call = None;
                let running_under_gdb =
                    gdb.is_some() && !matches!(read_proc_state_char(pid), Some('t' | 'T') | None);
                if let (true, Some(g)) = (running_under_gdb, &gdb) {
                    let (m, g) = (Arc::clone(&mgr), Arc::clone(g));
                    let sampled = tokio::spawn(async move {
                        m.sample_attached_rank(r, g, 64, ThreadScope::User).await
                    })
                    .await;
                    if let Ok(Ok(Some(mut per_thread))) = sampled {
                        per_thread.sort_by_key(|(tid, _, _)| *tid != pid);
                        frame_call = per_thread
                            .iter()
                            .find_map(|(_, _, f)| crate::msgq::blocked_in_from_frames(f));
                    }
                }
                // GDB's selected thread may be an MPI helper thread: scan threads, main first.
                if let (false, Some(g)) = (running_under_gdb, &gdb) {
                    let saved_thread = g.current_thread_id().await;
                    let saved_frame = g.stack_info_frame().await.ok().map(|f| f.level);
                    if let Ok(mut list) = g.thread_list().await {
                        list.sort_by_key(|(id, _, _)| id.parse::<u32>().unwrap_or(u32::MAX));
                        for (id, _, _) in list.iter().take(64) {
                            if let Ok(frames) = g.stack_list_frames_thread(id, 0, 63).await {
                                frame_call = crate::msgq::blocked_in_from_frames(&frames);
                                if frame_call.is_some() {
                                    break;
                                }
                            }
                        }
                    }
                    if let Some(id) = saved_thread {
                        let _ = g.select_thread(&id).await;
                    }
                    if let Some(lvl) = saved_frame {
                        let _ = g.stack_select_frame(lvl).await;
                    }
                }
                if gdb.is_none() {
                    if fast_unwinder_available() {
                        // No GDB yet (lazy): sample the stack non-destructively with ptrace.
                        let cache = mgr.symbol_cache.clone();
                        frame_call = tokio::task::spawn_blocking(move || {
                            crate::msgq::blocked_in_from_frames(&sample_local_stack(
                                pid, 64, paused, &cache,
                            ))
                        })
                        .await
                        .ok()
                        .flatten();
                    } else {
                        log_fast_unwinder_fallback_once();
                        let m = Arc::clone(&mgr);
                        let sampled = tokio::spawn(async move {
                            m.sample_running_rank(r, 64, ThreadScope::Main).await
                        })
                        .await;
                        let frames = match sampled {
                            Ok(Ok(Some(per_thread))) => {
                                per_thread.into_iter().next().map(|(_, _, f)| f)
                            }
                            // The rank is stopped: its GDB stays for the commands that follow.
                            Ok(Ok(None)) => match mgr.ensure_gdb_for_rank(r).await {
                                Ok(g) => g.stack_list_frames(Some(0), Some(63)).await.ok(),
                                Err(_) => None,
                            },
                            _ => None,
                        };
                        frame_call = frames.and_then(|f| crate::msgq::blocked_in_from_frames(&f));
                    }
                }
                let shm = sid
                    .as_ref()
                    .map(|s| PathBuf::from(format!("{}{pid}", crate::msgq::tracker_prefix(s))));
                let res = tokio::time::timeout(
                    Duration::from_secs(20),
                    tokio::task::spawn_blocking(move || {
                        let tracker = shm.as_deref().and_then(crate::msgq::read_tracker);
                        #[cfg(target_os = "linux")]
                        let dll = crate::msgq::extract_with_dll(pid, r);
                        #[cfg(not(target_os = "linux"))]
                        let dll: Result<
                            Option<mpidbg_protocol::MsgQueueWire>,
                            String,
                        > = Ok(None);
                        (tracker, dll)
                    }),
                )
                .await;
                let payload = match res {
                    Ok(Ok((tracker, dll))) => {
                        let mut notes = Vec::new();
                        let dll = match dll {
                            Ok(d) => d,
                            Err(e) => {
                                notes.push(e);
                                None
                            }
                        };
                        if tracker.is_none() && dll.is_none() && notes.is_empty() {
                            notes.push(
                                "no MPI debugger plugin (MPIR_dll_name) found; rerun with `run --msgq`"
                                    .into(),
                            );
                        }
                        let mut q = crate::msgq::merge_sources(tracker, dll);
                        q.notes.extend(notes);
                        if q.blocked_in.is_none() {
                            q.blocked_in = frame_call;
                        }
                        AggregatedPayload::MsgQueues(q)
                    }
                    _ => AggregatedPayload::Error {
                        message: "message-queue extraction timed out".into(),
                    },
                };
                out.push((RankSet::singleton(r), payload));
            }
            out
        }
        DownstreamCmd::GpuFocus { switch } => {
            let targets: Vec<(u32, Option<Arc<GdbSession>>)> = {
                let guard = mgr.ranks.lock().await;
                ranks_vec
                    .iter()
                    .filter_map(|r| guard.get(r).map(|m| (*r, m.gdb.clone())))
                    .collect()
            };
            let mut out = Vec::new();
            for (r, g) in targets {
                let Some(g) = g else {
                    out.push((RankSet::singleton(r), AggregatedPayload::NoData));
                    continue;
                };
                let mut said = String::new();
                if let Some(cmd) = &switch {
                    let cmd = if g.flavor() == mpidbg_gdbmi::GdbFlavor::CudaGdb
                        && !cmd.trim_start().starts_with("cuda")
                    {
                        format!("cuda {cmd}")
                    } else {
                        cmd.clone()
                    };
                    match g.console_capture(&cmd).await {
                        Ok(t) => said = t,
                        Err(e) => {
                            out.push((
                                RankSet::singleton(r),
                                AggregatedPayload::Error {
                                    message: e.to_string(),
                                },
                            ));
                            continue;
                        }
                    }
                }
                let payload = match g.gpu_focus().await {
                    Some(f) => AggregatedPayload::GpuFocus(f),
                    None if !said.trim().is_empty() => AggregatedPayload::Error {
                        message: said.trim().to_string(),
                    },
                    None => AggregatedPayload::NoData,
                };
                out.push((RankSet::singleton(r), payload));
            }
            out
        }
        DownstreamCmd::ListGlobals => {
            let mut out = Vec::new();
            for r in ranks_vec {
                let (pid, existing_gdb, is_rr) = {
                    let guard = mgr.ranks.lock().await;
                    match guard.get(&r) {
                        Some(m) => (m.pid, m.gdb.clone(), m.rr_port.is_some()),
                        None => (0, None, false),
                    }
                };
                // Prefer reading `/proc/<pid>/mem` directly without spawning GDB (`WI-089`);
                // only use GDB when already attached or under `rr replay`.
                let gdb_opt = if let Some(g) = existing_gdb {
                    Some(g)
                } else if is_rr {
                    mgr.ensure_gdb_for_rank(r).await.ok()
                } else {
                    None
                };
                let payload = match read_program_globals(gdb_opt.as_deref(), pid).await {
                    Ok(vars) => AggregatedPayload::LocalsList { vars },
                    Err(e) => AggregatedPayload::Error {
                        message: format!("{e:#}"),
                    },
                };
                out.push((RankSet::singleton(r), payload));
            }
            out
        }
        DownstreamCmd::Trace(action) => {
            // Every rank has its own GDB, so the ranks of the node are worked on together.
            let mut tasks = Vec::new();
            for r in ranks_vec {
                let mgr = Arc::clone(&mgr);
                let action = action.clone();
                tasks.push((
                    r,
                    tokio::spawn(async move {
                        let pid = mgr.ranks.lock().await.get(&r).map(|m| m.pid).unwrap_or(0);
                        match mgr.ensure_gdb_for_rank(r).await {
                            Ok(g) => match crate::trace::run(&g, pid, &action).await {
                                Ok(vars) => {
                                    // pin the GDB that now holds the counters (see `ManagedRank::trace_active`)
                                    let active = match &action {
                                        mpidbg_protocol::TraceAction::Setup { .. } => Some(true),
                                        mpidbg_protocol::TraceAction::Collect => Some(false),
                                        _ => None,
                                    };
                                    if let Some(a) = active {
                                        if let Some(m) = mgr.ranks.lock().await.get_mut(&r) {
                                            m.trace_active = a;
                                        }
                                    }
                                    AggregatedPayload::LocalsList { vars }
                                }
                                Err(e) => AggregatedPayload::Error {
                                    message: format!("{e:#}"),
                                },
                            },
                            Err(e) => AggregatedPayload::Error {
                                message: format!("{e:#}"),
                            },
                        }
                    }),
                ));
            }
            let mut out = Vec::new();
            for (r, h) in tasks {
                let payload = h.await.unwrap_or_else(|e| AggregatedPayload::Error {
                    message: format!("trace task failed: {e}"),
                });
                out.push((RankSet::singleton(r), payload));
            }
            out
        }
        DownstreamCmd::Shutdown { detach_cleanly } => {
            mgr.cleanup_and_shutdown(detach_cleanly).await;
            tokio::spawn(async move {
                tokio::time::sleep(Duration::from_millis(80)).await;
                std::process::exit(0);
            });
            vec![(target_ranks, AggregatedPayload::Ack)]
        }
    }
}

/// Reads the program's integer-like globals (`WI-074`) in rank `pid`: addresses from the
/// executable's DWARF plus its load bias, in a few `-data-read-memory-bytes` calls (one per cluster
/// of nearby variables) instead of one expression evaluation per variable.
/// Reads a rank's program globals from `/proc/<pid>/mem` directly when no GDB is attached
/// (`WI-089`), falling back to `g.read_memory_bytes` when GDB is already attached or under `rr`.
async fn read_program_globals(g: Option<&GdbSession>, pid: u32) -> Result<Vec<LocalVarWire>> {
    use std::os::unix::fs::FileExt;
    const MAX_READS: usize = 64;
    const MAX_SINGLE: usize = 256;
    if pid == 0 {
        bail!("pid of the rank is unknown");
    }
    let exe = fs::read_link(format!("/proc/{pid}/exe")).context("reading /proc/<pid>/exe")?;
    let exe_bg = exe.clone();
    let globals = tokio::task::spawn_blocking(move || {
        mpidbg_unwind::globals::cached_program_globals(&exe_bg)
    })
    .await?
    .with_context(|| format!("no DWARF for globals in {}", exe.display()))?;
    let maps = mpidbg_unwind::ProcMaps::from_pid(pid)?;
    let bias = mpidbg_unwind::dwarf_types::cached_symbol_table(&exe)
        .and_then(|t| t.load_bias(&maps, &exe))
        .unwrap_or(0);
    let le = globals.little_endian;
    let mem_file = if g.is_none() {
        Some(fs::File::open(format!("/proc/{pid}/mem")).context("opening /proc/<pid>/mem")?)
    } else {
        None
    };
    let mut vars = Vec::new();
    let mut push = |v: &mpidbg_unwind::globals::ProgramGlobal, bytes: &[u8]| {
        if let Some(value) = mpidbg_unwind::globals::decode_value(v, bytes, le) {
            vars.push(LocalVarWire {
                name: v.name.clone(),
                var_type: None,
                value: Some(value),
                is_arg: false,
            });
        }
    };
    for (start, len, idx) in globals.spans(4096, 256 * 1024).into_iter().take(MAX_READS) {
        let span_addr = start.wrapping_add(bias);
        let span_bytes = if let Some(gdb) = g {
            gdb.read_memory_bytes(span_addr, len as usize).await.ok()
        } else if let Some(mf) = mem_file.as_ref() {
            let mut buf = vec![0u8; len as usize];
            mf.read_exact_at(&mut buf, span_addr).ok().map(|()| buf)
        } else {
            None
        };
        match span_bytes {
            Some(b) if b.len() as u64 >= len => {
                for v in &globals.vars[idx] {
                    push(v, &b[(v.addr - start) as usize..]);
                }
            }
            _ => {
                // Part of the range is unreadable: read the variables one by one.
                for v in globals.vars[idx].iter().take(MAX_SINGLE) {
                    let vaddr = v.addr.wrapping_add(bias);
                    let single = if let Some(gdb) = g {
                        gdb.read_memory_bytes(vaddr, v.size as usize).await.ok()
                    } else if let Some(mf) = mem_file.as_ref() {
                        let mut buf = vec![0u8; v.size as usize];
                        mf.read_exact_at(&mut buf, vaddr).ok().map(|()| buf)
                    } else {
                        None
                    };
                    if let Some(b) = single {
                        push(v, &b);
                    }
                }
            }
        }
    }
    Ok(vars)
}

fn matches_function_selector(frame_func: &str, target: &str) -> bool {
    let target = target.trim();
    if frame_func == target {
        return true;
    }
    let base = frame_func.split('(').next().unwrap_or(frame_func).trim();
    base == target || base.eq_ignore_ascii_case(target) || base.ends_with(&format!("::{target}"))
}

/// Selects or queries a stack frame on `g` according to `selector` (`WI-031`).
async fn select_rank_frame(
    g: &GdbSession,
    pid: u32,
    selector: &FrameSelector,
) -> std::result::Result<StackFrameWire, String> {
    if *selector == FrameSelector::Current {
        let mut f = g.stack_info_frame().await.map_err(|e| e.to_string())?;
        f.func = mpidbg_unwind::demangle_symbol(&f.func);
        return Ok(f);
    }

    let mut frames = g
        .stack_list_frames(Some(0), Some(63))
        .await
        .map_err(|e| e.to_string())?;
    for f in &mut frames {
        f.func = mpidbg_unwind::demangle_symbol(&f.func);
    }

    // If GDB's selected thread is an MPI/UCX background helper thread with no user frames,
    // switch to the main thread (`LWP == pid` or thread 1) first so `frame user` / `frame <func>`
    // finds the application call stack.
    if matches!(
        selector,
        FrameSelector::InnermostUser | FrameSelector::Function(_)
    ) && mpidbg_core::find_innermost_user_frame(&frames).is_none()
    {
        if let Ok(tlist) = g.thread_list().await {
            if let Some((main_id, _, _)) = tlist
                .iter()
                .find(|(_, lwp, _)| *lwp == Some(pid))
                .or_else(|| tlist.iter().find(|(id, _, _)| id == "1"))
            {
                let _ = g.select_thread(main_id).await;
                if let Ok(mut main_frames) = g.stack_list_frames(Some(0), Some(63)).await {
                    for f in &mut main_frames {
                        f.func = mpidbg_unwind::demangle_symbol(&f.func);
                    }
                    if !main_frames.is_empty() {
                        frames = main_frames;
                    }
                }
            }
        }
    }

    if frames.is_empty() {
        return Err("stack is empty".into());
    }

    let chosen = match selector {
        FrameSelector::Current => unreachable!(),
        FrameSelector::Level(lvl) => frames
            .iter()
            .find(|f| f.level == *lvl)
            .or_else(|| frames.last())
            .cloned()
            .unwrap(),
        FrameSelector::Relative(delta) => {
            let cur_lvl = g.stack_info_frame().await.map(|f| f.level).unwrap_or(0);
            let max_lvl = frames.iter().map(|f| f.level).max().unwrap_or(0) as i64;
            let target_lvl = (cur_lvl as i64 + *delta as i64).clamp(0, max_lvl) as u32;
            frames
                .iter()
                .find(|f| f.level == target_lvl)
                .or_else(|| frames.first())
                .cloned()
                .unwrap()
        }
        FrameSelector::InnermostUser => {
            let (cg_offset, _) = strip_crash_guard_frames(frames.clone());
            let slice = frames.get(cg_offset..).unwrap_or(&frames);
            let rel_idx = mpidbg_core::find_innermost_user_frame(slice).unwrap_or(0);
            frames
                .get(cg_offset + rel_idx)
                .or_else(|| frames.first())
                .cloned()
                .unwrap()
        }
        FrameSelector::Function(func_name) => frames
            .iter()
            .find(|f| matches_function_selector(&f.func, func_name))
            .cloned()
            .ok_or_else(|| format!("no frame matching `{func_name}` on stack"))?,
    };

    g.stack_select_frame(chosen.level)
        .await
        .map_err(|e| e.to_string())?;
    Ok(chosen)
}

/// If GDB is currently at a non-user frame inside a system/MPI/runtime library (`!is_user_frame`),
/// automatically selects the innermost user frame (`WI-031`). Returns `true` if the frame changed.
async fn auto_select_user_frame_if_at_system_leaf(g: &GdbSession, pid: u32) -> bool {
    let Ok(mut cur) = g.stack_info_frame().await else {
        return false;
    };
    cur.func = mpidbg_unwind::demangle_symbol(&cur.func);
    if mpidbg_core::is_user_frame(&cur) {
        return false;
    }
    match select_rank_frame(g, pid, &FrameSelector::InnermostUser).await {
        Ok(chosen) => chosen.level != cur.level,
        Err(_) => false,
    }
}

#[cfg(target_os = "linux")]
fn ptrace_seize_traceexec(pid: u32) -> Result<()> {
    let rc = unsafe {
        libc::ptrace(
            libc::PTRACE_SEIZE,
            pid as libc::pid_t,
            std::ptr::null_mut::<libc::c_void>(),
            libc::PTRACE_O_TRACEEXEC as usize as *mut libc::c_void,
        )
    };
    if rc != 0 {
        bail!(
            "ptrace(PTRACE_SEIZE | PTRACE_O_TRACEEXEC, pid={pid}) failed: {}",
            std::io::Error::last_os_error()
        );
    }
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn ptrace_seize_traceexec(_pid: u32) -> Result<()> {
    bail!("ptrace exec trap requires Linux")
}

#[cfg(target_os = "linux")]
fn wait_for_exec_and_park_sigstop(pid: u32) -> Result<()> {
    let cpid = pid as libc::pid_t;
    loop {
        let mut status: libc::c_int = 0;
        let w = unsafe { libc::waitpid(cpid, &mut status, libc::__WALL) };
        if w < 0 {
            let err = std::io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            bail!("waitpid({pid}) for PTRACE_EVENT_EXEC failed: {err}");
        }
        if libc::WIFEXITED(status) || libc::WIFSIGNALED(status) {
            bail!("Target rank pid={pid} exited before exec trap");
        }
        if libc::WIFSTOPPED(status) {
            let event = (status >> 16) & 0xffff;
            if event == libc::PTRACE_EVENT_EXEC {
                // `PTRACE_EVENT_EXEC` is a ptrace-event-stop, so Linux ignores `data` on
                // `PTRACE_DETACH`; queue `SIGSTOP` via `kill` then detach with `0` so the
                // kernel delivers `SIGSTOP` before the first instruction at `_start`.
                unsafe {
                    let _ = libc::kill(cpid, libc::SIGSTOP);
                }
                let drc = unsafe {
                    libc::ptrace(
                        libc::PTRACE_DETACH,
                        cpid,
                        std::ptr::null_mut::<libc::c_void>(),
                        std::ptr::null_mut::<libc::c_void>(),
                    )
                };
                if drc != 0 {
                    bail!(
                        "ptrace(PTRACE_DETACH, pid={pid}) failed: {}",
                        std::io::Error::last_os_error()
                    );
                }
                wait_until_stopped_state(pid, Duration::from_millis(250));
                return Ok(());
            }
            let sig = libc::WSTOPSIG(status);
            let pass_sig = if sig == libc::SIGTRAP { 0 } else { sig };
            unsafe {
                let _ = libc::ptrace(
                    libc::PTRACE_CONT,
                    cpid,
                    std::ptr::null_mut::<libc::c_void>(),
                    pass_sig as usize as *mut libc::c_void,
                );
            }
        }
    }
}

#[cfg(not(target_os = "linux"))]
fn wait_for_exec_and_park_sigstop(_pid: u32) -> Result<()> {
    bail!("ptrace exec trap requires Linux")
}

/// If the coordinator disappears (front-end killed, login node lost), never leave the job orphaned:
/// launch mode kills the ranks it is holding (they were started by mpidbg); attach mode detaches
/// cleanly so the user's job keeps running. Then the daemon exits.
fn spawn_orphan_guard(agent: &TreeNodeAgent, mgr: Arc<NodeRankManager>, detach_cleanly: bool) {
    let agent = agent.clone();
    tokio::spawn(async move {
        agent.wait_upstream_lost().await;
        tracing::warn!(detach_cleanly, "coordinator link lost; cleaning up session");
        eprintln!(
            "mpidbg-daemon: coordinator connection lost; {} and exiting",
            if detach_cleanly {
                "detaching from ranks"
            } else {
                "terminating held ranks"
            }
        );
        mgr.cleanup_and_shutdown(detach_cleanly).await;
        tokio::time::sleep(Duration::from_millis(80)).await;
        std::process::exit(0);
    });
}

/// A stop by `SIGINT`. GDB's bare `*stopped` of a `silent` breakpoint has the same reason but no frame.
fn is_sigint_stop(reason: &StopReason, frame: Option<&StackFrameWire>) -> bool {
    matches!(reason, StopReason::Interrupted) && frame.is_some()
}

/// Resumes a rank stopped only by tracepoint command lists, in a *separate task*: the GDB watcher
/// must keep draining console output (the trace records) instead of waiting for `^running`, which
/// some GDBs (12.x) only send after the next hit. Otherwise the last records can still be queued
/// when the job ends and Slurm's step cleanup kills the node daemon.
async fn resume_after_silent_stop(gdb: &Arc<GdbSession>, rank: u32) {
    let gdb = Arc::clone(gdb);
    tokio::spawn(async move {
        for attempt in 0..20u32 {
            match gdb.exec_continue().await {
                Ok(()) => return,
                Err(e) => {
                    let msg = e.to_string();
                    tracing::debug!(rank, attempt, "tracepoint resume failed: {msg}");
                    if msg.contains("not being run") || msg.contains("exited") {
                        return; // the process finished; nothing to resume
                    }
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            }
        }
    });
}

/// GDB log-stream lines that are informational, never a tracepoint evaluation failure.
fn is_informational_gdb_log(text: &str) -> bool {
    let t = text.trim_start();
    t.is_empty()
        || t.starts_with("warning:")
        || t.starts_with("Missing separate debuginfo")
        || t.starts_with("Try: ")
        || t.starts_with("[Thread")
        || t.starts_with("Using host libthread_db")
        || t.starts_with("Downloading")
        || t.starts_with("Reading symbols")
}

const TRACE_START: &str = "@@MPIDBG_TRACE ";
const TRACE_END: &str = "@@MPIDBG_END@@";

/// Inserts `spec` into one GDB. Tracepoints get a `silent` command list that prints
/// `@@MPIDBG_TRACE <id> expr=value, ...@@MPIDBG_END@@` via `output` (works for any type and on
/// GDB 8.2..16) and resumes immediately, so traced ranks never stop from mpidbg's point of view.
async fn plant_action_point(
    gdb: &GdbSession,
    spec: &BreakSpec,
) -> std::result::Result<BreakInsertStatus, GdbError> {
    if let BreakKind::Watch { access } = &spec.kind {
        return gdb.watch_insert_status(spec, *access).await;
    }
    if let BreakKind::Trace { exprs } = &spec.kind {
        // `printf %s` cannot take `$_as_string()` results in Fortran frames ("Value can't be
        // converted to integer"), so the dprintf path is limited to C-family source locations.
        if is_c_family_location(&spec.location) && gdb.supports_fast_trace().await {
            // Fast path (WI-026): GDB-native dprintf never stops visibly (no *stopped/*running,
            // ~5x fewer MI records); `$_as_string()` keeps the format type-agnostic.
            let fields: Vec<String> = exprs
                .iter()
                .map(|e| format!("{}=%s", e.replace('%', "%%")))
                .collect();
            let format = format!(
                "{TRACE_START}{}:{}{TRACE_END}\\n",
                spec.id,
                fields.join(", ")
            );
            let args: Vec<String> = exprs.iter().map(|e| format!("$_as_string({e})")).collect();
            return gdb.dprintf_insert_status(spec, &format, &args).await;
        }
    }
    let st = gdb.break_insert_status(spec).await?;
    if let BreakKind::Trace { exprs } = &spec.kind {
        let mut cmds: Vec<String> =
            vec!["silent".into(), format!("echo {TRACE_START}{}:", spec.id)];
        for (i, e) in exprs.iter().enumerate() {
            if i > 0 {
                cmds.push("echo ,\\040".into());
            }
            cmds.push(format!("echo {}=", e.replace('\\', "\\\\")));
            cmds.push(format!("output {e}"));
        }
        cmds.push(format!("echo {TRACE_END}\\n"));
        // No `continue` here: a `continue` in a command list also overrides a co-located stopping
        // breakpoint. A trace-only hit yields a bare (silent) `*stopped`, which the watcher resumes;
        // if a real breakpoint hit too, GDB reports its reason and the rank stays stopped.
        let args: Vec<String> = cmds.iter().map(|c| escape_mi_string(c)).collect();
        gdb.raw_cmd(&format!("-break-commands {} {}", st.number, args.join(" ")))
            .await?;
    }
    Ok(st)
}

/// True for C/C++/CUDA source locations (`file.c:42`, `kernel.cu:7`); false for Fortran files and
/// bare function names (language unknown).
fn is_c_family_location(loc: &str) -> bool {
    let file = loc.rsplit_once(':').map(|(f, _)| f).unwrap_or(loc);
    let ext = std::path::Path::new(file)
        .extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    matches!(
        ext.as_str(),
        "c" | "h" | "cc" | "cpp" | "cxx" | "c++" | "hpp" | "hh" | "hxx" | "cu" | "cuh"
    )
}

/// If `buf` holds an unterminated trace record, removes it and returns `(id, partial values)`.
fn take_partial_trace(buf: &mut String) -> Option<(u32, String)> {
    let start = buf.rfind(TRACE_START)?;
    let body = buf[start + TRACE_START.len()..].to_string();
    buf.truncate(start);
    let (id_s, partial) = body.split_once(':')?;
    Some((id_s.trim().parse().ok()?, partial.to_string()))
}

/// Extracts complete `TRACE_START id values TRACE_END` records from accumulated GDB console
/// output (records may arrive split across several `~"..."` stream lines).
fn drain_trace_records(buf: &mut String) -> Vec<(u32, String)> {
    let mut out = Vec::new();
    loop {
        let Some(start) = buf.find(TRACE_START) else {
            // Keep a possible partial marker prefix; drop unrelated console noise.
            let keep_from = buf.len().saturating_sub(TRACE_START.len());
            let keep_from = (keep_from..=buf.len())
                .find(|&i| buf.is_char_boundary(i))
                .unwrap_or(buf.len());
            buf.drain(..keep_from);
            break;
        };
        let Some(end_rel) = buf[start..].find(TRACE_END) else {
            buf.drain(..start);
            break;
        };
        // A new record starting before this one ended means it was cut short: drop it.
        if let Some(next_rel) = buf[start + TRACE_START.len()..].find(TRACE_START) {
            if next_rel + TRACE_START.len() < end_rel {
                buf.drain(..start + TRACE_START.len() + next_rel);
                continue;
            }
        }
        let body = buf[start + TRACE_START.len()..start + end_rel].to_string();
        buf.drain(..start + end_rel + TRACE_END.len());
        let mut parts = body.splitn(2, ':');
        if let (Some(id_s), Some(values)) = (parts.next(), parts.next()) {
            if let Ok(id) = id_s.trim().parse::<u32>() {
                out.push((id, values.trim().to_string()));
            }
        }
    }
    out
}

/// Reads current resident set size (`VmRSS`) in bytes from `/proc/<pid>/status` (`WI-081`).
fn read_proc_rss_bytes(pid: u32) -> u64 {
    let Ok(text) = fs::read_to_string(format!("/proc/{pid}/status")) else {
        return 0;
    };
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let kb: u64 = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse().ok())
                .unwrap_or(0);
            return kb.saturating_mul(1024);
        }
    }
    0
}

/// `(used_bytes, limit_bytes)` of the nearest memory-limited cgroup this process belongs to, found through
/// `/proc/self/cgroup` (a job's limit lives in its own cgroup, e.g. a Slurm `job_N`, not at the root). Used bytes
/// leave out inactive file cache, which the kernel reclaims before it kills anything, so a job that has merely read
/// a lot of data does not look like one running out of memory. `None` when no enclosing cgroup has a limit.
fn cgroup_memory_status() -> Option<(u64, u64)> {
    use std::path::Path;
    let cg = fs::read_to_string("/proc/self/cgroup").ok()?;
    let read_u64 = |p: &Path| fs::read_to_string(p).ok()?.trim().parse::<u64>().ok();
    let stat = |dir: &Path, key: &str| -> u64 {
        fs::read_to_string(dir.join("memory.stat"))
            .ok()
            .and_then(|t| {
                t.lines()
                    .find_map(|l| l.strip_prefix(key)?.trim().parse::<u64>().ok())
            })
            .unwrap_or(0)
    };
    // cgroup v2: `0::/path`
    for line in cg.lines() {
        if let Some(path) = line.strip_prefix("0::") {
            let root = Path::new("/sys/fs/cgroup");
            let mut dir = root.join(path.trim_start_matches('/'));
            loop {
                if let Some(max) = read_u64(&dir.join("memory.max")) {
                    if max > 0 && max < (1u64 << 60) {
                        let cur = read_u64(&dir.join("memory.current"))?;
                        return Some((cur.saturating_sub(stat(&dir, "inactive_file ")), max));
                    }
                }
                if dir == root || !dir.pop() {
                    break;
                }
            }
        }
    }
    // cgroup v1: `N:memory:/path` (possibly `N:cpu,memory:/path`)
    for line in cg.lines() {
        let mut it = line.splitn(3, ':');
        let (_, ctrl, path) = (it.next(), it.next(), it.next());
        if ctrl.is_some_and(|c| c.split(',').any(|x| x == "memory")) {
            let root = Path::new("/sys/fs/cgroup/memory");
            let mut dir = root.join(path.unwrap_or("/").trim_start_matches('/'));
            loop {
                if let Some(lim) = read_u64(&dir.join("memory.limit_in_bytes")) {
                    if lim > 0 && lim < (1u64 << 55) {
                        let used = read_u64(&dir.join("memory.usage_in_bytes"))?;
                        return Some((
                            used.saturating_sub(stat(&dir, "total_inactive_file ")),
                            lim,
                        ));
                    }
                }
                if dir == root || !dir.pop() {
                    break;
                }
            }
        }
    }
    None
}

/// Reads `(used_bytes, limit_bytes)` for this node/cgroup (own cgroup v2 -> own cgroup v1 -> `/proc/meminfo`,
/// `WI-081`).
fn read_node_memory_status() -> Option<(u64, u64)> {
    if let Some(r) = cgroup_memory_status() {
        return Some(r);
    }
    // 3. `/proc/meminfo` (`MemTotal` vs `MemAvailable`)
    let meminfo = fs::read_to_string("/proc/meminfo").ok()?;
    let mut total_kb: Option<u64> = None;
    let mut avail_kb: Option<u64> = None;
    for line in meminfo.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total_kb = rest.split_whitespace().next().and_then(|s| s.parse().ok());
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail_kb = rest.split_whitespace().next().and_then(|s| s.parse().ok());
        }
    }
    let total = total_kb?.saturating_mul(1024);
    let avail = avail_kb.unwrap_or(0).saturating_mul(1024);
    Some((total.saturating_sub(avail), total))
}

fn hostname_string() -> String {
    fs::read_to_string("/proc/sys/kernel/hostname")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "node".into())
}

fn read_heap_live_bytes_fast(path: &str) -> Option<u64> {
    const MAGIC: u64 = 0x4d50_4442_4845_4150;
    if !is_own_regular_file(std::path::Path::new(path)) {
        return None;
    }
    let mut f = fs::File::open(path).ok()?;
    let mut buf = [0u8; 16];
    std::io::Read::read_exact(&mut f, &mut buf).ok()?;
    let magic = u64::from_le_bytes(buf[0..8].try_into().unwrap());
    if magic != MAGIC {
        return None;
    }
    Some(u64::from_le_bytes(buf[8..16].try_into().unwrap()))
}

/// Returns `true` when the rank's heap-tracker shared-memory header has its magic intact and
/// `pid == 0`, meaning `heap_tracker_fini()` has written `.maps`/`.gpu` and is ready for the
/// daemon to symbolize and push final exit stats before the process terminates.
fn heap_shm_is_finished(path: &str) -> bool {
    use std::io::Read;
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
    const MAGIC: u64 = 0x4d50_4442_4845_4150;
    let Ok(mut f) = fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC)
        .open(path)
    else {
        return false;
    };
    let Ok(m) = f.metadata() else {
        return false;
    };
    if !m.file_type().is_file() || m.uid() != unsafe { libc::geteuid() } {
        return false;
    }
    let mut buf = [0u8; 48];
    if f.read_exact(&mut buf).is_err() {
        return false;
    }
    let magic = u64::from_le_bytes(buf[0..8].try_into().unwrap());
    let pid = u64::from_le_bytes(buf[40..48].try_into().unwrap());
    magic == MAGIC && pid == 0
}

/// Sets the exit-ACK bit (`4`) in `struct mpidbg_heap_stats::sites_enabled` (offset 72) so a rank
/// parked in `heap_tracker_fini()` with `MPIDBG_HEAP_EXIT_ACK=1` can finish exiting once the
/// daemon has symbolized and pushed its final heap/GPU stats upstream.
fn ack_heap_shm_exit(path: &str) {
    use std::os::unix::fs::{FileExt, MetadataExt, OpenOptionsExt};
    const MAGIC: u64 = 0x4d50_4442_4845_4150;
    const EXIT_ACK_BIT: u64 = 4;
    let Ok(f) = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC)
        .open(path)
    else {
        return;
    };
    let Ok(m) = f.metadata() else {
        return;
    };
    if !m.file_type().is_file() || m.uid() != unsafe { libc::geteuid() } || m.len() < 80 {
        return;
    }
    let mut magic_buf = [0u8; 8];
    if f.read_exact_at(&mut magic_buf, 0).is_err() || u64::from_le_bytes(magic_buf) != MAGIC {
        return;
    }
    let mut flags_buf = [0u8; 8];
    if f.read_exact_at(&mut flags_buf, 72).is_err() {
        return;
    }
    let flags = u64::from_le_bytes(flags_buf);
    if (flags & EXIT_ACK_BIT) == 0 {
        let _ = f.write_all_at(&(flags | EXIT_ACK_BIT).to_le_bytes(), 72);
    }
}

fn format_site_frame(
    pc: u64,
    maps: Option<&mpidbg_unwind::ProcMaps>,
    cache: &NodeSymbolCache,
) -> Option<String> {
    if let Some(m) = maps {
        if let Some((region, mod_path)) = m.module_path_for(pc) {
            let mod_s = mod_path.to_string_lossy();
            if mod_s.contains("heap_tracker") {
                return None;
            }
            if let Ok(module) = cache.get_or_load(mod_path) {
                let svma = module.vaddr_to_svma(pc.saturating_sub(1), region);
                if let Some(fr) = module.symbolize_svma(pc, svma, 0).into_iter().next() {
                    if fr.func.contains("heap_tracker") {
                        return None;
                    }
                    let loc = match (fr.fullname.as_deref().or(fr.file.as_deref()), fr.line) {
                        (Some(f), Some(ln)) => {
                            let short = module.short_source_name(f);
                            format!("{} ({short}:{ln})", fr.func)
                        }
                        _ => fr.func,
                    };
                    return Some(loc);
                }
            }
        }
    }
    Some(format!("0x{pc:x}"))
}

/// Reads a heap-tracker shared-memory file (`struct mpidbg_heap_stats`, v1 48 B or v2 96 B + 512 sites)
/// and symbolizes the top allocation call sites out of process (`WI-018`, `WI-077`).
fn read_heap_sample(
    path: &str,
    pid: u32,
    cache: &NodeSymbolCache,
) -> Option<mpidbg_protocol::HeapSampleWire> {
    const MAGIC: u64 = 0x4d50_4442_4845_4150;
    const HEADER_V2_BYTES: usize = 96;
    const SITE_BYTES: usize = 112;

    let bytes = read_own_file(path, HEAP_SIDE_FILE_MAX)?;
    if bytes.len() < 48 {
        return None;
    }
    let w = |off: usize| u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap());
    if w(0) != MAGIC {
        return None;
    }
    let live_bytes = w(8);
    let peak_bytes = w(16);
    let allocs = w(24);
    let frees = w(32);
    let finished = w(40) == 0;
    let rss_bytes = if finished {
        0
    } else {
        read_proc_rss_bytes(pid)
    };

    let mut cum_alloc_bytes = live_bytes;
    let mut cum_free_bytes = 0u64;
    let mut top_sites: Vec<mpidbg_protocol::HeapSiteWire> = Vec::new();
    let mut total_sites: u32 = 0;
    let mut attached_after_start = false;

    if bytes.len() >= HEADER_V2_BYTES && w(48) >= 2 {
        cum_alloc_bytes = w(56);
        cum_free_bytes = w(64);
        let sites_flags = w(72);
        let sites_enabled = (sites_flags & 1) != 0;
        attached_after_start = (sites_flags & 2) != 0;
        let max_sites = (bytes.len() - HEADER_V2_BYTES) / SITE_BYTES;
        if sites_enabled && max_sites > 0 {
            struct RawSite {
                live: u64,
                cum: u64,
                allocs: u64,
                frees: u64,
                pcs: Vec<u64>,
            }
            let mut raw_sites: Vec<RawSite> = Vec::new();
            for i in 0..max_sites {
                let off = HEADER_V2_BYTES + i * SITE_BYTES;
                let hash = w(off);
                if hash == 0 {
                    continue;
                }
                let live = w(off + 8);
                let cum = w(off + 16);
                let s_allocs = w(off + 24);
                let s_frees = w(off + 32);
                if live == 0 && cum == 0 {
                    continue;
                }
                let depth = u32::from_le_bytes(bytes[off + 40..off + 44].try_into().unwrap()).min(8)
                    as usize;
                let mut pcs = Vec::with_capacity(depth);
                for k in 0..depth {
                    let pc = w(off + 48 + k * 8);
                    if pc > 0x1000 {
                        pcs.push(pc);
                    }
                }
                if !pcs.is_empty() {
                    raw_sites.push(RawSite {
                        live,
                        cum,
                        allocs: s_allocs,
                        frees: s_frees,
                        pcs,
                    });
                }
            }
            raw_sites.sort_by(|a, b| b.live.cmp(&a.live).then_with(|| b.cum.cmp(&a.cum)));
            total_sites = raw_sites.len().min(u32::MAX as usize) as u32;
            let maps = if finished {
                read_own_text(format!("{path}.maps"), HEAP_SIDE_FILE_MAX)
                    .map(|text| mpidbg_unwind::ProcMaps::parse_str(&text))
            } else {
                mpidbg_unwind::ProcMaps::from_pid(pid).ok().or_else(|| {
                    read_own_text(format!("{path}.maps"), HEAP_SIDE_FILE_MAX)
                        .map(|text| mpidbg_unwind::ProcMaps::parse_str(&text))
                })
            };
            for rs in raw_sites.into_iter().take(24) {
                let chain: Vec<String> = rs
                    .pcs
                    .iter()
                    .filter_map(|&pc| format_site_frame(pc, maps.as_ref(), cache))
                    .collect();
                let location = chain
                    .first()
                    .cloned()
                    .unwrap_or_else(|| format!("0x{:x}", rs.pcs[0]));
                top_sites.push(mpidbg_protocol::HeapSiteWire {
                    location,
                    call_chain: chain,
                    live_bytes: rs.live,
                    cum_bytes: rs.cum,
                    allocs: rs.allocs,
                    frees: rs.frees,
                });
            }
        }
    }

    let gpu_memory = read_gpu_memory_sample(&format!("{path}.gpu"), pid, finished, cache);

    Some(mpidbg_protocol::HeapSampleWire {
        live_bytes,
        peak_bytes,
        allocs,
        frees,
        finished,
        cum_alloc_bytes,
        cum_free_bytes,
        rss_bytes,
        top_sites,
        attached_after_start,
        gpu_memory,
        total_sites,
    })
}

/// Reads `${MPIDBG_HEAP_PREFIX}<pid>.gpu` (`struct mpidbg_gpu_stats`, `WI-082`) and symbolizes
/// host allocation call sites for CUDA / HIP device allocations.
fn read_gpu_memory_sample(
    gpu_path: &str,
    pid: u32,
    finished: bool,
    cache: &NodeSymbolCache,
) -> Option<mpidbg_protocol::GpuMemorySampleWire> {
    const GPU_MAGIC: u64 = 0x4d50_4442_4750_554d; // "MPDBGPUM"
    const HDR_BYTES: usize = 64;
    const MAX_DEVS: usize = 16;
    const DEV_BYTES: usize = 64;
    const SITE_BYTES: usize = 120;
    const SITES_OFF: usize = HDR_BYTES + MAX_DEVS * DEV_BYTES;

    let bytes = read_own_file(gpu_path, HEAP_SIDE_FILE_MAX)?;
    if bytes.len() < SITES_OFF {
        return None;
    }
    let w = |off: usize| u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap());
    let u32_at = |off: usize| u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
    if w(0) != GPU_MAGIC {
        return None;
    }
    let backend_bits = w(24);
    let backend = match backend_bits & 3 {
        1 => "CUDA".to_string(),
        2 => "HIP".to_string(),
        3 => "CUDA+HIP".to_string(),
        _ => "GPU".to_string(),
    };
    let dev_count = (w(32) as usize).min(MAX_DEVS);
    let total_live_bytes = w(48);
    let total_peak_bytes = w(56);

    let mut devices = Vec::new();
    for d in 0..dev_count {
        let off = HDR_BYTES + d * DEV_BYTES;
        let allocs = w(off + 32);
        let frees = w(off + 40);
        let live_bytes = w(off);
        let peak_bytes = w(off + 8);
        if allocs == 0 && frees == 0 && live_bytes == 0 && peak_bytes == 0 {
            continue;
        }
        devices.push(mpidbg_protocol::GpuDeviceUsageWire {
            device_id: d as u32,
            live_bytes,
            peak_bytes,
            cum_alloc_bytes: w(off + 16),
            cum_free_bytes: w(off + 24),
            allocs,
            frees,
            managed_live_bytes: w(off + 48),
            pinned_live_bytes: w(off + 56),
        });
    }

    let max_sites = (bytes.len() - SITES_OFF) / SITE_BYTES;
    struct RawGpuSite {
        device_id: u32,
        alloc_kind: u32,
        live: u64,
        cum: u64,
        allocs: u64,
        frees: u64,
        pcs: Vec<u64>,
    }
    let mut raw_sites: Vec<RawGpuSite> = Vec::new();
    for i in 0..max_sites {
        let off = SITES_OFF + i * SITE_BYTES;
        if w(off) == 0 {
            continue;
        }
        let live = w(off + 8);
        let cum = w(off + 16);
        if live == 0 && cum == 0 {
            continue;
        }
        let allocs = w(off + 24);
        let frees = w(off + 32);
        let device_id = u32_at(off + 40);
        let alloc_kind = u32_at(off + 44);
        let depth = (u32_at(off + 48) as usize).min(8);
        let mut pcs = Vec::with_capacity(depth);
        for k in 0..depth {
            let pc = w(off + 56 + k * 8);
            if pc > 0x1000 {
                pcs.push(pc);
            }
        }
        if !pcs.is_empty() {
            raw_sites.push(RawGpuSite {
                device_id,
                alloc_kind,
                live,
                cum,
                allocs,
                frees,
                pcs,
            });
        }
    }
    raw_sites.sort_by(|a, b| b.live.cmp(&a.live).then_with(|| b.cum.cmp(&a.cum)));

    let base_path = gpu_path.strip_suffix(".gpu").unwrap_or(gpu_path);
    let maps = if finished {
        read_own_text(format!("{base_path}.maps"), HEAP_SIDE_FILE_MAX)
            .map(|text| mpidbg_unwind::ProcMaps::parse_str(&text))
    } else {
        mpidbg_unwind::ProcMaps::from_pid(pid).ok().or_else(|| {
            read_own_text(format!("{base_path}.maps"), HEAP_SIDE_FILE_MAX)
                .map(|text| mpidbg_unwind::ProcMaps::parse_str(&text))
        })
    };

    let mut top_sites = Vec::new();
    let total_sites: u32 = raw_sites.len().min(u32::MAX as usize) as u32;
    for rs in raw_sites.into_iter().take(24) {
        let chain: Vec<String> = rs
            .pcs
            .iter()
            .filter_map(|&pc| format_site_frame(pc, maps.as_ref(), cache))
            .collect();
        let location = chain
            .first()
            .cloned()
            .unwrap_or_else(|| format!("0x{:x}", rs.pcs[0]));
        let alloc_kind = match rs.alloc_kind {
            1 => "managed",
            2 => "pinned",
            _ => "device",
        }
        .to_string();
        top_sites.push(mpidbg_protocol::GpuSiteWire {
            device_id: rs.device_id,
            alloc_kind,
            location,
            call_chain: chain,
            live_bytes: rs.live,
            cum_bytes: rs.cum,
            allocs: rs.allocs,
            frees: rs.frees,
        });
    }

    if devices.is_empty() && top_sites.is_empty() && total_peak_bytes == 0 {
        return None;
    }
    Some(mpidbg_protocol::GpuMemorySampleWire {
        backend,
        total_live_bytes,
        total_peak_bytes,
        devices,
        top_sites,
        total_sites,
    })
}

/// Matched allocation/quarantine record from `${MPIDBG_HEAP_PREFIX}<pid>.blocks` (`WI-079`, `WI-080`).
struct MatchedBlock {
    user_addr: u64,
    req_size: u64,
    state: u32,
    in_user_range: bool,
    offset: i64,
    alloc_stack: Vec<String>,
    free_stack: Vec<String>,
}

fn symbolize_pc_list(
    pcs: &[u64],
    maps: Option<&mpidbg_unwind::ProcMaps>,
    cache: &NodeSymbolCache,
) -> Vec<String> {
    pcs.iter()
        .copied()
        .filter(|&pc| pc > 0x1000)
        .filter_map(|pc| format_site_frame(pc, maps, cache))
        .collect()
}

/// Scans `${prefix}${pid}.blocks` for the newest record matching `addr` (either inside
/// `[user_addr, user_addr + req_size)` or inside `[guard_lo, guard_hi)`).
fn lookup_block_for_addr(
    prefix: &str,
    pid: u32,
    addr: u64,
    maps: Option<&mpidbg_unwind::ProcMaps>,
    cache: &NodeSymbolCache,
) -> Option<MatchedBlock> {
    const MAGIC: u64 = 0x4d50_4442_424c_4b53; // "MPDBBLKS"
    const HDR_BYTES: usize = 32;
    const REC_BYTES: usize = 144;

    let bytes = read_own_file(format!("{prefix}{pid}.blocks"), HEAP_SIDE_FILE_MAX)?;
    if bytes.len() < HDR_BYTES + REC_BYTES {
        return None;
    }
    let w = |off: usize| u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap());
    let u32_at = |off: usize| u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
    if w(0) != MAGIC {
        return None;
    }
    let cap = ((bytes.len() - HDR_BYTES) / REC_BYTES).min(w(16) as usize);

    struct RawMatchedBlock {
        user_addr: u64,
        req_size: u64,
        state: u32,
        in_user_range: bool,
        offset: i64,
        apcs: Vec<u64>,
        fpcs: Vec<u64>,
    }
    let mut best_seq = 0u32;
    let mut best: Option<RawMatchedBlock> = None;
    for i in 0..cap {
        let off = HDR_BYTES + i * REC_BYTES;
        let state = u32_at(off + 32);
        if state == 0 {
            continue;
        }
        let user_addr = w(off);
        let req_size = w(off + 8);
        let guard_lo = w(off + 16);
        let guard_hi = w(off + 24);
        let seq = u32_at(off + 44);
        let end = user_addr.saturating_add(req_size.max(1));
        let in_user = addr >= user_addr && addr < end;
        let in_guard = !in_user && guard_lo > 0 && addr >= guard_lo && addr < guard_hi;
        if !in_user && !in_guard {
            continue;
        }
        let is_live = matches!(state, 1 | 3 | 4 | 6);
        let prev_live = best
            .as_ref()
            .is_some_and(|b| matches!(b.state, 1 | 3 | 4 | 6));
        let better = match &best {
            None => true,
            Some(_) if is_live && !prev_live => true,
            Some(_) if !is_live && prev_live => false,
            Some(_) => seq >= best_seq,
        };
        if better {
            let adepth = (u32_at(off + 36) as usize).min(6);
            let fdepth = (u32_at(off + 40) as usize).min(6);
            let mut apcs = Vec::with_capacity(adepth);
            for k in 0..adepth {
                apcs.push(w(off + 48 + k * 8));
            }
            let mut fpcs = Vec::with_capacity(fdepth);
            for k in 0..fdepth {
                fpcs.push(w(off + 96 + k * 8));
            }
            let byte_off = (addr as i128 - user_addr as i128) as i64;
            best_seq = seq;
            best = Some(RawMatchedBlock {
                user_addr,
                req_size,
                state,
                in_user_range: in_user,
                offset: byte_off,
                apcs,
                fpcs,
            });
        }
    }
    let b = best?;
    Some(MatchedBlock {
        user_addr: b.user_addr,
        req_size: b.req_size,
        state: b.state,
        in_user_range: b.in_user_range,
        offset: b.offset,
        alloc_stack: symbolize_pc_list(&b.apcs, maps, cache),
        free_stack: symbolize_pc_list(&b.fpcs, maps, cache),
    })
}

/// Parses `/tmp/mpidbg-heaperr-<pid>.info` written by `heap_tracker.c` right before `SIGSTOP` (`WI-079`).
fn read_heap_error_file(
    pid: u32,
    cache: &NodeSymbolCache,
) -> Option<(StopReason, Option<StackFrameWire>)> {
    let path = PathBuf::from(format!("/tmp/mpidbg-heaperr-{pid}.info"));
    let text = read_own_text(&path, HEAP_ERR_FILE_MAX)?;
    let _ = fs::remove_file(&path);

    let mut kind = String::from("HEAP_ERROR");
    let mut bad_addr = 0u64;
    let mut block_addr = 0u64;
    let mut block_size = 0u64;
    let mut offset = 0i64;
    let mut detect_pcs = Vec::new();
    let mut alloc_pcs = Vec::new();
    let mut free_pcs = Vec::new();

    let parse_pcs = |s: &str| -> Vec<u64> {
        s.split(',')
            .filter_map(|tok| {
                let t = tok.trim().trim_start_matches("0x");
                (!t.is_empty()).then(|| u64::from_str_radix(t, 16).ok())?
            })
            .collect()
    };

    for line in text.lines() {
        if let Some(v) = line.strip_prefix("kind=") {
            kind = v.trim().to_string();
        } else if let Some(v) = line.strip_prefix("bad_addr=") {
            bad_addr = u64::from_str_radix(v.trim().trim_start_matches("0x"), 16).unwrap_or(0);
        } else if let Some(v) = line.strip_prefix("block_addr=") {
            block_addr = u64::from_str_radix(v.trim().trim_start_matches("0x"), 16).unwrap_or(0);
        } else if let Some(v) = line.strip_prefix("block_size=") {
            block_size = v.trim().parse().unwrap_or(0);
        } else if let Some(v) = line.strip_prefix("offset=") {
            offset = v.trim().parse().unwrap_or(0);
        } else if let Some(v) = line.strip_prefix("detect_pcs=") {
            detect_pcs = parse_pcs(v);
        } else if let Some(v) = line.strip_prefix("alloc_pcs=") {
            alloc_pcs = parse_pcs(v);
        } else if let Some(v) = line.strip_prefix("free_pcs=") {
            free_pcs = parse_pcs(v);
        }
    }

    let maps = mpidbg_unwind::ProcMaps::from_pid(pid).ok();
    let detect_stack = symbolize_pc_list(&detect_pcs, maps.as_ref(), cache);
    let alloc_stack = symbolize_pc_list(&alloc_pcs, maps.as_ref(), cache);
    let free_stack = symbolize_pc_list(&free_pcs, maps.as_ref(), cache);

    let summary = if block_addr != 0 {
        format!(
            "{kind} at 0x{bad_addr:x} (offset {offset:+} of {block_size}-byte block at 0x{block_addr:x})"
        )
    } else {
        format!("{kind} at 0x{bad_addr:x} (not a valid heap allocation)")
    };

    let top_frame = detect_pcs
        .first()
        .copied()
        .and_then(|pc| mpidbg_unwind::symbolize_process_pc(pid, pc, cache));

    Some((
        StopReason::HeapError {
            kind,
            summary,
            alloc_stack,
            free_stack,
            detect_stack,
        },
        top_frame,
    ))
}

/// Checks whether a `SIGSEGV`/`SIGBUS` caught by `crash_guard` hit a `--heap-check` guard page or
/// `free-protect` quarantined block, upgrading it to `StopReason::HeapError` with alloc/free stacks (`WI-079`).
fn maybe_upgrade_sigsegv_to_heap_error(
    prefix: &str,
    pid: u32,
    sig_name: &str,
    meaning: &str,
    top_frame: Option<&StackFrameWire>,
    cache: &NodeSymbolCache,
) -> Option<StopReason> {
    if sig_name != "SIGSEGV" && sig_name != "SIGBUS" {
        return None;
    }
    let addr_hex = meaning
        .split("addr=")
        .nth(1)?
        .split([',', ')', ' '])
        .next()?
        .trim()
        .trim_start_matches("0x");
    let fault_addr = u64::from_str_radix(addr_hex, 16).ok()?;
    if fault_addr < 0x1000 {
        return None;
    }
    let maps = mpidbg_unwind::ProcMaps::from_pid(pid).ok();
    let blk = lookup_block_for_addr(prefix, pid, fault_addr, maps.as_ref(), cache)?;
    // state: 3=live_guard_after, 4=live_guard_before, 5=freed_protected, 2=freed
    let kind = if blk.state == 5 || (blk.state == 2 && blk.in_user_range) {
        "FREE_PROTECT_UAF"
    } else if !blk.in_user_range && blk.offset < 0 {
        "GUARD_PAGE_UNDERFLOW"
    } else if !blk.in_user_range {
        "GUARD_PAGE_OVERFLOW"
    } else {
        return None;
    };
    let summary = format!(
        "{kind} ({sig_name}) at 0x{fault_addr:x} (offset {:+} of {}-byte block at 0x{:x})",
        blk.offset, blk.req_size, blk.user_addr
    );
    let detect_stack = top_frame
        .map(|f| {
            let loc = match (&f.file, f.line) {
                (Some(fl), Some(ln)) => format!("{} ({fl}:{ln})", f.func),
                _ => f.func.clone(),
            };
            vec![loc]
        })
        .unwrap_or_default();
    Some(StopReason::HeapError {
        kind: kind.into(),
        summary,
        alloc_stack: blk.alloc_stack,
        free_stack: blk.free_stack,
        detect_stack,
    })
}

/// Evaluates a GDB inferior function call (`dlopen`, `mpidbg_heap_attach_init`) with a hard
/// timeout and unwind recovery (`WI-105`). If a rank was stopped holding a glibc malloc/loader
/// lock and the inferior call deadlocks, `SIGINT` interrupts it and GDB unwinds the dummy frame
/// (`set unwindonsignal on`); if GDB itself remains unresponsive, the wedged session is dropped
/// so subsequent commands re-attach cleanly.
async fn evaluate_inferior_call_with_timeout(
    mgr: &Arc<NodeRankManager>,
    rank: u32,
    g: &Arc<GdbSession>,
    pid: u32,
    expr: &str,
    limit: Duration,
) -> Result<String, String> {
    let _ = g.raw_cmd("-gdb-set unwindonsignal on").await;
    match tokio::time::timeout(limit, g.evaluate_expression(expr)).await {
        Ok(Ok(v)) => Ok(v),
        Ok(Err(e)) => Err(format!("{e}")),
        Err(_) => {
            if pid > 0 {
                let _ = g.interrupt(Some(pid));
            }
            let _ =
                tokio::time::timeout(Duration::from_secs(2), g.raw_cmd("-exec-interrupt")).await;
            // Verify GDB recovered to a responsive prompt; if still wedged, drop the handle so the
            // next command can re-attach cleanly instead of blocking forever.
            if tokio::time::timeout(Duration::from_secs(2), g.raw_cmd("-gdb-version"))
                .await
                .is_err()
            {
                let mut guard = mgr.ranks.lock().await;
                if let Some(m) = guard.get_mut(&rank) {
                    m.gdb = None;
                }
            }
            Err(format!(
                "inferior call timed out after {}s (rank may be stopped inside malloc/dynamic loader); interrupted and recovered",
                limit.as_secs()
            ))
        }
    }
}

/// Parses a pointer address from GDB's `-data-evaluate-expression` output (decimal or `0x...` hex).
fn parse_gdb_pointer_addr(val: &str) -> Option<u64> {
    let t = val.trim();
    if let Ok(n) = t.parse::<u64>() {
        return Some(n);
    }
    if let Some(pos) = t.find("0x") {
        let hex: String = t[pos + 2..]
            .chars()
            .take_while(|c| c.is_ascii_hexdigit())
            .collect();
        if !hex.is_empty() {
            return u64::from_str_radix(&hex, 16).ok();
        }
    }
    None
}

/// Classifies `addr` in `pid` into `null`, `live heap`, `freed heap`, `fencepost`, `stack`,
/// `global`, `mapped file`, `gpu`, `heap (untracked)`, or `unmapped` (`WI-080`).
fn classify_pointer_for_pid(
    prefix: Option<&str>,
    pid: u32,
    expr: &str,
    addr: u64,
    cache: &NodeSymbolCache,
) -> mpidbg_protocol::PointerInfoWire {
    use mpidbg_protocol::PointerInfoWire;

    if addr == 0 {
        return PointerInfoWire {
            expr: expr.to_string(),
            addr: 0,
            kind: "null".into(),
            dangling: false,
            block_addr: None,
            block_size: None,
            offset: None,
            detail: "NULL pointer".into(),
            alloc_stack: Vec::new(),
            free_stack: Vec::new(),
        };
    }

    let maps = mpidbg_unwind::ProcMaps::from_pid(pid).ok();
    if let Some(pref) = prefix {
        if let Some(blk) = lookup_block_for_addr(pref, pid, addr, maps.as_ref(), cache) {
            let (kind, dangling, detail) = if !blk.in_user_range {
                let side = if blk.offset < 0 { "before" } else { "after" };
                (
                    "fencepost".to_string(),
                    true,
                    format!(
                        "fencepost/guard zone ({:+} B {side} {}-byte block at 0x{:x})",
                        blk.offset, blk.req_size, blk.user_addr
                    ),
                )
            } else if blk.state == 6 {
                (
                    "gpu".to_string(),
                    false,
                    format!(
                        "offset {:+} of live GPU {}-byte allocation at 0x{:x}",
                        blk.offset, blk.req_size, blk.user_addr
                    ),
                )
            } else if blk.state == 7 {
                (
                    "gpu (freed)".to_string(),
                    true,
                    format!(
                        "offset {:+} of freed GPU {}-byte allocation at 0x{:x}",
                        blk.offset, blk.req_size, blk.user_addr
                    ),
                )
            } else if blk.state == 2 || blk.state == 5 {
                let prot = if blk.state == 5 {
                    " [free-protected]"
                } else {
                    ""
                };
                (
                    "freed heap".to_string(),
                    true,
                    format!(
                        "offset {:+} of freed {}-byte block at 0x{:x}{prot}",
                        blk.offset, blk.req_size, blk.user_addr
                    ),
                )
            } else {
                (
                    "live heap".to_string(),
                    false,
                    format!(
                        "offset {:+} of live {}-byte block at 0x{:x}",
                        blk.offset, blk.req_size, blk.user_addr
                    ),
                )
            };
            return PointerInfoWire {
                expr: expr.to_string(),
                addr,
                kind,
                dangling,
                block_addr: Some(blk.user_addr),
                block_size: Some(blk.req_size),
                offset: Some(blk.offset),
                detail,
                alloc_stack: blk.alloc_stack,
                free_stack: blk.free_stack,
            };
        }
    }

    // Fall back to raw `/proc/<pid>/maps` classification (stack, heap, global, mapped file, anonymous, GPU).
    if let Ok(raw_maps) = fs::read_to_string(format!("/proc/{pid}/maps")) {
        let mut prev_seg: Option<(u64, u64, String, String)> = None;
        for line in raw_maps.lines() {
            let mut parts = line.split_whitespace();
            let Some(range) = parts.next() else { continue };
            let Some(perms) = parts.next() else { continue };
            let Some(off_str) = parts.next() else {
                continue;
            };
            let _dev = parts.next();
            let _ino = parts.next();
            let label = parts.collect::<Vec<_>>().join(" ");
            let Some((s_hex, e_hex)) = range.split_once('-') else {
                continue;
            };
            let (Ok(start), Ok(end)) = (
                u64::from_str_radix(s_hex, 16),
                u64::from_str_radix(e_hex, 16),
            ) else {
                continue;
            };
            if addr < start || addr >= end {
                prev_seg = Some((start, end, perms.to_string(), label));
                continue;
            }
            let file_off = u64::from_str_radix(off_str, 16).unwrap_or(0);
            let rel_off = addr - start;

            if label.starts_with("[stack") {
                return PointerInfoWire {
                    expr: expr.to_string(),
                    addr,
                    kind: "stack".into(),
                    dangling: false,
                    block_addr: Some(start),
                    block_size: Some(end - start),
                    offset: Some((end - addr) as i64),
                    detail: format!("{label} ({} B below stack top)", end - addr),
                    alloc_stack: Vec::new(),
                    free_stack: Vec::new(),
                };
            }
            if label == "[heap]" {
                // On non-PIE binaries Linux may merge the executable's anonymous `.bss` tail into
                // the adjacent `[heap]` VMA; check the preceding file-backed segment's ELF PT_LOAD
                // `mem_size` so static/BSS globals are classified as `global`, not `heap (untracked)`.
                if let Some((p_start, p_end, _, ref p_label)) = prev_seg {
                    if p_end == start && p_label.starts_with('/') && perms.starts_with("rw") {
                        if let Some(m) = maps.as_ref() {
                            if let Some((reg, mod_path)) = m.module_path_for(p_start) {
                                if let Ok(elf) = cache.get_or_load(mod_path) {
                                    let base_svma = elf.vaddr_to_svma(p_start, reg);
                                    let svma =
                                        base_svma.saturating_add(addr.saturating_sub(p_start));
                                    if elf.is_bss_svma(svma) {
                                        let clean_prev =
                                            p_label.strip_suffix(" (deleted)").unwrap_or(p_label);
                                        let base_name =
                                            clean_prev.rsplit('/').next().unwrap_or(clean_prev);
                                        let detail = match elf.lookup_symtab(svma) {
                                            Some(sym)
                                                if sym != "_end"
                                                    && sym != "__end__"
                                                    && sym != "end" =>
                                            {
                                                format!(
                                                    "BSS symbol `{sym}` in {base_name} [{perms}]"
                                                )
                                            }
                                            _ => format!(
                                                "BSS / static data in {base_name} [{perms}] (+0x{rel_off:x})"
                                            ),
                                        };
                                        return PointerInfoWire {
                                            expr: expr.to_string(),
                                            addr,
                                            kind: "global".into(),
                                            dangling: false,
                                            block_addr: Some(start),
                                            block_size: Some(end - start),
                                            offset: Some(rel_off as i64),
                                            detail,
                                            alloc_stack: Vec::new(),
                                            free_stack: Vec::new(),
                                        };
                                    }
                                }
                            }
                        }
                    }
                }
                return PointerInfoWire {
                    expr: expr.to_string(),
                    addr,
                    kind: "heap (untracked)".into(),
                    dangling: false,
                    block_addr: Some(start),
                    block_size: Some(end - start),
                    offset: Some(rel_off as i64),
                    detail: "in [heap] (launch with --heap or --heap-check for block bounds & alloc/free stacks)".into(),
                    alloc_stack: Vec::new(),
                    free_stack: Vec::new(),
                };
            }
            let lower = label.to_ascii_lowercase();
            if lower.contains("/dev/nvidia")
                || lower.contains("/dev/kfd")
                || lower.contains("nvidia-uvm")
                || lower.contains("amdkfd")
            {
                return PointerInfoWire {
                    expr: expr.to_string(),
                    addr,
                    kind: "gpu".into(),
                    dangling: false,
                    block_addr: Some(start),
                    block_size: Some(end - start),
                    offset: Some(rel_off as i64),
                    detail: format!("GPU device mapping `{label}` [{perms}] (+0x{rel_off:x})"),
                    alloc_stack: Vec::new(),
                    free_stack: Vec::new(),
                };
            }
            if label.starts_with('/') {
                let clean = label.strip_suffix(" (deleted)").unwrap_or(&label);
                let base_name = clean.rsplit('/').next().unwrap_or(clean);
                // Check if address resolves to a global symbol inside the ELF module.
                if let Some(m) = maps.as_ref() {
                    if let Some((reg, mod_path)) = m.module_path_for(addr) {
                        if let Ok(elf) = cache.get_or_load(mod_path) {
                            let svma = elf.vaddr_to_svma(addr, reg);
                            if let Some(sym) = elf.lookup_symtab(svma) {
                                return PointerInfoWire {
                                    expr: expr.to_string(),
                                    addr,
                                    kind: "global".into(),
                                    dangling: false,
                                    block_addr: Some(start),
                                    block_size: Some(end - start),
                                    offset: Some(rel_off as i64),
                                    detail: format!("symbol `{sym}` in {base_name} [{perms}]"),
                                    alloc_stack: Vec::new(),
                                    free_stack: Vec::new(),
                                };
                            }
                        }
                    }
                }
                return PointerInfoWire {
                    expr: expr.to_string(),
                    addr,
                    kind: "mapped file".into(),
                    dangling: false,
                    block_addr: Some(start),
                    block_size: Some(end - start),
                    offset: Some((file_off + rel_off) as i64),
                    detail: format!("{base_name} +0x{:x} [{perms}]", file_off + rel_off),
                    alloc_stack: Vec::new(),
                    free_stack: Vec::new(),
                };
            }
            // Anonymous mapping: distinguish guard pages, ELF `.bss` extensions (large static /
            // Fortran module arrays), guarded thread stacks (OpenMP/pthreads), and general anon mmaps (`BUG-027`).
            if perms == "---p" {
                return PointerInfoWire {
                    expr: expr.to_string(),
                    addr,
                    kind: "fencepost".into(),
                    dangling: true,
                    block_addr: Some(start),
                    block_size: Some(end - start),
                    offset: Some(rel_off as i64),
                    detail: format!(
                        "anonymous guard page [{perms}] (size {} B, +0x{rel_off:x})",
                        end - start
                    ),
                    alloc_stack: Vec::new(),
                    free_stack: Vec::new(),
                };
            }
            if let Some((p_start, p_end, ref p_perms, ref p_label)) = prev_seg {
                if p_end == start && p_label.starts_with('/') && perms.starts_with("rw") {
                    let clean_prev = p_label.strip_suffix(" (deleted)").unwrap_or(p_label);
                    let base_name = clean_prev.rsplit('/').next().unwrap_or(clean_prev);
                    if let Some(m) = maps.as_ref() {
                        if let Some((reg, mod_path)) = m.module_path_for(p_start) {
                            if let Ok(elf) = cache.get_or_load(mod_path) {
                                let base_svma = elf.vaddr_to_svma(p_start, reg);
                                let svma = base_svma.saturating_add(addr.saturating_sub(p_start));
                                if let Some(sym) = elf.lookup_symtab(svma) {
                                    return PointerInfoWire {
                                        expr: expr.to_string(),
                                        addr,
                                        kind: "global".into(),
                                        dangling: false,
                                        block_addr: Some(start),
                                        block_size: Some(end - start),
                                        offset: Some(rel_off as i64),
                                        detail: format!(
                                            "BSS symbol `{sym}` in {base_name} [{perms}]"
                                        ),
                                        alloc_stack: Vec::new(),
                                        free_stack: Vec::new(),
                                    };
                                }
                            }
                        }
                    }
                    return PointerInfoWire {
                        expr: expr.to_string(),
                        addr,
                        kind: "anonymous".into(),
                        dangling: false,
                        block_addr: Some(start),
                        block_size: Some(end - start),
                        offset: Some(rel_off as i64),
                        detail: format!(
                            "anonymous BSS/data mapping adjacent to {base_name} [{perms}] (size {} B, +0x{rel_off:x})",
                            end - start
                        ),
                        alloc_stack: Vec::new(),
                        free_stack: Vec::new(),
                    };
                }
                if p_end == start && p_perms == "---p" && perms.starts_with("rw") {
                    return PointerInfoWire {
                        expr: expr.to_string(),
                        addr,
                        kind: "anonymous".into(),
                        dangling: false,
                        block_addr: Some(start),
                        block_size: Some(end - start),
                        offset: Some(rel_off as i64),
                        detail: format!(
                            "anonymous mapping (guarded / thread stack) [{perms}] (size {} B, +0x{rel_off:x})",
                            end - start
                        ),
                        alloc_stack: Vec::new(),
                        free_stack: Vec::new(),
                    };
                }
            }
            return PointerInfoWire {
                expr: expr.to_string(),
                addr,
                kind: "anonymous".into(),
                dangling: false,
                block_addr: Some(start),
                block_size: Some(end - start),
                offset: Some(rel_off as i64),
                detail: format!(
                    "anonymous mapping [{perms}] (size {} B, +0x{rel_off:x})",
                    end - start
                ),
                alloc_stack: Vec::new(),
                free_stack: Vec::new(),
            };
        }
    }

    PointerInfoWire {
        expr: expr.to_string(),
        addr,
        kind: "unmapped".into(),
        dangling: true,
        block_addr: None,
        block_size: None,
        offset: None,
        detail: format!("0x{addr:x} is not in any mapped region (wild/dangling pointer)"),
        alloc_stack: Vec::new(),
        free_stack: Vec::new(),
    }
}

/// Thread ids of `pid` (main thread first).
fn list_task_ids(pid: u32) -> Vec<u32> {
    let mut tids: Vec<u32> = fs::read_dir(format!("/proc/{pid}/task"))
        .map(|rd| {
            rd.flatten()
                .filter_map(|e| e.file_name().to_string_lossy().parse::<u32>().ok())
                .collect()
        })
        .unwrap_or_default();
    tids.sort_by_key(|&t| (t != pid, t));
    if tids.is_empty() {
        tids.push(pid);
    }
    tids
}

/// Classifies sampled threads and builds the per-rank payload (`StackTrace` for main-only scope).
/// GDB threads of one rank matching `sel`: `(gdb id, lwp-or-0, name, frames)`. Frames are only
/// fetched when needed (OpenMP classification, or `want_frames` for stack requests).
async fn select_threads(
    g: &GdbSession,
    pid: u32,
    sel: ThreadSel,
    depth: u32,
    want_frames: bool,
) -> Result<Vec<(String, u32, String, Vec<StackFrameWire>)>, String> {
    // `-stack-list-frames --thread N` leaves N selected, and `next`/`step`/`finish` act on the
    // selected thread: restore the user's thread (otherwise `next` runs in a runtime thread).
    let saved = if want_frames || sel == ThreadSel::OpenMp {
        g.current_thread_id().await
    } else {
        None
    };
    let r = select_threads_inner(g, pid, sel, depth, want_frames).await;
    if let Some(id) = saved {
        let _ = g.select_thread(&id).await;
    }
    r
}

async fn select_threads_inner(
    g: &GdbSession,
    pid: u32,
    sel: ThreadSel,
    depth: u32,
    want_frames: bool,
) -> Result<Vec<(String, u32, String, Vec<StackFrameWire>)>, String> {
    let list = g.thread_list().await.map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    for (id, lwp, name) in list {
        let is_main = lwp == Some(pid) || (lwp.is_none() && id == "1");
        let keep_early = match sel {
            ThreadSel::Main => is_main,
            ThreadSel::Gdb(n) => id == n.to_string(),
            ThreadSel::OpenMp => !is_main,
        };
        if !keep_early {
            continue;
        }
        let frames = if want_frames || sel == ThreadSel::OpenMp {
            g.stack_list_frames_thread(&id, 0, depth.saturating_sub(1))
                .await
                .map_err(|e| e.to_string())?
        } else {
            Vec::new()
        };
        if sel == ThreadSel::OpenMp
            && mpidbg_core::classify_thread(false, &name, &frames) != ThreadKind::OpenMp
        {
            continue;
        }
        out.push((
            id,
            lwp.unwrap_or(if is_main { pid } else { 0 }),
            name,
            frames,
        ));
    }
    if out.is_empty() {
        return Err(format!("no `.{sel}` thread in this rank"));
    }
    Ok(out)
}

/// Joins per-thread results: identical values collapse, differing ones read `t1=a, t3=b`.
fn join_thread_values(per_thread: Vec<(String, String)>) -> String {
    let first = per_thread
        .first()
        .map(|(_, v)| v.clone())
        .unwrap_or_default();
    if per_thread.iter().all(|(_, v)| *v == first) {
        first
    } else {
        per_thread
            .iter()
            .map(|(id, v)| format!("t{id}={v}"))
            .collect::<Vec<_>>()
            .join(", ")
    }
}

/// `@[0-3].omp print x` / `locals` / `bt` (`WI-027`): runs the request on the selected GDB
/// threads of every rank, then restores GDB's previously selected thread.
async fn on_threads(
    mgr: &Arc<NodeRankManager>,
    ranks: Vec<u32>,
    sel: ThreadSel,
    inner: DownstreamCmd,
) -> Vec<(RankSet, AggregatedPayload)> {
    let mut out = Vec::new();
    for r in ranks {
        let single = RankSet::singleton(r);
        let err = |m: String| (single.clone(), AggregatedPayload::Error { message: m });
        let g = match mgr.ensure_gdb_for_rank(r).await {
            Ok(g) => g,
            Err(e) => {
                out.push(err(format!("{e:#}")));
                continue;
            }
        };
        let pid = mgr.ranks.lock().await.get(&r).map(|m| m.pid).unwrap_or(0);
        let depth = match &inner {
            DownstreamCmd::FetchStacks { max_depth, .. } => *max_depth,
            _ => 24,
        };
        let want_frames = matches!(inner, DownstreamCmd::FetchStacks { .. });
        let threads = match select_threads(&g, pid, sel, depth, want_frames).await {
            Ok(t) => t,
            Err(m) => {
                out.push(err(m));
                continue;
            }
        };
        match &inner {
            DownstreamCmd::FetchStacks { .. } => {
                let per_thread: Vec<_> = threads
                    .into_iter()
                    .map(|(_, lwp, name, mut frames)| {
                        for f in frames.iter_mut() {
                            f.func = mpidbg_unwind::demangle_symbol(&f.func);
                        }
                        (lwp, name, frames)
                    })
                    .collect();
                out.push((
                    single,
                    thread_stacks_payload(pid, per_thread, ThreadScope::All),
                ));
            }
            DownstreamCmd::EvaluateExpr { .. } | DownstreamCmd::ListLocals => {
                let saved = g.current_thread_id().await;
                let mut values: Vec<(String, Result<Vec<LocalVarWire>, String>)> = Vec::new();
                let mut evals: Vec<(String, String)> = Vec::new();
                let mut eval_err: Option<String> = None;
                for (id, _, _, _) in &threads {
                    if let Err(e) = g.select_thread(id).await {
                        eval_err = Some(e.to_string());
                        break;
                    }
                    match &inner {
                        DownstreamCmd::EvaluateExpr { expr } => {
                            match g.evaluate_expression_compat(expr).await {
                                Ok(v) => evals.push((id.clone(), v)),
                                Err(e) => eval_err = Some(e.to_string()),
                            }
                        }
                        _ => match g.stack_list_variables().await {
                            Ok(vars) => values.push((
                                id.clone(),
                                Ok(vars
                                    .into_iter()
                                    .map(|v| LocalVarWire {
                                        name: v.name,
                                        var_type: v.var_type,
                                        value: v.value,
                                        is_arg: v.is_arg,
                                    })
                                    .collect()),
                            )),
                            Err(e) => eval_err = Some(e.to_string()),
                        },
                    }
                }
                if let Some(id) = saved {
                    let _ = g.select_thread(&id).await;
                }
                if let Some(m) = eval_err {
                    out.push(err(m));
                    continue;
                }
                if let DownstreamCmd::EvaluateExpr { expr } = &inner {
                    out.push((
                        single,
                        AggregatedPayload::EvalResult {
                            expr: expr.clone(),
                            value: join_thread_values(evals),
                        },
                    ));
                } else {
                    // Merge variables by name across threads (first thread's order and types).
                    let mut merged: Vec<LocalVarWire> = Vec::new();
                    let mut per_name: Vec<Vec<(String, String)>> = Vec::new();
                    for (id, vars) in &values {
                        for v in vars.as_ref().into_iter().flatten() {
                            let val = v.value.clone().unwrap_or_default();
                            match merged.iter().position(|m| m.name == v.name) {
                                Some(i) => per_name[i].push((id.clone(), val)),
                                None => {
                                    merged.push(v.clone());
                                    per_name.push(vec![(id.clone(), val)]);
                                }
                            }
                        }
                    }
                    for (m, vals) in merged.iter_mut().zip(per_name) {
                        m.value = Some(join_thread_values(vals));
                    }
                    out.push((single, AggregatedPayload::LocalsList { vars: merged }));
                }
            }
            _ => out.push(err(
                "thread qualifier supports print, locals and bt only".into()
            )),
        }
    }
    out
}

/// `(kernel thread id, thread name, frames)` of each sampled thread of a rank.
type ThreadFrames = Vec<(u32, String, Vec<StackFrameWire>)>;

/// The stacks of a rank that `g` holds stopped, with the user's thread and frame selection restored.
async fn gdb_thread_stacks(
    g: &GdbSession,
    pid: u32,
    max_depth: u32,
    threads: ThreadScope,
    sym_cache: &NodeSymbolCache,
) -> Result<ThreadFrames> {
    let last = max_depth.saturating_sub(1);
    // Stopped in device code (`WI-015`): the device stack *is* the rank's stack; listing host threads
    // would move cuda-gdb's focus (and rocgdb lists every wave as a thread), so report the focused
    // kernel's frames only.
    let on_device = g.flavor() != mpidbg_gdbmi::GdbFlavor::GnuGdb && g.gpu_focus().await.is_some();
    let list = if on_device || threads == ThreadScope::Main {
        Vec::new()
    } else {
        g.thread_list().await?
    };
    let mut per_thread: ThreadFrames = Vec::new();
    if list.is_empty() {
        let f = g.stack_list_frames(Some(0), Some(last)).await?;
        per_thread.push((pid, String::new(), f));
    } else {
        // `--thread N` leaves N selected; `next`/`step`/`finish` act on the selected thread, so put
        // the user's thread back afterwards.
        let saved_thread = g.current_thread_id().await;
        let saved_frame = g.stack_info_frame().await.ok().map(|f| f.level);
        for (id, lwp, name) in list {
            if let Ok(f) = g.stack_list_frames_thread(&id, 0, last).await {
                // GDB thread 1 is the leader when the LWP is unknown.
                let tid = lwp.unwrap_or(if id == "1" { pid } else { 0 });
                per_thread.push((tid, name, f));
            }
        }
        if let Some(id) = saved_thread {
            let _ = g.select_thread(&id).await;
        }
        if let Some(lvl) = saved_frame {
            let _ = g.stack_select_frame(lvl).await;
        }
    }
    for (_, _, frames) in &mut per_thread {
        for f in frames.iter_mut() {
            f.func = mpidbg_unwind::demangle_symbol(&f.func);
            if let Some(i) = f.func.find("<<<") {
                f.func.truncate(i);
            }
        }
        if !on_device && !frames.is_empty() {
            expand_missing_inlined_frames(pid, frames, sym_cache);
        }
    }
    Ok(per_thread)
}

/// Whether `crash_guard.so` left a marker for `pid`: the rank is stopping itself (after `MPI_Init`, on a
/// fault, or on a heap error) and the process monitor has not reported it yet.
fn has_stop_marker(pid: u32) -> bool {
    [
        format!("/tmp/mpidbg-init-{pid}"),
        format!("/tmp/mpidbg-crash-{pid}.info"),
        format!("/tmp/mpidbg-heaperr-{pid}.info"),
    ]
    .iter()
    .any(|p| std::path::Path::new(p).exists())
}

fn thread_stacks_payload(
    pid: u32,
    per_thread: Vec<(u32, String, Vec<StackFrameWire>)>,
    scope: ThreadScope,
) -> AggregatedPayload {
    let mut threads = Vec::new();
    for (tid, comm, mut raw) in per_thread {
        // CPython (`WI-021`): splice `.py` frames in place of the interpreter's eval frames.
        crate::pyframes::stitch(pid, tid, &mut raw);
        let (_, frames) = strip_crash_guard_frames(raw);
        if frames.is_empty() {
            continue;
        }
        let kind = mpidbg_core::classify_thread(tid == pid, &comm, &frames);
        if kind == ThreadKind::System && scope != ThreadScope::All {
            continue;
        }
        threads.push(ThreadStackWire { kind, frames });
    }
    if scope == ThreadScope::Main {
        let frames = threads
            .into_iter()
            .next()
            .map(|t| t.frames)
            .unwrap_or_default();
        return AggregatedPayload::StackTrace { frames };
    }
    // Deterministic order (main first) so identical ranks collapse in-tree.
    threads.sort_by(|a, b| {
        a.kind
            .cmp(&b.kind)
            .then_with(|| a.frames.len().cmp(&b.frames.len()))
    });
    AggregatedPayload::ThreadStacks { threads }
}

fn local_hostname() -> String {
    if let Ok(h) = std::env::var("SLURMD_NODENAME") {
        if !h.is_empty() {
            return h;
        }
    }
    let mut buf = [0u8; 256];
    let rc = unsafe { libc::gethostname(buf.as_mut_ptr() as *mut libc::c_char, buf.len()) };
    if rc == 0 {
        let len = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        return String::from_utf8_lossy(&buf[..len]).into_owned();
    }
    "localhost".into()
}

/// Runs the elected per-node daemon (`--node-daemon`) for `mpidbg run` wrapper launches.
pub async fn run_elected_node_daemon(
    coord_addr: SocketAddr,
    session_id: &str,
    auth_token: [u8; 32],
) -> Result<()> {
    use std::os::unix::io::AsRawFd;

    let sock_path = node_socket_path(session_id)?;
    let lock_path = node_lock_path(session_id)?;
    let _ = fs::remove_file(&sock_path);
    let unix_listener = UnixListener::bind(&sock_path)
        .with_context(|| format!("Failed binding {}", sock_path.display()))?;
    mpidbg_protocol::harden_unix_socket(&sock_path)
        .with_context(|| format!("Failed setting 0600 permissions on {}", sock_path.display()))?;

    let host = local_hostname();
    let my_ip = resolve_cluster_host_ip(&host);
    let mgr = NodeRankManager::new(vec![
        sock_path.clone(),
        lock_path,
        crate::rank_shim::sanitizer_dir(session_id),
    ]);
    let _ = mgr.session_id.set(session_id.to_string());

    let agent = TreeNodeAgent::connect(
        coord_addr,
        &my_ip,
        host,
        RankSet::empty(),
        Duration::from_millis(12),
        auth_token,
        Arc::new(ArcNodeRankManager(Arc::clone(&mgr))),
    )
    .await?;
    spawn_orphan_guard(&agent, Arc::clone(&mgr), false);
    mgr.set_agent(agent);

    loop {
        let Ok((stream, _)) = unix_listener.accept().await else {
            break;
        };
        if let Err(e) = mpidbg_protocol::verify_unix_peer_uid(stream.as_raw_fd()) {
            tracing::warn!("rejected node socket peer: {e}");
            continue;
        }
        let mgr_conn = Arc::clone(&mgr);
        tokio::spawn(async move {
            let (r, mut w) = stream.into_split();
            let mut reader = BufReader::new(r);
            let mut line = String::new();
            if reader.read_line(&mut line).await.is_ok() {
                let trimmed = line.trim();
                let is_rr = trimmed.starts_with("REGISTER_RR ");
                let mut parts = trimmed.splitn(if is_rr { 5 } else { 4 }, ' ');
                let verb = parts.next();
                if verb == Some("REGISTER_RR") {
                    // REGISTER_RR <rank> <pid> <port> <exe>: an `rr replay -s <port>` server (WI-022)
                    if let (Some(rk), Some(pid_s), Some(port_s), Some(exe_s)) =
                        (parts.next(), parts.next(), parts.next(), parts.next())
                    {
                        if let (Ok(rank), Ok(pid), Ok(port)) = (
                            rk.parse::<u32>(),
                            pid_s.parse::<u32>(),
                            port_s.parse::<u16>(),
                        ) {
                            let _ = w.write_all(b"GO\n").await;
                            let _ = w.flush().await;
                            drop(w);
                            mgr_conn
                                .register_replay_rank(rank, pid, PathBuf::from(exe_s), port)
                                .await;
                        }
                    }
                } else if verb == Some("REGISTER") {
                    if let (Some(rk_s), Some(pid_s), Some(exe_s)) =
                        (parts.next(), parts.next(), parts.next())
                    {
                        if let (Ok(rank), Ok(pid)) = (rk_s.parse::<u32>(), pid_s.parse::<u32>()) {
                            tracing::debug!(rank, pid, exe = exe_s, "REGISTER");
                            let exe_path = PathBuf::from(exe_s);
                            // Linux ptrace ownership is per-OS-thread (`current`), so `PTRACE_SEIZE`,
                            // `waitpid`, and `PTRACE_DETACH` MUST execute on the exact same OS thread!
                            let (seized_tx, seized_rx) = tokio::sync::oneshot::channel::<bool>();
                            let park_handle = tokio::task::spawn_blocking(move || -> Result<()> {
                                if let Err(e) = ptrace_seize_traceexec(pid) {
                                    let _ = seized_tx.send(false);
                                    return Err(e);
                                }
                                let _ = seized_tx.send(true);
                                wait_for_exec_and_park_sigstop(pid)
                            });
                            if seized_rx.await.unwrap_or(false) {
                                let _ = w.write_all(b"GO\n").await;
                                let _ = w.flush().await;
                                drop(w);
                                let parked = park_handle.await;
                                tracing::debug!(
                                    rank,
                                    pid,
                                    parked = ?parked.as_ref().map(|r| r.as_ref().map_err(|e| e.to_string())),
                                    state = ?read_proc_state_char(pid),
                                    "exec trap parked"
                                );
                                if matches!(parked, Ok(Ok(()))) {
                                    let _ = mgr_conn
                                        .register_stopped_rank(
                                            rank,
                                            pid,
                                            exe_path,
                                            StopReason::StartupHold,
                                        )
                                        .await;
                                }
                            }
                        }
                    }
                }
            }
        });
    }
    Ok(())
}

/// Runs the per-node attach daemon (`--attach-slurm-job <id>`) for `mpidbg attach --job <id>`.
pub async fn run_attach_slurm_node_daemon(
    coord_addr: SocketAddr,
    job_id: u64,
    auth_token: [u8; 32],
) -> Result<()> {
    run_attach_node_daemon(coord_addr, AttachJob::Slurm(job_id), auth_token).await
}

/// Which job's ranks a per-node attach daemon adopts.
pub enum AttachJob {
    Slurm(u64),
    Pbs(String),
}

/// Per-node attach daemon for `mpidbg attach --pbs-job <id>` (`--attach-pbs-job <id>`).
pub async fn run_attach_pbs_node_daemon(
    coord_addr: SocketAddr,
    job_id: String,
    auth_token: [u8; 32],
) -> Result<()> {
    run_attach_node_daemon(coord_addr, AttachJob::Pbs(job_id), auth_token).await
}

/// Freezes `discovered` target ranks with `SIGSTOP`, registers them in a fresh `NodeRankManager`,
/// and connects the node agent to `coord_addr`. If the handshake fails (unreachable coordinator,
/// auth/protocol mismatch, etc.), every frozen rank is immediately resumed with `SIGCONT` so a
/// production job is never left stopped (`WI-102`).
async fn attach_discovered_ranks_and_connect(
    coord_addr: SocketAddr,
    host: String,
    my_ip: String,
    discovered: Vec<LocalRankProc>,
    auth_token: [u8; 32],
) -> Result<(
    Arc<NodeRankManager>,
    TreeNodeAgent,
    Vec<(u32, Option<StackFrameWire>)>,
)> {
    // Arm the parent-death SIGCONT watchdog BEFORE freezing any rank so even a SIGKILL during
    // the freeze-to-handshake window cannot leave a production HPC job stopped (`WI-101`).
    let pid_list: Vec<u32> = discovered.iter().map(|p| p.pid).collect();
    let mut watchdog = AttachSigcontWatchdog::spawn(&pid_list);

    // Freeze all local target ranks immediately with SIGSTOP (< 5ms)!
    // The pids are kept: if the daemon cannot join the tree (token or protocol mismatch, coordinator gone) the
    // ranks of the production job must be released again, not left stopped.
    let frozen_pids: Vec<libc::pid_t> = discovered.iter().map(|p| p.pid as libc::pid_t).collect();
    let mut initial_set = RankSet::empty();
    for proc_info in &discovered {
        unsafe {
            let _ = libc::kill(proc_info.pid as libc::pid_t, libc::SIGSTOP);
        }
        initial_set.insert(proc_info.rank);
    }
    for proc_info in &discovered {
        wait_until_stopped_state(proc_info.pid, Duration::from_millis(200));
    }

    // Populate `mgr.ranks` BEFORE connecting `TreeNodeAgent` so ranks are immediately ready
    // the moment `TreeCoordinator` sees `initial_set`!
    let mgr = NodeRankManager::new(Vec::new());
    let mut pending_stop_events = Vec::with_capacity(discovered.len());
    for proc_info in discovered {
        let rank = proc_info.rank;
        let top_frame = mgr
            .register_stopped_rank(
                rank,
                proc_info.pid,
                proc_info.exe_path,
                StopReason::Interrupted,
            )
            .await;
        pending_stop_events.push((rank, top_frame));
    }

    let agent = match TreeNodeAgent::connect(
        coord_addr,
        &my_ip,
        host,
        initial_set,
        Duration::from_millis(12),
        auth_token,
        Arc::new(ArcNodeRankManager(Arc::clone(&mgr))),
    )
    .await
    {
        Ok(a) => a,
        Err(e) => {
            for pid in &frozen_pids {
                unsafe {
                    let _ = libc::kill(*pid, libc::SIGCONT);
                }
            }
            if let Some(ref mut wd) = watchdog {
                wd.disarm();
            }
            return Err(e);
        }
    };
    *mgr.attach_watchdog.lock().await = watchdog;
    Ok((mgr, agent, pending_stop_events))
}

async fn run_attach_node_daemon(
    coord_addr: SocketAddr,
    job: AttachJob,
    auth_token: [u8; 32],
) -> Result<()> {
    let host = local_hostname();
    let my_ip = resolve_cluster_host_ip(&host);

    let mut discovered: Vec<LocalRankProc> = Vec::new();
    for _ in 0..20 {
        discovered = match &job {
            AttachJob::Slurm(id) => discover_slurm_job_ranks(*id),
            AttachJob::Pbs(id) => discover_pbs_job_ranks(id),
        };
        if !discovered.is_empty() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }

    let (mgr, agent, pending_stop_events) =
        attach_discovered_ranks_and_connect(coord_addr, host, my_ip, discovered, auth_token)
            .await?;
    spawn_orphan_guard(&agent, Arc::clone(&mgr), true);
    mgr.set_agent(agent.clone());

    for (rank, top_frame) in pending_stop_events {
        agent.emit_async_event(
            RankSet::singleton(rank),
            AggregatedPayload::Stopped {
                reason: StopReason::Interrupted,
                top_frame,
            },
        );
    }

    // Handle SIGTERM / SIGINT cleanly so terminating an attach daemon detaches GDBs and resumes
    // every attached rank with SIGCONT (`WI-101`).
    let mut sigterm =
        tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).ok();
    let mut sigint = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::interrupt()).ok();
    tokio::select! {
        _ = async {
            if let Some(ref mut s) = sigterm {
                s.recv().await;
            } else {
                std::future::pending::<()>().await;
            }
        } => {}
        _ = async {
            if let Some(ref mut s) = sigint {
                s.recv().await;
            } else {
                std::future::pending::<()>().await;
            }
        } => {}
    }
    mgr.cleanup_and_shutdown(true).await;
    Ok(())
}

/// Reads every regular file mapped into `pid` (executable and shared libraries) once, so the page
/// cache is warm before many GDBs parse the same objects. Each path is read at most once per
/// daemon. Returns the number of files read. Disabled by `MPIDBG_NO_PREWARM`.
fn prewarm_mapped_files(pid: u32) -> usize {
    use std::io::Read;
    static DONE: std::sync::OnceLock<std::sync::Mutex<std::collections::HashSet<PathBuf>>> =
        std::sync::OnceLock::new();
    if std::env::var_os("MPIDBG_NO_PREWARM").is_some() {
        return 0;
    }
    let Ok(maps) = std::fs::read_to_string(format!("/proc/{pid}/maps")) else {
        return 0;
    };
    let done = DONE.get_or_init(Default::default);
    let mut paths: Vec<PathBuf> = maps
        .lines()
        .filter_map(|l| l.split_whitespace().nth(5))
        .filter(|p| p.starts_with('/') && !p.starts_with("/dev/") && !p.starts_with("/proc/"))
        .map(PathBuf::from)
        .collect();
    paths.sort();
    paths.dedup();
    let mut buf = vec![0u8; 1 << 20];
    let mut n = 0;
    for p in paths {
        if !done.lock().is_ok_and(|mut d| d.insert(p.clone())) {
            continue;
        }
        let Ok(meta) = std::fs::metadata(&p) else {
            continue;
        };
        if !meta.is_file() {
            continue;
        }
        if let Ok(mut f) = std::fs::File::open(&p) {
            while matches!(f.read(&mut buf), Ok(k) if k > 0) {}
            n += 1;
        }
    }
    n
}

/// Concurrency for per-rank GDB work: `MPIDBG_GDB_ATTACH_PAR`, default one per available core
/// (clamped to 4..=16; an explicit value is used as given). Measured on 128-rank nodes: 16 -> 2.5 s and 64 -> 1.9 s
/// for the first `break`.
fn attach_parallelism() -> usize {
    std::env::var("MPIDBG_GDB_ATTACH_PAR")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|&n| n > 0)
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(8, |n| n.get().clamp(4, 16)))
}

/// Maximum concurrently attached idle GDB sessions per compute node (`MPIDBG_MAX_GDB_PER_NODE`, `WI-089`).
/// Defaults to 32 (`0` = unlimited). Ranks with breakpoints, faults, GPU debuggers, or `rr` are pinned.
fn max_gdb_per_node_budget() -> usize {
    std::env::var("MPIDBG_MAX_GDB_PER_NODE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(32)
}

/// Plants `spec` on one rank's GDB (attaching it if needed) and reports the per-rank outcome.
async fn plant_on_rank(
    mgr: Arc<NodeRankManager>,
    r: u32,
    spec: BreakSpec,
) -> (RankSet, AggregatedPayload) {
    let err = |message: String| (RankSet::singleton(r), AggregatedPayload::Error { message });
    let gdb = match mgr.ensure_gdb_for_rank(r).await {
        Ok(g) => g,
        Err(e) => return err(format!("{e:#}")),
    };
    let (already, already_pending) = mgr
        .ranks
        .lock()
        .await
        .get(&r)
        .map(|m| {
            (
                m.bkpt_global_to_gdb.get(&spec.id).copied(),
                m.bkpt_pending.contains(&spec.id),
            )
        })
        .unwrap_or((None, false));
    let inserted = |resolved_loc: String| {
        (
            RankSet::singleton(r),
            AggregatedPayload::BreakInserted {
                id: spec.id,
                resolved_loc,
            },
        )
    };
    if already.is_some() {
        let resolved_loc = if already_pending {
            mgr.pending_location_label(r, &spec.location).await
        } else {
            spec.location.clone()
        };
        return inserted(resolved_loc);
    }
    match plant_action_point(&gdb, &spec).await {
        Ok(st) => {
            let gdb_num = st.number;
            let loc = if st.pending {
                if let Some(mr) = mgr.ranks.lock().await.get_mut(&r) {
                    mr.bkpt_pending.insert(spec.id);
                }
                mgr.pending_location_label(r, &st.location).await
            } else {
                st.location
            };
            if let Some(mr) = mgr.ranks.lock().await.get_mut(&r) {
                mr.bkpt_global_to_gdb.insert(spec.id, gdb_num);
                mr.bkpt_gdb_to_global.insert(gdb_num, spec.id);
            }
            inserted(loc)
        }
        Err(e) => err(e.to_string()),
    }
}

#[cfg(test)]
mod trace_parse_tests {
    use super::*;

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
