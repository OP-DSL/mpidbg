//! Per-rank wrapper (`mpidbg-daemon --rank-shim`) launched by `mpirun` or `srun`.
//!
//! 1. Atomically elects **1** `mpidbg-daemon --node-daemon` per compute node via `/tmp` lockfile.
//! 2. Connects to the local node daemon's Unix domain socket and registers `(rank, pid, exe_path)`.
//! 3. Receives `"GO\n"` once the node daemon has attached `PTRACE_SEIZE | PTRACE_O_TRACEEXEC`,
//!    and immediately `execvp`s into the real MPI target binary (stopping cleanly at `_start`!).

use crate::proc_discover::resolve_exe_on_path;
use anyhow::{bail, Context, Result};
use mpidbg_unwind::extract_mpi_rank_from_environ;
use std::env;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Write};
use std::os::unix::net::UnixStream;
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

pub fn node_socket_path(session_id: &str) -> Result<PathBuf> {
    let dir = mpidbg_protocol::secure_runtime_dir()
        .context("creating private 0700 mpidbg runtime directory")?;
    Ok(dir.join(format!("node-{session_id}.sock")))
}

pub fn node_lock_path(session_id: &str) -> Result<PathBuf> {
    let dir = mpidbg_protocol::secure_runtime_dir()
        .context("creating private 0700 mpidbg runtime directory")?;
    Ok(dir.join(format!("node-{session_id}.lock")))
}

fn current_environ_bytes() -> Vec<u8> {
    fs::read("/proc/self/environ").unwrap_or_else(|_| {
        let mut out = Vec::new();
        for (k, v) in env::vars() {
            out.extend_from_slice(k.as_bytes());
            out.push(b'=');
            out.extend_from_slice(v.as_bytes());
            out.push(0);
        }
        out
    })
}

#[cfg(target_os = "linux")]
fn allow_ptracer_pid(daemon_pid: u32) {
    // PR_SET_PTRACER = 0x59616d61 ("Yama"): allow ONLY the elected node daemon and its descendant
    // GDB processes to ptrace this rank (`WI-101`), falling back to PR_SET_PTRACER_ANY only when
    // the peer PID is unavailable.
    let arg = if daemon_pid > 0 {
        daemon_pid as libc::c_ulong
    } else {
        -1isize as libc::c_ulong
    };
    unsafe {
        let _ = libc::prctl(0x59616d61, arg, 0, 0, 0);
    }
}

#[cfg(not(target_os = "linux"))]
fn allow_ptracer_pid(_daemon_pid: u32) {}

/// Optional rank instrumentation (`WI-018`).
#[derive(Debug, Clone, Default)]
pub struct ShimOptions {
    pub heap: bool,
    /// Preloaded heap error checking spec (`MPIDBG_HEAP_CHECK`, `WI-079`).
    pub heap_check: Option<String>,
    /// Comma-separated custom allocator function names (`MPIDBG_HEAP_CUSTOM_ALLOC`, `WI-083`).
    pub heap_custom_alloc: Option<String>,
    /// Run target under `compute-sanitizer --tool <TOOL>` (`memcheck`|`racecheck`|`initcheck`|`synccheck`, `WI-082`).
    pub gpu_memcheck: Option<String>,
    /// Ranks freeze themselves right after `MPI_Init` returns (`crash_guard`, `MPIDBG_STOP_AFTER_INIT`).
    pub stop_after_init: bool,
    pub sanitizers: bool,
    /// `PMPI` message-queue tracker library compiled for this job's MPI (`WI-011`).
    pub msgq_lib: Option<PathBuf>,
    /// Record this rank under `rr` into `<dir>/rank-<R>` instead of running it plainly (`WI-022`).
    pub rr_record: Option<PathBuf>,
    /// Serve `<dir>/rank-<R>` with `rr replay` and register it as a replay rank (`WI-022`).
    pub rr_replay: Option<PathBuf>,
}

/// A free loopback TCP port for an `rr replay -s` debug server.
fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0")
        .and_then(|l| l.local_addr())
        .map(|a| a.port())
        .unwrap_or(0)
}

/// `rr record` one rank: `exec rr record -o <dir>/rank-<R> <app> ...`. rr cannot replay shared-memory
/// traffic between separately recorded processes, so Open MPI is pinned to `self,tcp`.
fn exec_rr_record(dir: &std::path::Path, rank: u32, target_argv: &[String]) -> Result<()> {
    let out = dir.join(format!("rank-{rank}"));
    let _ = fs::remove_dir_all(&out);
    let mut cmd = Command::new(env::var("MPIDBG_RR").unwrap_or_else(|_| "rr".into()));
    cmd.arg("record").arg("-o").arg(&out);
    if let Ok(extra) = env::var("MPIDBG_RR_RECORD_FLAGS") {
        cmd.args(extra.split_whitespace());
    }
    cmd.arg("--").args(target_argv);
    // PMIx's default `ds12/ds21` data store maps shared memory written by the (untraced) PMIx server;
    // rr cannot replay those reads and the replay diverges, so use the message-based `hash` store.
    for (k, v) in [
        ("OMPI_MCA_pml", "ob1"),
        ("OMPI_MCA_btl", "self,tcp"),
        ("PMIX_MCA_gds", "hash"),
    ] {
        if env::var_os(k).is_none() {
            cmd.env(k, v);
        }
    }
    let err = cmd.exec();
    bail!("exec rr record failed on rank {rank} (is `rr` installed and in PATH?): {err}")
}

/// Resolves a prebuilt preload shim (`libmpidbg_crash_guard.so`, `libmpidbg_heap_tracker.so`)
/// across installed prefix and Cargo dev layouts (`WI-087`).
///
/// Search order:
/// 1. `$MPIDBG_LIBEXEC_DIR/<filename>`
/// 2. `<exe_dir>/../lib/mpidbg/<filename>` (standard `<prefix>/bin/mpidbg-daemon` install)
/// 3. `<exe_dir>/../libexec/mpidbg/<filename>`
/// 4. `<exe_dir>/<filename>` (Cargo `target/<profile>/` dev layout)
pub fn locate_shim_lib(self_exe: &std::path::Path, filename: &str) -> Option<PathBuf> {
    if let Some(dir) = env::var_os("MPIDBG_LIBEXEC_DIR").filter(|v| !v.is_empty()) {
        let p = PathBuf::from(dir).join(filename);
        if p.is_file() {
            return Some(p);
        }
    }
    if let Some(exe_dir) = self_exe.parent() {
        if let Some(prefix) = exe_dir.parent() {
            for sub in ["lib/mpidbg", "libexec/mpidbg"] {
                let p = prefix.join(sub).join(filename);
                if p.is_file() {
                    return Some(p);
                }
            }
        }
        let sibling = exe_dir.join(filename);
        if sibling.is_file() {
            return Some(sibling);
        }
    }
    None
}

/// Shared-memory prefix of the heap tracker's per-process counter files for `session_id`.
pub fn heap_prefix(session_id: &str) -> String {
    format!("/dev/shm/mpidbg-heap-{session_id}-")
}

/// Node-local directory receiving ASan/UBSan `log_path` reports for `session_id`.
pub fn sanitizer_dir(session_id: &str) -> PathBuf {
    PathBuf::from(format!("/tmp/mpidbg-san-{session_id}"))
}

pub fn run_rank_shim(coord_addr: &str, session_id: &str, target_argv: &[String]) -> Result<()> {
    run_rank_shim_with(coord_addr, session_id, target_argv, ShimOptions::default())
}

pub fn run_rank_shim_with(
    coord_addr: &str,
    session_id: &str,
    target_argv: &[String],
    opts: ShimOptions,
) -> Result<()> {
    if target_argv.is_empty() {
        bail!("--rank-shim requires target executable and arguments after `--`");
    }

    let env_blob = current_environ_bytes();
    let rank = extract_mpi_rank_from_environ(&env_blob).unwrap_or(0);
    let my_pid = std::process::id();
    let target_exe = resolve_exe_on_path(&target_argv[0]);

    if let Some(dir) = opts.rr_record.as_ref() {
        return exec_rr_record(dir, rank, target_argv);
    }

    // Step 1: Atomic per-compute-node daemon election via `O_CREAT | O_EXCL` in private 0700 runtime dir
    let lock_path = node_lock_path(session_id)?;
    if let Ok(mut lock_file) = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&lock_path)
    {
        let _ = writeln!(lock_file, "{my_pid}");
        let self_exe = env::current_exe().context("resolve mpidbg-daemon current_exe")?;
        let mut cmd = Command::new(self_exe);
        cmd.args([
            "--node-daemon",
            "--coord",
            coord_addr,
            "--session",
            session_id,
        ])
        .env("MPIDBG_INTERNAL_DAEMON", "1")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(daemon_log_stdio());
        unsafe {
            cmd.pre_exec(|| {
                // Detach into independent session so mpirun/srun signals don't kill node daemon prematurely
                let _ = libc::setsid();
                // Don't let the daemon (and the GDBs it spawns) inherit the task's signal mask
                // (Slurm 25.05 tasks start with SIGCHLD blocked, BUG-007).
                mpidbg_gdbmi::reset_signal_state();
                Ok(())
            });
        }
        cmd.spawn().context("Failed spawning elected node daemon")?;
    }

    // Step 2: Connect to node daemon Unix socket and wait for `PTRACE_SEIZE | PTRACE_O_TRACEEXEC`
    let sock_path = node_socket_path(session_id)?;
    let deadline = Instant::now() + Duration::from_secs(10);
    let stream = loop {
        match UnixStream::connect(&sock_path) {
            Ok(s) => break s,
            Err(e) => {
                if Instant::now() >= deadline {
                    bail!(
                        "Rank {rank} (pid {my_pid}) timed out connecting to {}: {e}",
                        sock_path.display()
                    );
                }
                thread::sleep(Duration::from_millis(10));
            }
        }
    };

    // Verify the listening node daemon belongs to our UID and narrow Yama `PR_SET_PTRACER` to
    // that specific daemon PID (and its descendant GDBs) instead of `PR_SET_PTRACER_ANY` (`WI-101`).
    {
        use std::os::unix::io::AsRawFd;
        let daemon_pid = mpidbg_protocol::verify_unix_peer_uid_and_pid(stream.as_raw_fd())
            .context("verifying elected node daemon Unix socket peer")?;
        allow_ptracer_pid(daemon_pid);
    }

    if let Some(dir) = opts.rr_replay.as_ref() {
        let port = free_port();
        let trace = dir.join(format!("rank-{rank}"));
        if !trace.is_dir() {
            bail!(
                "no recording for rank {rank}: {} does not exist",
                trace.display()
            );
        }
        {
            let mut writer = &stream;
            let exe = if target_argv[0] == "-" {
                "-".to_string()
            } else {
                target_exe.display().to_string()
            };
            writeln!(writer, "REGISTER_RR {rank} {my_pid} {port} {exe}")?;
            writer.flush()?;
            let mut reader = BufReader::new(&stream);
            let mut reply = String::new();
            reader.read_line(&mut reply)?;
            if reply.trim() != "GO" {
                bail!("Unexpected reply from node daemon for rank {rank}: {reply:?}");
            }
        }
        drop(stream);
        let err = Command::new(env::var("MPIDBG_RR").unwrap_or_else(|_| "rr".into()))
            .arg("replay")
            .arg("-s")
            .arg(port.to_string())
            .arg(&trace)
            .exec();
        bail!("exec rr replay failed on rank {rank}: {err}");
    }

    {
        let mut writer = &stream;
        writeln!(writer, "REGISTER {rank} {my_pid} {}", target_exe.display())?;
        writer.flush()?;
        let mut reader = BufReader::new(&stream);
        let mut reply = String::new();
        reader.read_line(&mut reply)?;
        if reply.trim() != "GO" {
            bail!("Unexpected reply from node daemon for rank {rank}: {reply:?}");
        }
    }
    drop(stream);

    // Step 3: Suppress N-way core-dump storms (`RLIMIT_CORE = 0`), preload `libmpidbg_crash_guard.so`
    // if built alongside `mpidbg-daemon`, and `execvp` into target executable (same PID!).
    #[cfg(unix)]
    unsafe {
        let zero_core = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        let _ = libc::setrlimit(libc::RLIMIT_CORE, &zero_core);
    }

    let mut target_cmd = if let Some(cs_tool) = &opts.gpu_memcheck {
        let dir = sanitizer_dir(session_id);
        let _ = fs::create_dir_all(&dir);
        let log_file = dir.join(format!("cs.{cs_tool}.{my_pid}.log"));
        let cs_bin = env::var("MPIDBG_COMPUTE_SANITIZER")
            .unwrap_or_else(|_| "compute-sanitizer".to_string());
        let mut c = Command::new(cs_bin);
        c.args([
            "--tool",
            cs_tool,
            "--log-file",
            &log_file.display().to_string(),
            "--print-limit",
            "64",
            "--show-backtrace",
            "yes",
            "--require-cuda-init",
            "no",
            "--error-exitcode",
            "0",
        ]);
        c.args(target_argv);
        c
    } else {
        let mut c = Command::new(&target_argv[0]);
        c.args(&target_argv[1..]);
        c
    };
    target_cmd
        // Do not expose the debugger overlay auth secret to the debuggee process (`WI-086`).
        .env_remove(mpidbg_protocol::AUTH_TOKEN_ENV)
        // Prevent UCX and Open MPI OPAL from hijacking fatal signals away from mpidbg
        .env("UCX_ERROR_SIGNALS", "")
        .env("OMPI_MCA_opal_signal", "");

    if opts.stop_after_init && opts.gpu_memcheck.is_none() {
        target_cmd.env("MPIDBG_STOP_AFTER_INIT", "1");
    }
    let mut preload: Vec<String> = Vec::new();
    if let Ok(self_exe) = env::current_exe() {
        // Keep `libmpidbg_crash_guard.so` preloaded even under `--gpu-memcheck` so host crashes
        // in MPI ranks are still captured (`WI-105`).
        if env::var("MPIDBG_NO_CRASH_GUARD").ok().as_deref() != Some("1") {
            if let Some(cg_so) = locate_shim_lib(&self_exe, "libmpidbg_crash_guard.so") {
                preload.push(cg_so.display().to_string());
            } else {
                // Without it there is no crash capture and no stop after MPI_Init: say so loudly.
                let expected = self_exe.with_file_name("libmpidbg_crash_guard.so");
                tracing::warn!(path = %expected.display(), "crash_guard shim missing");
                static WARNED: std::sync::Once = std::sync::Once::new();
                WARNED.call_once(|| {
                    eprintln!(
                        "mpidbg: warning: libmpidbg_crash_guard.so not found (checked MPIDBG_LIBEXEC_DIR, ../lib/mpidbg/, and {}); crash capture and stop-after-MPI_Init are disabled",
                        self_exe.parent().unwrap_or_else(|| std::path::Path::new(".")).display()
                    )
                });
            }
        }
        // The heap tracker interposes malloc; ASan and compute-sanitizer wrap the process directly
        // so they take precedence (warn loudly when `--gpu-memcheck` disables `--heap`).
        if (opts.heap || opts.heap_check.is_some()) && opts.gpu_memcheck.is_some() {
            if rank == 0 {
                eprintln!(
                    "mpidbg: note: --heap / --heap-check is disabled while --gpu-memcheck is active (compute-sanitizer wraps the target process)"
                );
            }
        } else if (opts.heap || opts.heap_check.is_some()) && !opts.sanitizers {
            target_cmd.env("MPIDBG_HEAP_PREFIX", heap_prefix(session_id));
            target_cmd.env("MPIDBG_HEAP_EXIT_ACK", "1");
            if let Some(hc) = &opts.heap_check {
                target_cmd.env("MPIDBG_HEAP_CHECK", hc);
            }
            if let Some(ca) = &opts.heap_custom_alloc {
                target_cmd.env("MPIDBG_HEAP_CUSTOM_ALLOC", ca);
            }
            // WI-083 / BUG-024: Open MPI's `memory_patcher` and UCX's `ucm` binary-patch the
            // prologue of `mmap`/`munmap` during MPI_Init, bypassing LD_PRELOAD interposers.
            // Only disable them when anonymous mmap tracking is enabled (`MPIDBG_HEAP_TRACK_MMAP`
            // != `0`/`false`) and the user did not explicitly set those variables.
            let track_mmap = env::var("MPIDBG_HEAP_TRACK_MMAP")
                .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
                .unwrap_or(true);
            if track_mmap {
                if std::env::var_os("OMPI_MCA_memory").is_none() {
                    target_cmd.env("OMPI_MCA_memory", "^patcher");
                }
                if std::env::var_os("UCX_MEM_MMAP_HOOK_MODE").is_none() {
                    target_cmd.env("UCX_MEM_MMAP_HOOK_MODE", "none");
                }
            }
            // WI-085: skip LD_PRELOAD when MPIDBG_HEAP_NO_PRELOAD=1 or when the target binary
            // already linked `libmpidbg_heap_tracker_static.a` (`__wrap_malloc`), avoiding double hooks.
            let no_preload = env::var("MPIDBG_HEAP_NO_PRELOAD")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false)
                || exe_has_static_heap_tracker(&target_exe);
            if !no_preload {
                if let Some(ht_so) = locate_shim_lib(&self_exe, "libmpidbg_heap_tracker.so") {
                    preload.push(ht_so.display().to_string());
                }
            }
        }
    }
    if let Some(lib) = opts.msgq_lib.as_ref().filter(|l| l.is_file()) {
        preload.push(lib.display().to_string());
        target_cmd.env("MPIDBG_MSGQ_SHM", crate::msgq::tracker_prefix(session_id));
    }
    if opts.sanitizers {
        let dir = sanitizer_dir(session_id);
        let _ = fs::create_dir_all(&dir);
        let append = |var: &str, extra: String| -> String {
            match env::var(var) {
                Ok(v) if !v.trim().is_empty() => format!("{v}:{extra}"),
                _ => extra,
            }
        };
        // ASan insists on being first in the link order; our preloads come before it.
        target_cmd.env(
            "ASAN_OPTIONS",
            append(
                "ASAN_OPTIONS",
                format!("log_path={}/asan:verify_asan_link_order=0", dir.display()),
            ),
        );
        target_cmd.env(
            "UBSAN_OPTIONS",
            append(
                "UBSAN_OPTIONS",
                format!("log_path={}/ubsan:print_stacktrace=1", dir.display()),
            ),
        );
    }
    if !preload.is_empty() {
        let joined = preload.join(":");
        let preload_val = match env::var("LD_PRELOAD") {
            Ok(existing) if !existing.trim().is_empty() => format!("{joined}:{existing}"),
            _ => joined,
        };
        target_cmd.env("LD_PRELOAD", preload_val);
    }

    let err = target_cmd.exec();

    bail!("execvp({:?}) failed on rank {rank}: {err}", target_argv[0])
}

/// Detects whether `exe` was linked with `libmpidbg_heap_tracker_static.a` (`WI-085`) by streaming
/// through the binary with a bounded 64 KiB buffer (`WI-105`) looking for both `MPIDBG_HEAP_PREFIX`
/// and `__wrap_malloc` so we never read a huge executable into RAM on every rank at launch.
fn exe_has_static_heap_tracker(exe: &std::path::Path) -> bool {
    const NEEDLE_A: &[u8] = b"MPIDBG_HEAP_PREFIX";
    const NEEDLE_B: &[u8] = b"__wrap_malloc";
    const OVERLAP: usize = 32; // >= max(NEEDLE_A.len(), NEEDLE_B.len()) - 1
    const CHUNK: usize = 64 * 1024;

    let Ok(mut f) = File::open(exe) else {
        return false;
    };
    let mut buf = vec![0u8; OVERLAP + CHUNK];
    let mut carry = 0usize;
    let mut seen_a = false;
    let mut seen_b = false;
    loop {
        let n = match f.read(&mut buf[carry..carry + CHUNK]) {
            Ok(0) => break,
            Ok(n) => n,
            Err(_) => return false,
        };
        let end = carry + n;
        let hay = &buf[..end];
        if !seen_a && hay.windows(NEEDLE_A.len()).any(|w| w == NEEDLE_A) {
            seen_a = true;
        }
        if !seen_b && hay.windows(NEEDLE_B.len()).any(|w| w == NEEDLE_B) {
            seen_b = true;
        }
        if seen_a && seen_b {
            return true;
        }
        if end >= OVERLAP {
            buf.copy_within(end - OVERLAP..end, 0);
            carry = OVERLAP;
        } else {
            carry = end;
        }
    }
    false
}

/// `MPIDBG_DAEMON_LOG=<path>`: the elected node daemon's stderr (debug traces) goes to
/// `<path>.<hostname>.<pid>` instead of `/dev/null` (field debugging on clusters).
fn daemon_log_stdio() -> Stdio {
    let Some(base) = env::var_os("MPIDBG_DAEMON_LOG") else {
        return Stdio::null();
    };
    let host = env::var("SLURMD_NODENAME")
        .or_else(|_| env::var("HOSTNAME"))
        .unwrap_or_else(|_| "node".into());
    let path = format!("{}.{host}.{}", base.to_string_lossy(), std::process::id());
    match OpenOptions::new().create(true).append(true).open(&path) {
        Ok(f) => Stdio::from(f),
        Err(_) => Stdio::null(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn locate_shim_lib_supports_prefix_and_sibling_layouts() {
        let base = std::env::temp_dir().join(format!("mpidbg-shim-loc-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let bin = base.join("bin");
        let lib = base.join("lib/mpidbg");
        fs::create_dir_all(&bin).unwrap();
        fs::create_dir_all(&lib).unwrap();
        let exe = bin.join("mpidbg-daemon");
        fs::write(&exe, b"").unwrap();

        // 1. Standard <prefix>/lib/mpidbg/ layout.
        let lib_so = lib.join("libmpidbg_crash_guard.so");
        fs::write(&lib_so, b"").unwrap();
        assert_eq!(
            locate_shim_lib(&exe, "libmpidbg_crash_guard.so"),
            Some(lib_so.clone())
        );

        // 2. Sibling target/<profile>/ layout fallback.
        let sib_so = bin.join("libmpidbg_heap_tracker.so");
        fs::write(&sib_so, b"").unwrap();
        assert_eq!(
            locate_shim_lib(&exe, "libmpidbg_heap_tracker.so"),
            Some(sib_so)
        );

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn exe_has_static_heap_tracker_streams_across_chunk_boundary() {
        let base = env::temp_dir().join(format!("mpidbg-static-scan-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        // Place first needle straddling the 64 KiB boundary and second needle further on.
        let p_yes = base.join("with_tracker.bin");
        let mut data = vec![b'x'; 65_530];
        data.extend_from_slice(b"MPIDBG_HEAP_PREFIX");
        data.extend(std::iter::repeat_n(b'y', 1024));
        data.extend_from_slice(b"__wrap_malloc");
        fs::write(&p_yes, &data).unwrap();
        assert!(exe_has_static_heap_tracker(&p_yes));

        let p_no = base.join("without_tracker.bin");
        fs::write(&p_no, b"plain binary with MPIDBG_HEAP_PREFIX only").unwrap();
        assert!(!exe_has_static_heap_tracker(&p_no));

        let _ = fs::remove_dir_all(&base);
    }
}
