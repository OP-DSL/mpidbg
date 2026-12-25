//! High-level distributed debug session controller (`SessionController`) shared by
//! the `gdb4hpc`-style CLI (`mpidbg-cli`), the `Ratatui` split-pane TUI (`mpidbg-tui`),
//! and automated integration tests.

use crate::resolve_cluster_host_ip;
use crate::tree::{TreeConfig, TreeCoordinator};
use anyhow::{bail, Context, Result};
use mpidbg_core::{ParallelStackTree, PsetRegistry};
use mpidbg_protocol::{
    encode_auth_token, AggregatedPayload, BreakKind, BreakSpec, DownstreamCmd, RankSet,
    StackFrameWire, StopReason, ThreadKind, ThreadScope, AUTH_TOKEN_ENV,
};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::env;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::{broadcast, watch};
use tokio::time::timeout;

#[derive(Debug, Clone)]
pub struct RewrittenLaunch {
    pub program: String,
    pub args: Vec<String>,
    pub expected_ranks: Option<u32>,
}

fn is_mpi_launcher(prog: &str) -> bool {
    let base = Path::new(prog)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(prog);
    matches!(
        base,
        "mpirun" | "mpiexec" | "orterun" | "prterun" | "mpiexec.hydra" | "srun"
    )
}

/// Rewrites a user launch command (`mpirun ... ./app`, `srun ... ./app`, or `./app`)
/// to inject `<daemon_bin> --rank-shim --coord <coord_addr> --session <session_id> --`
/// immediately before the target executable.
pub fn rewrite_launch_command(
    argv: &[String],
    daemon_bin: &Path,
    coord_addr: &str,
    session_id: &str,
) -> Result<RewrittenLaunch> {
    rewrite_launch_command_with(
        argv,
        daemon_bin,
        coord_addr,
        session_id,
        &LaunchOptions::default(),
    )
}

/// How `SessionController::shutdown` disposes of target MPI processes (`BUG-022`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShutdownMode {
    /// Detach cleanly and leave target MPI ranks running (default for attached jobs).
    Detach,
    /// Terminate target MPI ranks and the launcher child process (default for launched jobs).
    Terminate,
}

impl ShutdownMode {
    /// Default shutdown policy: attached jobs detach cleanly, launched jobs terminate.
    pub fn for_attached(attached_mode: bool) -> Self {
        if attached_mode {
            Self::Detach
        } else {
            Self::Terminate
        }
    }

    pub fn detach_cleanly(self) -> bool {
        matches!(self, Self::Detach)
    }
}

/// Optional per-rank instrumentation injected through the rank shim (`WI-018`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LaunchOptions {
    /// Preload the heap tracker (`run --heap`).
    pub heap: bool,
    /// Preloaded heap error checking spec (`run --heap-check`, `WI-079`). Implies `heap`.
    pub heap_check: Option<String>,
    /// Heap error & leak suppression rules or files (`--heap-suppress`, `WI-084`).
    pub heap_suppressions: Vec<String>,
    /// Custom pool/arena allocator function names credited to their callers (`--heap-custom-alloc`, `WI-083`).
    pub heap_custom_alloc: Vec<String>,
    /// Run target under NVIDIA `compute-sanitizer --tool <TOOL>` (`--gpu-memcheck`, `WI-082`).
    pub gpu_memcheck: Option<String>,
    /// Ranks freeze themselves right after `MPI_Init` returns (`run` with start-at mpi-init).
    pub stop_after_init: bool,
    /// Route ASan/UBSan reports into the session directory (`run --sanitizers`).
    pub sanitizers: bool,
    /// Preload the `PMPI` message-queue tracker (`run --msgq`, `WI-011`).
    pub msgq: bool,
    /// Tracker library built for this job's MPI (filled in at launch).
    pub msgq_lib: Option<PathBuf>,
    /// Record every rank with `rr` into `<dir>/rank-<R>` (`mpidbg record`, `WI-022`).
    pub rr_record: Option<PathBuf>,
    /// Replay recordings in `<dir>` (`mpidbg replay`): ranks are `rr replay` servers.
    pub rr_replay: Option<PathBuf>,
    /// Number of recorded ranks to replay (`rank-*` directories).
    pub rr_replay_ranks: u32,
    /// Pre-OOM node memory threshold (`run --mem-threshold`, `WI-081`).
    pub mem_threshold: Option<mpidbg_protocol::MemThresholdWire>,
}

/// `rewrite_launch_command` with rank-shim instrumentation flags.
pub fn rewrite_launch_command_with(
    argv: &[String],
    daemon_bin: &Path,
    coord_addr: &str,
    session_id: &str,
    opts: &LaunchOptions,
) -> Result<RewrittenLaunch> {
    if argv.is_empty() && opts.rr_replay.is_none() {
        bail!("Empty launch argv");
    }
    let mut shim_tokens = vec![
        daemon_bin.to_string_lossy().into_owned(),
        "--rank-shim".into(),
        "--coord".into(),
        coord_addr.to_string(),
        "--session".into(),
        session_id.to_string(),
    ];
    if opts.heap || opts.heap_check.is_some() {
        shim_tokens.push("--heap".into());
    }
    if let Some(hc) = &opts.heap_check {
        shim_tokens.push("--heap-check".into());
        shim_tokens.push(hc.clone());
    }
    if !opts.heap_custom_alloc.is_empty() {
        shim_tokens.push("--heap-custom-alloc".into());
        shim_tokens.push(opts.heap_custom_alloc.join(","));
    }
    if let Some(cs_tool) = &opts.gpu_memcheck {
        shim_tokens.push("--gpu-memcheck".into());
        shim_tokens.push(cs_tool.clone());
    }
    if opts.sanitizers {
        shim_tokens.push("--sanitizers".into());
    }
    if opts.stop_after_init {
        shim_tokens.push("--stop-after-init".into());
    }
    if let Some(lib) = &opts.msgq_lib {
        shim_tokens.push("--msgq-lib".into());
        shim_tokens.push(lib.to_string_lossy().into_owned());
    }
    if let Some(d) = &opts.rr_record {
        shim_tokens.push("--rr-record".into());
        shim_tokens.push(d.to_string_lossy().into_owned());
    }
    if let Some(d) = &opts.rr_replay {
        shim_tokens.push("--rr-replay".into());
        shim_tokens.push(d.to_string_lossy().into_owned());
    }
    shim_tokens.push("--".into());

    // Replay: no MPI launcher; fan out one shim per recorded rank from a shell.
    if opts.rr_replay.is_some() {
        let app = argv.first().cloned().unwrap_or_else(|| "-".to_string());
        let quoted: Vec<String> = shim_tokens
            .iter()
            .map(|t| format!("'{}'", t.replace('\'', "'\\''")))
            .collect();
        let script = format!(
            "for r in $(seq 0 {}); do OMPI_COMM_WORLD_RANK=$r {} '{}' & done; wait",
            opts.rr_replay_ranks.saturating_sub(1),
            quoted.join(" "),
            app.replace('\'', "'\\''"),
        );
        return Ok(RewrittenLaunch {
            program: "sh".into(),
            args: vec!["-c".into(), script],
            expected_ranks: Some(opts.rr_replay_ranks),
        });
    }

    // Direct single-process target (not an MPI launcher)
    if !is_mpi_launcher(&argv[0]) {
        let mut args = Vec::from(&shim_tokens[1..]);
        args.extend_from_slice(argv);
        return Ok(RewrittenLaunch {
            program: shim_tokens[0].clone(),
            args,
            expected_ranks: Some(1),
        });
    }

    let launcher = argv[0].clone();
    let mut expected_ranks: Option<u32> = None;
    let mut split_idx = argv.len();
    let mut explicit_dashdash = false;

    // Launcher flags taking 1 following value argument (when not `--opt=val`)
    const ONE_VAL_OPTS: &[&str] = &[
        "-np",
        "-n",
        "-c",
        "-N",
        "-p",
        "-t",
        "-w",
        "-x",
        "-H",
        "-J",
        "-A",
        "-q",
        "--np",
        "--ntasks",
        "--nodes",
        "--ntasks-per-node",
        "--cpus-per-task",
        "--partition",
        "--time",
        "--nodelist",
        "--exclude",
        "--host",
        "--hostfile",
        "--machinefile",
        "--rankfile",
        "--map-by",
        "--bind-to",
        "--rank-by",
        "--gpus",
        "--gpus-per-node",
        "--gpus-per-task",
        "--gres",
        "--mem",
        "--mem-per-cpu",
        "--job-name",
        "--account",
        "--qos",
        "--reservation",
        "--chdir",
        "-D",
        "--wdir",
        "--wd",
        "--output",
        "--error",
        "--input",
        "-o",
        "-e",
        "-i",
        // Common Slurm / Cray EX `srun` options taking a separate value argument
        "-C",
        "--constraint",
        "-m",
        "--distribution",
        "--cpu-bind",
        "--mem-bind",
        "--hint",
        "--export",
        "--mpi",
        "--network",
        "-G",
        "--gpu-bind",
        "--cpus-per-gpu",
        "--mem-per-gpu",
        "-d",
        "--dependency",
        "--signal",
        "--switches",
        "--licenses",
        "-L",
        "--het-group",
        "--ntasks-per-core",
        "--ntasks-per-socket",
        "--threads-per-core",
        // Open MPI / MPICH hydra / Cray PALS `mpiexec`
        "--ppn",
        "-ppn",
        "--depth",
        "--cpu-bind-list",
        "--env",
    ];
    // Open MPI flags taking 2 following arguments (`--mca <key> <val>`, `--prtemca <key> <val>`)
    const TWO_VAL_OPTS: &[&str] = &["--mca", "-mca", "--prtemca", "--pmixmca", "--gmca", "-genv"];

    let mut i = 1usize;
    while i < argv.len() {
        let tok = argv[i].as_str();
        if tok == "--" {
            split_idx = i + 1;
            explicit_dashdash = true;
            break;
        }
        if !tok.starts_with('-') {
            split_idx = i;
            break;
        }

        // Extract rank count if present
        if matches!(tok, "-np" | "-n" | "--np" | "--ntasks") {
            if let Some(val) = argv.get(i + 1) {
                if let Ok(n) = val.parse::<u32>() {
                    expected_ranks = Some(n);
                }
            }
        } else if let Some(val) = tok
            .strip_prefix("--ntasks=")
            .or_else(|| tok.strip_prefix("--np="))
            .or_else(|| tok.strip_prefix("-n="))
        {
            if let Ok(n) = val.parse::<u32>() {
                expected_ranks = Some(n);
            }
        }

        if tok.contains('=') {
            i += 1;
        } else if TWO_VAL_OPTS.contains(&tok) {
            i += 3;
        } else if ONE_VAL_OPTS.contains(&tok) {
            i += 2;
        } else {
            i += 1;
        }
    }

    if split_idx >= argv.len() {
        bail!("Could not locate target executable in launcher command: {argv:?}");
    }

    let prefix_end = if explicit_dashdash {
        split_idx - 1
    } else {
        split_idx
    };

    let mut out_args = Vec::new();
    out_args.extend_from_slice(&argv[1..prefix_end]);
    out_args.extend(shim_tokens);
    out_args.extend_from_slice(&argv[split_idx..]);

    Ok(RewrittenLaunch {
        program: launcher,
        args: out_args,
        expected_ranks,
    })
}

/// Slurm allocation progress reported by an `srun` launched outside an existing allocation.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SlurmAllocState {
    pub job_id: Option<u64>,
    pub queued: bool,
    pub allocated: bool,
    /// Last few launcher stderr lines, quoted when the launch fails.
    pub stderr_tail: Vec<String>,
}

const STDERR_TAIL_LINES: usize = 6;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SrunAllocUpdate {
    Queued(u64),
    Allocated(u64),
}

impl SlurmAllocState {
    fn apply(&mut self, upd: SrunAllocUpdate) {
        match upd {
            SrunAllocUpdate::Queued(id) => {
                self.job_id = Some(id);
                self.queued = true;
            }
            SrunAllocUpdate::Allocated(id) => {
                self.job_id = Some(id);
                self.allocated = true;
            }
        }
    }
}

/// Parses `srun: job 123 queued and waiting for resources` /
/// `srun: job 123 has been allocated resources` launcher stderr lines.
pub fn parse_srun_alloc_line(line: &str) -> Option<SrunAllocUpdate> {
    let rest = line.trim().strip_prefix("srun: job ")?;
    let (id_str, tail) = rest.split_once(' ')?;
    let id: u64 = id_str.parse().ok()?;
    if tail.starts_with("queued and waiting for resources") {
        Some(SrunAllocUpdate::Queued(id))
    } else if tail.starts_with("has been allocated resources") {
        Some(SrunAllocUpdate::Allocated(id))
    } else {
        None
    }
}

fn env_duration_secs(var: &str, default_secs: u64) -> Duration {
    Duration::from_secs(
        env::var(var)
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(default_secs),
    )
}

/// Waits for launched ranks to register. The `startup` window only counts once Slurm has granted
/// the allocation: while `srun` reports the job as queued we wait (up to `queue_cap`) for it to
/// start instead of failing after `startup` on a busy cluster.
async fn discover_ranks_queue_aware(
    coord: &TreeCoordinator,
    expected: Option<u32>,
    mut alloc_rx: watch::Receiver<SlurmAllocState>,
    startup: Duration,
    queue_cap: Duration,
) -> Result<RankSet> {
    let queue_deadline = tokio::time::Instant::now() + queue_cap;
    loop {
        let allocated_at_start = alloc_rx.borrow().allocated;
        // Fail fast (with the launcher's own error) if it exits before ranks register: the
        // stderr reader drops the watch sender at EOF, i.e. when the launcher terminates.
        let mut exit_rx = alloc_rx.clone();
        let discovery = tokio::select! {
            r = coord.wait_for_discovery(expected, Duration::from_millis(300), startup) => r,
            _ = async { exit_rx.wait_for(|_| false).await.is_err() } => {
                // Give in-flight registrations a moment in case ranks raced the exit.
                match coord
                    .wait_for_discovery(expected, Duration::from_millis(300), Duration::from_millis(500))
                    .await
                {
                    Ok(d) => Ok(d),
                    Err(_) => {
                        let tail = alloc_rx.borrow().stderr_tail.join("\n  ");
                        bail!(
                            "Launcher exited before any rank connected to the coordinator{}",
                            if tail.is_empty() {
                                String::new()
                            } else {
                                format!(":\n  {tail}")
                            }
                        );
                    }
                }
            }
        };
        match discovery {
            Ok(d) => return Ok(d),
            Err(e) => {
                let st = alloc_rx.borrow().clone();
                if st.queued && !st.allocated {
                    let job = st.job_id.unwrap_or(0);
                    tracing::info!("Slurm job {job} queued; waiting for allocation");
                    let waited = tokio::time::timeout_at(queue_deadline, async {
                        alloc_rx.wait_for(|s| s.allocated).await.is_ok()
                    })
                    .await;
                    match waited {
                        Ok(true) => continue,
                        Ok(false) => bail!("Launcher exited while Slurm job {job} was queued"),
                        Err(_) => bail!(
                            "Slurm job {job} still queued after {}s (MPIDBG_QUEUE_TIMEOUT)",
                            queue_cap.as_secs()
                        ),
                    }
                }
                if st.allocated && !allocated_at_start {
                    // Allocation was granted mid-window: give ranks a full startup window.
                    continue;
                }
                if !st.stderr_tail.is_empty() {
                    return Err(e.context(format!(
                        "launcher stderr:\n  {}",
                        st.stderr_tail.join("\n  ")
                    )));
                }
                return Err(e);
            }
        }
    }
}

/// Tears down a failed launch without orphaning a queued or running Slurm job.
async fn abort_launch(mut child: Child, alloc_rx: &watch::Receiver<SlurmAllocState>) {
    if let Some(pid) = child.id() {
        // SIGINT lets `srun` revoke a pending allocation / terminate its step cleanly.
        unsafe {
            libc::kill(pid as libc::pid_t, libc::SIGINT);
        }
    }
    if timeout(Duration::from_secs(3), child.wait()).await.is_err() {
        let _ = child.kill().await;
    }
    let job_id = alloc_rx.borrow().job_id;
    if let Some(id) = job_id {
        let _ = Command::new("scancel")
            .arg(id.to_string())
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .await;
    }
}

/// Folds truncated reports (no symbolized location: the rank was killed by the launcher's abort
/// while still writing its report) into the single complete finding with the same tool & kind.
pub fn merge_partial_sanitizer_reports(
    groups: &mut Vec<(RankSet, mpidbg_protocol::SanitizerReportWire)>,
) {
    let mut i = 0;
    while i < groups.len() {
        if groups[i].1.location.is_empty() {
            let (tool, kind) = (groups[i].1.tool.clone(), groups[i].1.kind.clone());
            let complete: Vec<usize> = groups
                .iter()
                .enumerate()
                .filter(|(j, (_, r))| {
                    *j != i && !r.location.is_empty() && r.tool == tool && r.kind == kind
                })
                .map(|(j, _)| j)
                .collect();
            if complete.len() == 1 {
                let (ranks, _) = groups.remove(i);
                let target = if complete[0] > i {
                    complete[0] - 1
                } else {
                    complete[0]
                };
                groups[target].0.union_assign(&ranks);
                continue;
            }
        }
        i += 1;
    }
}

/// Inspects an `srun` / launcher ELF binary for the classic `MPIR_Breakpoint` symbol address
/// (verified exported at `0x40a0b5` in `/usr/bin/srun` on `cl`).
pub fn find_mpir_breakpoint_symbol(launcher_elf: &Path) -> Result<Option<u64>> {
    use object::{Object, ObjectSymbol};
    let bytes = std::fs::read(launcher_elf)?;
    let obj = object::File::parse(&*bytes)?;
    for sym in obj.symbols().chain(obj.dynamic_symbols()) {
        if sym.name() == Ok("MPIR_Breakpoint") && sym.address() != 0 {
            return Ok(Some(sym.address()));
        }
    }
    Ok(None)
}

fn local_coord_hostname() -> String {
    if let Ok(h) = env::var("SLURMD_NODENAME") {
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

/// Resolves the sibling `mpidbg-daemon` binary next to `current_exe()`, falling back to `$PATH`.
pub fn locate_daemon_binary() -> PathBuf {
    if let Ok(override_bin) = env::var("MPIDBG_DAEMON_BIN") {
        return PathBuf::from(override_bin);
    }
    if let Ok(cur) = env::current_exe() {
        if let Some(dir) = cur.parent() {
            let sibling = dir.join("mpidbg-daemon");
            if sibling.is_file() {
                return sibling;
            }
            // Test executables live below `target/debug`: in `deps/`, or with Cargo 1.100 in
            // `build/<package>/<hash>/out/`.
            for up in dir.ancestors().skip(1).take(4) {
                let up_sibling = up.join("mpidbg-daemon");
                if up_sibling.is_file() {
                    return up_sibling;
                }
            }
        }
    }
    PathBuf::from("mpidbg-daemon")
}

/// What `mpidbg attach` attaches to.
enum AttachTarget {
    Slurm(u64),
    Pbs(String),
}

fn same_host(a: &str, b: &str) -> bool {
    a == b || a.split('.').next() == b.split('.').next()
}

/// Starts `mpidbg-daemon --attach-pbs-job ...` on `node`: directly if that is this node, else through `pbsdsh`
/// (inside a PBS job, where the TM interface works) or `ssh`. Fire and forget: the daemon connects back by itself.
fn spawn_pbs_node_daemon(
    node: &str,
    local_host: &str,
    daemon_bin: &Path,
    daemon_args: &[String],
    coord: &str,
    auth_token_hex: &str,
) {
    let mut run_args: Vec<String> = daemon_args.to_vec();
    run_args.extend(["--coord".into(), coord.to_string()]);
    let is_local = same_host(node, local_host);
    let mut cmd = if is_local {
        let mut c = Command::new(daemon_bin);
        c.args(&run_args).env(AUTH_TOKEN_ENV, auth_token_hex);
        c
    } else if env::var_os("PBS_JOBID").is_some() && which_in_path("pbsdsh") {
        let mut c = Command::new("pbsdsh");
        c.args(["-h", node, "env", "MPIDBG_INTERNAL_DAEMON=1"])
            .arg(daemon_bin)
            .args(&run_args)
            .arg("--auth-token-stdin");
        c
    } else {
        let mut c = Command::new("ssh");
        c.args(["-o", "BatchMode=yes", node]).arg(format!(
            "MPIDBG_INTERNAL_DAEMON=1 {} {} --auth-token-stdin",
            daemon_bin.display(),
            run_args.join(" ")
        ));
        c
    };
    cmd.env("MPIDBG_INTERNAL_DAEMON", "1")
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    if is_local {
        cmd.stdin(Stdio::null());
        let _ = cmd.spawn();
    } else {
        cmd.stdin(Stdio::piped());
        if let Ok(mut ch) = cmd.spawn() {
            if let Some(mut stdin) = ch.stdin.take() {
                let payload = format!("{auth_token_hex}\n");
                tokio::spawn(async move {
                    use tokio::io::AsyncWriteExt;
                    let _ = stdin.write_all(payload.as_bytes()).await;
                    let _ = stdin.shutdown().await;
                });
            }
        }
    }
}

fn which_in_path(prog: &str) -> bool {
    env::var_os("PATH").is_some_and(|p| env::split_paths(&p).any(|d| d.join(prog).is_file()))
}

/// Queries Slurm for the allocated compute hostnames of `job_id`.
pub async fn query_slurm_job_nodes(job_id: u64) -> Result<Vec<String>> {
    let sq = Command::new("squeue")
        .args(["-h", "-j", &job_id.to_string(), "-o", "%N"])
        .output()
        .await
        .context("Failed executing `squeue`")?;
    let nodelist = String::from_utf8_lossy(&sq.stdout).trim().to_string();
    if nodelist.is_empty() {
        bail!("Slurm job {job_id} is not active or has no allocated nodes");
    }

    let sc = Command::new("scontrol")
        .args(["show", "hostnames", &nodelist])
        .output()
        .await
        .context("Failed executing `scontrol show hostnames`")?;
    let hosts: Vec<String> = String::from_utf8_lossy(&sc.stdout)
        .lines()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    if hosts.is_empty() {
        bail!("`scontrol show hostnames {nodelist}` returned zero hosts");
    }
    Ok(hosts)
}

#[derive(Debug, Clone)]
pub enum SessionEvent {
    RanksStopped {
        ranks: RankSet,
        reason: StopReason,
        top_frame: Option<StackFrameWire>,
    },
    RanksExited {
        ranks: RankSet,
        reason: StopReason,
    },
    FaultAutoFocused {
        faulting: RankSet,
        signal_name: String,
    },
    TargetOutput {
        ranks: RankSet,
        is_stderr: bool,
        line: String,
    },
    /// Rank-aggregated tracepoint snapshot (`WI-012`).
    TraceHit {
        ranks: RankSet,
        bkpt_id: u32,
        values: String,
    },
    /// Every live member of barrierpoint `bkpt_id` has arrived and is held.
    BarrierComplete {
        bkpt_id: u32,
        ranks: RankSet,
    },
    NodeDisconnected {
        ranks: RankSet,
        reason: String,
    },
}

/// Structured heap error captured from `--heap-check` (`WI-079`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HeapErrorInfo {
    pub kind: String,
    pub summary: String,
    pub alloc_stack: Vec<String>,
    pub free_stack: Vec<String>,
    pub detect_stack: Vec<String>,
}

struct SessionSharedState {
    psets: PsetRegistry,
    exited: RankSet,
    latest_frames: HashMap<u32, StackFrameWire>,
    /// Device focus of ranks stopped in GPU code (`WI-015`).
    gpu_focus: HashMap<u32, mpidbg_protocol::GpuFocusWire>,
    /// `SIGSEGV: Segmentation fault` / `CUDA_EXCEPTION_14: Warp Illegal Address` per faulting rank.
    fault_reason: HashMap<u32, String>,
    /// Structured heap-check errors by rank (`WI-079`).
    heap_errors: HashMap<u32, HeapErrorInfo>,
    /// Active heap error & leak suppression rules (`WI-084`).
    heap_suppressions: crate::memory::HeapSuppressionList,
    /// Heap errors suppressed at runtime (`(ranks, info, rule_text)`, `WI-084`).
    suppressed_heap_errors: Vec<(RankSet, HeapErrorInfo, String)>,
    /// Custom allocator function names whose allocations are attributed to callers (`WI-083`).
    heap_custom_allocs: Vec<String>,
    /// How each exited rank ended (`normally` / `status 3`).
    exit_status: HashMap<u32, String>,
    /// Why a rank stopped when it is not a fault, e.g. a watchpoint hit with old/new value (`WI-028`).
    stop_notes: HashMap<u32, String>,
    breakpoints: HashMap<u32, BreakSpec>,
    preload_libs: Vec<PathBuf>,
    /// Barrierpoint id -> membership and arrivals (`WI-012`).
    barriers: HashMap<u32, BarrierState>,
    /// Most recent tracepoint snapshots (bounded ring).
    trace_log: std::collections::VecDeque<TraceRecord>,
    /// Sanitizer findings pushed by daemons when ranks exit (`WI-018`).
    sanitizer_cache: Vec<(RankSet, mpidbg_protocol::SanitizerReportWire)>,
    /// Final exit heap/GPU samples pushed proactively by daemons before step teardown (`WI-078`).
    exit_heap_samples: HashMap<u32, mpidbg_protocol::HeapSampleWire>,
    /// Breakpoints on error-raise functions (`WI-073`) and the ranks that stopped at one since the last capture.
    raise_bkpts: HashSet<u32>,
    raise_stopped: RankSet,
}

/// Arrival tracking for one barrierpoint.
#[derive(Debug, Clone, Default)]
pub struct BarrierState {
    pub members: RankSet,
    pub arrived: RankSet,
    pub complete: bool,
}

/// One rank-aggregated tracepoint snapshot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TraceRecord {
    pub bkpt_id: u32,
    pub ranks: RankSet,
    pub values: String,
}

/// Maximum tracepoint snapshots kept in the session ring buffer.
pub const TRACE_LOG_CAPACITY: usize = 20_000;

pub struct SessionController {
    coord: Arc<TreeCoordinator>,
    state: Arc<Mutex<SessionSharedState>>,
    state_tick_tx: watch::Sender<u64>,
    state_tick_rx: watch::Receiver<u64>,
    events_tx: broadcast::Sender<SessionEvent>,
    next_bkpt_id: AtomicU32,
    launcher_child: Mutex<Option<Child>>,
    attached_mode: bool,
    /// `set show-system-threads on`: include MPI/network runtime helper threads in stack trees.
    show_system_threads: std::sync::atomic::AtomicBool,
    /// Thread qualifier of the command being executed (`@[0-3].omp print x`) (`WI-027`).
    thread_scope: std::sync::Mutex<Option<mpidbg_protocol::ThreadSel>>,
    /// Instrumentation the job was launched with (`run --heap / --sanitizers`).
    launch_opts: Mutex<LaunchOptions>,
}

impl SessionController {
    /// Launches an MPI job (`mpirun ...` or `srun ...`) under wrapper control (`mpidbg run`),
    /// holding all ranks at `_start` (`StopReason::StartupHold`) before `main` or `MPI_Init` executes.
    pub async fn launch_wrapped(
        argv: &[String],
        daemon_bin: &Path,
        extra_env: &[(String, String)],
        cfg: TreeConfig,
    ) -> Result<Self> {
        Self::launch_wrapped_with(argv, daemon_bin, extra_env, cfg, LaunchOptions::default()).await
    }

    /// `launch_wrapped` with heap tracking / sanitizer capture (`WI-018`).
    pub async fn launch_wrapped_with(
        argv: &[String],
        daemon_bin: &Path,
        extra_env: &[(String, String)],
        cfg: TreeConfig,
        mut opts: LaunchOptions,
    ) -> Result<Self> {
        if opts.msgq && opts.msgq_lib.is_none() {
            opts.msgq_lib = Some(crate::queues::build_tracker(daemon_bin)?);
        }
        let host = local_coord_hostname();
        let bind_ip = resolve_cluster_host_ip(&host);
        let coord = Arc::new(TreeCoordinator::bind(&format!("{bind_ip}:0"), cfg).await?);

        let now_ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let session_id = format!("p{}-{now_ns}", std::process::id());
        let coord_addr_str = coord.listen_addr().to_string();

        let rewritten =
            rewrite_launch_command_with(argv, daemon_bin, &coord_addr_str, &session_id, &opts)?;

        if let Some(ref tracker_lib) = opts.msgq_lib {
            if let Some(shim_pos) = rewritten.args.iter().position(|a| a == "--rank-shim") {
                if let Some(rel_pos) = rewritten.args[shim_pos..].iter().position(|a| a == "--") {
                    if let Some(target_arg) = rewritten.args.get(shim_pos + rel_pos + 1) {
                        // A bare name is what the launcher would find on PATH; resolve it the same
                        // way so the check is not skipped silently (PR 17 review).
                        let target_path = if target_arg.contains('/') {
                            Some(std::path::PathBuf::from(target_arg))
                        } else {
                            std::env::var_os("PATH").and_then(|path| {
                                std::env::split_paths(&path)
                                    .map(|d| d.join(target_arg))
                                    .find(|c| c.is_file())
                            })
                        };
                        if let Some(target_path) = target_path.filter(|p| p.is_file()) {
                            crate::queues::check_fortran_int8_abi(&target_path, tracker_lib)?;
                        }
                    }
                }
            }
        }

        let mut cmd = Command::new(&rewritten.program);
        cmd.args(&rewritten.args)
            .env(AUTH_TOKEN_ENV, encode_auth_token(&coord.auth_token()))
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        for (k, v) in extra_env {
            cmd.env(k, v);
        }

        let mut child = cmd
            .spawn()
            .with_context(|| format!("Failed spawning launcher `{}`", rewritten.program))?;

        let (events_tx, _) = broadcast::channel(512);
        let (alloc_tx, alloc_rx) = watch::channel(SlurmAllocState::default());
        // Forward unattached launcher stdout/stderr lines into `TargetOutput`
        if let Some(stdout) = child.stdout.take() {
            let etx = events_tx.clone();
            tokio::spawn(async move {
                let mut lines = BufReader::new(stdout).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    let _ = etx.send(SessionEvent::TargetOutput {
                        ranks: RankSet::empty(),
                        is_stderr: false,
                        line,
                    });
                }
            });
        }
        if let Some(stderr) = child.stderr.take() {
            let etx = events_tx.clone();
            tokio::spawn(async move {
                let mut lines = BufReader::new(stderr).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    alloc_tx.send_modify(|st| {
                        if let Some(upd) = parse_srun_alloc_line(&line) {
                            st.apply(upd);
                        }
                        if st.stderr_tail.len() == STDERR_TAIL_LINES {
                            st.stderr_tail.remove(0);
                        }
                        st.stderr_tail.push(line.clone());
                    });
                    let _ = etx.send(SessionEvent::TargetOutput {
                        ranks: RankSet::empty(),
                        is_stderr: true,
                        line,
                    });
                }
            });
        }

        let unsol_rx = coord.subscribe_events();
        let discovered = match discover_ranks_queue_aware(
            &coord,
            rewritten.expected_ranks,
            alloc_rx.clone(),
            env_duration_secs("MPIDBG_STARTUP_TIMEOUT", 20),
            env_duration_secs("MPIDBG_QUEUE_TIMEOUT", 1800),
        )
        .await
        {
            Ok(d) => d,
            Err(e) => {
                abort_launch(child, &alloc_rx).await;
                return Err(e);
            }
        };

        let world_size = discovered
            .iter()
            .next_back()
            .map(|max_r| max_r + 1)
            .unwrap_or(1);

        // Do NOT pre-mark `discovered` as stopped: ranks are reachable as soon as they REGISTER,
        // but are only held once the daemon's `StartupHold` stop event arrives. Pre-marking let
        // `continue` race ahead of a late StartupHold event (seen on ARCHER2), which then
        // re-marked the resumed rank as stopped and made `continue` return immediately.
        let psets = PsetRegistry::new(world_size);

        let mut heap_suppressions = crate::memory::HeapSuppressionList::default();
        for arg in &opts.heap_suppressions {
            if let Err(e) = heap_suppressions.load_from_arg(arg) {
                tracing::warn!("ignoring invalid --heap-suppress `{arg}`: {e}");
            }
        }
        let shared = Arc::new(Mutex::new(SessionSharedState {
            psets,
            exited: RankSet::empty(),
            latest_frames: HashMap::new(),
            gpu_focus: HashMap::new(),
            fault_reason: HashMap::new(),
            heap_errors: HashMap::new(),
            heap_suppressions,
            suppressed_heap_errors: Vec::new(),
            heap_custom_allocs: opts.heap_custom_alloc.clone(),
            exit_status: HashMap::new(),
            stop_notes: HashMap::new(),
            breakpoints: HashMap::new(),
            preload_libs: Vec::new(),
            barriers: HashMap::new(),
            trace_log: std::collections::VecDeque::new(),
            sanitizer_cache: Vec::new(),
            exit_heap_samples: HashMap::new(),
            raise_bkpts: HashSet::new(),
            raise_stopped: RankSet::default(),
        }));
        let (state_tick_tx, state_tick_rx) = watch::channel(0u64);

        Self::spawn_event_pump(
            Arc::clone(&coord),
            Arc::clone(&shared),
            unsol_rx,
            state_tick_tx.clone(),
            events_tx.clone(),
        );

        let ctrl = Self {
            coord,
            state: shared,
            state_tick_tx,
            state_tick_rx,
            events_tx,
            next_bkpt_id: AtomicU32::new(1),
            launcher_child: Mutex::new(Some(child)),
            attached_mode: false,
            show_system_threads: std::sync::atomic::AtomicBool::new(false),
            thread_scope: std::sync::Mutex::new(None),
            launch_opts: Mutex::new(LaunchOptions::default()),
        };

        let initial_mem_threshold = opts.mem_threshold.clone();
        *ctrl.launch_opts.lock().unwrap() = opts;
        // Ensure all discovered ranks have transitioned to `$stopped` (`StartupHold`)
        if let Err(e) = ctrl
            .wait_until_all_stopped_or_exited(env_duration_secs("MPIDBG_STARTUP_TIMEOUT", 20))
            .await
        {
            let child = ctrl.launcher_child.lock().unwrap().take();
            if let Some(child) = child {
                abort_launch(child, &alloc_rx).await;
            }
            return Err(e);
        }
        if initial_mem_threshold.is_some() {
            ctrl.set_mem_threshold(initial_mem_threshold).await;
        }
        Ok(ctrl)
    }

    /// Attaches to a live running/hung Slurm job (`mpidbg attach --job <SLURM_JOB_ID>`)
    /// across all allocated compute nodes via `srun --jobid=<id> --overlap --ntasks-per-node=1`
    /// (with per-node `ssh` fallback), freezing all MPI ranks in `< 3 seconds`.
    pub async fn attach_slurm_job(job_id: u64, daemon_bin: &Path, cfg: TreeConfig) -> Result<Self> {
        Self::attach_job(AttachTarget::Slurm(job_id), daemon_bin, cfg).await
    }

    /// Attaches to a live PBS job (OpenPBS / PBS Professional / Torque), `mpidbg attach --pbs-job <ID>`.
    /// Nodes come from `$PBS_NODEFILE` (inside the job) or `qstat -f`; a node daemon is started on each node
    /// directly (this node), through `pbsdsh` (inside the job) or `ssh`, and finds the job's ranks by `$PBS_JOBID`.
    pub async fn attach_pbs_job(job_id: &str, daemon_bin: &Path, cfg: TreeConfig) -> Result<Self> {
        Self::attach_job(AttachTarget::Pbs(job_id.to_string()), daemon_bin, cfg).await
    }

    async fn attach_job(target: AttachTarget, daemon_bin: &Path, cfg: TreeConfig) -> Result<Self> {
        let (nodes, label) = match &target {
            AttachTarget::Slurm(id) => {
                (query_slurm_job_nodes(*id).await?, format!("Slurm job {id}"))
            }
            AttachTarget::Pbs(id) => (
                crate::scheduler::query_pbs_job_nodes(id).await?,
                format!("PBS job {id}"),
            ),
        };
        let num_nodes = nodes.len();

        let host = local_coord_hostname();
        let bind_ip = resolve_cluster_host_ip(&host);
        let coord = Arc::new(TreeCoordinator::bind(&format!("{bind_ip}:0"), cfg).await?);
        let coord_addr_str = coord.listen_addr().to_string();
        let auth_token_hex = encode_auth_token(&coord.auth_token());
        let unsol_rx = coord.subscribe_events();

        // What every node daemon is told: which job's ranks to adopt, and where the coordinator listens.
        let daemon_args: Vec<String> = match &target {
            AttachTarget::Slurm(id) => vec!["--attach-slurm-job".into(), id.to_string()],
            AttachTarget::Pbs(id) => vec!["--attach-pbs-job".into(), id.clone()],
        };

        let mut maybe_child = None;
        match &target {
            AttachTarget::Slurm(job_id) => {
                maybe_child = Command::new("srun")
                    .args([
                        &format!("--jobid={job_id}"),
                        "--overlap",
                        // When mpidbg itself runs inside another job step (e.g. `salloc ... srun -N1 -n1`),
                        // `srun` inherits that step's `SLURM_CPU_BIND` mask for *its* node; on any other node
                        // of the job Slurm rejects the daemon step ("CPU binding outside of job step
                        // allocation"). The daemon only ptraces ranks, so it needs no binding (BUG-016).
                        "--cpu-bind=none",
                        &format!("--nodes={num_nodes}"),
                        &format!("--ntasks={num_nodes}"),
                        "--ntasks-per-node=1",
                        "--time=00:05:00",
                        daemon_bin.to_str().unwrap_or("mpidbg-daemon"),
                    ])
                    .args(&daemon_args)
                    .args(["--coord", &coord_addr_str])
                    .env("MPIDBG_INTERNAL_DAEMON", "1")
                    .env(AUTH_TOKEN_ENV, &auth_token_hex)
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::piped())
                    .spawn()
                    .ok();
            }
            AttachTarget::Pbs(_) => {
                for node in &nodes {
                    spawn_pbs_node_daemon(
                        node,
                        &host,
                        daemon_bin,
                        &daemon_args,
                        &coord_addr_str,
                        &auth_token_hex,
                    );
                }
            }
        }

        // Wait up to 3.5s for all `num_nodes` node daemons to register; if `srun --overlap`
        // failed early, fall back to direct `ssh` to each allocated node!
        let deadline = tokio::time::Instant::now() + Duration::from_millis(3500);
        let mut ssh_fallback_triggered = false;
        loop {
            if coord.registered_nodes().len() >= num_nodes && !coord.reachable_ranks().is_empty() {
                break;
            }
            if let Some(ch) = maybe_child.as_mut() {
                if let Ok(Some(status)) = ch.try_wait() {
                    if !status.success() && !ssh_fallback_triggered {
                        ssh_fallback_triggered = true;
                        for node in &nodes {
                            if let Ok(mut ssh_ch) = Command::new("ssh")
                                .args([
                                    "-o",
                                    "BatchMode=yes",
                                    node,
                                    &format!(
                                        "MPIDBG_INTERNAL_DAEMON=1 {} {} --coord {} --auth-token-stdin",
                                        daemon_bin.display(),
                                        daemon_args.join(" "),
                                        coord_addr_str
                                    ),
                                ])
                                .stdin(Stdio::piped())
                                .stdout(Stdio::null())
                                .stderr(Stdio::null())
                                .spawn()
                            {
                                if let Some(mut stdin) = ssh_ch.stdin.take() {
                                    let payload = format!("{auth_token_hex}\n");
                                    tokio::spawn(async move {
                                        use tokio::io::AsyncWriteExt;
                                        let _ = stdin.write_all(payload.as_bytes()).await;
                                        let _ = stdin.shutdown().await;
                                    });
                                }
                            }
                        }
                    }
                }
            }
            if tokio::time::Instant::now() >= deadline {
                // Surface why the launcher step failed (e.g. a rejected `srun` option) instead of a bare timeout.
                let mut launcher_err = String::new();
                if let Some(ch) = maybe_child.as_mut() {
                    if matches!(ch.try_wait(), Ok(Some(_))) {
                        if let Some(mut e) = ch.stderr.take() {
                            let _ = timeout(
                                Duration::from_millis(300),
                                tokio::io::AsyncReadExt::read_to_string(&mut e, &mut launcher_err),
                            )
                            .await;
                        }
                    }
                }
                let launcher_err = launcher_err.trim();
                bail!(
                    "Timed out attaching to {label}: {}/{} node daemons connected, ranks={:?}{}",
                    coord.registered_nodes().len(),
                    num_nodes,
                    coord.reachable_ranks().0,
                    if launcher_err.is_empty() {
                        String::new()
                    } else {
                        format!("; launcher said: {launcher_err}")
                    }
                );
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }

        let discovered = coord.reachable_ranks();
        let world_size = discovered
            .iter()
            .next_back()
            .map(|max_r| max_r + 1)
            .unwrap_or(1);

        let mut psets = PsetRegistry::new(world_size);
        psets.mark_stopped(&discovered);

        let shared = Arc::new(Mutex::new(SessionSharedState {
            psets,
            exited: RankSet::empty(),
            latest_frames: HashMap::new(),
            gpu_focus: HashMap::new(),
            fault_reason: HashMap::new(),
            heap_errors: HashMap::new(),
            heap_suppressions: crate::memory::HeapSuppressionList::default(),
            suppressed_heap_errors: Vec::new(),
            heap_custom_allocs: Vec::new(),
            exit_status: HashMap::new(),
            stop_notes: HashMap::new(),
            breakpoints: HashMap::new(),
            preload_libs: Vec::new(),
            barriers: HashMap::new(),
            trace_log: std::collections::VecDeque::new(),
            sanitizer_cache: Vec::new(),
            exit_heap_samples: HashMap::new(),
            raise_bkpts: HashSet::new(),
            raise_stopped: RankSet::default(),
        }));
        let (state_tick_tx, state_tick_rx) = watch::channel(0u64);
        let (events_tx, _) = broadcast::channel(512);

        Self::spawn_event_pump(
            Arc::clone(&coord),
            Arc::clone(&shared),
            unsol_rx,
            state_tick_tx.clone(),
            events_tx.clone(),
        );

        Ok(Self {
            coord,
            state: shared,
            state_tick_tx,
            state_tick_rx,
            events_tx,
            next_bkpt_id: AtomicU32::new(1),
            launcher_child: Mutex::new(maybe_child),
            attached_mode: true,
            show_system_threads: std::sync::atomic::AtomicBool::new(false),
            thread_scope: std::sync::Mutex::new(None),
            launch_opts: Mutex::new(LaunchOptions::default()),
        })
    }

    fn spawn_event_pump(
        coord: Arc<TreeCoordinator>,
        shared: Arc<Mutex<SessionSharedState>>,
        mut unsol_rx: broadcast::Receiver<Vec<(RankSet, AggregatedPayload)>>,
        tick_tx: watch::Sender<u64>,
        events_tx: broadcast::Sender<SessionEvent>,
    ) {
        tokio::spawn(async move {
            let mut seq = 1u64;
            loop {
                let batch = match unsol_rx.recv().await {
                    Ok(b) => b,
                    // A burst (e.g. thousands of ranks stopping) can overrun the channel; skipping
                    // the lost batches is recoverable, exiting the pump would freeze the session.
                    Err(broadcast::error::RecvError::Lagged(n)) => {
                        tracing::warn!("session event pump lagged; {n} batch(es) dropped");
                        continue;
                    }
                    Err(broadcast::error::RecvError::Closed) => break,
                };
                let mut pause_survivors: Option<RankSet> = None;
                let mut resume_suppressed: Option<RankSet> = None;

                for (ranks, payload) in batch {
                    match payload {
                        AggregatedPayload::Stopped { reason, top_frame } => {
                            let is_exit = matches!(
                                reason,
                                StopReason::ExitedNormally | StopReason::Exited { .. }
                            );
                            // WI-084: check if a `--heap-check` stop matches an active suppression rule.
                            let mut suppressed_heap_resume = false;
                            if let StopReason::HeapError {
                                kind,
                                summary,
                                alloc_stack,
                                free_stack,
                                detect_stack,
                            } = &reason
                            {
                                let mut st = shared.lock().unwrap();
                                if let Some(rule) = st
                                    .heap_suppressions
                                    .matching_heap_error_rule(
                                        kind,
                                        alloc_stack,
                                        free_stack,
                                        detect_stack,
                                    )
                                    .map(str::to_string)
                                {
                                    let info = HeapErrorInfo {
                                        kind: kind.clone(),
                                        summary: summary.clone(),
                                        alloc_stack: alloc_stack.clone(),
                                        free_stack: free_stack.clone(),
                                        detect_stack: detect_stack.clone(),
                                    };
                                    st.suppressed_heap_errors.push((ranks.clone(), info, rule));
                                    let resumable = matches!(
                                        kind.as_str(),
                                        "BUFFER_OVERFLOW"
                                            | "BUFFER_UNDERFLOW"
                                            | "DOUBLE_FREE"
                                            | "INVALID_FREE"
                                            | "USE_AFTER_FREE_WRITE"
                                    );
                                    if resumable {
                                        st.psets.mark_running(&ranks);
                                        match &mut resume_suppressed {
                                            Some(rs) => rs.union_assign(&ranks),
                                            None => resume_suppressed = Some(ranks.clone()),
                                        }
                                        suppressed_heap_resume = true;
                                    }
                                }
                            }
                            if suppressed_heap_resume {
                                continue;
                            }
                            let fatal_sig = match &reason {
                                StopReason::SignalReceived { signal_name, .. }
                                    if matches!(
                                        signal_name.as_str(),
                                        "SIGSEGV" | "SIGFPE" | "SIGBUS" | "SIGILL" | "SIGABRT"
                                    ) || signal_name.starts_with("CUDA_EXCEPTION") =>
                                {
                                    Some(signal_name.clone())
                                }
                                StopReason::MemoryThreshold {
                                    warn_only: false, ..
                                } => Some("MEM_THRESHOLD".to_string()),
                                StopReason::HeapError { kind, .. } => Some(kind.clone()),
                                _ => None,
                            };

                            {
                                let mut st = shared.lock().unwrap();
                                if is_exit {
                                    // Only a debugger-attached rank reports its status; an unattached
                                    // one is reaped by the launcher before we can read it.
                                    if let StopReason::Exited { code } = &reason {
                                        let at = match top_frame.as_ref().map(|f| (&f.file, f.line))
                                        {
                                            Some((Some(file), Some(line))) => {
                                                format!(" at {file}:{line}")
                                            }
                                            _ => String::new(),
                                        };
                                        for r in ranks.iter() {
                                            st.exit_status.insert(r, format!("status {code}{at}"));
                                        }
                                    }
                                    st.exited.union_assign(&ranks);
                                    st.psets.mark_exited(&ranks);
                                } else {
                                    st.psets.mark_stopped(&ranks);
                                    if let StopReason::WatchpointTrigger {
                                        bkpt_id,
                                        expr,
                                        old,
                                        new,
                                        scope_exit,
                                    } = &reason
                                    {
                                        let note = if *scope_exit {
                                            format!("watchpoint #{bkpt_id} went out of scope")
                                        } else {
                                            let e = st
                                                .breakpoints
                                                .get(bkpt_id)
                                                .map(|b| b.location.clone())
                                                .unwrap_or_else(|| expr.clone());
                                            match (old, new) {
                                                (Some(o), Some(n)) => format!(
                                                    "watchpoint #{bkpt_id} `{e}`: {o} -> {n}"
                                                ),
                                                (None, Some(n)) => format!(
                                                    "watchpoint #{bkpt_id} `{e}` accessed: {n}"
                                                ),
                                                _ => {
                                                    format!("watchpoint #{bkpt_id} `{e}` triggered")
                                                }
                                            }
                                        };
                                        for r in ranks.iter() {
                                            st.stop_notes.insert(r, note.clone());
                                        }
                                    }
                                    // A non-fatal signal (typically the launcher's SIGTERM tearing the job down
                                    // after another rank died) deserves an explanation next to the stop.
                                    if let (
                                        StopReason::SignalReceived {
                                            signal_name,
                                            meaning,
                                        },
                                        None,
                                    ) = (&reason, &fatal_sig)
                                    {
                                        let note = if meaning.is_empty() {
                                            format!("received {signal_name}")
                                        } else {
                                            format!("received {signal_name} ({meaning})")
                                        };
                                        for r in ranks.iter() {
                                            st.stop_notes.insert(r, note.clone());
                                        }
                                    }
                                    if let StopReason::BreakpointHit { bkpt_id } = &reason {
                                        if let Some(b) = st.barriers.get_mut(bkpt_id) {
                                            b.arrived.union_assign(&ranks);
                                        }
                                        // An error raised (`WI-073`): freeze the other ranks too, so that a
                                        // `continue` returns now and the failing frame can be captured.
                                        if st.raise_bkpts.contains(bkpt_id) {
                                            st.raise_stopped.union_assign(&ranks);
                                            for r in ranks.iter() {
                                                st.stop_notes.insert(
                                                    r,
                                                    "raising an error (`frame user` selects the failing frame)"
                                                        .to_string(),
                                                );
                                            }
                                            let running = st.psets.running().clone();
                                            if !running.is_empty() && pause_survivors.is_none() {
                                                pause_survivors = Some(running);
                                            }
                                        }
                                    }
                                    if let Some(tf) = &top_frame {
                                        for r in ranks.iter() {
                                            st.latest_frames.insert(r, tf.clone());
                                        }
                                    }
                                    if let StopReason::MemoryThreshold {
                                        node,
                                        used_bytes,
                                        limit_bytes,
                                        threshold_label,
                                        warn_only: true,
                                    } = &reason
                                    {
                                        let note = format!(
                                            "MEMORY THRESHOLD WARNING ({threshold_label}) on {node}: used {} / limit {}",
                                            crate::memory::fmt_bytes(*used_bytes),
                                            crate::memory::fmt_bytes(*limit_bytes)
                                        );
                                        for r in ranks.iter() {
                                            st.stop_notes.insert(r, note.clone());
                                        }
                                    }
                                    if fatal_sig.is_some() {
                                        if let StopReason::SignalReceived {
                                            signal_name,
                                            meaning,
                                        } = &reason
                                        {
                                            let why = if meaning.is_empty() {
                                                signal_name.clone()
                                            } else {
                                                format!("{signal_name}: {meaning}")
                                            };
                                            for r in ranks.iter() {
                                                st.fault_reason.insert(r, why.clone());
                                            }
                                        } else if let StopReason::MemoryThreshold {
                                            node,
                                            used_bytes,
                                            limit_bytes,
                                            threshold_label,
                                            ..
                                        } = &reason
                                        {
                                            let why = format!(
                                                "MEM_THRESHOLD ({threshold_label}) on {node}: used {} / limit {}",
                                                crate::memory::fmt_bytes(*used_bytes),
                                                crate::memory::fmt_bytes(*limit_bytes)
                                            );
                                            for r in ranks.iter() {
                                                st.fault_reason.insert(r, why.clone());
                                            }
                                        } else if let StopReason::HeapError {
                                            kind,
                                            summary,
                                            alloc_stack,
                                            free_stack,
                                            detect_stack,
                                        } = &reason
                                        {
                                            let info = HeapErrorInfo {
                                                kind: kind.clone(),
                                                summary: summary.clone(),
                                                alloc_stack: alloc_stack.clone(),
                                                free_stack: free_stack.clone(),
                                                detect_stack: detect_stack.clone(),
                                            };
                                            for r in ranks.iter() {
                                                st.fault_reason.insert(r, summary.clone());
                                                st.stop_notes.insert(r, summary.clone());
                                                st.heap_errors.insert(r, info.clone());
                                            }
                                        }
                                        st.psets.mark_faulting(&ranks);
                                        let _ = st.psets.focus_expr("$faulting");
                                        let running_survivors = st.psets.running().clone();
                                        if !running_survivors.is_empty() {
                                            pause_survivors = Some(running_survivors);
                                        }
                                    }
                                }
                            }

                            if is_exit {
                                let _ = events_tx.send(SessionEvent::RanksExited { ranks, reason });
                            } else {
                                if let Some(sig) = fatal_sig {
                                    let faulting = shared.lock().unwrap().psets.faulting().clone();
                                    let _ = events_tx.send(SessionEvent::FaultAutoFocused {
                                        faulting,
                                        signal_name: sig,
                                    });
                                }
                                let _ = events_tx.send(SessionEvent::RanksStopped {
                                    ranks,
                                    reason,
                                    top_frame,
                                });
                            }
                        }
                        AggregatedPayload::GpuFocus(f) => {
                            let mut st = shared.lock().unwrap();
                            for r in ranks.iter() {
                                st.gpu_focus.insert(r, f.clone());
                            }
                        }
                        AggregatedPayload::SanitizerReport(rep) => {
                            let mut st = shared.lock().unwrap();
                            match st.sanitizer_cache.iter_mut().find(|(_, r)| *r == rep) {
                                Some((acc, _)) => acc.union_assign(&ranks),
                                None => st.sanitizer_cache.push((ranks, rep)),
                            }
                        }
                        AggregatedPayload::HeapSample(sample) => {
                            let mut st = shared.lock().unwrap();
                            for r in ranks.iter() {
                                st.exit_heap_samples.insert(r, sample.clone());
                            }
                        }
                        AggregatedPayload::TraceHit { bkpt_id, values } => {
                            {
                                let mut st = shared.lock().unwrap();
                                if st.trace_log.len() == TRACE_LOG_CAPACITY {
                                    st.trace_log.pop_front();
                                }
                                st.trace_log.push_back(TraceRecord {
                                    bkpt_id,
                                    ranks: ranks.clone(),
                                    values: values.clone(),
                                });
                            }
                            let _ = events_tx.send(SessionEvent::TraceHit {
                                ranks,
                                bkpt_id,
                                values,
                            });
                        }
                        AggregatedPayload::TargetOutput { is_stderr, line } => {
                            let _ = events_tx.send(SessionEvent::TargetOutput {
                                ranks,
                                is_stderr,
                                line,
                            });
                        }
                        AggregatedPayload::NodeDisconnected { reason } => {
                            {
                                let mut st = shared.lock().unwrap();
                                st.exited.union_assign(&ranks);
                            }
                            let _ =
                                events_tx.send(SessionEvent::NodeDisconnected { ranks, reason });
                        }
                        _ => {}
                    }
                }

                seq += 1;
                let _ = tick_tx.send(seq);

                // WI-084 / BUG-023: auto-resume ranks whose software heap-check error matched
                // --heap-suppress, and surface any Continue failure instead of silently leaving
                // stopped ranks marked running.
                if let Some(suppressed) = resume_suppressed {
                    let coord_clone = Arc::clone(&coord);
                    let shared_clone = Arc::clone(&shared);
                    let tick_clone = tick_tx.clone();
                    let events_clone = events_tx.clone();
                    tokio::spawn(async move {
                        let batches = coord_clone
                            .execute(&suppressed, DownstreamCmd::Continue, Duration::from_secs(5))
                            .await;
                        let mut failed = RankSet::empty();
                        let mut err_detail = String::new();
                        let mut resumed = RankSet::empty();
                        for (rs, payload) in batches {
                            match payload {
                                AggregatedPayload::Error { message } => {
                                    failed.union_assign(&rs);
                                    if err_detail.is_empty() {
                                        err_detail = message;
                                    }
                                }
                                _ => resumed.union_assign(&rs),
                            }
                        }
                        let missing = suppressed.difference(&resumed);
                        if !missing.is_empty() {
                            failed.union_assign(&missing);
                            if err_detail.is_empty() {
                                err_detail = "Continue timed out or returned no reply".into();
                            }
                        }
                        if !failed.is_empty() {
                            let note = format!(
                                "failed to auto-resume after suppressed heap error: {err_detail}"
                            );
                            tracing::warn!(
                                ranks = %mpidbg_core::format_rank_ranges(&failed),
                                error = %err_detail,
                                "suppressed heap error auto-resume failed"
                            );
                            {
                                let mut st = shared_clone.lock().unwrap();
                                st.psets.mark_stopped(&failed);
                                for r in failed.iter() {
                                    st.stop_notes.insert(r, note.clone());
                                }
                            }
                            let next = *tick_clone.borrow() + 1;
                            let _ = tick_clone.send(next);
                            let _ = events_clone.send(SessionEvent::RanksStopped {
                                ranks: failed,
                                reason: StopReason::Unknown(note),
                                top_frame: None,
                            });
                        }
                    });
                }

                // WI-007 Crash Triage: freeze surviving running ranks so MPI cascade errors don't obscure root cause!
                if let Some(survivors) = pause_survivors {
                    let coord_clone = Arc::clone(&coord);
                    tokio::spawn(async move {
                        let _ = coord_clone
                            .execute(&survivors, DownstreamCmd::Interrupt, Duration::from_secs(3))
                            .await;
                    });
                }
            }
        });
    }

    pub fn coordinator(&self) -> &TreeCoordinator {
        &self.coord
    }

    pub fn subscribe_events(&self) -> broadcast::Receiver<SessionEvent> {
        self.events_tx.subscribe()
    }

    pub fn is_attached_mode(&self) -> bool {
        self.attached_mode
    }

    pub fn with_psets<R>(&self, f: impl FnOnce(&PsetRegistry) -> R) -> R {
        let st = self.state.lock().unwrap();
        f(&st.psets)
    }

    pub fn with_psets_mut<R>(&self, f: impl FnOnce(&mut PsetRegistry) -> R) -> R {
        let mut st = self.state.lock().unwrap();
        let res = f(&mut st.psets);
        let next = *self.state_tick_tx.borrow() + 1;
        let _ = self.state_tick_tx.send(next);
        res
    }

    pub fn focused_ranks(&self) -> RankSet {
        self.state.lock().unwrap().psets.focused().1.clone()
    }

    pub fn exited_ranks(&self) -> RankSet {
        self.state.lock().unwrap().exited.clone()
    }

    /// Signal (and meaning) that made each faulting rank stop.
    pub fn stop_notes(&self) -> HashMap<u32, String> {
        self.state.lock().unwrap().stop_notes.clone()
    }

    pub fn exit_statuses(&self) -> HashMap<u32, String> {
        self.state.lock().unwrap().exit_status.clone()
    }

    pub fn fault_reasons(&self) -> HashMap<u32, String> {
        self.state.lock().unwrap().fault_reason.clone()
    }

    /// Device focus per rank stopped in GPU code (`WI-015`).
    pub fn gpu_focus(&self) -> HashMap<u32, mpidbg_protocol::GpuFocusWire> {
        self.state.lock().unwrap().gpu_focus.clone()
    }

    /// Queries (optionally after switching with a `cuda ...` / rocgdb focus command) the device
    /// focus of `target`; updates the cache and returns per-rank errors.
    pub async fn query_gpu_focus(
        &self,
        target: &RankSet,
        switch: Option<String>,
    ) -> Vec<(RankSet, String)> {
        let buckets = self
            .coord
            .execute(
                target,
                DownstreamCmd::GpuFocus { switch },
                Duration::from_secs(20),
            )
            .await;
        let mut errors = Vec::new();
        let mut st = self.state.lock().unwrap();
        for (rs, p) in buckets {
            match p {
                AggregatedPayload::GpuFocus(f) => {
                    for r in rs.iter() {
                        st.gpu_focus.insert(r, f.clone());
                    }
                }
                AggregatedPayload::NoData => {
                    for r in rs.iter() {
                        st.gpu_focus.remove(&r);
                    }
                }
                AggregatedPayload::Error { message } => errors.push((rs, message)),
                _ => {}
            }
        }
        errors
    }

    pub fn latest_frames(&self) -> HashMap<u32, StackFrameWire> {
        self.state.lock().unwrap().latest_frames.clone()
    }

    /// Barrierpoint arrival state (`id -> state`), for `info break` / UI.
    pub fn barrier_states(&self) -> Vec<(u32, BarrierState)> {
        let mut v: Vec<(u32, BarrierState)> = self
            .state
            .lock()
            .unwrap()
            .barriers
            .iter()
            .map(|(k, b)| (*k, b.clone()))
            .collect();
        v.sort_by_key(|(k, _)| *k);
        v
    }

    /// Snapshot of the most recent `limit` tracepoint records (oldest first).
    pub fn trace_log(&self, limit: usize) -> Vec<TraceRecord> {
        let st = self.state.lock().unwrap();
        let skip = st.trace_log.len().saturating_sub(limit);
        st.trace_log.iter().skip(skip).cloned().collect()
    }

    /// Marks barriers whose live members have all arrived as complete (once per round) and
    /// emits `BarrierComplete` for each.
    pub fn check_barriers(&self) -> Vec<(u32, RankSet)> {
        let mut done = Vec::new();
        {
            let mut st = self.state.lock().unwrap();
            let exited = st.exited.clone();
            for (id, b) in st.barriers.iter_mut() {
                let live = &b.members - &exited;
                if !b.complete && !live.is_empty() && (&live - &b.arrived).is_empty() {
                    b.complete = true;
                    done.push((*id, live));
                }
            }
        }
        for (id, ranks) in &done {
            let _ = self.events_tx.send(SessionEvent::BarrierComplete {
                bkpt_id: *id,
                ranks: ranks.clone(),
            });
        }
        done
    }

    pub fn breakpoints(&self) -> Vec<BreakSpec> {
        let mut list: Vec<BreakSpec> = self
            .state
            .lock()
            .unwrap()
            .breakpoints
            .values()
            .cloned()
            .collect();
        list.sort_by_key(|b| b.id);
        list
    }

    /// Inserts a breakpoint across `target` ranks (typically `$all` or focused `pset`).
    pub async fn insert_breakpoint(
        &self,
        target: &RankSet,
        location: &str,
        condition: Option<String>,
        temporary: bool,
    ) -> (u32, Vec<(RankSet, AggregatedPayload)>) {
        self.insert_action_point(target, location, condition, temporary, BreakKind::Stop)
            .await
    }

    /// Inserts a breakpoint, barrierpoint or tracepoint across `target` ranks (`WI-012`).
    pub async fn insert_action_point(
        &self,
        target: &RankSet,
        location: &str,
        condition: Option<String>,
        temporary: bool,
        kind: BreakKind,
    ) -> (u32, Vec<(RankSet, AggregatedPayload)>) {
        let id = self.next_bkpt_id.fetch_add(1, Ordering::Relaxed);
        let spec = BreakSpec {
            id,
            location: location.to_string(),
            condition,
            temporary,
            kind: kind.clone(),
        };
        {
            let mut st = self.state.lock().unwrap();
            st.breakpoints.insert(id, spec.clone());
            if kind == BreakKind::Barrier {
                let members = target - &st.exited;
                st.barriers.insert(
                    id,
                    BarrierState {
                        members,
                        ..Default::default()
                    },
                );
            }
        }
        let res = self
            .coord
            .execute(
                target,
                DownstreamCmd::InsertBreak(spec),
                // The first breakpoint attaches GDB to every rank (~0.5 s each, 16 at a time per node).
                Duration::from_secs(90),
            )
            .await;
        (id, res)
    }

    /// Arms first-raise breakpoints (`WI-073`) on the live ranks of `target`; returns the breakpoint ids. A function
    /// that does not exist in the program leaves a pending breakpoint that never triggers.
    pub async fn arm_raise_breakpoints(
        &self,
        target: &RankSet,
        specs: &[crate::raise::RaiseSpec],
    ) -> Vec<u32> {
        let live = target - &self.exited_ranks();
        let mut ids = Vec::new();
        for spec in specs {
            let (id, _) = self
                .insert_breakpoint(&live, &spec.location, spec.condition.clone(), false)
                .await;
            self.state.lock().unwrap().raise_bkpts.insert(id);
            ids.push(id);
        }
        ids
    }

    /// Removes every first-raise breakpoint (after the first raise has been captured).
    pub async fn disarm_raise_breakpoints(&self) {
        let ids: Vec<u32> = {
            let mut st = self.state.lock().unwrap();
            st.raise_bkpts.drain().collect()
        };
        let live = self
            .with_psets(|ps| ps.all().clone())
            .difference(&self.exited_ranks());
        for id in ids {
            let _ = self.delete_breakpoint(&live, id).await;
        }
    }

    /// Live ranks that are stopped at a first-raise breakpoint and have not been captured yet.
    pub fn raise_stopped(&self) -> RankSet {
        let st = self.state.lock().unwrap();
        &(&st.raise_stopped - &st.exited) & st.psets.stopped()
    }

    pub fn clear_raise_stops(&self) {
        self.state.lock().unwrap().raise_stopped = RankSet::default();
    }

    pub async fn delete_breakpoint(
        &self,
        target: &RankSet,
        id: u32,
    ) -> Vec<(RankSet, AggregatedPayload)> {
        {
            let mut st = self.state.lock().unwrap();
            st.breakpoints.remove(&id);
            st.barriers.remove(&id);
        }
        self.coord
            .execute(
                target,
                DownstreamCmd::DeleteBreak { id },
                Duration::from_secs(5),
            )
            .await
    }

    pub async fn continue_ranks(&self, target: &RankSet) -> Vec<(RankSet, AggregatedPayload)> {
        let active_target = {
            let mut st = self.state.lock().unwrap();
            let mut t = target - &st.exited;
            // Barrierpoint semantics: ranks waiting at an *incomplete* barrier stay held; a
            // complete barrier releases all its members together (and re-arms).
            let exited = st.exited.clone();
            for b in st.barriers.values_mut() {
                let live = &b.members - &exited;
                if !live.is_empty() && (&live - &b.arrived).is_empty() {
                    b.arrived = RankSet::empty();
                    b.complete = false;
                } else {
                    t = &t - &b.arrived;
                }
            }
            st.psets.mark_running(&t);
            for r in t.iter() {
                st.gpu_focus.remove(&r);
                st.fault_reason.remove(&r);
                st.stop_notes.remove(&r);
            }
            t
        };
        if active_target.is_empty() {
            return Vec::new();
        }
        self.coord
            .execute(
                &active_target,
                DownstreamCmd::Continue,
                Duration::from_secs(60),
            )
            .await
    }

    pub async fn step_cmd(
        &self,
        target: &RankSet,
        cmd: DownstreamCmd,
    ) -> Vec<(RankSet, AggregatedPayload)> {
        let active_target = {
            let mut st = self.state.lock().unwrap();
            let t = target - &st.exited;
            st.psets.mark_running(&t);
            for r in t.iter() {
                st.gpu_focus.remove(&r);
                st.fault_reason.remove(&r);
                st.stop_notes.remove(&r);
            }
            t
        };
        let res = self
            .coord
            .execute(&active_target, cmd, Duration::from_secs(10))
            .await;
        // A rank whose step command was refused (`finish` in the outermost frame, GDB error) never
        // resumed and will never report a stop: put it back, or the caller waits for it forever.
        let mut refused = RankSet::default();
        for (ranks, payload) in &res {
            if matches!(payload, AggregatedPayload::Error { .. }) {
                refused = &refused | ranks;
            }
        }
        if !refused.is_empty() {
            self.state.lock().unwrap().psets.mark_stopped(&refused);
        }
        res
    }

    /// Reads `bytes` bytes at `addr_expr` from every rank of `target` (`WI-019`).
    pub async fn read_arrays(
        &self,
        target: &RankSet,
        addr_expr: &str,
        bytes: u64,
    ) -> Vec<(RankSet, AggregatedPayload)> {
        self.coord
            .execute(
                target,
                DownstreamCmd::ReadArray {
                    addr_expr: addr_expr.to_string(),
                    bytes,
                },
                Duration::from_secs(60),
            )
            .await
    }

    pub async fn interrupt_ranks(&self, target: &RankSet) -> Vec<(RankSet, AggregatedPayload)> {
        let active_target = target - &self.exited_ranks();
        self.coord
            .execute(
                &active_target,
                DownstreamCmd::Interrupt,
                Duration::from_secs(5),
            )
            .await
    }

    pub async fn evaluate_expr(
        &self,
        target: &RankSet,
        expr: &str,
    ) -> Vec<(RankSet, AggregatedPayload)> {
        let active_target = target - &self.exited_ranks();
        self.coord
            .execute(
                &active_target,
                self.thread_wrap(DownstreamCmd::EvaluateExpr {
                    expr: expr.to_string(),
                }),
                Duration::from_secs(10),
            )
            .await
    }

    /// In-tree cross-rank statistics for `expr` over `target` (`WI-010`). Returns the merged
    /// summary (if any rank answered) plus any non-stats buckets (e.g. disconnected nodes).
    pub async fn evaluate_stats(
        &self,
        target: &RankSet,
        expr: &str,
        bins: u32,
    ) -> (
        Option<mpidbg_protocol::VarStatsWire>,
        Vec<(RankSet, AggregatedPayload)>,
    ) {
        let active_target = target - &self.exited_ranks();
        let world_size = self.with_psets(|ps| ps.world_size());
        let buckets = self
            .coord
            .execute(
                &active_target,
                DownstreamCmd::EvaluateStats {
                    expr: expr.to_string(),
                    world_size,
                    bins,
                },
                Duration::from_secs(20),
            )
            .await;
        let mut merged: Option<mpidbg_protocol::VarStatsWire> = None;
        let mut others = Vec::new();
        for (rs, p) in buckets {
            match p {
                AggregatedPayload::VarStats(w) => match &mut merged {
                    Some(m) => mpidbg_core::merge_var_stats(m, &w),
                    None => merged = Some(w),
                },
                other => others.push((rs, other)),
            }
        }
        (merged, others)
    }

    pub async fn fetch_locals(&self, target: &RankSet) -> Vec<(RankSet, AggregatedPayload)> {
        let active_target = target - &self.exited_ranks();
        self.coord
            .execute(
                &active_target,
                self.thread_wrap(DownstreamCmd::ListLocals),
                Duration::from_secs(10),
            )
            .await
    }

    /// Values of the program's integer-like globals on `target` (`WI-074`), as `LocalsList`
    /// buckets. The first call on a node parses the executable's DWARF, hence the longer timeout.
    pub async fn fetch_globals(&self, target: &RankSet) -> Vec<(RankSet, AggregatedPayload)> {
        let active_target = target - &self.exited_ranks();
        self.coord
            .execute(
                &active_target,
                DownstreamCmd::ListGlobals,
                Duration::from_secs(30),
            )
            .await
    }

    /// One step of the differential run's function tracing on `target` (`WI-060`), as `LocalsList`
    /// buckets. The first call per node parses the executable's DWARF and sets up every
    /// breakpoint, hence the long timeout.
    pub async fn trace(
        &self,
        target: &RankSet,
        action: mpidbg_protocol::TraceAction,
    ) -> Vec<(RankSet, AggregatedPayload)> {
        let wait = match &action {
            mpidbg_protocol::TraceAction::Setup { .. } => Duration::from_secs(600),
            mpidbg_protocol::TraceAction::Saturate => Duration::from_secs(60),
            mpidbg_protocol::TraceAction::Collect => Duration::from_secs(120),
        };
        self.trace_within(target, action, wait).await
    }

    /// [`trace`](Self::trace) with an explicit timeout: reading the counters back takes time that grows with the
    /// square of the number of traced functions (`WI-076`: 300 functions 9 s, 700 functions 50 s).
    pub async fn trace_within(
        &self,
        target: &RankSet,
        action: mpidbg_protocol::TraceAction,
        wait: Duration,
    ) -> Vec<(RankSet, AggregatedPayload)> {
        let active_target = target - &self.exited_ranks();
        self.coord
            .execute(&active_target, DownstreamCmd::Trace(action), wait)
            .await
    }

    /// Selects or queries a stack frame across `target` (`WI-031`), updating `latest_frames` so
    /// `source`, `locals`, and the TUI Source Viewer immediately reflect the selected frame.
    pub async fn select_frame(
        &self,
        target: &RankSet,
        selector: mpidbg_protocol::FrameSelector,
    ) -> Vec<(RankSet, AggregatedPayload)> {
        let active_target = target - &self.exited_ranks();
        let buckets = self
            .coord
            .execute(
                &active_target,
                DownstreamCmd::SelectFrame { selector },
                Duration::from_secs(10),
            )
            .await;
        {
            let mut st = self.state.lock().unwrap();
            for (rs, payload) in &buckets {
                if let AggregatedPayload::FrameSelected { frame } = payload {
                    for r in rs.iter() {
                        st.latest_frames.insert(r, frame.clone());
                    }
                }
            }
        }
        buckets
    }

    /// Queries stacks across `target` and merges them into a `ParallelStackTree` (`STAT`-style).
    pub fn launch_options(&self) -> LaunchOptions {
        self.launch_opts.lock().unwrap().clone()
    }

    /// Arms or disarms the per-node pre-OOM memory threshold monitor across all ranks (`WI-081`).
    pub async fn set_mem_threshold(&self, threshold: Option<mpidbg_protocol::MemThresholdWire>) {
        self.launch_opts.lock().unwrap().mem_threshold = threshold.clone();
        let all = self.with_psets(|ps| ps.all().clone());
        if all.is_empty() {
            return;
        }
        let _ = self
            .coord
            .execute(
                &all,
                DownstreamCmd::SetMemThreshold { threshold },
                Duration::from_secs(10),
            )
            .await;
    }

    /// Message queues of every live rank (`WI-011`), with unexpected messages derived from the
    /// `PMPI` tracker's counters. Returns the per-rank snapshots and per-rank-set errors.
    pub async fn message_queues(
        &self,
    ) -> (
        BTreeMap<u32, mpidbg_protocol::MsgQueueWire>,
        Vec<(RankSet, String)>,
    ) {
        let live = self
            .with_psets(|ps| ps.all().clone())
            .difference(&self.exited_ranks());
        let mut snaps = BTreeMap::new();
        let mut errors = Vec::new();
        if live.is_empty() {
            return (snaps, errors);
        }
        let buckets = self
            .coord
            .execute(&live, DownstreamCmd::MessageQueues, Duration::from_secs(60))
            .await;
        for (rs, p) in buckets {
            match p {
                AggregatedPayload::MsgQueues(q) => {
                    for r in rs.iter() {
                        snaps.insert(r, q.clone());
                    }
                }
                AggregatedPayload::Error { message } => errors.push((rs, message)),
                _ => {}
            }
        }
        mpidbg_core::derive_unexpected(&mut snaps);
        (snaps, errors)
    }

    /// Re-reads the communicators the ranks report and installs them for `comm(..)` / `cart[..]`
    /// expressions (`WI-017`). Returns the snapshots they were built from.
    pub async fn refresh_topology(&self) -> BTreeMap<u32, mpidbg_protocol::MsgQueueWire> {
        let (snaps, _errors) = self.message_queues().await;
        let topo = mpidbg_core::build_topology(&snaps);
        self.with_psets_mut(|ps| ps.set_topology(topo));
        snaps
    }

    /// Collective calls that disagree between ranks, from the tracker's per-rank call history; includes ranks
    /// that already exited (`WI-042`). Needs `run --msgq`.
    pub async fn collective_history_mismatches(&self) -> Vec<String> {
        let all = self.with_psets(|ps| ps.all().clone());
        if all.is_empty() {
            return Vec::new();
        }
        let buckets = self
            .coord
            .execute(&all, DownstreamCmd::MessageQueues, Duration::from_secs(30))
            .await;
        let mut snaps = BTreeMap::new();
        for (rs, p) in buckets {
            if let AggregatedPayload::MsgQueues(q) = p {
                for r in rs.iter() {
                    snaps.insert(r, q.clone());
                }
            }
        }
        let mut out = mpidbg_core::collective_history_mismatches(&snaps);
        out.extend(
            mpidbg_core::wrong_round_matches(&snaps)
                .into_iter()
                .map(|f| format!("{}{f}", mpidbg_core::ROUND_FINDING)),
        );
        out.extend(mpidbg_core::p2p_history_mismatches(&snaps));
        out
    }

    /// Message queues plus the wait-for-graph analysis over all live ranks.
    pub async fn deadlock_analysis(
        &self,
    ) -> (
        BTreeMap<u32, mpidbg_protocol::MsgQueueWire>,
        mpidbg_core::DeadlockReport,
        Vec<(RankSet, String)>,
    ) {
        let (snaps, errors) = self.message_queues().await;
        let world = self.with_psets(|ps| ps.world_size());
        let report = mpidbg_core::analyze_deadlock(&snaps, &self.exited_ranks(), world);
        (snaps, report, errors)
    }

    /// Per-rank heap counters (`run --heap`), expanded to one entry per rank.
    /// Falls back to proactively pushed exit samples when ranks have exited (e.g. after Slurm
    /// `proctrack/cgroup` tears down the step's node daemon).
    pub async fn heap_samples(
        &self,
        target: &RankSet,
    ) -> Vec<(u32, mpidbg_protocol::HeapSampleWire)> {
        let mut by_rank: std::collections::BTreeMap<u32, mpidbg_protocol::HeapSampleWire> =
            std::collections::BTreeMap::new();
        let mut live_query = RankSet::empty();
        {
            let st = self.state.lock().unwrap();
            for r in target.iter() {
                if let Some(cached) = st.exit_heap_samples.get(&r) {
                    by_rank.insert(r, cached.clone());
                } else {
                    live_query.insert(r);
                }
            }
        }
        if !live_query.is_empty() {
            let buckets = self
                .coord
                .execute(
                    &live_query,
                    DownstreamCmd::HeapStats,
                    Duration::from_secs(5),
                )
                .await;
            for (rs, p) in buckets {
                if let AggregatedPayload::HeapSample(s) = p {
                    for r in rs.iter() {
                        by_rank.insert(r, s.clone());
                    }
                }
            }
            // Re-check cache in case a rank exited and pushed its sample during the RPC.
            let st = self.state.lock().unwrap();
            for r in live_query.iter() {
                if let std::collections::btree_map::Entry::Vacant(e) = by_rank.entry(r) {
                    if let Some(cached) = st.exit_heap_samples.get(&r) {
                        e.insert(cached.clone());
                    }
                }
            }
        }
        by_rank.into_iter().collect()
    }

    /// Distinct sanitizer findings with the ranks that hit each (`run --sanitizers`).
    pub async fn sanitizer_reports(
        &self,
        target: &RankSet,
    ) -> Vec<(RankSet, mpidbg_protocol::SanitizerReportWire)> {
        let buckets = self
            .coord
            .execute(
                target,
                DownstreamCmd::SanitizerReports,
                Duration::from_secs(5),
            )
            .await;
        let mut out: Vec<(RankSet, mpidbg_protocol::SanitizerReportWire)> =
            self.state.lock().unwrap().sanitizer_cache.clone();
        for (rs, p) in buckets {
            if let AggregatedPayload::SanitizerReport(rep) = p {
                match out.iter_mut().find(|(_, r)| *r == rep) {
                    Some((acc, _)) => acc.union_assign(&rs),
                    None => out.push((rs, rep)),
                }
            }
        }
        merge_partial_sanitizer_reports(&mut out);
        out.sort_by_key(|(rs, _)| std::cmp::Reverse(rs.len()));
        out
    }

    /// Structured heap-check errors captured on faulting ranks (`WI-079`).
    pub fn heap_errors(&self) -> HashMap<u32, HeapErrorInfo> {
        self.state.lock().unwrap().heap_errors.clone()
    }

    /// Active heap error & leak suppression list (`WI-084`).
    pub fn heap_suppressions(&self) -> crate::memory::HeapSuppressionList {
        self.state.lock().unwrap().heap_suppressions.clone()
    }

    /// Adds a heap suppression rule or file (`WI-084`), returning the number of rules added.
    pub fn add_heap_suppression(&self, arg: &str) -> Result<usize, String> {
        self.state
            .lock()
            .unwrap()
            .heap_suppressions
            .load_from_arg(arg)
    }

    /// Replaces the active heap suppression list (`WI-084`).
    pub fn set_heap_suppressions(&self, list: crate::memory::HeapSuppressionList) {
        self.state.lock().unwrap().heap_suppressions = list;
    }

    /// Clears all active heap suppression rules (`WI-084`).
    pub fn clear_heap_suppressions(&self) {
        self.state.lock().unwrap().heap_suppressions.rules.clear();
    }

    /// Runtime-suppressed heap errors (`(ranks, info, matched_rule)`, `WI-084`).
    pub fn suppressed_heap_errors(&self) -> Vec<(RankSet, HeapErrorInfo, String)> {
        self.state.lock().unwrap().suppressed_heap_errors.clone()
    }

    /// Custom allocator names credited to their callers (`WI-083`).
    pub fn heap_custom_allocs(&self) -> Vec<String> {
        self.state.lock().unwrap().heap_custom_allocs.clone()
    }

    /// Adds custom allocator name(s) (`WI-083`).
    pub fn add_heap_custom_alloc(&self, names: &[String]) {
        let mut st = self.state.lock().unwrap();
        for n in names {
            let t = n.trim();
            if !t.is_empty() && !st.heap_custom_allocs.iter().any(|x| x == t) {
                st.heap_custom_allocs.push(t.to_string());
            }
        }
    }

    /// Clears custom allocator names (`WI-083`).
    pub fn clear_heap_custom_allocs(&self) {
        self.state.lock().unwrap().heap_custom_allocs.clear();
    }

    /// Classifies a pointer expression on every rank in `target` (`ptrinfo <expr>`, `WI-080`).
    /// Any rank that does not reply within the timeout is reported explicitly as an error (`WI-105`).
    pub async fn inspect_pointer(
        &self,
        target: &RankSet,
        expr: &str,
    ) -> Vec<(RankSet, AggregatedPayload)> {
        let mut replies = self
            .coord
            .execute(
                target,
                DownstreamCmd::InspectPointer {
                    expr: expr.to_string(),
                },
                Duration::from_secs(30),
            )
            .await;
        let mut replied = RankSet::empty();
        for (rs, _) in &replies {
            replied.union_assign(rs);
        }
        let missing = target.difference(&replied);
        if !missing.is_empty() {
            replies.push((
                missing,
                AggregatedPayload::Error {
                    message: "ptrinfo timed out waiting for rank reply".into(),
                },
            ));
        }
        replies
    }

    /// Dynamically injects `libmpidbg_heap_tracker.so` into already-running ranks via GDB
    /// inferior call + PLT/GOT hot-patching (`attach --heap` / `heap enable`, `WI-085`).
    /// Any rank that does not reply within the timeout is reported explicitly as an error (`WI-105`).
    pub async fn enable_heap_tracking(
        &self,
        target: &RankSet,
        check_spec: Option<String>,
    ) -> Vec<(RankSet, AggregatedPayload)> {
        let mut replies = self
            .coord
            .execute(
                target,
                DownstreamCmd::EnableHeapTracking {
                    check_spec: check_spec.clone(),
                },
                Duration::from_secs(30),
            )
            .await;
        let mut replied = RankSet::empty();
        for (rs, _) in &replies {
            replied.union_assign(rs);
        }
        let missing = target.difference(&replied);
        if !missing.is_empty() {
            replies.push((
                missing,
                AggregatedPayload::Error {
                    message: "heap enable timed out waiting for rank reply".into(),
                },
            ));
        }
        let any_ok = replies
            .iter()
            .any(|(_, p)| matches!(p, AggregatedPayload::EvalResult { .. }));
        if any_ok {
            let mut opts = self.launch_opts.lock().unwrap();
            opts.heap = true;
            if check_spec.is_some() {
                opts.heap_check = check_spec;
            }
        }
        replies
    }

    pub fn set_thread_scope(&self, sel: Option<mpidbg_protocol::ThreadSel>) {
        *self.thread_scope.lock().unwrap() = sel;
    }

    /// Wraps `cmd` for the thread-qualified command in flight, if any.
    fn thread_wrap(&self, cmd: DownstreamCmd) -> DownstreamCmd {
        match *self.thread_scope.lock().unwrap() {
            Some(sel) => DownstreamCmd::OnThread {
                sel,
                cmd: Box::new(cmd),
            },
            None => cmd,
        }
    }

    pub fn set_show_system_threads(&self, on: bool) {
        self.show_system_threads.store(on, Ordering::Relaxed);
    }

    pub fn show_system_threads(&self) -> bool {
        self.show_system_threads.load(Ordering::Relaxed)
    }

    pub async fn fetch_parallel_stack_tree(
        &self,
        target: &RankSet,
        max_depth: u32,
    ) -> ParallelStackTree {
        self.fetch_stack_tree_and_errors(target, max_depth).await.0
    }

    /// The parallel stack tree, and why the ranks missing from it have no stack.
    pub async fn fetch_stack_tree_and_errors(
        &self,
        target: &RankSet,
        max_depth: u32,
    ) -> (ParallelStackTree, Vec<(RankSet, String)>) {
        let scope = if self.show_system_threads() {
            ThreadScope::All
        } else {
            ThreadScope::User
        };
        let buckets = self.fetch_stacks(target, max_depth, scope).await;
        let mut tree = ParallelStackTree::new();
        let mut errors: Vec<(RankSet, String)> = Vec::new();
        for (rs, payload) in buckets {
            match payload {
                AggregatedPayload::StackTrace { frames } => tree.insert_trace(&rs, &frames),
                AggregatedPayload::ThreadStacks { threads } => {
                    for t in &threads {
                        tree.insert_thread_trace(
                            &rs,
                            &t.frames,
                            1,
                            mpidbg_core::group_label(t.kind),
                        );
                    }
                }
                AggregatedPayload::Error { message } => {
                    match errors.iter_mut().find(|(_, m)| *m == message) {
                        Some((acc, _)) => acc.union_assign(&rs),
                        None => errors.push((rs, message)),
                    }
                }
                _ => {}
            }
        }
        tree.finalize_order();
        (tree, errors)
    }

    async fn fetch_stacks(
        &self,
        target: &RankSet,
        max_depth: u32,
        threads: ThreadScope,
    ) -> Vec<(RankSet, AggregatedPayload)> {
        let active_target = target - &self.exited_ranks();
        self.coord
            .execute(
                &active_target,
                self.thread_wrap(DownstreamCmd::FetchStacks { max_depth, threads }),
                Duration::from_secs(10),
            )
            .await
    }

    /// Per-rank thread composition (`threads` command): `(ranks, [(kind, count)])` buckets.
    pub async fn thread_summary(
        &self,
        target: &RankSet,
    ) -> Vec<(RankSet, Vec<(ThreadKind, usize)>)> {
        let buckets = self.fetch_stacks(target, 8, ThreadScope::All).await;
        let mut by_mix: Vec<(Vec<(ThreadKind, usize)>, RankSet)> = Vec::new();
        for (rs, payload) in buckets {
            let mix = match payload {
                AggregatedPayload::ThreadStacks { threads } => {
                    let mut counts: std::collections::BTreeMap<ThreadKind, usize> =
                        Default::default();
                    for t in threads {
                        *counts.entry(t.kind).or_default() += 1;
                    }
                    counts.into_iter().collect::<Vec<_>>()
                }
                AggregatedPayload::StackTrace { .. } => vec![(ThreadKind::Main, 1)],
                _ => continue,
            };
            match by_mix.iter_mut().find(|(m, _)| *m == mix) {
                Some((_, acc)) => acc.union_assign(&rs),
                None => by_mix.push((mix, rs)),
            }
        }
        let mut out: Vec<(RankSet, Vec<(ThreadKind, usize)>)> =
            by_mix.into_iter().map(|(m, r)| (r, m)).collect();
        out.sort_by_key(|(r, _)| r.iter().next().unwrap_or(u32::MAX));
        out
    }

    /// Waits until zero ranks in `target` remain in `$running` (i.e. all targeted ranks have stopped or exited).
    pub async fn wait_until_target_stopped_or_exited(
        &self,
        target: &RankSet,
        max_wait: Duration,
    ) -> Result<()> {
        let mut rx = self.state_tick_rx.clone();
        timeout(max_wait, async {
            loop {
                let done = {
                    let st = self.state.lock().unwrap();
                    let alive = &(st.psets.all() - &st.exited) & target;
                    alive.is_empty() || (st.psets.running() & &alive).is_empty()
                };
                if done {
                    return Ok::<(), anyhow::Error>(());
                }
                rx.changed().await?;
            }
        })
        .await
        .map_err(|_| {
            let st = self.state.lock().unwrap();
            anyhow::anyhow!(
                "Timed out waiting for target ranks to stop: running={:?}, stopped={:?}, exited={:?}",
                st.psets.running().0,
                st.psets.stopped().0,
                st.exited.0
            )
        })?
    }

    /// Like [`wait_until_target_stopped_or_exited`], for `next`/`step`/`finish`: once some target
    /// ranks have stopped and the rest still run for `grace`, returns early (`Ok(true)`) so ranks
    /// blocked in a collective that needs the others to advance don't freeze the debugger.
    pub async fn wait_step_partial(
        &self,
        target: &RankSet,
        max_wait: Duration,
        grace: Duration,
    ) -> Result<bool> {
        let mut rx = self.state_tick_rx.clone();
        let deadline = tokio::time::Instant::now() + max_wait;
        let mut partial_since: Option<tokio::time::Instant> = None;
        loop {
            let (done, any_stopped) = {
                let st = self.state.lock().unwrap();
                let alive = &(st.psets.all() - &st.exited) & target;
                let running = st.psets.running() & &alive;
                (
                    alive.is_empty() || running.is_empty(),
                    !(&alive - &running).is_empty(),
                )
            };
            if done {
                return Ok(false);
            }
            let now = tokio::time::Instant::now();
            if any_stopped && partial_since.is_none() {
                partial_since = Some(now);
            }
            if partial_since.is_some_and(|t| now >= t + grace) {
                return Ok(true);
            }
            if now >= deadline {
                return self
                    .wait_until_target_stopped_or_exited(target, Duration::from_millis(1))
                    .await
                    .map(|_| false);
            }
            let wake = partial_since
                .map(|t| t + grace)
                .unwrap_or(deadline)
                .min(deadline);
            let _ = tokio::time::timeout_at(wake, rx.changed()).await;
        }
    }

    /// Waits until zero ranks remain in `$running` (i.e. all active ranks have stopped or exited),
    /// or until at least one rank enters `$faulting` and survivors stop.
    pub async fn wait_until_all_stopped_or_exited(&self, max_wait: Duration) -> Result<()> {
        let all = self.with_psets(|ps| ps.all().clone());
        self.wait_until_target_stopped_or_exited(&all, max_wait)
            .await
    }

    /// Default shutdown policy for this session: detach cleanly when attached, terminate when launched.
    pub fn default_shutdown_mode(&self) -> ShutdownMode {
        ShutdownMode::for_attached(self.attached_mode)
    }

    #[cfg(test)]
    pub(crate) fn from_test_coord(coord: Arc<TreeCoordinator>, attached_mode: bool) -> Self {
        let reachable = coord.reachable_ranks();
        let mut psets = PsetRegistry::new(reachable.len() as u32);
        psets.mark_stopped(&reachable);
        let (state_tick_tx, state_tick_rx) = watch::channel(0u64);
        let (events_tx, _) = broadcast::channel(64);
        Self {
            coord,
            state: Arc::new(Mutex::new(SessionSharedState {
                psets,
                exited: RankSet::empty(),
                latest_frames: HashMap::new(),
                gpu_focus: HashMap::new(),
                fault_reason: HashMap::new(),
                heap_errors: HashMap::new(),
                heap_suppressions: crate::memory::HeapSuppressionList::default(),
                suppressed_heap_errors: Vec::new(),
                heap_custom_allocs: Vec::new(),
                exit_status: HashMap::new(),
                stop_notes: HashMap::new(),
                breakpoints: HashMap::new(),
                preload_libs: Vec::new(),
                barriers: HashMap::new(),
                trace_log: std::collections::VecDeque::new(),
                sanitizer_cache: Vec::new(),
                exit_heap_samples: HashMap::new(),
                raise_bkpts: HashSet::new(),
                raise_stopped: RankSet::empty(),
            })),
            state_tick_tx,
            state_tick_rx,
            events_tx,
            next_bkpt_id: AtomicU32::new(1),
            launcher_child: Mutex::new(None),
            attached_mode,
            show_system_threads: std::sync::atomic::AtomicBool::new(false),
            thread_scope: std::sync::Mutex::new(None),
            launch_opts: Mutex::new(LaunchOptions::default()),
        }
    }

    /// Cleanly detaches from or terminates all managed ranks and shuts down node daemons.
    pub async fn shutdown(&self, mode: ShutdownMode) {
        let detach_cleanly = mode.detach_cleanly();
        let reachable = self.coord.reachable_ranks();
        if !reachable.is_empty() {
            let _ = self
                .coord
                .execute(
                    &reachable,
                    DownstreamCmd::Shutdown { detach_cleanly },
                    Duration::from_secs(3),
                )
                .await;
        }
        let child_opt = self.launcher_child.lock().unwrap().take();
        if let Some(mut child) = child_opt {
            if !detach_cleanly {
                let _ = child.kill().await;
            }
            let _ = timeout(Duration::from_millis(500), child.wait()).await;
        }
        let _ = &self.state.lock().unwrap().preload_libs;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partial_sanitizer_reports_merge_into_complete_finding() {
        let rep = |loc: &str| mpidbg_protocol::SanitizerReportWire {
            tool: "AddressSanitizer".into(),
            kind: "heap-buffer-overflow".into(),
            location: loc.into(),
            summary: if loc.is_empty() {
                String::new()
            } else {
                "SUMMARY: x".into()
            },
            excerpt: String::new(),
        };
        let mut a = RankSet::from_range(0, 7);
        a.remove(1);
        a.remove(2);
        let mut g = vec![
            (a, rep("")),
            (RankSet::from_range(1, 2), rep("oob_write (m.c:23)")),
        ];
        merge_partial_sanitizer_reports(&mut g);
        assert_eq!(g.len(), 1);
        assert_eq!(g[0].0, RankSet::from_range(0, 7));
        assert_eq!(g[0].1.location, "oob_write (m.c:23)");
    }

    #[test]
    fn parses_srun_queue_and_allocation_lines() {
        assert_eq!(
            parse_srun_alloc_line("srun: job 14891187 queued and waiting for resources"),
            Some(SrunAllocUpdate::Queued(14891187))
        );
        assert_eq!(
            parse_srun_alloc_line("srun: job 14891183 has been allocated resources"),
            Some(SrunAllocUpdate::Allocated(14891183))
        );
        assert_eq!(
            parse_srun_alloc_line("srun: error: Unable to allocate"),
            None
        );
        assert_eq!(parse_srun_alloc_line("rank 3: hello"), None);
        let mut st = SlurmAllocState::default();
        st.apply(SrunAllocUpdate::Queued(7));
        assert!(st.queued && !st.allocated && st.job_id == Some(7));
        st.apply(SrunAllocUpdate::Allocated(7));
        assert!(st.allocated);
    }

    #[test]
    fn rewrites_cray_ex_srun_with_separate_value_options() {
        let daemon = Path::new("/opt/mpidbg/mpidbg-daemon");
        let argv: Vec<String> = [
            "srun",
            "--overlap",
            "-C",
            "gpu",
            "--cpu-bind",
            "cores",
            "--hint",
            "nomultithread",
            "-m",
            "block:cyclic",
            "--mpi",
            "cray_shasta",
            "-n",
            "16",
            "./app",
            "-C",
            "x",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let rw = rewrite_launch_command(&argv, daemon, "10.0.0.1:9000", "s").unwrap();
        assert_eq!(rw.program, "srun");
        assert_eq!(rw.expected_ranks, Some(16));
        let shim = rw.args.iter().position(|a| a == "--rank-shim").unwrap();
        // Daemon shim is injected right before `./app`, and app args (`-C x`) stay after it.
        assert_eq!(rw.args[shim - 1], "/opt/mpidbg/mpidbg-daemon");
        assert_eq!(rw.args[shim - 2], "16");
        assert_eq!(&rw.args[rw.args.len() - 3..], ["./app", "-C", "x"]);

        let mpiexec: Vec<String> = ["mpiexec", "-genv", "OMP_NUM_THREADS", "4", "-n", "2", "./a"]
            .into_iter()
            .map(String::from)
            .collect();
        let rw = rewrite_launch_command(&mpiexec, daemon, "10.0.0.1:9000", "s").unwrap();
        assert_eq!(&rw.args[..4], ["-genv", "OMP_NUM_THREADS", "4", "-n"]);
        assert_eq!(rw.args.last().unwrap(), "./a");
    }

    #[test]
    fn rewrites_mpirun_srun_and_direct_commands_cleanly() {
        let daemon = Path::new("/opt/mpidbg/mpidbg-daemon");

        let mpirun_argv: Vec<String> = vec![
            "mpirun",
            "--mca",
            "ras",
            "^slurm",
            "--oversubscribe",
            "-np",
            "8",
            "./ring_c",
            "--iters",
            "5",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let rw = rewrite_launch_command(&mpirun_argv, daemon, "192.0.2.10:9000", "sid1").unwrap();
        assert_eq!(rw.program, "mpirun");
        assert_eq!(rw.expected_ranks, Some(8));
        assert_eq!(
            rw.args,
            vec![
                "--mca",
                "ras",
                "^slurm",
                "--oversubscribe",
                "-np",
                "8",
                "/opt/mpidbg/mpidbg-daemon",
                "--rank-shim",
                "--coord",
                "192.0.2.10:9000",
                "--session",
                "sid1",
                "--",
                "./ring_c",
                "--iters",
                "5"
            ]
        );

        let srun_argv: Vec<String> =
            vec!["srun", "-N", "2", "-n", "8", "-t", "00:02:00", "./ring_c"]
                .into_iter()
                .map(String::from)
                .collect();
        let rw_srun =
            rewrite_launch_command(&srun_argv, daemon, "192.0.2.11:9001", "sid2").unwrap();
        assert_eq!(rw_srun.program, "srun");
        assert_eq!(rw_srun.expected_ranks, Some(8));
        assert_eq!(rw_srun.args[6], "/opt/mpidbg/mpidbg-daemon");
        assert_eq!(rw_srun.args.last().unwrap(), "./ring_c");
    }
}
