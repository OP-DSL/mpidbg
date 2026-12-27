use super::*;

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
    /// Post-mortem ELF core-file triage session (`mpidbg core`): read-only, no live processes.
    pub core_mode: bool,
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
        "--jobid",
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

pub(super) const STDERR_TAIL_LINES: usize = 6;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SrunAllocUpdate {
    Queued(u64),
    Allocated(u64),
}

impl SlurmAllocState {
    pub(super) fn apply(&mut self, upd: SrunAllocUpdate) {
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

pub(super) fn env_duration_secs(var: &str, default_secs: u64) -> Duration {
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
pub(super) async fn discover_ranks_queue_aware(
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
pub(super) async fn abort_launch(mut child: Child, alloc_rx: &watch::Receiver<SlurmAllocState>) {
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

/// Inspects an `srun` / launcher ELF binary for the classic `MPIR_Breakpoint` symbol address.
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

pub(super) fn local_coord_hostname() -> String {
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
