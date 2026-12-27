use super::*;

/// What `mpidbg attach` attaches to.
enum AttachTarget {
    Slurm(u64),
    Pbs(String),
}

fn same_host(a: &str, b: &str) -> bool {
    a == b || a.split('.').next() == b.split('.').next()
}

fn remote_encrypt_env_assignment() -> Option<String> {
    let val = env::var(mpidbg_protocol::OVERLAY_ENCRYPT_ENV).ok()?;
    let clean: String = val
        .trim()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .collect();
    if clean.is_empty() {
        None
    } else {
        Some(format!("{}={clean}", mpidbg_protocol::OVERLAY_ENCRYPT_ENV))
    }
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
    let enc_env = remote_encrypt_env_assignment();
    let enc_prefix = enc_env
        .as_deref()
        .map(|s| format!("{s} "))
        .unwrap_or_default();
    let mut cmd = if is_local {
        let mut c = Command::new(daemon_bin);
        c.args(&run_args).env(AUTH_TOKEN_ENV, auth_token_hex);
        c
    } else if env::var_os("PBS_JOBID").is_some() && which_in_path("pbsdsh") {
        let mut c = Command::new("pbsdsh");
        c.args(["-h", node, "env", "MPIDBG_INTERNAL_DAEMON=1"]);
        if let Some(ref e) = enc_env {
            c.arg(e);
        }
        c.arg(daemon_bin).args(&run_args).arg("--auth-token-stdin");
        c
    } else {
        let mut c = Command::new("ssh");
        c.args(["-o", "BatchMode=yes", node]).arg(format!(
            "{enc_prefix}MPIDBG_INTERNAL_DAEMON=1 {} {} --auth-token-stdin",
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

impl SessionController {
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
                        let enc_prefix = remote_encrypt_env_assignment()
                            .map(|s| format!("{s} "))
                            .unwrap_or_default();
                        for node in &nodes {
                            if let Ok(mut ssh_ch) = Command::new("ssh")
                                .args([
                                    "-o",
                                    "BatchMode=yes",
                                    node,
                                    &format!(
                                        "{enc_prefix}MPIDBG_INTERNAL_DAEMON=1 {} {} --coord {} --auth-token-stdin",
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
            notices: Vec::new(),
            shown_notice_count: 0,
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

        let scheduler_job = Some(match &target {
            AttachTarget::Slurm(id) => crate::scheduler::SchedulerJobInfo::for_slurm_job(*id),
            AttachTarget::Pbs(id) => crate::scheduler::SchedulerJobInfo::for_pbs_job(id),
        });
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
            scheduler_job,
        })
    }

    /// Opens a set of post-mortem ELF core files (`mpidbg core <exe> <core>...`) inside a single
    /// local daemon without launching MPI or attaching to live processes.
    pub async fn open_core_files(
        exe: &Path,
        cores: &[PathBuf],
        daemon_bin: &Path,
        cfg: TreeConfig,
    ) -> Result<Self> {
        if !exe.is_file() {
            bail!(
                "Executable `{}` does not exist or is not a file",
                exe.display()
            );
        }
        let exe_abs = std::fs::canonicalize(exe).unwrap_or_else(|_| exe.to_path_buf());
        let rank_cores = discover_core_files(cores)?;
        let expected_ranks = rank_cores.len();

        let host = local_coord_hostname();
        let bind_ip = resolve_cluster_host_ip(&host);
        let coord = Arc::new(TreeCoordinator::bind(&format!("{bind_ip}:0"), cfg).await?);
        let coord_addr_str = coord.listen_addr().to_string();
        let auth_token_hex = encode_auth_token(&coord.auth_token());
        let unsol_rx = coord.subscribe_events();

        let mut cmd = Command::new(daemon_bin);
        cmd.args(["--core-session", "--coord", &coord_addr_str, "--"])
            .arg(&exe_abs);
        for (rank, core_path) in &rank_cores {
            cmd.arg(format!("{rank}={}", core_path.display()));
        }
        let mut child = cmd
            .env("MPIDBG_INTERNAL_DAEMON", "1")
            .env(AUTH_TOKEN_ENV, &auth_token_hex)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .with_context(|| {
                format!("Failed spawning `{}` --core-session", daemon_bin.display())
            })?;

        let stderr_tail = Arc::new(Mutex::new(Vec::<String>::new()));
        if let Some(stderr) = child.stderr.take() {
            let tail = Arc::clone(&stderr_tail);
            tokio::spawn(async move {
                let mut lines = BufReader::new(stderr).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    let mut guard = tail.lock().unwrap();
                    if guard.len() == STDERR_TAIL_LINES {
                        guard.remove(0);
                    }
                    guard.push(line);
                }
            });
        }

        let startup_timeout = env_duration_secs("MPIDBG_STARTUP_TIMEOUT", 60);
        let deadline = tokio::time::Instant::now() + startup_timeout;
        loop {
            if coord.reachable_ranks().len() >= expected_ranks as u64 {
                break;
            }
            if let Ok(Some(status)) = child.try_wait() {
                let tail = stderr_tail.lock().unwrap().join(" | ");
                bail!(
                    "core-session daemon exited early ({status}){}",
                    if tail.is_empty() {
                        String::new()
                    } else {
                        format!(": {tail}")
                    }
                );
            }
            if tokio::time::Instant::now() >= deadline {
                let _ = child.kill().await;
                let tail = stderr_tail.lock().unwrap().join(" | ");
                bail!(
                    "Timed out opening core files ({}/{expected_ranks} ranks ready){}",
                    coord.reachable_ranks().len(),
                    if tail.is_empty() {
                        String::new()
                    } else {
                        format!(": {tail}")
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
            notices: Vec::new(),
            shown_notice_count: 0,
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
            launch_opts: Mutex::new(LaunchOptions {
                core_mode: true,
                ..Default::default()
            }),
            scheduler_job: None,
        };

        // Wait briefly for the daemon's initial Stopped events (carrying top frames & fatal
        // signals such as SIGSEGV) to arrive so `$faulting` and `ranks` are populated immediately.
        let mut tick = ctrl.state_tick_rx.clone();
        let ev_deadline = tokio::time::Instant::now() + Duration::from_secs(3);
        while tokio::time::Instant::now() < ev_deadline {
            let have_frames = ctrl.state.lock().unwrap().latest_frames.len();
            if have_frames >= expected_ranks {
                break;
            }
            if timeout(Duration::from_millis(250), tick.changed())
                .await
                .is_err()
                && have_frames > 0
            {
                break;
            }
        }
        Ok(ctrl)
    }
}

/// Checks the ELF header for `ET_CORE` (`e_type == 4`).
pub fn is_elf_core_file(path: &Path) -> bool {
    use std::io::Read;
    let Ok(mut f) = std::fs::File::open(path) else {
        return false;
    };
    let mut hdr = [0u8; 20];
    if f.read_exact(&mut hdr).is_err() {
        return false;
    }
    if &hdr[0..4] != b"\x7fELF" {
        return false;
    }
    let e_type = match hdr[5] {
        1 => u16::from_le_bytes([hdr[16], hdr[17]]),
        2 => u16::from_be_bytes([hdr[16], hdr[17]]),
        _ => return false,
    };
    e_type == 4
}

fn natural_key(path: &Path) -> Vec<(bool, u64, String)> {
    let name = path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let mut out = Vec::new();
    let mut chars = name.chars().peekable();
    while let Some(&c) = chars.peek() {
        if c.is_ascii_digit() {
            let mut digits = String::new();
            while let Some(&d) = chars.peek() {
                if d.is_ascii_digit() {
                    digits.push(d);
                    chars.next();
                } else {
                    break;
                }
            }
            let n = digits.parse::<u64>().unwrap_or(u64::MAX);
            out.push((true, n, digits));
        } else {
            let mut text = String::new();
            while let Some(&t) = chars.peek() {
                if !t.is_ascii_digit() {
                    text.push(t);
                    chars.next();
                } else {
                    break;
                }
            }
            out.push((false, 0, text));
        }
    }
    out
}

fn parse_rank_token(name: &str) -> Option<u32> {
    let lower = name.to_ascii_lowercase();
    for prefix in ["rank-", "rank_"] {
        if let Some(idx) = lower.find(prefix) {
            let rest = &lower[idx + prefix.len()..];
            let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
            if !digits.is_empty() {
                return digits.parse::<u32>().ok();
            }
        }
    }
    None
}

fn parse_core_suffix_rank(name: &str) -> Option<u32> {
    let lower = name.to_ascii_lowercase();
    let rest = lower.strip_prefix("core")?;
    let rest = rest
        .strip_prefix('.')
        .or_else(|| rest.strip_prefix('_'))
        .or_else(|| rest.strip_prefix('-'))?;
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    let after = &rest[digits.len()..];
    if !digits.is_empty() && (after.is_empty() || after.starts_with('.')) {
        digits.parse::<u32>().ok()
    } else {
        None
    }
}

/// Resolves core file paths (or directories containing core dumps) into `(rank, canonical_path)`.
pub fn discover_core_files(inputs: &[PathBuf]) -> Result<Vec<(u32, PathBuf)>> {
    let mut files = Vec::new();
    for inp in inputs {
        if inp.is_dir() {
            let mut dir_cores = Vec::new();
            for entry in std::fs::read_dir(inp)
                .with_context(|| format!("Failed reading core directory `{}`", inp.display()))?
            {
                let entry = entry?;
                let p = entry.path();
                if p.is_file() && is_elf_core_file(&p) {
                    dir_cores.push(std::fs::canonicalize(&p).unwrap_or(p));
                }
            }
            dir_cores.sort_by_key(|a| natural_key(a));
            files.extend(dir_cores);
        } else if inp.is_file() {
            if !is_elf_core_file(inp) {
                bail!("`{}` is not a valid ELF core file", inp.display());
            }
            files.push(std::fs::canonicalize(inp).unwrap_or_else(|_| inp.clone()));
        } else {
            bail!("Core file or directory `{}` does not exist", inp.display());
        }
    }
    if files.is_empty() {
        bail!("No valid ELF core files found");
    }

    // 1. Prefer explicit `rank-<R>` / `rank_<R>` filenames when unique.
    let explicit: Option<Vec<(u32, PathBuf)>> = files
        .iter()
        .map(|p| {
            let name = p.file_name()?.to_string_lossy();
            Some((parse_rank_token(&name)?, p.clone()))
        })
        .collect();
    if let Some(mut pairs) = explicit {
        let uniq: HashSet<u32> = pairs.iter().map(|(r, _)| *r).collect();
        if uniq.len() == pairs.len() {
            pairs.sort_by_key(|(r, _)| *r);
            return Ok(pairs);
        }
    }

    // 2. Otherwise honor `core[._-]<R>` when IDs form a contiguous `0..N` range.
    let by_suffix: Option<Vec<(u32, PathBuf)>> = files
        .iter()
        .map(|p| {
            let name = p.file_name()?.to_string_lossy();
            Some((parse_core_suffix_rank(&name)?, p.clone()))
        })
        .collect();
    if let Some(mut pairs) = by_suffix {
        pairs.sort_by_key(|(r, _)| *r);
        let contiguous = pairs
            .iter()
            .enumerate()
            .all(|(idx, (r, _))| *r as usize == idx);
        if contiguous {
            return Ok(pairs);
        }
    }

    // 3. Fall back to sequential rank assignment `0..N`.
    Ok(files
        .into_iter()
        .enumerate()
        .map(|(i, p)| (i as u32, p))
        .collect())
}

#[cfg(test)]
mod core_discovery_tests {
    use super::*;

    fn write_fake_elf(path: &Path, e_type: u16, little_endian: bool) {
        let mut hdr = [0u8; 64];
        hdr[0..4].copy_from_slice(b"\x7fELF");
        hdr[4] = 2; // 64-bit
        hdr[5] = if little_endian { 1 } else { 2 };
        let tb = if little_endian {
            e_type.to_le_bytes()
        } else {
            e_type.to_be_bytes()
        };
        hdr[16..18].copy_from_slice(&tb);
        std::fs::write(path, hdr).unwrap();
    }

    #[test]
    fn validates_elf_core_header_and_discovers_ranks() {
        let dir = std::env::temp_dir().join(format!("mpidbg-core-disc-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        write_fake_elf(&dir.join("core.2"), 4, true);
        write_fake_elf(&dir.join("core.0"), 4, true);
        write_fake_elf(&dir.join("core.1"), 4, false);
        write_fake_elf(&dir.join("not_core.bin"), 2, true); // ET_EXEC
        std::fs::write(dir.join("notes.txt"), "hello").unwrap();

        assert!(is_elf_core_file(&dir.join("core.0")));
        assert!(is_elf_core_file(&dir.join("core.1")));
        assert!(!is_elf_core_file(&dir.join("not_core.bin")));
        assert!(!is_elf_core_file(&dir.join("notes.txt")));

        let found = discover_core_files(std::slice::from_ref(&dir)).expect("discover dir");
        assert_eq!(found.len(), 3);
        assert_eq!(found[0].0, 0);
        assert!(found[0].1.ends_with("core.0"));
        assert_eq!(found[1].0, 1);
        assert!(found[1].1.ends_with("core.1"));
        assert_eq!(found[2].0, 2);
        assert!(found[2].1.ends_with("core.2"));

        // Explicit non-core file must be rejected.
        assert!(discover_core_files(&[dir.join("notes.txt")]).is_err());

        // `rank-<R>` naming supports sparse rank IDs.
        let sparse = dir.join("sparse");
        std::fs::create_dir_all(&sparse).unwrap();
        write_fake_elf(&sparse.join("app-rank-7.core"), 4, true);
        write_fake_elf(&sparse.join("app-rank-2.core"), 4, true);
        let sparse_found = discover_core_files(&[sparse]).expect("discover sparse");
        assert_eq!(
            sparse_found.iter().map(|(r, _)| *r).collect::<Vec<_>>(),
            vec![2, 7]
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
