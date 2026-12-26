use super::*;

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
}
