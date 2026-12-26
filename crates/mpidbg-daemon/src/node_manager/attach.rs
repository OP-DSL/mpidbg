use super::*;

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
pub(super) async fn attach_discovered_ranks_and_connect(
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

fn core_fatal_signal_meaning(sig: &str) -> Option<&'static str> {
    match sig {
        "SIGSEGV" => Some("Segmentation fault"),
        "SIGABRT" => Some("Aborted"),
        "SIGBUS" => Some("Bus error"),
        "SIGFPE" => Some("Arithmetic exception"),
        "SIGILL" => Some("Illegal instruction"),
        "SIGSYS" => Some("Bad system call"),
        "SIGTRAP" => Some("Trace/breakpoint trap"),
        "SIGXCPU" => Some("CPU time limit exceeded"),
        "SIGXFSZ" => Some("File size limit exceeded"),
        _ => None,
    }
}

/// Runs a single local node daemon serving post-mortem ELF core files (`mpidbg core`).
pub async fn run_core_node_daemon(
    coord_addr: SocketAddr,
    exe_path: PathBuf,
    rank_cores: Vec<(u32, PathBuf)>,
    auth_token: [u8; 32],
) -> Result<()> {
    if rank_cores.is_empty() {
        bail!("--core-session requires at least one <rank>=<core_path> argument");
    }
    let host = local_hostname();
    let my_ip = resolve_cluster_host_ip(&host);
    let mgr = NodeRankManager::new(Vec::new());

    let mut initial_set = RankSet::empty();
    for &(rank, _) in &rank_cores {
        initial_set.insert(rank);
    }

    let par = attach_parallelism();
    let sem = Arc::new(tokio::sync::Semaphore::new(par));
    let mut set = tokio::task::JoinSet::new();
    for (rank, core_path) in rank_cores {
        let mgr_r = Arc::clone(&mgr);
        let exe_r = exe_path.clone();
        let sem_r = Arc::clone(&sem);
        set.spawn(async move {
            let _permit = sem_r.acquire().await;
            let res = mgr_r.register_core_rank(rank, exe_r, core_path).await;
            (rank, res)
        });
    }

    let mut pending_stop_events = Vec::new();
    while let Some(joined) = set.join_next().await {
        let (rank, res) = joined.context("core rank registration task panicked")?;
        let (top_frame, sig) = res?;
        pending_stop_events.push((rank, top_frame, sig));
    }
    pending_stop_events.sort_by_key(|(r, _, _)| *r);

    let agent = TreeNodeAgent::connect(
        coord_addr,
        &my_ip,
        host,
        initial_set,
        Duration::from_millis(12),
        auth_token,
        Arc::new(ArcNodeRankManager(Arc::clone(&mgr))),
    )
    .await?;
    spawn_orphan_guard(&agent, Arc::clone(&mgr), false);
    mgr.set_agent(agent.clone());

    for (rank, top_frame, sig) in pending_stop_events {
        let reason = match sig {
            Some(ref s) => {
                if let Some(meaning) = core_fatal_signal_meaning(s) {
                    StopReason::SignalReceived {
                        signal_name: s.clone(),
                        meaning: meaning.to_string(),
                    }
                } else {
                    StopReason::StartupHold
                }
            }
            None => StopReason::StartupHold,
        };
        agent.emit_async_event(
            RankSet::singleton(rank),
            AggregatedPayload::Stopped { reason, top_frame },
        );
    }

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
    mgr.cleanup_and_shutdown(false).await;
    Ok(())
}
