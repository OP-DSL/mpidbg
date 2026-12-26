use super::*;

/// RAII slot reservation in the per-node GDB pool (`WI-102`), keeping `attached + in_flight`
/// within `max_gdb_per_node` even when multiple attaches fail, time out, or are cancelled.
pub(super) struct InFlightAttachGuard {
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
pub(super) struct AttachSigcontWatchdog {
    pub(super) stdin: Option<std::process::ChildStdin>,
    pub(super) child: Option<std::process::Child>,
}

impl AttachSigcontWatchdog {
    pub(super) fn spawn(pids: &[u32]) -> Option<Self> {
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

    pub(super) fn spawn_with_exe(daemon_exe: &std::path::Path, pids: &[u32]) -> Option<Self> {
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
    pub(super) fn disarm(&mut self) {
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

impl NodeRankManager {
    pub(super) async fn prefetch_gdbs(self: &Arc<Self>, ranks: &[u32]) {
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
    pub(super) async fn ensure_gdb_for_rank(
        self: &Arc<Self>,
        rank: u32,
    ) -> Result<Arc<GdbSession>> {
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
    pub(super) async fn reserve_gdb_pool_slot(&self, for_rank: u32) -> InFlightAttachGuard {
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
                                && (m.core_path.is_some() || read_proc_state_char(m.pid) == Some('t'))
                        })
                        .min_by_key(|m| m.last_gdb_use)
                        .map(|m| (m.rank, m.pid, m.core_path.is_some()));
                    let has_unpinned_busy = candidate.is_none()
                        && guard.values().any(|m| is_unpinned(m) && m.gdb.is_some());
                    (active, in_flight, candidate, has_unpinned_busy)
                };

                if let Some((v_rank, v_pid, is_core)) = candidate {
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
                            if !is_core {
                                // Deliver SIGSTOP before detaching GDB so the rank stays frozen in
                                // group-stop rather than resuming freely when ptrace releases it.
                                unsafe {
                                    let _ = libc::kill(v_pid as libc::pid_t, libc::SIGSTOP);
                                }
                                let _ = v_gdb.detach().await;
                            }
                            let _ = v_gdb.shutdown().await;
                            if !is_core {
                                wait_until_stopped_state(v_pid, Duration::from_millis(100));
                            }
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
    pub(super) async fn sample_running_rank(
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
    pub(super) async fn sample_attached_rank(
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

        let (rr_port, core_path, exe_path) = {
            let guard = self.ranks.lock().await;
            let mr = guard.get(&rank).context("rank missing")?;
            (mr.rr_port, mr.core_path.clone(), mr.exe_path.clone())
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
        } else if core_path.is_some() {
            self.gdb_choice_for_exe(&exe_path).await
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
        if let Some(cp) = core_path {
            let sig = match gdb.open_core(&exe_path, &cp).await {
                Ok(s) => s,
                Err(e) => {
                    let _ = gdb.shutdown().await;
                    return Err(e).with_context(|| {
                        format!(
                            "failed opening core file {} for rank {rank}",
                            cp.display()
                        )
                    });
                }
            };
            let mut restored_frame = None;
            let mut restored_lwp = None;
            if let Some(lvl) = saved_frame_level {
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
            }
            let gdb_arc = Arc::new(gdb);
            let mut guard = self.ranks.lock().await;
            if let Some(mr) = guard.get_mut(&rank) {
                mr.paused_sigstop = true;
                if sig.is_some() {
                    mr.core_signal = sig;
                }
                mr.last_gdb_use = std::time::Instant::now();
                mr.selected_frame_level = restored_frame;
                mr.selected_frame_lwp = restored_lwp;
                mr.gdb = Some(Arc::clone(&gdb_arc));
            }
            slot_guard.commit();
            return Ok(gdb_arc);
        }
        if let Some(port) = rr_port {
            let exe = (exe_path.as_os_str() != "-" && exe_path.is_file()).then_some(exe_path.as_path());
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
}

/// Prewarms mapped files of `pid` before GDB attaches.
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
pub(super) fn attach_parallelism() -> usize {
    std::env::var("MPIDBG_GDB_ATTACH_PAR")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|&n| n > 0)
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(8, |n| n.get().clamp(4, 16)))
}

/// Maximum concurrently attached idle GDB sessions per compute node (`MPIDBG_MAX_GDB_PER_NODE`, `WI-089`).
/// Defaults to 32 (`0` = unlimited). Ranks with breakpoints, faults, GPU debuggers, or `rr` are pinned.
pub(super) fn max_gdb_per_node_budget() -> usize {
    std::env::var("MPIDBG_MAX_GDB_PER_NODE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(32)
}
