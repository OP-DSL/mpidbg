use super::*;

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
            fast_unwinder_fallback_notified: std::sync::atomic::AtomicBool::new(false),
            attach_watchdog: Mutex::new(None),
        });
        Self::spawn_unattached_proc_monitor(Arc::clone(&mgr));
        mgr
    }

    /// Whether `rank`'s executable is a GPU binary whose vendor debugger was selected.
    pub(super) async fn rank_needs_gpu_debugger(&self, rank: u32) -> bool {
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
    pub(super) async fn gdb_choice_for_pid(&self, pid: u32) -> GdbChoice {
        let exe = fs::read_link(format!("/proc/{pid}/exe")).unwrap_or_default();
        self.gdb_choice_for_exe(&exe).await
    }

    /// Picks the GDB for `exe` without touching `/proc` (used by core-file triage and live ranks).
    pub(super) async fn gdb_choice_for_exe(&self, exe: &std::path::Path) -> GdbChoice {
        let exe = exe.to_path_buf();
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
    pub(super) async fn pending_location_label(&self, rank: u32, loc: &str) -> String {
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

    pub(super) fn emit_sanitizer_reports(&self, rank: u32, pid: u32) {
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

    pub(super) fn emit_exit_heap_sample(&self, rank: u32, pid: u32) {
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

    pub(super) fn emit_upward(&self, ranks: RankSet, payload: AggregatedPayload) {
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
                        if mr.exited || mr.gdb.is_some() || mr.sampling || mr.core_path.is_some() {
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
                                    let top_frame = top_frame_past_crash_guard(sample_local_stack(
                                        mr.pid, 16, true, &cache,
                                    ));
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
                                    let top_frame = top_frame_past_crash_guard(sample_local_stack(
                                        pid, 16, true, &cache,
                                    ))
                                    .or_else(|| {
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
                                                && top_frame_sampler_available()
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
                    core_path: None,
                    core_signal: None,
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
                    core_path: None,
                    core_signal: None,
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

    /// Registers a post-mortem core-file rank (`mpidbg core`): no live PID, no ptrace, no signals.
    /// Returns `(top_frame, terminating_signal)`.
    pub async fn register_core_rank(
        self: &Arc<Self>,
        rank: u32,
        exe_path: PathBuf,
        core_path: PathBuf,
    ) -> Result<(Option<StackFrameWire>, Option<String>)> {
        {
            let mut guard = self.ranks.lock().await;
            guard.insert(
                rank,
                ManagedRank {
                    rank,
                    pid: 0,
                    exe_path,
                    paused_sigstop: true,
                    crash_trapped: false,
                    exited: false,
                    heap_exit_pushed: false,
                    rr_port: None,
                    core_path: Some(core_path),
                    core_signal: None,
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
        let g = self.ensure_gdb_for_rank(rank).await?;
        let top = g
            .stack_list_frames(Some(0), Some(0))
            .await
            .ok()
            .and_then(|mut f| {
                f.iter_mut()
                    .for_each(|fr| fr.func = mpidbg_unwind::demangle_symbol(&fr.func));
                f.into_iter().next()
            });
        let signal = self
            .ranks
            .lock()
            .await
            .get(&rank)
            .and_then(|m| m.core_signal.clone());
        Ok((top, signal))
    }

    /// Attaches GDB to every listed rank that has none yet, several at a time. A rank's GDB start-up
    /// (spawn, attach, symbol load from the shared filesystem) takes ~0.5 s or more, so doing 128 of
    /// them one after another per node dominated every first command at scale. Concurrency is
    /// `MPIDBG_GDB_ATTACH_PAR` (default: the CPUs available to the daemon, clamped to 4..=16). Failures are left for the per-rank call to report.
    pub(super) async fn cleanup_and_shutdown(&self, detach_cleanly: bool) {
        struct ShutdownEntry {
            pid: u32,
            was_paused_sigstop: bool,
            gdb: Option<Arc<GdbSession>>,
            is_rr: bool,
            is_core: bool,
        }
        let entries: Vec<ShutdownEntry> = {
            let mut guard = self.ranks.lock().await;
            guard
                .values_mut()
                .map(|mr| {
                    let gdb = mr.gdb.take();
                    let was_paused_sigstop = mr.paused_sigstop;
                    mr.paused_sigstop = false;
                    mr.exited = true;
                    ShutdownEntry {
                        pid: mr.pid,
                        was_paused_sigstop,
                        gdb,
                        is_rr: mr.rr_port.is_some(),
                        is_core: mr.core_path.is_some() || mr.pid == 0,
                    }
                })
                .collect()
        };

        for ShutdownEntry {
            pid,
            was_paused_sigstop,
            gdb: maybe_gdb,
            is_rr,
            is_core,
        } in entries
        {
            if is_core {
                // CRITICAL: never call `libc::kill(0, ...)` (which signals the whole process group)
                // or `target-detach` on a core-file session.
                if let Some(g) = maybe_gdb {
                    let _ = g.shutdown().await;
                }
                continue;
            }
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

#[cfg(target_os = "linux")]
pub(super) fn ptrace_seize_traceexec(pid: u32) -> Result<()> {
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
pub(super) fn ptrace_seize_traceexec(_pid: u32) -> Result<()> {
    bail!("ptrace exec trap requires Linux")
}

#[cfg(target_os = "linux")]
pub(super) fn wait_for_exec_and_park_sigstop(pid: u32) -> Result<()> {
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
pub(super) fn wait_for_exec_and_park_sigstop(_pid: u32) -> Result<()> {
    bail!("ptrace exec trap requires Linux")
}

/// If the coordinator disappears (front-end killed, login node lost), never leave the job orphaned:
/// launch mode kills the ranks it is holding (they were started by mpidbg); attach mode detaches
/// cleanly so the user's job keeps running. Then the daemon exits.
pub(super) fn spawn_orphan_guard(
    agent: &TreeNodeAgent,
    mgr: Arc<NodeRankManager>,
    detach_cleanly: bool,
) {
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
pub(super) fn is_sigint_stop(reason: &StopReason, frame: Option<&StackFrameWire>) -> bool {
    matches!(reason, StopReason::Interrupted) && frame.is_some()
}

/// Resumes a rank stopped only by tracepoint command lists, in a *separate task*: the GDB watcher
/// must keep draining console output (the trace records) instead of waiting for `^running`, which
/// some GDBs (12.x) only send after the next hit. Otherwise the last records can still be queued
/// when the job ends and Slurm's step cleanup kills the node daemon.
pub(super) async fn resume_after_silent_stop(gdb: &Arc<GdbSession>, rank: u32) {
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
pub(super) fn is_informational_gdb_log(text: &str) -> bool {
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
