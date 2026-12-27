use super::*;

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
            let mut active = Vec::new();
            let mut out = Vec::new();
            {
                let guard = mgr.ranks.lock().await;
                for r in ranks_vec {
                    if guard.get(&r).is_some_and(|m| m.core_path.is_some()) {
                        out.push((
                            RankSet::singleton(r),
                            AggregatedPayload::Error {
                                message: "core-file session is read-only (cannot resume, step, or set breakpoints)".into(),
                            },
                        ));
                    } else {
                        active.push(r);
                    }
                }
            }
            if active.is_empty() {
                return out;
            }
            mgr.active_breaks.lock().await.insert(spec.id, spec.clone());
            mgr.prefetch_gdbs(&active).await;
            let par = attach_parallelism();
            let sem = Arc::new(tokio::sync::Semaphore::new(par));
            let mut set = tokio::task::JoinSet::new();
            for r in active {
                let (mgr, spec, sem) = (Arc::clone(&mgr), spec.clone(), Arc::clone(&sem));
                set.spawn(async move {
                    let _permit = sem.acquire().await;
                    plant_on_rank(mgr, r, spec).await
                });
            }
            while let Some(res) = set.join_next().await {
                if let Ok(item) = res {
                    out.push(item);
                }
            }
            out
        }
        DownstreamCmd::DeleteBreak { id } => {
            if mgr
                .ranks
                .lock()
                .await
                .values()
                .any(|m| ranks_vec.contains(&m.rank) && m.core_path.is_some())
            {
                return vec![(
                    target_ranks,
                    AggregatedPayload::Error {
                        message: "core-file session is read-only (cannot resume, step, or set breakpoints)".into(),
                    },
                )];
            }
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
                if mgr
                    .ranks
                    .lock()
                    .await
                    .get(&r)
                    .is_some_and(|m| m.core_path.is_some())
                {
                    out.push((
                        RankSet::singleton(r),
                        AggregatedPayload::Error {
                            message: "core-file session is read-only (cannot resume, step, or set breakpoints)".into(),
                        },
                    ));
                    continue;
                }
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
                let (maybe_gdb, pid, is_core) = {
                    let mut guard = mgr.ranks.lock().await;
                    let Some(mr) = guard.get_mut(&r) else {
                        continue;
                    };
                    if mr.core_path.is_some() {
                        (None, 0, true)
                    } else {
                        if mr.gdb.is_none() {
                            mr.paused_sigstop = true;
                        }
                        (
                            mr.gdb.clone(),
                            if mr.rr_port.is_some() { 0 } else { mr.pid },
                            false,
                        )
                    }
                };
                if is_core {
                    out.push((
                        RankSet::singleton(r),
                        AggregatedPayload::Error {
                            message: "core-file session is read-only (cannot resume, step, or set breakpoints)".into(),
                        },
                    ));
                    continue;
                }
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
                let (is_replay, is_core) = mgr
                    .ranks
                    .lock()
                    .await
                    .get(&r)
                    .map(|m| (m.rr_port.is_some(), m.core_path.is_some()))
                    .unwrap_or((false, false));
                if is_core {
                    out.push((
                        RankSet::singleton(r),
                        AggregatedPayload::Error {
                            message: "core-file session is read-only (cannot resume, step, or set breakpoints)".into(),
                        },
                    ));
                    continue;
                }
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
                if mgr
                    .ranks
                    .lock()
                    .await
                    .get(&r)
                    .is_some_and(|m| m.core_path.is_some())
                {
                    out.push((
                        RankSet::singleton(r),
                        AggregatedPayload::Error {
                            message: "core-file session is read-only (cannot resume, step, or set breakpoints)".into(),
                        },
                    ));
                    continue;
                }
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
            let mut core_reload_ranks = Vec::new();
            let mut attached_running = Vec::new();
            // Every rank gets an answer: the coordinator waits for one, and shows the reason.
            let mut no_stack: Vec<(u32, String)> = Vec::new();
            let mut sampled_running: Vec<(u32, u32, ThreadFrames)> = Vec::new();
            let use_fast = fast_unwinder_available();
            {
                let guard = mgr.ranks.lock().await;
                for &r in &ranks_vec {
                    if let Some(mr) = guard.get(&r) {
                        if mr.core_path.is_some() {
                            if let Some(g) = &mr.gdb {
                                gdb_targets.push((r, Arc::clone(g), 0));
                            } else if !mr.exited {
                                core_reload_ranks.push(r);
                            }
                            continue;
                        }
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

            for r in core_reload_ranks {
                match mgr.ensure_gdb_for_rank(r).await {
                    Ok(g) => gdb_targets.push((r, g, 0)),
                    Err(e) => no_stack.push((r, format!("{e:#}"))),
                }
            }

            if !gdb_fallback_ranks.is_empty() {
                // Non-x86_64 (e.g. aarch64) fallback (`WI-090`): never silently return empty
                // stacks from the x86_64-only fast unwinder; attach GDB lazily (bounded by
                // `MPIDBG_GDB_ATTACH_PAR` / `MPIDBG_MAX_GDB_PER_NODE`) and collect real stacks.
                let fallback_ids: Vec<u32> = gdb_fallback_ranks.iter().map(|(r, _)| *r).collect();
                mgr.notify_fast_unwinder_fallback_once(&fallback_ids);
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
                let (payload, notice) = thread_stacks_payload(pid, per_thread, threads);
                if let Some(message) = notice {
                    mgr.emit_upward(RankSet::singleton(r), AggregatedPayload::Notice { message });
                }
                out.push((RankSet::singleton(r), payload));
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
                        let (payload, notice) = thread_stacks_payload(pid, per_thread, threads);
                        if let Some(message) = notice {
                            mgr.emit_upward(
                                RankSet::singleton(r),
                                AggregatedPayload::Notice { message },
                            );
                        }
                        out.push((RankSet::singleton(r), payload));
                    }
                }
            }

            for (r, g, pid) in gdb_targets {
                match gdb_thread_stacks(&g, pid, max_depth, threads, &mgr.symbol_cache).await {
                    Ok(per_thread) => {
                        let (payload, notice) = thread_stacks_payload(pid, per_thread, threads);
                        if let Some(message) = notice {
                            mgr.emit_upward(
                                RankSet::singleton(r),
                                AggregatedPayload::Notice { message },
                            );
                        }
                        out.push((RankSet::singleton(r), payload));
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
        DownstreamCmd::Disassemble { count } => {
            let mut out = Vec::new();
            for r in ranks_vec {
                match mgr.ensure_gdb_for_rank(r).await {
                    Ok(g) => match g.disassemble_around_pc(count).await {
                        Ok(lines) => out.push((
                            RankSet::singleton(r),
                            AggregatedPayload::Disassembly { lines },
                        )),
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
        DownstreamCmd::ReadRegisters => {
            let mut out = Vec::new();
            for r in ranks_vec {
                match mgr.ensure_gdb_for_rank(r).await {
                    Ok(g) => match g.read_registers().await {
                        Ok(regs) => out.push((
                            RankSet::singleton(r),
                            AggregatedPayload::Registers { regs },
                        )),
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
        DownstreamCmd::EvaluateExpr { expr } => {
            let mut out = Vec::new();
            for r in ranks_vec {
                let (pid, is_core) = mgr
                    .ranks
                    .lock()
                    .await
                    .get(&r)
                    .map(|m| (m.pid, m.core_path.is_some()))
                    .unwrap_or((0, false));
                let assign_pair = expr
                    .strip_prefix("__mpidbg_assign__ ")
                    .and_then(|rest| rest.split_once('\x1f'));
                if is_core && assign_pair.is_some() {
                    out.push((
                        RankSet::singleton(r),
                        AggregatedPayload::Error {
                            message: "core-file session is read-only (cannot modify variables)"
                                .into(),
                        },
                    ));
                    continue;
                }
                match mgr.ensure_gdb_for_rank(r).await {
                    Ok(g) => {
                        let mut eval_res = if let Some((lhs, rhs)) = assign_pair {
                            g.assign_variable(lhs, rhs).await
                        } else {
                            g.evaluate_expression_compat(&expr).await
                        };
                        if eval_res.is_err()
                            && auto_select_user_frame_if_at_system_leaf(&g, pid).await
                        {
                            eval_res = if let Some((lhs, rhs)) = assign_pair {
                                g.assign_variable(lhs, rhs).await
                            } else {
                                g.evaluate_expression_compat(&expr).await
                            };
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
                        mgr.notify_fast_unwinder_fallback_once(&[r]);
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
                let (pid, existing_gdb, is_rr, is_core) = {
                    let guard = mgr.ranks.lock().await;
                    match guard.get(&r) {
                        Some(m) => (
                            m.pid,
                            m.gdb.clone(),
                            m.rr_port.is_some(),
                            m.core_path.is_some(),
                        ),
                        None => (0, None, false, false),
                    }
                };
                // Prefer reading `/proc/<pid>/mem` directly without spawning GDB (`WI-089`);
                // only use GDB when already attached, under `rr replay`, or reading a core file.
                let gdb_opt = if let Some(g) = existing_gdb {
                    Some(g)
                } else if is_rr || is_core {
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
                .find(|(_, lwp, _)| pid != 0 && *lwp == Some(pid))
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

const TRACE_START: &str = "@@MPIDBG_TRACE ";
const TRACE_END: &str = "@@MPIDBG_END@@";

/// Inserts `spec` into one GDB. Tracepoints get a `silent` command list that prints
/// `@@MPIDBG_TRACE <id> expr=value, ...@@MPIDBG_END@@` via `output` (works for any type and on
/// GDB 8.2..16) and resumes immediately, so traced ranks never stop from mpidbg's point of view.
pub(super) async fn plant_action_point(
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
pub(super) fn is_c_family_location(loc: &str) -> bool {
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
pub(super) fn take_partial_trace(buf: &mut String) -> Option<(u32, String)> {
    let start = buf.rfind(TRACE_START)?;
    let body = buf[start + TRACE_START.len()..].to_string();
    buf.truncate(start);
    let (id_s, partial) = body.split_once(':')?;
    Some((id_s.trim().parse().ok()?, partial.to_string()))
}

/// Extracts complete `TRACE_START id values TRACE_END` records from accumulated GDB console
/// output (records may arrive split across several `~"..."` stream lines).
pub(super) fn drain_trace_records(buf: &mut String) -> Vec<(u32, String)> {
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
