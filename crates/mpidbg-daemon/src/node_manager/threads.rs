use super::*;

/// Thread ids of `pid` (main thread first).
pub(super) fn list_task_ids(pid: u32) -> Vec<u32> {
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
pub(super) async fn on_threads(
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
                let (payload, notice) = thread_stacks_payload(pid, per_thread, ThreadScope::All);
                if let Some(message) = notice {
                    mgr.emit_upward(single.clone(), AggregatedPayload::Notice { message });
                }
                out.push((single, payload));
            }
            DownstreamCmd::Disassemble { count } => {
                if let Some((id, _, _, _)) = threads.first() {
                    let saved = g.current_thread_id().await;
                    if let Err(e) = g.select_thread(id).await {
                        out.push(err(e.to_string()));
                        continue;
                    }
                    let res = g.disassemble_around_pc(*count).await;
                    if let Some(prev) = saved {
                        let _ = g.select_thread(&prev).await;
                    }
                    match res {
                        Ok(lines) => out.push((single, AggregatedPayload::Disassembly { lines })),
                        Err(e) => out.push(err(e.to_string())),
                    }
                } else {
                    out.push(err("no matching thread".into()));
                }
            }
            DownstreamCmd::ReadRegisters => {
                if let Some((id, _, _, _)) = threads.first() {
                    let saved = g.current_thread_id().await;
                    if let Err(e) = g.select_thread(id).await {
                        out.push(err(e.to_string()));
                        continue;
                    }
                    let res = g.read_registers().await;
                    if let Some(prev) = saved {
                        let _ = g.select_thread(&prev).await;
                    }
                    match res {
                        Ok(regs) => out.push((single, AggregatedPayload::Registers { regs })),
                        Err(e) => out.push(err(e.to_string())),
                    }
                } else {
                    out.push(err("no matching thread".into()));
                }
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
                            let res = if let Some((lhs, rhs)) = expr
                                .strip_prefix("__mpidbg_assign__ ")
                                .and_then(|rest| rest.split_once('\x1f'))
                            {
                                g.assign_variable(lhs, rhs).await
                            } else {
                                g.evaluate_expression_compat(expr).await
                            };
                            match res {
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
pub(super) type ThreadFrames = Vec<(u32, String, Vec<StackFrameWire>)>;

/// The stacks of a rank that `g` holds stopped, with the user's thread and frame selection restored.
pub(super) async fn gdb_thread_stacks(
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
    let main_tid = if pid == 0 { 1 } else { pid };
    if list.is_empty() {
        let f = g.stack_list_frames(Some(0), Some(last)).await?;
        per_thread.push((main_tid, String::new(), f));
    } else {
        // `--thread N` leaves N selected; `next`/`step`/`finish` act on the selected thread, so put
        // the user's thread back afterwards.
        let saved_thread = g.current_thread_id().await;
        let saved_frame = g.stack_info_frame().await.ok().map(|f| f.level);
        for (id, lwp, name) in list {
            if let Ok(f) = g.stack_list_frames_thread(&id, 0, last).await {
                // GDB thread 1 is the leader when the LWP is unknown (and for `pid == 0` core files).
                let tid = if pid == 0 {
                    if id == "1" {
                        main_tid
                    } else {
                        lwp.filter(|&w| w != main_tid).unwrap_or(0)
                    }
                } else {
                    lwp.unwrap_or(if id == "1" { pid } else { 0 })
                };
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
        if pid != 0 && !on_device && !frames.is_empty() {
            expand_missing_inlined_frames(pid, frames, sym_cache);
        }
    }
    Ok(per_thread)
}

/// Whether `crash_guard.so` left a marker for `pid`: the rank is stopping itself (after `MPI_Init`, on a
/// fault, or on a heap error) and the process monitor has not reported it yet.
pub(super) fn has_stop_marker(pid: u32) -> bool {
    [
        format!("/tmp/mpidbg-init-{pid}"),
        format!("/tmp/mpidbg-crash-{pid}.info"),
        format!("/tmp/mpidbg-heaperr-{pid}.info"),
    ]
    .iter()
    .any(|p| std::path::Path::new(p).exists())
}

pub(super) fn thread_stacks_payload(
    pid: u32,
    per_thread: Vec<(u32, String, Vec<StackFrameWire>)>,
    scope: ThreadScope,
) -> (AggregatedPayload, Option<String>) {
    let mut threads = Vec::new();
    let mut notice = None;
    let main_tid = if pid == 0 { 1 } else { pid };
    for (tid, comm, mut raw) in per_thread {
        // CPython (`WI-021`): splice `.py` frames in place of the interpreter's eval frames.
        if pid != 0 {
            if let Some(msg) = crate::pyframes::stitch(pid, tid, &mut raw) {
                if notice.is_none() {
                    notice = Some(msg);
                }
            }
        }
        let (_, frames) = strip_crash_guard_frames(raw);
        if frames.is_empty() {
            continue;
        }
        let kind = mpidbg_core::classify_thread(tid == main_tid, &comm, &frames);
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
        return (AggregatedPayload::StackTrace { frames }, notice);
    }
    // Deterministic order (main first) so identical ranks collapse in-tree.
    threads.sort_by(|a, b| {
        a.kind
            .cmp(&b.kind)
            .then_with(|| a.frames.len().cmp(&b.frames.len()))
    });
    (AggregatedPayload::ThreadStacks { threads }, notice)
}
