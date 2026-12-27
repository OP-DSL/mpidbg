use super::*;

impl CommandEngine {
    pub(super) async fn execute_scoped_inner(
        &mut self,
        scoped: ScopedCommand,
    ) -> Result<CommandOutcome> {
        // `comm('..')` / `cart[..]` expressions need the ranks' current communicators first.
        let expr_needs_topology = |e: &str| mpidbg_core::PsetRegistry::needs_topology(e);
        let needs = scoped
            .scope_pset
            .as_deref()
            .is_some_and(expr_needs_topology)
            || match &scoped.cmd {
                DebugCommand::DefSet { expr, .. } | DebugCommand::Focus { expr } => {
                    expr_needs_topology(expr)
                }
                DebugCommand::ViewSet { name: Some(n) } => expr_needs_topology(n),
                _ => false,
            };
        if needs {
            if let Some(sess) = &self.session {
                sess.refresh_topology().await;
            }
        }
        match scoped.cmd {
            DebugCommand::Help => Ok(CommandOutcome::Output(help_text().to_string())),
            DebugCommand::Run { argv } => {
                let (mut opts, argv) = split_launch_flags(&argv)?;
                if let Some(prev) = self.session.take() {
                    prev.shutdown(prev.default_shutdown_mode()).await;
                }
                let mut launch_notes = Vec::new();
                if opts.gpu_memcheck.is_some() && (opts.heap || opts.heap_check.is_some()) {
                    launch_notes.push(
                        "Note: --heap / --heap-check is disabled while --gpu-memcheck is active (compute-sanitizer wraps the target process)."
                            .to_string(),
                    );
                    opts.heap = false;
                    opts.heap_check = None;
                }
                let has_gpu_memcheck = opts.gpu_memcheck.is_some();
                opts.stop_after_init = self.start_at == StartAt::MpiInit && !has_gpu_memcheck;
                let sess = Arc::new(
                    SessionController::launch_wrapped_with(
                        &argv,
                        &self.daemon_bin,
                        &[],
                        self.tree_cfg.clone(),
                        opts,
                    )
                    .await?,
                );
                let mut summary = format_session_banner(&sess, "Launched & held at startup");
                for note in launch_notes {
                    summary.push('\n');
                    summary.push_str(&note);
                }
                self.session = Some(sess);
                self.last_stack_tree = None;
                let effective_start = if has_gpu_memcheck && self.start_at == StartAt::MpiInit {
                    StartAt::Hold
                } else {
                    self.start_at
                };
                let moved = self.run_to(effective_start).await?;
                if !moved.is_empty() {
                    summary.push('\n');
                    summary.push_str(&moved);
                }
                Ok(CommandOutcome::Output(summary))
            }
            DebugCommand::Start => Ok(CommandOutcome::Output(self.run_to_entry().await?)),
            DebugCommand::Attach { job_id } => {
                if let Some(prev) = self.session.take() {
                    prev.shutdown(prev.default_shutdown_mode()).await;
                }
                let sess = Arc::new(
                    SessionController::attach_slurm_job(
                        job_id,
                        &self.daemon_bin,
                        self.tree_cfg.clone(),
                    )
                    .await?,
                );
                let summary =
                    format_session_banner(&sess, &format!("Attached to Slurm job {job_id}"));
                self.session = Some(sess);
                self.last_stack_tree = None;
                Ok(CommandOutcome::Output(summary))
            }
            DebugCommand::AttachPbs { job_id } => {
                if let Some(prev) = self.session.take() {
                    prev.shutdown(prev.default_shutdown_mode()).await;
                }
                let sess = Arc::new(
                    SessionController::attach_pbs_job(
                        &job_id,
                        &self.daemon_bin,
                        self.tree_cfg.clone(),
                    )
                    .await?,
                );
                let summary =
                    format_session_banner(&sess, &format!("Attached to PBS job {job_id}"));
                self.session = Some(sess);
                self.last_stack_tree = None;
                Ok(CommandOutcome::Output(summary))
            }
            DebugCommand::Quit => {
                self.shutdown_other_jobs().await;
                if let Some(sess) = self.session.take() {
                    let mode = sess.default_shutdown_mode();
                    sess.shutdown(mode).await;
                    Ok(CommandOutcome::Quit(if mode == ShutdownMode::Detach {
                        "Detached cleanly from parallel job.".into()
                    } else {
                        "Session terminated.".into()
                    }))
                } else {
                    Ok(CommandOutcome::Quit("Goodbye.".into()))
                }
            }
            DebugCommand::Detach => {
                let sess = self.require_session()?.clone();
                self.session = None;
                self.last_stack_tree = None;
                sess.shutdown(ShutdownMode::Detach).await;
                Ok(CommandOutcome::Output(
                    "Detached cleanly; target ranks remain running.".into(),
                ))
            }
            DebugCommand::Kill => {
                let sess = self.require_session()?.clone();
                self.session = None;
                self.jobs.retain(|_, j| !Arc::ptr_eq(j, &sess));
                self.last_stack_tree = None;
                sess.shutdown(ShutdownMode::Terminate).await;
                Ok(CommandOutcome::Output("Killed target parallel job.".into()))
            }
            DebugCommand::DefSet { name, expr } => {
                let sess = self.require_session()?;
                let formatted_name = if name.starts_with('$') {
                    name.clone()
                } else {
                    format!("${name}")
                };
                let defined = sess.with_psets_mut(|ps| -> Result<RankSet> {
                    let evaluated = ps.eval(&expr)?;
                    ps.define(&formatted_name, evaluated.clone())?;
                    Ok(evaluated)
                })?;
                Ok(CommandOutcome::Output(format!(
                    "Defined {formatted_name} = {} ({} rank(s))",
                    format_rank_ranges(&defined),
                    defined.len()
                )))
            }
            DebugCommand::ViewSet { name } => {
                let sess = self.require_session()?;
                let text = sess.with_psets(|ps| -> Result<String> {
                    if let Some(n) = name {
                        let rs = ps.eval(&n)?;
                        Ok(format!(
                            "{n}: {} ({} rank(s))",
                            format_rank_ranges(&rs),
                            rs.len()
                        ))
                    } else {
                        let (focused_name, _) = ps.focused();
                        let mut lines = Vec::new();
                        for (sname, sset) in ps.list_sets() {
                            let mark = if sname == focused_name { "*" } else { " " };
                            lines.push(format!(
                                "{mark} {sname:<12} {:<18} ({} rank(s))",
                                format_rank_ranges(sset),
                                sset.len()
                            ));
                        }
                        Ok(lines.join("\n"))
                    }
                })?;
                Ok(CommandOutcome::Output(text))
            }
            DebugCommand::Focus { expr } => {
                let sess = self.require_session()?;
                let focused = sess.with_psets_mut(|ps| ps.focus_expr(&expr))?;
                Ok(CommandOutcome::Output(format!(
                    "Focused {expr} -> {} ({} rank(s))",
                    format_rank_ranges(&focused),
                    focused.len()
                )))
            }
            DebugCommand::FocusTreeNode { node_id } => {
                let sess = self.require_session()?.clone();
                let tree = match &self.last_stack_tree {
                    Some(t) => t,
                    None => {
                        let all = sess.with_psets(|ps| ps.all().clone());
                        let fetched = sess.fetch_parallel_stack_tree(&all, 32).await;
                        self.last_stack_tree = Some(fetched);
                        self.last_stack_tree.as_ref().unwrap()
                    }
                };
                let Some(node) = tree.nodes().get(node_id) else {
                    bail!(
                        "Stack tree node #{node_id} out of range (0..{})",
                        tree.nodes().len()
                    );
                };
                let expr = format_rank_ranges(&node.ranks);
                let func = node.key.func.clone();
                let focused = sess.with_psets_mut(|ps| ps.focus_expr(&expr))?;
                Ok(CommandOutcome::Output(format!(
                    "Focused stack node #{node_id} (`{func}`) -> {} ({} rank(s))",
                    format_rank_ranges(&focused),
                    focused.len()
                )))
            }
            DebugCommand::Break {
                location,
                condition,
                temporary,
            } => {
                let sess = self.require_session()?.clone();
                let target = self.resolve_target(&sess, scoped.scope_pset.as_deref())?;
                let (id, buckets) = sess
                    .insert_breakpoint(&target, &location, condition.clone(), temporary)
                    .await;
                let mut lines = Vec::new();
                for (rs, payload) in sort_buckets(buckets) {
                    match payload {
                        AggregatedPayload::BreakInserted { resolved_loc, .. } => {
                            let cond_suffix = condition
                                .as_deref()
                                .map(|c| format!(" if {c}"))
                                .unwrap_or_default();
                            lines.push(format!(
                                "{}: Breakpoint #{id} at {resolved_loc}{cond_suffix}",
                                format_rank_ranges(&rs)
                            ));
                        }
                        AggregatedPayload::Error { message } => {
                            lines.push(format!("{}: error: {message}", format_rank_ranges(&rs)));
                        }
                        _ => {}
                    }
                }
                Ok(CommandOutcome::Output(lines.join("\n")))
            }
            DebugCommand::Watch {
                expr,
                condition,
                access,
            } => {
                let sess = self.require_session()?.clone();
                let target = self.resolve_target(&sess, scoped.scope_pset.as_deref())?;
                let (id, buckets) = sess
                    .insert_action_point(
                        &target,
                        &expr,
                        condition.clone(),
                        false,
                        BreakKind::Watch { access },
                    )
                    .await;
                let what = match access {
                    mpidbg_protocol::WatchAccess::Write => "Watchpoint",
                    mpidbg_protocol::WatchAccess::Read => "Read watchpoint",
                    mpidbg_protocol::WatchAccess::Access => "Access watchpoint",
                };
                let cond = condition.map(|c| format!(" if {c}")).unwrap_or_default();
                let mut lines = Vec::new();
                for (rs, payload) in sort_buckets(buckets) {
                    match payload {
                        AggregatedPayload::BreakInserted { resolved_loc, .. } => {
                            lines.push(format!(
                                "{}: {what} #{id} on {resolved_loc}{cond}",
                                format_rank_ranges(&rs)
                            ))
                        }
                        AggregatedPayload::Error { message } => {
                            lines.push(format!("{}: error: {message}", format_rank_ranges(&rs)))
                        }
                        _ => {}
                    }
                }
                Ok(CommandOutcome::Output(lines.join("\n")))
            }
            DebugCommand::Barrier {
                location,
                condition,
            } => {
                let sess = self.require_session()?.clone();
                let target = self.resolve_target(&sess, scoped.scope_pset.as_deref())?;
                let (id, buckets) = sess
                    .insert_action_point(&target, &location, condition, false, BreakKind::Barrier)
                    .await;
                let mut lines = vec![format!(
                    "Barrierpoint #{id} at {location} holding {} until all arrive",
                    format_rank_ranges(&target)
                )];
                lines.extend(format_insert_errors(buckets));
                Ok(CommandOutcome::Output(lines.join("\n")))
            }
            DebugCommand::Trace {
                location,
                exprs,
                condition,
            } => {
                let sess = self.require_session()?.clone();
                let target = self.resolve_target(&sess, scoped.scope_pset.as_deref())?;
                let kind = BreakKind::Trace {
                    exprs: exprs.clone(),
                };
                let (id, buckets) = sess
                    .insert_action_point(&target, &location, condition, false, kind)
                    .await;
                let mut lines = vec![format!(
                    "Tracepoint #{id} at {location} on {}: {}",
                    format_rank_ranges(&target),
                    exprs.join(", ")
                )];
                lines.extend(format_insert_errors(buckets));
                Ok(CommandOutcome::Output(lines.join("\n")))
            }
            DebugCommand::Heap { sites, gpu } => {
                let sess = self.require_session()?.clone();
                if !sess.launch_options().heap && sess.launch_options().mem_threshold.is_none() {
                    bail!("Heap tracking is off: launch with `run --heap -- <launcher ...>` or enable live with `heap enable`");
                }
                let target = self.resolve_target(&sess, scoped.scope_pset.as_deref())?;
                let world = sess.with_psets(|ps| ps.world_size());
                let custom = sess.heap_custom_allocs();
                match crate::memory::analyze_heap_with_custom_allocs(
                    sess.heap_samples(&target).await,
                    world,
                    &custom,
                ) {
                    Some(h) if gpu => Ok(CommandOutcome::Output(
                        crate::memory::format_gpu_memory_report(&h).unwrap_or_else(|| {
                            "No GPU allocations recorded yet (cudaMalloc/hipMalloc).".into()
                        }),
                    )),
                    Some(h) if sites => Ok(CommandOutcome::Output(
                        crate::memory::format_heap_sites_report(&h),
                    )),
                    Some(h) => Ok(CommandOutcome::Output(crate::memory::format_heap_report(
                        &h,
                    ))),
                    None => Ok(CommandOutcome::Output(
                        "No heap counters yet (ranks still starting?).".into(),
                    )),
                }
            }
            DebugCommand::MemThreshold { spec } => {
                let sess = self.require_session()?.clone();
                let s = spec.trim();
                if s.is_empty() {
                    let cur = sess
                        .launch_options()
                        .mem_threshold
                        .map(|t| t.label)
                        .unwrap_or_else(|| "off".into());
                    return Ok(CommandOutcome::Output(format!(
                        "Node memory threshold: {cur} (set with `mem-threshold 85%`, `mem-threshold 4G`, `mem-threshold 80%:warn`, or `mem-threshold off`)"
                    )));
                }
                if s.eq_ignore_ascii_case("off") || s.eq_ignore_ascii_case("none") {
                    sess.set_mem_threshold(None).await;
                    return Ok(CommandOutcome::Output(
                        "Node memory threshold disabled.".into(),
                    ));
                }
                let parsed =
                    mpidbg_protocol::MemThresholdWire::parse(s).map_err(|e| anyhow::anyhow!(e))?;
                let label = parsed.label.clone();
                let mode = if parsed.warn_only { "warn" } else { "stop" };
                sess.set_mem_threshold(Some(parsed)).await;
                Ok(CommandOutcome::Output(format!(
                    "Node memory threshold armed at {label} (action: {mode})."
                )))
            }
            DebugCommand::HeapSuppress { args } => {
                let sess = self.require_session()?.clone();
                let trimmed = args.trim();
                if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("list") {
                    let list = sess.heap_suppressions();
                    let rt = sess.suppressed_heap_errors();
                    if list.is_empty() {
                        return Ok(CommandOutcome::Output(
                            "No heap suppression rules active (use `heap suppress add <rule|file>` or `--heap-suppress`).".into(),
                        ));
                    }
                    let mut lines = vec![format!(
                        "Active heap suppression rules ({}, {} runtime error(s) suppressed):",
                        list.len(),
                        rt.len()
                    )];
                    for (i, r) in list.rules.iter().enumerate() {
                        lines.push(format!("  #{}: {}", i + 1, r.raw));
                    }
                    return Ok(CommandOutcome::Output(lines.join("\n")));
                }
                if trimmed.eq_ignore_ascii_case("clear") {
                    sess.clear_heap_suppressions();
                    return Ok(CommandOutcome::Output(
                        "Cleared all heap suppression rules.".into(),
                    ));
                }
                if trimmed.eq_ignore_ascii_case("add") {
                    bail!("Usage: heap suppress add <rule|file:path|@path>");
                }
                if trimmed.eq_ignore_ascii_case("load") {
                    bail!("Usage: heap suppress load <path>");
                }
                if trimmed.eq_ignore_ascii_case("save") {
                    bail!("Usage: heap suppress save <path>");
                }
                if let Some(rest) = trimmed.strip_prefix("add ") {
                    let arg = rest.trim();
                    if arg.is_empty() {
                        bail!("Usage: heap suppress add <rule|file:path|@path>");
                    }
                    let n = sess
                        .add_heap_suppression(arg)
                        .map_err(|e| anyhow::anyhow!(e))?;
                    return Ok(CommandOutcome::Output(format!(
                        "Added {n} heap suppression rule(s) ({} active).",
                        sess.heap_suppressions().len()
                    )));
                }
                if let Some(rest) = trimmed.strip_prefix("load ") {
                    let p = rest.trim();
                    if p.is_empty() {
                        bail!("Usage: heap suppress load <path>");
                    }
                    let spec = if p.starts_with("file:") || p.starts_with('@') {
                        p.to_string()
                    } else {
                        format!("file:{p}")
                    };
                    let n = sess
                        .add_heap_suppression(&spec)
                        .map_err(|e| anyhow::anyhow!(e))?;
                    return Ok(CommandOutcome::Output(format!(
                        "Added {n} heap suppression rule(s) ({} active).",
                        sess.heap_suppressions().len()
                    )));
                }
                if let Some(path) = trimmed.strip_prefix("save ") {
                    let p = path.trim();
                    if p.is_empty() {
                        bail!("Usage: heap suppress save <path>");
                    }
                    let list = sess.heap_suppressions();
                    std::fs::write(p, list.to_file_text())
                        .with_context(|| format!("writing suppression file `{p}`"))?;
                    return Ok(CommandOutcome::Output(format!(
                        "Saved {} heap suppression rule(s) to {p}.",
                        list.len()
                    )));
                }
                // Bare `heap suppress <rule-or-file>` treated as `add`.
                let n = sess
                    .add_heap_suppression(trimmed)
                    .map_err(|e| anyhow::anyhow!(e))?;
                Ok(CommandOutcome::Output(format!(
                    "Added {n} heap suppression rule(s) ({} active).",
                    sess.heap_suppressions().len()
                )))
            }
            DebugCommand::HeapCustomAlloc { args } => {
                let sess = self.require_session()?.clone();
                let trimmed = args.trim();
                if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("list") {
                    let list = sess.heap_custom_allocs();
                    if list.is_empty() {
                        return Ok(CommandOutcome::Output(
                            "No custom allocators configured (use `--heap-custom-alloc fn1,fn2` or `heap custom-alloc add <fn>`).".into(),
                        ));
                    }
                    return Ok(CommandOutcome::Output(format!(
                        "Active custom allocators ({}): {}",
                        list.len(),
                        list.join(", ")
                    )));
                }
                if trimmed.eq_ignore_ascii_case("clear") {
                    sess.clear_heap_custom_allocs();
                    return Ok(CommandOutcome::Output(
                        "Cleared all custom allocator names.".into(),
                    ));
                }
                let raw = trimmed.strip_prefix("add ").unwrap_or(trimmed);
                let names: Vec<String> = raw
                    .split([',', ' '])
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(String::from)
                    .collect();
                if names.is_empty() {
                    bail!("Usage: heap custom-alloc [add <fn1,fn2>|list|clear]");
                }
                sess.add_heap_custom_alloc(&names);
                Ok(CommandOutcome::Output(format!(
                    "Custom allocators active ({}): {}",
                    sess.heap_custom_allocs().len(),
                    sess.heap_custom_allocs().join(", ")
                )))
            }
            DebugCommand::HeapEnable { check_spec } => {
                let sess = self.require_session()?.clone();
                let validated = match check_spec {
                    Some(spec) => Some(
                        mpidbg_protocol::validate_heap_check_spec(&spec)
                            .map_err(|e| anyhow::anyhow!("heap enable `{spec}`: {e}"))?,
                    ),
                    None => None,
                };
                let target = self.resolve_target(&sess, scoped.scope_pset.as_deref())?;
                let replies = sess.enable_heap_tracking(&target, validated).await;
                let mut lines = Vec::new();
                for (rs, payload) in replies {
                    match payload {
                        AggregatedPayload::EvalResult { value, .. } => {
                            lines.push(format!("{}: {value}", format_rank_ranges(&rs)));
                        }
                        AggregatedPayload::Error { message } => {
                            lines.push(format!("{}: ERROR — {message}", format_rank_ranges(&rs)));
                        }
                        _ => {}
                    }
                }
                if lines.is_empty() {
                    lines.push("No ranks responded to `heap enable`.".into());
                }
                Ok(CommandOutcome::Output(lines.join("\n")))
            }
            DebugCommand::PtrInfo { expr } => {
                let sess = self.require_session()?.clone();
                let target = self.resolve_target(&sess, scoped.scope_pset.as_deref())?;
                let replies = sess.inspect_pointer(&target, &expr).await;
                Ok(CommandOutcome::Output(
                    crate::memory::format_ptrinfo_report(&expr, &replies),
                ))
            }
            DebugCommand::Sanitizers => {
                let sess = self.require_session()?.clone();
                let target = sess.with_psets(|ps| ps.all().clone());
                let target = match scoped.scope_pset.as_deref() {
                    Some(sc) => sess.with_psets(|ps| ps.eval(sc))?,
                    None => target,
                };
                let groups = sess.sanitizer_reports(&target).await;
                Ok(CommandOutcome::Output(
                    crate::memory::format_sanitizer_report(&groups),
                ))
            }
            DebugCommand::Gpu { args } => {
                let sess = self.require_session()?.clone();
                let target = self.resolve_target(&sess, scoped.scope_pset.as_deref())?;
                let target = sess.with_psets(|ps| ps.stopped().intersection(&target));
                if target.is_empty() {
                    bail!("No stopped ranks in focus");
                }
                let switch = (!args.is_empty()).then(|| args.clone());
                let errors = sess.query_gpu_focus(&target, switch).await;
                let focus = sess.gpu_focus();
                let mut groups: Vec<(String, RankSet)> = Vec::new();
                for r in target.iter() {
                    if let Some(f) = focus.get(&r) {
                        let line = format!(
                            "{}{}",
                            f.kernel
                                .as_deref()
                                .map(|k| format!("{k}: "))
                                .unwrap_or_default(),
                            f.describe()
                        );
                        match groups.iter_mut().find(|(l, _)| *l == line) {
                            Some((_, rs)) => {
                                rs.insert(r);
                            }
                            None => groups.push((line, RankSet::singleton(r))),
                        }
                    }
                }
                let mut lines: Vec<String> = groups
                    .iter()
                    .map(|(l, rs)| format!("{}: {l}", format_rank_ranges(rs)))
                    .collect();
                for (rs, e) in errors {
                    lines.push(format!("{}: {e}", format_rank_ranges(&rs)));
                }
                if lines.is_empty() {
                    lines.push("No focused rank is stopped in GPU code.".into());
                }
                Ok(CommandOutcome::Output(lines.join("\n")))
            }
            DebugCommand::MessageQueues => {
                let sess = self.require_session()?.clone();
                let target = self.resolve_target(&sess, scoped.scope_pset.as_deref())?;
                let (snaps, errors) = sess.message_queues().await;
                let mut out = crate::queues::format_queues(&snaps, &target);
                for (rs, e) in errors {
                    out.push_str(&format!("\n{}: error: {e}", format_rank_ranges(&rs)));
                }
                Ok(CommandOutcome::Output(out))
            }
            DebugCommand::Array { args } => {
                use mpidbg_core::array::{self, ArraySpec, View};
                let sess = self.require_session()?.clone();
                let spec = ArraySpec::parse(&args).map_err(|e| anyhow::anyhow!(e))?;
                let mut g = match fetch_global(&sess, &spec).await? {
                    Ok(g) => g,
                    Err(text) => return Ok(CommandOutcome::Output(text)),
                };
                if let Some(ref sub) = spec.sub {
                    g = g.subslice(sub).map_err(|e| anyhow::anyhow!(e))?;
                }
                let mut display_spec = spec.clone();
                let mut diff_summary = None;
                if let Some(ref diff_expr) = spec.diff {
                    let mut spec2 = spec.clone();
                    spec2.expr = diff_expr.clone();
                    let mut g2 = match fetch_global(&sess, &spec2).await? {
                        Ok(g2) => g2,
                        Err(text) => return Ok(CommandOutcome::Output(text)),
                    };
                    if let Some(ref sub) = spec.sub {
                        g2 = g2.subslice(sub).map_err(|e| anyhow::anyhow!(e))?;
                    }
                    let (dg, ds) = g.diff(&g2).map_err(|e| anyhow::anyhow!(e))?;
                    g = dg;
                    display_spec.expr = format!("{} - {diff_expr}", spec.expr);
                    let idx_s = ds
                        .max_abs_idx
                        .iter()
                        .map(usize::to_string)
                        .collect::<Vec<_>>()
                        .join(", ");
                    diff_summary = Some(format!(
                        "diff ({} - {diff_expr}): max_abs={:.6} at ({idx_s}) l2={:.6} nonzero={}\n",
                        spec.expr, ds.max_abs, ds.l2_norm, ds.nonzero
                    ));
                }
                let mut out = String::new();
                match spec.view {
                    View::Heat => out.push_str(&array::render_heatmap(&g, &display_spec, 40, 100)),
                    View::Table => out.push_str(&array::render_table(&g, &display_spec, 40, 12)),
                    View::Stats => {
                        let st = g.stats(spec.filter.as_ref());
                        out.push_str(&format!(
                            "{} global {}: min {} max {} mean {:.6} NaN {} Inf {}{}\n",
                            display_spec.expr,
                            g.shape
                                .iter()
                                .map(|d| d.to_string())
                                .collect::<Vec<_>>()
                                .join("x"),
                            st.min,
                            st.max,
                            if st.n > 0 {
                                st.sum / st.n as f64
                            } else {
                                f64::NAN
                            },
                            st.nan,
                            st.inf,
                            if g.missing_blocks > 0 {
                                format!(" MISSING BLOCKS {}", g.missing_blocks)
                            } else {
                                String::new()
                            },
                        ));
                    }
                }
                if let Some(ds_line) = diff_summary {
                    out.push_str(&ds_line);
                }
                if let Some(f) = &spec.filter {
                    let hits = g.matching(f, 20);
                    let total = g.stats(Some(f)).matches;
                    out.push_str(&format!(
                        "{total} cell(s) match; first: {}\n",
                        hits.iter()
                            .map(|ix| format!(
                                "({})",
                                ix.iter()
                                    .map(|v| v.to_string())
                                    .collect::<Vec<_>>()
                                    .join(", ")
                            ))
                            .collect::<Vec<_>>()
                            .join(" ")
                    ));
                }
                if let Some(path) = &spec.save {
                    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
                    let res = match ext {
                        "npy" => std::fs::write(path, array::npy_bytes(&g, spec.elem)),
                        "csv" => std::fs::write(path, array::csv_string(&g, spec.slice)),
                        _ => return Err(anyhow::anyhow!("save= needs a .npy or .csv path")),
                    };
                    res.with_context(|| format!("writing {}", path.display()))?;
                    out.push_str(&format!(
                        "saved {} ({} cells) to {}\n",
                        ext,
                        g.data.len(),
                        path.display()
                    ));
                }
                Ok(CommandOutcome::Output(out.trim_end().to_string()))
            }
            DebugCommand::Job { name, argv } => self.job_command(name, argv).await,
            DebugCommand::Compare { args } => self.compare_command(&args).await,
            DebugCommand::Comms { args } => {
                let sess = self.require_session()?.clone();
                let snaps = sess.refresh_topology().await;
                let topo = sess.with_psets(|ps| ps.topology().to_vec());
                if args.first().map(String::as_str) == Some("translate") {
                    let (Some(name), Some(rank)) =
                        (args.get(1), args.get(2).and_then(|r| r.parse::<u32>().ok()))
                    else {
                        bail!("Usage: comms translate <comm-name|world> <rank>");
                    };
                    return crate::comms::translate(&topo, name, rank)
                        .map(CommandOutcome::Output)
                        .map_err(|e| anyhow::anyhow!(e));
                }
                Ok(CommandOutcome::Output(crate::comms::format_comms(
                    &topo, &snaps,
                )))
            }
            DebugCommand::Deadlock => {
                let sess = self.require_session()?.clone();
                let (snaps, report, errors) = sess.deadlock_analysis().await;
                let considered = RankSet::from_iter(snaps.keys().copied());
                let mut out = crate::queues::format_deadlock(&report, &considered);
                let no_data = snaps.values().all(|q| q.ops.is_empty());
                let blocked = snaps.values().filter(|q| q.blocked_in.is_some()).count();
                if !report.has_deadlock() && no_data && blocked > 0 {
                    out.push_str(&format!(
                        "\nhint: {blocked} ranks are blocked in MPI but no message-queue data is available{}; relaunch with `run --msgq`",
                        if sess.launch_options().msgq { "" } else { " (MPI debugger plugin unusable)" }
                    ));
                }
                if report.has_deadlock() {
                    let _ = sess
                        .with_psets_mut(|ps| ps.define("$deadlocked", report.deadlocked.clone()));
                    out.push_str(
                        "\n(defined $deadlocked; `focus $deadlocked` + `stree` for stacks)",
                    );
                }
                for (rs, e) in errors {
                    out.push_str(&format!("\n{}: error: {e}", format_rank_ranges(&rs)));
                }
                Ok(CommandOutcome::Output(out))
            }
            DebugCommand::Threads => {
                let sess = self.require_session()?.clone();
                let target = self.resolve_target(&sess, scoped.scope_pset.as_deref())?;
                let summary = sess.thread_summary(&target).await;
                if summary.is_empty() {
                    return Ok(CommandOutcome::Output(
                        "No thread information (ranks running or exited?).".into(),
                    ));
                }
                let lines: Vec<String> = summary
                    .iter()
                    .map(|(rs, mix)| {
                        let parts: Vec<String> = mix
                            .iter()
                            .map(|(k, n)| {
                                let name = match k {
                                    ThreadKind::Main => "main",
                                    ThreadKind::OpenMp => "OpenMP",
                                    ThreadKind::User => "other",
                                    ThreadKind::System => "system (hidden by default)",
                                };
                                format!("{n} {name}")
                            })
                            .collect();
                        format!("{}: {}", format_rank_ranges(rs), parts.join(", "))
                    })
                    .collect();
                Ok(CommandOutcome::Output(lines.join("\n")))
            }
            DebugCommand::SetOption { name, value } if name == "wait-timeout" => {
                let secs: u64 = value.parse().with_context(|| {
                    format!("Usage: set wait-timeout <seconds> (got `{value}`)")
                })?;
                self.exec_wait_timeout = Duration::from_secs(secs.max(1));
                Ok(CommandOutcome::Output(format!(
                    "continue/step now wait at most {}s for ranks to stop",
                    secs.max(1)
                )))
            }
            DebugCommand::SetOption { name, value } if name == "start-at-main" => {
                // Older spelling: on = main, off = the startup hold.
                self.start_at = if matches!(
                    value.to_ascii_lowercase().as_str(),
                    "on" | "1" | "true" | "yes"
                ) {
                    StartAt::Main
                } else {
                    StartAt::Hold
                };
                Ok(CommandOutcome::Output(format!(
                    "start-at {}",
                    self.start_at.name()
                )))
            }
            DebugCommand::SetOption { name, value } if name == "start-at" => {
                let Some(at) = StartAt::parse(&value) else {
                    bail!("Expected mpi-init|main|hold, got `{value}`");
                };
                self.start_at = at;
                Ok(CommandOutcome::Output(format!(
                    "start-at {} (applies to the next `run`)",
                    at.name()
                )))
            }
            DebugCommand::SetOption { name, value } => {
                let on = match value.to_ascii_lowercase().as_str() {
                    "on" | "1" | "true" | "yes" => true,
                    "off" | "0" | "false" | "no" => false,
                    _ => bail!("Expected on|off, got `{value}`"),
                };
                match name.as_str() {
                    "show-system-threads" => {
                        let sess = self.require_session()?;
                        sess.set_show_system_threads(on);
                        self.last_stack_tree = None;
                        Ok(CommandOutcome::Output(format!(
                            "show-system-threads {}",
                            if on { "on" } else { "off" }
                        )))
                    }
                    other => bail!("Unknown option `{other}` (known: show-system-threads)"),
                }
            }
            DebugCommand::TraceLog { limit } => {
                let sess = self.require_session()?;
                let recs = sess.trace_log(limit);
                if recs.is_empty() {
                    return Ok(CommandOutcome::Output(
                        "No tracepoint snapshots yet.".into(),
                    ));
                }
                let lines: Vec<String> = recs
                    .iter()
                    .map(|r| {
                        format!(
                            "trace#{} {}: {}",
                            r.bkpt_id,
                            format_rank_ranges(&r.ranks),
                            r.values
                        )
                    })
                    .collect();
                Ok(CommandOutcome::Output(lines.join("\n")))
            }
            DebugCommand::InfoBreak => {
                let sess = self.require_session()?;
                let bps = sess.breakpoints();
                if bps.is_empty() {
                    return Ok(CommandOutcome::Output("No active breakpoints.".into()));
                }
                let mut lines = Vec::new();
                let barriers: HashMap<u32, crate::session::BarrierState> =
                    sess.barrier_states().into_iter().collect();
                for bp in bps {
                    let kind = match &bp.kind {
                        BreakKind::Barrier => "barrier",
                        BreakKind::Trace { .. } => "trace",
                        BreakKind::Watch { access } => match access {
                            mpidbg_protocol::WatchAccess::Write => "watch",
                            mpidbg_protocol::WatchAccess::Read => "rwatch",
                            mpidbg_protocol::WatchAccess::Access => "awatch",
                        },
                        BreakKind::Stop if bp.temporary => "tbreak",
                        BreakKind::Stop => "break",
                    };
                    let extra = match &bp.kind {
                        BreakKind::Trace { exprs } => format!(" [{}]", exprs.join(", ")),
                        BreakKind::Barrier => barriers
                            .get(&bp.id)
                            .map(|b| {
                                format!(
                                    " [arrived {} of {}]",
                                    format_rank_ranges(&b.arrived),
                                    format_rank_ranges(&b.members)
                                )
                            })
                            .unwrap_or_default(),
                        BreakKind::Stop | BreakKind::Watch { .. } => String::new(),
                    };
                    let cond = bp
                        .condition
                        .as_deref()
                        .map(|c| format!(" (if {c})"))
                        .unwrap_or_default();
                    lines.push(format!(
                        "#{}  {:<7} {}{}{}",
                        bp.id, kind, bp.location, cond, extra
                    ));
                }
                Ok(CommandOutcome::Output(lines.join("\n")))
            }
            DebugCommand::DeleteBreak { id } => {
                let sess = self.require_session()?.clone();
                let all = sess.with_psets(|ps| ps.all().clone());
                sess.delete_breakpoint(&all, id).await;
                Ok(CommandOutcome::Output(format!("Deleted breakpoint #{id}.")))
            }
            DebugCommand::Continue => {
                let sess = self.require_session()?.clone();
                let target = self.resolve_target(&sess, scoped.scope_pset.as_deref())?;
                let traces_before = sess.trace_log(usize::MAX).len();
                let replies = sess.continue_ranks(&target).await;
                let mut refused: Vec<String> = Vec::new();
                for (ranks, payload) in &replies {
                    if let AggregatedPayload::Error { message } = payload {
                        refused.push(format!("{}: {message}", format_rank_ranges(ranks)));
                    }
                }
                if !refused.is_empty()
                    && sess
                        .with_psets(|ps| ps.running().intersection(&target))
                        .is_empty()
                {
                    return Ok(CommandOutcome::Output(refused.join("\n")));
                }
                let started = std::time::Instant::now();
                while let Err(e) = sess
                    .wait_until_target_stopped_or_exited(&target, self.exec_wait_timeout)
                    .await
                {
                    // A job still running after the wait (e.g. hung) is a state, not a failure.
                    let running = sess.with_psets(|ps| ps.running().intersection(&target));
                    if running.is_empty() {
                        return Err(e);
                    }
                    if !self.hang_report_on_timeout {
                        return Ok(CommandOutcome::Output(format!(
                            "{} still running after {}s (`interrupt` to stop them; `deadlock` checks for a hang)",
                            format_rank_ranges(&running),
                            self.exec_wait_timeout.as_secs()
                        )));
                    }
                    if let Some(text) = self
                        .interrupt_and_report_hang(&sess, &target, started)
                        .await
                    {
                        return Ok(CommandOutcome::Output(text));
                    }
                    // Start-up still in MPI_Init: the ranks were resumed; wait again.
                }
                let mut text = self.format_stop_with_displays(&sess, &target).await;
                for (id, ranks) in sess.check_barriers() {
                    text.push_str(&format!(
                        "\nBarrierpoint #{id} complete: {} arrived and are held together",
                        format_rank_ranges(&ranks)
                    ));
                }
                let traced = sess
                    .trace_log(usize::MAX)
                    .len()
                    .saturating_sub(traces_before);
                if traced > 0 {
                    text.push_str(&format!(
                        "\n{traced} tracepoint snapshot(s) captured (`tracelog` shows them)"
                    ));
                }
                Ok(CommandOutcome::Output(text))
            }
            DebugCommand::Interrupt => {
                let sess = self.require_session()?.clone();
                let target = match scoped.scope_pset.as_deref() {
                    Some(sc) => self.resolve_target(&sess, Some(sc))?,
                    None => sess.with_psets(|ps| ps.running().clone()),
                };
                if target.is_empty() {
                    return Ok(CommandOutcome::Output(
                        "All alive ranks are already stopped.".into(),
                    ));
                }
                sess.interrupt_ranks(&target).await;
                sess.wait_until_target_stopped_or_exited(&target, Duration::from_secs(5))
                    .await?;
                Ok(CommandOutcome::Output(format_stop_summary(&sess, &target)))
            }
            DebugCommand::Next | DebugCommand::Step | DebugCommand::Finish => {
                let sess = self.require_session()?.clone();
                let target = self.resolve_target(&sess, scoped.scope_pset.as_deref())?;
                let dcmd = match scoped.cmd {
                    DebugCommand::Next => DownstreamCmd::Next,
                    DebugCommand::Step => DownstreamCmd::Step,
                    DebugCommand::Finish => DownstreamCmd::Finish,
                    _ => unreachable!(),
                };
                // Only ranks that are stopped can step (others are still running from a previous step).
                let stopped = sess.with_psets(|ps| ps.stopped().clone());
                let target = &target & &stopped;
                if target.is_empty() {
                    bail!("no stopped ranks in scope to step (`interrupt` stops running ranks)");
                }
                let replies = sess.step_cmd(&target, dcmd).await;
                let mut refused: Vec<String> = Vec::new();
                for (ranks, payload) in &replies {
                    if let AggregatedPayload::Error { message } = payload {
                        refused.push(format!("{}: {message}", format_rank_ranges(ranks)));
                    }
                }
                let target = {
                    let running = sess.with_psets(|ps| ps.running().clone());
                    if refused.is_empty() {
                        target
                    } else {
                        // Ranks that refused the step are stopped again; wait only for the others.
                        &target & &running
                    }
                };
                if !refused.is_empty() && target.is_empty() {
                    return Ok(CommandOutcome::Output(refused.join("\n")));
                }
                let partial = sess
                    .wait_step_partial(&target, self.exec_wait_timeout, Duration::from_secs(2))
                    .await?;
                let running = sess.with_psets(|ps| ps.running().intersection(&target));
                let mut text = self
                    .format_stop_with_displays(&sess, &(&target - &running))
                    .await;
                if partial {
                    text.push_str(&format!(
                        "\n{} still running: likely waiting in an MPI call for the other ranks to catch up. \
                         Step the stopped ranks (`@[..] next`) or `interrupt`.",
                        format_rank_ranges(&running)
                    ));
                }
                if !refused.is_empty() {
                    text.push('\n');
                    text.push_str(&refused.join("\n"));
                }
                Ok(CommandOutcome::Output(text))
            }
            DebugCommand::Reverse { kind } => {
                let sess = self.require_session()?.clone();
                if sess.launch_options().rr_replay.is_none() {
                    bail!("reverse execution needs a recorded session: `mpidbg record --out DIR -- mpirun ...`, then `mpidbg replay DIR`");
                }
                let target = self.resolve_target(&sess, scoped.scope_pset.as_deref())?;
                let res = sess.step_cmd(&target, DownstreamCmd::Reverse(kind)).await;
                let errs: Vec<String> = res
                    .iter()
                    .filter_map(|(rs, p)| match p {
                        AggregatedPayload::Error { message } => {
                            Some(format!("{}: error: {message}", format_rank_ranges(rs)))
                        }
                        _ => None,
                    })
                    .collect();
                if !errs.is_empty() {
                    return Ok(CommandOutcome::Output(errs.join("\n")));
                }
                sess.wait_until_target_stopped_or_exited(&target, self.exec_wait_timeout)
                    .await?;
                Ok(CommandOutcome::Output(
                    self.format_stop_with_displays(&sess, &target).await,
                ))
            }
            DebugCommand::Wait { timeout_secs } => {
                let sess = self.require_session()?.clone();
                let target = self.resolve_target(&sess, scoped.scope_pset.as_deref())?;
                sess.wait_until_target_stopped_or_exited(
                    &target,
                    Duration::from_secs(timeout_secs),
                )
                .await?;
                Ok(CommandOutcome::Output(
                    self.format_stop_with_displays(&sess, &target).await,
                ))
            }
            DebugCommand::StackTree { max_depth } => {
                let sess = self.require_session()?.clone();
                let target = self.resolve_target(&sess, scoped.scope_pset.as_deref())?;
                let (tree, errors) = sess.fetch_stack_tree_and_errors(&target, max_depth).await;
                let mut rendered = render_numbered_stack_tree(&tree);
                for (ranks, message) in errors {
                    rendered.push_str(&format!(
                        "No stack from {}: {message}\n",
                        format_rank_ranges(&ranks)
                    ));
                }
                self.last_stack_tree = Some(tree);
                Ok(CommandOutcome::Output(rendered))
            }
            DebugCommand::Print { expr, format } => {
                let sess = self.require_session()?.clone();
                let target = self.resolve_target(&sess, scoped.scope_pset.as_deref())?;
                let buckets = sess.evaluate_expr(&target, &expr).await;
                Ok(CommandOutcome::Output(format_eval_buckets_with_fmt(
                    &expr, buckets, format,
                )))
            }
            DebugCommand::Assign { lhs, rhs } => {
                let sess = self.require_session()?.clone();
                let target = self.resolve_target(&sess, scoped.scope_pset.as_deref())?;
                let encoded = format!("__mpidbg_assign__ {lhs}\x1f{rhs}");
                let buckets = sess.evaluate_expr(&target, &encoded).await;
                Ok(CommandOutcome::Output(format_eval_buckets(&lhs, buckets)))
            }
            DebugCommand::Display { expr } => match expr {
                None => {
                    if self.displays.is_empty() {
                        Ok(CommandOutcome::Output("(no display expressions)".into()))
                    } else {
                        let lines: Vec<String> = self
                            .displays
                            .iter()
                            .map(|(id, e)| format!("#{id}: {e}"))
                            .collect();
                        Ok(CommandOutcome::Output(lines.join("\n")))
                    }
                }
                Some(e) => {
                    let id = self.next_display_id;
                    self.next_display_id += 1;
                    self.displays.push((id, e.clone()));
                    let mut out = format!("display #{id}: {e}");
                    if let Some(sess) = self.session.clone() {
                        if let Ok(target) = self.resolve_target(&sess, scoped.scope_pset.as_deref())
                        {
                            let stopped = sess.with_psets(|ps| ps.stopped().intersection(&target));
                            if !stopped.is_empty() {
                                let buckets = sess.evaluate_expr(&stopped, &e).await;
                                out.push('\n');
                                out.push_str(&format_eval_buckets(&e, buckets));
                            }
                        }
                    }
                    Ok(CommandOutcome::Output(out))
                }
            },
            DebugCommand::Undisplay { target } => {
                if target.eq_ignore_ascii_case("all") {
                    let n = self.displays.len();
                    self.displays.clear();
                    return Ok(CommandOutcome::Output(format!(
                        "Removed {n} display expression(s)."
                    )));
                }
                let id: u32 = target
                    .trim_start_matches('#')
                    .parse()
                    .with_context(|| format!("Usage: undisplay <id|all> (got `{target}`)"))?;
                let before = self.displays.len();
                self.displays.retain(|(d, _)| *d != id);
                if self.displays.len() == before {
                    bail!("No display expression #{id}");
                }
                Ok(CommandOutcome::Output(format!(
                    "Removed display expression #{id}."
                )))
            }
            DebugCommand::Until { location } => {
                let sess = self.require_session()?.clone();
                let target = self.resolve_target(&sess, scoped.scope_pset.as_deref())?;
                let (id, buckets) = sess.insert_breakpoint(&target, &location, None, true).await;
                let any_ok = buckets
                    .iter()
                    .any(|(_, p)| matches!(p, AggregatedPayload::BreakInserted { .. }));
                if !any_ok {
                    let msg = buckets
                        .into_iter()
                        .filter_map(|(rs, p)| match p {
                            AggregatedPayload::Error { message } => {
                                Some(format!("{}: {message}", format_rank_ranges(&rs)))
                            }
                            _ => None,
                        })
                        .collect::<Vec<_>>()
                        .join("\n");
                    bail!("until `{location}` failed:\n{msg}");
                }
                sess.continue_ranks(&target).await;
                let wait_res = sess
                    .wait_until_target_stopped_or_exited(&target, self.exec_wait_timeout)
                    .await;
                if let Err(e) = wait_res {
                    let running = sess.with_psets(|ps| ps.running().intersection(&target));
                    if running.is_empty() {
                        return Err(e);
                    }
                    return Ok(CommandOutcome::Output(format!(
                        "{} still running after {}s (temporary breakpoint #{id} at `{location}`)",
                        format_rank_ranges(&running),
                        self.exec_wait_timeout.as_secs()
                    )));
                }
                Ok(CommandOutcome::Output(
                    self.format_stop_with_displays(&sess, &target).await,
                ))
            }
            DebugCommand::Examine {
                count,
                format,
                unit,
                expr,
            } => {
                let sess = self.require_session()?.clone();
                let target = self.resolve_target(&sess, scoped.scope_pset.as_deref())?;
                let total_bytes = (count as usize * unit.byte_size()) as u64;
                let buckets = sess.read_arrays(&target, &expr, total_bytes).await;
                Ok(CommandOutcome::Output(format_examined_buckets(
                    &expr, count, format, unit, buckets,
                )))
            }
            DebugCommand::Disassemble { count } => {
                let sess = self.require_session()?.clone();
                let target = self.resolve_target(&sess, scoped.scope_pset.as_deref())?;
                let buckets = sess.disassemble(&target, count).await;
                Ok(CommandOutcome::Output(format_disassembly_buckets(buckets)))
            }
            DebugCommand::Registers { filter } => {
                let sess = self.require_session()?.clone();
                let target = self.resolve_target(&sess, scoped.scope_pset.as_deref())?;
                let buckets = sess.read_registers(&target).await;
                Ok(CommandOutcome::Output(format_registers_buckets(
                    buckets,
                    filter.as_deref(),
                )))
            }
            DebugCommand::Stats { ref expr } | DebugCommand::Outliers { ref expr } => {
                let define_outliers = matches!(scoped.cmd, DebugCommand::Outliers { .. });
                let expr = expr.clone();
                let sess = self.require_session()?.clone();
                let target = self.resolve_target(&sess, scoped.scope_pset.as_deref())?;
                let (merged, others) = sess
                    .evaluate_stats(&target, &expr, mpidbg_core::DEFAULT_STATS_BINS)
                    .await;
                let Some(w) = merged else {
                    bail!("No rank answered `{expr}` (all target ranks exited or unreachable)");
                };
                let summary = mpidbg_core::summarize(&w);
                let mut text = format_stats_report(&w, &summary);
                for (rs, p) in others {
                    if let AggregatedPayload::NodeDisconnected { reason } = p {
                        text.push_str(&format!(
                            "\n{}: disconnected: {reason}",
                            format_rank_ranges(&rs)
                        ));
                    }
                }
                if define_outliers {
                    let outl = summary.outliers();
                    if outl.is_empty() {
                        text.push_str(&format!("\nNo outliers for `{expr}`; focus unchanged."));
                    } else {
                        sess.with_psets_mut(|ps| -> Result<()> {
                            ps.define("$outliers", outl.clone())?;
                            ps.focus_expr("$outliers")?;
                            Ok(())
                        })?;
                        text.push_str(&format!(
                            "\nDefined $outliers = {} ({} rank(s)); focused $outliers",
                            format_rank_ranges(&outl),
                            outl.len()
                        ));
                    }
                }
                Ok(CommandOutcome::Output(text))
            }
            DebugCommand::Locals => {
                let sess = self.require_session()?.clone();
                let target = self.resolve_target(&sess, scoped.scope_pset.as_deref())?;
                let collapsed = fetch_collapsed_locals(&sess, &target).await;
                if collapsed.is_empty() {
                    return Ok(CommandOutcome::Output(
                        "No local variables in current frame.".into(),
                    ));
                }
                let (readable, unreadable) = partition_unreadable_vars(collapsed);
                let mut lines = Vec::new();
                for cv in readable {
                    for (rs, val) in cv.buckets {
                        lines.push(format!(
                            "{}: {} = {}",
                            format_rank_ranges(&rs),
                            cv.name,
                            val
                        ));
                    }
                }
                if !unreadable.is_empty() {
                    lines.push(format!(
                        "Unreadable locals (GDB): {}",
                        unreadable.join(", ")
                    ));
                }
                Ok(CommandOutcome::Output(lines.join("\n")))
            }
            DebugCommand::SelectFrame { selector } => {
                let sess = self.require_session()?;
                let target = self.resolve_target(sess, scoped.scope_pset.as_deref())?;
                let buckets = sess.select_frame(&target, selector).await;
                Ok(CommandOutcome::Output(format_frame_buckets(buckets)))
            }
            DebugCommand::WhyDiverged { json } => {
                let sess = self.require_session()?;
                let target = self.resolve_target(sess, scoped.scope_pset.as_deref())?;
                let report =
                    analyze_why_diverged_structured(sess, &target, self.last_stack_tree.as_ref())
                        .await?;
                let out = if json {
                    serde_json::to_string(&report)?
                } else {
                    report.text
                };
                Ok(CommandOutcome::Output(out))
            }
            DebugCommand::Provenance => {
                let sess = self.require_session()?;
                let target = self.resolve_target(sess, scoped.scope_pset.as_deref())?;
                Ok(CommandOutcome::Output(
                    provenance_report(sess, &target).await?,
                ))
            }
            DebugCommand::Raise { arg } => {
                let sess = self.require_session()?.clone();
                let a = arg.trim();
                if a == "off" {
                    sess.disarm_raise_breakpoints().await;
                    return Ok(CommandOutcome::Output(
                        "First-raise breakpoints removed.".into(),
                    ));
                }
                let specs = if a.is_empty() {
                    crate::raise::default_specs()
                } else {
                    match crate::raise::RaiseSpec::parse(a) {
                        Some(s) => vec![s],
                        None => bail!("Usage: raise [off | <function> [if <condition>]]"),
                    }
                };
                let all = sess.with_psets(|ps| ps.all().clone());
                let ids = sess.arm_raise_breakpoints(&all, &specs).await;
                Ok(CommandOutcome::Output(format!(
                    "Armed {} first-raise breakpoint(s): {}. A rank that raises stops there with the failing frame on the stack and the other ranks are paused; `frame user` selects the calling frame.",
                    ids.len(),
                    specs.iter().map(|s| s.describe()).collect::<Vec<_>>().join(", ")
                )))
            }
            DebugCommand::DiffRanks { pset_a, pset_b } => {
                let sess = self.require_session()?;
                let ranks_a = sess.with_psets(|ps| ps.eval(&pset_a))?;
                let ranks_b = sess.with_psets(|ps| ps.eval(&pset_b))?;
                let out = analyze_diff_ranks(sess, &pset_a, &ranks_a, &pset_b, &ranks_b).await?;
                Ok(CommandOutcome::Output(out))
            }
            DebugCommand::Ranks => {
                let sess = self.require_session()?;
                Ok(CommandOutcome::Output(format_ranks_overview(sess)))
            }
            DebugCommand::Source { spec } => {
                let sess = self.require_session()?;
                let target = self.resolve_target(sess, scoped.scope_pset.as_deref())?;
                Ok(CommandOutcome::Output(format_source_listing(
                    sess,
                    &target,
                    spec.as_deref(),
                    6,
                )?))
            }
        }
    }

    /// Hang timeout of a session `continue` (`WI-059`): interrupts the running ranks and returns
    /// the `--agent` hang summary. Returns `None` after resuming ranks that are still in `MPI_Init`
    /// (slow start-up is not a hang) while the start-up wait has not run out.
    async fn interrupt_and_report_hang(
        &mut self,
        sess: &Arc<SessionController>,
        target: &RankSet,
        started: std::time::Instant,
    ) -> Option<String> {
        let running = sess.with_psets(|ps| ps.running().clone());
        sess.interrupt_ranks(&running).await;
        let _ = sess
            .wait_until_target_stopped_or_exited(&running, Duration::from_secs(10))
            .await;
        let live = sess
            .with_psets(|ps| ps.all().clone())
            .difference(&sess.exited_ranks());
        if live.is_empty() || !sess.with_psets(|ps| ps.faulting().is_empty()) {
            return Some(format_stop_summary(sess, target));
        }
        let tree = sess.fetch_parallel_stack_tree(&live, 32).await;
        let in_init = ranks_in_mpi_init(&tree);
        if !in_init.is_empty() && started.elapsed() < self.init_wait {
            sess.continue_ranks(&running).await;
            return None;
        }
        let (rc, _) = crate::offline::hang_root_cause(sess, &live, &tree).await;
        self.last_stack_tree = Some(tree);
        let mut text = crate::offline::format_hang_report(&rc, self.exec_wait_timeout, &running);
        if !in_init.is_empty() {
            text = format!(
                "Start-up did not finish within {}s: ranks {} are still in MPI_Init.\n{text}",
                self.init_wait.as_secs(),
                format_rank_ranges(&in_init)
            );
        }
        Some(text)
    }

    pub(super) async fn format_stop_with_displays(
        &self,
        sess: &SessionController,
        target: &RankSet,
    ) -> String {
        let mut text = format_stop_summary(sess, target);
        if self.displays.is_empty() {
            return text;
        }
        let stopped = sess.with_psets(|ps| ps.stopped().intersection(target));
        if stopped.is_empty() {
            return text;
        }
        for (id, expr) in &self.displays {
            let buckets = sess.evaluate_expr(&stopped, expr).await;
            text.push_str(&format!(
                "\ndisplay #{id} ({expr}):\n{}",
                format_eval_buckets(expr, buckets)
            ));
        }
        text
    }

    pub(super) fn require_session(&self) -> Result<&Arc<SessionController>> {
        self.session
            .as_ref()
            .context("No active parallel debug session (use `run ...` or `attach <job_id>` first)")
    }

    fn resolve_target(&self, sess: &SessionController, scope: Option<&str>) -> Result<RankSet> {
        if let Some(expr) = scope {
            Ok(sess.with_psets(|ps| ps.eval(expr))?)
        } else {
            Ok(sess.focused_ranks())
        }
    }
}
