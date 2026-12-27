//! DAP request handlers and custom `mpidbg/*` endpoints bridging `SessionController` (`WI-095`).

use super::types::*;
use super::DapWriter;
use anyhow::{bail, Result};
use mpidbg_coord::{
    fetch_collapsed_locals, format_eval_buckets, parse_debug_command, CommandEngine,
    CommandOutcome, LaunchOptions, SessionController, SessionEvent, ShutdownMode, StartAt,
    TreeConfig,
};
use mpidbg_core::{
    format_rank_ranges, is_user_frame, sparkline, summarize, ParallelStackTree, PsetRegistry,
};
use mpidbg_protocol::{
    AggregatedPayload, FrameSelector, MsgOpClass, MsgWait, RankSet, ThreadScope,
};
use serde::de::DeserializeOwned;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::sync::broadcast;

const MAX_DAP_THREADS: usize = 256;
const MAX_RANK_LIST: usize = 64;

#[derive(Debug, Clone)]
enum VarScopeRef {
    RankLocals { rank: u32, level: u32 },
    CollapsedLocals,
    CollapsedBuckets(Vec<(String, String)>),
    RankRegisters { rank: u32 },
}

pub struct DapSession {
    engine: CommandEngine,
    daemon_bin: PathBuf,
    events_rx: Option<broadcast::Receiver<SessionEvent>>,
    pending_source_bps: HashMap<String, Vec<SourceBreakpoint>>,
    installed_source_bps: HashMap<String, Vec<u32>>,
    pending_func_bps: Vec<FunctionBreakpoint>,
    installed_func_bps: Vec<u32>,
    frames: HashMap<i64, (u32, u32)>,
    next_frame_id: i64,
    var_refs: HashMap<i64, VarScopeRef>,
    next_var_ref: i64,
    cwd: Option<PathBuf>,
    stop_on_entry: bool,
    start_at: StartAt,
    configured: bool,
    launched_mode: bool,
    disconnected: bool,
}

impl DapSession {
    pub fn new(daemon_bin: PathBuf) -> Self {
        let engine = CommandEngine::new(None).with_daemon_binary(daemon_bin.clone());
        Self {
            engine,
            daemon_bin,
            events_rx: None,
            pending_source_bps: HashMap::new(),
            installed_source_bps: HashMap::new(),
            pending_func_bps: Vec::new(),
            installed_func_bps: Vec::new(),
            frames: HashMap::new(),
            next_frame_id: 1,
            var_refs: HashMap::new(),
            next_var_ref: 1,
            cwd: None,
            stop_on_entry: true,
            start_at: StartAt::Main,
            configured: false,
            launched_mode: false,
            disconnected: false,
        }
    }

    pub fn session(&self) -> Option<&Arc<SessionController>> {
        self.engine.session()
    }

    pub fn events_rx_mut(&mut self) -> &mut Option<broadcast::Receiver<SessionEvent>> {
        &mut self.events_rx
    }

    pub fn clear_events_rx(&mut self) {
        self.events_rx = None;
    }

    pub fn is_configured(&self) -> bool {
        self.configured
    }

    pub fn invalidate_caches(&mut self) {
        self.frames.clear();
        self.var_refs.clear();
    }

    fn alloc_frame_id(&mut self, rank: u32, level: u32) -> i64 {
        let id = self.next_frame_id;
        self.next_frame_id += 1;
        self.frames.insert(id, (rank, level));
        id
    }

    fn alloc_var_ref(&mut self, scope: VarScopeRef) -> i64 {
        let id = self.next_var_ref;
        self.next_var_ref += 1;
        self.var_refs.insert(id, scope);
        id
    }

    pub fn emit_state_changed(&self, writer: &DapWriter, reason: &str) {
        let Some(sess) = self.session() else {
            return;
        };
        let exited = sess.exited_ranks();
        let body = sess.with_psets(|ps| {
            let (fname, fset) = ps.focused();
            StateChangedEvent {
                world_size: ps.world_size(),
                focused_name: fname.to_string(),
                focused_ranks: format_rank_ranges(fset),
                stopped_ranks: format_rank_ranges(ps.stopped()),
                running_ranks: format_rank_ranges(ps.running()),
                faulting_ranks: format_rank_ranges(ps.faulting()),
                exited_ranks: format_rank_ranges(&exited),
                reason: reason.to_string(),
            }
        });
        if let Ok(v) = serde_json::to_value(body) {
            writer.send_event("mpidbg/stateChanged", Some(v));
        }
    }

    pub async fn shutdown_on_exit(&mut self) {
        if self.disconnected {
            return;
        }
        self.disconnected = true;
        self.events_rx = None;
        if let Some(sess) = self.engine.session().cloned() {
            let mode = sess.default_shutdown_mode();
            self.engine.set_session(None);
            sess.shutdown(mode).await;
        }
    }

    /// Dispatches one DAP request. Returns `true` when the server should terminate.
    pub async fn handle_request(&mut self, req: DapRequest, writer: &DapWriter) -> bool {
        let seq = req.seq;
        let cmd = req.command.clone();
        match cmd.as_str() {
            "initialize" => {
                writer.send_response(seq, &cmd, Some(initialize_capabilities()));
                writer.send_event("initialized", None);
                false
            }
            "launch" => {
                match self.handle_launch(req.arguments, writer).await {
                    Ok(()) => writer.send_response(seq, &cmd, None),
                    Err(e) => writer.send_error(seq, &cmd, format!("{e:#}")),
                }
                false
            }
            "attach" => {
                match self.handle_attach(req.arguments, writer).await {
                    Ok(()) => writer.send_response(seq, &cmd, None),
                    Err(e) => writer.send_error(seq, &cmd, format!("{e:#}")),
                }
                false
            }
            "setBreakpoints" => {
                match self.handle_set_breakpoints(req.arguments).await {
                    Ok(body) => writer.send_response(seq, &cmd, Some(body)),
                    Err(e) => writer.send_error(seq, &cmd, format!("{e:#}")),
                }
                false
            }
            "setFunctionBreakpoints" => {
                match self.handle_set_function_breakpoints(req.arguments).await {
                    Ok(body) => writer.send_response(seq, &cmd, Some(body)),
                    Err(e) => writer.send_error(seq, &cmd, format!("{e:#}")),
                }
                false
            }
            "setExceptionBreakpoints" => {
                writer.send_response(seq, &cmd, Some(json!({ "breakpoints": [] })));
                false
            }
            "configurationDone" => {
                match self.handle_configuration_done(writer).await {
                    Ok(()) => writer.send_response(seq, &cmd, None),
                    Err(e) => writer.send_error(seq, &cmd, format!("{e:#}")),
                }
                false
            }
            "threads" => {
                writer.send_response(seq, &cmd, Some(self.handle_threads()));
                false
            }
            "stackTrace" => {
                match self.handle_stack_trace(req.arguments).await {
                    Ok(body) => writer.send_response(seq, &cmd, Some(body)),
                    Err(e) => writer.send_error(seq, &cmd, format!("{e:#}")),
                }
                false
            }
            "scopes" => {
                match self.handle_scopes(req.arguments).await {
                    Ok(body) => writer.send_response(seq, &cmd, Some(body)),
                    Err(e) => writer.send_error(seq, &cmd, format!("{e:#}")),
                }
                false
            }
            "variables" => {
                match self.handle_variables(req.arguments).await {
                    Ok(body) => writer.send_response(seq, &cmd, Some(body)),
                    Err(e) => writer.send_error(seq, &cmd, format!("{e:#}")),
                }
                false
            }
            "evaluate" => {
                match self.handle_evaluate(req.arguments, writer).await {
                    Ok(body) => writer.send_response(seq, &cmd, Some(body)),
                    Err(e) => writer.send_error(seq, &cmd, format!("{e:#}")),
                }
                false
            }
            "continue" => {
                match self.handle_continue(req.arguments, writer).await {
                    Ok(body) => writer.send_response(seq, &cmd, Some(body)),
                    Err(e) => writer.send_error(seq, &cmd, format!("{e:#}")),
                }
                false
            }
            "next" => {
                match self
                    .handle_step(req.arguments, mpidbg_protocol::DownstreamCmd::Next, writer)
                    .await
                {
                    Ok(()) => writer.send_response(seq, &cmd, None),
                    Err(e) => writer.send_error(seq, &cmd, format!("{e:#}")),
                }
                false
            }
            "stepIn" => {
                match self
                    .handle_step(req.arguments, mpidbg_protocol::DownstreamCmd::Step, writer)
                    .await
                {
                    Ok(()) => writer.send_response(seq, &cmd, None),
                    Err(e) => writer.send_error(seq, &cmd, format!("{e:#}")),
                }
                false
            }
            "stepOut" => {
                match self
                    .handle_step(
                        req.arguments,
                        mpidbg_protocol::DownstreamCmd::Finish,
                        writer,
                    )
                    .await
                {
                    Ok(()) => writer.send_response(seq, &cmd, None),
                    Err(e) => writer.send_error(seq, &cmd, format!("{e:#}")),
                }
                false
            }
            "pause" => {
                match self.handle_pause(req.arguments).await {
                    Ok(()) => writer.send_response(seq, &cmd, None),
                    Err(e) => writer.send_error(seq, &cmd, format!("{e:#}")),
                }
                false
            }
            "disassemble" => {
                match self.handle_disassemble(req.arguments).await {
                    Ok(body) => writer.send_response(seq, &cmd, Some(body)),
                    Err(e) => writer.send_error(seq, &cmd, format!("{e:#}")),
                }
                false
            }
            "terminate" => {
                self.shutdown_with_mode(ShutdownMode::Terminate, writer)
                    .await;
                writer.send_response(seq, &cmd, None);
                true
            }
            "disconnect" => {
                let args: DisconnectArgs = parse_args(req.arguments).unwrap_or_default();
                let mode = if let Some(term) = args.terminate_debuggee {
                    if term {
                        ShutdownMode::Terminate
                    } else {
                        ShutdownMode::Detach
                    }
                } else {
                    self.session()
                        .map(|s| s.default_shutdown_mode())
                        .unwrap_or(ShutdownMode::Terminate)
                };
                self.shutdown_with_mode(mode, writer).await;
                writer.send_response(seq, &cmd, None);
                true
            }
            "mpidbg/stackTree" => {
                match self.handle_stack_tree(req.arguments).await {
                    Ok(body) => writer.send_response(seq, &cmd, Some(body)),
                    Err(e) => writer.send_error(seq, &cmd, format!("{e:#}")),
                }
                false
            }
            "mpidbg/sparklines" => {
                match self.handle_sparklines(req.arguments).await {
                    Ok(body) => writer.send_response(seq, &cmd, Some(body)),
                    Err(e) => writer.send_error(seq, &cmd, format!("{e:#}")),
                }
                false
            }
            "mpidbg/messageQueues" => {
                match self.handle_message_queues().await {
                    Ok(body) => writer.send_response(seq, &cmd, Some(body)),
                    Err(e) => writer.send_error(seq, &cmd, format!("{e:#}")),
                }
                false
            }
            "mpidbg/focus" => {
                match self.handle_focus(req.arguments, writer).await {
                    Ok(body) => writer.send_response(seq, &cmd, Some(body)),
                    Err(e) => writer.send_error(seq, &cmd, format!("{e:#}")),
                }
                false
            }
            other => {
                writer.send_error(seq, other, format!("unsupported DAP command: `{other}`"));
                false
            }
        }
    }

    async fn shutdown_with_mode(&mut self, mode: ShutdownMode, writer: &DapWriter) {
        if self.disconnected {
            return;
        }
        self.disconnected = true;
        self.events_rx = None;
        if let Some(sess) = self.engine.session().cloned() {
            self.engine.set_session(None);
            sess.shutdown(mode).await;
        }
        writer.send_event("terminated", None);
    }

    async fn handle_launch(&mut self, raw: Value, writer: &DapWriter) -> Result<()> {
        let args: LaunchArgs = parse_args(raw)?;
        if let Some(cwd) = &args.cwd {
            let p = PathBuf::from(cwd);
            if p.is_dir() {
                std::env::set_current_dir(&p)?;
            }
            self.cwd = Some(p);
        }
        let argv = build_launch_argv(&args)?;
        if let Some(spec) = &args.heap_check {
            mpidbg_protocol::validate_heap_check_spec(spec)
                .map_err(|e| anyhow::anyhow!("invalid heapCheck `{spec}`: {e}"))?;
        }
        let mem_threshold = match &args.mem_threshold {
            Some(spec) => Some(
                mpidbg_protocol::MemThresholdWire::parse(spec)
                    .map_err(|e| anyhow::anyhow!("invalid memThreshold `{spec}`: {e}"))?,
            ),
            None => None,
        };
        let extra_env: Vec<(String, String)> = args
            .env
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();

        let stop_on_entry = args.stop_on_entry;
        let start_at = if let Some(raw_sa) = &args.start_at {
            StartAt::parse(raw_sa)
                .ok_or_else(|| anyhow::anyhow!("invalid startAt `{raw_sa}` (main|mpi-init|hold)"))?
        } else if stop_on_entry {
            StartAt::Main
        } else {
            StartAt::Hold
        };
        self.stop_on_entry = stop_on_entry;
        self.start_at = start_at;
        self.launched_mode = true;

        let opts = LaunchOptions {
            heap: args.heap || args.heap_check.is_some(),
            heap_check: args.heap_check.clone(),
            sanitizers: args.sanitizers,
            msgq: args.msgq,
            mem_threshold,
            stop_after_init: start_at == StartAt::MpiInit,
            ..Default::default()
        };

        let sess = Arc::new(
            SessionController::launch_wrapped_with(
                &argv,
                &self.daemon_bin,
                &extra_env,
                TreeConfig::default(),
                opts,
            )
            .await?,
        );
        self.attach_session(sess, writer);
        self.apply_pending_breakpoints().await;

        if stop_on_entry && start_at != StartAt::Hold {
            self.engine.set_start_at(start_at);
            let moved = self.engine.run_to(start_at).await?;
            if !moved.is_empty() {
                writer.send_output("console", &format!("{moved}\n"));
            }
        }
        self.emit_state_changed(writer, "launched");
        Ok(())
    }

    async fn handle_attach(&mut self, raw: Value, writer: &DapWriter) -> Result<()> {
        let args: AttachArgs = parse_args(raw)?;
        if let Some(cwd) = &args.cwd {
            let p = PathBuf::from(cwd);
            if p.is_dir() {
                std::env::set_current_dir(&p)?;
            }
            self.cwd = Some(p);
        }
        if let Some(spec) = &args.heap_check {
            mpidbg_protocol::validate_heap_check_spec(spec)
                .map_err(|e| anyhow::anyhow!("invalid heapCheck `{spec}`: {e}"))?;
        }
        self.launched_mode = false;
        self.stop_on_entry = true;
        self.start_at = StartAt::Hold;

        let sess = if let Some(job_id) = args.slurm_job {
            Arc::new(
                SessionController::attach_slurm_job(
                    job_id,
                    &self.daemon_bin,
                    TreeConfig::default(),
                )
                .await?,
            )
        } else if let Some(pbs_job) = &args.pbs_job {
            Arc::new(
                SessionController::attach_pbs_job(pbs_job, &self.daemon_bin, TreeConfig::default())
                    .await?,
            )
        } else if let Some(core) = &args.core {
            let exe = PathBuf::from(&core.program);
            let cores: Vec<PathBuf> = core.cores.iter().map(PathBuf::from).collect();
            Arc::new(
                SessionController::open_core_files(
                    &exe,
                    &cores,
                    &self.daemon_bin,
                    TreeConfig::default(),
                )
                .await?,
            )
        } else {
            bail!("attach requires one of `slurmJob`, `pbsJob`, or `core`");
        };

        if (args.heap || args.heap_check.is_some()) && !sess.is_core_mode() {
            let all = sess.with_psets(|ps| ps.all().clone());
            let _ = sess
                .enable_heap_tracking(&all, args.heap_check.clone())
                .await;
        }

        self.attach_session(sess, writer);
        self.apply_pending_breakpoints().await;
        self.emit_state_changed(writer, "attached");
        Ok(())
    }

    fn attach_session(&mut self, sess: Arc<SessionController>, writer: &DapWriter) {
        self.events_rx = Some(sess.subscribe_events());
        let world = sess.with_psets(|ps| ps.world_size());
        let nodes = sess.coordinator().registered_nodes().len();
        writer.send_output(
            "console",
            &format!("[mpidbg] session ready: {world} rank(s) across {nodes} node(s)\n"),
        );
        self.engine.set_session(Some(sess));
        self.invalidate_caches();
    }

    async fn apply_pending_breakpoints(&mut self) {
        let Some(sess) = self.session().cloned() else {
            return;
        };
        if sess.is_core_mode() {
            return;
        }
        let pending_src: Vec<(String, Vec<SourceBreakpoint>)> =
            self.pending_source_bps.drain().collect();
        for (path, bps) in pending_src {
            let _ = self.replace_source_breakpoints(&sess, &path, &bps).await;
        }
        let pending_fn: Vec<FunctionBreakpoint> = std::mem::take(&mut self.pending_func_bps);
        if !pending_fn.is_empty() {
            let _ = self.replace_function_breakpoints(&sess, &pending_fn).await;
        }
    }

    async fn replace_source_breakpoints(
        &mut self,
        sess: &Arc<SessionController>,
        path: &str,
        bps: &[SourceBreakpoint],
    ) -> Vec<Value> {
        let live = sess
            .with_psets(|ps| ps.all().clone())
            .difference(&sess.exited_ranks());
        if let Some(old_ids) = self.installed_source_bps.remove(path) {
            for id in old_ids {
                let _ = sess.delete_breakpoint(&live, id).await;
            }
        }
        let mut new_ids = Vec::new();
        let mut results = Vec::new();
        for bp in bps {
            let loc = format!("{path}:{}", bp.line);
            let cond = bp
                .condition
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            let (id, buckets) = sess.insert_breakpoint(&live, &loc, cond, false).await;
            let (verified, message) = eval_break_buckets(&buckets);
            new_ids.push(id);
            results.push(json!({
                "id": id,
                "verified": verified,
                "line": bp.line,
                "message": message,
            }));
        }
        if !new_ids.is_empty() {
            self.installed_source_bps.insert(path.to_string(), new_ids);
        }
        results
    }

    async fn replace_function_breakpoints(
        &mut self,
        sess: &Arc<SessionController>,
        bps: &[FunctionBreakpoint],
    ) -> Vec<Value> {
        let live = sess
            .with_psets(|ps| ps.all().clone())
            .difference(&sess.exited_ranks());
        for id in self.installed_func_bps.drain(..) {
            let _ = sess.delete_breakpoint(&live, id).await;
        }
        let mut results = Vec::new();
        for bp in bps {
            let cond = bp
                .condition
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            let (id, buckets) = sess.insert_breakpoint(&live, &bp.name, cond, false).await;
            let (verified, message) = eval_break_buckets(&buckets);
            self.installed_func_bps.push(id);
            results.push(json!({
                "id": id,
                "verified": verified,
                "message": message,
            }));
        }
        results
    }

    async fn handle_set_breakpoints(&mut self, raw: Value) -> Result<Value> {
        let args: SetBreakpointsArgs = parse_args(raw)?;
        let path = args.source.path.unwrap_or_default();
        if path.is_empty() {
            return Ok(json!({ "breakpoints": [] }));
        }
        let Some(sess) = self.session().cloned() else {
            self.pending_source_bps
                .insert(path.clone(), args.breakpoints.clone());
            let bps: Vec<Value> = args
                .breakpoints
                .iter()
                .map(|b| {
                    json!({
                        "verified": false,
                        "line": b.line,
                        "message": "pending session launch",
                    })
                })
                .collect();
            return Ok(json!({ "breakpoints": bps }));
        };
        if sess.is_core_mode() {
            let bps: Vec<Value> = args
                .breakpoints
                .iter()
                .map(|b| {
                    json!({
                        "verified": false,
                        "line": b.line,
                        "message": "breakpoints are unavailable in post-mortem core sessions",
                    })
                })
                .collect();
            return Ok(json!({ "breakpoints": bps }));
        }
        let bps = self
            .replace_source_breakpoints(&sess, &path, &args.breakpoints)
            .await;
        Ok(json!({ "breakpoints": bps }))
    }

    async fn handle_set_function_breakpoints(&mut self, raw: Value) -> Result<Value> {
        let args: SetFunctionBreakpointsArgs = parse_args(raw)?;
        let Some(sess) = self.session().cloned() else {
            self.pending_func_bps = args.breakpoints.clone();
            let bps: Vec<Value> = args
                .breakpoints
                .iter()
                .map(|_| json!({ "verified": false, "message": "pending session launch" }))
                .collect();
            return Ok(json!({ "breakpoints": bps }));
        };
        if sess.is_core_mode() {
            let bps: Vec<Value> = args
                .breakpoints
                .iter()
                .map(|_| json!({ "verified": false, "message": "unavailable in core session" }))
                .collect();
            return Ok(json!({ "breakpoints": bps }));
        }
        let bps = self
            .replace_function_breakpoints(&sess, &args.breakpoints)
            .await;
        Ok(json!({ "breakpoints": bps }))
    }

    async fn handle_configuration_done(&mut self, writer: &DapWriter) -> Result<()> {
        self.apply_pending_breakpoints().await;
        self.configured = true;
        let Some(sess) = self.session().cloned() else {
            return Ok(());
        };
        if self.stop_on_entry || !self.launched_mode || sess.is_core_mode() {
            let rep = sess
                .with_psets(|ps| {
                    ps.stopped()
                        .iter()
                        .next()
                        .or_else(|| ps.all().iter().next())
                })
                .unwrap_or(0);
            let reason = if sess.is_core_mode() {
                "exception"
            } else if self.launched_mode {
                "entry"
            } else {
                "pause"
            };
            writer.send_event(
                "stopped",
                Some(json!({
                    "reason": reason,
                    "description": if sess.is_core_mode() { "core dump loaded" } else { "stopped on entry" },
                    "threadId": i64::from(rep) + 1,
                    "allThreadsStopped": true,
                })),
            );
            self.emit_state_changed(writer, reason);
        } else {
            let all = sess
                .with_psets(|ps| ps.all().clone())
                .difference(&sess.exited_ranks());
            if !all.is_empty() {
                sess.continue_ranks(&all).await;
                self.emit_state_changed(writer, "continued");
            }
        }
        Ok(())
    }

    fn handle_threads(&self) -> Value {
        let Some(sess) = self.session() else {
            return json!({ "threads": [] });
        };
        let faults = sess.fault_reasons();
        let exited = sess.exited_ranks();
        let mut selected: Vec<u32> = Vec::new();
        sess.with_psets(|ps| {
            let world = ps.world_size();
            if world as usize <= MAX_DAP_THREADS {
                selected.extend(0..world);
            } else {
                for r in ps
                    .faulting()
                    .iter()
                    .chain(ps.focused().1.iter())
                    .chain(0..world)
                {
                    if selected.len() >= MAX_DAP_THREADS {
                        break;
                    }
                    if !selected.contains(&r) {
                        selected.push(r);
                    }
                }
                selected.sort_unstable();
            }
            let threads: Vec<Value> = selected
                .into_iter()
                .map(|r| {
                    let status = if exited.contains(r) {
                        "exited".to_string()
                    } else if ps.faulting().contains(r) {
                        match faults.get(&r) {
                            Some(f) => format!("faulting: {f}"),
                            None => "faulting".to_string(),
                        }
                    } else if ps.stopped().contains(r) {
                        "stopped".to_string()
                    } else if ps.running().contains(r) {
                        "running".to_string()
                    } else {
                        "unknown".to_string()
                    };
                    json!({
                        "id": i64::from(r) + 1,
                        "name": format!("Rank {r} [{status}]"),
                    })
                })
                .collect();
            json!({ "threads": threads })
        })
    }

    async fn handle_stack_trace(&mut self, raw: Value) -> Result<Value> {
        let args: StackTraceArgs = parse_args(raw)?;
        let Some(sess) = self.session().cloned() else {
            return Ok(json!({ "stackFrames": [], "totalFrames": 0 }));
        };
        if args.thread_id < 1 {
            bail!("invalid threadId {} (expected >= 1)", args.thread_id);
        }
        let rank = (args.thread_id - 1) as u32;
        let max_depth = args
            .levels
            .map(|l| (args.start_frame.unwrap_or(0) + l).max(16) as u32)
            .unwrap_or(64)
            .min(256);
        let scope = if sess.show_system_threads() {
            ThreadScope::All
        } else {
            ThreadScope::User
        };

        let mut frames = Vec::new();
        let buckets = sess
            .fetch_stacks(&RankSet::singleton(rank), max_depth, scope)
            .await;
        for (_, payload) in buckets {
            match payload {
                AggregatedPayload::StackTrace { frames: f } => {
                    frames = f;
                    break;
                }
                AggregatedPayload::ThreadStacks { threads } => {
                    if let Some(main_t) = threads
                        .iter()
                        .find(|t| t.kind == mpidbg_protocol::ThreadKind::Main)
                        .or_else(|| threads.first())
                    {
                        frames = main_t.frames.clone();
                        break;
                    }
                }
                _ => {}
            }
        }
        if frames.is_empty() {
            if let Some(top) = sess.latest_frames().get(&rank).cloned() {
                frames.push(top);
            }
        }

        let total = frames.len();
        let start = args.start_frame.unwrap_or(0).min(total);
        let count = args.levels.unwrap_or(total.saturating_sub(start));
        let slice = &frames[start..total.min(start.saturating_add(count))];

        let mut dap_frames = Vec::with_capacity(slice.len());
        for f in slice {
            let fid = self.alloc_frame_id(rank, f.level);
            let source = resolve_dap_source(
                f.fullname.as_deref().or(f.file.as_deref()),
                self.cwd.as_deref(),
            );
            let mut obj = json!({
                "id": fid,
                "name": f.func,
                "line": f.line.unwrap_or(0),
                "column": 0,
                "instructionPointerReference": format!("0x{:x}", f.addr),
            });
            if let Some(src) = source {
                obj["source"] = src;
            }
            dap_frames.push(obj);
        }

        Ok(json!({
            "stackFrames": dap_frames,
            "totalFrames": total,
        }))
    }

    async fn handle_scopes(&mut self, raw: Value) -> Result<Value> {
        let args: ScopesArgs = parse_args(raw)?;
        let Some((rank, level)) = self.frames.get(&args.frame_id).copied() else {
            return Ok(json!({ "scopes": [] }));
        };
        let Some(sess) = self.session().cloned() else {
            return Ok(json!({ "scopes": [] }));
        };
        if level > 0 && !sess.is_core_mode() {
            let _ = sess
                .select_frame(&RankSet::singleton(rank), FrameSelector::Level(level))
                .await;
        }
        let focused_name = sess.with_psets(|ps| ps.focused().0.to_string());
        let locals_ref = self.alloc_var_ref(VarScopeRef::RankLocals { rank, level });
        let collapsed_ref = self.alloc_var_ref(VarScopeRef::CollapsedLocals);
        let regs_ref = self.alloc_var_ref(VarScopeRef::RankRegisters { rank });
        Ok(json!({
            "scopes": [
                {
                    "name": format!("Locals (Rank {rank})"),
                    "variablesReference": locals_ref,
                    "expensive": false,
                },
                {
                    "name": format!("Collapsed Locals ({focused_name})"),
                    "variablesReference": collapsed_ref,
                    "expensive": false,
                },
                {
                    "name": format!("Registers (Rank {rank})"),
                    "variablesReference": regs_ref,
                    "expensive": true,
                },
            ]
        }))
    }

    async fn handle_variables(&mut self, raw: Value) -> Result<Value> {
        let args: VariablesArgs = parse_args(raw)?;
        let Some(scope) = self.var_refs.get(&args.variables_reference).cloned() else {
            return Ok(json!({ "variables": [] }));
        };
        let Some(sess) = self.session().cloned() else {
            return Ok(json!({ "variables": [] }));
        };
        let mut vars = Vec::new();
        match scope {
            VarScopeRef::RankLocals { rank, level } => {
                if !sess.is_core_mode() {
                    let _ = sess
                        .select_frame(&RankSet::singleton(rank), FrameSelector::Level(level))
                        .await;
                }
                let buckets = sess.fetch_locals(&RankSet::singleton(rank)).await;
                for (_, payload) in buckets {
                    if let AggregatedPayload::LocalsList { vars: list } = payload {
                        for v in list {
                            vars.push(json!({
                                "name": v.name,
                                "value": v.value.unwrap_or_else(|| "<unavailable>".into()),
                                "type": v.var_type.unwrap_or_default(),
                                "variablesReference": 0,
                            }));
                        }
                    }
                }
            }
            VarScopeRef::CollapsedLocals => {
                let target = sess.with_psets(|ps| {
                    let f = ps.focused().1.intersection(ps.stopped());
                    if f.is_empty() {
                        ps.stopped().clone()
                    } else {
                        f
                    }
                });
                let collapsed = fetch_collapsed_locals(&sess, &target).await;
                for cv in collapsed {
                    if cv.buckets.len() <= 1 {
                        let value = cv
                            .buckets
                            .first()
                            .map(|(_, v)| v.clone())
                            .unwrap_or_else(|| "<unavailable>".into());
                        vars.push(json!({
                            "name": cv.name,
                            "value": value,
                            "type": cv.var_type.unwrap_or_default(),
                            "variablesReference": 0,
                        }));
                    } else {
                        let pairs: Vec<(String, String)> = cv
                            .buckets
                            .iter()
                            .map(|(rs, v)| (format_rank_ranges(rs), v.clone()))
                            .collect();
                        let summary = format!("divergent ({} values)", pairs.len());
                        let child_ref = self.alloc_var_ref(VarScopeRef::CollapsedBuckets(pairs));
                        vars.push(json!({
                            "name": cv.name,
                            "value": summary,
                            "type": cv.var_type.unwrap_or_default(),
                            "variablesReference": child_ref,
                        }));
                    }
                }
            }
            VarScopeRef::CollapsedBuckets(pairs) => {
                for (ranks, val) in pairs {
                    vars.push(json!({
                        "name": ranks,
                        "value": val,
                        "variablesReference": 0,
                    }));
                }
            }
            VarScopeRef::RankRegisters { rank } => {
                let buckets = sess.read_registers(&RankSet::singleton(rank)).await;
                for (_, payload) in buckets {
                    if let AggregatedPayload::Registers { regs } = payload {
                        for (name, val) in regs {
                            vars.push(json!({
                                "name": name,
                                "value": val,
                                "variablesReference": 0,
                            }));
                        }
                    }
                }
            }
        }
        Ok(json!({ "variables": vars }))
    }

    async fn handle_evaluate(&mut self, raw: Value, writer: &DapWriter) -> Result<Value> {
        let args: EvaluateArgs = parse_args(raw)?;
        let expr = args.expression.trim();
        let context = args.context.as_deref().unwrap_or("");
        if expr.is_empty() {
            return Ok(json!({ "result": "", "variablesReference": 0 }));
        }

        if context == "repl"
            && (expr.starts_with(':') || parse_debug_command(expr).is_ok_and(|c| c.is_some()))
        {
            let outcome = self.engine.execute_line(expr).await?;
            let text = match outcome {
                CommandOutcome::Noop => String::new(),
                CommandOutcome::Output(s) | CommandOutcome::Quit(s) => s,
            };
            self.invalidate_caches();
            self.emit_state_changed(writer, "repl");
            return Ok(json!({
                "result": text,
                "variablesReference": 0,
            }));
        }

        let Some(sess) = self.session().cloned() else {
            bail!("no active mpidbg session");
        };
        let target = if let Some(fid) = args.frame_id {
            if let Some(&(rank, level)) = self.frames.get(&fid) {
                if level > 0 && !sess.is_core_mode() {
                    let _ = sess
                        .select_frame(&RankSet::singleton(rank), FrameSelector::Level(level))
                        .await;
                }
                if context == "hover" {
                    RankSet::singleton(rank)
                } else {
                    focused_or_all_stopped(&sess)
                }
            } else {
                focused_or_all_stopped(&sess)
            }
        } else {
            focused_or_all_stopped(&sess)
        };
        let buckets = sess.evaluate_expr(&target, expr).await;
        let result = if context == "hover" && buckets.len() == 1 {
            match &buckets[0].1 {
                AggregatedPayload::EvalResult { value, .. } => value.clone(),
                AggregatedPayload::Error { message } => format!("<error: {message}>"),
                _ => format_eval_buckets(expr, buckets),
            }
        } else {
            format_eval_buckets(expr, buckets)
        };
        Ok(json!({
            "result": result,
            "variablesReference": 0,
        }))
    }

    async fn handle_continue(&mut self, raw: Value, writer: &DapWriter) -> Result<Value> {
        let args: ContinueArgs = parse_args(raw).unwrap_or_default();
        let Some(sess) = self.session().cloned() else {
            return Ok(json!({ "allThreadsContinued": true }));
        };
        if sess.is_core_mode() {
            bail!("cannot continue a post-mortem core-file session");
        }
        let target = resolve_resume_target(&sess, args.thread_id, args.single_thread);
        if target.is_empty() {
            return Ok(json!({ "allThreadsContinued": false }));
        }
        let all_continued = {
            let live_stopped = sess
                .with_psets(|ps| ps.stopped().clone())
                .difference(&sess.exited_ranks());
            target == live_stopped
        };
        self.invalidate_caches();
        sess.continue_ranks(&target).await;
        self.emit_state_changed(writer, "continued");
        Ok(json!({ "allThreadsContinued": all_continued }))
    }

    async fn handle_step(
        &mut self,
        raw: Value,
        cmd: mpidbg_protocol::DownstreamCmd,
        writer: &DapWriter,
    ) -> Result<()> {
        let args: StepArgs = parse_args(raw).unwrap_or_default();
        let Some(sess) = self.session().cloned() else {
            bail!("no active mpidbg session");
        };
        if sess.is_core_mode() {
            bail!("cannot step a post-mortem core-file session");
        }
        let target = resolve_resume_target(&sess, args.thread_id, args.single_thread);
        if target.is_empty() {
            bail!("no stopped ranks to step");
        }
        self.invalidate_caches();
        sess.step_cmd(&target, cmd).await;
        self.emit_state_changed(writer, "stepping");
        Ok(())
    }

    async fn handle_pause(&mut self, raw: Value) -> Result<()> {
        let args: PauseArgs = parse_args(raw).unwrap_or_default();
        let Some(sess) = self.session().cloned() else {
            bail!("no active mpidbg session");
        };
        if sess.is_core_mode() {
            return Ok(());
        }
        let target = sess.with_psets(|ps| {
            let running = ps.running();
            let focused_running = ps.focused().1.intersection(running);
            if !focused_running.is_empty() {
                focused_running
            } else if !running.is_empty() {
                running.clone()
            } else if let Some(tid) = args.thread_id.filter(|&id| id >= 1) {
                RankSet::singleton((tid - 1) as u32)
            } else {
                RankSet::empty()
            }
        });
        if !target.is_empty() {
            sess.interrupt_ranks(&target).await;
        }
        Ok(())
    }

    async fn handle_disassemble(&self, raw: Value) -> Result<Value> {
        let args: DisassembleArgs = parse_args(raw).unwrap_or_default();
        let Some(sess) = self.session().cloned() else {
            return Ok(json!({ "instructions": [] }));
        };
        let target = focused_or_all_stopped(&sess);
        let count = args.instruction_count.unwrap_or(24).clamp(1, 200);
        let buckets = sess.disassemble(&target, count).await;
        let mut insns = Vec::new();
        for (_, payload) in buckets {
            if let AggregatedPayload::Disassembly { lines } = payload {
                for line in lines {
                    insns.push(parse_disasm_line(&line));
                }
                break;
            }
        }
        if insns.is_empty() {
            let addr = args.memory_reference.unwrap_or_else(|| "0x0".into());
            insns.push(json!({
                "address": addr,
                "instruction": "(no disassembly available)",
            }));
        }
        Ok(json!({ "instructions": insns }))
    }

    // -----------------------------------------------------------------------
    // Custom `mpidbg/*` panel endpoints
    // -----------------------------------------------------------------------

    async fn handle_stack_tree(&self, raw: Value) -> Result<Value> {
        let args: StackTreeArgs = parse_args(raw).unwrap_or_default();
        let Some(sess) = self.session().cloned() else {
            return Ok(serde_json::to_value(StackTreeResponse {
                active: false,
                world_size: 0,
                focused_name: "(detached)".into(),
                focused_ranks: "[]".into(),
                stopped_ranks: "[]".into(),
                running_ranks: "[]".into(),
                faulting_ranks: "[]".into(),
                exited_ranks: "[]".into(),
                groups: Vec::new(),
                roots: Vec::new(),
                nodes: Vec::new(),
                divergence_points: Vec::new(),
                errors: Vec::new(),
            })?);
        };
        let max_depth = args.max_depth.unwrap_or(32).clamp(1, 128);
        let exited = sess.exited_ranks();
        let (world_size, focused_name, focused, stopped, running, faulting, groups) = sess
            .with_psets(|ps| {
                let (fname, fset) = ps.focused();
                (
                    ps.world_size(),
                    fname.to_string(),
                    fset.clone(),
                    ps.stopped().clone(),
                    ps.running().clone(),
                    ps.faulting().clone(),
                    ps.list_sets()
                        .into_iter()
                        .map(|(n, s)| PsetGroupDto {
                            name: n,
                            ranks: format_rank_ranges(s),
                            count: s.len(),
                        })
                        .collect::<Vec<_>>(),
                )
            });
        let live_stopped = stopped.difference(&exited);
        let (tree, errs) = if live_stopped.is_empty() {
            (ParallelStackTree::new(), Vec::new())
        } else {
            sess.fetch_stack_tree_and_errors(&live_stopped, max_depth)
                .await
        };
        let errors: Vec<String> = errs
            .into_iter()
            .map(|(rs, msg)| format!("{}: {msg}", format_rank_ranges(&rs)))
            .collect();

        let nodes: Vec<StackTreeNodeDto> = tree
            .nodes()
            .iter()
            .map(|n| {
                let synthetic = mpidbg_protocol::StackFrameWire {
                    level: 0,
                    addr: 0,
                    func: n.key.func.clone(),
                    file: n.key.file.clone(),
                    fullname: n.fullname.clone(),
                    line: n.primary_line(),
                };
                StackTreeNodeDto {
                    id: n.id,
                    depth: n.depth,
                    func: n.key.func.clone(),
                    file: n.key.file.clone(),
                    fullname: n.fullname.clone(),
                    lines: n.lines.iter().copied().collect(),
                    caller_line: n.key.caller_line,
                    ranks: format_rank_ranges(&n.ranks),
                    rank_list: n.ranks.iter().take(MAX_RANK_LIST).collect(),
                    rank_count: n.ranks.len(),
                    stopped_here: format_rank_ranges(&n.stopped_here),
                    stopped_count: n.stopped_here.len(),
                    is_user_frame: is_user_frame(&synthetic),
                    children: n.children.clone(),
                }
            })
            .collect();

        let divergence_points: Vec<DivergencePointDto> = tree
            .find_divergence_points()
            .into_iter()
            .map(|dp| DivergencePointDto {
                node_id: dp.node_id,
                func: dp.func,
                file: dp.file,
                ranks: format_rank_ranges(&dp.ranks),
                is_user_frame: dp.is_user_frame,
                branches: dp
                    .branches
                    .into_iter()
                    .map(|b| DivergenceBranchDto {
                        node_id: b.node_id,
                        ranks: format_rank_ranges(&b.ranks),
                        func: b.func,
                        file: b.file,
                        caller_line: b.caller_line,
                        leaf_summary: b.leaf_summary,
                    })
                    .collect(),
            })
            .collect();

        Ok(serde_json::to_value(StackTreeResponse {
            active: true,
            world_size,
            focused_name,
            focused_ranks: format_rank_ranges(&focused),
            stopped_ranks: format_rank_ranges(&stopped),
            running_ranks: format_rank_ranges(&running),
            faulting_ranks: format_rank_ranges(&faulting),
            exited_ranks: format_rank_ranges(&exited),
            groups,
            roots: tree.roots().to_vec(),
            nodes,
            divergence_points,
            errors,
        })?)
    }

    async fn handle_sparklines(&self, raw: Value) -> Result<Value> {
        let args: SparklinesArgs = parse_args(raw).unwrap_or_default();
        let Some(sess) = self.session().cloned() else {
            return Ok(serde_json::to_value(SparklinesResponse {
                active: false,
                world_size: 0,
                focused_name: "(detached)".into(),
                focused_ranks: "[]".into(),
                total_outliers: "[]".into(),
                entries: Vec::new(),
            })?);
        };
        let bins = args.bins.unwrap_or(32).clamp(4, 128);
        let (world_size, focused_name, focused) = sess.with_psets(|ps| {
            let (fname, fset) = ps.focused();
            (ps.world_size(), fname.to_string(), fset.clone())
        });
        let target = focused_or_all_stopped(&sess);
        let mut entries = Vec::new();
        let mut all_outliers = RankSet::empty();

        if !args.expressions.is_empty() && !target.is_empty() {
            for expr in &args.expressions {
                let expr = expr.trim();
                if expr.is_empty() {
                    continue;
                }
                let (merged, _) = sess.evaluate_stats(&target, expr, bins).await;
                if let Some(w) = merged {
                    let sum = summarize(&w);
                    let outliers = sum.outliers();
                    all_outliers.union_assign(&outliers);
                    let spark = sparkline(&w, bins as usize);
                    let bin_dtos: Vec<SparklineBinDto> = w
                        .bins
                        .iter()
                        .map(|b| SparklineBinDto {
                            bin: b.bin,
                            count: b.count,
                            min: (b.count > 0)
                                .then(|| finite_opt(f64::from_bits(b.min_bits)))
                                .flatten(),
                            max: (b.count > 0)
                                .then(|| finite_opt(f64::from_bits(b.max_bits)))
                                .flatten(),
                            non_finite: b.non_finite,
                        })
                        .collect();
                    let is_divergent = !outliers.is_empty()
                        || sum.stddev > 0.0
                        || !sum.nan.is_empty()
                        || !sum.inf.is_empty();
                    entries.push(SparklineEntryDto {
                        expr: expr.to_string(),
                        count: sum.count,
                        mean: finite_opt(sum.mean),
                        stddev: finite_opt(sum.stddev),
                        min: sum.min.and_then(|(v, _)| finite_opt(v)),
                        min_rank: sum.min.map(|(_, r)| r),
                        max: sum.max.and_then(|(v, _)| finite_opt(v)),
                        max_rank: sum.max.map(|(_, r)| r),
                        sparkline: spark,
                        bins: bin_dtos,
                        nan_ranks: format_rank_ranges(&sum.nan),
                        inf_ranks: format_rank_ranges(&sum.inf),
                        outlier_ranks: format_rank_ranges(&outliers),
                        outlier_count: outliers.len(),
                        is_divergent,
                        buckets: Vec::new(),
                    });
                }
            }
        } else if !target.is_empty() {
            let mut locals = fetch_collapsed_locals(&sess, &target).await;
            for (id, expr) in self.engine.displays() {
                let raw = sess.evaluate_expr(&target, expr).await;
                let mut grouped: HashMap<String, RankSet> = HashMap::new();
                for (rs, payload) in raw {
                    let val = match payload {
                        AggregatedPayload::EvalResult { value, .. } => value,
                        AggregatedPayload::Error { message } => format!("<error: {message}>"),
                        _ => continue,
                    };
                    grouped
                        .entry(val)
                        .and_modify(|acc| acc.union_assign(&rs))
                        .or_insert(rs);
                }
                let mut buckets: Vec<(RankSet, String)> =
                    grouped.into_iter().map(|(v, rs)| (rs, v)).collect();
                buckets.sort_by_key(|(rs, _)| rs.iter().next().unwrap_or(u32::MAX));
                locals.push(mpidbg_coord::CollapsedVar {
                    name: expr.clone(),
                    var_type: Some(format!("display #{id}")),
                    is_arg: false,
                    buckets,
                });
            }
            for cv in locals {
                let w =
                    mpidbg_core::var_stats::from_buckets(&cv.name, &cv.buckets, world_size, bins);
                let sum = summarize(&w);
                let outliers = sum.outliers();
                all_outliers.union_assign(&outliers);
                let has_data = sum.count > 0 || !sum.nan.is_empty() || !sum.inf.is_empty();
                if !has_data && cv.buckets.len() <= 1 {
                    continue;
                }
                let spark = sparkline(&w, bins as usize);
                let bin_dtos: Vec<SparklineBinDto> = w
                    .bins
                    .iter()
                    .map(|b| SparklineBinDto {
                        bin: b.bin,
                        count: b.count,
                        min: (b.count > 0)
                            .then(|| finite_opt(f64::from_bits(b.min_bits)))
                            .flatten(),
                        max: (b.count > 0)
                            .then(|| finite_opt(f64::from_bits(b.max_bits)))
                            .flatten(),
                        non_finite: b.non_finite,
                    })
                    .collect();
                let buckets: Vec<ValueBucketDto> = cv
                    .buckets
                    .iter()
                    .map(|(rs, val)| ValueBucketDto {
                        ranks: format_rank_ranges(rs),
                        value: val.clone(),
                    })
                    .collect();
                let is_divergent = cv.buckets.len() > 1 || !outliers.is_empty();
                entries.push(SparklineEntryDto {
                    expr: cv.name,
                    count: sum.count,
                    mean: (sum.count > 0).then(|| finite_opt(sum.mean)).flatten(),
                    stddev: (sum.count > 0).then(|| finite_opt(sum.stddev)).flatten(),
                    min: sum.min.and_then(|(v, _)| finite_opt(v)),
                    min_rank: sum.min.map(|(_, r)| r),
                    max: sum.max.and_then(|(v, _)| finite_opt(v)),
                    max_rank: sum.max.map(|(_, r)| r),
                    sparkline: spark,
                    bins: bin_dtos,
                    nan_ranks: format_rank_ranges(&sum.nan),
                    inf_ranks: format_rank_ranges(&sum.inf),
                    outlier_ranks: format_rank_ranges(&outliers),
                    outlier_count: outliers.len(),
                    is_divergent,
                    buckets,
                });
            }
        }

        if !all_outliers.is_empty() {
            let _ = sess.with_psets_mut(|ps| ps.define("$outliers", all_outliers.clone()));
        }

        Ok(serde_json::to_value(SparklinesResponse {
            active: true,
            world_size,
            focused_name,
            focused_ranks: format_rank_ranges(&focused),
            total_outliers: format_rank_ranges(&all_outliers),
            entries,
        })?)
    }

    async fn handle_message_queues(&self) -> Result<Value> {
        let Some(sess) = self.session().cloned() else {
            return Ok(serde_json::to_value(MessageQueuesResponse {
                active: false,
                enabled: false,
                world_size: 0,
                has_deadlock: false,
                summary: "no active session".into(),
                deadlocked_ranks: "[]".into(),
                blocked_ranks: "[]".into(),
                cycles: Vec::new(),
                dependents: Vec::new(),
                waits_on_exited: Vec::new(),
                mismatched_collectives: Vec::new(),
                collective_param_mismatches: Vec::new(),
                incomplete_collectives: Vec::new(),
                collective_site_mismatches: Vec::new(),
                ranks: Vec::new(),
                errors: Vec::new(),
                formatted_text: String::new(),
            })?);
        };
        let world_size = sess.with_psets(|ps| ps.world_size());
        let (snaps, report, errs) = sess.deadlock_analysis().await;
        let all = RankSet::from_iter(snaps.keys().copied());
        if report.has_deadlock() {
            let _ = sess.with_psets_mut(|ps| ps.define("$deadlocked", report.deadlocked.clone()));
        }
        let summary = mpidbg_coord::queues::deadlock_summary(&report)
            .unwrap_or_else(|| "no deadlock cycle".into());
        let mut formatted = mpidbg_coord::queues::format_deadlock(&report, &all);
        formatted.push('\n');
        formatted.push_str(&mpidbg_coord::queues::format_queues(&snaps, &all));
        let errors: Vec<String> = errs
            .into_iter()
            .map(|(rs, e)| format!("{}: {e}", format_rank_ranges(&rs)))
            .collect();

        let ranks: Vec<RankQueueDto> = snaps
            .iter()
            .map(|(&rank, q)| RankQueueDto {
                rank,
                blocked_in: q.blocked_in.clone(),
                ops: q
                    .ops
                    .iter()
                    .map(|op| MsgOpDto {
                        class: match op.class {
                            MsgOpClass::PendingSend => "send",
                            MsgOpClass::PostedRecv => "recv",
                            MsgOpClass::Unexpected => "unexpected",
                        }
                        .to_string(),
                        status: format!("{:?}", op.status).to_ascii_lowercase(),
                        comm: op.comm.clone(),
                        peer: op.peer,
                        tag: op.tag,
                        bytes: op.bytes,
                        count: op.count,
                        wait: match op.wait {
                            MsgWait::None => "none",
                            MsgWait::All => "all",
                            MsgWait::Any => "any",
                        }
                        .to_string(),
                        detail: op.detail.clone(),
                    })
                    .collect(),
            })
            .collect();

        let enabled = sess.launch_options().msgq || snaps.values().any(|q| !q.sources.is_empty());

        Ok(serde_json::to_value(MessageQueuesResponse {
            active: true,
            enabled,
            world_size,
            has_deadlock: report.has_deadlock(),
            summary,
            deadlocked_ranks: format_rank_ranges(&report.deadlocked),
            blocked_ranks: format_rank_ranges(&report.blocked),
            cycles: report
                .cycles
                .into_iter()
                .map(|c| {
                    c.into_iter()
                        .map(|e| WaitEdgeDto {
                            from: e.from,
                            to: e.to,
                            reason: e.reason,
                        })
                        .collect()
                })
                .collect(),
            dependents: report
                .dependents
                .into_iter()
                .map(|(rank, waits_on)| DependentDto { rank, waits_on })
                .collect(),
            waits_on_exited: report
                .waits_on_exited
                .into_iter()
                .map(|(rank, waits_on)| DependentDto { rank, waits_on })
                .collect(),
            mismatched_collectives: report
                .mismatched_collectives
                .into_iter()
                .map(|(call, rs)| MismatchedCollectiveDto {
                    call,
                    ranks: format_rank_ranges(&rs),
                })
                .collect(),
            collective_param_mismatches: report.collective_param_mismatches,
            incomplete_collectives: report.incomplete_collectives,
            collective_site_mismatches: report
                .collective_site_mismatches
                .into_iter()
                .map(|s| SiteMismatchDto {
                    short: s.short,
                    text: s.text,
                })
                .collect(),
            ranks,
            errors,
            formatted_text: formatted,
        })?)
    }

    async fn handle_focus(&mut self, raw: Value, writer: &DapWriter) -> Result<Value> {
        let args: FocusArgs = parse_args(raw)?;
        let Some(sess) = self.session().cloned() else {
            bail!("no active mpidbg session");
        };
        let expr = normalize_focus_expr(&args.expr);
        if PsetRegistry::needs_topology(&expr) {
            sess.refresh_topology().await;
        }
        let (focused_name, focused_ranks, count) = sess.with_psets_mut(|ps| -> Result<_> {
            let set = ps.focus_expr(&expr)?;
            let name = if let Some(def) = args.define_as.as_deref().map(str::trim) {
                if !def.is_empty() {
                    ps.define(def, set.clone())?;
                    def.to_string()
                } else {
                    ps.focused().0.to_string()
                }
            } else {
                ps.focused().0.to_string()
            };
            Ok((name, format_rank_ranges(&set), set.len()))
        })?;
        self.invalidate_caches();
        self.emit_state_changed(writer, "focus");
        Ok(serde_json::to_value(FocusResponse {
            focused_name,
            focused_ranks,
            count,
        })?)
    }
}

/// Accepts bare rank/range shorthands (`"0"`, `"1-3"`, `"0, 2, 5-7"`, `"0..7:2"`) in addition to
/// full pset algebra (`"[0-3]"`, `"$all"`, `"comm('row')[0]"`).
fn normalize_focus_expr(raw: &str) -> String {
    let trimmed = raw.trim();
    if !trimmed.is_empty()
        && trimmed.as_bytes()[0].is_ascii_digit()
        && trimmed.bytes().all(|b| {
            b.is_ascii_digit() || b.is_ascii_whitespace() || matches!(b, b',' | b'-' | b'.' | b':')
        })
    {
        format!("[{trimmed}]")
    } else {
        trimmed.to_string()
    }
}

fn initialize_capabilities() -> Value {
    json!({
        "supportsConfigurationDoneRequest": true,
        "supportsFunctionBreakpoints": true,
        "supportsConditionalBreakpoints": true,
        "supportsEvaluateForHovers": true,
        "supportsTerminateRequest": true,
        "supportsDisassembleRequest": true,
        "supportsSingleThreadExecutionRequests": true,
    })
}

fn parse_args<T: DeserializeOwned>(value: Value) -> Result<T> {
    if value.is_null() {
        serde_json::from_value(json!({})).map_err(Into::into)
    } else {
        serde_json::from_value(value).map_err(Into::into)
    }
}

fn build_launch_argv(args: &LaunchArgs) -> Result<Vec<String>> {
    if !args.command.is_empty() {
        return Ok(args.command.clone());
    }
    let Some(program) = args.program.as_deref().filter(|s| !s.is_empty()) else {
        bail!("launch requires either `command` argv or `program`");
    };
    let launcher = args.launcher.as_deref().unwrap_or("mpirun");
    let np = args.ranks.or(args.np).unwrap_or(2);
    let mut argv = vec![launcher.to_string()];
    argv.extend(args.launcher_args.iter().cloned());
    let base = Path::new(launcher)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(launcher);
    if base == "srun" {
        argv.push("-n".into());
    } else {
        argv.push("-np".into());
    }
    argv.push(np.to_string());
    argv.push(program.to_string());
    argv.extend(args.args.iter().cloned());
    Ok(argv)
}

fn eval_break_buckets(buckets: &[(RankSet, AggregatedPayload)]) -> (bool, Option<String>) {
    let mut verified = false;
    let mut notes = Vec::new();
    for (rs, payload) in buckets {
        match payload {
            AggregatedPayload::BreakInserted { resolved_loc, .. } => {
                if resolved_loc.contains("PENDING") {
                    notes.push(format!(
                        "{}: pending ({resolved_loc})",
                        format_rank_ranges(rs)
                    ));
                } else {
                    verified = true;
                }
            }
            AggregatedPayload::Error { message } => {
                notes.push(format!("{}: {message}", format_rank_ranges(rs)));
            }
            _ => {}
        }
    }
    let message = (!notes.is_empty()).then(|| notes.join("; "));
    (verified, message)
}

fn resolve_dap_source(raw: Option<&str>, cwd: Option<&Path>) -> Option<Value> {
    let raw = raw?.trim();
    if raw.is_empty() {
        return None;
    }
    let p = Path::new(raw);
    let resolved = if p.is_absolute() {
        p.to_path_buf()
    } else if let Some(base) = cwd {
        let joined = base.join(p);
        if joined.exists() {
            joined.canonicalize().unwrap_or(joined)
        } else {
            p.to_path_buf()
        }
    } else {
        p.to_path_buf()
    };
    let name = resolved
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(raw)
        .to_string();
    Some(json!({
        "name": name,
        "path": resolved.to_string_lossy(),
    }))
}

fn focused_or_all_stopped(sess: &SessionController) -> RankSet {
    let exited = sess.exited_ranks();
    sess.with_psets(|ps| {
        let live_stopped = ps.stopped().difference(&exited);
        let focused_stopped = ps.focused().1.intersection(&live_stopped);
        if !focused_stopped.is_empty() {
            focused_stopped
        } else {
            live_stopped
        }
    })
}

fn resolve_resume_target(
    sess: &SessionController,
    thread_id: Option<i64>,
    single_thread: bool,
) -> RankSet {
    if single_thread {
        if let Some(tid) = thread_id.filter(|&id| id >= 1) {
            let r = (tid - 1) as u32;
            let exited = sess.exited_ranks();
            if !exited.contains(r) {
                return RankSet::singleton(r);
            }
            return RankSet::empty();
        }
    }
    focused_or_all_stopped(sess)
}

fn parse_disasm_line(line: &str) -> Value {
    let trimmed = line
        .trim()
        .trim_start_matches("=>")
        .trim_start_matches('*')
        .trim();
    if let Some((addr_and_sym, insn)) = trimmed.split_once(':') {
        let mut parts = addr_and_sym.split_whitespace();
        let addr = parts.next().unwrap_or("0x0");
        if addr.starts_with("0x") || addr.starts_with("0X") {
            let sym = parts.collect::<Vec<_>>().join(" ");
            let mut obj = json!({
                "address": addr,
                "instruction": insn.trim(),
            });
            if !sym.is_empty() {
                obj["symbol"] = json!(sym);
            }
            return obj;
        }
    }
    json!({
        "address": "0x0",
        "instruction": trimmed,
    })
}

fn finite_opt(x: f64) -> Option<f64> {
    x.is_finite().then_some(x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::sync::mpsc;

    #[test]
    fn builds_launch_argv_from_command_and_convenience_fields() {
        let direct = LaunchArgs {
            command: vec!["mpirun".into(), "-np".into(), "4".into(), "./app".into()],
            ..Default::default()
        };
        assert_eq!(
            build_launch_argv(&direct).unwrap(),
            vec!["mpirun", "-np", "4", "./app"]
        );

        let conv = LaunchArgs {
            launcher: Some("srun".into()),
            launcher_args: vec!["--overlap".into()],
            ranks: Some(8),
            program: Some("./solver".into()),
            args: vec!["--iters".into(), "10".into()],
            ..Default::default()
        };
        assert_eq!(
            build_launch_argv(&conv).unwrap(),
            vec!["srun", "--overlap", "-n", "8", "./solver", "--iters", "10"]
        );

        assert!(build_launch_argv(&LaunchArgs::default()).is_err());
    }

    #[test]
    fn parses_disassembly_lines_with_markers_and_symbols() {
        let l1 = parse_disasm_line("=> 0x00005555555551a9 <main+25>:\tmov    %eax,%edi");
        assert_eq!(l1["address"], "0x00005555555551a9");
        assert_eq!(l1["symbol"], "<main+25>");
        assert_eq!(l1["instruction"], "mov    %eax,%edi");

        let l2 = parse_disasm_line("0x401000: nop");
        assert_eq!(l2["address"], "0x401000");
        assert_eq!(l2["instruction"], "nop");
        assert!(l2.get("symbol").is_none());
    }

    #[tokio::test]
    async fn initialize_and_buffered_breakpoints_work_without_session() {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let writer = DapWriter::new(tx);
        let mut session = DapSession::new(PathBuf::from("mpidbg-daemon"));

        let exit = session
            .handle_request(
                DapRequest {
                    seq: 1,
                    msg_type: "request".into(),
                    command: "initialize".into(),
                    arguments: json!({}),
                },
                &writer,
            )
            .await;
        assert!(!exit);

        let resp = rx.recv().await.unwrap();
        assert_eq!(resp["type"], "response");
        assert_eq!(resp["command"], "initialize");
        assert_eq!(resp["success"], true);
        assert_eq!(resp["body"]["supportsConfigurationDoneRequest"], true);
        assert_eq!(resp["body"]["supportsDisassembleRequest"], true);
        let evt = rx.recv().await.unwrap();
        assert_eq!(evt["type"], "event");
        assert_eq!(evt["event"], "initialized");

        session
            .handle_request(
                DapRequest {
                    seq: 2,
                    msg_type: "request".into(),
                    command: "setBreakpoints".into(),
                    arguments: json!({
                        "source": { "path": "/tmp/foo.c" },
                        "breakpoints": [{ "line": 42, "condition": "rank == 0" }]
                    }),
                },
                &writer,
            )
            .await;
        let bp_resp = rx.recv().await.unwrap();
        assert_eq!(bp_resp["body"]["breakpoints"][0]["verified"], false);
        assert_eq!(bp_resp["body"]["breakpoints"][0]["line"], 42);
        assert_eq!(session.pending_source_bps["/tmp/foo.c"].len(), 1);
    }

    #[tokio::test]
    async fn custom_panels_return_inactive_payloads_when_detached() {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let writer = DapWriter::new(tx);
        let mut session = DapSession::new(PathBuf::from("mpidbg-daemon"));

        for (seq, cmd) in [
            (1, "mpidbg/stackTree"),
            (2, "mpidbg/sparklines"),
            (3, "mpidbg/messageQueues"),
        ] {
            session
                .handle_request(
                    DapRequest {
                        seq,
                        msg_type: "request".into(),
                        command: cmd.into(),
                        arguments: json!({}),
                    },
                    &writer,
                )
                .await;
            let resp = rx.recv().await.unwrap();
            assert_eq!(resp["success"], true);
            assert_eq!(resp["body"]["active"], false);
        }
    }

    #[test]
    fn normalizes_bare_rank_and_range_focus_expressions() {
        assert_eq!(normalize_focus_expr("0"), "[0]");
        assert_eq!(normalize_focus_expr("  3  "), "[3]");
        assert_eq!(normalize_focus_expr("0-3"), "[0-3]");
        assert_eq!(normalize_focus_expr("0, 2, 5-7"), "[0, 2, 5-7]");
        assert_eq!(normalize_focus_expr("0..7:2"), "[0..7:2]");
        assert_eq!(normalize_focus_expr("[0-3]"), "[0-3]");
        assert_eq!(normalize_focus_expr("$all"), "$all");
        assert_eq!(normalize_focus_expr("$all - [0]"), "$all - [0]");
        assert_eq!(normalize_focus_expr("comm('row')[0]"), "comm('row')[0]");
        assert_eq!(normalize_focus_expr("cart[0,*]"), "cart[0,*]");
    }
}
