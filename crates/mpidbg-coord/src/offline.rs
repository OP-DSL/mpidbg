//! Unattended (`--offline`) debugging and session `Logbook` (`WI-013`).
//!
//! `mpidbg --offline -o report.html [-x script.dbg] run -- srun ...` launches the job, runs the
//! optional script (e.g. planting tracepoints), then drives the job with `continue` until every
//! rank exits, a fatal signal is triaged, a hang is detected (`--hang-timeout`), or `--max-time`
//! expires. Everything is recorded into a `Logbook`, written as JSON plus a self-contained HTML
//! page (inline CSS/SVG, no external references), so `sbatch` jobs need no TTY at all.

use crate::command_engine::{
    render_numbered_stack_tree, render_numbered_stack_tree_with_unwinding, CommandEngine,
    CommandOutcome,
};
use crate::session::{SessionController, SessionEvent};
use anyhow::{Context, Result};
use mpidbg_core::{format_rank_ranges, ParallelStackTree};
use mpidbg_protocol::RankSet;
use serde::{Deserialize, Serialize};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Options for an unattended run.
#[derive(Debug, Clone)]
pub struct OfflineOptions {
    /// Report base path: `<base>.html` + `<base>.json` (an `.html`/`.json` suffix is stripped).
    pub output: PathBuf,
    /// Declare a suspected deadlock when nothing stops or exits for this long while running.
    pub hang_timeout: Duration,
    /// Overall cap for the automatic `continue` phase.
    pub max_time: Duration,
    /// Periodic Parallel Stack Tree snapshots while ranks run (`None` = off).
    pub sample_interval: Option<Duration>,
    /// Safety cap on automatic `continue` rounds (breakpoints inside loops).
    pub max_continues: usize,
    /// Stop at the first raise of error handlers (PETSc `PetscError`, LAMMPS `Error::one`/`all`, and the functions in
    /// `raise_specs`) to keep the failing frame on the stack (`WI-073`).
    pub raise_break: bool,
    /// Error-raise functions armed in addition to the built-in ones, whatever the program or job size.
    pub raise_specs: Vec<crate::raise::RaiseSpec>,
    /// The launcher command line: its executables are searched for the built-in raise functions.
    pub launch: Vec<String>,
    /// Top-N caps for the offline exit memory leak report (`WI-078`).
    pub leak_report: crate::memory::LeakReportOptions,
    /// Optional explicit CSV output path for the offline exit memory leak report (`WI-078`).
    pub leak_report_csv: Option<PathBuf>,
}

impl Default for OfflineOptions {
    fn default() -> Self {
        Self {
            output: PathBuf::from("mpidbg-report"),
            hang_timeout: Duration::from_secs(30),
            max_time: Duration::from_secs(600),
            sample_interval: None,
            max_continues: 1000,
            raise_break: true,
            raise_specs: Vec::new(),
            launch: Vec::new(),
            leak_report: crate::memory::LeakReportOptions::default(),
            leak_report_csv: None,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct LogEntry {
    /// Seconds since session start.
    pub t: f64,
    /// `command` | `output` | `error` | `event` | `stdout` | `stderr`.
    pub kind: String,
    pub text: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct TraceRecordOut {
    pub t: f64,
    pub ranks: String,
    pub values: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct TraceSeries {
    pub id: u32,
    pub location: String,
    pub exprs: Vec<String>,
    pub records: Vec<TraceRecordOut>,
}

#[derive(Debug, Clone, Serialize)]
pub struct StackSnapshot {
    pub t: f64,
    pub reason: String,
    pub tree: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct RootCause {
    /// `fault` | `deadlock`.
    pub kind: String,
    pub summary: String,
    pub ranks: String,
    pub signal: Option<String>,
    pub location: Option<String>,
    pub details: Vec<String>,
    pub stack_tree: String,
    /// Structured divergence analysis captured directly alongside `details` (`WI-100`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub divergence: Option<crate::command_engine::WhyDivergedReport>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Logbook {
    pub format_version: u32,
    pub mpidbg_version: String,
    pub started_unix: u64,
    pub duration_s: f64,
    pub mode: String,
    pub launch: Vec<String>,
    pub world_size: u32,
    pub nodes: usize,
    /// `completed` | `fault` | `suspected_deadlock` | `timeout` | `startup_timeout` | `error` | `interactive`.
    pub outcome: String,
    pub outcome_detail: String,
    pub root_cause: Option<RootCause>,
    pub tracepoints: Vec<TraceSeries>,
    pub stack_snapshots: Vec<StackSnapshot>,
    pub entries: Vec<LogEntry>,
    /// Offline memory leak report written at exit when launched with `--heap` (`WI-078`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leak_report: Option<String>,
    /// Path to the exported CSV leak report, if written (`WI-078`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leak_report_csv: Option<String>,
    /// Batch-scheduler job metadata (PBS or Slurm), when available (`WI-030`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scheduler_job: Option<crate::scheduler::SchedulerJobInfo>,
    /// One-time user-visible daemon notices (e.g. non-`x86_64` GDB fallback, `WI-098`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notices: Vec<String>,
}

/// Incrementally built logbook shared with the event collector task.
#[derive(Clone)]
pub struct LogbookRecorder {
    start: Instant,
    inner: Arc<Mutex<Logbook>>,
}

impl LogbookRecorder {
    pub fn new(mode: &str, launch: Vec<String>) -> Self {
        let started_unix = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        Self {
            start: Instant::now(),
            inner: Arc::new(Mutex::new(Logbook {
                format_version: 1,
                mpidbg_version: env!("CARGO_PKG_VERSION").to_string(),
                started_unix,
                duration_s: 0.0,
                mode: mode.to_string(),
                launch,
                world_size: 0,
                nodes: 0,
                outcome: "interactive".into(),
                outcome_detail: String::new(),
                root_cause: None,
                tracepoints: Vec::new(),
                stack_snapshots: Vec::new(),
                entries: Vec::new(),
                leak_report: None,
                leak_report_csv: None,
                scheduler_job: crate::scheduler::SchedulerJobInfo::from_env(),
                notices: Vec::new(),
            })),
        }
    }

    pub fn set_leak_report(&self, report: String, csv_path: Option<String>) {
        let mut lb = self.inner.lock().unwrap();
        lb.leak_report = Some(report);
        lb.leak_report_csv = csv_path;
    }

    pub fn add_notice(&self, msg: impl Into<String>) {
        let msg = msg.into();
        let mut lb = self.inner.lock().unwrap();
        if !lb.notices.iter().any(|n| n == &msg) {
            lb.notices.push(msg);
        }
    }

    fn t(&self) -> f64 {
        self.start.elapsed().as_secs_f64()
    }

    pub fn log(&self, kind: &str, text: impl Into<String>) {
        let t = self.t();
        self.inner.lock().unwrap().entries.push(LogEntry {
            t,
            kind: kind.into(),
            text: text.into(),
        });
    }

    pub fn snapshot(&self, reason: &str, tree: &ParallelStackTree) {
        let t = self.t();
        self.inner
            .lock()
            .unwrap()
            .stack_snapshots
            .push(StackSnapshot {
                t,
                reason: reason.into(),
                tree: render_numbered_stack_tree(tree),
            });
    }

    fn trace(&self, sess: &SessionController, bkpt_id: u32, ranks: &RankSet, values: &str) {
        let t = self.t();
        let mut lb = self.inner.lock().unwrap();
        if !lb.tracepoints.iter().any(|s| s.id == bkpt_id) {
            let (location, exprs) = sess
                .breakpoints()
                .into_iter()
                .find(|b| b.id == bkpt_id)
                .map(|b| {
                    let exprs = match b.kind {
                        mpidbg_protocol::BreakKind::Trace { exprs } => exprs,
                        _ => Vec::new(),
                    };
                    (b.location, exprs)
                })
                .unwrap_or_default();
            lb.tracepoints.push(TraceSeries {
                id: bkpt_id,
                location,
                exprs,
                records: Vec::new(),
            });
        }
        if let Some(s) = lb.tracepoints.iter_mut().find(|s| s.id == bkpt_id) {
            s.records.push(TraceRecordOut {
                t,
                ranks: format_rank_ranges(ranks),
                values: values.to_string(),
            });
        }
    }

    /// Collects session events (tracepoints, faults, exits, target output) until the session ends.
    pub fn spawn_event_collector(&self, sess: Arc<SessionController>) {
        let rec = self.clone();
        let mut rx = sess.subscribe_events();
        tokio::spawn(async move {
            let mut stdout_lines = 0usize;
            loop {
                match rx.recv().await {
                    Ok(SessionEvent::TraceHit {
                        ranks,
                        bkpt_id,
                        values,
                    }) => rec.trace(&sess, bkpt_id, &ranks, &values),
                    Ok(SessionEvent::FaultAutoFocused {
                        faulting,
                        signal_name,
                    }) => rec.log(
                        "event",
                        format!(
                            "{signal_name} on ranks {}; survivors paused, focus $faulting",
                            format_rank_ranges(&faulting)
                        ),
                    ),
                    Ok(SessionEvent::RanksExited { ranks, .. }) => rec.log(
                        "event",
                        format!("ranks {} exited", format_rank_ranges(&ranks)),
                    ),
                    Ok(SessionEvent::BarrierComplete { bkpt_id, ranks }) => rec.log(
                        "event",
                        format!(
                            "barrierpoint #{bkpt_id} complete: {}",
                            format_rank_ranges(&ranks)
                        ),
                    ),
                    Ok(SessionEvent::NodeDisconnected { ranks, reason }) => rec.log(
                        "event",
                        format!(
                            "node for ranks {} disconnected: {reason}",
                            format_rank_ranges(&ranks)
                        ),
                    ),
                    Ok(SessionEvent::Notice { message, .. }) => {
                        rec.add_notice(&message);
                        rec.log("note", &message);
                    }
                    Ok(SessionEvent::TargetOutput {
                        is_stderr, line, ..
                    }) => {
                        // Bound the transcript: keep the first 2000 target output lines.
                        if stdout_lines < 2000 {
                            stdout_lines += 1;
                            rec.log(if is_stderr { "stderr" } else { "stdout" }, line);
                        }
                    }
                    Ok(SessionEvent::RanksStopped { .. }) => {}
                    Err(tokio::sync::broadcast::error::RecvError::Lagged(n)) => rec.log(
                        "event",
                        format!("logbook lagged: {n} event batch(es) dropped"),
                    ),
                    Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                }
            }
        });
    }

    pub fn set_job_info(&self, sess: &SessionController) {
        let ws = sess.with_psets(|ps| ps.world_size());
        let nodes = sess.coordinator().registered_nodes().len();
        let sched = sess.scheduler_job();
        let notices = sess.notices();
        let mut lb = self.inner.lock().unwrap();
        lb.world_size = ws;
        lb.nodes = nodes;
        if sched.is_some() {
            lb.scheduler_job = sched;
        }
        for n in notices {
            if !lb.notices.iter().any(|e| e == &n) {
                lb.notices.push(n);
            }
        }
    }

    pub fn set_outcome(&self, outcome: &str, detail: impl Into<String>, root: Option<RootCause>) {
        let mut lb = self.inner.lock().unwrap();
        lb.outcome = outcome.into();
        lb.outcome_detail = detail.into();
        if root.is_some() {
            lb.root_cause = root;
        }
    }

    pub fn finish(&self) -> Logbook {
        let mut lb = self.inner.lock().unwrap().clone();
        lb.duration_s = self.t();
        lb
    }
}

/// Runs one command through the engine, recording command/output/error in the logbook.
pub async fn exec_logged(
    engine: &mut CommandEngine,
    rec: &LogbookRecorder,
    line: &str,
) -> Result<CommandOutcome> {
    rec.log("command", line);
    let res = engine.execute_line(line).await;
    match &res {
        Ok(CommandOutcome::Output(text)) | Ok(CommandOutcome::Quit(text)) if !text.is_empty() => {
            rec.log("output", text.clone())
        }
        Err(e) => rec.log("error", format!("{e:#}")),
        _ => {}
    }
    res
}

fn is_mpi_func(f: &str) -> bool {
    let u = f.trim_start_matches('_').to_ascii_uppercase();
    u.starts_with("MPI_") || u.starts_with("PMPI_")
}

/// Analyses an (interrupted) Parallel Stack Tree for a hang: for every root-to-leaf path, the
/// outermost MPI entry point and its calling `file:line`, plus ranks that never entered MPI.
pub fn analyze_hang(tree: &ParallelStackTree, live: &RankSet) -> RootCause {
    let nodes = tree.nodes();
    let file_labels = tree.disambiguated_file_labels();
    let label_for = |f: &str| -> String {
        file_labels
            .get(f)
            .cloned()
            .unwrap_or_else(|| f.rsplit('/').next().unwrap_or(f).to_string())
    };
    let mut blocked: Vec<(String, RankSet)> = Vec::new();
    let mut in_mpi = RankSet::empty();
    let mut stack: Vec<(usize, Option<usize>)> = tree.roots().iter().map(|&r| (r, None)).collect();
    while let Some((id, parent)) = stack.pop() {
        let Some(n) = nodes.get(id) else { continue };
        if is_mpi_func(&n.key.func) {
            let site = parent
                .and_then(|p| nodes.get(p))
                .map(|p| {
                    let line = n.key.caller_line.or_else(|| p.primary_line());
                    match (&p.key.file, line) {
                        (Some(f), Some(l)) => format!("{} ({}:{l})", p.key.func, label_for(f)),
                        _ => p.key.func.clone(),
                    }
                })
                .unwrap_or_else(|| "?".into());
            blocked.push((
                format!("{} called from {site}", n.key.func),
                n.ranks.clone(),
            ));
            in_mpi.union_assign(&n.ranks);
            continue; // outermost MPI call on this path
        }
        for &c in &n.children {
            stack.push((c, Some(id)));
        }
    }
    blocked.sort_by_key(|(_, rs)| rs.iter().next().unwrap_or(u32::MAX));
    let outside = live - &in_mpi;
    let mut details: Vec<String> = blocked
        .iter()
        .map(|(d, rs)| format!("{}: blocked in {d}", format_rank_ranges(rs)))
        .collect();
    if tree.has_live_cpp_unwinding() {
        let dtors = tree.find_unwinding_destructors(&RankSet::empty());
        if dtors.is_empty() {
            details.push(
                "C++ EXCEPTION UNWINDING: live stack contains _Unwind_*/__gxx_personality_v0/__cxa_throw frames (marked [unwinding] in stack tree)".into(),
            );
        } else {
            for d in &dtors {
                let coll = d.collective.as_deref().unwrap_or("active frame");
                details.push(format!(
                    "C++ EXCEPTION UNWINDING: {} entered destructor {} -> {} during stack unwinding",
                    format_rank_ranges(&d.ranks),
                    short_paths(&d.destructor),
                    coll
                ));
            }
        }
    }
    let mut outside_desc = Vec::new();
    if !outside.is_empty() {
        // Deepest node per path for ranks that are not inside MPI (where they actually spin).
        for n in nodes.iter().filter(|n| !n.stopped_here.is_empty()) {
            let rs = &n.stopped_here & &outside;
            if !rs.is_empty() {
                let loc = match (&n.key.file, n.primary_line()) {
                    (Some(f), Some(l)) => format!("{} ({}:{l})", n.key.func, label_for(f)),
                    _ => n.key.func.clone(),
                };
                outside_desc.push(format!(
                    "{}: not in MPI, running in {loc}",
                    format_rank_ranges(&rs)
                ));
            }
        }
        details.extend(outside_desc.iter().cloned());
    }
    let summary = if blocked.is_empty() {
        format!(
            "No progress for the hang timeout, but no rank is inside MPI; ranks {} are busy outside MPI",
            format_rank_ranges(live)
        )
    } else if outside.is_empty() {
        let calls: Vec<String> = blocked
            .iter()
            .map(|(d, rs)| format!("{} {d}", format_rank_ranges(rs)))
            .collect();
        format!(
            "Suspected deadlock: all {} live ranks are blocked in MPI ({})",
            live.len(),
            calls.join("; ")
        )
    } else {
        format!(
            "Suspected deadlock: ranks {} wait in MPI while {} never reached the matching call",
            format_rank_ranges(&in_mpi),
            format_rank_ranges(&outside)
        )
    };
    RootCause {
        kind: "deadlock".into(),
        summary,
        ranks: format_rank_ranges(live),
        signal: None,
        location: blocked.first().map(|(d, _)| d.clone()),
        details,
        stack_tree: render_numbered_stack_tree(tree),
        divergence: None,
    }
}

/// What `--agent` reports for an interrupted hang: [`analyze_hang`], the call-stack and variable
/// divergence (`WI-032`, with divergent globals `WI-074`) and the message queues / wait-for graph
/// (`WI-011`). Shared by the offline loop and a session `continue` that hits its hang timeout
/// (`WI-059`). Also returns the `(command, output)` pairs it ran, for the logbook.
pub async fn hang_root_cause(
    sess: &SessionController,
    live: &RankSet,
    tree: &ParallelStackTree,
) -> (RootCause, Vec<(String, String)>) {
    let mut ran = Vec::new();
    let mut rc = analyze_hang(tree, live);
    if live.len() >= 2 {
        if let Ok(div_rep) =
            crate::command_engine::analyze_why_diverged_structured(sess, live, Some(tree)).await
        {
            ran.push(("why-diverged".to_string(), div_rep.text.clone()));
            rc.details.extend(div_rep.text.lines().map(String::from));
            rc.divergence = Some(div_rep);
        }
    }
    // Message queues + wait-for graph: name the cycle when there is one.
    let (snaps, report, _) = sess.deadlock_analysis().await;
    if !snaps.is_empty() {
        ran.push((
            "mqs".to_string(),
            crate::queues::format_queues(&snaps, live),
        ));
        let considered = RankSet::from_iter(snaps.keys().copied());
        let text = crate::queues::format_deadlock(&report, &considered);
        ran.push(("deadlock".to_string(), text.clone()));
        if let Some(sum) = crate::queues::deadlock_summary(&report) {
            let mut details: Vec<String> = text.lines().map(String::from).collect();
            details.append(&mut rc.details);
            rc.details = details;
            rc.summary = format!("MPI deadlock: {sum}; {}", rc.summary);
            rc.ranks = mpidbg_core::format_rank_ranges(&report.deadlocked);
        } else if !report.incomplete_collectives.is_empty()
            || !report.collective_param_mismatches.is_empty()
            || !report.collective_site_mismatches.is_empty()
        {
            let mut details: Vec<String> = text.lines().map(String::from).collect();
            details.append(&mut rc.details);
            rc.details = details;
            if let Some(sm) = report.collective_site_mismatches.first() {
                // The digest keeps a line to 240 characters: the generic hang sentence goes if it would not fit.
                let lead = format!("collective call-site mismatch: {}", sm.short);
                rc.summary = if lead.chars().count() + rc.summary.chars().count() + 2 <= 225 {
                    format!("{lead}; {}", rc.summary)
                } else {
                    lead
                };
            }
        }
    }
    (rc, ran)
}

/// The hang summary a session `continue` prints when nothing stopped or exited within the hang
/// timeout (`WI-059`): the same outcome, details and (MPI-internals-free) stack tree as the digest.
pub fn format_hang_report(rc: &RootCause, waited: Duration, interrupted: &RankSet) -> String {
    let mut out = vec![
        format!(
            "No stop or exit within the hang timeout ({}s): interrupted ranks {}.",
            waited.as_secs(),
            format_rank_ranges(interrupted)
        ),
        format!("Outcome: suspected_deadlock: {}", rc.summary),
    ];
    out.extend(rc.details.iter().cloned());
    out.push("Stack tree (MPI internals omitted):".into());
    out.push(
        compact_tree_for_digest(&rc.stack_tree)
            .trim_end()
            .to_string(),
    );
    out.push(
        "The ranks are stopped where they hung: inspect them (`why-diverged`, `[r] frame user`, `[r] locals`), or `continue` to wait again."
            .into(),
    );
    out.join("\n")
}

/// The first error a library raised (or C++ exception thrown) before the job failed or hung (`WI-073`, `WI-063`):
/// what the ranks that stopped at the raise function show, taken while the failing/throwing frame was still on the stack.
#[derive(Debug, Clone)]
pub struct RaiseCapture {
    pub rank_set: RankSet,
    pub ranks: String,
    pub is_cpp_throw: bool,
    /// `DMPlexGetCellType (plex.c:123)`: the frame that called the raise function / threw the exception.
    pub location: Option<String>,
    pub lines: Vec<String>,
}

/// `(/long/dir/file.c:12)` -> `(file.c:12)`: the digest is read by an agent, not by a linker.
fn short_paths(line: &str) -> String {
    let mut out = String::new();
    let mut rest = line;
    while let Some(p) = rest.find('(') {
        out.push_str(&rest[..=p]);
        rest = &rest[p + 1..];
        if rest.starts_with('/') {
            let end = rest.find(')').unwrap_or(rest.len());
            let inner = &rest[..end];
            out.push_str(inner.rsplit('/').next().unwrap_or(inner));
            rest = &rest[end..];
        }
    }
    out.push_str(rest);
    out
}

/// A `[ranks]: name = value` line of a `locals` listing.
fn is_plain_local_line(line: &str) -> bool {
    line.strip_prefix('[')
        .and_then(|r| r.split_once("]: "))
        .is_some_and(|(_, rest)| {
            rest.split_once(" = ").is_some_and(|(n, _)| {
                !n.is_empty()
                    && n.chars()
                        .all(|c| c.is_alphanumeric() || c == '_' || c == '@')
            })
        })
}

/// Captures the ranks stopped at an error-raise function: the calling frame with its locals and the stack (the
/// message itself is in the target's stderr, which the digest carries).
async fn capture_raise(
    engine: &mut CommandEngine,
    rec: &LogbookRecorder,
    sess: &Arc<SessionController>,
    ranks: &RankSet,
) -> RaiseCapture {
    use crate::raise::{is_entry_copy, scrub_unreadable};
    let scope = format_rank_ranges(ranks).replace(' ', "");
    let rs = format_rank_ranges(ranks);
    // the stop is in the raise function itself
    let first = ranks.iter().next();
    let handler = first
        .and_then(|r| sess.latest_frames().get(&r).map(|f| f.func.clone()))
        .unwrap_or_default();
    // its caller is the innermost user frame (the raise functions are plumbing)
    let _ = exec_logged(engine, rec, &format!("{scope} frame user")).await;
    let location = first
        .and_then(|r| sess.latest_frames().get(&r).cloned())
        .map(|f| match (&f.file, f.line) {
            (Some(file), Some(line)) => short_paths(&format!("{} ({file}:{line})", f.func)),
            _ => f.func.clone(),
        });
    let mut locals: Vec<String> = Vec::new();
    if let Ok(CommandOutcome::Output(txt)) =
        exec_logged(engine, rec, &format!("{scope} locals")).await
    {
        locals = txt
            .lines()
            .filter(|l| !is_entry_copy(l) && !l.contains("<optimized out>"))
            .filter_map(scrub_unreadable)
            .take(12)
            .collect();
    }
    let tree = sess.fetch_parallel_stack_tree(ranks, 32).await;
    rec.snapshot("raise", &tree);
    let is_cpp_throw = crate::raise::is_cpp_throw_handler(&handler);
    let stack = compact_tree_for_digest(&render_numbered_stack_tree(&tree));
    let mut lines = vec![if is_cpp_throw {
        format!(
            "=== C++ exception thrown on rank(s) {rs} at {}, via {handler} ===",
            location.as_deref().unwrap_or("an unknown frame")
        )
    } else {
        format!(
            "=== First error raised on rank(s) {rs} in {}, via {} ===",
            location.as_deref().unwrap_or("an unknown frame"),
            if handler.is_empty() {
                "an error handler"
            } else {
                &handler
            }
        )
    }];
    lines.push(if is_cpp_throw {
        "  stack at the throw:".to_string()
    } else {
        "  stack at the raise:".to_string()
    });
    lines.extend(
        stack
            .lines()
            .filter(|l| !l.contains("] ?? "))
            .take(10)
            .map(|l| format!("  {}", short_paths(l))),
    );
    lines.push(format!(
        "  locals of {}:",
        location.as_deref().unwrap_or("the calling frame")
    ));
    lines.extend(locals);
    RaiseCapture {
        rank_set: ranks.clone(),
        ranks: rs,
        is_cpp_throw,
        location,
        lines,
    }
}

/// Puts the first raise (or C++ exception throw, `WI-063`) at the head of a failure or hang report: its lines first,
/// its frame as the primary location. What the failure report adds after the unwinding (the locals of the frame the
/// job finally failed in, usually `main`, and the call-stack divergence between ranks at that point) only restates
/// the raise, so the report keeps what comes before the divergence block.
fn apply_raise(rc: &mut RootCause, cap: &RaiseCapture, tree: Option<&ParallelStackTree>) {
    let failure = rc.summary.clone();
    let mut details = Vec::new();
    let mut dtor_summary: Option<String> = None;
    if cap.is_cpp_throw {
        if let Some(t) = tree {
            rc.stack_tree = render_numbered_stack_tree_with_unwinding(t, &cap.rank_set);
            let dtors = t.find_unwinding_destructors(&cap.rank_set);
            if let Some(first_dtor) = dtors.first() {
                let dtor = short_paths(&first_dtor.destructor);
                let coll = first_dtor.collective.as_deref().unwrap_or("blocked call");
                let throw_loc = cap.location.as_deref().unwrap_or("unknown throw site");
                details.push(format!(
                    "C++ EXCEPTION UNWINDING: rank(s) {} threw at {throw_loc} and entered destructor {dtor} -> {coll} during stack unwinding",
                    cap.ranks
                ));
                dtor_summary = Some(format!("{dtor} -> {coll}"));
            }
        }
    }
    if cap.is_cpp_throw && dtor_summary.is_none() {
        // Exceptions are ordinary control flow in many C++ codes: the first one thrown is very often caught and
        // handled, and nothing here shows it led to the failure (no destructor on its unwinding path is blocked in
        // MPI). Show it as context, but keep the failure's own location, summary and analysis (divergence,
        // provenance, locals) instead of replacing them with the throw.
        let mut d = cap.lines.clone();
        d.push(
            "(the first C++ exception thrown; it may have been caught, and be unrelated to the failure below)"
                .to_string(),
        );
        d.push(format!("=== The job then failed: {failure} ==="));
        d.append(&mut rc.details);
        rc.details = d;
        return;
    }
    details.extend(cap.lines.iter().cloned());
    details.push(format!("=== The job then failed: {failure} ==="));
    // the value provenance of the final frame (`main`) is dropped with its locals: it is about the unwinding
    let mut in_provenance = false;
    details.extend(
        rc.details
            .drain(..)
            .take_while(|l| {
                !l.starts_with("=== Call-Stack Divergence") && !l.starts_with("=== No Call-Stack")
            })
            .filter(|l| {
                if l.starts_with("=== Value provenance") {
                    in_provenance = true;
                    return false;
                }
                if in_provenance && l.starts_with(' ') {
                    return false;
                }
                in_provenance = false;
                !is_plain_local_line(l)
            }),
    );
    rc.details = details;
    if let Some(loc) = &cap.location {
        rc.location = Some(loc.clone());
        rc.summary = if let Some(ds) = dtor_summary {
            format!(
                "C++ exception thrown in {loc} on rank(s) {} unwound through {ds}; then {failure}",
                cap.ranks
            )
        } else if cap.is_cpp_throw {
            format!(
                "C++ exception thrown in {loc} on rank(s) {}; then {failure}",
                cap.ranks
            )
        } else {
            format!(
                "first error raised in {loc} on rank(s) {}; then {failure}",
                cap.ranks
            )
        };
    }
}

async fn fault_root_cause(
    engine: &mut CommandEngine,
    rec: &LogbookRecorder,
    sess: &Arc<SessionController>,
) -> RootCause {
    let faulting = sess.with_psets(|ps| ps.faulting().clone());
    // A memory-threshold stop pauses every rank of the node and marks them all faulting. Attaching a gdb to each
    // (70-170 MiB apiece) exactly when the node is short of memory would make things worse, so above
    // `MPIDBG_REP_THRESHOLD` ranks the per-rank commands below run on an evenly spread subset (`$faulting` as
    // given for a real fault, which is a handful of ranks).
    let mut fscope = "[$faulting]".to_string();
    let mut fscope_note: Option<String> = None;
    {
        let rep = crate::command_engine::rep_threshold();
        let mem_stop = sess
            .fault_reasons()
            .values()
            .any(|r| r.starts_with("MEM_THRESHOLD"));
        if mem_stop && rep > 0 && faulting.len() as usize > rep {
            let picked = crate::command_engine::pick_up_to(&faulting, rep);
            fscope = format!(
                "[{}]",
                picked
                    .iter()
                    .map(|r| r.to_string())
                    .collect::<Vec<_>>()
                    .join(",")
            );
            fscope_note = Some(format!(
                "(locals and provenance taken on {} of the {} paused ranks {}; set MPIDBG_REP_THRESHOLD=0 for all)",
                picked.len(),
                faulting.len(),
                format_rank_ranges(&picked)
            ));
        }
    }
    // Select innermost user frame on faulting ranks first (`WI-031`) so `SIGABRT` inside
    // `libc`/`MPI_Abort` resolves to the user call site and captures user-frame locals.
    let _ = exec_logged(engine, rec, &format!("{fscope} frame user")).await;
    let frames = sess.latest_frames();
    let first = faulting.iter().next();
    let location = first
        .and_then(|r| frames.get(&r))
        .map(|f| match (&f.file, f.line) {
            (Some(file), Some(line)) => format!("{} ({file}:{line})", f.func),
            _ => format!("{} (0x{:x})", f.func, f.addr),
        });
    let signal = rec
        .inner
        .lock()
        .unwrap()
        .entries
        .iter()
        .rev()
        .find(|e| e.kind == "event" && e.text.contains("survivors paused"))
        .and_then(|e| e.text.split_whitespace().next().map(String::from))
        .or_else(|| {
            let reasons = sess.fault_reasons();
            faulting.iter().find_map(|r| {
                reasons
                    .get(&r)
                    .and_then(|s| s.split([':', ' ']).next().map(String::from))
            })
        });
    let all = sess
        .with_psets(|ps| ps.all().clone())
        .difference(&sess.exited_ranks());
    let tree = sess.fetch_parallel_stack_tree(&all, 32).await;
    rec.snapshot("fault", &tree);
    let mut details = Vec::new();
    details.extend(fscope_note);
    let heap_errs = sess.heap_errors();
    let suppressions = sess.heap_suppressions();
    if !heap_errs.is_empty() {
        details.extend(crate::memory::format_heap_error_details_filtered(
            &heap_errs,
            &suppressions,
        ));
    }
    let suppressed_rt = sess.suppressed_heap_errors();
    if !suppressed_rt.is_empty() {
        details.push(format!(
            "Suppressed {} runtime heap-check stop(s) matching --heap-suppress",
            suppressed_rt.len()
        ));
    }
    let is_mem_threshold = signal.as_deref() == Some("MEM_THRESHOLD");
    if is_mem_threshold {
        let reasons = sess.fault_reasons();
        if let Some(reason) = faulting.iter().find_map(|r| reasons.get(&r)) {
            details.push(format!("MEMORY THRESHOLD CROSSED: {reason}"));
        }
    }
    if sess.launch_options().heap
        || sess.launch_options().mem_threshold.is_some()
        || is_mem_threshold
    {
        let world = sess.with_psets(|ps| ps.world_size());
        let samples = sess.heap_samples(&all).await;
        let custom_allocs = sess.heap_custom_allocs();
        if let Some(h) =
            crate::memory::analyze_heap_with_custom_allocs(samples, world, &custom_allocs)
        {
            let hr = crate::memory::format_heap_report(&h);
            rec.log("command", "heap");
            rec.log("output", hr.clone());
            details.extend(hr.lines().map(String::from));
            if h.samples.iter().any(|(_, s)| !s.top_sites.is_empty()) {
                let sr = crate::memory::format_heap_sites_report(&h);
                rec.log("command", "heap sites");
                rec.log("output", sr.clone());
                details.extend(sr.lines().map(String::from));
            }
        }
    }
    let (snaps, _, _) = sess.deadlock_analysis().await;
    let mut mpi_err_summary: Option<String> = None;
    for (r, q) in &snaps {
        if let Some(err) = &q.mpi_error {
            let line = format!("[{r}]: MPI_ERROR: {err}");
            if mpi_err_summary.is_none() {
                mpi_err_summary = Some(err.clone());
            }
            details.push(line);
        }
    }
    let mut locals_lines: Vec<String> = Vec::new();
    if let Ok(CommandOutcome::Output(txt)) =
        exec_logged(engine, rec, &format!("{fscope} locals")).await
    {
        locals_lines.extend(txt.lines().map(String::from));
    }
    let mut div_lines: Vec<String> = Vec::new();
    let mut divergence = None;
    if all.len() >= 2 {
        if let Ok(div_rep) =
            crate::command_engine::analyze_why_diverged_structured(sess, &all, Some(&tree)).await
        {
            rec.log("command", "why-diverged");
            rec.log("output", div_rep.text.clone());
            div_lines.extend(div_rep.text.lines().map(String::from));
            divergence = Some(div_rep);
        }
    }
    // The calls that feed the faulting statement, with per-rank return values (WI-061). It runs last, because it
    // calls functions in the stopped processes; its lines come first in the digest (the locals can be many).
    if let Ok(CommandOutcome::Output(txt)) =
        exec_logged(engine, rec, &format!("{fscope} provenance")).await
    {
        // "no call feeds the statement" is an answer for a session, not something to add to every digest
        if txt.starts_with("=== Value provenance") {
            details.extend(txt.lines().map(String::from));
        }
    }
    details.extend(locals_lines);
    details.extend(div_lines);
    let sig_desc = match (&mpi_err_summary, &signal) {
        (Some(me), Some(sig)) => format!("{sig} ({me})"),
        (Some(me), None) => me.clone(),
        (None, Some(sig)) => sig.clone(),
        (None, None) => "fatal signal".into(),
    };
    RootCause {
        kind: "fault".into(),
        summary: format!(
            "{sig_desc} on rank(s) {} in {}",
            format_rank_ranges(&faulting),
            location
                .clone()
                .unwrap_or_else(|| "unknown location".into())
        ),
        ranks: format_rank_ranges(&faulting),
        signal,
        location,
        details,
        stack_tree: render_numbered_stack_tree(&tree),
        divergence,
    }
}

/// The digest label of a finding from the ranks' call histories.
fn label_history(h: &str) -> String {
    if let Some(sm) = h.strip_prefix(mpidbg_core::SITE_FINDING) {
        format!("COLLECTIVE CALL-SITE MISMATCH: {sm}")
    } else if let Some(rm) = h.strip_prefix(mpidbg_core::ROUND_FINDING) {
        format!("MESSAGE MATCHED IN THE WRONG ROUND: {rm}")
    } else if h.starts_with("point-to-point") {
        format!("PARAMETER MISMATCH: {h}")
    } else {
        format!("COLLECTIVE PARAMETER MISMATCH: {h}")
    }
}

/// Drives an already-launched session to completion, fault, hang or timeout (after `script`).
pub async fn run_offline(
    engine: &mut CommandEngine,
    rec: &LogbookRecorder,
    script: &[String],
    opts: &OfflineOptions,
) -> Result<()> {
    let sess = engine
        .session()
        .cloned()
        .context("--offline needs a session (`run -- <launcher>` or `attach --job`)")?;
    rec.set_job_info(&sess);
    rec.spawn_event_collector(Arc::clone(&sess));
    let _ = exec_logged(engine, rec, "ranks").await;

    for line in script {
        let l = line.trim();
        if l.is_empty() || l.starts_with('#') {
            continue;
        }
        match exec_logged(engine, rec, l).await {
            Ok(CommandOutcome::Quit(_)) => {
                rec.set_outcome("completed", "script ended with quit", None);
                return Ok(());
            }
            Ok(_) => {}
            Err(_) => {} // recorded; keep going so the report still captures the run
        }
    }

    // Post-mortem core-file sessions (`mpidbg core`): triage directly without resuming or arming
    // breakpoints.
    if sess.is_core_mode() {
        if !sess.with_psets(|ps| ps.faulting().is_empty()) {
            let rc = fault_root_cause(engine, rec, &sess).await;
            rec.set_outcome("fault", rc.summary.clone(), Some(rc));
        } else {
            let live = sess
                .with_psets(|ps| ps.all().clone())
                .difference(&sess.exited_ranks());
            let tree = sess.fetch_parallel_stack_tree(&live, 32).await;
            rec.snapshot("postmortem", &tree);
            let mut rc = analyze_hang(&tree, &live);
            rc.kind = "postmortem".into();
            rc.summary = format!(
                "Post-mortem snapshot of {} rank(s) ({})",
                live.len(),
                format_rank_ranges(&live)
            );
            if live.len() >= 2 {
                if let Ok(div_rep) = crate::command_engine::analyze_why_diverged_structured(
                    &sess,
                    &live,
                    Some(&tree),
                )
                .await
                {
                    rc.details.extend(div_rep.text.lines().map(String::from));
                    rc.divergence = Some(div_rep);
                }
            }
            rec.set_outcome("postmortem", rc.summary.clone(), Some(rc));
        }
        return Ok(());
    }

    // Optional periodic stack snapshots while ranks run.
    let sampler = opts.sample_interval.map(|every| {
        let (s2, r2) = (Arc::clone(&sess), rec.clone());
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(every).await;
                let live = s2
                    .with_psets(|ps| ps.all().clone())
                    .difference(&s2.exited_ranks());
                if live.is_empty() {
                    break;
                }
                let tree = s2.fetch_parallel_stack_tree(&live, 32).await;
                r2.snapshot("periodic", &tree);
            }
        })
    });

    // BUG-015: the start-up (launcher + MPI_Init, 30 s+ on Cray at 64+ ranks) is not part of the
    // hang timer. Run the ranks to the post-MPI_Init freeze first, bounded by --max-time only.
    let deadline = Instant::now() + opts.max_time;
    rec.log(
        "event",
        "start-up: running ranks to the stop after MPI_Init",
    );
    // A start-up that never reaches the post-MPI_Init stop is probed every few seconds for ranks
    // that are already blocked in MPI calls (language bindings the stop does not cover).
    let probe = opts.hang_timeout.min(Duration::from_secs(5));
    match engine.offline_startup_phase(opts.max_time, probe).await {
        Ok(None) => {}
        Ok(Some(text)) => {
            rec.log("output", text.clone());
            let live = sess
                .with_psets(|ps| ps.all().clone())
                .difference(&sess.exited_ranks());
            let tree = sess.fetch_parallel_stack_tree(&live, 32).await;
            rec.snapshot("startup_timeout", &tree);
            let first = text.lines().next().unwrap_or("").to_string();
            let summary = format!("start-up did not finish (not a deadlock): {first}");
            let rc = RootCause {
                kind: "startup_timeout".into(),
                summary: summary.clone(),
                ranks: format_rank_ranges(&live),
                signal: None,
                location: None,
                details: vec![
                    "Ranks did not return from MPI_Init within --max-time; raise --max-time (or MPIDBG_INIT_WAIT) for slow launchers.".into(),
                ],
                stack_tree: String::new(),
                divergence: None,
            };
            rec.set_outcome("startup_timeout", summary, Some(rc));
            if let Some(h) = sampler {
                h.abort();
            }
            return Ok(());
        }
        Err(e) => {
            rec.set_outcome("error", format!("{e:#}"), None);
            if let Some(h) = sampler {
                h.abort();
            }
            return Ok(());
        }
    }
    engine.set_exec_wait_timeout(opts.hang_timeout);
    // Stop at the first raise of an error handler (WI-073): by the time the job fails, the frame that detected the
    // problem is gone (PETSc unwinds to main, LAMMPS calls exit). The stop is captured and the job resumed; the
    // capture is used only if the job then fails.
    let mut raise_cap: Option<RaiseCapture> = None;
    if opts.raise_break {
        let all = sess
            .with_psets(|ps| ps.all().clone())
            .difference(&sess.exited_ranks());
        // The built-in functions are armed for a program that has them (a breakpoint needs a gdb on every rank,
        // which an unattended run otherwise avoids until a rank fails) and for jobs that are not large; a function
        // given with --raise-break is always armed.
        let mut specs: Vec<crate::raise::RaiseSpec> = Vec::new();
        let detected = crate::raise::detect_defaults(&opts.launch);
        if !detected.is_empty() {
            if all.len() <= crate::raise::AUTO_MAX_RANKS {
                specs.extend(detected);
            } else {
                rec.log(
                    "event",
                    format!(
                        "first-raise breakpoints not armed on {} ranks (limit {}); --raise-break FUNC arms one",
                        all.len(),
                        crate::raise::AUTO_MAX_RANKS
                    ),
                );
            }
        }
        specs.extend(opts.raise_specs.iter().cloned());
        if !specs.is_empty() {
            let ids = sess.arm_raise_breakpoints(&all, &specs).await;
            rec.log(
                "event",
                format!(
                    "armed {} first-raise breakpoint(s): {}",
                    ids.len(),
                    specs
                        .iter()
                        .map(|s| s.describe())
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
            );
        }
    }
    let mut rounds = 0usize;
    let result = loop {
        if raise_cap.is_none() {
            let stopped = sess.raise_stopped();
            if !stopped.is_empty() {
                let cap = capture_raise(engine, rec, &sess, &stopped).await;
                rec.log("event", format!("first error raised on {}", cap.ranks));
                raise_cap = Some(cap);
                sess.clear_raise_stops();
                sess.disarm_raise_breakpoints().await;
            }
        }
        let live = sess
            .with_psets(|ps| ps.all().clone())
            .difference(&sess.exited_ranks());
        if live.is_empty() {
            // A rank that left with a non-zero status (`exit(3)` before `MPI_Finalize`, a failed check in user
            // code) is a failure even though no signal was raised (`WI-042`).
            let mut bad: Vec<(u32, String)> = sess
                .exit_statuses()
                .into_iter()
                .filter(|(_, s)| s.as_str() != "status 0" && !s.starts_with("status 0 "))
                .collect();
            bad.sort();
            // What the ranks' call histories say about each other. For a clean exit it is the outcome; after a
            // non-zero exit it is added to the details (a wrong result with no fault: WI-062 finds TB-08 this way).
            let history = sess.collective_history_mismatches().await;
            if bad.is_empty() && !history.is_empty() {
                let summary = if let Some(sm) = history[0].strip_prefix(mpidbg_core::SITE_FINDING) {
                    format!("collective call-site mismatch between ranks: {sm}")
                } else if let Some(rm) = history[0].strip_prefix(mpidbg_core::ROUND_FINDING) {
                    format!("message matched in the wrong round: {rm}")
                } else {
                    format!("call mismatch between ranks: {}", history[0])
                };
                let rc = RootCause {
                    kind: "fault".into(),
                    summary: summary.clone(),
                    ranks: "all".into(),
                    signal: None,
                    location: None,
                    details: history.iter().map(|h| label_history(h)).collect(),
                    stack_tree: String::new(),
                    divergence: None,
                };
                rec.set_outcome("fault", summary, Some(rc));
            } else if bad.is_empty() {
                rec.set_outcome("completed", "all ranks exited", None);
            } else {
                let ranks: RankSet = bad.iter().map(|(r, _)| *r).collect();
                let rs = format_rank_ranges(&ranks);
                let summary = format!(
                    "ranks {rs} exited abnormally ({}) without a fault signal",
                    bad.iter()
                        .map(|(r, s)| format!("[{r}] {s}"))
                        .collect::<Vec<_>>()
                        .join(", ")
                );
                let location = bad
                    .iter()
                    .find_map(|(_, s)| s.split_once(" at ").map(|(_, l)| l.to_string()));
                let rc = RootCause {
                    kind: "fault".into(),
                    summary: summary.clone(),
                    ranks: rs,
                    signal: None,
                    location,
                    details: std::iter::once(summary.clone())
                        .chain(history.iter().map(|h| label_history(h)))
                        .chain(std::iter::once("The process left through exit()/return with a non-zero status, typically before MPI_Finalize; the launcher then tears the job down.".to_string()))
                        .collect(),
                    stack_tree: String::new(),
                    divergence: None,
                };
                let mut rc = rc;
                if let Some(cap) = &raise_cap {
                    apply_raise(&mut rc, cap, None);
                }
                rec.set_outcome("fault", rc.summary.clone(), Some(rc));
            }
            break Ok(());
        }
        if !sess.with_psets(|ps| ps.faulting().is_empty()) {
            let mut rc = fault_root_cause(engine, rec, &sess).await;
            if let Some(cap) = &raise_cap {
                apply_raise(&mut rc, cap, None);
            }
            rec.set_outcome("fault", rc.summary.clone(), Some(rc));
            break Ok(());
        }
        if Instant::now() >= deadline {
            let _ = exec_logged(engine, rec, "interrupt").await;
            let tree = sess.fetch_parallel_stack_tree(&live, 32).await;
            rec.snapshot("timeout", &tree);
            rec.set_outcome(
                "timeout",
                format!("--max-time {}s reached", opts.max_time.as_secs()),
                None,
            );
            break Ok(());
        }
        if rounds >= opts.max_continues {
            rec.set_outcome("timeout", "maximum automatic continue rounds reached", None);
            break Ok(());
        }
        rounds += 1;
        let res = exec_logged(engine, rec, "continue").await;
        let hung = match &res {
            Ok(CommandOutcome::Output(t)) => t.contains("still running after"),
            Err(e) => format!("{e:#}").contains("Timed out waiting"),
            _ => false,
        };
        match res {
            _ if hung => {
                rec.log(
                    "event",
                    format!(
                        "no stop/exit within --hang-timeout {}s; interrupting",
                        opts.hang_timeout.as_secs()
                    ),
                );
                // A fault may have been triaged concurrently; re-check before calling it a hang.
                if !sess.with_psets(|ps| ps.faulting().is_empty()) {
                    continue;
                }
                let _ = exec_logged(engine, rec, "interrupt").await;
                let live = sess
                    .with_psets(|ps| ps.all().clone())
                    .difference(&sess.exited_ranks());
                if live.is_empty() {
                    continue;
                }
                let tree = sess.fetch_parallel_stack_tree(&live, 32).await;
                rec.snapshot("hang", &tree);
                let (mut rc, ran) = hang_root_cause(&sess, &live, &tree).await;
                for (cmd, output) in ran {
                    rec.log("command", cmd);
                    rec.log("output", output);
                }
                if let Some(cap) = &raise_cap {
                    apply_raise(&mut rc, cap, Some(&tree));
                }
                rec.set_outcome("suspected_deadlock", rc.summary.clone(), Some(rc));
                break Ok(());
            }
            Ok(_) => {
                // A stop that is neither exit nor fault (breakpoint/barrier) is logged; keep going.
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
            Err(e) => {
                rec.set_outcome("error", format!("{e:#}"), None);
                break Ok(());
            }
        }
    };
    if let Some(h) = sampler {
        h.abort();
    }
    // WI-018 / WI-078: memory instrumentation results belong in the unattended report.
    // For a job that finished cleanly (`completed`), also produce the offline Memory Leak Report
    // (allocations still live at exit grouped by rank, location, and call path) and export CSV.
    let opts_l = sess.launch_options();
    if opts_l.heap {
        let _ = exec_logged(engine, rec, "heap").await;
        let outcome_now = rec.inner.lock().unwrap().outcome.clone();
        if outcome_now == "completed" {
            let all = sess.with_psets(|ps| ps.all().clone());
            let world = sess.with_psets(|ps| ps.world_size());
            let samples = sess.heap_samples(&all).await;
            let custom_allocs = sess.heap_custom_allocs();
            if let Some(report) =
                crate::memory::analyze_heap_with_custom_allocs(samples, world, &custom_allocs)
            {
                let mut leak_opts = opts.leak_report.clone();
                for r in sess.heap_suppressions().rules {
                    if !leak_opts.suppressions.rules.contains(&r) {
                        leak_opts.suppressions.rules.push(r);
                    }
                }
                if let Some(mut leak_txt) = crate::memory::format_leak_report(&report, &leak_opts) {
                    let suppressed_rt = sess.suppressed_heap_errors();
                    if !suppressed_rt.is_empty() {
                        leak_txt.push_str(&format!(
                            "\n  Suppressed runtime heap-check error(s): {}",
                            suppressed_rt.len()
                        ));
                    }
                    rec.log("output", leak_txt.clone());
                    let csv_path = opts.leak_report_csv.clone().unwrap_or_else(|| {
                        let (json_p, _) = report_paths(&opts.output);
                        let base = json_p
                            .to_string_lossy()
                            .strip_suffix(".json")
                            .unwrap_or(&json_p.to_string_lossy())
                            .to_string();
                        PathBuf::from(format!("{base}.leaks.csv"))
                    });
                    if let Some(parent) = csv_path.parent().filter(|p| !p.as_os_str().is_empty()) {
                        let _ = std::fs::create_dir_all(parent);
                    }
                    let csv = crate::memory::format_leak_report_csv_filtered(
                        &report,
                        &leak_opts.suppressions,
                    );
                    let written_csv = std::fs::write(&csv_path, csv)
                        .ok()
                        .map(|_| csv_path.display().to_string());
                    rec.set_leak_report(leak_txt, written_csv);
                }
            }
        }
    }
    if opts_l.sanitizers || opts_l.gpu_memcheck.is_some() {
        let all = sess.with_psets(|ps| ps.all().clone());
        let groups = sess.sanitizer_reports(&all).await;
        rec.log("output", crate::memory::format_sanitizer_report(&groups));
        if let Some((ranks, rep)) = groups.first() {
            let outcome_now = rec.inner.lock().unwrap().outcome.clone();
            if outcome_now == "completed" || outcome_now == "error" {
                rec.set_outcome(
                    "sanitizer_errors",
                    format!(
                        "{} distinct sanitizer finding(s); first: {} {}",
                        groups.len(),
                        rep.tool,
                        rep.kind
                    ),
                    Some(RootCause {
                        kind: "sanitizer".into(),
                        summary: format!(
                            "{} {} at {} on ranks {}",
                            rep.tool,
                            rep.kind,
                            if rep.location.is_empty() {
                                "?"
                            } else {
                                &rep.location
                            },
                            format_rank_ranges(ranks)
                        ),
                        ranks: format_rank_ranges(ranks),
                        signal: None,
                        location: Some(rep.location.clone()),
                        details: rep.excerpt.lines().map(String::from).collect(),
                        stack_tree: String::new(),
                        divergence: None,
                    }),
                );
            }
        }
    }
    for n in sess.notices() {
        rec.add_notice(n);
    }
    result
}

/// `<base>.json` / `<base>.html` paths for a report base (strips an `.html`/`.json` suffix).
pub fn report_paths(output: &Path) -> (PathBuf, PathBuf) {
    let s = output.to_string_lossy();
    let base = s
        .strip_suffix(".html")
        .or_else(|| s.strip_suffix(".json"))
        .unwrap_or(&s)
        .to_string();
    (
        PathBuf::from(format!("{base}.json")),
        PathBuf::from(format!("{base}.html")),
    )
}

/// Writes the logbook as pretty JSON and self-contained HTML.
pub fn write_reports(lb: &Logbook, output: &Path) -> Result<(PathBuf, PathBuf)> {
    let (json_p, html_p) = report_paths(output);
    if let Some(dir) = json_p.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir).ok();
    }
    std::fs::write(&json_p, serde_json::to_string_pretty(lb)?)
        .with_context(|| format!("writing {}", json_p.display()))?;
    std::fs::write(&html_p, render_html(lb))
        .with_context(|| format!("writing {}", html_p.display()))?;
    Ok((json_p, html_p))
}

fn esc(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

/// Numeric field series (`expr=value` pairs) per tracepoint, one point per record.
fn numeric_fields(series: &TraceSeries) -> Vec<(String, Vec<f64>)> {
    let mut out: Vec<(String, Vec<f64>)> = series
        .exprs
        .iter()
        .map(|e| (e.clone(), Vec::new()))
        .collect();
    for r in &series.records {
        for (name, vals) in out.iter_mut() {
            let key = format!("{name}=");
            let v = r
                .values
                .split(", ")
                .find_map(|kv| kv.strip_prefix(key.as_str()))
                .and_then(|x| match mpidbg_core::parse_gdb_numeric(x) {
                    mpidbg_core::ParsedValue::Finite(f) => Some(f),
                    _ => None,
                });
            if let Some(v) = v {
                vals.push(v);
            }
        }
    }
    out.into_iter().filter(|(_, v)| v.len() >= 2).collect()
}

fn svg_line(vals: &[f64]) -> String {
    let (w, h) = (480.0f64, 60.0f64);
    let lo = vals.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let span = if (hi - lo).abs() < f64::EPSILON {
        1.0
    } else {
        hi - lo
    };
    let n = vals.len().max(2) as f64 - 1.0;
    let pts: Vec<String> = vals
        .iter()
        .enumerate()
        .map(|(i, v)| {
            format!(
                "{:.1},{:.1}",
                i as f64 / n * w,
                h - (v - lo) / span * (h - 4.0) - 2.0
            )
        })
        .collect();
    format!(
        "<svg class=\"spark\" viewBox=\"0 0 {w} {h}\" preserveAspectRatio=\"none\"><polyline points=\"{}\"/></svg><div class=\"muted\">min {lo:.6e} · max {hi:.6e} · {} points</div>",
        pts.join(" "),
        vals.len()
    )
}

/// Self-contained HTML rendering (no external CSS/JS/fonts).
pub fn render_html(lb: &Logbook) -> String {
    let mut h = String::new();
    let badge = match lb.outcome.as_str() {
        "completed" => "ok",
        "fault" | "suspected_deadlock" | "error" | "startup_timeout" => "bad",
        _ => "warn",
    };
    let _ = write!(
        h,
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width,initial-scale=1\"><title>mpidbg logbook</title><style>\
:root{{--bg:#fff;--fg:#1d2330;--muted:#667;--card:#f5f6f8;--ok:#1a7f37;--bad:#c62828;--warn:#9a6700;--line:#2f6fde}}\
@media (prefers-color-scheme:dark){{:root{{--bg:#14171c;--fg:#e6e8eb;--muted:#9aa3ad;--card:#1d2128;--ok:#3fb950;--bad:#f85149;--warn:#d29922;--line:#58a6ff}}}}\
body{{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;margin:0 auto;max-width:1100px;padding:16px}}\
h1{{font-size:22px}}h2{{font-size:18px;margin-top:28px}}pre{{background:var(--card);padding:12px;overflow-x:auto;font-size:13px;border-radius:6px}}\
.badge{{display:inline-block;padding:2px 10px;border-radius:12px;color:#fff;font-weight:600}}.ok{{background:var(--ok)}}.bad{{background:var(--bad)}}.warn{{background:var(--warn)}}\
.card{{background:var(--card);border-radius:8px;padding:12px 16px}}.muted{{color:var(--muted);font-size:13px}}\
table{{border-collapse:collapse;width:100%;font-size:13px}}td,th{{border-bottom:1px solid var(--card);padding:4px 8px;text-align:left;vertical-align:top}}\
.spark{{width:100%;height:60px}}.spark polyline{{fill:none;stroke:var(--line);stroke-width:1.5;vector-effect:non-scaling-stroke}}\
td.k{{white-space:nowrap;color:var(--muted)}}</style></head><body>"
    );
    let sched_html = lb
        .scheduler_job
        .as_ref()
        .map(|j| {
            let nf = j
                .nodefile
                .as_deref()
                .map(|p| format!(" · nodefile <code>{}</code>", esc(p)))
                .unwrap_or_default();
            format!(" · {}{nf}", esc(&j.summary()))
        })
        .unwrap_or_default();
    let _ = write!(
        h,
        "<h1>mpidbg logbook <span class=\"badge {badge}\">{}</span></h1><p class=\"muted\">mpidbg {} · {} mode · {} rank(s) on {} node(s){} · {:.1}s · started unix {}</p><p><code>{}</code></p>",
        esc(&lb.outcome),
        esc(&lb.mpidbg_version),
        esc(&lb.mode),
        lb.world_size,
        lb.nodes,
        sched_html,
        lb.duration_s,
        lb.started_unix,
        esc(&lb.launch.join(" "))
    );
    let _ = write!(
        h,
        "<div class=\"card\"><b>Outcome:</b> {}</div>",
        esc(&lb.outcome_detail)
    );
    if !lb.notices.is_empty() {
        let _ = write!(h, "<ul>");
        for n in &lb.notices {
            let _ = write!(h, "<li><b>Note:</b> {}</li>", esc(n));
        }
        let _ = write!(h, "</ul>");
    }
    if let Some(rc) = &lb.root_cause {
        let _ = write!(
            h,
            "<h2>Root cause ({})</h2><div class=\"card\"><p><b>{}</b></p>",
            esc(&rc.kind),
            esc(&rc.summary)
        );
        if let Some(loc) = &rc.location {
            let _ = write!(h, "<p>Location: <code>{}</code></p>", esc(loc));
        }
        if !rc.details.is_empty() {
            let _ = write!(h, "<ul>");
            for d in &rc.details {
                let _ = write!(h, "<li><code>{}</code></li>", esc(d));
            }
            let _ = write!(h, "</ul>");
        }
        let _ = write!(
            h,
            "</div><h3>Parallel Stack Tree</h3><pre>{}</pre>",
            esc(&rc.stack_tree)
        );
    }
    for s in &lb.tracepoints {
        let _ = write!(
            h,
            "<h2>Tracepoint #{} at <code>{}</code> ({})</h2>",
            s.id,
            esc(&s.location),
            esc(&s.exprs.join(", "))
        );
        for (name, vals) in numeric_fields(s) {
            let _ = write!(h, "<p><b>{}</b></p>{}", esc(&name), svg_line(&vals));
        }
        let _ = write!(h, "<p class=\"muted\">{} rank-aggregated snapshot(s)</p><table><tr><th>t (s)</th><th>ranks</th><th>values</th></tr>", s.records.len());
        for r in s.records.iter().take(2000) {
            let _ = write!(h, "<tr><td class=\"k\">{:.3}</td><td class=\"k\">{}</td><td><code>{}</code></td></tr>", r.t, esc(&r.ranks), esc(&r.values));
        }
        let _ = write!(h, "</table>");
    }
    for snap in &lb.stack_snapshots {
        let _ = write!(
            h,
            "<h2>Stack snapshot ({}, t={:.2}s)</h2><pre>{}</pre>",
            esc(&snap.reason),
            snap.t,
            esc(&snap.tree)
        );
    }
    let _ = write!(h, "<h2>Session transcript</h2><table>");
    for e in &lb.entries {
        let _ = write!(
            h,
            "<tr><td class=\"k\">{:.3}</td><td class=\"k\">{}</td><td><pre>{}</pre></td></tr>",
            e.t,
            esc(&e.kind),
            esc(&e.text)
        );
    }
    let _ = write!(h, "</table></body></html>");
    h
}

/// Keeps a very long line (rank lists at hundreds of ranks) readable: head and tail, middle elided.
fn shorten_line(line: &str) -> String {
    const MAX: usize = 240;
    let chars: Vec<char> = line.chars().collect();
    if chars.len() <= MAX {
        return line.to_string();
    }
    let head: String = chars[..120].iter().collect();
    let tail: String = chars[chars.len() - 100..].iter().collect();
    format!("{head} \u{2026} {tail}")
}

/// Drops everything below the first `MPI_*`/`PMPI_*` node of every path: the library's internal frames
/// (dozens of lines per rank group on Cray MPICH) say nothing a user can act on and blow the digest's
/// token budget at scale (`BUG-015`). The full tree stays in the logbook.
fn compact_tree_for_digest(tree: &str) -> String {
    let mut out = String::new();
    let mut skip_below: Option<usize> = None;
    for line in tree.lines() {
        let Some(col) = line.find("[#") else {
            out.push_str(line);
            out.push('\n');
            continue;
        };
        if let Some(c) = skip_below {
            if col > c {
                continue;
            }
            skip_below = None;
        }
        let name = line[col..].split_once("] ").map_or("", |(_, r)| r);
        if name.starts_with("MPI_") || name.starts_with("PMPI_") {
            skip_below = Some(col);
        }
        out.push_str(&shorten_line(line));
        out.push('\n');
    }
    out
}

/// Schema version of [`AgentDigestJson`] (`--agent --json`, `WI-064`).
pub const AGENT_DIGEST_SCHEMA_VERSION: u32 = 1;

/// One variable value bucket in [`AgentDigestJson`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentVarBucket {
    pub ranks: String,
    pub value: String,
}

/// One divergent variable (local or global) in [`AgentDigestJson`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentVarEntry {
    pub scope: String,
    pub name: String,
    pub values: Vec<AgentVarBucket>,
}

/// Structured MPI queue / collective state extracted for [`AgentDigestJson`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentMpiState {
    pub deadlock_cycles: Vec<String>,
    pub incomplete_collectives: Vec<String>,
    pub collective_mismatches: Vec<String>,
    pub wrong_round_matches: Vec<String>,
    pub mpi_errors: Vec<String>,
    pub blocked_calls: Vec<String>,
}

/// Versioned machine-readable triage digest (`mpidbg --agent --json`, `WI-064`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AgentDigestJson {
    pub schema_version: u32,
    pub mpidbg_version: String,
    pub outcome: String,
    pub outcome_detail: String,
    pub world_size: u32,
    pub nodes: usize,
    pub duration_s: f64,
    pub launch: Vec<String>,
    pub affected_ranks: Option<String>,
    pub signal: Option<String>,
    pub primary_location: Option<String>,
    pub sites: Vec<String>,
    pub divergent_vars: Vec<AgentVarEntry>,
    pub divergent_globals: Vec<AgentVarEntry>,
    pub optimized_out_fraction: Option<String>,
    pub mpi_state: AgentMpiState,
    pub stack_tree: String,
    pub stderr_excerpt: Vec<String>,
    pub suggestions: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leak_report: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leak_report_csv: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scheduler_job: Option<crate::scheduler::SchedulerJobInfo>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notices: Vec<String>,
}

fn is_silent_nonzero_exit(lb: &Logbook) -> bool {
    let Some(rc) = &lb.root_cause else {
        return false;
    };
    if lb.outcome != "fault" || rc.signal.is_some() {
        return false;
    }
    let has_finding = rc.details.iter().any(|l| {
        l.contains("COLLECTIVE CALL-SITE MISMATCH")
            || l.contains("COLLECTIVE PARAMETER MISMATCH")
            || l.contains("WRONG-ROUND")
            || l.contains("MPI_ERROR")
            || l.starts_with("=== First error raised")
    });
    !has_finding && rc.summary.contains("exited abnormally")
}

/// Actionable next-step suggestions tailored to the run outcome (`WI-064`, `WI-091`).
pub fn next_step_suggestions(lb: &Logbook) -> Vec<String> {
    let launch_cmd = if lb.launch.is_empty() {
        "<launch-cmd>".to_string()
    } else {
        lb.launch.join(" ")
    };

    if is_silent_nonzero_exit(lb) {
        return vec![
            format!(
                "Silent non-zero exit with no crash signal or hang: run a differential comparison against a 1-rank reference with `mpidbg diff-run -- {launch_cmd}` (the reference is the same launch at one rank; `--ref-cmd \"<launch line>\"` gives one explicitly)."
            ),
            format!(
                "To inspect rank-asymmetric state before exit, start a persistent session (`mpidbg session start --id s1 -- {launch_cmd}`), set a breakpoint before the check, and run `outliers` and `why-diverged`."
            ),
            format!(
                "If this failure is intermittent or ordering-dependent, amplify races with `mpidbg --agent --repeat 20 --jitter 200 run --msgq -- {launch_cmd}`."
            ),
        ];
    }

    match lb.outcome.as_str() {
        "completed" if lb.root_cause.is_none() => vec![
            format!(
                "All ranks exited 0 with no detected fault or hang. For wrong numerical output, run `mpidbg diff-run -- {launch_cmd}` (it compares the program at one rank with the same launch)."
            ),
            format!(
                "To check for rare race conditions or message-ordering bugs, run `mpidbg --agent --repeat 20 --jitter 200 run --msgq -- {launch_cmd}`."
            ),
        ],
        "suspected_deadlock" => {
            let mut out = Vec::new();
            if let Some(loc) = lb.root_cause.as_ref().and_then(|r| r.location.as_deref()) {
                out.push(format!(
                    "Inspect the call-stack divergence and branch condition leading to `{loc}` before inspecting low-level message queues."
                ));
            }
            out.push(format!(
                "For interactive inspection, start `mpidbg session start --id s1 --msgq -- {launch_cmd}` and run `continue`, `why-diverged`, and `deadlock`."
            ));
            out
        }
        "fault" => {
            let mut out = Vec::new();
            if let Some(loc) = lb.root_cause.as_ref().and_then(|r| r.location.as_deref()) {
                out.push(format!(
                    "Inspect `{loc}` and the divergent/provenance values reported above on affected ranks."
                ));
            }
            out.push(
                "Use `mpidbg session` with `[$faulting] provenance` or `diff-ranks` to compare faulting vs healthy ranks."
                    .into(),
            );
            out
        }
        "startup_timeout" => vec![
            "Job did not finish MPI_Init within --max-time; re-run with a larger `--max-time` or inspect launcher stderr."
                .into(),
        ],
        _ => Vec::new(),
    }
}

fn push_var_bucket(
    entries: &mut Vec<AgentVarEntry>,
    scope: &str,
    name: &str,
    ranks: &str,
    value: &str,
) {
    if let Some(existing) = entries
        .iter_mut()
        .find(|e| e.scope == scope && e.name == name)
    {
        existing.values.push(AgentVarBucket {
            ranks: ranks.to_string(),
            value: value.to_string(),
        });
    } else {
        entries.push(AgentVarEntry {
            scope: scope.to_string(),
            name: name.to_string(),
            values: vec![AgentVarBucket {
                ranks: ranks.to_string(),
                value: value.to_string(),
            }],
        });
    }
}

fn parse_rank_var_line(line: &str) -> Option<(&str, &str, &str)> {
    let t = line.trim();
    if !t.starts_with('[') {
        return None;
    }
    let (ranks, rest) = t.split_once("]: ")?;
    let ranks_full = &t[..=ranks.len()];
    let (name, val) = rest.split_once(" = ")?;
    let name = name.trim();
    if name.is_empty() || name.contains(' ') {
        return None;
    }
    Some((ranks_full, name, val.trim()))
}

/// Builds the structured JSON agent triage digest (`--agent --json`, `WI-064`).
pub fn build_agent_digest_json(lb: &Logbook) -> AgentDigestJson {
    let mut sites: Vec<String> = Vec::new();
    let mut divergent_vars: Vec<AgentVarEntry> = Vec::new();
    let mut divergent_globals: Vec<AgentVarEntry> = Vec::new();
    let mut optimized_out_fraction: Option<String> = None;
    let mut mpi_state = AgentMpiState::default();
    let mut stack_tree = String::new();

    if let Some(rc) = &lb.root_cause {
        if let Some(loc) = &rc.location {
            sites.push(short_paths(loc));
        }
        stack_tree = compact_tree_for_digest(&rc.stack_tree);

        let mut current_var_scope: Option<String> = None;
        let mut in_globals = false;
        let has_structured_div = rc.divergence.is_some();
        if let Some(div) = &rc.divergence {
            for s in &div.sites {
                let s = short_paths(s);
                if !sites.contains(&s) {
                    sites.push(s);
                }
            }
            for v in &div.divergent_vars {
                divergent_vars.push(AgentVarEntry {
                    scope: v.scope.clone(),
                    name: v.name.clone(),
                    values: v
                        .values
                        .iter()
                        .map(|b| AgentVarBucket {
                            ranks: b.ranks.clone(),
                            value: b.value.clone(),
                        })
                        .collect(),
                });
            }
            for v in &div.divergent_globals {
                divergent_globals.push(AgentVarEntry {
                    scope: v.scope.clone(),
                    name: v.name.clone(),
                    values: v
                        .values
                        .iter()
                        .map(|b| AgentVarBucket {
                            ranks: b.ranks.clone(),
                            value: b.value.clone(),
                        })
                        .collect(),
                });
            }
            optimized_out_fraction = div.optimized_out_fraction.clone();
        }
        for raw in &rc.details {
            let trimmed = raw.trim();
            if trimmed.starts_with("DEADLOCK:") || trimmed.starts_with("cycle #") {
                mpi_state.deadlock_cycles.push(trimmed.to_string());
            } else if trimmed.starts_with("INCOMPLETE COLLECTIVE:") {
                mpi_state.incomplete_collectives.push(trimmed.to_string());
            } else if trimmed.starts_with("COLLECTIVE CALL-SITE MISMATCH")
                || trimmed.starts_with("COLLECTIVE PARAMETER MISMATCH")
            {
                mpi_state.collective_mismatches.push(trimmed.to_string());
            } else if trimmed.contains("WRONG-ROUND") {
                mpi_state.wrong_round_matches.push(trimmed.to_string());
            } else if trimmed.contains("MPI_ERROR:") {
                mpi_state.mpi_errors.push(trimmed.to_string());
            } else if trimmed.contains(": blocked in ") {
                mpi_state.blocked_calls.push(short_paths(trimmed));
            }
            if has_structured_div {
                continue;
            }

            if let Some(rest) = trimmed.strip_prefix("Optimized-out locals") {
                if let Some((_, frac)) = rest.split_once(": ") {
                    if optimized_out_fraction.is_none() {
                        optimized_out_fraction = Some(frac.trim().to_string());
                    }
                }
            }

            if trimmed.starts_with("Divergent Variables in `") {
                in_globals = false;
                let scope = trimmed
                    .strip_prefix("Divergent Variables in `")
                    .and_then(|s| s.split_once('`'))
                    .map(|(f, _)| f.to_string())
                    .unwrap_or_else(|| "frame".into());
                current_var_scope = Some(scope);
                continue;
            } else if trimmed.starts_with("Divergent Variables in Innermost") {
                in_globals = false;
                current_var_scope = Some("innermost_user".into());
                continue;
            } else if trimmed.starts_with("Divergent Globals") {
                current_var_scope = None;
                in_globals = true;
                continue;
            } else if trimmed.starts_with("Uniform Variables")
                || trimmed.starts_with("===")
                || trimmed.starts_with("---")
            {
                current_var_scope = None;
                in_globals = false;
            }

            if let Some(scope) = &current_var_scope {
                if let Some((ranks, name, val)) = parse_rank_var_line(trimmed) {
                    push_var_bucket(&mut divergent_vars, scope, name, ranks, val);
                }
            } else if in_globals {
                // Format from `format_divergent_globals`: `name: [0-2]=3 [3]=2`
                if let Some((name, rest)) = trimmed.split_once(": ") {
                    let name = name.trim();
                    if !name.is_empty() && !name.contains(' ') {
                        for tok in rest.split_whitespace() {
                            if let Some((ranks, val)) = tok.split_once('=') {
                                if ranks.starts_with('[') && ranks.ends_with(']') {
                                    push_var_bucket(
                                        &mut divergent_globals,
                                        "global",
                                        name,
                                        ranks,
                                        val,
                                    );
                                }
                            }
                        }
                    }
                }
            }

            // Collect call-stack branch sites (`├─► [0-2] (3 rank(s)) at line 50: ...`)
            if trimmed.starts_with("├─►") || trimmed.starts_with("└─►") {
                let s = short_paths(trimmed.trim_start_matches(['├', '└', '─', '►', ' ']));
                if !sites.contains(&s) {
                    sites.push(s);
                }
            }
        }
    }

    let mut stderr_excerpt: Vec<String> = Vec::new();
    for e in &lb.entries {
        if e.kind == "stderr" {
            let t = e.text.trim();
            if !t.is_empty() && !stderr_excerpt.iter().any(|x| x == t) {
                stderr_excerpt.push(t.to_string());
                if stderr_excerpt.len() >= 15 {
                    break;
                }
            }
        }
    }

    AgentDigestJson {
        schema_version: AGENT_DIGEST_SCHEMA_VERSION,
        mpidbg_version: lb.mpidbg_version.clone(),
        outcome: lb.outcome.clone(),
        outcome_detail: short_paths(&lb.outcome_detail),
        world_size: lb.world_size,
        nodes: lb.nodes,
        duration_s: lb.duration_s,
        launch: lb.launch.clone(),
        affected_ranks: lb.root_cause.as_ref().map(|r| r.ranks.clone()),
        signal: lb.root_cause.as_ref().and_then(|r| r.signal.clone()),
        primary_location: lb
            .root_cause
            .as_ref()
            .and_then(|r| r.location.as_ref().map(|l| short_paths(l))),
        sites,
        divergent_vars,
        divergent_globals,
        optimized_out_fraction,
        mpi_state,
        stack_tree,
        stderr_excerpt,
        suggestions: next_step_suggestions(lb),
        leak_report: lb.leak_report.clone(),
        leak_report_csv: lb.leak_report_csv.clone(),
        scheduler_job: lb.scheduler_job.clone(),
        notices: lb.notices.clone(),
    }
}

/// Renders a token-compact (`<= 1,500` tokens) structured Markdown triage digest for coding agents (`WI-034`).
pub fn render_agent_digest(lb: &Logbook) -> String {
    let mut md = String::new();
    let _ = writeln!(md, "# mpidbg Agent Triage Digest");
    let _ = writeln!(
        md,
        "- **Outcome:** `{}` — {}",
        lb.outcome,
        shorten_line(&lb.outcome_detail)
    );
    let _ = writeln!(
        md,
        "- **Job:** {} rank(s) across {} node(s) | **Duration:** {:.2}s",
        lb.world_size, lb.nodes, lb.duration_s
    );
    if let Some(j) = &lb.scheduler_job {
        let nf = j
            .nodefile
            .as_deref()
            .map(|p| format!(" | **Nodefile:** `{p}`"))
            .unwrap_or_default();
        let _ = writeln!(md, "- **Scheduler:** {}{nf}", j.summary());
    }
    let _ = writeln!(md, "- **Launch:** `{}`", lb.launch.join(" "));
    for n in &lb.notices {
        let _ = writeln!(md, "- **Note:** {n}");
    }

    if let Some(rc) = &lb.root_cause {
        let _ = writeln!(md, "\n## 1. Root Cause (`{}`)", rc.kind);
        if rc.summary != lb.outcome_detail {
            let _ = writeln!(md, "- **Summary:** {}", rc.summary);
        }
        let _ = writeln!(md, "- **Affected Ranks:** `{}`", rc.ranks);
        if let Some(sig) = &rc.signal {
            let _ = writeln!(md, "- **Signal:** `{sig}`");
        }
        if let Some(loc) = &rc.location {
            let _ = writeln!(md, "- **Primary Location:** `{loc}`");
        }
        if !rc.details.is_empty() {
            let _ = writeln!(md, "\n## 2. Divergence, Locals & Wait-For Analysis");
            let _ = writeln!(md, "```text");
            // Only the first divergence block (the user's frame); later ones are MPI-library or
            // fabric internals whose rank lists are scheduling noise and grow with the job (BUG-015).
            let mut blocks = 0;
            let mut skipping = false;
            for line in rc
                .details
                .iter()
                .filter(|l| {
                    if l.starts_with("=== Call-Stack Divergence in") {
                        blocks += 1;
                        skipping = blocks > 1;
                    }
                    !skipping
                })
                // a local gdb could not read is not a value (WI-073)
                .filter_map(|l| crate::raise::scrub_unreadable(l))
                .take(80)
            {
                let _ = writeln!(md, "{}", shorten_line(&line));
            }
            let _ = writeln!(md, "```");
        }
        if !rc.stack_tree.trim().is_empty() {
            let _ = writeln!(md, "\n## 3. Parallel Stack Tree");
            let _ = writeln!(md, "```text");
            let _ = write!(md, "{}", compact_tree_for_digest(&rc.stack_tree));
            let _ = writeln!(md, "```");
        }
    }

    let mut diag_lines: Vec<&str> = Vec::new();
    for e in &lb.entries {
        if e.kind == "stderr" {
            let t = e.text.trim();
            if !t.is_empty() && !diag_lines.contains(&t) {
                diag_lines.push(t);
            }
        }
    }
    if !diag_lines.is_empty() {
        let _ = writeln!(md, "\n## 4. Target Diagnostics (stderr)");
        let _ = writeln!(md, "```text");
        for l in diag_lines.into_iter().take(15) {
            let _ = writeln!(md, "{l}");
        }
        let _ = writeln!(md, "```");
    }

    if let Some(leak_rep) = &lb.leak_report {
        let _ = writeln!(md, "\n## Memory Leak Report (at exit)");
        if let Some(csv) = &lb.leak_report_csv {
            let _ = writeln!(md, "- **CSV:** `{csv}`");
        }
        let _ = writeln!(md, "```text");
        for l in leak_rep.lines().take(50) {
            let _ = writeln!(md, "{}", shorten_line(l));
        }
        let _ = writeln!(md, "```");
    }

    // For silent outcomes (non-zero exit with no signal/hang/MPI mismatch, or clean exit with
    // no root cause), print actionable next steps (`diff-run`, `outliers`, `--repeat`) instead
    // of leaving the agent empty-handed (`WI-064`).
    if is_silent_nonzero_exit(lb)
        || (lb.outcome == "completed" && lb.root_cause.is_none() && lb.leak_report.is_none())
    {
        let hints = next_step_suggestions(lb);
        if !hints.is_empty() {
            let _ = writeln!(md, "\n## Next Steps");
            for h in hints {
                let _ = writeln!(md, "- {h}");
            }
        }
    }

    md
}

#[cfg(test)]
mod tests {
    use super::*;
    use mpidbg_protocol::StackFrameWire;

    fn fr(level: u32, func: &str, file: Option<&str>, line: Option<u32>) -> StackFrameWire {
        StackFrameWire {
            level,
            addr: 0x1000 + level as u64,
            func: func.into(),
            file: file.map(String::from),
            fullname: None,
            line,
        }
    }

    #[test]
    fn raise_report_helpers_shorten_paths_and_drop_the_final_frames_locals() {
        assert_eq!(
            short_paths(
                "[#8] DMPlexGetCellType (/home/u/petsc/src/dm/plex.c:5683) — 2 rank(s) [0-1]"
            ),
            "[#8] DMPlexGetCellType (plex.c:5683) — 2 rank(s) [0-1]"
        );
        assert_eq!(short_paths("main (src/main.c:4)"), "main (src/main.c:4)");
        assert!(is_plain_local_line("[0-1]: cell = 14"));
        assert!(is_plain_local_line("[0]: p@entry = 0x7ffd"));
        assert!(!is_plain_local_line(
            "[1]: MPI_ERROR: MPI_ERR_TRUNCATE: message truncated in MPI_Wait"
        ));
        assert!(!is_plain_local_line("  Uniform Variables in `main`: a = 1"));
        assert!(!is_plain_local_line(
            "=== Call-Stack Divergence in `main` ==="
        ));
        let mut rc = RootCause {
            kind: "fault".into(),
            summary: "SIGABRT on rank(s) [0] in main (ex105.c:95)".into(),
            ranks: "[0]".into(),
            signal: Some("SIGABRT".into()),
            location: Some("main (ex105.c:95)".into()),
            details: vec![
                "[0]: MPI_ERROR: MPI_ERR_TRUNCATE: message truncated".into(),
                "=== Value provenance of ex105.c:95 (main): calls whose results feed it ===".into(),
                "  DMPlexDistributeOverlap(dm, 1, NULL, &dmOv) [plexdistribute.c:2149]".into(),
                "[0]: argc = 1".into(),
                "=== Call-Stack Divergence in `main` ===".into(),
            ],
            stack_tree: String::new(),
            divergence: None,
        };
        let cap = RaiseCapture {
            rank_set: RankSet::from_iter(0..2),
            ranks: "[0-1]".into(),
            is_cpp_throw: false,
            location: Some("DMPlexGetCellType (plex.c:5683)".into()),
            lines: vec!["=== First error raised ===".into()],
        };
        apply_raise(&mut rc, &cap, None);
        assert_eq!(
            rc.location.as_deref(),
            Some("DMPlexGetCellType (plex.c:5683)")
        );
        assert!(rc.summary.starts_with(
            "first error raised in DMPlexGetCellType (plex.c:5683) on rank(s) [0-1]; then SIGABRT"
        ));
        assert_eq!(rc.details[0], "=== First error raised ===");
        assert!(rc.details[1].starts_with("=== The job then failed: SIGABRT"));
        // the MPI error line stays; the final frame's provenance, its plain local `argc` and the divergence block go
        assert_eq!(rc.details.len(), 3, "{:?}", rc.details);
        assert!(rc.details[2].contains("MPI_ERROR"));

        // WI-063: C++ exception thrown on rank 2 unwinding through ~ScopedLock -> MPI_Barrier.
        let mut tree = ParallelStackTree::new();
        let f = |level: u32, func: &str, file: Option<&str>, line: Option<u32>| StackFrameWire {
            level,
            addr: 0x1000 + u64::from(level),
            func: func.into(),
            file: file.map(String::from),
            fullname: None,
            line,
        };
        tree.insert_trace(
            &RankSet::from_iter([0, 1, 3]),
            &[
                f(0, "MPI_Ibarrier", None, None),
                f(1, "run_step", Some("step.cpp"), Some(60)),
                f(2, "main", Some("main.cpp"), Some(15)),
            ],
        );
        tree.insert_trace(
            &RankSet::singleton(2),
            &[
                f(0, "MPI_Barrier", None, None),
                f(1, "ScopedLock::~ScopedLock()", Some("lock.hpp"), Some(22)),
                f(2, "run_step", Some("step.cpp"), Some(55)),
                f(3, "main", Some("main.cpp"), Some(15)),
            ],
        );
        tree.finalize_order();
        let mut hang_rc = analyze_hang(&tree, &RankSet::from_iter(0..4));
        let cpp_cap = RaiseCapture {
            rank_set: RankSet::singleton(2),
            ranks: "[2]".into(),
            is_cpp_throw: true,
            location: Some("check_material (material.cpp:37)".into()),
            lines: vec![
                "=== C++ exception thrown on rank(s) [2] at check_material (material.cpp:37), via __cxa_throw ===".into(),
            ],
        };
        apply_raise(&mut hang_rc, &cpp_cap, Some(&tree));
        assert!(
            hang_rc.summary.contains("check_material (material.cpp:37)")
                && hang_rc.summary.contains("ScopedLock::~ScopedLock"),
            "{}",
            hang_rc.summary
        );
        assert!(
            hang_rc
                .details
                .iter()
                .any(|d| d.contains("C++ EXCEPTION UNWINDING") && d.contains("~ScopedLock")),
            "{:?}",
            hang_rc.details
        );
        assert!(
            hang_rc
                .stack_tree
                .contains("ScopedLock::~ScopedLock() (lock.hpp:22) — 1 rank(s) [2] [unwinding]"),
            "{}",
            hang_rc.stack_tree
        );
    }

    #[test]
    fn digest_tree_drops_mpi_internal_frames() {
        let tree = "[#0] main (m.c:1) — 4 rank(s) [0-3]\n  \u{251c}\u{2500}\u{25ba} [#1] MPI_Allreduce (x.c:2) — 3 rank(s) [0-2]\n  \u{2502}   \u{2514}\u{2500}\u{25ba} [#2] MPIR_Wait — 3 rank(s) [0-2]\n  \u{2514}\u{2500}\u{25ba} [#3] other (m.c:5) — 1 rank(s) [3]\n";
        let out = compact_tree_for_digest(tree);
        assert!(
            out.contains("MPI_Allreduce") && out.contains("other") && !out.contains("MPIR_Wait")
        );
    }

    #[test]
    fn hang_analysis_names_mpi_call_sites_and_ranks_outside_mpi() {
        let mut tree = ParallelStackTree::new();
        tree.insert_trace(
            &RankSet::from_range(0, 2),
            &[
                fr(0, "poll", None, None),
                fr(1, "MPIR_CRAY_Allreduce", None, None),
                fr(2, "MPI_Allreduce", None, None),
                fr(3, "main", Some("deadlock_p2p.c"), Some(53)),
            ],
        );
        tree.insert_trace(
            &RankSet::singleton(3),
            &[
                fr(0, "usleep", None, None),
                fr(
                    1,
                    "divergent_boundary_loop",
                    Some("deadlock_p2p.c"),
                    Some(13),
                ),
                fr(2, "main", Some("deadlock_p2p.c"), Some(50)),
            ],
        );
        tree.finalize_order();
        let rc = analyze_hang(&tree, &RankSet::from_range(0, 3));
        assert!(
            rc.summary
                .contains("ranks [0-2] wait in MPI while [3] never reached"),
            "{}",
            rc.summary
        );
        assert!(
            rc.details.iter().any(|d| d.starts_with(
                "[0-2]: blocked in MPI_Allreduce called from main (deadlock_p2p.c:53)"
            )),
            "{:?}",
            rc.details
        );
        assert!(
            rc.details
                .iter()
                .any(|d| d.contains("[3]: not in MPI, running in usleep")
                    || d.contains("[3]: not in MPI")),
            "{:?}",
            rc.details
        );
    }

    #[test]
    fn report_paths_and_html_are_self_contained() {
        assert_eq!(
            report_paths(Path::new("out/r.html")).0,
            PathBuf::from("out/r.json")
        );
        assert_eq!(report_paths(Path::new("r")).1, PathBuf::from("r.html"));
        let rec = LogbookRecorder::new("offline", vec!["srun".into(), "-n".into(), "4".into()]);
        rec.log("command", "continue");
        rec.set_outcome(
            "fault",
            "SIGSEGV on rank(s) [5] in compute_flux_cell (rank_segfault.c:9)",
            None,
        );
        let mut lb = rec.finish();
        lb.tracepoints.push(TraceSeries {
            id: 1,
            location: "a.c:5".into(),
            exprs: vec!["i".into(), "val".into()],
            records: (0..5)
                .map(|i| TraceRecordOut {
                    t: i as f64,
                    ranks: "[0-7]".into(),
                    values: format!("i={i}, val={}.5", i * 2),
                })
                .collect(),
        });
        let html = render_html(&lb);
        assert!(html.contains("<svg class=\"spark\""));
        assert!(html.contains("SIGSEGV on rank(s) [5]"));
        assert!(
            !html.contains("http://") && !html.contains("https://") && !html.contains("<script")
        );
        let json = serde_json::to_string(&lb).unwrap();
        assert!(json.contains("\"outcome\":\"fault\""));
    }

    #[test]
    fn wi064_agent_digest_json_and_silent_nonzero_next_steps() {
        // 1. Deadlock + divergent vars + optimized-out fraction -> structured JSON schema v1.
        let rec = LogbookRecorder::new(
            "offline",
            vec!["mpirun".into(), "-np".into(), "4".into(), "./app".into()],
        );
        rec.set_outcome(
            "suspected_deadlock",
            "MPI deadlock: wait-for cycle 0 -> 1 -> 0",
            Some(RootCause {
                kind: "deadlock".into(),
                summary: "MPI deadlock: wait-for cycle 0 -> 1 -> 0".into(),
                ranks: "[0-3]".into(),
                signal: None,
                location: Some("MPI_Allreduce called from step (/home/u/src/solver.c:42)".into()),
                details: vec![
                    "INCOMPLETE COLLECTIVE: MPI_Allreduce on MPI_COMM_WORLD (seq #1): waiting ranks [0-2] (3/4); missing ranks [3]".into(),
                    "DEADLOCK: 4 ranks can never proceed: [0-3]".into(),
                    "cycle #1 (2 ranks): 0 -> 1 -> 0".into(),
                    "=== Call-Stack Divergence in `step` (solver.c) — 4 ranks [0-3] ===".into(),
                    "  ├─► [0-2] (3 rank(s)) at line 42: `MPI_Allreduce`".into(),
                    "  ├─► [3] (1 rank(s)) at line 48: `finish`".into(),
                    "  Divergent Variables in `step`:".into(),
                    "    [0-2]: active = 1 (at entry)".into(),
                    "    [3]: active = 0 (at entry)".into(),
                    "  Optimized-out locals in `step`: 1/4".into(),
                    "  Divergent Globals (program variables that differ across ranks):".into(),
                    "    g_levels: [0-2]=3 [3]=2".into(),
                ],
                stack_tree: "[#0] main (solver.c:10) — 4 rank(s) [0-3]\n".into(),
                divergence: None,
            }),
        );
        let lb = rec.finish();
        let dj = build_agent_digest_json(&lb);
        assert_eq!(dj.schema_version, AGENT_DIGEST_SCHEMA_VERSION);
        assert_eq!(dj.outcome, "suspected_deadlock");
        assert_eq!(dj.affected_ranks.as_deref(), Some("[0-3]"));
        assert_eq!(
            dj.primary_location.as_deref(),
            Some("MPI_Allreduce called from step (solver.c:42)")
        );
        assert_eq!(dj.optimized_out_fraction.as_deref(), Some("1/4"));
        assert_eq!(dj.mpi_state.incomplete_collectives.len(), 1);
        assert_eq!(dj.mpi_state.deadlock_cycles.len(), 2);
        assert_eq!(dj.divergent_vars.len(), 1);
        assert_eq!(dj.divergent_vars[0].name, "active");
        assert_eq!(dj.divergent_vars[0].values.len(), 2);
        assert_eq!(dj.divergent_globals.len(), 1);
        assert_eq!(dj.divergent_globals[0].name, "g_levels");
        assert!(!dj.suggestions.is_empty());
        // Round-trip serde JSON check.
        let s = serde_json::to_string(&dj).unwrap();
        let back: AgentDigestJson = serde_json::from_str(&s).unwrap();
        assert_eq!(back, dj);

        // 2. Silent nonzero exit (no signal, no MPI mismatch) prints Next Steps with diff-run & outliers.
        let rec2 = LogbookRecorder::new(
            "offline",
            vec!["mpirun".into(), "-np".into(), "4".into(), "./app".into()],
        );
        rec2.set_outcome(
            "fault",
            "ranks [0] exited abnormally ([0] status 1) without a fault signal",
            Some(RootCause {
                kind: "fault".into(),
                summary: "ranks [0] exited abnormally ([0] status 1) without a fault signal".into(),
                ranks: "[0]".into(),
                signal: None,
                location: None,
                details: vec![
                    "ranks [0] exited abnormally ([0] status 1) without a fault signal".into(),
                ],
                stack_tree: String::new(),
                divergence: None,
            }),
        );
        let lb2 = rec2.finish();
        let md2 = render_agent_digest(&lb2);
        assert!(md2.contains("## Next Steps"), "{md2}");
        assert!(md2.contains("diff-run"), "{md2}");
        assert!(md2.contains("outliers"), "{md2}");
        let dj2 = build_agent_digest_json(&lb2);
        assert!(dj2.suggestions.iter().any(|s| s.contains("diff-run")));
        assert!(dj2.suggestions.iter().any(|s| s.contains("outliers")));
    }

    #[test]
    fn wi030_pbs_scheduler_job_metadata_appears_in_reports_and_digests() {
        let rec = LogbookRecorder::new(
            "offline",
            vec!["mpirun".into(), "-np".into(), "4".into(), "./app".into()],
        );
        {
            let mut lb = rec.inner.lock().unwrap();
            lb.world_size = 4;
            lb.nodes = 2;
            lb.scheduler_job = Some(crate::scheduler::SchedulerJobInfo {
                scheduler: "PBS".into(),
                job_id: "4201.pbs-server".into(),
                queue: Some("prod".into()),
                nodefile: Some("/var/spool/pbs/aux/4201".into()),
                job_name: Some("cfd_run".into()),
            });
        }
        let lb = rec.finish();
        let html = render_html(&lb);
        assert!(html.contains("PBS job 4201.pbs-server"), "{html}");
        assert!(html.contains("queue prod"), "{html}");
        assert!(html.contains("/var/spool/pbs/aux/4201"), "{html}");
        let md = render_agent_digest(&lb);
        assert!(
            md.contains("**Scheduler:** PBS job 4201.pbs-server"),
            "{md}"
        );
        let dj = build_agent_digest_json(&lb);
        assert_eq!(
            dj.scheduler_job.as_ref().map(|j| j.job_id.as_str()),
            Some("4201.pbs-server")
        );
        let json_str = serde_json::to_string(&lb).unwrap();
        assert!(json_str.contains("4201.pbs-server"));
    }

    #[test]
    fn wi100_digest_uses_structured_divergence_without_scraping_text() {
        use crate::command_engine::{WhyDivergedReport, WhyDivergedVarBucket, WhyDivergedVarEntry};
        let rec = LogbookRecorder::new("offline", vec!["mpirun".into(), "./app".into()]);
        rec.set_outcome(
            "suspected_deadlock",
            "hang",
            Some(RootCause {
                kind: "deadlock".into(),
                summary: "hang".into(),
                ranks: "[0-3]".into(),
                signal: None,
                location: Some("step (s.c:10)".into()),
                // Intentionally omit markdown variable lines to prove structured fields are used.
                details: vec!["DEADLOCK: cycle 0 -> 1 -> 0".into()],
                stack_tree: String::new(),
                divergence: Some(WhyDivergedReport {
                    primary_location: Some("step (s.c) — 4 ranks [0-3]".into()),
                    sites: vec!["[0-2] (3 rank(s)) at line 10: `MPI_Barrier`".into()],
                    divergence_points: Vec::new(),
                    divergent_vars: vec![WhyDivergedVarEntry {
                        scope: "step".into(),
                        name: "flag".into(),
                        values: vec![
                            WhyDivergedVarBucket {
                                ranks: "[0-2]".into(),
                                value: "1".into(),
                            },
                            WhyDivergedVarBucket {
                                ranks: "[3]".into(),
                                value: "0".into(),
                            },
                        ],
                    }],
                    divergent_globals: vec![WhyDivergedVarEntry {
                        scope: "global".into(),
                        name: "g_n".into(),
                        values: vec![WhyDivergedVarBucket {
                            ranks: "[0-3]".into(),
                            value: "8".into(),
                        }],
                    }],
                    optimized_out_fraction: Some("1/5".into()),
                    text: String::new(),
                }),
            }),
        );
        let dj = build_agent_digest_json(&rec.finish());
        assert_eq!(dj.divergent_vars.len(), 1);
        assert_eq!(dj.divergent_vars[0].name, "flag");
        assert_eq!(dj.divergent_globals.len(), 1);
        assert_eq!(dj.divergent_globals[0].name, "g_n");
        assert_eq!(dj.optimized_out_fraction.as_deref(), Some("1/5"));
        assert!(dj.sites.iter().any(|s| s.contains("MPI_Barrier")));
        assert_eq!(dj.mpi_state.deadlock_cycles.len(), 1);
    }

    #[test]
    fn notices_appear_in_digest_html_and_omit_when_empty() {
        let rec_empty = LogbookRecorder::new("offline", vec!["mpirun".into(), "./app".into()]);
        let dj_empty = build_agent_digest_json(&rec_empty.finish());
        let json_empty = serde_json::to_string(&dj_empty).unwrap();
        assert!(!json_empty.contains("\"notices\""));

        let rec = LogbookRecorder::new("offline", vec!["mpirun".into(), "./app".into()]);
        rec.add_notice("fast native stack unwinder is x86_64-Linux-only; using GDB backtraces");
        rec.add_notice("fast native stack unwinder is x86_64-Linux-only; using GDB backtraces");
        let lb = rec.finish();
        assert_eq!(lb.notices.len(), 1);
        let md = render_agent_digest(&lb);
        assert!(md.contains("- **Note:** fast native stack unwinder is x86_64-Linux-only"));
        let html = render_html(&lb);
        assert!(html.contains("<b>Note:</b> fast native stack unwinder is x86_64-Linux-only"));
        let dj = build_agent_digest_json(&lb);
        assert_eq!(dj.notices.len(), 1);
    }
}
