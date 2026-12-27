//! Plain-data snapshot of coordinator session state consumed by the TUI renderer.
//!
//! Decoupling the renderer from `SessionController` lets every pane be regression-tested
//! headlessly (`TestBackend`) from synthetic snapshots, while the live loop captures them
//! from the shared `CommandEngine` after each command or stop event.

use mpidbg_coord::{fetch_collapsed_locals, CollapsedVar, CommandEngine};
use mpidbg_core::ParallelStackTree;
use mpidbg_protocol::{BreakSpec, RankSet, StackFrameWire};
use std::collections::HashMap;

/// Maximum Parallel Stack Tree depth fetched for the TUI tree pane.
pub const TUI_STACK_DEPTH: u32 = 32;

#[derive(Debug, Clone, Default)]
pub struct SessionSnapshot {
    pub world_size: u32,
    pub num_nodes: usize,
    pub focused_name: String,
    pub focused: RankSet,
    pub stopped: RankSet,
    pub running: RankSet,
    pub faulting: RankSet,
    pub exited: RankSet,
    /// Built-in and user-defined process sets in registry order (`$all`, `$stopped`, ...).
    pub groups: Vec<(String, RankSet)>,
    /// Innermost frame per stopped rank.
    pub frames: HashMap<u32, StackFrameWire>,
    pub breakpoints: Vec<BreakSpec>,
    /// `Some` when the tree was re-fetched; `None` keeps the TUI's current tree.
    pub stack_tree: Option<ParallelStackTree>,
    /// `Some` when locals were re-fetched; `None` keeps the TUI's current locals.
    pub locals: Option<Vec<CollapsedVar>>,
    pub prompt: String,
    /// Live heap view when the job runs with `run --heap` (`WI-018`).
    pub heap: Option<HeapView>,
    /// `Some` when message queues + deadlock analysis were fetched (`F8`, `WI-011`).
    pub msgq: Option<MsgQueueView>,
    /// `Some` when the memory/heap overlay was fetched (`H`/`F9`).
    pub heap_overlay: Option<HeapOverlayView>,
    /// `Some` when the disassembly overlay was fetched (`D`).
    pub disas_overlay: Option<DisasOverlayView>,
    /// `Some` when the cross-rank registers overlay was fetched (`R`).
    pub regs_overlay: Option<RegsOverlayView>,
    /// Device focus of focused ranks stopped in GPU code, grouped (`WI-015`).
    pub gpu: Vec<(RankSet, String)>,
}

/// Scrollable Memory / Heap overlay (`H` / `F9`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct HeapOverlayView {
    pub lines: Vec<String>,
}

/// Scrollable Disassembly overlay (`D`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DisasOverlayView {
    pub lines: Vec<String>,
}

/// Scrollable cross-rank Registers overlay (`R`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RegsOverlayView {
    pub lines: Vec<String>,
}

/// MPI Message Queues & Deadlock Cycle view (`F8`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MsgQueueView {
    /// One-line verdict for the title (`wait-for cycle 0 -> 1 -> 0 ...` / `no deadlock`).
    pub summary: String,
    /// Ranks that can never proceed (highlighted).
    pub deadlocked: RankSet,
    /// Deadlock report followed by the per-rank queue listing.
    pub lines: Vec<String>,
}

/// Per-rank heap sparkline + anomaly summary for the rank bar.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct HeapView {
    pub spark: String,
    pub summary: String,
    pub anomalies: RankSet,
}

/// Which expensive (tree-wide) queries to re-issue when capturing a snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RefreshPlan {
    pub stack_tree: bool,
    pub locals: bool,
    /// Move the Source Viewer to the focused ranks' current stop location.
    pub jump_to_stop: bool,
    /// Fetch message queues and run the deadlock analysis (`F8`).
    pub msgq: bool,
    /// Fetch `heap`, `heap sites`, and `heap gpu` for the Memory overlay (`H`/`F9`).
    pub heap_overlay: bool,
    /// Fetch disassembly around `$pc` for the Disassembly overlay (`D`).
    pub disas: bool,
    /// Fetch cross-rank registers for the Registers overlay (`R`).
    pub regs: bool,
}

impl RefreshPlan {
    pub const LIGHT: Self = Self {
        stack_tree: false,
        locals: false,
        jump_to_stop: false,
        msgq: false,
        heap_overlay: false,
        disas: false,
        regs: false,
    };
    pub const FULL: Self = Self {
        stack_tree: true,
        locals: true,
        jump_to_stop: true,
        msgq: false,
        heap_overlay: false,
        disas: false,
        regs: false,
    };
    pub const MSGQ: Self = Self {
        stack_tree: false,
        locals: false,
        jump_to_stop: false,
        msgq: true,
        heap_overlay: false,
        disas: false,
        regs: false,
    };
    pub const HEAP_OVERLAY: Self = Self {
        stack_tree: false,
        locals: false,
        jump_to_stop: false,
        msgq: false,
        heap_overlay: true,
        disas: false,
        regs: false,
    };
    pub const DISAS: Self = Self {
        stack_tree: false,
        locals: false,
        jump_to_stop: false,
        msgq: false,
        heap_overlay: false,
        disas: true,
        regs: false,
    };
    pub const REGS: Self = Self {
        stack_tree: false,
        locals: false,
        jump_to_stop: false,
        msgq: false,
        heap_overlay: false,
        disas: false,
        regs: true,
    };

    pub fn merge(self, other: Self) -> Self {
        Self {
            stack_tree: self.stack_tree || other.stack_tree,
            locals: self.locals || other.locals,
            jump_to_stop: self.jump_to_stop || other.jump_to_stop,
            msgq: self.msgq || other.msgq,
            heap_overlay: self.heap_overlay || other.heap_overlay,
            disas: self.disas || other.disas,
            regs: self.regs || other.regs,
        }
    }
}

/// Captures the current engine/session state, issuing tree/locals queries per `plan`.
pub async fn capture_snapshot(engine: &CommandEngine, plan: RefreshPlan) -> SessionSnapshot {
    let prompt = engine.prompt();
    let Some(sess) = engine.session().cloned() else {
        return SessionSnapshot {
            focused_name: "(detached)".into(),
            stack_tree: plan.stack_tree.then(ParallelStackTree::new),
            locals: plan.locals.then(Vec::new),
            prompt,
            ..Default::default()
        };
    };

    let exited = sess.exited_ranks();
    let (world_size, focused_name, focused, stopped, running, faulting, groups) =
        sess.with_psets(|ps| {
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
                    .map(|(n, s)| (n, s.clone()))
                    .collect::<Vec<_>>(),
            )
        });
    let live_stopped = stopped.difference(&exited);

    // The tree always spans every stopped rank so selecting a branch narrows focus
    // without the tree itself collapsing to that branch on the next refresh.
    let stack_tree = if plan.stack_tree {
        Some(if live_stopped.is_empty() {
            ParallelStackTree::new()
        } else {
            sess.fetch_parallel_stack_tree(&live_stopped, TUI_STACK_DEPTH)
                .await
        })
    } else {
        None
    };

    let locals = if plan.locals {
        let target = focused.intersection(&live_stopped);
        let mut vars = if target.is_empty() {
            Vec::new()
        } else {
            fetch_collapsed_locals(&sess, &target).await
        };
        if !target.is_empty() {
            for (id, expr) in engine.displays() {
                let raw = sess.evaluate_expr(&target, expr).await;
                let mut grouped: std::collections::HashMap<String, RankSet> =
                    std::collections::HashMap::new();
                for (rs, payload) in raw {
                    let val = match payload {
                        mpidbg_protocol::AggregatedPayload::EvalResult { value, .. } => value,
                        mpidbg_protocol::AggregatedPayload::Error { message } => {
                            format!("<error: {message}>")
                        }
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
                vars.push(CollapsedVar {
                    name: expr.clone(),
                    var_type: Some(format!("display #{id}")),
                    is_arg: false,
                    buckets,
                });
            }
        }
        Some(vars)
    } else {
        None
    };

    let heap = if sess.launch_options().heap {
        let live = sess.with_psets(|ps| ps.all().clone()).difference(&exited);
        let samples = sess.heap_samples(&live).await;
        // Always present with `--heap` (ranks held at `_start` have not initialized the tracker
        // yet): the line itself keeps the TUI's periodic heap refresh running.
        Some(
            mpidbg_coord::memory::analyze_heap(samples, world_size)
                .map(|h| HeapView {
                    summary: format!(
                        "median {} · max {} (r{})",
                        mpidbg_coord::memory::fmt_bytes(h.median_live),
                        mpidbg_coord::memory::fmt_bytes(h.max_live.0),
                        h.max_live.1
                    ),
                    spark: h.spark,
                    anomalies: h.anomalies,
                })
                .unwrap_or_else(|| HeapView {
                    spark: String::new(),
                    summary: "waiting for ranks to start (tracker loads at program start)".into(),
                    anomalies: RankSet::empty(),
                }),
        )
    } else {
        None
    };

    let msgq = if plan.msgq {
        let (snaps, report, errors) = sess.deadlock_analysis().await;
        let all = RankSet::from_iter(snaps.keys().copied());
        if report.has_deadlock() {
            let _ = sess.with_psets_mut(|ps| ps.define("$deadlocked", report.deadlocked.clone()));
        }
        let mut lines: Vec<String> = mpidbg_coord::queues::format_deadlock(&report, &all)
            .lines()
            .map(str::to_string)
            .collect();
        lines.push(String::new());
        lines.extend(
            mpidbg_coord::queues::format_queues(&snaps, &all)
                .lines()
                .map(str::to_string),
        );
        for (rs, e) in errors {
            lines.push(format!(
                "{}: error: {e}",
                mpidbg_core::format_rank_ranges(&rs)
            ));
        }
        Some(MsgQueueView {
            summary: mpidbg_coord::queues::deadlock_summary(&report)
                .unwrap_or_else(|| "no deadlock cycle".into()),
            deadlocked: report.deadlocked.clone(),
            lines,
        })
    } else {
        None
    };
    // Re-read groups so a freshly defined `$deadlocked` shows up as a tab.
    let groups = if msgq.is_some() {
        sess.with_psets(|ps| {
            ps.list_sets()
                .into_iter()
                .map(|(n, s)| (n, s.clone()))
                .collect::<Vec<_>>()
        })
    } else {
        groups
    };

    let mut gpu: Vec<(RankSet, String)> = Vec::new();
    let focus_map = sess.gpu_focus();
    for r in focused.iter() {
        if let Some(f) = focus_map.get(&r) {
            let line = format!(
                "{}{}",
                f.kernel
                    .as_deref()
                    .map(|k| format!("{k} · "))
                    .unwrap_or_default(),
                f.describe()
            );
            match gpu.iter_mut().find(|(_, l)| *l == line) {
                Some((rs, _)) => {
                    rs.insert(r);
                }
                None => gpu.push((RankSet::singleton(r), line)),
            }
        }
    }

    let heap_overlay = if plan.heap_overlay {
        let mut lines = Vec::new();
        let live = sess.with_psets(|ps| ps.all().clone()).difference(&exited);
        let samples = sess.heap_samples(&live).await;
        if let Some(h) = mpidbg_coord::memory::analyze_heap(samples, world_size) {
            lines.extend(
                mpidbg_coord::memory::format_heap_report(&h)
                    .lines()
                    .map(str::to_string),
            );
            lines.push(String::new());
            lines.extend(
                mpidbg_coord::memory::format_heap_sites_report(&h)
                    .lines()
                    .map(str::to_string),
            );
            if let Some(gpu_rep) = mpidbg_coord::memory::format_gpu_memory_report(&h) {
                if !gpu_rep.is_empty() {
                    lines.push(String::new());
                    lines.extend(gpu_rep.lines().map(str::to_string));
                }
            }
        } else {
            lines.push(
                "No heap tracker data available (launch with `run --heap` or run `:heap enable`)."
                    .into(),
            );
        }
        Some(HeapOverlayView { lines })
    } else {
        None
    };

    let overlay_target = {
        let t = focused.intersection(&live_stopped);
        if t.is_empty() {
            live_stopped.clone()
        } else {
            t
        }
    };
    let disas_overlay = if plan.disas {
        let lines = if overlay_target.is_empty() {
            vec!["(no stopped ranks to disassemble)".into()]
        } else {
            let raw = sess.disassemble(&overlay_target, 24).await;
            mpidbg_coord::command_engine::format_disassembly_buckets(raw)
                .lines()
                .map(str::to_string)
                .collect()
        };
        Some(DisasOverlayView { lines })
    } else {
        None
    };
    let regs_overlay = if plan.regs {
        let lines = if overlay_target.is_empty() {
            vec!["(no stopped ranks to inspect registers)".into()]
        } else {
            let raw = sess.read_registers(&overlay_target).await;
            mpidbg_coord::command_engine::format_registers_buckets(raw, None)
                .lines()
                .map(str::to_string)
                .collect()
        };
        Some(RegsOverlayView { lines })
    } else {
        None
    };

    SessionSnapshot {
        heap,
        msgq,
        heap_overlay,
        disas_overlay,
        regs_overlay,
        gpu,
        world_size,
        num_nodes: sess.coordinator().registered_nodes().len(),
        focused_name,
        focused,
        stopped,
        running,
        faulting,
        exited,
        groups,
        frames: sess.latest_frames(),
        breakpoints: sess.breakpoints(),
        stack_tree,
        locals,
        prompt,
    }
}
