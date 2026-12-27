//! Parallel debugger command parser and execution engine (`gdb4hpc`-style).
//!
//! Shared identically across:
//! - Interactive CLI REPL (`mpidbg --cli`)
//! - Non-interactive batch scripts (`mpidbg --batch -x script.dbg`)
//! - DDT-inspired Split-Pane TUI `:cmd` command bar (`mpidbg-tui`, `WI-009`)

use crate::session::{locate_daemon_binary, SessionController, ShutdownMode};
use crate::tree::TreeConfig;
use anyhow::{bail, Context, Result};
use mpidbg_core::{format_rank_ranges, ParallelStackTree};
use mpidbg_protocol::{
    AggregatedPayload, BreakKind, DownstreamCmd, LocalVarWire, RankSet, StackFrameWire, ThreadKind,
};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

mod dispatch;
mod divergence;
mod inspect;
mod jobs;
mod parse;

use inspect::{
    format_insert_errors, format_ranks_overview, format_session_banner, format_source_listing,
    format_source_window_for_file, format_stop_summary, is_address_value, push_divergent_vars,
    ranks_in_mpi_after_init, ranks_in_mpi_init, resolve_frame_path, var_is_divergent,
};

pub(crate) use divergence::pick_up_to;
pub use divergence::*;
pub use inspect::*;
pub use parse::*;

/// Rank-collapsed variable values across the focused process set.
#[derive(Debug, Clone)]
pub struct CollapsedVar {
    pub name: String,
    pub var_type: Option<String>,
    pub is_arg: bool,
    pub buckets: Vec<(RankSet, String)>,
}

/// Outcome of executing a single command line in `CommandEngine`.
#[derive(Debug, Clone)]
pub enum CommandOutcome {
    /// Comment or empty line.
    Noop,
    /// Printed human-readable output lines.
    Output(String),
    /// User issued `quit` / `q` / `exit`.
    Quit(String),
}

/// How often a start-up that has not reached its post-`MPI_Init` stop is probed for ranks that are
/// already past `MPI_Init` (see `run_past_mpi_init_within`).
const STARTUP_PROBE: Duration = Duration::from_secs(5);

/// Stateful command execution engine wrapping an optional active `SessionController`.
pub struct CommandEngine {
    session: Option<Arc<SessionController>>,
    /// Named concurrent jobs (`job $a run ...`); `session` is the active one (`WI-020`).
    jobs: std::collections::BTreeMap<String, Arc<SessionController>>,
    daemon_bin: PathBuf,
    tree_cfg: TreeConfig,
    last_stack_tree: Option<ParallelStackTree>,
    exec_wait_timeout: Duration,
    /// Where `run` leaves the ranks (`set start-at`).
    start_at: StartAt,
    /// How long `run` waits for the ranks to get past `MPI_Init` (`MPIDBG_INIT_WAIT`, default 300 s).
    init_wait: Duration,
    /// Session servers (`WI-059`): a `continue` that times out interrupts the job and prints the
    /// `--agent` hang summary instead of leaving the ranks running.
    hang_report_on_timeout: bool,
    /// Pinned auto-evaluated watch expressions (`display <expr>`).
    displays: Vec<(u32, String)>,
    next_display_id: u32,
}

/// Where `run` stops the ranks before handing control to the user.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum StartAt {
    /// Right after `MPI_Init` returns (default): the slow MPI start-up is part of `run`, and no
    /// debugger is attached to the ranks while it happens.
    #[default]
    MpiInit,
    /// The first user statement: C/C++ `main`, Fortran `program`.
    Main,
    /// The process entry (`_start`), before the dynamic loader has run.
    Hold,
}

impl StartAt {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "mpi-init" | "mpi_init" | "mpiinit" | "init" => Some(Self::MpiInit),
            "main" => Some(Self::Main),
            "hold" | "_start" | "start" | "entry" => Some(Self::Hold),
            _ => None,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::MpiInit => "mpi-init",
            Self::Main => "main",
            Self::Hold => "hold",
        }
    }
}

impl CommandEngine {
    pub fn new(session: Option<Arc<SessionController>>) -> Self {
        Self {
            session,
            jobs: Default::default(),
            daemon_bin: locate_daemon_binary(),
            tree_cfg: TreeConfig::default(),
            last_stack_tree: None,
            // `MPIDBG_EXEC_WAIT=<seconds>`: large jobs need longer (Cray MPI_Init alone takes ~30 s
            // at 256 ranks), and unattended batch scripts cannot press `interrupt` and retry.
            exec_wait_timeout: Duration::from_secs(
                std::env::var("MPIDBG_EXEC_WAIT")
                    .ok()
                    .and_then(|v| v.trim().parse().ok())
                    .filter(|&n| n > 0)
                    .unwrap_or(60),
            ),
            start_at: StartAt::default(),
            init_wait: Duration::from_secs(
                std::env::var("MPIDBG_INIT_WAIT")
                    .ok()
                    .and_then(|v| v.trim().parse().ok())
                    .filter(|&n| n > 0)
                    .unwrap_or(300),
            ),
            hang_report_on_timeout: false,
            displays: Vec::new(),
            next_display_id: 1,
        }
    }

    pub fn with_daemon_binary(mut self, daemon_bin: PathBuf) -> Self {
        self.daemon_bin = daemon_bin;
        self
    }

    pub fn set_start_at(&mut self, at: StartAt) {
        self.start_at = at;
    }

    /// Advances ranks held at the process entry (`_start`) to the first user statement: Fortran's
    /// `MAIN__` (the `program` unit) when the binary has it, otherwise `main`. Returns a status line.
    pub async fn run_to_entry(&mut self) -> Result<String> {
        self.run_to(StartAt::Main).await
    }

    /// Moves the freshly launched (held) ranks to `at`.
    pub async fn run_to(&mut self, at: StartAt) -> Result<String> {
        match at {
            StartAt::Hold => return Ok(String::new()),
            StartAt::MpiInit => return self.run_past_mpi_init().await,
            StartAt::Main => {}
        }
        let sess = self.require_session()?.clone();
        if sess.is_attached_mode() || sess.launch_options().rr_replay.is_some() {
            return Ok("(attached/replayed ranks are not moved to main)".into());
        }
        let all = sess.with_psets(|ps| ps.all().clone());
        let mut inserted = false;
        for sym in ["MAIN__", "main"] {
            let (id, buckets) = sess.insert_breakpoint(&all, sym, None, true).await;
            if buckets.iter().any(|(_, p)| matches!(p, AggregatedPayload::BreakInserted { resolved_loc, .. } if !resolved_loc.contains("PENDING"))) {
                inserted = true;
                break;
            }
            sess.delete_breakpoint(&all, id).await;
        }
        if !inserted {
            return Ok("no `main`/`MAIN__` symbol found; ranks stay at the startup hold".into());
        }
        sess.continue_ranks(&all).await;
        if let Err(e) = sess
            .wait_until_target_stopped_or_exited(&all, self.exec_wait_timeout)
            .await
        {
            return Ok(format!(
                "ranks did not reach main within {}s: {e:#}",
                self.exec_wait_timeout.as_secs()
            ));
        }
        self.last_stack_tree = None;
        Ok(format_stop_summary(&sess, &all))
    }

    /// Lets the held ranks run until each has returned from `MPI_Init` (the ranks freeze themselves
    /// there). Ranks that exit or never call MPI_Init are reported; after `init_wait` the stragglers
    /// are interrupted wherever they are, so the session is never left waiting forever.
    async fn run_past_mpi_init(&mut self) -> Result<String> {
        Ok(self
            .run_past_mpi_init_within(self.init_wait, STARTUP_PROBE)
            .await?
            .1)
    }

    /// Start-up phase of an unattended (`--offline`) run: lets the held ranks run to the freeze
    /// after `MPI_Init`, waiting at most `limit` (not the hang timeout: Cray `MPI_Init` takes tens of
    /// seconds at a few hundred ranks). Returns `Ok(None)` when there was nothing to do or every rank
    /// got there (or exited); `Ok(Some(text))` when ranks never returned from `MPI_Init` — they are
    /// interrupted and the text describes them (`BUG-015`).
    pub async fn offline_startup_phase(
        &mut self,
        limit: Duration,
        probe: Duration,
    ) -> Result<Option<String>> {
        let sess = self.require_session()?.clone();
        if self.start_at != StartAt::MpiInit
            || !sess.launch_options().stop_after_init
            || sess.is_attached_mode()
            || sess.launch_options().rr_replay.is_some()
        {
            return Ok(None);
        }
        let (ok, text) = self
            .run_past_mpi_init_within(limit.min(self.init_wait), probe)
            .await?;
        Ok((!ok).then_some(text))
    }

    /// Waits for every rank to stop after `MPI_Init`, at most `init_wait`. The stop comes from
    /// `crash_guard.so` wrapping the C and Fortran-77 init entry points; a binding that initialises
    /// through another path (`use mpi_f08`) never stops. So every `probe` the still-running ranks
    /// are sampled: ranks blocked in a post-init MPI call with none left in an init frame prove that
    /// start-up is over (`MPI_Init` is collective), and they are interrupted where they are. A rank
    /// that is merely slow to reach `MPI_Init` (user code, no MPI frame) never counts as proof.
    async fn run_past_mpi_init_within(
        &mut self,
        init_wait: Duration,
        probe: Duration,
    ) -> Result<(bool, String)> {
        let sess = self.require_session()?.clone();
        if sess.is_attached_mode() || sess.launch_options().rr_replay.is_some() {
            return Ok((true, String::new()));
        }
        let all = sess.with_psets(|ps| ps.all().clone());
        let started = std::time::Instant::now();
        let probe = probe.max(Duration::from_secs(1));
        sess.continue_ranks(&all).await;
        let waited = loop {
            let left = init_wait.saturating_sub(started.elapsed());
            let res = sess
                .wait_until_target_stopped_or_exited(&all, left.min(probe))
                .await;
            if res.is_ok() || left <= probe {
                break res;
            }
            let running = sess.with_psets(|ps| ps.running().intersection(&all));
            if running.is_empty() {
                continue;
            }
            let tree = sess.fetch_parallel_stack_tree(&running, 32).await;
            let past = ranks_in_mpi_after_init(&tree);
            if !past.is_empty() && ranks_in_mpi_init(&tree).is_empty() {
                sess.interrupt_ranks(&running).await;
                let _ = sess
                    .wait_until_target_stopped_or_exited(&running, Duration::from_secs(10))
                    .await;
                self.last_stack_tree = None;
                return Ok((
                    true,
                    format!(
                        "Ranks {} are past MPI_Init but did not stop there (this language binding does not go through the wrapped init entry points, e.g. `use mpi_f08`); interrupted where they are.\n{}",
                        format_rank_ranges(&running),
                        format_stop_summary(&sess, &all)
                    ),
                ));
            }
        };
        self.last_stack_tree = None;
        if waited.is_err() {
            let running = sess.with_psets(|ps| ps.running().intersection(&all));
            sess.interrupt_ranks(&running).await;
            let _ = sess
                .wait_until_target_stopped_or_exited(&running, Duration::from_secs(10))
                .await;
            return Ok((false, format!(
                "{} did not return from MPI_Init within {}s (no MPI_Init call, or a hang in start-up); interrupted where they are.\n{}",
                format_rank_ranges(&running),
                init_wait.as_secs(),
                format_stop_summary(&sess, &all)
            )));
        }
        Ok((
            true,
            format!(
                "Stopped after MPI_Init in {:.1}s (`set start-at main|hold` to stop earlier)\n{}",
                started.elapsed().as_secs_f64(),
                format_stop_summary(&sess, &all)
            ),
        ))
    }

    pub fn set_exec_wait_timeout(&mut self, timeout: Duration) {
        self.exec_wait_timeout = timeout;
    }

    pub fn exec_wait_timeout(&self) -> Duration {
        self.exec_wait_timeout
    }

    /// `continue` that does not stop or exit within the wait timeout interrupts the ranks and
    /// returns the hang summary (`WI-059`); ranks still in `MPI_Init` are resumed instead, until
    /// the start-up wait (`MPIDBG_INIT_WAIT`) runs out.
    pub fn set_hang_report_on_timeout(&mut self, on: bool) {
        self.hang_report_on_timeout = on;
    }

    pub fn session(&self) -> Option<&Arc<SessionController>> {
        self.session.as_ref()
    }

    pub fn set_session(&mut self, session: Option<Arc<SessionController>>) {
        self.session = session;
        self.last_stack_tree = None;
    }

    pub fn last_stack_tree(&self) -> Option<&ParallelStackTree> {
        self.last_stack_tree.as_ref()
    }

    /// Pinned auto-evaluated expressions (`display <expr>`).
    pub fn displays(&self) -> &[(u32, String)] {
        &self.displays
    }

    /// Formats the current interactive CLI/TUI prompt (e.g. `dbg($all)> `).
    pub fn prompt(&self) -> String {
        if let Some(sess) = &self.session {
            let fname = sess.with_psets(|ps| ps.focused().0.to_string());
            format!("dbg({fname})> ")
        } else {
            "dbg(detached)> ".to_string()
        }
    }

    /// Parses and executes a single command line.
    pub async fn execute_line(&mut self, raw_line: &str) -> Result<CommandOutcome> {
        let Some(scoped) = parse_debug_command(raw_line)? else {
            return Ok(CommandOutcome::Noop);
        };
        self.execute_scoped(scoped).await
    }

    pub async fn execute_scoped(&mut self, scoped: ScopedCommand) -> Result<CommandOutcome> {
        let sess = self.session.clone();
        if let (Some(s), Some(sel)) = (&sess, scoped.thread) {
            s.set_thread_scope(Some(sel));
        }
        let r = self.execute_scoped_inner(scoped).await;
        if let Some(s) = &sess {
            s.set_thread_scope(None);
        }
        r
    }
}

fn help_text() -> &'static str {
    "\
mpidbg Parallel CLI Commands (prefix any command with `[0-3]` or `@$set` for temporary scope):
  run <mpirun|srun ...>        Launch parallel MPI job and hold all ranks before main
  attach [--job] <JOB_ID>      Attach to a live Slurm job in <3s
  attach --pbs-job <JOB_ID>    Attach to a live PBS job (OpenPBS / PBS Pro / Torque)
  defset <$name> <expr>        Define named process set (e.g. `defset $workers $all - [7]`)
  viewset [$name] | sets       Show built-in ($all, $stopped, $running, $faulting) & user psets
  focus <expr> | focus node N  Focus a pset expression or Parallel Stack Tree node #N
  ranks | status               Show rank states and rank-grouped stop locations
  watch|rwatch|awatch [-l] <expr> [if <cond>]  Data watchpoint on the scoped ranks (`@[3] watch grid[10]`)
  break <loc> [if <cond>]      Plant breakpoint (`b main`, `b solver.f90:42 if rank == 7`)
  barrier <loc> [if <cond>]    Barrierpoint: hold arriving ranks until all of the scope arrive
  trace <loc> <e1>[, e2] [if]  Non-stopping tracepoint logging expressions (see `tracelog [n]`)
  info break | delete <id>     List or delete breakpoints
  continue (c) | interrupt     Resume focused ranks or pause running ranks
  reverse-continue (rc) | reverse-next (rn) | reverse-step (rs) | reverse-finish   (replay sessions)
  next (n) | step (s) | finish Source-level parallel stepping across focused ranks
  stree [depth] | bt           Display merged Parallel Stack Tree across focused ranks
  frame [N|user|<func>]        Select stack frame (#N, innermost user frame, or caller function)
  up [N] | down [N]            Move selected stack frame up (caller) or down (callee)
  why-diverged (diverged)      Find where call stacks diverge and diff variables across branches
  provenance (prov)            Calls whose results feed the stopped statement, with per-rank return values
  raise [off | <func> [if <c>]]  Stop at the first raise of an error handler (PetscError, LAMMPS Error::one/all, ...)
  diff-ranks <psetA> <psetB>   Compare frame location and local variables between two rank sets
  threads                      Per-rank thread mix (main / OpenMP / other / system)
  run --heap|--sanitizers ...  Launch with heap tracking and/or ASan/UBSan report capture
  run --msgq ...               Launch with the PMPI message-queue tracker (waits, unexpected msgs)
  start                        Run freshly launched ranks to the start of main (Fortran: the `program`)
  set start-at mpi-init|main|hold
                               where `run` leaves the ranks: right after MPI_Init (default),
                               at the start of main, or at the process entry (_start)
  job $a run <launcher..>      Start a named concurrent job; `job $a` switches, `job` lists
  compare $a $b <array args> [b:local=.. b:grid=..] [eps=1e-6] [steps=N] [at=<expr>]
                               Diff a decomposed array between two jobs (different rank counts ok)
  gpu [focus args]             GPU device focus per rank (dev/SM/warp/lane, block/thread, lane
                               mask); `gpu block (1,0,0) thread (5,0,0)` / rocgdb `gpu lane 3`
  array <expr> local=6x5 halo=1 grid=cart('g')|4x4 [type=f64 order=c|f where=$val>x slice=k sub=r0:r1[:s],c0:c1[:s] diff=<expr2> save=a.npy|csv view=heat|table|stats]
                               Stitch a block-decomposed array across ranks (halo stripped) into a heatmap/.npy
  comms [translate <c|world> <r>]  Communicators (names from MPI_Comm_set_name), Cartesian grids, RMA windows;
                               pset exprs: comm('ocean')[0..3], cart[*, 0], cart('grid')[1, 0..2]
  mqs (queues)                 MPI message queues: pending sends, posted receives, unexpected
  deadlock                     Wait-for graph over message queues; reports cycles, sets $deadlocked
  heap                         Per-rank live heap sparkline + single-rank leak detection
  sanitizers                   De-duplicated ASan/UBSan findings with rank sets
  set show-system-threads on   Include MPI/UCX/PMIx/CUDA helper threads in stack trees
  @[0-3].omp <cmd>             Thread-qualified scope: .main | .omp | .tN (GDB thread) for print, locals, bt
  print [/<fmt>] <expr> (p)    Rank-deduplicated eval (`/x`, `/X`, `/d`, `/u`, `/o`, `/t`, `/c`)
  assign <var> = <val>         Mutate a variable on scoped ranks (alias: `set-var`)
  display [<expr>]             Pin an expression to auto-evaluate on every stop (`undisplay <id|all>`)
  until <loc> (u)              Run to `<file:line|function>` via temporary breakpoint
  x[/N[f][u]] <addr_expr>      Raw memory viewer (formats: x d u f c t; units: b h w g)
  disas [N] (disassemble)      Disassemble N instructions (default 16) at `$pc`, collapsed by rank
  regs [filter] (info regs)    Cross-rank register view (highlights differing registers)
  stats <expr> (compare)       Cross-rank min/max/mean/sd, NaN/Inf ranks & sparkline (in-tree)
  outliers <expr>              Like stats, then define & focus $outliers (NaN/Inf/>3σ ranks)
  locals                       Rank-deduplicated local variables in current frame
  source [file:line] (list)    Show source lines with breakpoint (●) & stopped-rank (►N) badges
  detach | kill | quit (q)     Detach cleanly, terminate job, or exit mpidbg"
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_watch_commands() {
        use mpidbg_protocol::WatchAccess;
        let c = parse_debug_command("@[3] watch -l grid[10] if grid[10] > 5")
            .unwrap()
            .unwrap();
        assert_eq!(c.scope_pset.as_deref(), Some("[3]"));
        assert_eq!(
            c.cmd,
            DebugCommand::Watch {
                expr: "-l grid[10]".into(),
                condition: Some("grid[10] > 5".into()),
                access: WatchAccess::Write
            }
        );
        let r = parse_debug_command("rwatch x").unwrap().unwrap();
        assert!(matches!(
            r.cmd,
            DebugCommand::Watch {
                access: WatchAccess::Read,
                ..
            }
        ));
        assert!(parse_debug_command("awatch").is_err());
    }

    #[test]
    fn scope_tokens_keep_brackets_and_quotes_together() {
        let c = parse_debug_command("@cart[*, 0] bt").unwrap().unwrap();
        assert_eq!(c.scope_pset.as_deref(), Some("cart[*, 0]"));
        assert!(matches!(c.cmd, DebugCommand::StackTree { .. }));
        let c = parse_debug_command("@comm('ocean pac')[0..3] locals")
            .unwrap()
            .unwrap();
        assert_eq!(c.scope_pset.as_deref(), Some("comm('ocean pac')[0..3]"));
        assert_eq!(c.cmd, DebugCommand::Locals);
        let c = parse_debug_command("comms translate ocean 3")
            .unwrap()
            .unwrap();
        assert_eq!(
            c.cmd,
            DebugCommand::Comms {
                args: vec!["translate".into(), "ocean".into(), "3".into()]
            }
        );
    }

    #[test]
    fn trace_expressions_split_only_on_top_level_commas() {
        let c = parse_debug_command("trace halo.f90:42 u(2,1), field3(2,-2,3), label")
            .unwrap()
            .unwrap();
        assert_eq!(
            c.cmd,
            DebugCommand::Trace {
                location: "halo.f90:42".into(),
                exprs: vec!["u(2,1)".into(), "field3(2,-2,3)".into(), "label".into()],
                condition: None,
            }
        );
        assert_eq!(split_top_level_commas("f(a,b), 'x,y', z[1,2]").len(), 3);
    }

    #[test]
    fn parses_thread_qualified_scopes() {
        use mpidbg_protocol::ThreadSel;
        let a = parse_debug_command("@[0-3].omp print x").unwrap().unwrap();
        assert_eq!(
            (a.scope_pset.as_deref(), a.thread),
            (Some("[0-3]"), Some(ThreadSel::OpenMp))
        );
        let b = parse_debug_command("[2].t3 bt").unwrap().unwrap();
        assert_eq!(
            (b.scope_pset.as_deref(), b.thread),
            (Some("[2]"), Some(ThreadSel::Gdb(3)))
        );
        let c = parse_debug_command("@$workers.main locals")
            .unwrap()
            .unwrap();
        assert_eq!(
            (c.scope_pset.as_deref(), c.thread),
            (Some("$workers"), Some(ThreadSel::Main))
        );
        let d = parse_debug_command("@[1] print x").unwrap().unwrap();
        assert_eq!((d.scope_pset.as_deref(), d.thread), (Some("[1]"), None));
        assert!(parse_debug_command("@[0].omp continue").is_err());
    }

    #[test]
    fn parses_parallel_commands_and_scoped_prefixes() {
        assert!(parse_debug_command("   # comment line ").unwrap().is_none());
        assert!(parse_debug_command("   ").unwrap().is_none());

        let c1 = parse_debug_command("defset $workers $all - [7]")
            .unwrap()
            .unwrap();
        assert_eq!(
            c1,
            ScopedCommand {
                scope_pset: None,
                thread: None,
                cmd: DebugCommand::DefSet {
                    name: "$workers".into(),
                    expr: "$all - [7]".into(),
                }
            }
        );

        let c2 = parse_debug_command("[$outliers] print resid + 1")
            .unwrap()
            .unwrap();
        assert_eq!(c2.scope_pset.as_deref(), Some("$outliers"));
        assert_eq!(
            c2.cmd,
            DebugCommand::Print {
                expr: "resid + 1".into(),
                format: None,
            }
        );

        let c3 = parse_debug_command("b rank_outlier.c:30 if iter == 4")
            .unwrap()
            .unwrap();
        assert_eq!(
            c3.cmd,
            DebugCommand::Break {
                location: "rank_outlier.c:30".into(),
                condition: Some("iter == 4".into()),
                temporary: false,
            }
        );

        let c4 = parse_debug_command(":focus node #2").unwrap().unwrap();
        assert_eq!(c4.cmd, DebugCommand::FocusTreeNode { node_id: 2 });
    }

    #[test]
    fn collapses_identical_print_outputs_across_disjoint_rank_ranges() {
        let mut majority = RankSet::from_range(0, 6);
        majority.union_assign(&RankSet::from_range(8, 15));
        let outlier = RankSet::singleton(7);

        let formatted = format_eval_buckets(
            "iter",
            vec![
                (
                    outlier,
                    AggregatedPayload::EvalResult {
                        expr: "iter".into(),
                        value: "9".into(),
                    },
                ),
                (
                    majority,
                    AggregatedPayload::EvalResult {
                        expr: "iter".into(),
                        value: "10".into(),
                    },
                ),
            ],
        );
        assert_eq!(formatted, "[0-6, 8-15]: iter = 10\n[7]: iter = 9");
    }

    #[test]
    fn provenance_values_group_ranks_and_collapse_pointers() {
        let ev = |v: &str| AggregatedPayload::EvalResult {
            expr: "f(x)".into(),
            value: v.into(),
        };
        let one = |r: u32, v: &str| (RankSet::singleton(r), ev(v));
        // a NULL pointer on every rank, with or without the CLI type prefix
        let nulls = vec![
            one(1, "(const double *) 0x0"),
            one(2, "0x0"),
            one(3, "(const double *) 0x0"),
        ];
        assert_eq!(compact_eval_values(nulls).unwrap(), "NULL on [1-3]");
        // different addresses are the same fact; an implausible one is not; ordered by first rank
        let mixed = vec![
            one(0, "(int *) 0x7ffd1000"),
            one(1, "0x7ffd2000"),
            one(2, "0x7e1"),
            one(3, "0x0"),
        ];
        assert_eq!(
            compact_eval_values(mixed).unwrap(),
            "non-NULL on [0-1], invalid pointer 0x7e1 on [2], NULL on [3]"
        );
        assert_eq!(
            normalize_provenance_value("0x601040 \"hello\""),
            "non-NULL \"hello\""
        );
        let ints = vec![one(3, "9"), one(1, "8"), one(2, "8")];
        assert_eq!(compact_eval_values(ints).unwrap(), "8 on [1-2], 9 on [3]");
        // ranks that could not evaluate are skipped; none at all gives nothing
        let errs = vec![(
            RankSet::singleton(1),
            AggregatedPayload::Error {
                message: "Cannot call inlined function".into(),
            },
        )];
        assert_eq!(compact_eval_values(errs), None);
    }

    #[test]
    fn parses_frame_and_divergence_commands() {
        use mpidbg_protocol::FrameSelector;
        assert_eq!(
            parse_debug_command("frame").unwrap().unwrap().cmd,
            DebugCommand::SelectFrame {
                selector: FrameSelector::Current
            }
        );
        assert_eq!(
            parse_debug_command("frame user").unwrap().unwrap().cmd,
            DebugCommand::SelectFrame {
                selector: FrameSelector::InnermostUser
            }
        );
        assert_eq!(
            parse_debug_command("frame #3").unwrap().unwrap().cmd,
            DebugCommand::SelectFrame {
                selector: FrameSelector::Level(3)
            }
        );
        assert_eq!(
            parse_debug_command("frame solve_step")
                .unwrap()
                .unwrap()
                .cmd,
            DebugCommand::SelectFrame {
                selector: FrameSelector::Function("solve_step".into())
            }
        );
        assert_eq!(
            parse_debug_command("up").unwrap().unwrap().cmd,
            DebugCommand::SelectFrame {
                selector: FrameSelector::Relative(1)
            }
        );
        assert_eq!(
            parse_debug_command("down 2").unwrap().unwrap().cmd,
            DebugCommand::SelectFrame {
                selector: FrameSelector::Relative(-2)
            }
        );
        assert_eq!(
            parse_debug_command("why-diverged").unwrap().unwrap().cmd,
            DebugCommand::WhyDiverged { json: false }
        );
        assert_eq!(
            parse_debug_command("why-diverged --json")
                .unwrap()
                .unwrap()
                .cmd,
            DebugCommand::WhyDiverged { json: true }
        );
        assert!(parse_debug_command("why-diverged --bogus").is_err());
        assert_eq!(
            parse_debug_command("provenance").unwrap().unwrap().cmd,
            DebugCommand::Provenance
        );
        assert_eq!(
            parse_debug_command("raise PetscError if p == 1")
                .unwrap()
                .unwrap()
                .cmd,
            DebugCommand::Raise {
                arg: "PetscError if p == 1".into()
            }
        );
        let scoped = parse_debug_command("[$faulting] prov").unwrap().unwrap();
        assert_eq!(scoped.cmd, DebugCommand::Provenance);
        assert_eq!(scoped.scope_pset.as_deref(), Some("$faulting"));
        assert_eq!(
            parse_debug_command("diff-ranks [0-2] [3]")
                .unwrap()
                .unwrap()
                .cmd,
            DebugCommand::DiffRanks {
                pset_a: "[0-2]".into(),
                pset_b: "[3]".into()
            }
        );
    }
    #[test]
    fn init_frames_and_post_init_mpi_calls_are_told_apart() {
        for f in [
            "MPI_Init",
            "PMPI_Init",
            "MPI_Init_thread",
            "mpi_init_",
            "MPI_Init_f08",
            "ompi_mpi_init",
            "ompi_init_f",
            "MPIR_Init_thread",
        ] {
            assert!(is_mpi_init_frame(f), "{f} is start-up");
            assert!(!is_mpi_after_init_frame(f), "{f} is not post-init");
        }
        for f in [
            "MPI_Barrier",
            "PMPI_Recv",
            "mpi_allreduce_",
            "MPI_Finalize",
            "MPI_Waitall",
            "__mpi_f08_MOD_mpi_barrier_f08",
        ] {
            assert!(!is_mpi_init_frame(f), "{f} is not start-up");
        }
        for f in [
            "MPI_Barrier",
            "PMPI_Recv",
            "mpi_allreduce_",
            "MPI_Finalize",
            "MPI_Waitall",
        ] {
            assert!(is_mpi_after_init_frame(f), "{f} needs a completed MPI_Init");
        }
        // Calls that are legal before MPI_Init, user code and system frames prove nothing.
        for f in [
            "MPI_Initialized",
            "MPI_Finalized",
            "MPI_Get_version",
            "MPI_Get_library_version",
            "main",
            "sleep",
            "sched_yield",
            "ompi_comm_init",
            "opal_progress",
        ] {
            assert!(!is_mpi_after_init_frame(f), "{f} proves nothing");
        }
    }

    fn frame(level: u32, func: &str) -> mpidbg_protocol::StackFrameWire {
        mpidbg_protocol::StackFrameWire {
            level,
            addr: 0x1000 + u64::from(level),
            func: func.into(),
            file: None,
            fullname: None,
            line: None,
        }
    }

    #[test]
    fn start_up_probe_needs_a_post_init_mpi_call_and_no_rank_in_init() {
        // Leaf-to-root frames, as the daemons report them.
        let stacks: [(&[u32], &[&str]); 3] = [
            (&[0, 1], &["sched_yield", "MPI_Barrier", "main"]),
            (&[2], &["opal_progress", "PMPI_Recv", "main"]),
            (&[3], &["nanosleep", "sleep", "main"]),
        ];
        let mut tree = ParallelStackTree::new();
        for (ranks, funcs) in stacks {
            let frames: Vec<_> = funcs
                .iter()
                .enumerate()
                .map(|(i, f)| frame(i as u32, f))
                .collect();
            tree.insert_trace(&RankSet::from_iter(ranks.iter().copied()), &frames);
        }
        assert_eq!(format_rank_ranges(&ranks_in_mpi_after_init(&tree)), "[0-2]");
        assert!(ranks_in_mpi_init(&tree).is_empty());
        // Rank 3 is only slow to reach MPI_Init: it is not evidence either way.
        let mut slow = ParallelStackTree::new();
        slow.insert_trace(
            &RankSet::from_iter([3]),
            &[frame(0, "nanosleep"), frame(1, "sleep"), frame(2, "main")],
        );
        assert!(ranks_in_mpi_after_init(&slow).is_empty());
        // A rank still inside MPI_Init blocks the conclusion even when others are past it.
        let mut mixed = tree.clone();
        mixed.insert_trace(
            &RankSet::from_iter([4]),
            &[
                frame(0, "ucp_worker_progress"),
                frame(1, "PMPI_Init"),
                frame(2, "MPI_Init"),
                frame(3, "main"),
            ],
        );
        assert_eq!(format_rank_ranges(&ranks_in_mpi_init(&mixed)), "[4]");
    }

    #[test]
    fn divergent_globals_drop_rank_ids_and_list_fewest_values_first() {
        let rs = |a: u32, b: u32| RankSet::from_iter(a..=b);
        let cv = |name: &str, buckets: Vec<(RankSet, &str)>| CollapsedVar {
            name: name.into(),
            var_type: None,
            is_arg: false,
            buckets: buckets
                .into_iter()
                .map(|(r, v)| (r, v.to_string()))
                .collect(),
        };
        let vars = vec![
            cv(
                "my_pe",
                vec![
                    (rs(0, 0), "0"),
                    (rs(1, 1), "1"),
                    (rs(2, 2), "2"),
                    (rs(3, 3), "3"),
                ],
            ),
            cv("num_active", vec![(rs(0, 0), "20"), (rs(1, 3), "6")]),
            cv("cur_max_level", vec![(rs(0, 0), "1"), (rs(1, 3), "0")]),
            cv(
                "seed",
                vec![
                    (rs(0, 0), "11"),
                    (rs(1, 1), "12"),
                    (rs(2, 2), "13"),
                    (rs(3, 3), "17"),
                    (rs(4, 4), "9"),
                ],
            ),
            cv("num_pes", vec![(rs(0, 3), "4")]),
        ];
        let out = format_divergent_globals(&vars, 10);
        assert_eq!(
            out,
            vec![
                "  Divergent Globals (program variables that differ across ranks):",
                "    cur_max_level: [0]=1 [1-3]=0",
                "    num_active: [0]=20 [1-3]=6",
                "    seed: [0]=11 [1]=12 [2]=13 ... (5 distinct values)",
            ]
        );
        let capped = format_divergent_globals(&vars, 1);
        assert_eq!(capped.last().unwrap(), "    (+2 more)");
        assert!(
            format_divergent_globals(&vars[4..], 10).is_empty(),
            "uniform globals print nothing"
        );
    }

    #[test]
    fn address_only_variables_collapse_into_one_line() {
        let var = |name: &str, vals: &[(u32, &str)]| CollapsedVar {
            name: name.into(),
            var_type: None,
            is_arg: false,
            buckets: vals
                .iter()
                .map(|(r, v)| (RankSet::singleton(*r), (*v).to_string()))
                .collect(),
        };
        let vars = vec![
            var("buf", &[(0, "0x1df0140"), (1, "0x22f8800")]),
            var("n", &[(0, "250"), (1, "251")]),
            var("comm", &[(0, "0x6028c0 <ompi_mpi_comm_world>"), (1, "0x1")]),
        ];
        let mut out = Vec::new();
        push_divergent_vars(&mut out, &vars);
        assert!(out.iter().any(|l| l.contains("[0]: n = 250")));
        assert!(!out.iter().any(|l| l.contains("0x1df0140")));
        assert!(out.last().unwrap().contains("buf"));
        assert!(is_address_value("0x7ffc7c56c5d0") && !is_address_value("250"));
    }

    #[tokio::test]
    async fn bug022_shutdown_policy_never_inverts_attached_vs_launched() {
        use crate::tree::{ExecuteFuture, LocalCommandHandler, TreeCoordinator, TreeNodeAgent};
        use std::sync::Mutex;

        struct RecordShutdown(Arc<Mutex<Vec<bool>>>);
        impl LocalCommandHandler for RecordShutdown {
            fn execute(&self, target_ranks: RankSet, cmd: DownstreamCmd) -> ExecuteFuture {
                let rec = Arc::clone(&self.0);
                Box::pin(async move {
                    if let DownstreamCmd::Shutdown { detach_cleanly } = cmd {
                        rec.lock().unwrap().push(detach_cleanly);
                    }
                    vec![(target_ranks, AggregatedPayload::Ack)]
                })
            }
        }

        async fn make_session(
            attached: bool,
        ) -> (Arc<SessionController>, TreeNodeAgent, Arc<Mutex<Vec<bool>>>) {
            let coord = Arc::new(
                TreeCoordinator::bind("127.0.0.1:0", TreeConfig::default())
                    .await
                    .unwrap(),
            );
            let log = Arc::new(Mutex::new(Vec::new()));
            let agent = TreeNodeAgent::connect(
                coord.listen_addr(),
                "127.0.0.1",
                "test-node".into(),
                RankSet::from_range(0, 1),
                Duration::from_millis(5),
                coord.auth_token(),
                Arc::new(RecordShutdown(Arc::clone(&log))),
            )
            .await
            .unwrap();
            coord
                .wait_for_ranks(&RankSet::from_range(0, 1), Duration::from_secs(2))
                .await
                .unwrap();
            (
                Arc::new(SessionController::from_test_coord(coord, attached)),
                agent,
                log,
            )
        }

        // 1. Replacing an attached session via `run` must detach cleanly (never kill it).
        let (attached_sess, attached_agent, attached_log) = make_session(true).await;
        let mut engine = CommandEngine::new(Some(attached_sess));
        // The replacement launch itself fails (nonexistent binary), AFTER shutting down `prev`.
        let _ = engine
            .execute_line("run /nonexistent/mpidbg_bug022_bin")
            .await;
        assert_eq!(*attached_log.lock().unwrap(), vec![true]);
        attached_agent.shutdown();

        // 2. Replacing a launched session via `run` must terminate it (detach_cleanly == false).
        let (launched_sess, launched_agent, launched_log) = make_session(false).await;
        let mut engine = CommandEngine::new(Some(launched_sess));
        let _ = engine
            .execute_line("run /nonexistent/mpidbg_bug022_bin")
            .await;
        assert_eq!(*launched_log.lock().unwrap(), vec![false]);
        launched_agent.shutdown();

        // 3. `shutdown_all` with a secondary named job respects each job's own attached/launched mode.
        let (active_sess, active_agent, active_log) = make_session(false).await;
        let (other_attached, other_agent, other_log) = make_session(true).await;
        let (other_launched, other_l_agent, other_l_log) = make_session(false).await;
        let mut engine = CommandEngine::new(Some(active_sess));
        engine.jobs.insert("$a".into(), other_attached);
        engine.jobs.insert("$b".into(), other_launched);
        engine.shutdown_all().await;
        assert_eq!(*active_log.lock().unwrap(), vec![false]);
        assert_eq!(*other_log.lock().unwrap(), vec![true]);
        assert_eq!(*other_l_log.lock().unwrap(), vec![false]);
        active_agent.shutdown();
        other_agent.shutdown();
        other_l_agent.shutdown();
    }

    #[test]
    fn wi089_select_branch_and_tree_representatives_caps_large_jobs() {
        let mut tree = ParallelStackTree::new();
        let f = |level: u32, func: &str, file: &str, line: u32| StackFrameWire {
            level,
            addr: line as u64,
            func: func.into(),
            file: Some(file.into()),
            fullname: None,
            line: Some(line),
        };
        // 512 ranks: [0-510] in MPI_Allreduce, [511] in boundary_loop
        tree.insert_trace(
            &RankSet::from_range(0, 510),
            &[
                f(0, "MPI_Allreduce", "ompi.c", 10),
                f(1, "step", "solver.c", 42),
                f(2, "main", "solver.c", 10),
            ],
        );
        tree.insert_trace(
            &RankSet::singleton(511),
            &[
                f(0, "boundary_loop", "bc.c", 88),
                f(1, "step", "solver.c", 38),
                f(2, "main", "solver.c", 10),
            ],
        );
        let all = RankSet::from_range(0, 511);
        let divs = tree.find_divergence_points();
        let dp = divs
            .iter()
            .find(|d| d.func == "step")
            .expect("step divergence");
        let reps = select_branch_representatives(dp, &all, &RankSet::empty(), 2);
        // [0, 510] from branch 1 + [511] from branch 2 = 3 ranks instead of 512!
        assert_eq!(reps.len(), 3);
        assert!(reps.contains(0) && reps.contains(510) && reps.contains(511));

        let leaf_reps = select_tree_representatives(&tree, &all, &RankSet::singleton(42), 2, 16);
        assert_eq!(leaf_reps.len(), 4);
        assert!(
            leaf_reps.contains(0)
                && leaf_reps.contains(510)
                && leaf_reps.contains(511)
                && leaf_reps.contains(42)
        );
    }

    #[test]
    fn wi064_folds_entry_values_into_optimized_out_vars_and_counts_fraction() {
        let vars = vec![
            CollapsedVar {
                name: "n".into(),
                var_type: Some("int".into()),
                is_arg: true,
                buckets: vec![(RankSet::from_range(0, 3), "<optimized out>".into())],
            },
            CollapsedVar {
                name: "n@entry".into(),
                var_type: Some("int".into()),
                is_arg: true,
                buckets: vec![
                    (RankSet::from_range(0, 2), "64".into()),
                    (RankSet::singleton(3), "0".into()),
                ],
            },
            CollapsedVar {
                name: "tmp".into(),
                var_type: Some("double".into()),
                is_arg: false,
                buckets: vec![(RankSet::from_range(0, 3), "<optimized out>".into())],
            },
            CollapsedVar {
                name: "rank".into(),
                var_type: Some("int".into()),
                is_arg: false,
                buckets: vec![(RankSet::singleton(0), "0".into())],
            },
        ];
        let folded = fold_entry_vars(vars);
        assert_eq!(folded.len(), 3, "redundant n@entry row dropped once folded");
        let n = folded.iter().find(|v| v.name == "n").unwrap();
        assert_eq!(n.buckets.len(), 2);
        assert!(n.buckets.iter().any(|(_, v)| v == "64 (at entry)"));
        assert!(n.buckets.iter().any(|(_, v)| v == "0 (at entry)"));
        assert_eq!(optimized_out_counts(&folded), (1, 3));
    }

    #[test]
    fn an_entry_recovered_value_that_matches_the_plain_value_is_not_a_divergence() {
        let var = |buckets: Vec<(RankSet, String)>| CollapsedVar {
            name: "n".into(),
            var_type: Some("int".into()),
            is_arg: true,
            buckets,
        };
        // 7 on ranks 0-1, and 7 recovered from the entry registers on rank 2: they agree
        assert!(!var_is_divergent(&var(vec![
            (RankSet::from_range(0, 1), "7".into()),
            (RankSet::singleton(2), "7 (at entry)".into()),
        ])));
        // a different value is still a divergence, entry-recovered or not
        assert!(var_is_divergent(&var(vec![
            (RankSet::from_range(0, 1), "7".into()),
            (RankSet::singleton(2), "8 (at entry)".into()),
        ])));
        assert!(var_is_divergent(&var(vec![
            (RankSet::singleton(0), "7".into()),
            (RankSet::singleton(1), "8".into()),
        ])));
        assert!(!var_is_divergent(&var(vec![(
            RankSet::from_range(0, 3),
            "7".into()
        )])));
    }

    #[test]
    fn wi071_collapses_unreadable_gdb_variables_into_single_note() {
        let vars = vec![
            CollapsedVar {
                name: "bad_wide".into(),
                var_type: Some("__int128".into()),
                is_arg: false,
                buckets: vec![
                    (
                        RankSet::from_range(0, 2),
                        "<error reading variable: Value cannot be represented as integer of 8 bytes>".into(),
                    ),
                    (
                        RankSet::singleton(3),
                        "Value cannot be represented as integer of 8 bytes".into(),
                    ),
                ],
            },
            CollapsedVar {
                name: "corrupt_dwarf".into(),
                var_type: None,
                is_arg: false,
                buckets: vec![(
                    RankSet::from_range(0, 3),
                    "<error reading variable corrupt_dwarf: Cannot access memory at address 0x0>".into(),
                )],
            },
            CollapsedVar {
                name: "ok_var".into(),
                var_type: Some("int".into()),
                is_arg: false,
                buckets: vec![
                    (RankSet::from_range(0, 2), "10".into()),
                    (RankSet::singleton(3), "20".into()),
                ],
            },
        ];
        let folded = fold_entry_vars(vars);
        let (readable, unreadable) = partition_unreadable_vars(folded);
        assert_eq!(unreadable, vec!["bad_wide", "corrupt_dwarf"]);
        assert_eq!(readable.len(), 1);
        assert_eq!(readable[0].name, "ok_var");
    }

    #[test]
    fn bug026_split_launch_flags_rejects_invalid_and_missing_values() {
        let s = |xs: &[&str]| xs.iter().map(|v| v.to_string()).collect::<Vec<_>>();
        assert!(split_launch_flags(&s(&["--heap-check", "thorogh", "mpirun"])).is_err());
        assert!(split_launch_flags(&s(&["--heap-check=thorogh", "mpirun"])).is_err());
        assert!(split_launch_flags(&s(&["--heap-check"])).is_err());
        assert!(split_launch_flags(&s(&["--heap-suppress"])).is_err());
        assert!(split_launch_flags(&s(&["--heap-suppress=file:no_such_file_xyz"])).is_err());
        assert!(split_launch_flags(&s(&["--gpu-memcheck=bogus", "mpirun"])).is_err());
        assert!(split_launch_flags(&s(&["--mem-threshold=not_a_limit", "mpirun"])).is_err());

        let (opts, rest) =
            split_launch_flags(&s(&["--heap-check", "fast", "--", "mpirun", "./app"])).unwrap();
        assert!(opts.heap);
        assert_eq!(opts.heap_check.as_deref(), Some("fast"));
        assert_eq!(rest, s(&["mpirun", "./app"]));
    }

    #[test]
    fn parses_assign_display_until_examine_and_print_formats() {
        let a = parse_debug_command("@[1] assign arr[i == 0] = x + 1")
            .unwrap()
            .unwrap();
        assert_eq!(a.scope_pset.as_deref(), Some("[1]"));
        assert_eq!(
            a.cmd,
            DebugCommand::Assign {
                lhs: "arr[i == 0]".into(),
                rhs: "x + 1".into(),
            }
        );
        assert!(parse_debug_command("assign foo == 1").is_err());

        let d = parse_debug_command("display u[0]").unwrap().unwrap();
        assert_eq!(
            d.cmd,
            DebugCommand::Display {
                expr: Some("u[0]".into())
            }
        );
        assert_eq!(
            parse_debug_command("display").unwrap().unwrap().cmd,
            DebugCommand::Display { expr: None }
        );
        assert_eq!(
            parse_debug_command("undisplay all").unwrap().unwrap().cmd,
            DebugCommand::Undisplay {
                target: "all".into()
            }
        );

        let u = parse_debug_command("until solver.c:42").unwrap().unwrap();
        assert_eq!(
            u.cmd,
            DebugCommand::Until {
                location: "solver.c:42".into()
            }
        );

        let px = parse_debug_command("p/x mask").unwrap().unwrap();
        assert_eq!(
            px.cmd,
            DebugCommand::Print {
                expr: "mask".into(),
                format: Some('x'),
            }
        );
        let pt = parse_debug_command("print /t flags").unwrap().unwrap();
        assert_eq!(
            pt.cmd,
            DebugCommand::Print {
                expr: "flags".into(),
                format: Some('t'),
            }
        );
        assert!(parse_debug_command("print /z flags").is_err());

        let ex = parse_debug_command("x/16gx buf").unwrap().unwrap();
        assert_eq!(
            ex.cmd,
            DebugCommand::Examine {
                count: 16,
                format: ExamineFormat::Hex,
                unit: ExamineUnit::Giant,
                expr: "buf".into(),
            }
        );
        let ex2 = parse_debug_command("examine /4f vals").unwrap().unwrap();
        assert_eq!(
            ex2.cmd,
            DebugCommand::Examine {
                count: 4,
                format: ExamineFormat::Float,
                unit: ExamineUnit::Word,
                expr: "vals".into(),
            }
        );
    }

    #[test]
    fn formats_print_specs_and_examined_bytes() {
        assert_eq!(inspect::format_value_with_spec("255", 'x'), "0xff");
        assert_eq!(inspect::format_value_with_spec("255", 'X'), "0xFF");
        assert_eq!(inspect::format_value_with_spec("10", 't'), "0b1010");
        assert_eq!(inspect::format_value_with_spec("65", 'c'), "65 'A'");
        assert_eq!(inspect::format_value_with_spec("0xff", 'd'), "255");
        assert_eq!(inspect::format_value_with_spec("{a = 1}", 'x'), "{a = 1}");

        let bytes = [1u32, 2, 0xdead_beef, 4]
            .into_iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>();
        let hex = inspect::format_examined_bytes(&bytes, 4, ExamineFormat::Hex, ExamineUnit::Word);
        assert_eq!(
            hex,
            "  +0000: 0x00000001  0x00000002  0xdeadbeef  0x00000004"
        );
        let dec =
            inspect::format_examined_bytes(&bytes, 2, ExamineFormat::Signed, ExamineUnit::Word);
        assert_eq!(dec, "  +0000: 1  2");
    }

    #[test]
    fn parses_and_formats_disas_and_regs() {
        assert_eq!(
            parse_debug_command("disas").unwrap().unwrap().cmd,
            DebugCommand::Disassemble { count: 16 }
        );
        assert_eq!(
            parse_debug_command("disassemble 24").unwrap().unwrap().cmd,
            DebugCommand::Disassemble { count: 24 }
        );
        assert!(parse_debug_command("disas 0").is_err());
        assert_eq!(
            parse_debug_command("regs").unwrap().unwrap().cmd,
            DebugCommand::Registers { filter: None }
        );
        assert_eq!(
            parse_debug_command("regs sp").unwrap().unwrap().cmd,
            DebugCommand::Registers {
                filter: Some("sp".into())
            }
        );
        assert_eq!(
            parse_debug_command("info regs rip").unwrap().unwrap().cmd,
            DebugCommand::Registers {
                filter: Some("rip".into())
            }
        );

        let dis = inspect::format_disassembly_buckets(vec![
            (
                RankSet::from_range(0, 1),
                AggregatedPayload::Disassembly {
                    lines: vec!["=> 0x100: nop".into()],
                },
            ),
            (
                RankSet::singleton(2),
                AggregatedPayload::Disassembly {
                    lines: vec!["=> 0x104: ret".into()],
                },
            ),
        ]);
        assert!(dis.contains("[0-1]:\n  => 0x100: nop"), "{dis}");
        assert!(dis.contains("[2]:\n  => 0x104: ret"), "{dis}");

        let regs = inspect::format_registers_buckets(
            vec![
                (
                    RankSet::from_range(0, 1),
                    AggregatedPayload::Registers {
                        regs: vec![
                            ("rax".into(), "0x0 0".into()),
                            ("rsp".into(), "0x1000 0x1000".into()),
                        ],
                    },
                ),
                (
                    RankSet::singleton(2),
                    AggregatedPayload::Registers {
                        regs: vec![
                            ("rax".into(), "0x1 1".into()),
                            ("rsp".into(), "0x1000 0x1000".into()),
                        ],
                    },
                ),
            ],
            None,
        );
        assert!(regs.contains("rax      (differs):"), "{regs}");
        assert!(regs.contains("    [0-1]: 0x0 0"), "{regs}");
        assert!(regs.contains("    [2]: 0x1 1"), "{regs}");
        assert!(regs.contains("rsp      = 0x1000 0x1000  [0-2]"), "{regs}");

        let filtered = inspect::format_registers_buckets(
            vec![(
                RankSet::singleton(0),
                AggregatedPayload::Registers {
                    regs: vec![
                        ("rax".into(), "0x0 0".into()),
                        ("rsp".into(), "0x1000 0x1000".into()),
                    ],
                },
            )],
            Some("SP"),
        );
        assert!(!filtered.contains("rax") && filtered.contains("rsp"));
    }
}
