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

/// Parsed parallel debugger command AST.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DebugCommand {
    Help,
    Run {
        argv: Vec<String>,
    },
    /// Run freshly launched ranks from the startup hold to the program entry (`main` / Fortran `program`).
    Start,
    Attach {
        job_id: u64,
    },
    /// Attach to a PBS job (OpenPBS / PBS Professional / Torque): `attach --pbs-job <ID>`.
    AttachPbs {
        job_id: String,
    },
    DefSet {
        name: String,
        expr: String,
    },
    ViewSet {
        name: Option<String>,
    },
    Focus {
        expr: String,
    },
    FocusTreeNode {
        node_id: usize,
    },
    Break {
        location: String,
        condition: Option<String>,
        temporary: bool,
    },
    /// Barrierpoint (`WI-012`): hold arriving ranks until every member of the scope arrives.
    Barrier {
        location: String,
        condition: Option<String>,
    },
    /// Non-stopping tracepoint logging `exprs` at `location` (`WI-012`).
    Trace {
        location: String,
        exprs: Vec<String>,
        condition: Option<String>,
    },
    /// Show the most recent rank-aggregated tracepoint snapshots.
    TraceLog {
        limit: usize,
    },
    /// Per-rank thread composition (main / OpenMP / other / system) (`WI-016`).
    Threads,
    /// Per-rank heap usage + single-rank leak anomaly (`WI-018`, `WI-077`, `WI-082`, `run --heap`).
    Heap {
        /// When true (`heap sites`), show cross-rank allocation sites & call chains.
        sites: bool,
        /// When true (`heap gpu`), show per-device GPU allocation summary & host sites (`WI-082`).
        gpu: bool,
    },
    /// Arm or disarm the per-node pre-OOM memory threshold (`mem-threshold 85%|512M|off`, `WI-081`).
    MemThreshold {
        spec: String,
    },
    /// Classify a pointer expression across all scoped ranks (`ptrinfo <expr>`, `WI-080`).
    PtrInfo {
        expr: String,
    },
    /// De-duplicated ASan/UBSan findings with rank bitmaps (`WI-018`, `run --sanitizers`).
    Sanitizers,
    /// Manage heap error & leak suppression rules (`heap suppress add|list|clear|save`, `WI-084`).
    HeapSuppress {
        args: String,
    },
    /// Manage custom allocator names credited to callers (`heap custom-alloc add|list|clear`, `WI-083`).
    HeapCustomAlloc {
        args: String,
    },
    /// Dynamically inject `libmpidbg_heap_tracker.so` into running/attached ranks (`heap enable [spec]`, `WI-085`).
    HeapEnable {
        check_spec: Option<String>,
    },
    /// GPU device focus per rank; with args, switch focus first (`gpu block (1,0,0) thread (5,0,0)`,
    /// rocgdb `gpu lane 3`) (`WI-015`).
    Gpu {
        args: String,
    },
    /// Per-rank MPI message queues (`WI-011`): pending sends, posted receives, unexpected.
    MessageQueues,
    /// Wait-for-graph deadlock detection over the message queues (`WI-011`).
    Deadlock,
    /// Stitch a block-decomposed array across ranks into a heatmap / `.npy` (`WI-019`).
    Array {
        args: String,
    },
    /// Named concurrent jobs (`WI-020`): `job` lists, `job $a` switches, `job $a run <launcher...>` starts one.
    Job {
        name: Option<String>,
        argv: Vec<String>,
    },
    /// `compare $a $b <array-args> [b:key=val ...] [eps=1e-6] [steps=N] [at=<expr>]` (`WI-020`).
    Compare {
        args: String,
    },
    /// Data watchpoint on every scoped rank (`watch|rwatch|awatch [-l] <expr> [if <cond>]`) (`WI-028`).
    Watch {
        expr: String,
        condition: Option<String>,
        access: mpidbg_protocol::WatchAccess,
    },
    /// Communicators, Cartesian grids, RMA windows; `translate <comm|world> <rank>` (`WI-017`).
    Comms {
        args: Vec<String>,
    },
    /// `set <option> <value>` (e.g. `set show-system-threads on`).
    SetOption {
        name: String,
        value: String,
    },
    InfoBreak,
    DeleteBreak {
        id: u32,
    },
    Continue,
    Interrupt,
    Next,
    Step,
    Finish,
    /// `reverse-continue|reverse-next|reverse-step|reverse-finish` on a replay session (`WI-022`).
    Reverse {
        kind: mpidbg_protocol::ReverseKind,
    },
    Wait {
        timeout_secs: u64,
    },
    StackTree {
        max_depth: u32,
    },
    Print {
        expr: String,
    },
    /// Cross-rank statistics + sparkline (`stats x`, `compare x`).
    Stats {
        expr: String,
    },
    /// Statistics, then define and focus `$outliers` (NaN/Inf/>3 sigma ranks).
    Outliers {
        expr: String,
    },
    Locals,
    /// Select or inspect stack frame across scoped ranks (`frame [N|user|<func>]`, `up [N]`, `down [N]`) (`WI-031`).
    SelectFrame {
        selector: mpidbg_protocol::FrameSelector,
    },
    /// Automated rank call-stack and variable divergence analysis (`why-diverged`) (`WI-032`).
    WhyDiverged,
    /// The calls whose results feed the statement the focused ranks are stopped at, with per-rank values (`WI-061`).
    Provenance,
    /// Arm breakpoints on the functions that raise errors (`raise`, `raise <func> [if <cond>]`, `raise off`) (`WI-073`).
    Raise {
        arg: String,
    },
    /// Side-by-side frame and local variable comparison between two process sets (`diff-ranks <psetA> <psetB>`) (`WI-032`).
    DiffRanks {
        pset_a: String,
        pset_b: String,
    },
    Ranks,
    Source {
        spec: Option<String>,
    },
    Detach,
    Kill,
    Quit,
}

/// Optional temporary `pset` scope prefix (`@$outliers print x` or `[$workers] bt`) + `DebugCommand`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScopedCommand {
    pub scope_pset: Option<String>,
    /// Thread qualifier on the scope (`@[0-3].omp print x`, `[2].t3 bt`) (`WI-027`).
    pub thread: Option<mpidbg_protocol::ThreadSel>,
    pub cmd: DebugCommand,
}

/// Splits a command string into shell-quoted tokens.
pub fn split_command_words(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut chars = line.chars().peekable();

    while let Some(ch) = chars.next() {
        if ch == '\'' && !in_double {
            in_single = !in_single;
        } else if ch == '"' && !in_single {
            in_double = !in_double;
        } else if ch == '\\' && !in_single {
            if let Some(nxt) = chars.next() {
                cur.push(nxt);
            }
        } else if ch.is_whitespace() && !in_single && !in_double {
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
        } else {
            cur.push(ch);
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// Splits `@<scope> <rest>` at the first whitespace outside brackets, parentheses and quotes, so
/// `@cart[*, 0] bt` and `@comm('ocean')[0..3] print x` keep their scope intact.
fn split_scope_token(s: &str) -> Option<(&str, &str)> {
    let (mut depth, mut quote) = (0i32, None::<char>);
    for (i, ch) in s.char_indices() {
        match (quote, ch) {
            (Some(q), c) if c == q => quote = None,
            (Some(_), _) => {}
            (None, '\'' | '"') => quote = Some(ch),
            (None, '(' | '[' | '{') => depth += 1,
            (None, ')' | ']' | '}') => depth -= 1,
            (None, c) if c.is_whitespace() && depth <= 0 => return Some((&s[..i], &s[i..])),
            _ => {}
        }
    }
    None
}

/// Parses a single line into an optional `ScopedCommand` (`None` for comments / blank lines).
pub fn parse_debug_command(raw_line: &str) -> Result<Option<ScopedCommand>> {
    let mut trimmed = raw_line.trim();
    if trimmed.is_empty() || trimmed.starts_with('#') {
        return Ok(None);
    }

    // Optional leading `:` (for TUI `:cmd` prompt compatibility)
    if let Some(rest) = trimmed.strip_prefix(':') {
        trimmed = rest.trim();
        if trimmed.is_empty() {
            return Ok(None);
        }
    }

    // Optional scope prefix: `@$workers <cmd>` or `[0-3] <cmd>`
    let mut scope_pset: Option<String> = None;
    let mut thread = None;
    if let Some(after_at) = trimmed.strip_prefix('@') {
        if let Some((scope_tok, rem)) = split_scope_token(after_at) {
            scope_pset = Some(scope_tok.trim().to_string());
            trimmed = rem.trim();
        }
    } else if trimmed.starts_with('[') {
        if let Some(close_idx) = trimmed.find(']') {
            let inner = trimmed[1..close_idx].trim();
            let mut rem = trimmed[close_idx + 1..].trim();
            // `[0-3].omp <cmd>`: thread qualifier directly after the closing bracket.
            if let Some(q) = rem.strip_prefix('.') {
                let (word, after) = q.split_once(char::is_whitespace).unwrap_or((q, ""));
                if let Some(sel) = mpidbg_protocol::ThreadSel::parse(word) {
                    thread = Some(sel);
                    rem = after.trim();
                }
            }
            if !rem.is_empty() {
                if inner.starts_with('$') {
                    scope_pset = Some(inner.to_string());
                } else {
                    scope_pset = Some(trimmed[..=close_idx].to_string());
                }
                trimmed = rem;
            }
        }
    }

    let (verb_raw, rest_raw) = match trimmed.split_once(char::is_whitespace) {
        Some((v, r)) => (v, r.trim()),
        None => (trimmed, ""),
    };
    let verb = verb_raw.to_ascii_lowercase();

    let cmd = match verb.as_str() {
        "help" | "h" | "?" => DebugCommand::Help,
        "run" | "r" => {
            let mut argv = split_command_words(rest_raw);
            if argv.first().map(|s| s.as_str()) == Some("--") {
                argv.remove(0);
            }
            if argv.is_empty() {
                bail!("Usage: run <mpirun|srun> [args...] <program>");
            }
            DebugCommand::Run { argv }
        }
        "start" => DebugCommand::Start,
        "attach" => {
            let words = split_command_words(rest_raw);
            let pbs_id = if words.len() == 2 && words[0] == "--pbs-job" {
                Some(words[1].clone())
            } else if words.len() == 1 {
                words[0].strip_prefix("--pbs-job=").map(str::to_string)
            } else {
                None
            };
            if let Some(job_id) = pbs_id {
                DebugCommand::AttachPbs { job_id }
            } else {
                let job_str = if words.len() == 2 && words[0] == "--job" {
                    &words[1]
                } else if words.len() == 1 {
                    words[0].strip_prefix("--job=").unwrap_or(&words[0])
                } else {
                    bail!("Usage: attach [--job] <SLURM_JOB_ID> | attach --pbs-job <PBS_JOB_ID>");
                };
                let job_id: u64 = job_str
                    .parse()
                    .with_context(|| format!("Invalid Slurm job ID `{job_str}`"))?;
                DebugCommand::Attach { job_id }
            }
        }
        "defset" | "pset" => {
            if rest_raw.is_empty() {
                DebugCommand::ViewSet { name: None }
            } else {
                let normalized = rest_raw.replacen('=', " ", 1);
                let Some((name_tok, expr_part)) = normalized.trim().split_once(char::is_whitespace)
                else {
                    bail!("Usage: defset <$name> <rank-set-expr>");
                };
                DebugCommand::DefSet {
                    name: name_tok.trim().to_string(),
                    expr: expr_part.trim().to_string(),
                }
            }
        }
        "viewset" | "sets" | "psets" => DebugCommand::ViewSet {
            name: if rest_raw.is_empty() {
                None
            } else {
                Some(rest_raw.to_string())
            },
        },
        "focus" | "f" => {
            if rest_raw.is_empty() {
                DebugCommand::ViewSet { name: None }
            } else {
                let words = split_command_words(rest_raw);
                if words.len() == 2 && words[0].eq_ignore_ascii_case("node") {
                    let nid: usize = words[1]
                        .trim_start_matches('#')
                        .parse()
                        .with_context(|| format!("Invalid stack tree node id `{}`", words[1]))?;
                    DebugCommand::FocusTreeNode { node_id: nid }
                } else {
                    DebugCommand::Focus {
                        expr: rest_raw.to_string(),
                    }
                }
            }
        }
        "break" | "b" | "tbreak" | "tb" => {
            if rest_raw.is_empty() {
                bail!("Usage: break <func|file:line> [if <condition>]");
            }
            let temporary = matches!(verb.as_str(), "tbreak" | "tb");
            let (loc, cond) = if let Some((l, c)) = split_if_clause(rest_raw) {
                (l.trim().to_string(), Some(c.trim().to_string()))
            } else {
                (rest_raw.to_string(), None)
            };
            DebugCommand::Break {
                location: loc,
                condition: cond,
                temporary,
            }
        }
        "watch" | "rwatch" | "awatch" => {
            use mpidbg_protocol::WatchAccess;
            if rest_raw.is_empty() {
                bail!("Usage: watch|rwatch|awatch [-l] <expression> [if <condition>]");
            }
            let (expr, condition) = match split_if_clause(rest_raw) {
                Some((l, c)) => (l.trim().to_string(), Some(c.trim().to_string())),
                None => (rest_raw.to_string(), None),
            };
            let access = match verb.as_str() {
                "rwatch" => WatchAccess::Read,
                "awatch" => WatchAccess::Access,
                _ => WatchAccess::Write,
            };
            DebugCommand::Watch {
                expr,
                condition,
                access,
            }
        }
        "barrier" | "barrierpoint" => {
            if rest_raw.is_empty() {
                bail!("Usage: [<pset>] barrier <func|file:line> [if <condition>]");
            }
            let (loc, cond) = match split_if_clause(rest_raw) {
                Some((l, c)) => (l.trim().to_string(), Some(c.trim().to_string())),
                None => (rest_raw.to_string(), None),
            };
            DebugCommand::Barrier {
                location: loc,
                condition: cond,
            }
        }
        "trace" | "tracepoint" => {
            let (body, cond) = match split_if_clause(rest_raw) {
                Some((l, c)) => (l.trim(), Some(c.trim().to_string())),
                None => (rest_raw, None),
            };
            let mut it = body.splitn(2, char::is_whitespace);
            let loc = it.next().unwrap_or("").trim().to_string();
            let exprs: Vec<String> = split_top_level_commas(it.next().unwrap_or(""))
                .into_iter()
                .map(|e| e.trim().to_string())
                .filter(|e| !e.is_empty())
                .collect();
            if loc.is_empty() || exprs.is_empty() {
                bail!("Usage: trace <func|file:line> <expr>[, <expr>...] [if <condition>]");
            }
            DebugCommand::Trace {
                location: loc,
                exprs,
                condition: cond,
            }
        }
        "threads" | "info-threads" => DebugCommand::Threads,
        "heap" | "memory" | "mem" => {
            let trimmed = rest_raw.trim();
            let lower = trimmed.to_ascii_lowercase();
            if lower == "suppress" || lower.starts_with("suppress ") {
                let args = trimmed["suppress".len()..].trim().to_string();
                DebugCommand::HeapSuppress { args }
            } else if lower == "custom-alloc"
                || lower.starts_with("custom-alloc ")
                || lower == "custom_alloc"
                || lower.starts_with("custom_alloc ")
            {
                let args = trimmed["custom-alloc".len()..].trim().to_string();
                DebugCommand::HeapCustomAlloc { args }
            } else if lower == "enable" || lower.starts_with("enable ") {
                let spec = trimmed["enable".len()..].trim();
                DebugCommand::HeapEnable {
                    check_spec: (!spec.is_empty()).then(|| spec.to_string()),
                }
            } else if matches!(lower.as_str(), "gpu" | "cuda" | "hip" | "device") {
                DebugCommand::Heap {
                    sites: false,
                    gpu: true,
                }
            } else {
                DebugCommand::Heap {
                    sites: matches!(lower.as_str(), "sites" | "leaks" | "leak" | "top"),
                    gpu: false,
                }
            }
        }
        "mem-threshold" | "mem_threshold" => DebugCommand::MemThreshold {
            spec: rest_raw.trim().to_string(),
        },
        "ptrinfo" | "ptr-info" | "ptr" => {
            let expr = rest_raw.trim().to_string();
            if expr.is_empty() {
                bail!("Usage: ptrinfo <pointer-expr>");
            }
            DebugCommand::PtrInfo { expr }
        }
        "sanitizers" | "asan" | "ubsan" => DebugCommand::Sanitizers,
        "mqs" | "queues" | "msgq" => DebugCommand::MessageQueues,
        "gpu" | "cuda" | "device" => DebugCommand::Gpu {
            args: rest_raw.trim().to_string(),
        },
        "deadlock" | "deadlocks" => DebugCommand::Deadlock,
        "array" | "arr" | "heatmap" => {
            if rest_raw.is_empty() {
                bail!("Usage: array <expr> local=<n0>x<n1> [halo=H] grid=cart('name')|<p0>x<p1> [type=f64] [order=c|f] [where=$val>x] [slice=k] [save=file.npy|csv] [view=heat|table|stats]");
            }
            DebugCommand::Array {
                args: rest_raw.to_string(),
            }
        }
        "job" | "jobs" => {
            let mut w = split_command_words(rest_raw);
            let name = if w.is_empty() {
                None
            } else {
                Some(w.remove(0))
            };
            if let Some(n) = &name {
                if !n.starts_with('$') {
                    bail!("job names start with `$` (e.g. `job $a run mpirun -np 4 ./app`)");
                }
            }
            if w.first().map(String::as_str) == Some("run") {
                w.remove(0);
                if w.first().map(String::as_str) == Some("--") {
                    w.remove(0);
                }
                if w.is_empty() {
                    bail!("Usage: job $name run [--msgq ...] <mpirun|srun> [args...] <program>");
                }
            } else if !w.is_empty() {
                bail!("Usage: job [$name [run <launcher...>]]");
            }
            DebugCommand::Job { name, argv: w }
        }
        "comms" | "communicators" | "comm" => DebugCommand::Comms {
            args: split_command_words(rest_raw),
        },
        "set" => {
            let mut it = rest_raw.split_whitespace();
            let name = it.next().unwrap_or("").to_string();
            let value = it.next().unwrap_or("").to_string();
            if name.is_empty() || value.is_empty() {
                bail!("Usage: set show-system-threads on|off");
            }
            DebugCommand::SetOption { name, value }
        }
        "tracelog" | "traces" => DebugCommand::TraceLog {
            limit: rest_raw.trim().parse().unwrap_or(50),
        },
        "breaks" => DebugCommand::InfoBreak,
        "info" => {
            let sub = rest_raw.to_ascii_lowercase();
            if sub.starts_with("break") || sub == "b" {
                DebugCommand::InfoBreak
            } else if sub.starts_with("local") || sub.starts_with("arg") {
                DebugCommand::Locals
            } else if sub.starts_with("frame") || sub == "f" {
                DebugCommand::SelectFrame {
                    selector: mpidbg_protocol::FrameSelector::Current,
                }
            } else if sub.starts_with("rank") || sub.starts_with("proc") {
                DebugCommand::Ranks
            } else if sub.starts_with("set") || sub.starts_with("pset") {
                DebugCommand::ViewSet { name: None }
            } else {
                bail!("Unknown `info` subcommand `{rest_raw}` (try `info break`, `info locals`, `info frame`, `info ranks`)");
            }
        }
        "frame" | "fr" => {
            use mpidbg_protocol::FrameSelector;
            let arg = rest_raw.trim();
            let selector = if arg.is_empty() {
                FrameSelector::Current
            } else if arg.eq_ignore_ascii_case("user") {
                FrameSelector::InnermostUser
            } else if let Ok(lvl) = arg.trim_start_matches('#').parse::<u32>() {
                FrameSelector::Level(lvl)
            } else {
                FrameSelector::Function(arg.to_string())
            };
            DebugCommand::SelectFrame { selector }
        }
        "up" => {
            let delta = if rest_raw.trim().is_empty() {
                1i32
            } else {
                rest_raw
                    .trim()
                    .parse::<i32>()
                    .with_context(|| format!("Usage: up [N] (got `{rest_raw}`)"))?
            };
            DebugCommand::SelectFrame {
                selector: mpidbg_protocol::FrameSelector::Relative(delta),
            }
        }
        "down" => {
            let delta = if rest_raw.trim().is_empty() {
                1i32
            } else {
                rest_raw
                    .trim()
                    .parse::<i32>()
                    .with_context(|| format!("Usage: down [N] (got `{rest_raw}`)"))?
            };
            DebugCommand::SelectFrame {
                selector: mpidbg_protocol::FrameSelector::Relative(-delta),
            }
        }
        "why-diverged" | "why_diverged" | "diverged" | "why" => DebugCommand::WhyDiverged,
        "provenance" | "prov" | "feeds" => DebugCommand::Provenance,
        "raise" | "raise-break" => DebugCommand::Raise {
            arg: rest_raw.to_string(),
        },
        "diff-ranks" | "diff_ranks" | "diffranks" => {
            let words = split_command_words(rest_raw);
            if words.len() != 2 {
                bail!("Usage: diff-ranks <psetA> <psetB> (e.g. `diff-ranks [0-2] [3]`)");
            }
            DebugCommand::DiffRanks {
                pset_a: words[0].clone(),
                pset_b: words[1].clone(),
            }
        }
        "delete" | "d" | "del" => {
            let id: u32 = rest_raw
                .trim()
                .parse()
                .with_context(|| format!("Usage: delete <breakpoint-id> (got `{rest_raw}`)"))?;
            DebugCommand::DeleteBreak { id }
        }
        "continue" | "c" | "cont" => DebugCommand::Continue,
        "interrupt" | "pause" | "halt" => DebugCommand::Interrupt,
        "next" | "n" => DebugCommand::Next,
        "step" | "s" => DebugCommand::Step,
        "finish" | "fin" => DebugCommand::Finish,
        "reverse-continue" | "rc" => DebugCommand::Reverse {
            kind: mpidbg_protocol::ReverseKind::Continue,
        },
        "reverse-next" | "rn" => DebugCommand::Reverse {
            kind: mpidbg_protocol::ReverseKind::Next,
        },
        "reverse-step" | "rs" => DebugCommand::Reverse {
            kind: mpidbg_protocol::ReverseKind::Step,
        },
        "reverse-finish" | "rfin" => DebugCommand::Reverse {
            kind: mpidbg_protocol::ReverseKind::Finish,
        },
        "wait" => {
            let secs = if rest_raw.is_empty() {
                30
            } else {
                rest_raw.parse().unwrap_or(30)
            };
            DebugCommand::Wait { timeout_secs: secs }
        }
        "stree" | "bt" | "backtrace" | "where" => {
            let depth = if rest_raw.is_empty() {
                32
            } else {
                rest_raw.parse().unwrap_or(32)
            };
            DebugCommand::StackTree { max_depth: depth }
        }
        "print" | "p" | "eval" => {
            if rest_raw.is_empty() {
                bail!("Usage: print <expression>");
            }
            DebugCommand::Print {
                expr: rest_raw.to_string(),
            }
        }
        // `compare $a $b ...` diffs two jobs (WI-020); `compare <expr>` stays the cross-rank `stats`.
        "compare" | "cmp" if rest_raw.starts_with('$') => DebugCommand::Compare {
            args: rest_raw.to_string(),
        },
        "stats" | "compare" | "cmp" => {
            if rest_raw.is_empty() {
                bail!("Usage: stats <expression>");
            }
            DebugCommand::Stats {
                expr: rest_raw.to_string(),
            }
        }
        "outliers" => {
            if rest_raw.is_empty() {
                bail!("Usage: outliers <expression>");
            }
            DebugCommand::Outliers {
                expr: rest_raw.to_string(),
            }
        }
        "locals" => DebugCommand::Locals,
        "ranks" | "status" => DebugCommand::Ranks,
        "source" | "list" | "l" => DebugCommand::Source {
            spec: if rest_raw.is_empty() {
                None
            } else {
                Some(rest_raw.to_string())
            },
        },
        "detach" => DebugCommand::Detach,
        "kill" => DebugCommand::Kill,
        "quit" | "q" | "exit" => DebugCommand::Quit,
        other => bail!("Unknown command `{other}` (type `help` for available commands)"),
    };

    // `@$workers.omp <cmd>`: peel the qualifier off the `@` scope token.
    if let Some(sc) = scope_pset.as_deref() {
        let (head, sel) = mpidbg_core::split_thread_qualifier(sc);
        if let Some(sel) = sel {
            thread = Some(sel);
            scope_pset = Some(head.to_string());
        }
    }
    if thread.is_some()
        && !matches!(
            cmd,
            DebugCommand::Print { .. } | DebugCommand::Locals | DebugCommand::StackTree { .. }
        )
    {
        bail!("thread qualifier (`.omp`, `.main`, `.tN`) applies to print, locals and bt only");
    }
    Ok(Some(ScopedCommand {
        scope_pset,
        thread,
        cmd,
    }))
}

/// Strips leading `--heap` / `--sanitizers` (and an optional `--`) from a `run` argv.
/// Returns an error on invalid or incomplete flag values instead of silently dropping them (`BUG-026`).
pub fn split_launch_flags(argv: &[String]) -> Result<(crate::session::LaunchOptions, Vec<String>)> {
    let mut opts = crate::session::LaunchOptions::default();
    let mut i = 0;
    while i < argv.len() {
        match argv[i].as_str() {
            "--heap" => opts.heap = true,
            "--heap-check" => {
                let Some(spec) = argv.get(i + 1) else {
                    bail!("--heap-check requires a spec (e.g. fast, balanced, thorough)");
                };
                let norm = mpidbg_protocol::validate_heap_check_spec(spec)
                    .map_err(|e| anyhow::anyhow!("--heap-check `{spec}`: {e}"))?;
                opts.heap = true;
                opts.heap_check = Some(norm);
                i += 1;
            }
            s if s.starts_with("--heap-check=") => {
                let spec = &s["--heap-check=".len()..];
                let norm = mpidbg_protocol::validate_heap_check_spec(spec)
                    .map_err(|e| anyhow::anyhow!("--heap-check `{spec}`: {e}"))?;
                opts.heap = true;
                opts.heap_check = Some(norm);
            }
            "--heap-suppress" => {
                let Some(arg) = argv.get(i + 1) else {
                    bail!("--heap-suppress requires a rule or file path");
                };
                if arg.trim().is_empty() {
                    bail!("--heap-suppress requires a non-empty rule or file path");
                }
                opts.heap_suppressions.push(arg.clone());
                i += 1;
            }
            s if s.starts_with("--heap-suppress=") => {
                let arg = &s["--heap-suppress=".len()..];
                if arg.trim().is_empty() {
                    bail!("--heap-suppress requires a non-empty rule or file path");
                }
                opts.heap_suppressions.push(arg.to_string());
            }
            "--heap-custom-alloc" => {
                let Some(arg) = argv.get(i + 1) else {
                    bail!(
                        "--heap-custom-alloc requires one or more comma-separated function names"
                    );
                };
                let mut added = 0usize;
                for n in arg.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                    opts.heap_custom_alloc.push(n.to_string());
                    added += 1;
                }
                if added == 0 {
                    bail!("--heap-custom-alloc requires a non-empty function name");
                }
                opts.heap = true;
                i += 1;
            }
            s if s.starts_with("--heap-custom-alloc=") => {
                let arg = &s["--heap-custom-alloc=".len()..];
                let mut added = 0usize;
                for n in arg.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                    opts.heap_custom_alloc.push(n.to_string());
                    added += 1;
                }
                if added == 0 {
                    bail!("--heap-custom-alloc requires a non-empty function name");
                }
                opts.heap = true;
            }
            "--sanitizers" | "--asan" => opts.sanitizers = true,
            "--gpu-memcheck" => {
                if let Some(next) = argv.get(i + 1) {
                    if let Ok(tool) = mpidbg_protocol::validate_gpu_memcheck_tool(next) {
                        opts.gpu_memcheck = Some(tool);
                        i += 1;
                    } else {
                        opts.gpu_memcheck = Some("memcheck".to_string());
                    }
                } else {
                    opts.gpu_memcheck = Some("memcheck".to_string());
                }
            }
            s if s.starts_with("--gpu-memcheck=") => {
                let spec = &s["--gpu-memcheck=".len()..];
                let tool = mpidbg_protocol::validate_gpu_memcheck_tool(spec)
                    .map_err(|e| anyhow::anyhow!("--gpu-memcheck `{spec}`: {e}"))?;
                opts.gpu_memcheck = Some(tool);
            }
            "--msgq" => opts.msgq = true,
            "--mem-threshold" => {
                let Some(spec) = argv.get(i + 1) else {
                    bail!("--mem-threshold requires a threshold spec (e.g. 85%, 4G)");
                };
                let t = mpidbg_protocol::MemThresholdWire::parse(spec)
                    .map_err(|e| anyhow::anyhow!("--mem-threshold `{spec}`: {e}"))?;
                opts.mem_threshold = Some(t);
                i += 1;
            }
            s if s.starts_with("--mem-threshold=") => {
                let spec = &s["--mem-threshold=".len()..];
                let t = mpidbg_protocol::MemThresholdWire::parse(spec)
                    .map_err(|e| anyhow::anyhow!("--mem-threshold `{spec}`: {e}"))?;
                opts.mem_threshold = Some(t);
            }
            "--" => {
                i += 1;
                break;
            }
            _ => break,
        }
        i += 1;
    }
    if let Ok(env_val) = std::env::var("MPIDBG_HEAP_SUPPRESS") {
        opts.heap_suppressions
            .extend(crate::memory::split_heap_suppress_env(&env_val));
    }
    if !opts.heap_suppressions.is_empty() {
        crate::memory::HeapSuppressionList::from_args(&opts.heap_suppressions)
            .map_err(|e| anyhow::anyhow!("--heap-suppress: {e}"))?;
    }
    Ok((opts, argv[i..].to_vec()))
}

/// Splits on commas outside parentheses/brackets/quotes, so `u(2,1), f(a,b)` stays two expressions.
pub fn split_top_level_commas(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let (mut depth, mut quote) = (0i32, None::<char>);
    let mut cur = String::new();
    for c in s.chars() {
        match (quote, c) {
            (Some(q), _) if c == q => quote = None,
            (Some(_), _) => {}
            (None, '\'' | '"') => quote = Some(c),
            (None, '(' | '[') => depth += 1,
            (None, ')' | ']') => depth -= 1,
            (None, ',') if depth == 0 => {
                out.push(std::mem::take(&mut cur));
                continue;
            }
            _ => {}
        }
        cur.push(c);
    }
    out.push(cur);
    out
}

fn split_if_clause(s: &str) -> Option<(&str, &str)> {
    let bytes = s.as_bytes();
    for i in 0..bytes.len() {
        if bytes[i..].len() >= 4
            && bytes[i].is_ascii_whitespace()
            && bytes[i + 1..i + 3].eq_ignore_ascii_case(b"if")
            && bytes[i + 3].is_ascii_whitespace()
        {
            return Some((&s[..i], &s[i + 4..]));
        }
    }
    None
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

    async fn execute_scoped_inner(&mut self, scoped: ScopedCommand) -> Result<CommandOutcome> {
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
                let g = match fetch_global(&sess, &spec).await? {
                    Ok(g) => g,
                    Err(text) => return Ok(CommandOutcome::Output(text)),
                };
                let mut out = String::new();
                match spec.view {
                    View::Heat => out.push_str(&array::render_heatmap(&g, &spec, 40, 100)),
                    View::Table => out.push_str(&array::render_table(&g, &spec, 40, 12)),
                    View::Stats => {
                        let st = g.stats(spec.filter.as_ref());
                        out.push_str(&format!(
                            "{} global {}: min {} max {} mean {:.6} NaN {} Inf {}{}\n",
                            spec.expr,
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
                sess.continue_ranks(&target).await;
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
                let mut text = format_stop_summary(&sess, &target);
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
                let mut text = format_stop_summary(&sess, &(&target - &running));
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
                Ok(CommandOutcome::Output(format_stop_summary(&sess, &target)))
            }
            DebugCommand::Wait { timeout_secs } => {
                let sess = self.require_session()?.clone();
                let target = self.resolve_target(&sess, scoped.scope_pset.as_deref())?;
                sess.wait_until_target_stopped_or_exited(
                    &target,
                    Duration::from_secs(timeout_secs),
                )
                .await?;
                Ok(CommandOutcome::Output(format_stop_summary(&sess, &target)))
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
            DebugCommand::Print { expr } => {
                let sess = self.require_session()?.clone();
                let target = self.resolve_target(&sess, scoped.scope_pset.as_deref())?;
                let buckets = sess.evaluate_expr(&target, &expr).await;
                Ok(CommandOutcome::Output(format_eval_buckets(&expr, buckets)))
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
            DebugCommand::WhyDiverged => {
                let sess = self.require_session()?;
                let target = self.resolve_target(sess, scoped.scope_pset.as_deref())?;
                let out =
                    analyze_why_diverged(sess, &target, self.last_stack_tree.as_ref()).await?;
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

    fn require_session(&self) -> Result<&Arc<SessionController>> {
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

impl CommandEngine {
    /// Shuts down every named job other than the active session.
    async fn shutdown_other_jobs(&mut self) {
        let active = self.session.clone();
        for (_, j) in std::mem::take(&mut self.jobs) {
            if active.as_ref().is_some_and(|a| Arc::ptr_eq(a, &j)) {
                continue;
            }
            j.shutdown(j.default_shutdown_mode()).await;
        }
    }

    /// Terminates the active session and every named job (end of a batch / error exit).
    pub async fn shutdown_all(&mut self) {
        self.shutdown_other_jobs().await;
        if let Some(s) = self.session.take() {
            s.shutdown(s.default_shutdown_mode()).await;
        }
    }

    async fn job_command(
        &mut self,
        name: Option<String>,
        argv: Vec<String>,
    ) -> Result<CommandOutcome> {
        let Some(name) = name else {
            if self.jobs.is_empty() {
                return Ok(CommandOutcome::Output(
                    "no named jobs (`job $a run mpirun -np 4 ./app`)".into(),
                ));
            }
            let lines: Vec<String> = self
                .jobs
                .iter()
                .map(|(n, s)| {
                    let active = self.session.as_ref().is_some_and(|a| Arc::ptr_eq(a, s));
                    let nranks = s.with_psets(|ps| ps.all().len());
                    format!("{} {n}: {nranks} rank(s)", if active { "*" } else { " " })
                })
                .collect();
            return Ok(CommandOutcome::Output(lines.join("\n")));
        };
        if argv.is_empty() {
            let s = self
                .jobs
                .get(&name)
                .with_context(|| format!("no job named {name}"))?
                .clone();
            self.session = Some(s);
            self.last_stack_tree = None;
            return Ok(CommandOutcome::Output(format!("active job: {name}")));
        }
        let (opts, argv) = split_launch_flags(&argv)?;
        if let Some(old) = self.jobs.remove(&name) {
            old.shutdown(old.default_shutdown_mode()).await;
        }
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
        let summary =
            format_session_banner(&sess, &format!("Job {name} launched & held at startup"));
        self.jobs.insert(name, sess.clone());
        self.session = Some(sess);
        self.last_stack_tree = None;
        Ok(CommandOutcome::Output(summary))
    }

    /// Runs one command line against a named job, then restores the active session.
    async fn on_job(&mut self, name: &str, line: &str) -> Result<CommandOutcome> {
        let sess = self
            .jobs
            .get(name)
            .with_context(|| format!("no job named {name}"))?
            .clone();
        let prev = self.session.replace(sess);
        let r = Box::pin(self.execute_line(line)).await;
        self.session = prev;
        r
    }

    async fn compare_command(&mut self, args: &str) -> Result<CommandOutcome> {
        use mpidbg_core::array::ArraySpec;
        let words = split_command_words(args);
        if words.len() < 3 {
            bail!("Usage: compare $a $b <expr> local=.. grid=.. [b:key=val ...] [eps=1e-6] [steps=N] [at=<expr>]");
        }
        let (ja, jb) = (words[0].clone(), words[1].clone());
        for j in [&ja, &jb] {
            if !self.jobs.contains_key(j) {
                bail!("no job named {j} (`job {j} run ...` first)");
            }
        }
        let (mut eps, mut steps, mut at) = (1e-6f64, 0usize, None::<String>);
        let (mut common, mut over_b): (Vec<String>, Vec<(String, String)>) =
            (Vec::new(), Vec::new());
        for t in &words[2..] {
            if let Some(v) = t.strip_prefix("eps=") {
                eps = v.parse().map_err(|_| anyhow::anyhow!("bad eps `{v}`"))?;
            } else if let Some(v) = t.strip_prefix("steps=") {
                steps = v.parse().map_err(|_| anyhow::anyhow!("bad steps `{v}`"))?;
            } else if let Some(v) = t.strip_prefix("at=") {
                at = Some(v.to_string());
            } else if let Some(kv) = t.strip_prefix("b:") {
                let (k, v) = kv
                    .split_once('=')
                    .ok_or_else(|| anyhow::anyhow!("expected b:key=value, got `{t}`"))?;
                over_b.push((k.to_string(), v.to_string()));
            } else {
                common.push(t.clone());
            }
        }
        let quote = |t: &str| {
            if t.contains(char::is_whitespace) || t.contains('\'') {
                format!("'{}'", t.replace('\'', "'\\''"))
            } else {
                t.to_string()
            }
        };
        let spec_a = ArraySpec::parse(
            &common
                .iter()
                .map(|t| quote(t))
                .collect::<Vec<_>>()
                .join(" "),
        )
        .map_err(|e| anyhow::anyhow!("{ja}: {e}"))?;
        // `$b` = the common tokens with `b:key=value` replacing the same key (or the expression).
        let mut toks_b = common.clone();
        for (k, v) in &over_b {
            if k == "expr" {
                toks_b[0] = v.clone();
                continue;
            }
            let pre = format!("{k}=");
            toks_b.retain(|t| !t.starts_with(&pre));
            toks_b.push(format!("{k}={v}"));
        }
        let spec_b = ArraySpec::parse(
            &toks_b
                .iter()
                .map(|t| quote(t))
                .collect::<Vec<_>>()
                .join(" "),
        )
        .map_err(|e| anyhow::anyhow!("{jb}: {e}"))?;

        let mut out = Vec::new();
        let mut step = 0usize;
        loop {
            let sa = self.jobs[&ja].clone();
            let sb = self.jobs[&jb].clone();
            let ga = match fetch_global(&sa, &spec_a).await? {
                Ok(g) => g,
                Err(t) => bail!("{ja}: {t}"),
            };
            let gb = match fetch_global(&sb, &spec_b).await? {
                Ok(g) => g,
                Err(t) => bail!("{jb}: {t}"),
            };
            if ga.shape != gb.shape {
                bail!(
                    "global shapes differ: {ja} {:?} vs {jb} {:?}",
                    ga.shape,
                    gb.shape
                );
            }
            let mut ndiff = 0usize;
            let mut maxd = 0f64;
            let mut first: Vec<(Vec<usize>, f64, f64)> = Vec::new();
            for (lin, (x, y)) in ga.data.iter().zip(&gb.data).enumerate() {
                let differs = if x.is_nan() || y.is_nan() {
                    x.is_nan() != y.is_nan()
                } else {
                    (x - y).abs() > eps
                };
                if !differs {
                    continue;
                }
                ndiff += 1;
                let d = (x - y).abs();
                if d.is_finite() && d > maxd {
                    maxd = d;
                }
                if first.len() < 10 {
                    let mut idx = vec![0; ga.shape.len()];
                    let mut rem = lin;
                    for k in (0..idx.len()).rev() {
                        idx[k] = rem % ga.shape[k];
                        rem /= ga.shape[k];
                    }
                    first.push((idx, *x, *y));
                }
            }
            let shape = ga
                .shape
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join("x");
            let mut scalars = String::new();
            if let Some(e) = &at {
                for j in [&ja, &jb] {
                    if let Ok(CommandOutcome::Output(t)) =
                        self.on_job(j, &format!("print {e}")).await
                    {
                        scalars.push_str(&format!("\n  {j}: {}", t.trim().replace('\n', " | ")));
                    }
                }
            }
            if ndiff == 0 {
                out.push(format!(
                    "step {step}: {ja} == {jb} on {} {shape} within eps={eps:e}{scalars}",
                    spec_a.expr
                ));
            } else {
                out.push(format!(
                    "DIVERGED at step {step}: {ndiff} cell(s) of {} {shape} differ by more than eps={eps:e} (max |{ja}-{jb}| = {maxd:e}){scalars}",
                    spec_a.expr
                ));
                for (idx, x, y) in &first {
                    out.push(format!(
                        "  ({}): {ja}={x} {jb}={y} |diff|={:e}",
                        idx.iter()
                            .map(|v| v.to_string())
                            .collect::<Vec<_>>()
                            .join(", "),
                        (x - y).abs()
                    ));
                }
                break;
            }
            if step >= steps {
                break;
            }
            step += 1;
            for j in [&ja, &jb] {
                if let Err(e) = self.on_job(j, "continue").await {
                    out.push(format!("{j} ended before step {step}: {e:#} -- no divergence in {step} comparison(s)"));
                    return Ok(CommandOutcome::Output(out.join("\n")));
                }
            }
        }
        Ok(CommandOutcome::Output(out.join("\n")))
    }
}

/// Reads every rank's block of `spec.expr` from `sess` and stitches the global array. The inner
/// `Err` carries per-rank read errors to show as output.
pub async fn fetch_global(
    sess: &Arc<SessionController>,
    spec: &mpidbg_core::array::ArraySpec,
) -> Result<std::result::Result<mpidbg_core::array::Global, String>> {
    use mpidbg_core::array::{self, Block, GridSpec};
    // Which rank holds which block: cart coordinates, or row-major over `grid=PxQ`.
    let (grid_dims, placement): (Vec<usize>, Vec<(u32, Vec<usize>)>) = match &spec.grid {
        GridSpec::Dims(d) => {
            let n: usize = d.iter().product();
            let place = (0..n as u32)
                .map(|r| {
                    let mut rem = r as usize;
                    let mut c = vec![0; d.len()];
                    for k in (0..d.len()).rev() {
                        c[k] = rem % d[k];
                        rem /= d[k];
                    }
                    (r, c)
                })
                .collect();
            (d.clone(), place)
        }
        GridSpec::Cart(name) => {
            sess.refresh_topology().await;
            let topo = sess.with_psets(|ps| ps.topology().to_vec());
            let t = topo
                .iter()
                .find(|t| t.cart.is_some() && (name.is_empty() || t.name == *name))
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "no Cartesian communicator{} reported (launch with `run --msgq`)",
                        if name.is_empty() {
                            String::new()
                        } else {
                            format!(" named '{name}'")
                        }
                    )
                })?;
            let cart = t.cart.as_ref().unwrap();
            let place = (0..t.members.len())
                .filter_map(|l| {
                    let w = t.members[l]?;
                    let c = cart.coords.get(l)?.as_ref()?;
                    Some((w, c.iter().map(|x| *x as usize).collect()))
                })
                .collect();
            (cart.dims.iter().map(|d| *d as usize).collect(), place)
        }
    };
    let target = RankSet::from_iter(placement.iter().map(|(r, _)| *r));
    let stopped = sess.with_psets(|ps| ps.stopped().clone());
    let idle = &target - &stopped;
    if !idle.is_empty() {
        bail!(
            "ranks {} are not stopped; `interrupt` or break first",
            format_rank_ranges(&idle)
        );
    }
    let bytes = spec.block_bytes() as u64;
    let buckets = sess.read_arrays(&target, &spec.expr, bytes).await;
    let mut data: HashMap<u32, Vec<u8>> = HashMap::new();
    let mut errors = Vec::new();
    for (rs, p) in buckets {
        match p {
            AggregatedPayload::MemBytes(b) => {
                for r in rs.iter() {
                    data.insert(r, b.clone());
                }
            }
            AggregatedPayload::Error { message } => {
                errors.push(format!("{}: error: {message}", format_rank_ranges(&rs)))
            }
            _ => {}
        }
    }
    if !errors.is_empty() {
        return Ok(Err(errors.join("\n")));
    }
    let blocks: Vec<Block> = placement
        .into_iter()
        .filter_map(|(r, coords)| {
            data.get(&r).map(|b| Block {
                coords,
                values: spec.elem.decode(b),
            })
        })
        .collect();
    let g = array::stitch(spec, &grid_dims, &blocks).map_err(|e| anyhow::anyhow!(e))?;
    Ok(Ok(g))
}

pub fn sort_buckets<T>(mut buckets: Vec<(RankSet, T)>) -> Vec<(RankSet, T)> {
    buckets.sort_by_key(|(rs, _)| rs.iter().next().unwrap_or(u32::MAX));
    buckets
}

/// Collapses identical `EvaluateExpr` results across rank ranges deterministically:
/// `[0-6, 8-15]: iter = 10`
/// `[7]: iter = 9`
pub fn format_eval_buckets(expr: &str, buckets: Vec<(RankSet, AggregatedPayload)>) -> String {
    let mut merged_vals: HashMap<String, RankSet> = HashMap::new();
    let mut merged_errs: HashMap<String, RankSet> = HashMap::new();

    for (rs, payload) in buckets {
        match payload {
            AggregatedPayload::EvalResult { value, .. } => {
                merged_vals
                    .entry(value)
                    .and_modify(|acc| acc.union_assign(&rs))
                    .or_insert(rs);
            }
            AggregatedPayload::Error { message } => {
                merged_errs
                    .entry(message)
                    .and_modify(|acc| acc.union_assign(&rs))
                    .or_insert(rs);
            }
            _ => {}
        }
    }

    let mut ordered_lines: Vec<(u32, String)> = Vec::new();
    for (val, rs) in merged_vals {
        let min_r = rs.iter().next().unwrap_or(u32::MAX);
        ordered_lines.push((
            min_r,
            format!("{}: {expr} = {val}", format_rank_ranges(&rs)),
        ));
    }
    for (err, rs) in merged_errs {
        let min_r = rs.iter().next().unwrap_or(u32::MAX);
        ordered_lines.push((
            min_r,
            format!("{}: {expr} -> <error: {err}>", format_rank_ranges(&rs)),
        ));
    }
    ordered_lines.sort_by_key(|(min_r, _)| *min_r);
    if ordered_lines.is_empty() {
        return format!("(no active ranks evaluated `{expr}`)");
    }
    ordered_lines
        .into_iter()
        .map(|(_, l)| l)
        .collect::<Vec<_>>()
        .join("\n")
}

/// A value that is only a pointer (`0x...`): different on every rank by construction and useless to compare.
fn is_address_value(v: &str) -> bool {
    let t = v.trim();
    t.strip_prefix("0x")
        .map(|h| !h.is_empty() && h.chars().next().is_some_and(|c| c.is_ascii_hexdigit()))
        .unwrap_or(false)
        && !t.contains('<')
}

/// Lists divergent variables one line per distinct value, except variables whose values are all addresses: those
/// differ on every rank by construction, so they collapse into one line of names (keeps the agent digest short).
fn push_divergent_vars(out: &mut Vec<String>, divergent: &[CollapsedVar]) {
    let mut address_only: Vec<&str> = Vec::new();
    for cv in divergent {
        if cv.buckets.iter().all(|(_, v)| is_address_value(v)) {
            address_only.push(&cv.name);
            continue;
        }
        for (rs, val) in &cv.buckets {
            out.push(format!(
                "    {}: {} = {}",
                format_rank_ranges(rs),
                cv.name,
                val
            ));
        }
    }
    if !address_only.is_empty() {
        out.push(format!(
            "    (pointers, differ per rank, addresses omitted): {}",
            address_only.join(", ")
        ));
    }
}

/// Function names that mean "this rank is inside MPI start-up".
fn is_mpi_init_frame(func: &str) -> bool {
    let u = func.trim_start_matches('_').to_ascii_uppercase();
    let init = u.strip_prefix('P').unwrap_or(&u);
    (init.starts_with("MPI_INIT") && !init.starts_with("MPI_INITIALIZED"))
        || u.starts_with("OMPI_MPI_INIT")
        || u.starts_with("OMPI_INIT_F")
        || u.starts_with("MPIR_INIT")
        || u.starts_with("MPII_INIT")
}

/// An MPI call that cannot be running before `MPI_Init` has completed on this rank (`MPI_Barrier`,
/// `MPI_Recv`, `mpi_allreduce_`, ...). The few calls that are legal before `MPI_Init` do not count.
fn is_mpi_after_init_frame(func: &str) -> bool {
    let u = func.trim_start_matches('_').to_ascii_uppercase();
    let name = u
        .strip_prefix('P')
        .filter(|r| r.starts_with("MPI_"))
        .unwrap_or(&u);
    name.starts_with("MPI_")
        && !is_mpi_init_frame(func)
        && ![
            "MPI_INITIALIZED",
            "MPI_FINALIZED",
            "MPI_GET_VERSION",
            "MPI_GET_LIBRARY_VERSION",
        ]
        .iter()
        .any(|legal| name.starts_with(legal))
}

/// Ranks with an `MPI_Init`/`MPI_Init_thread` frame on their stack (start-up still in progress).
fn ranks_in_mpi_init(tree: &ParallelStackTree) -> RankSet {
    let mut out = RankSet::empty();
    for n in tree.nodes() {
        if is_mpi_init_frame(&n.key.func) {
            out.union_assign(&n.ranks);
        }
    }
    out
}

/// Ranks blocked in (or running) an MPI call that needs a completed `MPI_Init`. `MPI_Init` is
/// collective, so one such rank, with no rank still inside an init frame, shows that start-up has
/// finished everywhere, whatever the language binding did or did not wrap.
fn ranks_in_mpi_after_init(tree: &ParallelStackTree) -> RankSet {
    let mut out = RankSet::empty();
    for n in tree.nodes() {
        if is_mpi_after_init_frame(&n.key.func) {
            out.union_assign(&n.ranks);
        }
    }
    out
}

fn is_optimized_out_val(v: &str) -> bool {
    let t = v.trim();
    t == "<optimized out>" || t.starts_with("<optimized out>")
}

/// Folds GDB's `var@entry` values into any matching `<optimized out>` base variable (`WI-064`)
/// and drops redundant `@entry` rows once folded.
pub fn fold_entry_vars(vars: Vec<CollapsedVar>) -> Vec<CollapsedVar> {
    let mut base_names: HashSet<String> = HashSet::new();
    let mut entry_vals: HashMap<String, HashMap<u32, String>> = HashMap::new();
    for cv in &vars {
        if let Some(base) = cv.name.strip_suffix("@entry") {
            let map = entry_vals.entry(base.to_string()).or_default();
            for (rs, val) in &cv.buckets {
                if !is_optimized_out_val(val) && !val.trim().is_empty() {
                    for r in rs.iter() {
                        map.insert(r, val.clone());
                    }
                }
            }
        } else {
            base_names.insert(cv.name.clone());
        }
    }

    let mut out = Vec::with_capacity(vars.len());
    for mut cv in vars {
        if let Some(base) = cv.name.strip_suffix("@entry") {
            if base_names.contains(base) {
                continue;
            }
            out.push(cv);
            continue;
        }
        if let Some(per_rank_entry) = entry_vals.get(&cv.name) {
            let has_opt = cv.buckets.iter().any(|(_, v)| is_optimized_out_val(v));
            if has_opt {
                let mut rebuilt: HashMap<String, RankSet> = HashMap::new();
                for (rs, val) in cv.buckets {
                    if is_optimized_out_val(&val) {
                        for r in rs.iter() {
                            let chosen = per_rank_entry
                                .get(&r)
                                .map(|ev| format!("{ev} (at entry)"))
                                .unwrap_or_else(|| val.clone());
                            rebuilt
                                .entry(chosen)
                                .and_modify(|acc| {
                                    acc.insert(r);
                                })
                                .or_insert_with(|| RankSet::singleton(r));
                        }
                    } else {
                        rebuilt
                            .entry(val)
                            .and_modify(|acc| acc.union_assign(&rs))
                            .or_insert(rs);
                    }
                }
                let mut vb: Vec<(RankSet, String)> =
                    rebuilt.into_iter().map(|(v, rs)| (rs, v)).collect();
                vb.sort_by_key(|(rs, _)| rs.iter().next().unwrap_or(u32::MAX));
                cv.buckets = vb;
            }
        }
        // Normalize verbose GDB unreadable-variable diagnostics (`<error reading variable...>`,
        // `Value cannot be represented as integer of 8 bytes`, etc.) to `<unreadable>` and merge
        // ranks so unreadable values never appear as per-rank-group error strings (`WI-071`).
        if cv
            .buckets
            .iter()
            .any(|(_, v)| crate::raise::is_unreadable_gdb_value(v))
        {
            let mut merged: HashMap<String, RankSet> = HashMap::new();
            for (rs, val) in cv.buckets {
                let norm = if crate::raise::is_unreadable_gdb_value(&val) {
                    "<unreadable>".to_string()
                } else {
                    val
                };
                merged
                    .entry(norm)
                    .and_modify(|acc| acc.union_assign(&rs))
                    .or_insert(rs);
            }
            let mut vb: Vec<(RankSet, String)> =
                merged.into_iter().map(|(v, rs)| (rs, v)).collect();
            vb.sort_by_key(|(rs, _)| rs.iter().next().unwrap_or(u32::MAX));
            cv.buckets = vb;
        }
        out.push(cv);
    }
    out
}

/// Splits variables that GDB could not read on *any* rank out of `vars` so callers can print one
/// concise `Unreadable locals (GDB): ...` line instead of repeating error strings per rank group
/// (`WI-071`).
pub fn partition_unreadable_vars(vars: Vec<CollapsedVar>) -> (Vec<CollapsedVar>, Vec<String>) {
    let mut readable = Vec::with_capacity(vars.len());
    let mut unreadable = Vec::new();
    for cv in vars {
        if !cv.buckets.is_empty()
            && cv
                .buckets
                .iter()
                .all(|(_, v)| crate::raise::is_unreadable_gdb_value(v))
        {
            unreadable.push(cv.name);
        } else {
            readable.push(cv);
        }
    }
    (readable, unreadable)
}

/// Counts `(still_optimized_out, total)` across non-`@entry` locals (`WI-064`).
pub fn optimized_out_counts(vars: &[CollapsedVar]) -> (usize, usize) {
    let mut opt = 0usize;
    let mut total = 0usize;
    for cv in vars {
        if cv.name.ends_with("@entry") {
            continue;
        }
        total += 1;
        if !cv.buckets.is_empty() && cv.buckets.iter().all(|(_, v)| is_optimized_out_val(v)) {
            opt += 1;
        }
    }
    (opt, total)
}

/// Fetches frame variables across `target`, collapses identical values per variable name, and
/// attempts `@entry` recovery for `<optimized out>` function arguments (`WI-064`).
pub async fn fetch_collapsed_locals(
    sess: &SessionController,
    target: &RankSet,
) -> Vec<CollapsedVar> {
    let mut vars = fold_entry_vars(collapse_var_buckets(sess.fetch_locals(target).await));

    // For function arguments still `<optimized out>` (e.g. `-O2` builds where GDB did not include
    // `arg@entry` in `-stack-list-variables`), probe `arg@entry` explicitly (bounded to 4 args).
    let mut probed = 0usize;
    for cv in &mut vars {
        if probed >= 4 {
            break;
        }
        if !cv.is_arg || cv.name.ends_with("@entry") {
            continue;
        }
        let mut opt_ranks = RankSet::empty();
        for (rs, val) in &cv.buckets {
            if is_optimized_out_val(val) {
                opt_ranks.union_assign(rs);
            }
        }
        if opt_ranks.is_empty() {
            continue;
        }
        probed += 1;
        let expr = format!("{}@entry", cv.name);
        let Ok(eval_buckets) = tokio::time::timeout(
            Duration::from_secs(2),
            sess.evaluate_expr(&opt_ranks, &expr),
        )
        .await
        else {
            continue;
        };
        let mut recovered: HashMap<u32, String> = HashMap::new();
        for (rs, payload) in eval_buckets {
            if let AggregatedPayload::EvalResult { value, .. } = payload {
                let trimmed = value.trim();
                if !trimmed.is_empty() && !is_optimized_out_val(trimmed) {
                    for r in rs.iter() {
                        recovered.insert(r, format!("{trimmed} (at entry)"));
                    }
                }
            }
        }
        if !recovered.is_empty() {
            let mut rebuilt: HashMap<String, RankSet> = HashMap::new();
            for (rs, val) in std::mem::take(&mut cv.buckets) {
                if is_optimized_out_val(&val) {
                    for r in rs.iter() {
                        let chosen = recovered.get(&r).cloned().unwrap_or_else(|| val.clone());
                        rebuilt
                            .entry(chosen)
                            .and_modify(|acc| {
                                acc.insert(r);
                            })
                            .or_insert_with(|| RankSet::singleton(r));
                    }
                } else {
                    rebuilt
                        .entry(val)
                        .and_modify(|acc| acc.union_assign(&rs))
                        .or_insert(rs);
                }
            }
            let mut vb: Vec<(RankSet, String)> =
                rebuilt.into_iter().map(|(v, rs)| (rs, v)).collect();
            vb.sort_by_key(|(rs, _)| rs.iter().next().unwrap_or(u32::MAX));
            cv.buckets = vb;
        }
    }

    vars
}

/// Fetches the program's integer-like globals across `target` (`WI-074`), collapsed like locals.
pub async fn fetch_collapsed_globals(
    sess: &SessionController,
    target: &RankSet,
) -> Vec<CollapsedVar> {
    collapse_var_buckets(sess.fetch_globals(target).await)
}

/// Globals that differ across ranks, one compact line each (`WI-074`). Variables that only hold
/// the rank number are dropped; variables with the fewest distinct values come first (replicated
/// state that broke on a few ranks); at most `max_lines` lines plus a count of the rest.
pub fn format_divergent_globals(vars: &[CollapsedVar], max_lines: usize) -> Vec<String> {
    let is_rank_id = |cv: &CollapsedVar| {
        cv.buckets.iter().all(|(rs, v)| {
            rs.len() == 1 && v.trim().parse::<u64>().ok() == rs.iter().next().map(u64::from)
        })
    };
    let mut div: Vec<&CollapsedVar> = vars
        .iter()
        .filter(|cv| cv.buckets.len() > 1 && !is_rank_id(cv))
        .collect();
    if div.is_empty() {
        return Vec::new();
    }
    div.sort_by(|a, b| {
        a.buckets
            .len()
            .cmp(&b.buckets.len())
            .then_with(|| a.name.cmp(&b.name))
    });
    let mut out =
        vec!["  Divergent Globals (program variables that differ across ranks):".to_string()];
    for cv in div.iter().take(max_lines) {
        let shown: Vec<String> = cv
            .buckets
            .iter()
            .take(if cv.buckets.len() > 4 { 3 } else { 4 })
            .map(|(rs, v)| format!("{}={v}", format_rank_ranges(rs)))
            .collect();
        let more = if cv.buckets.len() > 4 {
            format!(" ... ({} distinct values)", cv.buckets.len())
        } else {
            String::new()
        };
        out.push(format!("    {}: {}{more}", cv.name, shown.join(" ")));
    }
    if div.len() > max_lines {
        out.push(format!("    (+{} more)", div.len() - max_lines));
    }
    out
}

/// Whether ranks disagree about a variable. A value recovered from the entry registers (`7 (at entry)`) counts as
/// the plain value (`7`): the label says where the number came from, and must not by itself make ranks that agree
/// look divergent.
fn var_is_divergent(v: &CollapsedVar) -> bool {
    let mut first: Option<&str> = None;
    for (_, val) in &v.buckets {
        let plain = val.strip_suffix(" (at entry)").unwrap_or(val);
        match first {
            None => first = Some(plain),
            Some(f) if f != plain => return true,
            _ => {}
        }
    }
    false
}

/// Collapses per-rank `LocalsList` payloads into one entry per variable name with its distinct values.
fn collapse_var_buckets(buckets: Vec<(RankSet, AggregatedPayload)>) -> Vec<CollapsedVar> {
    let buckets = sort_buckets(buckets);
    let mut order: Vec<String> = Vec::new();
    let mut meta: HashMap<String, (Option<String>, bool)> = HashMap::new();
    let mut by_var: HashMap<String, HashMap<String, RankSet>> = HashMap::new();

    for (rs, payload) in buckets {
        if let AggregatedPayload::LocalsList { vars } = payload {
            for LocalVarWire {
                name,
                var_type,
                value,
                is_arg,
            } in vars
            {
                if !meta.contains_key(&name) {
                    order.push(name.clone());
                    meta.insert(name.clone(), (var_type, is_arg));
                }
                let val_str = value.unwrap_or_else(|| "<optimized out>".into());
                by_var
                    .entry(name)
                    .or_default()
                    .entry(val_str)
                    .and_modify(|acc| acc.union_assign(&rs))
                    .or_insert_with(|| rs.clone());
            }
        }
    }

    order
        .into_iter()
        .map(|name| {
            let (var_type, is_arg) = meta.remove(&name).unwrap_or((None, false));
            let map = by_var.remove(&name).unwrap_or_default();
            let mut vb: Vec<(RankSet, String)> = map.into_iter().map(|(v, rs)| (rs, v)).collect();
            vb.sort_by_key(|(rs, _)| rs.iter().next().unwrap_or(u32::MAX));
            CollapsedVar {
                name,
                var_type,
                is_arg,
                buckets: vb,
            }
        })
        .collect()
}

fn format_session_banner(sess: &SessionController, prefix: &str) -> String {
    sess.with_psets(|ps| {
        format!(
            "{prefix}: ranks={} ({} total) across {} node(s), stopped={}, focused={}",
            format_rank_ranges(ps.all()),
            ps.world_size(),
            sess.coordinator().registered_nodes().len(),
            format_rank_ranges(ps.stopped()),
            ps.focused().0
        )
    })
}

fn format_stop_summary(sess: &SessionController, target: &RankSet) -> String {
    let exited = sess.exited_ranks();
    let exit_status = sess.exit_statuses();
    let frames = sess.latest_frames();
    let gpu = sess.gpu_focus();
    let why = sess.fault_reasons();
    let notes = sess.stop_notes();
    let faulting = sess.with_psets(|ps| ps.faulting().clone());

    let mut loc_groups: HashMap<String, RankSet> = HashMap::new();
    for r in target.iter() {
        if exited.contains(r) {
            let how = exit_status
                .get(&r)
                .map(|h| format!("exited ({h})"))
                .unwrap_or_else(|| "exited".into());
            loc_groups
                .entry(how)
                .and_modify(|s| {
                    s.insert(r);
                })
                .or_insert_with(|| RankSet::singleton(r));
        } else if let Some(fr) = frames.get(&r) {
            let tag = match (&fr.file, fr.line) {
                (Some(f), Some(ln)) => format!("stopped in {} ({f}:{ln})", fr.func),
                _ => format!("stopped in {} (0x{:x})", fr.func, fr.addr),
            };
            let tag = match gpu.get(&r) {
                Some(g) => format!("{tag} [{}]", g.describe()),
                None => tag,
            };
            let tag = match notes.get(&r) {
                Some(n) => format!("{tag} — {n}"),
                None => tag,
            };
            let full_tag = if faulting.contains(r) {
                match why.get(&r) {
                    Some(w) => format!("FAULT {tag} — {w}"),
                    None => format!("FAULT {tag}"),
                }
            } else {
                tag
            };
            loc_groups
                .entry(full_tag)
                .and_modify(|s| {
                    s.insert(r);
                })
                .or_insert_with(|| RankSet::singleton(r));
        }
    }

    let mut ordered: Vec<(u32, String)> = loc_groups
        .into_iter()
        .map(|(desc, rs)| {
            let min_r = rs.iter().next().unwrap_or(u32::MAX);
            (min_r, format!("{}: {desc}", format_rank_ranges(&rs)))
        })
        .collect();
    ordered.sort_by_key(|(m, _)| *m);
    if ordered.is_empty() {
        "OK".into()
    } else {
        ordered
            .into_iter()
            .map(|(_, s)| s)
            .collect::<Vec<_>>()
            .join("\n")
    }
}

fn format_ranks_overview(sess: &SessionController) -> String {
    let exited = sess.exited_ranks();
    let header = sess.with_psets(|ps| {
        let (fname, fset) = ps.focused();
        format!(
            "Nodes: {} | World: {} | Focus: {fname} {} | Stopped: {} | Running: {} | Faulting: {} | Exited: {}",
            sess.coordinator().registered_nodes().len(),
            ps.world_size(),
            format_rank_ranges(fset),
            format_rank_ranges(ps.stopped()),
            format_rank_ranges(ps.running()),
            format_rank_ranges(ps.faulting()),
            format_rank_ranges(&exited),
        )
    });
    let all = sess.with_psets(|ps| ps.all().clone());
    let locs = format_stop_summary(sess, &all);
    format!("{header}\n{locs}")
}

pub fn render_numbered_stack_tree(tree: &ParallelStackTree) -> String {
    render_numbered_stack_tree_with_unwinding(tree, &RankSet::empty())
}

/// Renders the numbered parallel stack tree, tagging frames beneath `_Unwind_*` /
/// `__gxx_personality_v0` / `__cxa_throw` (or C++ destructors entered on `unwinding_ranks` after
/// a captured `__cxa_throw`) with `[unwinding]` (`WI-063`).
pub fn render_numbered_stack_tree_with_unwinding(
    tree: &ParallelStackTree,
    unwinding_ranks: &RankSet,
) -> String {
    if tree.nodes().is_empty() {
        return "(empty stack tree)\n".to_string();
    }
    let labels = tree.disambiguated_file_labels();
    let mut out = String::new();
    for &root_id in tree.roots() {
        render_numbered_node(
            tree,
            root_id,
            "",
            true,
            true,
            false,
            unwinding_ranks,
            &labels,
            &mut out,
        );
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn render_numbered_node(
    tree: &ParallelStackTree,
    node_id: usize,
    prefix: &str,
    is_last: bool,
    is_root: bool,
    in_unwind: bool,
    unwinding_ranks: &RankSet,
    labels: &HashMap<String, String>,
    out: &mut String,
) {
    use std::fmt::Write;
    let Some(node) = tree.nodes().get(node_id) else {
        return;
    };
    let is_unwind = in_unwind
        || mpidbg_core::is_cpp_unwind_func(&node.key.func)
        || (!unwinding_ranks.is_empty()
            && !(&node.ranks & unwinding_ranks).is_empty()
            && mpidbg_core::is_cpp_destructor_func(&node.key.func));
    let branch = if is_root {
        ""
    } else if is_last {
        "└─► "
    } else {
        "├─► "
    };
    let short_file = node.key.file.as_deref().map(|f| {
        labels
            .get(f)
            .map(String::as_str)
            .unwrap_or_else(|| f.rsplit('/').next().unwrap_or(f))
    });
    let loc = match (short_file, node.lines.first(), node.lines.last()) {
        (Some(f), Some(lo), Some(hi)) if lo == hi => format!(" ({f}:{lo})"),
        (Some(f), Some(lo), Some(hi)) => format!(" ({f}:{lo}-{hi})"),
        (Some(f), None, None) => format!(" ({f})"),
        _ => String::new(),
    };
    let unwind_badge = if is_unwind { " [unwinding]" } else { "" };
    let stopped_badge = if !node.stopped_here.is_empty() {
        format!(" ● ({} stopped)", node.stopped_here.len())
    } else {
        String::new()
    };
    let thread_badge = if node.threads > node.ranks.len() {
        format!(" ×{} threads", node.threads)
    } else {
        String::new()
    };
    let _ = writeln!(
        out,
        "{prefix}{branch}[#{node_id}] {}{loc} — {} rank(s) {}{unwind_badge}{thread_badge}{stopped_badge}",
        node.key.func,
        node.ranks.len(),
        format_rank_ranges(&node.ranks)
    );
    let child_prefix = if is_root {
        format!("{prefix}  ")
    } else if is_last {
        format!("{prefix}    ")
    } else {
        format!("{prefix}│   ")
    };
    for (idx, &cid) in node.children.iter().enumerate() {
        let last = idx + 1 == node.children.len();
        render_numbered_node(
            tree,
            cid,
            &child_prefix,
            last,
            false,
            is_unwind,
            unwinding_ranks,
            labels,
            out,
        );
    }
}

/// Resolves the primary source file & center line for `target` ranks, plus stopped-rank line counts
/// and breakpoint line markers for gutter display.
pub struct SourceContext {
    pub file_path: PathBuf,
    pub display_name: String,
    pub center_line: u32,
    pub lines: Vec<String>,
    pub stopped_counts_by_line: BTreeMap<u32, u32>,
    pub breakpoint_lines: HashSet<u32>,
}

pub fn resolve_source_context(
    sess: &SessionController,
    target: &RankSet,
    spec: Option<&str>,
) -> Result<SourceContext> {
    let frames = sess.latest_frames();

    let (file_path, center_line) = if let Some(s) = spec {
        if let Ok(line_only) = s.parse::<u32>() {
            let fr = find_best_source_frame(&frames, target)
                .context("No current source location available for focused ranks")?;
            let path = resolve_frame_path(fr).context("Source file path unknown")?;
            (path, line_only)
        } else if let Some((fpart, lpart)) = s.rsplit_once(':') {
            let ln: u32 = lpart.parse().unwrap_or(1);
            (PathBuf::from(fpart), ln)
        } else {
            (PathBuf::from(s), 1)
        }
    } else {
        let fr = find_best_source_frame(&frames, target)
            .context("No current source file/line on focused ranks")?;
        let path = resolve_frame_path(fr).context("Source file path not present in DWARF")?;
        (path, fr.line.unwrap_or(1))
    };

    let content = fs::read_to_string(&file_path)
        .with_context(|| format!("Unable to read source file `{}`", file_path.display()))?;
    let lines: Vec<String> = content.lines().map(String::from).collect();

    let base_name = file_path
        .file_name()
        .map(|b| b.to_string_lossy().into_owned())
        .unwrap_or_else(|| file_path.display().to_string());

    let mut stopped_counts_by_line: BTreeMap<u32, u32> = BTreeMap::new();
    let stopped = sess.with_psets(|ps| ps.stopped().clone());
    for r in stopped.iter() {
        if let Some(fr) = frames.get(&r) {
            let matches_file = fr
                .fullname
                .as_deref()
                .is_some_and(|p| Path::new(p) == file_path)
                || fr.file.as_deref() == Some(base_name.as_str());
            if matches_file {
                if let Some(ln) = fr.line {
                    *stopped_counts_by_line.entry(ln).or_insert(0) += 1;
                }
            }
        }
    }

    let mut breakpoint_lines = HashSet::new();
    for bp in sess.breakpoints() {
        if let Some((fpart, lpart)) = bp.location.rsplit_once(':') {
            if let Ok(ln) = lpart.parse::<u32>() {
                if Path::new(fpart) == file_path
                    || Path::new(fpart)
                        .file_name()
                        .is_some_and(|b| b.to_string_lossy() == base_name)
                {
                    breakpoint_lines.insert(ln);
                }
            }
        }
    }

    Ok(SourceContext {
        file_path,
        display_name: base_name,
        center_line,
        lines,
        stopped_counts_by_line,
        breakpoint_lines,
    })
}

fn find_best_source_frame<'a>(
    frames: &'a HashMap<u32, StackFrameWire>,
    target: &RankSet,
) -> Option<&'a StackFrameWire> {
    for r in target.iter() {
        if let Some(fr) = frames.get(&r) {
            if (fr.fullname.is_some() || fr.file.is_some()) && fr.line.is_some() {
                return Some(fr);
            }
        }
    }
    frames
        .values()
        .find(|fr| (fr.fullname.is_some() || fr.file.is_some()) && fr.line.is_some())
}

fn resolve_frame_path(fr: &StackFrameWire) -> Option<PathBuf> {
    if let Some(full) = &fr.fullname {
        let p = PathBuf::from(full);
        if p.is_file() {
            return Some(p);
        }
    }
    if let Some(f) = &fr.file {
        let p = PathBuf::from(f);
        if p.is_file() {
            return Some(p);
        }
    }
    fr.fullname.as_ref().map(PathBuf::from)
}

fn format_source_listing(
    sess: &SessionController,
    target: &RankSet,
    spec: Option<&str>,
    radius: u32,
) -> Result<String> {
    let ctx = resolve_source_context(sess, target, spec)?;
    if ctx.lines.is_empty() {
        return Ok(format!("{} (empty file)", ctx.file_path.display()));
    }
    let total = ctx.lines.len() as u32;
    let start = ctx.center_line.saturating_sub(radius).max(1);
    let end = (ctx.center_line + radius).min(total);

    let mut out = vec![format!(
        "--- {} (lines {start}..{end}) ---",
        ctx.file_path.display()
    )];
    for ln in start..=end {
        let bp = if ctx.breakpoint_lines.contains(&ln) {
            "●"
        } else {
            " "
        };
        let stop_badge = match ctx.stopped_counts_by_line.get(&ln) {
            Some(&cnt) => format!("►{cnt:<3}"),
            None => "    ".to_string(),
        };
        let code = &ctx.lines[(ln - 1) as usize];
        out.push(format!("{bp}{stop_badge} {ln:>4} | {code}"));
    }
    Ok(out.join("\n"))
}

fn format_insert_errors(buckets: Vec<(RankSet, AggregatedPayload)>) -> Vec<String> {
    let mut out = Vec::new();
    for (rs, p) in sort_buckets(buckets) {
        match p {
            AggregatedPayload::Error { message } => {
                out.push(format!("{}: error: {message}", format_rank_ranges(&rs)))
            }
            AggregatedPayload::BreakInserted { resolved_loc, .. }
                if resolved_loc.contains("PENDING") =>
            {
                out.push(format!("{}: {resolved_loc}", format_rank_ranges(&rs)))
            }
            _ => {}
        }
    }
    out
}

/// Multi-line cross-rank statistics report used by `stats` / `outliers`.
pub fn format_stats_report(
    w: &mpidbg_protocol::VarStatsWire,
    s: &mpidbg_core::StatsSummary,
) -> String {
    let mut lines = Vec::new();
    let spark = mpidbg_core::sparkline(w, 48);
    lines.push(format!("{}: {spark}", w.expr));
    if s.count > 0 {
        let (mn, mnr) = s.min.unwrap();
        let (mx, mxr) = s.max.unwrap();
        lines.push(format!(
            "  n={}  min={mn:.6e} (r{mnr})  max={mx:.6e} (r{mxr})  mean={:.6e}  sd={:.6e}",
            s.count, s.mean, s.stddev
        ));
    }
    if !s.nan.is_empty() {
        lines.push(format!(
            "  NaN!  {} ({} rank(s))",
            format_rank_ranges(&s.nan),
            s.nan.len()
        ));
    }
    if !s.inf.is_empty() {
        lines.push(format!(
            "  Inf!  {} ({} rank(s))",
            format_rank_ranges(&s.inf),
            s.inf.len()
        ));
    }
    if !s.sigma_outliers.is_empty() {
        lines.push(format!(
            "  >{}σ  {}",
            mpidbg_core::var_stats::OUTLIER_SIGMA,
            format_rank_ranges(&s.sigma_outliers)
        ));
    }
    if !s.non_numeric.is_empty() {
        lines.push(format!(
            "  non-numeric on {}: {}",
            format_rank_ranges(&s.non_numeric),
            w.non_numeric_sample.as_deref().unwrap_or("")
        ));
    }
    if !s.errors.is_empty() {
        lines.push(format!(
            "  error on {}: {}",
            format_rank_ranges(&s.errors),
            w.error_sample.as_deref().unwrap_or("")
        ));
    }
    let outl = s.outliers();
    lines.push(if outl.is_empty() {
        "  outliers: none".to_string()
    } else {
        format!("  outliers: {}", format_rank_ranges(&outl))
    });
    lines.join("\n")
}

/// Formats `AggregatedPayload::FrameSelected` buckets collapsed across rank sets (`WI-031`).
pub fn format_frame_buckets(buckets: Vec<(RankSet, AggregatedPayload)>) -> String {
    let mut merged: HashMap<String, RankSet> = HashMap::new();
    for (rs, payload) in buckets {
        let desc = match payload {
            AggregatedPayload::FrameSelected { frame } => {
                let loc = match (&frame.file, frame.line) {
                    (Some(f), Some(ln)) => format!("{f}:{ln}"),
                    (Some(f), None) => f.clone(),
                    _ if frame.addr != 0 => format!("0x{:x}", frame.addr),
                    _ => "unknown".into(),
                };
                format!("#{} {} ({loc})", frame.level, frame.func)
            }
            AggregatedPayload::Error { message } => format!("<error: {message}>"),
            _ => continue,
        };
        merged
            .entry(desc)
            .and_modify(|acc| acc.union_assign(&rs))
            .or_insert(rs);
    }
    let mut ordered: Vec<(u32, String)> = merged
        .into_iter()
        .map(|(desc, rs)| {
            let min_r = rs.iter().next().unwrap_or(u32::MAX);
            (min_r, format!("{}: {desc}", format_rank_ranges(&rs)))
        })
        .collect();
    ordered.sort_by_key(|(m, _)| *m);
    if ordered.is_empty() {
        "(no stopped ranks in target scope)".into()
    } else {
        ordered
            .into_iter()
            .map(|(_, s)| s)
            .collect::<Vec<_>>()
            .join("\n")
    }
}

fn format_source_window_for_file(
    file_hint: &str,
    center_line: u32,
    highlight_lines: &BTreeMap<u32, String>,
    radius: u32,
) -> Option<String> {
    let path = PathBuf::from(file_hint);
    let content = fs::read_to_string(&path).ok()?;
    let lines: Vec<&str> = content.lines().collect();
    if lines.is_empty() {
        return None;
    }
    let total = lines.len() as u32;
    let start = center_line.saturating_sub(radius).max(1);
    let end = (center_line + radius).min(total);
    let mut out = vec![format!(
        "  --- {} (lines {start}..{end}) ---",
        path.display()
    )];
    for ln in start..=end {
        let code = lines[(ln - 1) as usize];
        let tag = highlight_lines
            .get(&ln)
            .map(|s| format!("  // <-- {s}"))
            .unwrap_or_default();
        let marker = if highlight_lines.contains_key(&ln) {
            "►"
        } else {
            " "
        };
        out.push(format!("  {marker} {ln:>4} | {code}{tag}"));
    }
    Some(out.join("\n"))
}

/// Source files that can define the functions called from `stop_file`: the same directory and its usual neighbours
/// (`../include`, `../src`, `..`), the stop file first. Bounded: 200 files, 1.5 MB each.
fn provenance_sources(stop_file: &Path) -> Vec<mpidbg_core::provenance::SourceFile> {
    const EXTS: &[&str] = &["c", "h", "cc", "cpp", "cxx", "hpp", "hh", "cu", "cuh"];
    let dir = stop_file.parent().unwrap_or(Path::new("."));
    let mut dirs: Vec<PathBuf> = vec![dir.to_path_buf()];
    for rel in ["include", "inc", "../include", "../src", ".."] {
        dirs.push(dir.join(rel));
    }
    let mut seen: HashSet<PathBuf> = HashSet::new();
    let mut out = Vec::new();
    let mut push = |p: &Path, out: &mut Vec<mpidbg_core::provenance::SourceFile>| {
        let Ok(canon) = p.canonicalize() else { return };
        if !seen.insert(canon.clone()) || out.len() >= 200 {
            return;
        }
        let ok_ext = canon
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| EXTS.contains(&e));
        let small = fs::metadata(&canon).is_ok_and(|m| m.len() <= 1_500_000);
        if !(ok_ext && small) {
            return;
        }
        if let Ok(text) = fs::read_to_string(&canon) {
            let name = canon
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            out.push(mpidbg_core::provenance::SourceFile { name, text });
        }
    };
    push(stop_file, &mut out);
    for d in dirs {
        let Ok(rd) = fs::read_dir(&d) else { continue };
        let mut names: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|e| e.path())).collect();
        names.sort();
        for p in names {
            push(&p, &mut out);
        }
    }
    out
}

/// One gdb value as shown in the provenance block. A pointer (`0x...` from MI, `(type *) 0x...` from the CLI)
/// collapses to `NULL`, `invalid pointer 0x7e1` (below 64 KiB nothing is ever mapped: a header word or an index read
/// as an address) or `non-NULL`, so ranks that hold different valid addresses still group together.
fn normalize_provenance_value(v: &str) -> String {
    let t = v.trim();
    let after = t.find("*) ").map_or(t, |p| t[p + 3..].trim_start());
    let (first, rest) = after.split_once(char::is_whitespace).unwrap_or((after, ""));
    let rest = rest.trim();
    if let Some(Ok(addr)) = first.strip_prefix("0x").map(|h| u64::from_str_radix(h, 16)) {
        return match addr {
            0 => "NULL".into(),
            a if a < 0x1_0000 => format!("invalid pointer 0x{a:x}"),
            _ if rest.is_empty() => "non-NULL".into(),
            _ => format!("non-NULL {rest}"),
        };
    }
    t.to_string()
}

/// `"NULL on [1-3]"`, `"8 on [1,3], 9 on [2]"`; `None` when no rank could evaluate the expression.
fn compact_eval_values(buckets: Vec<(RankSet, AggregatedPayload)>) -> Option<String> {
    let mut by_value: Vec<(String, RankSet)> = Vec::new();
    for (rs, payload) in buckets {
        let AggregatedPayload::EvalResult { value, .. } = payload else {
            continue;
        };
        let v = normalize_provenance_value(&value);
        match by_value.iter_mut().find(|(x, _)| *x == v) {
            Some((_, acc)) => acc.union_assign(&rs),
            None => by_value.push((v, rs)),
        }
    }
    if by_value.is_empty() {
        return None;
    }
    by_value.sort_by_key(|(_, rs)| rs.iter().next().unwrap_or(u32::MAX));
    Some(
        by_value
            .iter()
            .map(|(v, rs)| format!("{v} on {}", format_rank_ranges(rs)))
            .collect::<Vec<_>>()
            .join(", "),
    )
}

/// Value provenance of the statement the ranks are stopped at (`WI-061`): the user-function calls whose results flow
/// into it (a backward slice over the source text of the frame's function), each with its per-rank return value
/// obtained by calling it in the stopped process when that is provably free of side effects.
pub async fn provenance_report(sess: &SessionController, target: &RankSet) -> Result<String> {
    use mpidbg_core::provenance::{eval_exprs, render, SourceIndex};
    let frames = sess.latest_frames();
    let fr = target
        .iter()
        .filter_map(|r| frames.get(&r))
        .find(|f| f.line.is_some() && (f.file.is_some() || f.fullname.is_some()))
        .context(
            "no source location on the focused ranks (is a user frame selected? try `frame user`)",
        )?;
    let path = resolve_frame_path(fr).context("source file path unknown")?;
    let line = fr.line.unwrap_or(1);
    let file_name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    if !path.is_file() {
        bail!("source file `{}` is not readable here", path.display());
    }
    let index = SourceIndex::new(provenance_sources(&path));
    let Some(slice) = index.backward_slice(&fr.func, &file_name, line) else {
        bail!(
            "no definition of `{}` found in the source files around {}",
            fr.func,
            path.display()
        );
    };
    let place = format!("{file_name}:{line} ({})", slice.func);
    if slice.calls.is_empty() {
        return Ok(format!(
            "No user-function calls feed {place}: its operands come from arguments and plain expressions."
        ));
    }
    // per-rank values: one inferior call per expression, bounded overall
    let started = std::time::Instant::now();
    let mut values: HashMap<String, String> = HashMap::new();
    for expr in eval_exprs(&slice).into_iter().take(10) {
        let Some(left) = Duration::from_secs(20).checked_sub(started.elapsed()) else {
            break;
        };
        if let Ok(buckets) = tokio::time::timeout(left, sess.evaluate_expr(target, &expr)).await {
            if let Some(v) = compact_eval_values(buckets) {
                values.insert(expr, v);
            }
        }
    }
    let lines = render(&slice, &|e| values.get(e).cloned());
    let mut out = vec![format!(
        "=== Value provenance of {place}: calls whose results feed it, evaluated now on {} ===",
        format_rank_ranges(target)
    )];
    out.extend(lines);
    Ok(out.join("\n"))
}

/// Default rank-count threshold above which `why-diverged` inspects locals on representative ranks
/// per stack branch / leaf equivalence class rather than attaching GDB to every rank (`WI-089`).
/// Set `MPIDBG_REP_THRESHOLD=0` to always attach and inspect all ranks.
pub const DEFAULT_REP_THRESHOLD: usize = 16;

pub fn rep_threshold() -> usize {
    std::env::var("MPIDBG_REP_THRESHOLD")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(DEFAULT_REP_THRESHOLD)
}

pub(crate) fn pick_up_to(ranks: &RankSet, limit: usize) -> RankSet {
    let n = ranks.len() as usize;
    if limit == 0 || n <= limit {
        return ranks.clone();
    }
    let mut out = RankSet::empty();
    let vec: Vec<u32> = ranks.iter().collect();
    if limit == 1 {
        out.insert(vec[0]);
        return out;
    }
    out.insert(vec[0]);
    out.insert(vec[n - 1]);
    for i in 1..(limit - 1) {
        let idx = i * (n - 1) / (limit - 1);
        out.insert(vec[idx]);
    }
    out
}

/// Picks up to `per_branch` representative ranks from each branch of `dp` (plus any `always_include`
/// ranks such as faulting ranks) so large-scale `why-diverged` avoids attaching GDB to all ranks (`WI-089`).
pub fn select_branch_representatives(
    dp: &mpidbg_core::DivergencePoint,
    live: &RankSet,
    always_include: &RankSet,
    per_branch: usize,
) -> RankSet {
    let mut reps = RankSet::empty();
    for b in &dp.branches {
        let br = &b.ranks & live;
        reps.union_assign(&pick_up_to(&br, per_branch));
    }
    reps.union_assign(&(&dp.ranks & always_include));
    if reps.is_empty() {
        pick_up_to(&(&dp.ranks & live), per_branch.max(2))
    } else {
        reps
    }
}

/// Picks up to `per_leaf` representative ranks from each distinct *user-level* stack equivalence
/// class in `tree` (collapsing MPI/libc polling leaves into their innermost user caller so 64 ranks
/// spinning inside `opal_progress` do not spawn dozens of GDBs), capped at `max_total` (`WI-089`).
pub fn select_tree_representatives(
    tree: &ParallelStackTree,
    live: &RankSet,
    always_include: &RankSet,
    per_leaf: usize,
    max_total: usize,
) -> RankSet {
    let nodes = tree.nodes();
    let mut classes: Vec<RankSet> = Vec::new();
    // Prefer innermost user-frame nodes (a user node that has no user-frame children); fall back
    // to leaf `stopped_here` nodes when a trace has no user frames.
    let mut covered = RankSet::empty();
    for node in nodes {
        let is_user = !mpidbg_core::is_system_or_mpi_func(&node.key.func);
        let has_user_child = node.children.iter().any(|&cid| {
            nodes
                .get(cid)
                .is_some_and(|c| !mpidbg_core::is_system_or_mpi_func(&c.key.func))
        });
        if is_user && !has_user_child {
            let here = &node.ranks & live;
            if !here.is_empty() {
                covered.union_assign(&here);
                classes.push(here);
            }
        }
    }
    let uncovered = live.difference(&covered);
    if !uncovered.is_empty() {
        for node in nodes {
            let here = &node.stopped_here & &uncovered;
            if !here.is_empty() {
                classes.push(here);
            }
        }
    }
    let mut reps = live & always_include;
    let cap = if max_total == 0 {
        usize::MAX
    } else {
        max_total
    };
    for cls in classes {
        if reps.len() as usize >= cap {
            break;
        }
        let need = (cap - reps.len() as usize).min(per_leaf);
        reps.union_assign(&pick_up_to(&cls, need));
    }
    if reps.is_empty() {
        pick_up_to(live, per_leaf.max(2))
    } else {
        reps
    }
}

/// Automated rank call-stack and variable divergence analysis (`why-diverged`, `WI-032`).
pub async fn analyze_why_diverged(
    sess: &SessionController,
    target: &RankSet,
    cached_tree: Option<&ParallelStackTree>,
) -> Result<String> {
    use mpidbg_protocol::FrameSelector;

    let live = target.difference(&sess.exited_ranks());
    if live.is_empty() {
        return Ok("No live ranks in scope to analyze for divergence.".into());
    }
    let rep_limit = rep_threshold();
    // Faulting ranks are always inspected, but a mass fault (a memory-threshold stop marks every rank of the node
    // faulting) must not defeat the representative sampling: above the threshold a spread of them stands for all.
    let faulting = {
        let all_faulting = sess.with_psets(|ps| ps.faulting().clone());
        if rep_limit > 0 && all_faulting.len() as usize > rep_limit {
            pick_up_to(&all_faulting, rep_limit)
        } else {
            all_faulting
        }
    };

    let owned_tree;
    let tree = match cached_tree {
        Some(t) if !t.nodes().is_empty() => t,
        _ => {
            owned_tree = sess.fetch_parallel_stack_tree(&live, 32).await;
            &owned_tree
        }
    };

    let all_div = tree.find_divergence_points();
    let user_div: Vec<_> = all_div.iter().filter(|dp| dp.is_user_frame).collect();
    let chosen_div: Vec<&mpidbg_core::DivergencePoint> = if !user_div.is_empty() {
        user_div
    } else {
        all_div.iter().collect()
    };

    let mut out = Vec::new();
    let mut reported_vars = false;
    let mut mutated_frame_ranks = RankSet::empty();

    for dp in chosen_div.into_iter().take(3) {
        let scoped_ranks = &dp.ranks & &live;
        if scoped_ranks.len() < 2 {
            continue;
        }
        let loc_str = dp.file.as_deref().unwrap_or("unknown");
        out.push(format!(
            "=== Call-Stack Divergence in `{}` ({loc_str}) — {} ranks {} ===",
            dp.func,
            scoped_ranks.len(),
            format_rank_ranges(&scoped_ranks)
        ));

        let mut line_highlights: BTreeMap<u32, String> = BTreeMap::new();
        for b in &dp.branches {
            let br_ranks = &b.ranks & &live;
            if br_ranks.is_empty() {
                continue;
            }
            let r_str = format_rank_ranges(&br_ranks);
            let call_ln = b
                .caller_line
                .map(|l| {
                    line_highlights
                        .entry(l)
                        .and_modify(|s| s.push_str(&format!(", {r_str} -> {}", b.func)))
                        .or_insert_with(|| format!("{r_str} -> {}", b.func));
                    format!(" at line {l}")
                })
                .unwrap_or_default();
            let leaf_suffix = if !b.leaf_summary.is_empty() && b.leaf_summary != b.func {
                format!(" -> leaf {}", b.leaf_summary)
            } else {
                String::new()
            };
            out.push(format!(
                "  ├─► {r_str} ({} rank(s)){call_ln}: `{}`{leaf_suffix}",
                br_ranks.len(),
                b.func
            ));
        }

        // Select the common caller frame across ranks in `inspect_ranks` so local variables in
        // `dp.func` can be compared directly even when branches have different call-stack depths.
        // Above `rep_limit`, sample representatives per branch via the stack tree (`WI-089`) so
        // large jobs do not attach a full GDB process to every rank.
        let sampled = rep_limit > 0 && (scoped_ranks.len() as usize) > rep_limit;
        let inspect_ranks = if sampled {
            select_branch_representatives(dp, &live, &faulting, 2)
        } else {
            scoped_ranks.clone()
        };
        if sampled {
            out.push(format!(
                "  (locals sampled on {} representative rank(s) {} across {} branch(es) of {} ranks; set MPIDBG_REP_THRESHOLD=0 for all)",
                inspect_ranks.len(),
                format_rank_ranges(&inspect_ranks),
                dp.branches.len(),
                scoped_ranks.len()
            ));
        }
        let _ = sess
            .select_frame(&inspect_ranks, FrameSelector::Function(dp.func.clone()))
            .await;
        mutated_frame_ranks.union_assign(&inspect_ranks);
        let vars = fetch_collapsed_locals(sess, &inspect_ranks).await;
        let (opt_out, total_vars) = optimized_out_counts(&vars);
        let (readable_vars, unreadable_vars) = partition_unreadable_vars(vars);
        let (divergent, uniform): (Vec<_>, Vec<_>) =
            readable_vars.into_iter().partition(var_is_divergent);

        if !divergent.is_empty() {
            reported_vars = true;
            out.push(format!("  Divergent Variables in `{}`:", dp.func));
            push_divergent_vars(&mut out, &divergent);
        }
        if !uniform.is_empty() {
            let summary: Vec<String> = uniform
                .iter()
                .filter_map(|cv| {
                    cv.buckets
                        .first()
                        .map(|(_, v)| format!("{} = {v}", cv.name))
                })
                .collect();
            out.push(format!(
                "  Uniform Variables in `{}`: {}",
                dp.func,
                summary.join(", ")
            ));
        }
        if !unreadable_vars.is_empty() {
            out.push(format!(
                "  Unreadable locals in `{}` (GDB): {}",
                dp.func,
                unreadable_vars.join(", ")
            ));
        }
        if opt_out > 0 && total_vars > 0 {
            out.push(format!(
                "  Optimized-out locals in `{}`: {opt_out}/{total_vars}",
                dp.func
            ));
        }

        // Try to resolve full path for `dp.file` from `dp.fullname`, `latest_frames`, or `dp.file`.
        let frames = sess.latest_frames();
        let file_path_str = dp
            .fullname
            .clone()
            .or_else(|| {
                scoped_ranks
                    .iter()
                    .find_map(|r| frames.get(&r).and_then(resolve_frame_path))
                    .map(|p| p.to_string_lossy().into_owned())
            })
            .or_else(|| dp.file.clone());
        let center_ln = line_highlights.keys().next().copied().unwrap_or(1);
        if let Some(f_str) = file_path_str {
            if let Some(src_win) =
                format_source_window_for_file(&f_str, center_ln, &line_highlights, 5)
            {
                out.push(src_win);
            }
        }
    }

    // Only query innermost user-frame locals when branch divergence did not already report
    // divergent variables (avoids redundant GDB attaches across all ranks/leaves, `WI-089`).
    if out.is_empty() || !reported_vars {
        let leaf_sampled = rep_limit > 0 && (live.len() as usize) > rep_limit;
        let leaf_inspect = if leaf_sampled {
            select_tree_representatives(tree, &live, &faulting, 2, rep_limit)
        } else {
            live.clone()
        };
        let leaf_buckets = sess
            .select_frame(&leaf_inspect, FrameSelector::InnermostUser)
            .await;
        let leaf_vars = fetch_collapsed_locals(sess, &leaf_inspect).await;
        let (leaf_opt_out, leaf_total_vars) = optimized_out_counts(&leaf_vars);
        let (leaf_readable, leaf_unreadable) = partition_unreadable_vars(leaf_vars);
        let leaf_divergent: Vec<_> = leaf_readable.into_iter().filter(var_is_divergent).collect();

        if out.is_empty() {
            out.push(format!(
                "=== No Call-Stack Branch Divergence Across {} Ranks {} ===",
                live.len(),
                format_rank_ranges(&live)
            ));
            if leaf_sampled {
                out.push(format!(
                    "  (locals sampled on {} representative rank(s) {} across {} ranks; set MPIDBG_REP_THRESHOLD=0 for all)",
                    leaf_inspect.len(),
                    format_rank_ranges(&leaf_inspect),
                    live.len()
                ));
            }
            out.push(format_frame_buckets(leaf_buckets));
        }

        if !leaf_divergent.is_empty() && !reported_vars {
            out.push("  Divergent Variables in Innermost User Frame(s):".into());
            push_divergent_vars(&mut out, &leaf_divergent);
        } else if out.len() <= 2 && leaf_divergent.is_empty() {
            out.push(
                "  All local variables in the innermost user frame are identical across ranks."
                    .into(),
            );
        }
        if !leaf_unreadable.is_empty() {
            out.push(format!(
                "  Unreadable locals (GDB): {}",
                leaf_unreadable.join(", ")
            ));
        }
        if leaf_opt_out > 0 && leaf_total_vars > 0 {
            out.push(format!(
                "  Optimized-out locals: {leaf_opt_out}/{leaf_total_vars}"
            ));
        }
    } else if !mutated_frame_ranks.is_empty() {
        // Restore any representative ranks whose selected frame was moved to an LCA caller
        // back to their innermost user frame so follow-up commands (e.g. `provenance`, `locals`)
        // inspect the actual faulting/stopped statement without attaching any new GDBs.
        let _ = sess
            .select_frame(&mutated_frame_ranks, FrameSelector::InnermostUser)
            .await;
    }

    // Program state kept in globals that diverged between ranks (`WI-074`): a loop bound or level
    // count that one rank changed alone is invisible in the locals above. `MPIDBG_NO_GLOBALS=1`
    // leaves the section out (for timing comparisons, or a binary whose DWARF is too large).
    if live.len() >= 2 && std::env::var_os("MPIDBG_NO_GLOBALS").is_none() {
        let globals = fetch_collapsed_globals(sess, &live).await;
        out.extend(format_divergent_globals(&globals, 10));
    }

    Ok(out.join("\n"))
}

/// Side-by-side frame and local variable comparison between two process sets (`diff-ranks`, `WI-032`).
pub async fn analyze_diff_ranks(
    sess: &SessionController,
    label_a: &str,
    ranks_a: &RankSet,
    label_b: &str,
    ranks_b: &RankSet,
) -> Result<String> {
    use mpidbg_protocol::FrameSelector;

    let mut combined = ranks_a.clone();
    combined.union_assign(ranks_b);
    let combined = combined.difference(&sess.exited_ranks());
    if combined.is_empty() {
        return Ok("No live stopped ranks in the specified process sets.".into());
    }

    // If any rank in `combined` is still at a system/MPI leaf frame #0, select InnermostUser
    // so `diff-ranks` compares user-code frames and variables out of the box.
    let needs_user_frame = {
        let frames = sess.latest_frames();
        combined.iter().any(|r| {
            frames
                .get(&r)
                .is_some_and(|fr| fr.level == 0 && !mpidbg_core::is_user_frame(fr))
        })
    };
    if needs_user_frame {
        let _ = sess
            .select_frame(&combined, FrameSelector::InnermostUser)
            .await;
    }

    let mut out = vec![format!(
        "=== Rank Comparison: {label_a} ({}) vs {label_b} ({}) ===",
        format_rank_ranges(ranks_a),
        format_rank_ranges(ranks_b)
    )];

    let frames = sess.latest_frames();
    let describe_frame_set = |rs: &RankSet| -> String {
        let mut groups: BTreeMap<String, RankSet> = BTreeMap::new();
        for r in rs.iter() {
            if let Some(fr) = frames.get(&r) {
                let loc = match (&fr.file, fr.line) {
                    (Some(f), Some(ln)) => format!("{f}:{ln}"),
                    (Some(f), None) => f.clone(),
                    _ => format!("0x{:x}", fr.addr),
                };
                let desc = format!("#{} {} ({loc})", fr.level, fr.func);
                groups
                    .entry(desc)
                    .and_modify(|s| {
                        s.insert(r);
                    })
                    .or_insert_with(|| RankSet::singleton(r));
            }
        }
        groups
            .into_iter()
            .map(|(d, s)| format!("{}: {d}", format_rank_ranges(&s)))
            .collect::<Vec<_>>()
            .join("; ")
    };

    out.push(format!(
        "  Frame {label_a}: {}",
        describe_frame_set(ranks_a)
    ));
    out.push(format!(
        "  Frame {label_b}: {}",
        describe_frame_set(ranks_b)
    ));

    let vars_a = fetch_collapsed_locals(sess, ranks_a).await;
    let vars_b = fetch_collapsed_locals(sess, ranks_b).await;

    let mut all_names: Vec<String> = Vec::new();
    for v in vars_a.iter().chain(vars_b.iter()) {
        if !all_names.contains(&v.name) {
            all_names.push(v.name.clone());
        }
    }

    let map_a: HashMap<&str, &CollapsedVar> = vars_a.iter().map(|v| (v.name.as_str(), v)).collect();
    let map_b: HashMap<&str, &CollapsedVar> = vars_b.iter().map(|v| (v.name.as_str(), v)).collect();

    let fmt_buckets = |cv: Option<&&CollapsedVar>| -> String {
        let Some(cv) = cv else {
            return "<not in frame>".into();
        };
        if cv.buckets.len() == 1 {
            cv.buckets[0].1.clone()
        } else {
            cv.buckets
                .iter()
                .map(|(rs, val)| format!("{}={val}", format_rank_ranges(rs)))
                .collect::<Vec<_>>()
                .join(", ")
        }
    };

    let mut diff_lines = Vec::new();
    let mut same_lines = Vec::new();
    for name in &all_names {
        let va = fmt_buckets(map_a.get(name.as_str()));
        let vb = fmt_buckets(map_b.get(name.as_str()));
        if va != vb {
            diff_lines.push(format!("    {name}: {label_a}={va}  |  {label_b}={vb}"));
        } else {
            same_lines.push(format!("{name}={va}"));
        }
    }

    if !diff_lines.is_empty() {
        out.push("  Differing Variables:".into());
        out.extend(diff_lines);
    } else {
        out.push("  Differing Variables: (none)".into());
    }
    if !same_lines.is_empty() {
        out.push(format!("  Identical Variables: {}", same_lines.join(", ")));
    }

    Ok(out.join("\n"))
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
  array <expr> local=6x5 halo=1 grid=cart('g')|4x4 [type=f64 order=c|f where=$val>x slice=k save=a.npy|csv view=heat|table|stats]
                               Stitch a block-decomposed array across ranks (halo stripped) into a heatmap/.npy
  comms [translate <c|world> <r>]  Communicators (names from MPI_Comm_set_name), Cartesian grids, RMA windows;
                               pset exprs: comm('ocean')[0..3], cart[*, 0], cart('grid')[1, 0..2]
  mqs (queues)                 MPI message queues: pending sends, posted receives, unexpected
  deadlock                     Wait-for graph over message queues; reports cycles, sets $deadlocked
  heap                         Per-rank live heap sparkline + single-rank leak detection
  sanitizers                   De-duplicated ASan/UBSan findings with rank sets
  set show-system-threads on   Include MPI/UCX/PMIx/CUDA helper threads in stack trees
  @[0-3].omp <cmd>             Thread-qualified scope: .main | .omp | .tN (GDB thread) for print, locals, bt
  print <expr> (p)             Rank-deduplicated expression evaluation (`[0-6]: x = 10`)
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
                expr: "resid + 1".into()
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
            DebugCommand::WhyDiverged
        );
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
}
