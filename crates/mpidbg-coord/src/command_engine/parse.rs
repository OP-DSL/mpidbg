use super::*;

/// Display format for `x` / `examine`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExamineFormat {
    Hex,
    Signed,
    Unsigned,
    Float,
    Char,
    Binary,
}

/// Element size (in bytes) for `x` / `examine`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExamineUnit {
    Byte,
    Half,
    Word,
    Giant,
}

impl ExamineUnit {
    pub fn byte_size(self) -> usize {
        match self {
            Self::Byte => 1,
            Self::Half => 2,
            Self::Word => 4,
            Self::Giant => 8,
        }
    }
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
        format: Option<char>,
    },
    /// Mutate an inferior variable across the scoped ranks (`assign <lhs> = <rhs>`).
    Assign {
        lhs: String,
        rhs: String,
    },
    /// Pin an expression to be re-evaluated at every stop (`display [<expr>]`).
    Display {
        expr: Option<String>,
    },
    /// Remove a pinned display expression (`undisplay <id|all>`).
    Undisplay {
        target: String,
    },
    /// Set a temporary breakpoint at `location`, continue, and stop when reached (`until <loc>`).
    Until {
        location: String,
    },
    /// Raw memory inspection (`x[/N[f][u]] <addr_expr>`, `examine`).
    Examine {
        count: u32,
        format: ExamineFormat,
        unit: ExamineUnit,
        expr: String,
    },
    /// Disassemble `count` instructions starting at `$pc` (`disas [N]`).
    Disassemble {
        count: u32,
    },
    /// Inspect general-purpose registers across scoped ranks (`regs [filter]`, `info regs`).
    Registers {
        filter: Option<String>,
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
    /// Automated rank call-stack and variable divergence analysis (`why-diverged [--json]`) (`WI-032`, `WI-100`).
    WhyDiverged {
        json: bool,
    },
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
            } else if sub.starts_with("reg") {
                let filter = rest_raw
                    .split_once(char::is_whitespace)
                    .map(|(_, f)| f.trim())
                    .filter(|f| !f.is_empty())
                    .map(String::from);
                DebugCommand::Registers { filter }
            } else if sub.starts_with("set") || sub.starts_with("pset") {
                DebugCommand::ViewSet { name: None }
            } else {
                bail!("Unknown `info` subcommand `{rest_raw}` (try `info break`, `info locals`, `info frame`, `info ranks`, `info regs`)");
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
        "why-diverged" | "why_diverged" | "diverged" | "why" => {
            let trimmed = rest_raw.trim();
            let json = match trimmed {
                "" => false,
                "--json" => true,
                other => bail!("Usage: why-diverged [--json] (got `{other}`)"),
            };
            DebugCommand::WhyDiverged { json }
        }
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
            let (format, expr) = parse_print_args(rest_raw)?;
            DebugCommand::Print { expr, format }
        }
        v if v.starts_with("print/") || v.starts_with("p/") => {
            let spec = v.split_once('/').map(|(_, s)| s).unwrap_or("");
            let format = parse_print_format_char(spec)?;
            if rest_raw.is_empty() {
                bail!("Usage: print /<x|X|d|u|o|t|c> <expression>");
            }
            DebugCommand::Print {
                expr: rest_raw.to_string(),
                format: Some(format),
            }
        }
        "assign" | "set-var" | "setvar" => {
            let (lhs, rhs) = parse_assign_args(rest_raw)?;
            DebugCommand::Assign { lhs, rhs }
        }
        "display" | "disp" => DebugCommand::Display {
            expr: if rest_raw.is_empty() {
                None
            } else {
                Some(rest_raw.to_string())
            },
        },
        "undisplay" | "undisp" => {
            if rest_raw.is_empty() {
                bail!("Usage: undisplay <id|all>");
            }
            DebugCommand::Undisplay {
                target: rest_raw.to_string(),
            }
        }
        "until" | "u" => {
            if rest_raw.is_empty() {
                bail!("Usage: until <file:line|function>");
            }
            DebugCommand::Until {
                location: rest_raw.to_string(),
            }
        }
        "x" | "examine" => {
            let (spec, expr) = if let Some(after_slash) = rest_raw.strip_prefix('/') {
                match after_slash.split_once(char::is_whitespace) {
                    Some((s, e)) => (s.trim(), e.trim()),
                    None => (after_slash.trim(), ""),
                }
            } else {
                ("", rest_raw)
            };
            if expr.is_empty() {
                bail!("Usage: x[/N[f][u]] <addr_expr>");
            }
            let (count, format, unit) = parse_examine_spec(spec)?;
            DebugCommand::Examine {
                count,
                format,
                unit,
                expr: expr.to_string(),
            }
        }
        v if v.starts_with("x/") || v.starts_with("examine/") => {
            let spec = v.split_once('/').map(|(_, s)| s).unwrap_or("");
            if rest_raw.is_empty() {
                bail!("Usage: x[/N[f][u]] <addr_expr>");
            }
            let (count, format, unit) = parse_examine_spec(spec)?;
            DebugCommand::Examine {
                count,
                format,
                unit,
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
        "disas" | "disassemble" => {
            let count = if rest_raw.is_empty() {
                16u32
            } else {
                let n: u32 = rest_raw
                    .parse()
                    .with_context(|| format!("Usage: disas [N] (got `{rest_raw}`)"))?;
                if n == 0 {
                    bail!("Usage: disas [N] (N must be >= 1)");
                }
                n
            };
            DebugCommand::Disassemble { count }
        }
        "regs" | "registers" => DebugCommand::Registers {
            filter: if rest_raw.is_empty() {
                None
            } else {
                Some(rest_raw.to_string())
            },
        },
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
            DebugCommand::Print { .. }
                | DebugCommand::Assign { .. }
                | DebugCommand::Locals
                | DebugCommand::StackTree { .. }
        )
    {
        bail!(
            "thread qualifier (`.omp`, `.main`, `.tN`) applies to print, assign, locals and bt only"
        );
    }
    Ok(Some(ScopedCommand {
        scope_pset,
        thread,
        cmd,
    }))
}

fn parse_print_format_char(spec: &str) -> Result<char> {
    let mut chars = spec.chars();
    match (chars.next(), chars.next()) {
        (Some(c @ ('x' | 'X' | 'd' | 'u' | 'o' | 't' | 'c')), None) => Ok(c),
        _ => bail!("invalid print format `/{spec}` (expected /x, /X, /d, /u, /o, /t, or /c)"),
    }
}

fn parse_print_args(rest: &str) -> Result<(Option<char>, String)> {
    if rest.is_empty() {
        bail!("Usage: print [/<x|X|d|u|o|t|c>] <expression>");
    }
    if let Some(after_slash) = rest.strip_prefix('/') {
        let Some((spec, expr)) = after_slash.split_once(char::is_whitespace) else {
            bail!("Usage: print /<x|X|d|u|o|t|c> <expression>");
        };
        let fmt = parse_print_format_char(spec)?;
        let expr = expr.trim();
        if expr.is_empty() {
            bail!("Usage: print /<x|X|d|u|o|t|c> <expression>");
        }
        return Ok((Some(fmt), expr.to_string()));
    }
    Ok((None, rest.to_string()))
}

/// Splits `<lhs> = <rhs>` on the first standalone `=` outside quotes and brackets, ignoring
/// comparison operators (`==`, `!=`, `<=`, `>=`).
fn parse_assign_args(rest: &str) -> Result<(String, String)> {
    let bytes = rest.as_bytes();
    let mut paren = 0i32;
    let mut bracket = 0i32;
    let mut in_single = false;
    let mut in_double = false;
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'\'' if !in_double => in_single = !in_single,
            b'"' if !in_single => in_double = !in_double,
            b'(' if !in_single && !in_double => paren += 1,
            b')' if !in_single && !in_double => paren -= 1,
            b'[' if !in_single && !in_double => bracket += 1,
            b']' if !in_single && !in_double => bracket -= 1,
            b'=' if !in_single && !in_double && paren == 0 && bracket == 0 => {
                let prev = if i > 0 { bytes[i - 1] } else { 0 };
                let next = if i + 1 < bytes.len() { bytes[i + 1] } else { 0 };
                if prev == b'=' || prev == b'!' || prev == b'<' || prev == b'>' || next == b'=' {
                    continue;
                }
                let lhs = rest[..i].trim();
                let rhs = rest[i + 1..].trim();
                if lhs.is_empty() || rhs.is_empty() {
                    bail!("Usage: assign <variable> = <value>");
                }
                return Ok((lhs.to_string(), rhs.to_string()));
            }
            _ => {}
        }
    }
    bail!("Usage: assign <variable> = <value>")
}

/// Parses GDB-style examine modifiers: `[count][format][unit]` (e.g. `16gx`, `8f`, `4wx`, `32cb`).
pub fn parse_examine_spec(spec: &str) -> Result<(u32, ExamineFormat, ExamineUnit)> {
    let s = spec.trim();
    let num_end = s.find(|c: char| !c.is_ascii_digit()).unwrap_or(s.len());
    let count: u32 = if num_end > 0 {
        let n: u32 = s[..num_end]
            .parse()
            .map_err(|_| anyhow::anyhow!("invalid examine count in `/{s}`"))?;
        n.clamp(1, 256)
    } else {
        4
    };
    let mut format = ExamineFormat::Hex;
    let mut unit = ExamineUnit::Word;
    for ch in s[num_end..].chars() {
        match ch {
            'x' | 'X' => format = ExamineFormat::Hex,
            'd' => format = ExamineFormat::Signed,
            'u' => format = ExamineFormat::Unsigned,
            'f' => format = ExamineFormat::Float,
            'c' => format = ExamineFormat::Char,
            't' => format = ExamineFormat::Binary,
            'b' => unit = ExamineUnit::Byte,
            'h' => unit = ExamineUnit::Half,
            'w' => unit = ExamineUnit::Word,
            'g' => unit = ExamineUnit::Giant,
            other => bail!(
                "invalid examine modifier `{other}` in `/{s}` (formats: x d u f c t; units: b h w g)"
            ),
        }
    }
    let max_count = (4096 / unit.byte_size()) as u32;
    Ok((count.min(max_count.max(1)), format, unit))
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
