use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use mpidbg_coord::{
    locate_daemon_binary, CommandEngine, CommandOutcome, SessionController, TreeConfig,
};
use std::fs;
use std::io::{self, BufRead, IsTerminal, Write};
use std::path::PathBuf;
use std::sync::Arc;

mod dap;
mod diff_run;
mod mcp;
mod repeat;
mod session_server;

#[derive(Debug, Parser)]
#[command(
    name = "mpidbg",
    version,
    about = "Scalable open-source distributed MPI debugger (TUI + CLI)"
)]
struct Cli {
    /// Start in line-mode CLI (`gdb4hpc`-style REPL) instead of the split-pane TUI.
    #[arg(long)]
    cli: bool,

    /// Execute command file(s) / piped commands non-interactively and exit cleanly.
    #[arg(long)]
    batch: bool,

    /// Execute debugger commands from `<FILE>` on startup (may be passed multiple times).
    #[arg(short = 'x', long = "command-file")]
    command_files: Vec<PathBuf>,

    /// Unattended run (no TTY, e.g. inside `sbatch`): run `-x` scripts, then `continue` until
    /// exit / fault / hang / `--max-time`, and write an HTML + JSON logbook (`-o`).
    #[arg(long)]
    offline: bool,

    /// Agent-friendly triage mode (`WI-034`): implies `--offline` and emits a token-compact
    /// (`<= 1,500` tokens) structured Markdown root-cause digest to stdout and `<output>.md`.
    #[arg(long)]
    agent: bool,

    /// With `--agent`, emit a schema'd JSON triage digest (`schema_version = 1`, `WI-064`) to
    /// stdout and `<output>.digest.json` next to `<output>.md`.
    #[arg(long)]
    json: bool,

    /// Report base path for `--offline` (`<base>.html` + `<base>.json`).
    #[arg(short = 'o', long = "output", default_value = "mpidbg-report")]
    output: PathBuf,

    /// `--offline`: declare a suspected deadlock after this many seconds without a stop/exit.
    #[arg(long, default_value_t = 30)]
    hang_timeout: u64,

    /// `--offline`: overall cap (seconds) for the automatic continue phase.
    #[arg(long, default_value_t = 600)]
    max_time: u64,

    /// `--offline`: take a Parallel Stack Tree snapshot every N seconds while ranks run (0 = off).
    #[arg(long, default_value_t = 0)]
    sample_interval: u64,

    /// Where `run` leaves the ranks: `mpi-init` (default: right after MPI_Init returns, so MPI
    /// start-up is part of `run`), `main` (start of main / Fortran program) or `hold` (process entry).
    /// `--offline` and `--agent` always use `hold` (they continue immediately). Also `MPIDBG_START_AT`.
    #[arg(long, value_name = "WHERE")]
    start_at: Option<String>,

    /// Record this CLI/batch session (commands, outputs, events) into `<path>.html` + `<path>.json`.
    #[arg(long)]
    logbook: Option<PathBuf>,

    /// `--offline`/`--agent` with `run`: run the job up to N times and stop at the first run that does not complete,
    /// printing that run's digest and the failure rate seen so far (`WI-062`). Each run writes `<output>-run<K>`.
    /// Put `-o` before `run`.
    #[arg(long, value_name = "N")]
    repeat: Option<u32>,

    /// Pause for a random time of up to US microseconds at every MPI point-to-point call, collective and completion
    /// (needs `run --msgq`), to make rare message orderings likely (`WI-062`). Same as `MPIDBG_JITTER_US=US`.
    #[arg(long, value_name = "US")]
    jitter: Option<u64>,

    /// `--offline`/`--agent`: also stop at the first call of this function, which raises an error (`FUNC` or
    /// `FUNC if COND`; repeatable). PETSc `PetscError` and LAMMPS `Error::one`/`Error::all` are always armed; the
    /// stop keeps the failing frame and its locals, which the library unwinds before the job aborts (`WI-073`).
    #[arg(long, value_name = "FUNC")]
    raise_break: Vec<String>,

    /// `--offline`/`--agent`: do not arm the first-raise breakpoints (`WI-073`).
    #[arg(long)]
    no_raise_break: bool,

    /// `--offline`/`--agent` with `run --heap`: maximum leaking ranks shown in the exit leak report (`WI-078`).
    #[arg(long, default_value_t = 8, value_name = "N")]
    leak_report_top_ranks: usize,

    /// `--offline`/`--agent` with `run --heap`: maximum leaking allocation locations shown (`WI-078`).
    #[arg(long, default_value_t = 10, value_name = "N")]
    leak_report_top_locations: usize,

    /// `--offline`/`--agent` with `run --heap`: maximum leaking call paths shown (`WI-078`).
    #[arg(long, default_value_t = 5, value_name = "N")]
    leak_report_top_call_paths: usize,

    /// `--offline`/`--agent` with `run --heap`: export the exit leak report CSV to this path (`WI-078`).
    #[arg(long, value_name = "FILE")]
    leak_report_csv: Option<PathBuf>,

    /// Suppress `--heap-check` errors or exit leak sites matching a rule (`func:pat`, `file:f[:line]`,
    /// `alloc:pat`, `free:pat`, `KIND:clause`) or a suppression file path (repeatable, `WI-084`).
    #[arg(long = "heap-suppress", global = true, value_name = "RULE_OR_FILE")]
    heap_suppress: Vec<String>,

    /// Custom pool/arena allocator function name(s) credited to their callers (comma-separated or
    /// repeatable; implies `--heap` when launching, `WI-083`).
    #[arg(
        long = "heap-custom-alloc",
        global = true,
        value_delimiter = ',',
        value_name = "FUNCS"
    )]
    heap_custom_alloc: Vec<String>,

    /// (internal, used by `diff-run`) trace the job's functions and write the counters to this file.
    #[arg(long, hide = true)]
    trace_out: Option<PathBuf>,
    /// (internal) only functions whose name or file contains one of these.
    #[arg(long, hide = true, value_delimiter = ',')]
    trace_match: Vec<String>,
    #[arg(long, hide = true, default_value_t = 1500)]
    trace_max_funcs: u32,
    #[arg(long, hide = true, default_value_t = 2000)]
    trace_call_limit: u64,

    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Launch a parallel MPI application under debugger control (`mpidbg run -- srun -n 8 ./app`).
    Run {
        /// Track per-rank heap usage (LD_PRELOAD allocator counter).
        #[arg(long)]
        heap: bool,
        /// Preloaded heap error checking without rebuild (`fast`, `balanced`, `thorough`, `guard-after`, `guard-before`, `free-protect`, `interval=N`; implies `--heap`; `WI-079`).
        #[arg(long, value_name = "SPEC")]
        heap_check: Option<String>,
        /// Capture ASan/UBSan reports per rank for de-duplication.
        #[arg(long)]
        sanitizers: bool,
        /// Run target under NVIDIA `compute-sanitizer` (`memcheck` default, or `racecheck`/`initcheck`/`synccheck`) and aggregate reports across ranks (`WI-082`).
        #[arg(long, num_args = 0..=1, default_missing_value = "memcheck", value_name = "TOOL")]
        gpu_memcheck: Option<String>,
        /// Track MPI point-to-point queues with the PMPI tracker (unexpected messages, waits).
        #[arg(long)]
        msgq: bool,
        /// Stop (or warn with `:warn`) before OS OOM kill when node/cgroup memory or per-node job
        /// memory crosses this threshold (`85%`, `4G`, `512MiB`, `80%:warn`; `WI-081`).
        #[arg(long, value_name = "SPEC")]
        mem_threshold: Option<String>,
        #[arg(required = true, trailing_var_arg = true)]
        argv: Vec<String>,
    },
    /// Record every rank of an MPI job with `rr` (`mpidbg record --out DIR -- mpirun -np 4 ./app`).
    /// Needs `rr` on every node and `perf_event_paranoid <= 1`; Open MPI is pinned to `self,tcp`.
    Record {
        /// Directory receiving one `rank-<R>` trace per rank.
        #[arg(long)]
        out: PathBuf,
        #[arg(required = true, trailing_var_arg = true)]
        argv: Vec<String>,
    },
    /// Debug a recording made by `mpidbg record`: ranks start at the beginning of their trace and
    /// support `reverse-continue`, `reverse-next`, `reverse-step`, `reverse-finish` and watchpoints.
    Replay {
        /// Directory given to `mpidbg record --out`.
        dir: PathBuf,
        /// Optional path of the application binary (symbols are otherwise taken from the trace).
        app: Option<String>,
    },
    /// Post-mortem triage of ELF core files from a crashed MPI job (`mpidbg core ./app cores/`).
    Core {
        /// Path to the application executable matching the core files.
        exe: PathBuf,
        /// Core file paths or directories containing ELF `ET_CORE` dumps.
        #[arg(required = true)]
        cores: Vec<PathBuf>,
    },
    /// Attach to an already-running job: Slurm (`mpidbg attach --job <JOBID>`) or PBS
    /// (`mpidbg attach --pbs-job <JOBID>`, OpenPBS / PBS Professional / Torque).
    Attach {
        #[arg(long, required_unless_present = "pbs_job", conflicts_with = "pbs_job")]
        job: Option<u64>,
        #[arg(long)]
        pbs_job: Option<String>,
        /// Inject `libmpidbg_heap_tracker.so` into attached ranks via GDB inferior call (`WI-085`).
        #[arg(long)]
        heap: bool,
        /// Optional `--heap-check` spec when injecting the heap tracker at attach time (`WI-085`).
        #[arg(long, value_name = "SPEC")]
        heap_check: Option<String>,
    },
    /// Print link-time flags to embed `libmpidbg_heap_tracker_static.a` into statically linked or
    /// no-`LD_PRELOAD` executables (`WI-085`), e.g. `mpicc app.c $(mpidbg heap-link-flags)`.
    HeapLinkFlags,
    /// Differential run for silent wrong results (`WI-060`): trace the application's functions
    /// with the launch given and again at another rank count (default 1), and report the first
    /// function, in call order, whose results differ.
    /// `mpidbg diff-run -- mpirun -np 4 ./bin/app --case default`
    DiffRun {
        /// Rank count of the reference run, which should give the right answer.
        #[arg(long, default_value_t = 1)]
        ref_np: u32,
        /// The reference run's whole launch command, when it cannot be derived by changing the rank count.
        #[arg(long)]
        ref_cmd: Option<String>,
        /// Only trace functions whose name or source file contains one of these (comma separated).
        #[arg(long = "match", value_delimiter = ',')]
        terms: Vec<String>,
        /// Upper bound on the number of functions traced (the largest are kept).
        #[arg(long, default_value_t = 1500)]
        max_funcs: u32,
        /// A function called this often stops being traced and is not compared.
        #[arg(long, default_value_t = 2000)]
        call_limit: u64,
        /// Relative tolerance when comparing sums of return values.
        #[arg(long, default_value_t = 1e-8)]
        rtol: f64,
        /// Most differing functions listed.
        #[arg(long, default_value_t = 12)]
        max_lines: usize,
        /// Cap (seconds) on each of the two traced runs.
        #[arg(long, default_value_t = 600)]
        max_time: u64,
        #[arg(required = true, trailing_var_arg = true)]
        argv: Vec<String>,
    },
    /// Persistent background debug session (`mpidbg session start|exec|status|stop`) for coding agents (`WI-035`).
    Session {
        #[command(subcommand)]
        action: session_server::SessionAction,
    },
    /// Run the Model Context Protocol (MCP) JSON-RPC 2.0 server over stdio (`WI-091`).
    Mcp,
    /// Run the Debug Adapter Protocol (DAP) server over stdio for VS Code Remote-SSH (`WI-095`).
    Dap,
}

#[tokio::main]
async fn main() -> Result<()> {
    // Logs go to stderr: stdout carries the digest (and with `--json` or `mpidbg mcp`, a JSON document or the
    // protocol stream), so a `RUST_LOG=info` in the environment must not put log lines in front of it.
    let _ = tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .try_init();

    let cli = Cli::parse();
    let daemon_bin = locate_daemon_binary();
    if let Some(us) = cli.jitter {
        std::env::set_var("MPIDBG_JITTER_US", us.to_string());
    }
    if let Some(n) = cli.repeat {
        if !(cli.offline || cli.agent) || !matches!(&cli.command, Some(Commands::Run { .. })) {
            anyhow::bail!(
                "--repeat needs `--agent` or `--offline` and a `run -- <launcher> <app>` command"
            );
        }
        let out = cli.output.clone();
        return tokio::task::spawn_blocking(move || repeat::run(n, &out)).await?;
    }

    if let Some(Commands::Session { action }) = &cli.command {
        return session_server::handle_session_command(
            action.clone(),
            &daemon_bin,
            &cli.heap_suppress,
            &cli.heap_custom_alloc,
        )
        .await;
    }

    if matches!(&cli.command, Some(Commands::Mcp)) {
        return mcp::run_mcp_stdio().await;
    }

    if matches!(&cli.command, Some(Commands::Dap)) {
        return dap::run_dap_stdio().await;
    }

    if let Some(Commands::DiffRun {
        ref_np,
        ref_cmd,
        terms,
        max_funcs,
        call_limit,
        rtol,
        max_lines,
        max_time,
        argv,
    }) = &cli.command
    {
        let args = diff_run::DiffRunArgs {
            ref_np: *ref_np,
            ref_cmd: ref_cmd.clone(),
            terms: terms.clone(),
            max_funcs: *max_funcs,
            call_limit: *call_limit,
            rtol: *rtol,
            max_lines: *max_lines,
            max_time: *max_time,
            output: cli.output.clone(),
            argv: argv.clone(),
        };
        return tokio::task::spawn_blocking(move || diff_run::run(args)).await?;
    }

    // BUG-015: unattended runs stop after MPI_Init too, so `run_offline` can give the (slow) start-up
    // its own phase before the hang timer starts. `--start-at`/MPIDBG_START_AT still override.
    let start_at = {
        match cli
            .start_at
            .clone()
            .or_else(|| std::env::var("MPIDBG_START_AT").ok())
        {
            Some(v) => mpidbg_coord::StartAt::parse(&v)
                .with_context(|| format!("--start-at expects mpi-init|main|hold, got `{v}`"))?,
            None => mpidbg_coord::StartAt::default(),
        }
    };

    let initial_session: Option<Arc<SessionController>> = match &cli.command {
        Some(Commands::Run {
            heap,
            heap_check,
            sanitizers,
            gpu_memcheck,
            msgq,
            mem_threshold,
            argv,
        }) => {
            let parsed_hc = match heap_check {
                Some(spec) => Some(
                    mpidbg_protocol::validate_heap_check_spec(spec)
                        .map_err(|e| anyhow::anyhow!("--heap-check `{spec}`: {e}"))?,
                ),
                None => None,
            };
            let parsed_gm = match gpu_memcheck {
                Some(spec) => Some(
                    mpidbg_protocol::validate_gpu_memcheck_tool(spec)
                        .map_err(|e| anyhow::anyhow!("--gpu-memcheck `{spec}`: {e}"))?,
                ),
                None => None,
            };
            let parsed_thresh = match mem_threshold {
                Some(spec) => Some(
                    mpidbg_protocol::MemThresholdWire::parse(spec)
                        .map_err(|e| anyhow::anyhow!("--mem-threshold `{spec}`: {e}"))?,
                ),
                None => None,
            };
            let mut suppress_args = cli.heap_suppress.clone();
            if let Ok(env_val) = std::env::var("MPIDBG_HEAP_SUPPRESS") {
                suppress_args.extend(mpidbg_coord::memory::split_heap_suppress_env(&env_val));
            }
            // Validate suppression args upfront so typos fail fast.
            let _ = mpidbg_coord::memory::HeapSuppressionList::from_args(&suppress_args)
                .map_err(|e| anyhow::anyhow!("--heap-suppress: {e}"))?;
            let custom_allocs: Vec<String> = cli
                .heap_custom_alloc
                .iter()
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .map(String::from)
                .collect();
            if parsed_gm.is_some() && (*heap || parsed_hc.is_some()) {
                eprintln!(
                    "mpidbg: note: --heap / --heap-check is disabled while --gpu-memcheck is active (compute-sanitizer wraps the target process)"
                );
            }
            let opts = mpidbg_coord::LaunchOptions {
                heap: (*heap || parsed_hc.is_some() || !custom_allocs.is_empty())
                    && parsed_gm.is_none(),
                heap_check: if parsed_gm.is_some() { None } else { parsed_hc },
                heap_suppressions: suppress_args,
                heap_custom_alloc: custom_allocs,
                stop_after_init: start_at == mpidbg_coord::StartAt::MpiInit && parsed_gm.is_none(),
                gpu_memcheck: parsed_gm,
                sanitizers: *sanitizers,
                msgq: *msgq,
                mem_threshold: parsed_thresh,
                ..Default::default()
            };
            let sess = SessionController::launch_wrapped_with(
                argv,
                &daemon_bin,
                &[],
                TreeConfig::default(),
                opts,
            )
            .await?;
            Some(Arc::new(sess))
        }
        Some(Commands::Record { out, argv }) => {
            return record_job(out, argv, &daemon_bin);
        }
        Some(Commands::Replay { dir, app }) => {
            let dir = fs::canonicalize(dir)
                .with_context(|| format!("trace directory {}", dir.display()))?;
            let n = count_rank_traces(&dir);
            if n == 0 {
                anyhow::bail!(
                    "{} has no rank-<R> recordings (made with `mpidbg record --out`)",
                    dir.display()
                );
            }
            let opts = mpidbg_coord::LaunchOptions {
                rr_replay: Some(dir),
                rr_replay_ranks: n,
                ..Default::default()
            };
            let argv: Vec<String> = app.iter().cloned().collect();
            let sess = SessionController::launch_wrapped_with(
                &argv,
                &daemon_bin,
                &[],
                TreeConfig::default(),
                opts,
            )
            .await?;
            Some(Arc::new(sess))
        }
        Some(Commands::Core { exe, cores }) => {
            let sess =
                SessionController::open_core_files(exe, cores, &daemon_bin, TreeConfig::default())
                    .await?;
            Some(Arc::new(sess))
        }
        Some(Commands::Attach {
            job,
            pbs_job,
            heap,
            heap_check,
        }) => {
            let parsed_hc = match heap_check {
                Some(spec) => Some(
                    mpidbg_protocol::validate_heap_check_spec(spec)
                        .map_err(|e| anyhow::anyhow!("--heap-check `{spec}`: {e}"))?,
                ),
                None => None,
            };
            let mut suppress_args = cli.heap_suppress.clone();
            if let Ok(env_val) = std::env::var("MPIDBG_HEAP_SUPPRESS") {
                suppress_args.extend(mpidbg_coord::memory::split_heap_suppress_env(&env_val));
            }
            let parsed_supp = mpidbg_coord::memory::HeapSuppressionList::from_args(&suppress_args)
                .map_err(|e| anyhow::anyhow!("--heap-suppress: {e}"))?;
            let sess = match (job, pbs_job) {
                (_, Some(pbs)) => {
                    SessionController::attach_pbs_job(pbs, &daemon_bin, TreeConfig::default())
                        .await?
                }
                (Some(job), None) => {
                    SessionController::attach_slurm_job(*job, &daemon_bin, TreeConfig::default())
                        .await?
                }
                (None, None) => {
                    anyhow::bail!("attach needs --job <SLURM_JOBID> or --pbs-job <PBS_JOBID>")
                }
            };
            if !parsed_supp.is_empty() {
                sess.set_heap_suppressions(parsed_supp);
            }
            if *heap || parsed_hc.is_some() {
                let all = sess.with_psets(|ps| ps.all().clone());
                let replies = sess.enable_heap_tracking(&all, parsed_hc).await;
                if replies.is_empty() {
                    eprintln!(
                        "mpidbg attach --heap WARNING: no ranks responded (target {})",
                        mpidbg_core::format_rank_ranges(&all)
                    );
                }
                for (rs, payload) in replies {
                    match payload {
                        mpidbg_protocol::AggregatedPayload::EvalResult { value, .. } => {
                            eprintln!(
                                "mpidbg attach --heap {}: {value}",
                                mpidbg_core::format_rank_ranges(&rs)
                            );
                        }
                        mpidbg_protocol::AggregatedPayload::Error { message } => {
                            eprintln!(
                                "mpidbg attach --heap {} WARNING: {message}",
                                mpidbg_core::format_rank_ranges(&rs)
                            );
                        }
                        other => {
                            eprintln!(
                                "mpidbg attach --heap {} WARNING: unexpected reply {other:?}",
                                mpidbg_core::format_rank_ranges(&rs)
                            );
                        }
                    }
                }
            }
            Some(Arc::new(sess))
        }
        Some(Commands::HeapLinkFlags) => {
            let Some(static_a) = mpidbg_daemon::rank_shim::locate_shim_lib(
                &daemon_bin,
                "libmpidbg_heap_tracker_static.a",
            ) else {
                anyhow::bail!(
                    "libmpidbg_heap_tracker_static.a not found next to {}",
                    daemon_bin.display()
                );
            };
            println!(
                "-Wl,--wrap=malloc,--wrap=free,--wrap=calloc,--wrap=realloc,--wrap=posix_memalign,--wrap=aligned_alloc,--wrap=memalign,--wrap=mmap,--wrap=munmap {} -lpthread",
                static_a.display()
            );
            return Ok(());
        }
        Some(Commands::Session { .. })
        | Some(Commands::DiffRun { .. })
        | Some(Commands::Mcp)
        | Some(Commands::Dap)
        | None => None,
    };

    let launch_argv: Vec<String> = match &cli.command {
        Some(Commands::Run { argv, .. }) => argv.clone(),
        Some(Commands::Attach { job, pbs_job, .. }) => match (job, pbs_job) {
            (_, Some(pbs)) => vec!["attach".into(), "--pbs-job".into(), pbs.clone()],
            (Some(job), None) => vec!["attach".into(), "--job".into(), job.to_string()],
            (None, None) => vec!["attach".into()],
        },
        Some(Commands::Replay { dir, .. }) => vec!["replay".into(), dir.display().to_string()],
        Some(Commands::Core { exe, cores }) => {
            let mut v = vec!["core".into(), exe.display().to_string()];
            v.extend(cores.iter().map(|c| c.display().to_string()));
            v
        }
        Some(Commands::Record { argv, .. }) => argv.clone(),
        Some(Commands::HeapLinkFlags)
        | Some(Commands::Session { .. })
        | Some(Commands::DiffRun { .. })
        | Some(Commands::Mcp)
        | Some(Commands::Dap)
        | None => Vec::new(),
    };
    let mut engine = CommandEngine::new(initial_session).with_daemon_binary(daemon_bin);
    engine.set_start_at(start_at);
    if matches!(&cli.command, Some(Commands::Run { .. })) && !(cli.offline || cli.agent) {
        if start_at == mpidbg_coord::StartAt::MpiInit {
            eprintln!("Starting the job; waiting for the ranks to pass MPI_Init (`--start-at main|hold` stops earlier)...");
        }
        let moved = engine.run_to(start_at).await?;
        if !moved.is_empty() {
            println!("{moved}");
        }
    }

    if cli.offline || cli.agent {
        return run_offline_mode(&cli, &mut engine, launch_argv).await;
    }
    let recorder = cli.logbook.as_ref().map(|_| {
        let mode = if cli.batch { "batch" } else { "interactive" };
        let rec = mpidbg_coord::offline::LogbookRecorder::new(mode, launch_argv.clone());
        if let Some(sess) = engine.session().cloned() {
            rec.set_job_info(&sess);
            rec.spawn_event_collector(sess);
        }
        rec
    });

    // The TUI shows the rank table itself: do not scribble it on the terminal before the UI opens.
    let going_tui =
        !cli.cli && !cli.batch && io::stdin().is_terminal() && io::stdout().is_terminal();
    if engine.session().is_some() && !going_tui {
        let out = engine.execute_line("ranks").await?;
        if let CommandOutcome::Output(text) = out {
            println!("{text}");
        }
        print_session_notices(&engine, recorder.as_ref());
    }

    // 1. Execute any `-x <script.dbg>` command files in order
    let mut quit_requested = false;
    let timing = std::env::var_os("MPIDBG_TIMING").is_some();
    for script_path in &cli.command_files {
        let script_text = fs::read_to_string(script_path)
            .with_context(|| format!("Failed reading command file `{}`", script_path.display()))?;
        for (idx, raw_line) in script_text.lines().enumerate() {
            let trimmed = raw_line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            // A leading `-` (as in GDB scripts) means: report an error but keep going.
            let (soft, trimmed) = match trimmed.strip_prefix('-') {
                Some(rest) => (true, rest.trim()),
                None => (false, trimmed),
            };
            println!("+ {trimmed}");
            if let Some(r) = &recorder {
                r.log("command", trimmed);
            }
            let cmd_started = std::time::Instant::now();
            let res = engine.execute_line(trimmed).await;
            if timing {
                // `MPIDBG_TIMING=1`: per-command wall time, for latency work (grep `^@time`).
                println!("@time {:.3} {trimmed}", cmd_started.elapsed().as_secs_f64());
            }
            if let Some(r) = &recorder {
                match &res {
                    Ok(CommandOutcome::Output(t)) | Ok(CommandOutcome::Quit(t)) => {
                        r.log("output", t.clone())
                    }
                    Err(e) => r.log("error", format!("{e:#}")),
                    _ => {}
                }
            }
            match res {
                Ok(CommandOutcome::Noop) => {}
                Ok(CommandOutcome::Output(text)) => {
                    if !text.is_empty() {
                        println!("{text}");
                    }
                }
                Ok(CommandOutcome::Quit(msg)) => {
                    if !msg.is_empty() {
                        println!("{msg}");
                    }
                    quit_requested = true;
                    break;
                }
                Err(err) if soft => println!("error: {err:#}"),
                Err(err) => {
                    print_session_notices(&engine, recorder.as_ref());
                    // Ensure clean shutdown of any live job before returning non-zero exit code!
                    engine.shutdown_all().await;
                    anyhow::bail!(
                        "{}:{}: `{trimmed}` failed: {err:#}",
                        script_path.display(),
                        idx + 1
                    );
                }
            }
            print_session_notices(&engine, recorder.as_ref());
        }
        if quit_requested {
            break;
        }
    }

    if quit_requested {
        write_logbook(&cli, recorder.as_ref());
        return Ok(());
    }

    // 2. If `--batch` mode, exit immediately after running command files (or piped stdin if no `-x` given)
    if cli.batch {
        if cli.command_files.is_empty() && !io::stdin().is_terminal() {
            run_repl_loop(&mut engine, true, recorder.as_ref()).await?;
        }
        print_session_notices(&engine, recorder.as_ref());
        engine.shutdown_all().await;
        write_logbook(&cli, recorder.as_ref());
        return Ok(());
    }

    // 3. Interactive mode: launch TUI when on a TTY without `--cli`, otherwise line-mode REPL!
    if !cli.cli && io::stdin().is_terminal() && io::stdout().is_terminal() {
        return mpidbg_tui::run_tui(engine).await;
    }

    let res = run_repl_loop(&mut engine, false, recorder.as_ref()).await;
    write_logbook(&cli, recorder.as_ref());
    res
}

fn print_session_notices(
    engine: &CommandEngine,
    recorder: Option<&mpidbg_coord::offline::LogbookRecorder>,
) {
    if let Some(sess) = engine.session() {
        for note in sess.drain_unshown_notices() {
            println!("note: {note}");
            if let Some(r) = recorder {
                r.add_notice(&note);
            }
        }
    }
}

fn write_logbook(cli: &Cli, rec: Option<&mpidbg_coord::offline::LogbookRecorder>) {
    if let (Some(path), Some(rec)) = (&cli.logbook, rec) {
        let lb = rec.finish();
        match mpidbg_coord::offline::write_reports(&lb, path) {
            Ok((j, h)) => eprintln!("logbook: {} , {}", h.display(), j.display()),
            Err(e) => eprintln!("error: writing logbook: {e:#}"),
        }
    }
}

/// `--offline`: unattended run producing an HTML + JSON logbook (WI-013).
async fn run_offline_mode(
    cli: &Cli,
    engine: &mut CommandEngine,
    launch: Vec<String>,
) -> Result<()> {
    use mpidbg_coord::offline::{run_offline, write_reports, LogbookRecorder, OfflineOptions};
    if let Some(out) = &cli.trace_out {
        // `diff-run` child: count calls and return values, write them for the parent, stop the job.
        let opts = mpidbg_coord::difftrace::TraceOptions {
            terms: cli.trace_match.clone(),
            max_funcs: cli.trace_max_funcs,
            call_limit: cli.trace_call_limit.max(1),
            max_time: std::time::Duration::from_secs(cli.max_time.max(1)),
            ..Default::default()
        };
        let res = mpidbg_coord::difftrace::run_trace(engine, &opts).await;
        if let Some(sess) = engine.session().cloned() {
            sess.shutdown(sess.default_shutdown_mode()).await;
        }
        let data = res?;
        fs::write(out, serde_json::to_vec(&data)?)
            .with_context(|| format!("writing {}", out.display()))?;
        return Ok(());
    }
    let mut script = Vec::new();
    for p in &cli.command_files {
        let text = fs::read_to_string(p)
            .with_context(|| format!("Failed reading command file `{}`", p.display()))?;
        script.extend(text.lines().map(String::from));
    }
    let opts = OfflineOptions {
        output: cli.output.clone(),
        hang_timeout: std::time::Duration::from_secs(cli.hang_timeout.max(1)),
        max_time: std::time::Duration::from_secs(cli.max_time.max(1)),
        sample_interval: (cli.sample_interval > 0)
            .then(|| std::time::Duration::from_secs(cli.sample_interval)),
        raise_break: !cli.no_raise_break,
        launch: launch.clone(),
        raise_specs: cli
            .raise_break
            .iter()
            .map(|s| {
                mpidbg_coord::raise::RaiseSpec::parse(s).with_context(|| {
                    format!("--raise-break `{s}`: expected FUNC or `FUNC if COND`")
                })
            })
            .collect::<Result<Vec<_>>>()?,
        leak_report: mpidbg_coord::memory::LeakReportOptions {
            top_ranks: cli.leak_report_top_ranks,
            top_locations: cli.leak_report_top_locations,
            top_call_paths: cli.leak_report_top_call_paths,
            suppressions: {
                let mut suppress_args = cli.heap_suppress.clone();
                if let Ok(env_val) = std::env::var("MPIDBG_HEAP_SUPPRESS") {
                    suppress_args.extend(mpidbg_coord::memory::split_heap_suppress_env(&env_val));
                }
                mpidbg_coord::memory::HeapSuppressionList::from_args(&suppress_args)
                    .map_err(|e| anyhow::anyhow!("--heap-suppress: {e}"))?
            },
        },
        leak_report_csv: cli.leak_report_csv.clone(),
        ..OfflineOptions::default()
    };
    let rec = LogbookRecorder::new("offline", launch);
    let run_res = run_offline(engine, &rec, &script, &opts).await;
    if let Err(e) = &run_res {
        rec.set_outcome("error", format!("{e:#}"), None);
    }
    if let Some(sess) = engine.session().cloned() {
        sess.shutdown(sess.default_shutdown_mode()).await;
    }
    let lb = rec.finish();
    let (json_p, html_p) = write_reports(&lb, &opts.output)?;
    if cli.agent {
        let digest = mpidbg_coord::offline::render_agent_digest(&lb);
        let mut md_p = json_p.clone();
        md_p.set_extension("md");
        let _ = fs::write(&md_p, &digest);
        if cli.json {
            let digest_json = mpidbg_coord::offline::build_agent_digest_json(&lb);
            let serialized = serde_json::to_string_pretty(&digest_json)?;
            let mut dj_p = opts.output.clone();
            if dj_p
                .extension()
                .is_some_and(|e| e == "html" || e == "json" || e == "md")
            {
                dj_p.set_extension("");
            }
            let dj_p = PathBuf::from(format!("{}.digest.json", dj_p.display()));
            let _ = fs::write(&dj_p, &serialized);
            println!("{serialized}");
        } else {
            print!("{digest}");
            println!(
                "\nlogbook: {} , {} , {}",
                md_p.display(),
                html_p.display(),
                json_p.display()
            );
        }
    } else {
        println!("outcome: {} ({})", lb.outcome, lb.outcome_detail);
        println!("logbook: {} , {}", html_p.display(), json_p.display());
    }
    Ok(())
}

async fn run_repl_loop(
    engine: &mut CommandEngine,
    fail_fast: bool,
    recorder: Option<&mpidbg_coord::offline::LogbookRecorder>,
) -> Result<()> {
    let interactive = io::stdin().is_terminal();
    let (line_tx, mut line_rx) = tokio::sync::mpsc::unbounded_channel::<String>();

    std::thread::spawn(move || {
        let stdin = io::stdin();
        for line_res in stdin.lock().lines() {
            match line_res {
                Ok(l) => {
                    if line_tx.send(l).is_err() {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
    });

    loop {
        if interactive {
            print!("{}", engine.prompt());
            let _ = io::stdout().flush();
        }
        let Some(line) = line_rx.recv().await else {
            break;
        };
        if let Some(r) = recorder {
            if !line.trim().is_empty() {
                r.log("command", line.trim());
            }
        }
        let res = engine.execute_line(&line).await;
        if let Some(r) = recorder {
            match &res {
                Ok(CommandOutcome::Output(t)) | Ok(CommandOutcome::Quit(t)) => {
                    r.log("output", t.clone())
                }
                Err(e) => r.log("error", format!("{e:#}")),
                _ => {}
            }
        }
        match res {
            Ok(CommandOutcome::Noop) => {}
            Ok(CommandOutcome::Output(text)) => {
                if !text.is_empty() {
                    println!("{text}");
                }
            }
            Ok(CommandOutcome::Quit(msg)) => {
                if !msg.is_empty() {
                    println!("{msg}");
                }
                return Ok(());
            }
            Err(err) => {
                print_session_notices(engine, recorder);
                if fail_fast {
                    engine.shutdown_all().await;
                    return Err(err);
                }
                eprintln!("error: {err:#}");
            }
        }
        print_session_notices(engine, recorder);
    }

    print_session_notices(engine, recorder);
    engine.shutdown_all().await;
    Ok(())
}

fn count_rank_traces(dir: &std::path::Path) -> u32 {
    fs::read_dir(dir)
        .map(|rd| {
            rd.filter_map(|e| e.ok())
                .filter(|e| {
                    e.file_name().to_string_lossy().starts_with("rank-") && e.path().is_dir()
                })
                .count() as u32
        })
        .unwrap_or(0)
}

/// `mpidbg record`: run the launcher with every rank under `rr record` (no debugger session).
fn record_job(out: &std::path::Path, argv: &[String], daemon_bin: &std::path::Path) -> Result<()> {
    fs::create_dir_all(out)?;
    let out = fs::canonicalize(out)?;
    let opts = mpidbg_coord::LaunchOptions {
        rr_record: Some(out.clone()),
        ..Default::default()
    };
    let rewritten =
        mpidbg_coord::rewrite_launch_command_with(argv, daemon_bin, "none", "record", &opts)?;
    eprintln!("mpidbg: recording into {} ...", out.display());
    let status = std::process::Command::new(&rewritten.program)
        .args(&rewritten.args)
        .status()
        .with_context(|| format!("failed to run `{}`", rewritten.program))?;
    let n = count_rank_traces(&out);
    eprintln!(
        "mpidbg: launcher exited ({status}); {n} rank recording(s) in {}.\nReplay with: mpidbg replay {}",
        out.display(),
        out.display()
    );
    if n == 0 {
        anyhow::bail!(
            "no recordings were produced (is rr installed and perf_event_paranoid <= 1?)"
        );
    }
    Ok(())
}
