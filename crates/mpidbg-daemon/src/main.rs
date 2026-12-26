use anyhow::{bail, Result};
use clap::Parser;
use std::net::SocketAddr;

#[derive(Debug, Parser)]
#[command(
    name = "mpidbg-daemon",
    about = "Compute-node debug daemon & rank shim for mpidbg"
)]
struct Args {
    /// Internal per-rank wrapper mode injected into `mpirun` / `srun`.
    #[arg(long)]
    rank_shim: bool,

    /// Internal elected per-node daemon mode for `mpidbg run`.
    #[arg(long)]
    node_daemon: bool,

    /// Attach to all local MPI ranks belonging to `<SLURM_JOB_ID>`.
    #[arg(long)]
    attach_slurm_job: Option<u64>,

    /// Attach to all local MPI ranks belonging to the PBS job `<PBS_JOBID>`.
    #[arg(long)]
    attach_pbs_job: Option<String>,

    /// Serve post-mortem ELF core files (`mpidbg core`): `<exe> <rank>=<core>...`.
    #[arg(long)]
    core_session: bool,

    /// Rank shim: preload the heap tracker (`mpidbg run --heap`).
    #[arg(long)]
    heap: bool,

    /// Rank shim: enable preloaded heap error checking (`fast`, `balanced`, `thorough`, `guard-after`, `guard-before`, `free-protect`, `interval=N`; `WI-079`).
    #[arg(long)]
    heap_check: Option<String>,

    /// Rank shim: comma-separated custom allocator function names credited to their callers (`WI-083`).
    #[arg(long)]
    heap_custom_alloc: Option<String>,

    /// Rank shim: run target under NVIDIA `compute-sanitizer --tool <TOOL>` (`WI-082`).
    #[arg(long)]
    gpu_memcheck: Option<String>,

    /// Rank shim: ranks stop themselves right after `MPI_Init` returns (`run`, start-at mpi-init).
    #[arg(long)]
    stop_after_init: bool,

    /// Rank shim: capture ASan/UBSan reports into the session directory (`run --sanitizers`).
    #[arg(long)]
    sanitizers: bool,

    /// Rank shim: preload this `PMPI` message-queue tracker build (`mpidbg run --msgq`).
    #[arg(long)]
    msgq_lib: Option<std::path::PathBuf>,

    /// Rank shim: record this rank with `rr` into `<DIR>/rank-<R>` (`mpidbg record`).
    #[arg(long)]
    rr_record: Option<std::path::PathBuf>,

    /// Rank shim: serve `<DIR>/rank-<R>` with `rr replay` (`mpidbg replay`).
    #[arg(long)]
    rr_replay: Option<std::path::PathBuf>,

    /// Upstream coordinator address (`host:port`).
    #[arg(long, alias = "parent")]
    coord: Option<String>,

    /// Unique session identifier for local Unix socket rendezvous.
    #[arg(long)]
    session: Option<String>,

    /// Read the 64-hex overlay auth token from stdin instead of `MPIDBG_AUTH_TOKEN` (`WI-086`).
    #[arg(long)]
    auth_token_stdin: bool,

    /// Internal parent-death SIGCONT watchdog for `--attach-*` daemons (`WI-101`).
    #[arg(long)]
    attach_watchdog: bool,

    /// Target executable and arguments when `--rank-shim` (or PIDs when `--attach-watchdog`) is active.
    #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
    target_argv: Vec<String>,
}

fn main() -> Result<()> {
    let args = Args::parse();

    // Fast synchronous watchdog for attach daemons: if the parent daemon dies (even via SIGKILL)
    // before disarming by writing `D`, immediately SIGCONT every frozen own-UID rank (`WI-101`).
    if args.attach_watchdog {
        use std::io::Read;
        let pids: Vec<u32> = args
            .target_argv
            .iter()
            .filter_map(|s| s.parse::<u32>().ok())
            .collect();
        let mut buf = [0u8; 1];
        let disarmed = matches!(std::io::stdin().read(&mut buf), Ok(1) if buf[0] == b'D');
        if !disarmed {
            let my_uid = unsafe { libc::geteuid() };
            for pid in pids {
                #[cfg(target_os = "linux")]
                {
                    use std::os::unix::fs::MetadataExt;
                    let own =
                        std::fs::metadata(format!("/proc/{pid}")).is_ok_and(|m| m.uid() == my_uid);
                    if !own {
                        continue;
                    }
                }
                let _ = my_uid;
                unsafe {
                    let _ = libc::kill(pid as libc::pid_t, libc::SIGCONT);
                }
            }
        }
        return Ok(());
    }

    // Fast synchronous path for `--rank-shim` (no tokio runtime overhead before `execvp`!)
    if args.rank_shim {
        let coord = args.coord.as_deref().unwrap_or("127.0.0.1:0");
        let session = args.session.as_deref().unwrap_or("default");
        let opts = mpidbg_daemon::rank_shim::ShimOptions {
            heap: args.heap,
            heap_check: args.heap_check.clone(),
            heap_custom_alloc: args.heap_custom_alloc.clone(),
            gpu_memcheck: args.gpu_memcheck.clone(),
            stop_after_init: args.stop_after_init,
            sanitizers: args.sanitizers,
            msgq_lib: args.msgq_lib.clone(),
            rr_record: args.rr_record.clone(),
            rr_replay: args.rr_replay.clone(),
        };
        return mpidbg_daemon::rank_shim::run_rank_shim_with(
            coord,
            session,
            &args.target_argv,
            opts,
        );
    }

    // Before the runtime exists, so its worker threads and every GDB inherit the wide mask.
    mpidbg_daemon::widen_cpu_affinity();

    if std::env::var_os("MPIDBG_DAEMON_LOG").is_some() {
        let filter = tracing_subscriber::EnvFilter::try_from_env("MPIDBG_DAEMON_LOG_FILTER")
            .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("debug"));
        let _ = tracing_subscriber::fmt()
            .with_env_filter(filter)
            .with_writer(std::io::stderr)
            .with_ansi(false)
            .with_thread_ids(true)
            .try_init();
    }

    let cpus = std::thread::available_parallelism().map_or(2, |n| n.get());
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(cpus.clamp(2, 16))
        .enable_all()
        .build()?;

    rt.block_on(async move {
        let load_auth_token = || -> Result<[u8; 32]> {
            if args.auth_token_stdin {
                use std::io::BufRead;
                let mut line = String::new();
                std::io::stdin().lock().read_line(&mut line)?;
                mpidbg_protocol::decode_auth_token(&line)
                    .ok_or_else(|| anyhow::anyhow!("invalid or missing auth token on stdin"))
            } else {
                mpidbg_protocol::auth_token_from_env().ok_or_else(|| {
                    anyhow::anyhow!(
                        "missing or invalid {} environment variable",
                        mpidbg_protocol::AUTH_TOKEN_ENV
                    )
                })
            }
        };

        if args.node_daemon {
            let coord_str = args
                .coord
                .as_deref()
                .ok_or_else(|| anyhow::anyhow!("--node-daemon requires --coord <host:port>"))?;
            let coord_addr: SocketAddr = coord_str.parse()?;
            let session = args.session.as_deref().unwrap_or("default");
            let auth_token = load_auth_token()?;
            return mpidbg_daemon::node_manager::run_elected_node_daemon(
                coord_addr, session, auth_token,
            )
            .await;
        }

        if let Some(job_id) = args.attach_slurm_job {
            let coord_str = args.coord.as_deref().ok_or_else(|| {
                anyhow::anyhow!("--attach-slurm-job requires --coord <host:port>")
            })?;
            let coord_addr: SocketAddr = coord_str.parse()?;
            let auth_token = load_auth_token()?;
            return mpidbg_daemon::node_manager::run_attach_slurm_node_daemon(
                coord_addr, job_id, auth_token,
            )
            .await;
        }

        if let Some(job_id) = args.attach_pbs_job {
            let coord_str = args
                .coord
                .as_deref()
                .ok_or_else(|| anyhow::anyhow!("--attach-pbs-job requires --coord <host:port>"))?;
            let coord_addr: SocketAddr = coord_str.parse()?;
            let auth_token = load_auth_token()?;
            return mpidbg_daemon::node_manager::run_attach_pbs_node_daemon(
                coord_addr, job_id, auth_token,
            )
            .await;
        }

        if args.core_session {
            let coord_str = args
                .coord
                .as_deref()
                .ok_or_else(|| anyhow::anyhow!("--core-session requires --coord <host:port>"))?;
            let coord_addr: SocketAddr = coord_str.parse()?;
            let auth_token = load_auth_token()?;
            if args.target_argv.len() < 2 {
                bail!("--core-session requires <exe> <rank>=<core_path>...");
            }
            let exe_path = std::path::PathBuf::from(&args.target_argv[0]);
            let mut rank_cores = Vec::with_capacity(args.target_argv.len() - 1);
            for item in &args.target_argv[1..] {
                let (rk_s, cp_s) = item.split_once('=').ok_or_else(|| {
                    anyhow::anyhow!("invalid core spec `{item}` (expected <rank>=<core_path>)")
                })?;
                let rank: u32 = rk_s.parse()?;
                rank_cores.push((rank, std::path::PathBuf::from(cp_s)));
            }
            return mpidbg_daemon::node_manager::run_core_node_daemon(
                coord_addr, exe_path, rank_cores, auth_token,
            )
            .await;
        }

        if args.coord.is_none() && args.target_argv.is_empty() {
            println!("{}", mpidbg_daemon::daemon_banner());
            return Ok(());
        }

        bail!("Invalid mpidbg-daemon invocation")
    })
}
