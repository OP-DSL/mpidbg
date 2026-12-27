//! Persistent background session server (`mpidbg session start|exec|status|stop`, `WI-035`).
//!
//! Allows stateless coding agents (whose bash tool invocations run in separate subshells) to drive
//! an interactive multi-turn parallel debugging session (`break`, `continue`, `frame user`,
//! `why-diverged`, `diff-ranks`, `print`, `locals`, `step`, `next`, `watch`) over a private `0600`
//! Unix domain socket inside a `0700` per-user runtime directory (`SO_PEERCRED`-verified, `WI-086`)
//! without relaunching the MPI job.

use anyhow::{bail, Context, Result};
use clap::Subcommand;
use mpidbg_coord::{CommandEngine, CommandOutcome, LaunchOptions, SessionController, TreeConfig};
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::{UnixListener, UnixStream};

#[derive(Debug, Subcommand, Clone)]
pub enum SessionAction {
    /// Launch a background session server holding the MPI job at startup.
    Start {
        /// Session identifier (default: `default`).
        #[arg(long, default_value = "default")]
        id: String,
        /// Auto-shutdown timeout in seconds when no commands are received (default: 600).
        #[arg(long, default_value_t = 600)]
        idle_timeout: u64,
        /// Track per-rank heap usage.
        #[arg(long)]
        heap: bool,
        /// Preloaded heap error checking without rebuild (`fast`, `balanced`, `thorough`, `guard-after`, `guard-before`, `free-protect`, `interval=N`; `WI-079`).
        #[arg(long, value_name = "SPEC")]
        heap_check: Option<String>,
        /// Capture ASan/UBSan reports per rank.
        #[arg(long)]
        sanitizers: bool,
        /// Run target under NVIDIA `compute-sanitizer` (`memcheck`|`racecheck`|`initcheck`|`synccheck`, `WI-082`).
        #[arg(long, num_args = 0..=1, default_missing_value = "memcheck", value_name = "TOOL")]
        gpu_memcheck: Option<String>,
        /// Load the PMPI message-queue & collective tracker (`libmpidbg_msgq_tracker.so`).
        #[arg(long)]
        msgq: bool,
        /// Stop (or warn with `:warn`) before OS OOM kill when node/job memory crosses threshold (`WI-081`).
        #[arg(long, value_name = "SPEC")]
        mem_threshold: Option<String>,
        /// `continue` that neither stops nor exits within this many seconds interrupts the job and
        /// prints the hang summary of `--agent` (stack tree, divergence, deadlock). Ranks still in
        /// `MPI_Init` are not a hang. `set wait-timeout N` changes it later.
        #[arg(long, default_value_t = 10)]
        hang_timeout: u64,
        /// Open post-mortem ELF core files instead of launching a live MPI job (`<exe> <core>...`).
        #[arg(long)]
        core: bool,
        /// Launcher command (`mpirun -np 4 ./app` or `srun -n 8 ./app`), or `<exe> <core>...` with `--core`.
        #[arg(required = true, trailing_var_arg = true)]
        argv: Vec<String>,
    },
    /// Execute one or more `;`-separated debugger commands against a running background session.
    Exec {
        /// Session identifier (default: `default`).
        #[arg(long, default_value = "default")]
        id: String,
        /// Return within about this many seconds: a waiting `continue` is cut short (the job is
        /// interrupted and the hang summary printed) and later commands are skipped. The session
        /// stays usable.
        #[arg(long)]
        timeout: Option<u64>,
        /// Debugger command(s) to execute (e.g. `"break main; continue; why-diverged"`).
        #[arg(required = true, trailing_var_arg = true)]
        cmd: Vec<String>,
    },
    /// Show the status (`ranks`) of a running background session.
    Status {
        /// Session identifier (default: `default`).
        #[arg(long, default_value = "default")]
        id: String,
    },
    /// Terminate the background session and clean up its socket and target processes.
    Stop {
        /// Session identifier (default: `default`).
        #[arg(long, default_value = "default")]
        id: String,
    },
    /// Internal background server process spawned by `mpidbg session start`.
    #[command(hide = true)]
    Serve {
        #[arg(long, default_value = "default")]
        id: String,
        #[arg(long, default_value_t = 600)]
        idle_timeout: u64,
        #[arg(long)]
        heap: bool,
        #[arg(long)]
        heap_check: Option<String>,
        #[arg(long)]
        sanitizers: bool,
        #[arg(long)]
        gpu_memcheck: Option<String>,
        #[arg(long)]
        msgq: bool,
        #[arg(long)]
        mem_threshold: Option<String>,
        #[arg(long, default_value_t = 10)]
        hang_timeout: u64,
        #[arg(long)]
        core: bool,
        #[arg(required = true, trailing_var_arg = true)]
        argv: Vec<String>,
    },
}

#[derive(Debug, Serialize, Deserialize)]
struct RpcRequest {
    cmd: String,
    /// `session exec --timeout`: the server bounds every wait so the reply comes within it.
    #[serde(default)]
    timeout_secs: Option<u64>,
}

#[derive(Debug, Serialize, Deserialize)]
struct RpcResponse {
    ok: bool,
    output: String,
    quit: bool,
}

pub fn socket_path(id: &str) -> Result<PathBuf> {
    let dir = mpidbg_protocol::secure_runtime_dir()
        .context("creating private 0700 mpidbg runtime directory")?;
    let clean_id: String = id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    Ok(dir.join(format!("session-{clean_id}.sock")))
}

fn log_path(id: &str) -> Result<PathBuf> {
    let mut p = socket_path(id)?;
    p.set_extension("log");
    Ok(p)
}

/// Splits a command string on `;` or `\n` outside single/double quotes.
pub fn split_compound_commands(input: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    for ch in input.chars() {
        match (quote, ch) {
            (Some(q), c) if c == q => {
                quote = None;
                cur.push(c);
            }
            (Some(_), c) => cur.push(c),
            (None, '\'' | '"') => {
                quote = Some(ch);
                cur.push(ch);
            }
            (None, ';' | '\n') => {
                let t = cur.trim();
                if !t.is_empty() {
                    out.push(t.to_string());
                }
                cur.clear();
            }
            (None, c) => cur.push(c),
        }
    }
    let t = cur.trim();
    if !t.is_empty() {
        out.push(t.to_string());
    }
    out
}

pub async fn handle_session_command(
    action: SessionAction,
    daemon_bin: &Path,
    heap_suppress: &[String],
    heap_custom_alloc: &[String],
) -> Result<()> {
    match action {
        SessionAction::Start {
            id,
            idle_timeout,
            heap,
            heap_check,
            sanitizers,
            gpu_memcheck,
            msgq,
            mem_threshold,
            hang_timeout,
            core,
            argv,
        } => {
            if core && argv.len() < 2 {
                bail!("--core requires <executable> <core-or-dir>...");
            }
            if let Some(spec) = &heap_check {
                mpidbg_protocol::validate_heap_check_spec(spec)
                    .map_err(|e| anyhow::anyhow!("--heap-check `{spec}`: {e}"))?;
            }
            if let Some(spec) = &gpu_memcheck {
                mpidbg_protocol::validate_gpu_memcheck_tool(spec)
                    .map_err(|e| anyhow::anyhow!("--gpu-memcheck `{spec}`: {e}"))?;
            }
            if let Some(spec) = &mem_threshold {
                mpidbg_protocol::MemThresholdWire::parse(spec)
                    .map_err(|e| anyhow::anyhow!("--mem-threshold `{spec}`: {e}"))?;
            }
            let mut all_suppress: Vec<String> = heap_suppress.to_vec();
            if let Ok(env_val) = std::env::var("MPIDBG_HEAP_SUPPRESS") {
                all_suppress.extend(mpidbg_coord::memory::split_heap_suppress_env(&env_val));
            }
            mpidbg_coord::memory::HeapSuppressionList::from_args(&all_suppress)
                .map_err(|e| anyhow::anyhow!("--heap-suppress: {e}"))?;
            let sock = socket_path(&id)?;
            let log = log_path(&id)?;
            if sock.exists() {
                // If an existing session is alive, stop it first so `start` is idempotent.
                let _ = send_rpc(&sock, "quit").await;
                let _ = fs::remove_file(&sock);
            }
            let exe = std::env::current_exe().context("locating current mpidbg executable")?;
            let log_file =
                File::create(&log).with_context(|| format!("creating {}", log.display()))?;
            let log_err = log_file.try_clone()?;

            let mut cmd = Command::new(&exe);
            cmd.arg("session")
                .arg("serve")
                .arg("--id")
                .arg(&id)
                .arg("--idle-timeout")
                .arg(idle_timeout.to_string())
                .arg("--hang-timeout")
                .arg(hang_timeout.to_string());
            if heap || heap_check.is_some() {
                cmd.arg("--heap");
            }
            if let Some(spec) = &heap_check {
                cmd.arg("--heap-check").arg(spec);
            }
            if sanitizers {
                cmd.arg("--sanitizers");
            }
            if let Some(spec) = &gpu_memcheck {
                cmd.arg("--gpu-memcheck").arg(spec);
            }
            if msgq {
                cmd.arg("--msgq");
            }
            if let Some(spec) = &mem_threshold {
                cmd.arg("--mem-threshold").arg(spec);
            }
            for sup in &all_suppress {
                cmd.arg("--heap-suppress").arg(sup);
            }
            for ca in heap_custom_alloc {
                cmd.arg("--heap-custom-alloc").arg(ca);
            }
            if core {
                cmd.arg("--core");
            }
            cmd.arg("--").args(&argv);
            cmd.stdin(Stdio::null())
                .stdout(Stdio::from(log_file))
                .stderr(Stdio::from(log_err));

            let mut child = cmd.spawn().context("spawning background session server")?;
            let deadline = Instant::now() + Duration::from_secs(30);
            loop {
                if sock.exists() {
                    if let Ok(resp) = send_rpc(&sock, "ranks").await {
                        println!("Session '{id}' ready ({})", sock.display());
                        if !resp.output.is_empty() {
                            println!("{}", resp.output);
                        }
                        return Ok(());
                    }
                }
                if let Some(status) = child.try_wait()? {
                    let err_log = fs::read_to_string(&log).unwrap_or_default();
                    bail!(
                        "background session server exited early ({status}):\n{}",
                        err_log.trim()
                    );
                }
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let err_log = fs::read_to_string(&log).unwrap_or_default();
                    bail!(
                        "timed out waiting for session '{id}' to start:\n{}",
                        err_log.trim()
                    );
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        }
        SessionAction::Exec { id, timeout, cmd } => {
            let sock = socket_path(&id)?;
            let joined = cmd.join(" ");
            let rpc = send_rpc_with(&sock, &joined, timeout);
            let resp = match timeout {
                // The server bounds its own waits; the margin covers the hang summary and a
                // command still running from an earlier, abandoned `exec`.
                Some(t) => match tokio::time::timeout(Duration::from_secs(t + 30), rpc).await {
                    Ok(r) => r,
                    Err(_) => {
                        eprintln!(
                            "error: no reply from session '{id}' within {}s; it may still be busy with an earlier command (`mpidbg session status --id {id}`)",
                            t + 30
                        );
                        std::process::exit(2);
                    }
                },
                None => rpc.await,
            }
            .with_context(|| {
                format!(
                    "connecting to session '{id}' at {} (start one with `mpidbg session start -- ...`)",
                    sock.display()
                )
            })?;
            if !resp.output.is_empty() {
                println!("{}", resp.output);
            }
            if !resp.ok {
                std::process::exit(1);
            }
            Ok(())
        }
        SessionAction::Status { id } => {
            let sock = socket_path(&id)?;
            if !sock.exists() {
                bail!("no active session '{id}' ({})", sock.display());
            }
            let resp = send_rpc(&sock, "ranks").await?;
            println!(
                "Session '{id}' active ({}):\n{}",
                sock.display(),
                resp.output
            );
            Ok(())
        }
        SessionAction::Stop { id } => {
            let sock = socket_path(&id)?;
            if !sock.exists() {
                println!("Session '{id}' is not running.");
                return Ok(());
            }
            let _ = send_rpc(&sock, "quit").await;
            let _ = fs::remove_file(&sock);
            println!("Session '{id}' stopped.");
            Ok(())
        }
        SessionAction::Serve {
            id,
            idle_timeout,
            heap,
            heap_check,
            sanitizers,
            gpu_memcheck,
            msgq,
            mem_threshold,
            hang_timeout,
            core,
            argv,
        } => {
            let parsed_hc = match &heap_check {
                Some(spec) => Some(
                    mpidbg_protocol::validate_heap_check_spec(spec)
                        .map_err(|e| anyhow::anyhow!("--heap-check `{spec}`: {e}"))?,
                ),
                None => None,
            };
            let parsed_gm = match &gpu_memcheck {
                Some(spec) => Some(
                    mpidbg_protocol::validate_gpu_memcheck_tool(spec)
                        .map_err(|e| anyhow::anyhow!("--gpu-memcheck `{spec}`: {e}"))?,
                ),
                None => None,
            };
            let parsed_thresh = match &mem_threshold {
                Some(spec) => Some(
                    mpidbg_protocol::MemThresholdWire::parse(spec)
                        .map_err(|e| anyhow::anyhow!("--mem-threshold `{spec}`: {e}"))?,
                ),
                None => None,
            };
            let opts = ServeOptions {
                idle_timeout_secs: idle_timeout,
                heap: heap || parsed_hc.is_some() || !heap_custom_alloc.is_empty(),
                heap_check: parsed_hc,
                heap_suppressions: heap_suppress.to_vec(),
                heap_custom_alloc: heap_custom_alloc.to_vec(),
                gpu_memcheck: parsed_gm,
                sanitizers,
                msgq,
                mem_threshold: parsed_thresh,
                hang_timeout: Duration::from_secs(hang_timeout.max(1)),
                core,
            };
            run_server(&id, &opts, &argv, daemon_bin).await
        }
    }
}

struct ServeOptions {
    idle_timeout_secs: u64,
    heap: bool,
    heap_check: Option<String>,
    heap_suppressions: Vec<String>,
    heap_custom_alloc: Vec<String>,
    gpu_memcheck: Option<String>,
    sanitizers: bool,
    msgq: bool,
    mem_threshold: Option<mpidbg_protocol::MemThresholdWire>,
    hang_timeout: Duration,
    core: bool,
}

async fn send_rpc(sock: &Path, cmd: &str) -> Result<RpcResponse> {
    send_rpc_with(sock, cmd, None).await
}

async fn send_rpc_with(sock: &Path, cmd: &str, timeout_secs: Option<u64>) -> Result<RpcResponse> {
    let stream = UnixStream::connect(sock).await?;
    let (rd, mut wr) = stream.into_split();
    let req = serde_json::to_string(&RpcRequest {
        cmd: cmd.to_string(),
        timeout_secs,
    })?;
    wr.write_all(req.as_bytes()).await?;
    wr.write_all(b"\n").await?;
    wr.flush().await?;

    let mut lines = BufReader::new(rd).lines();
    let line = lines
        .next_line()
        .await?
        .context("session server closed connection without a response")?;
    let resp: RpcResponse = serde_json::from_str(&line)?;
    Ok(resp)
}

async fn run_server(
    id: &str,
    serve: &ServeOptions,
    argv: &[String],
    daemon_bin: &Path,
) -> Result<()> {
    use std::os::unix::io::AsRawFd;

    let sock = socket_path(id)?;
    let _ = fs::remove_file(&sock);

    let sess = if serve.core {
        if argv.len() < 2 {
            bail!("--core requires <executable> <core-or-dir>...");
        }
        let exe = PathBuf::from(&argv[0]);
        let cores: Vec<PathBuf> = argv[1..].iter().map(PathBuf::from).collect();
        SessionController::open_core_files(&exe, &cores, daemon_bin, TreeConfig::default()).await?
    } else {
        let opts = LaunchOptions {
            heap: serve.heap,
            heap_check: serve.heap_check.clone(),
            heap_suppressions: serve.heap_suppressions.clone(),
            heap_custom_alloc: serve.heap_custom_alloc.clone(),
            gpu_memcheck: serve.gpu_memcheck.clone(),
            sanitizers: serve.sanitizers,
            msgq: serve.msgq,
            mem_threshold: serve.mem_threshold.clone(),
            ..Default::default()
        };
        SessionController::launch_wrapped_with(argv, daemon_bin, &[], TreeConfig::default(), opts)
            .await?
    };
    let mut engine =
        CommandEngine::new(Some(Arc::new(sess))).with_daemon_binary(daemon_bin.to_path_buf());
    // A hung job must not wedge the session (`WI-059`): `continue` returns the hang summary.
    engine.set_exec_wait_timeout(serve.hang_timeout);
    engine.set_hang_report_on_timeout(true);

    let listener = UnixListener::bind(&sock)
        .with_context(|| format!("binding session socket {}", sock.display()))?;
    mpidbg_protocol::harden_unix_socket(&sock)
        .with_context(|| format!("setting 0600 permissions on {}", sock.display()))?;
    let idle_dur = Duration::from_secs(serve.idle_timeout_secs.max(5));

    // Handle SIGTERM / SIGINT gracefully so killing the session server cleanly detaches attached
    // jobs (sending SIGCONT) and removes the session socket instead of leaving ranks stopped (`WI-101`).
    #[cfg(unix)]
    let mut sigterm =
        tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).ok();
    #[cfg(unix)]
    let mut sigint = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::interrupt()).ok();

    loop {
        let accept_res = tokio::select! {
            res = tokio::time::timeout(idle_dur, listener.accept()) => res,
            _ = async {
                #[cfg(unix)]
                if let Some(ref mut s) = sigterm {
                    s.recv().await;
                } else {
                    std::future::pending::<()>().await;
                }
                #[cfg(not(unix))]
                std::future::pending::<()>().await;
            } => {
                break;
            }
            _ = async {
                #[cfg(unix)]
                if let Some(ref mut s) = sigint {
                    s.recv().await;
                } else {
                    std::future::pending::<()>().await;
                }
                #[cfg(not(unix))]
                std::future::pending::<()>().await;
            } => {
                break;
            }
        };
        let (stream, _) = match accept_res {
            Ok(Ok(conn)) => conn,
            Ok(Err(_)) | Err(_) => {
                // Idle timeout or listener error: clean up and exit.
                break;
            }
        };
        if let Err(e) = mpidbg_protocol::verify_unix_peer_uid(stream.as_raw_fd()) {
            eprintln!("mpidbg session: rejected unauthorized peer: {e}");
            continue;
        }

        let (rd, mut wr) = stream.into_split();
        let mut lines = BufReader::new(rd).lines();
        let Ok(Some(line)) = lines.next_line().await else {
            continue;
        };
        let Ok(req) = serde_json::from_str::<RpcRequest>(&line) else {
            continue;
        };

        let mut outputs = Vec::new();
        let mut all_ok = true;
        let mut quit_requested = false;
        // `exec --timeout`: every wait in this request ends by the deadline (the hang summary and
        // stack fetches after a wait are not bounded, so the reply can come a few seconds later).
        let deadline = req
            .timeout_secs
            .map(|t| Instant::now() + Duration::from_secs(t.max(1)));

        let subcmds = split_compound_commands(&req.cmd);
        for (i, subcmd) in subcmds.iter().enumerate() {
            let base_wait = engine.exec_wait_timeout();
            let mut bounded = None;
            if let Some(d) = deadline {
                let left = d.saturating_duration_since(Instant::now());
                if left.is_zero() {
                    all_ok = false;
                    outputs.push(format!(
                        "error: exec --timeout {}s reached; not run: {}",
                        req.timeout_secs.unwrap_or(0),
                        subcmds[i..].join("; ")
                    ));
                    break;
                }
                let w = base_wait.min(left).max(Duration::from_secs(1));
                engine.set_exec_wait_timeout(w);
                bounded = Some(w);
            }
            let res = engine.execute_line(subcmd).await;
            // Restore the session's own wait unless the command changed it (`set wait-timeout`).
            if bounded.is_some_and(|w| engine.exec_wait_timeout() == w) {
                engine.set_exec_wait_timeout(base_wait);
            }
            match res {
                Ok(CommandOutcome::Noop) => {}
                Ok(CommandOutcome::Output(text)) => {
                    if !text.is_empty() {
                        outputs.push(text);
                    }
                }
                Ok(CommandOutcome::Quit(text)) => {
                    if !text.is_empty() {
                        outputs.push(text);
                    }
                    quit_requested = true;
                    break;
                }
                Err(e) => {
                    all_ok = false;
                    outputs.push(format!("error: {e:#}"));
                    break;
                }
            }
        }

        let resp = RpcResponse {
            ok: all_ok,
            output: outputs.join("\n"),
            quit: quit_requested,
        };
        if let Ok(json) = serde_json::to_string(&resp) {
            let _ = wr.write_all(json.as_bytes()).await;
            let _ = wr.write_all(b"\n").await;
            let _ = wr.flush().await;
        }

        if quit_requested {
            break;
        }
    }

    engine.shutdown_all().await;
    let _ = fs::remove_file(&sock);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_semicolon_and_newline_commands_preserving_quotes() {
        let cmds = split_compound_commands(
            "break main; trace halo.c:10 'a;b', c\n@[0-2] diff-ranks [0-1] [2]",
        );
        assert_eq!(
            cmds,
            vec![
                "break main",
                "trace halo.c:10 'a;b', c",
                "@[0-2] diff-ranks [0-1] [2]"
            ]
        );
    }
}
