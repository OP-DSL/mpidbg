//! Async `tokio` out-of-process `GDB/MI2` session driver (`Mode 1` strict `GPLv3` isolation).

use crate::parser::{
    escape_mi_string, parse_mi_line, AsyncKind, MiDict, MiRecord, MiValue, ResultClass, StreamKind,
};
use mpidbg_protocol::{BreakSpec, StackFrameWire, StopReason};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use thiserror::Error;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::{broadcast, mpsc, oneshot};

/// Standard CLI arguments required when spawning any GDB-family backend in Mode 1.
pub const DEFAULT_MI2_ARGS: &[&str] = &["--interpreter=mi2", "--nx", "--quiet"];

/// Supported GDB-family backend flavors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GdbFlavor {
    GnuGdb,
    CudaGdb,
    RocGdb,
    OneApiGdb,
}

impl GdbFlavor {
    pub fn from_program_path(p: &Path) -> Self {
        let name = p
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("gdb")
            .to_ascii_lowercase();
        if name.contains("cuda-gdb") {
            Self::CudaGdb
        } else if name.contains("rocgdb") {
            Self::RocGdb
        } else if name.contains("gdb-oneapi") {
            Self::OneApiGdb
        } else {
            Self::GnuGdb
        }
    }
}

#[derive(Debug, Error)]
pub enum GdbError {
    #[error("Failed to spawn GDB executable '{program}': {source}")]
    SpawnFailed {
        program: String,
        source: std::io::Error,
    },
    #[error("GDB child process exited or closed MI pipe unexpectedly")]
    ProcessExited,
    #[error("GDB MI command `{cmd}` returned error: {msg}")]
    MiError { cmd: String, msg: String },
    #[error("Unexpected MI response structure for `{cmd}`: {detail}")]
    UnexpectedResponse { cmd: String, detail: String },
    #[error("GDB MI command `{cmd}` timed out after {timeout:?}")]
    Timeout {
        cmd: String,
        timeout: std::time::Duration,
    },
    #[error("I/O error communicating with GDB: {0}")]
    Io(#[from] std::io::Error),
}

/// Asynchronous events emitted by GDB outside direct command-response tokens.
#[derive(Debug, Clone)]
pub enum GdbAsyncEvent {
    Stopped {
        reason: StopReason,
        thread_id: Option<u32>,
        frame: Option<StackFrameWire>,
        raw: MiDict,
    },
    Running {
        thread_id: String,
    },
    Notify {
        class: String,
        results: MiDict,
    },
    ConsoleOutput(String),
    TargetOutput(String),
    /// GDB log stream (`&"..."`): errors/warnings, e.g. a failing dprintf argument.
    LogOutput(String),
    Exited,
}

/// Clears the signal mask and restores default dispositions for job-control/child signals.
/// Async-signal-safe: intended for `pre_exec` (between fork and exec).
#[cfg(unix)]
pub fn reset_signal_state() {
    unsafe {
        let mut empty: libc::sigset_t = std::mem::zeroed();
        libc::sigemptyset(&mut empty);
        libc::sigprocmask(libc::SIG_SETMASK, &empty, std::ptr::null_mut());
        for sig in [
            libc::SIGCHLD,
            libc::SIGINT,
            libc::SIGQUIT,
            libc::SIGPIPE,
            libc::SIGTTOU,
            libc::SIGTTIN,
        ] {
            libc::signal(sig, libc::SIG_DFL);
        }
    }
}

/// Local or frame variable descriptor returned by `-stack-list-variables --simple-values`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalVar {
    pub name: String,
    pub var_type: Option<String>,
    pub value: Option<String>,
    pub is_arg: bool,
}

/// Result of `-break-insert` on one GDB instance.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BreakInsertStatus {
    pub number: u32,
    pub location: String,
    /// GDB could not resolve the location yet (`addr="<PENDING>"`).
    pub pending: bool,
}

/// Configuration for spawning an out-of-process `gdb` / `cuda-gdb` / `rocgdb` child.
#[derive(Debug, Clone)]
pub struct GdbConfig {
    pub program: PathBuf,
    pub extra_args: Vec<String>,
    pub working_dir: Option<PathBuf>,
}

impl Default for GdbConfig {
    fn default() -> Self {
        Self {
            program: PathBuf::from("gdb"),
            extra_args: Vec::new(),
            working_dir: None,
        }
    }
}

type PendingMap =
    Arc<Mutex<HashMap<u64, oneshot::Sender<Result<(ResultClass, MiDict), GdbError>>>>>;

/// Handle to a live out-of-process `GDB/MI2` child process.
pub struct GdbSession {
    flavor: GdbFlavor,
    gdb_pid: u32,
    next_token: AtomicU64,
    stdin_tx: mpsc::Sender<String>,
    pending: PendingMap,
    exited: Arc<AtomicBool>,
    attached_external: AtomicBool,
    /// The last execution command was a step (`next`, `step`, `finish`, or anything in reverse).
    stepping: AtomicBool,
    events_tx: broadcast::Sender<GdbAsyncEvent>,
    child_handle: Mutex<Option<Child>>,
    /// GDB major version if known (0 = unknown); set by the caller that selected the binary.
    version_major: std::sync::atomic::AtomicU32,
    /// Cached probe: `dprintf` + `$_as_string()` usable and fast (GDB >= 12 with Python).
    fast_trace: tokio::sync::OnceCell<bool>,
}

impl GdbSession {
    /// Spawns `gdb`/`cuda-gdb`/`rocgdb` in its own process group (`process_group(0)`)
    /// and initializes non-interactive MI2 settings.
    pub async fn spawn(cfg: GdbConfig) -> Result<Self, GdbError> {
        let flavor = GdbFlavor::from_program_path(&cfg.program);
        let mut cmd = Command::new(&cfg.program);
        cmd.args(DEFAULT_MI2_ARGS)
            .args(&cfg.extra_args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        // Never query debuginfod from compute nodes (no network; hundreds of GDBs stalling on it).
        if std::env::var_os("MPIDBG_DEBUGINFOD").is_none() {
            cmd.env("DEBUGINFOD_URLS", "");
        }
        #[cfg(unix)]
        cmd.process_group(0);
        // GDB must start with a clean signal state. Processes launched by Slurm 25.05 task
        // launch (seen on ARCHER2 and Cirrus) inherit a *blocked* SIGCHLD; newer GDBs (14, 16) do
        // not unblock it and never notice tracee stops after `-exec-continue` (BUG-007).
        #[cfg(unix)]
        unsafe {
            cmd.pre_exec(|| {
                reset_signal_state();
                Ok(())
            });
        }

        if let Some(dir) = &cfg.working_dir {
            cmd.current_dir(dir);
        }

        let t_fork = std::time::Instant::now();
        let mut child = cmd.spawn().map_err(|source| GdbError::SpawnFailed {
            program: cfg.program.display().to_string(),
            source,
        })?;

        let gdb_pid = child.id().unwrap_or(0);
        let mut stdin = child.stdin.take().expect("piped stdin");
        let stdout = child.stdout.take().expect("piped stdout");

        let (stdin_tx, mut stdin_rx) = mpsc::channel::<String>(128);
        let pending: PendingMap = Arc::new(Mutex::new(HashMap::new()));
        let exited = Arc::new(AtomicBool::new(false));
        let (events_tx, _) = broadcast::channel::<GdbAsyncEvent>(8192);

        // Writer task
        tokio::spawn(async move {
            while let Some(line) = stdin_rx.recv().await {
                tracing::trace!(target: "mpidbg_gdbmi::wire", "-> {}", line.trim_end());
                if stdin.write_all(line.as_bytes()).await.is_err() {
                    break;
                }
                if stdin.flush().await.is_err() {
                    break;
                }
            }
        });

        // Reader & dispatcher task
        let pending_reader = Arc::clone(&pending);
        let exited_reader = Arc::clone(&exited);
        let events_reader = events_tx.clone();
        tokio::spawn(async move {
            let mut lines = BufReader::new(stdout).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                if !line.starts_with("(gdb)") {
                    tracing::trace!(target: "mpidbg_gdbmi::wire", "<- {}", line.chars().take(300).collect::<String>());
                }
                match parse_mi_line(&line) {
                    Ok(MiRecord::Prompt) => {}
                    Ok(MiRecord::Result {
                        token: Some(tok),
                        class,
                        results,
                    }) => {
                        let waiter = pending_reader.lock().unwrap().remove(&tok);
                        if let Some(tx) = waiter {
                            let _ = tx.send(Ok((class, results)));
                        }
                    }
                    Ok(MiRecord::Result { token: None, .. }) => {}
                    Ok(MiRecord::Async {
                        kind: AsyncKind::Exec,
                        class,
                        results,
                        ..
                    }) => {
                        if class == "stopped" {
                            let reason = parse_stop_reason(&results);
                            let thread_id = results
                                .get("thread-id")
                                .and_then(|v| v.as_str())
                                .and_then(|s| s.parse::<u32>().ok());
                            let frame = results.get("frame").and_then(parse_frame_value);
                            let _ = events_reader.send(GdbAsyncEvent::Stopped {
                                reason,
                                thread_id,
                                frame,
                                raw: results,
                            });
                        } else if class == "running" {
                            let tid = results
                                .get("thread-id")
                                .and_then(|v| v.as_str())
                                .unwrap_or("all")
                                .to_string();
                            let _ = events_reader.send(GdbAsyncEvent::Running { thread_id: tid });
                        }
                    }
                    Ok(MiRecord::Async {
                        kind: AsyncKind::Notify | AsyncKind::Status,
                        class,
                        results,
                        ..
                    }) => {
                        let _ = events_reader.send(GdbAsyncEvent::Notify { class, results });
                    }
                    Ok(MiRecord::Stream { kind, text }) => match kind {
                        StreamKind::Console => {
                            let _ = events_reader.send(GdbAsyncEvent::ConsoleOutput(text));
                        }
                        StreamKind::Target => {
                            let _ = events_reader.send(GdbAsyncEvent::TargetOutput(text));
                        }
                        StreamKind::Log => {
                            let _ = events_reader.send(GdbAsyncEvent::LogOutput(text));
                        }
                    },
                    Ok(MiRecord::InferiorRaw(text)) => {
                        if !text.is_empty() {
                            let _ = events_reader.send(GdbAsyncEvent::TargetOutput(text));
                        }
                    }
                    Err(e) => {
                        tracing::warn!("Ignoring unparseable MI line `{line}`: {e}");
                    }
                }
            }

            // EOF reached (GDB exited or crashed): atomically mark exited under lock & drain waiters!
            let drained: Vec<_> = {
                let mut guard = pending_reader.lock().unwrap();
                exited_reader.store(true, Ordering::SeqCst);
                guard.drain().map(|(_, tx)| tx).collect()
            };
            for tx in drained {
                let _ = tx.send(Err(GdbError::ProcessExited));
            }
            let _ = events_reader.send(GdbAsyncEvent::Exited);
        });

        let session = Self {
            flavor,
            gdb_pid,
            next_token: AtomicU64::new(1),
            stdin_tx,
            pending,
            exited,
            attached_external: AtomicBool::new(false),
            stepping: AtomicBool::new(false),
            events_tx,
            child_handle: Mutex::new(Some(child)),
            version_major: std::sync::atomic::AtomicU32::new(0),
            fast_trace: tokio::sync::OnceCell::new(),
        };

        tracing::debug!(
            fork_ms = t_fork.elapsed().as_millis() as u64,
            "gdb process created"
        );
        // Configure safe non-interactive defaults compatible with GDB 8.2+
        session.raw_cmd("-gdb-set pagination off").await?;
        tracing::debug!(
            first_reply_ms = t_fork.elapsed().as_millis() as u64,
            "gdb answered first command"
        );
        session.raw_cmd("-gdb-set confirm off").await?;
        // Resume every thread during `next`/`step`: with GDB's default the main thread single-steps
        // while runtime helper threads stay stopped, so `next` over `MPI_Finalize` (which waits for
        // Open MPI's progress thread to exit) never returns. Not fatal if a GDB rejects it.
        let _ = session.raw_cmd("-gdb-set scheduler-locking off").await;
        // A function called from the debugger (`print f(x)`, the `provenance` evaluations) that itself faults must not
        // leave its dummy frame on the stack of a rank we are still debugging: unwind it and report an error.
        let _ = session.raw_cmd("-gdb-set unwindonsignal on").await;
        // Diagnostics: `MPIDBG_GDB_SET="scheduler-locking off;step-mode on"` applies extra `set`s.
        if let Ok(extra) = std::env::var("MPIDBG_GDB_SET") {
            for c in extra.split(';').map(str::trim).filter(|c| !c.is_empty()) {
                let _ = session.raw_cmd(&format!("-gdb-set {c}")).await;
            }
        }
        Ok(session)
    }

    pub fn flavor(&self) -> GdbFlavor {
        self.flavor
    }

    pub fn gdb_pid(&self) -> u32 {
        self.gdb_pid
    }

    pub fn subscribe(&self) -> broadcast::Receiver<GdbAsyncEvent> {
        self.events_tx.subscribe()
    }

    /// Sends a raw `GDB/MI2` command (without leading token or trailing newline)
    /// and awaits its token-matched result record.
    pub async fn raw_cmd(&self, cmd: &str) -> Result<(ResultClass, MiDict), GdbError> {
        let (token, rx) = self.send_raw_cmd(cmd).await?;
        let (class, dict) = rx.await.map_err(|_| GdbError::ProcessExited)??;
        let _ = token;
        self.check_mi_result(cmd, class, dict)
    }

    /// Like [`Self::raw_cmd`], but fails with [`GdbError::Timeout`] if GDB does not answer within
    /// `timeout` (and removes the pending token entry so it cannot leak).
    pub async fn raw_cmd_timeout(
        &self,
        cmd: &str,
        timeout: std::time::Duration,
    ) -> Result<(ResultClass, MiDict), GdbError> {
        let (token, rx) = self.send_raw_cmd(cmd).await?;
        match tokio::time::timeout(timeout, rx).await {
            Ok(Ok(Ok((class, dict)))) => self.check_mi_result(cmd, class, dict),
            Ok(Ok(Err(e))) => Err(e),
            Ok(Err(_)) => Err(GdbError::ProcessExited),
            Err(_) => {
                self.pending.lock().unwrap().remove(&token);
                Err(GdbError::Timeout {
                    cmd: cmd.to_string(),
                    timeout,
                })
            }
        }
    }

    async fn send_raw_cmd(
        &self,
        cmd: &str,
    ) -> Result<
        (
            u64,
            oneshot::Receiver<Result<(ResultClass, MiDict), GdbError>>,
        ),
        GdbError,
    > {
        if let Some(step) = is_step_command(cmd) {
            self.stepping.store(step, Ordering::SeqCst);
        }
        let token = self.next_token.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = oneshot::channel();
        {
            let mut guard = self.pending.lock().unwrap();
            if self.exited.load(Ordering::SeqCst) {
                return Err(GdbError::ProcessExited);
            }
            guard.insert(token, tx);
        }

        let wire = format!("{token}{cmd}\n");
        if self.stdin_tx.send(wire).await.is_err() {
            self.pending.lock().unwrap().remove(&token);
            return Err(GdbError::ProcessExited);
        }
        Ok((token, rx))
    }

    fn check_mi_result(
        &self,
        cmd: &str,
        class: ResultClass,
        dict: MiDict,
    ) -> Result<(ResultClass, MiDict), GdbError> {
        if class == ResultClass::Error {
            let msg = dict
                .get("msg")
                .and_then(|v| v.as_str())
                .unwrap_or("unknown GDB error")
                .to_string();
            return Err(GdbError::MiError {
                cmd: cmd.to_string(),
                msg,
            });
        }
        Ok((class, dict))
    }

    pub async fn file_exec_and_symbols(&self, exe: &Path) -> Result<(), GdbError> {
        let arg = escape_mi_string(&exe.to_string_lossy());
        self.raw_cmd(&format!("-file-exec-and-symbols {arg}"))
            .await?;
        Ok(())
    }

    pub async fn set_exec_arguments(&self, args: &[&str]) -> Result<(), GdbError> {
        let joined: Vec<String> = args.iter().map(|a| escape_mi_string(a)).collect();
        self.raw_cmd(&format!("-exec-arguments {}", joined.join(" ")))
            .await?;
        Ok(())
    }

    /// Bounded timeout for `-target-attach` (`MPIDBG_GDB_ATTACH_TIMEOUT_SECS`, default 45s; `WI-102`).
    pub fn default_attach_timeout() -> std::time::Duration {
        let secs = std::env::var("MPIDBG_GDB_ATTACH_TIMEOUT_SECS")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .filter(|&n| n > 0)
            .unwrap_or(45);
        std::time::Duration::from_secs(secs)
    }

    /// Bounded timeout for `-target-detach` (`MPIDBG_GDB_DETACH_TIMEOUT_SECS`, default 15s; `WI-102`).
    pub fn default_detach_timeout() -> std::time::Duration {
        let secs = std::env::var("MPIDBG_GDB_DETACH_TIMEOUT_SECS")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .filter(|&n| n > 0)
            .unwrap_or(15);
        std::time::Duration::from_secs(secs)
    }

    pub async fn attach(&self, pid: u32) -> Result<(), GdbError> {
        self.attach_with_timeout(pid, Self::default_attach_timeout())
            .await
    }

    pub async fn attach_with_timeout(
        &self,
        pid: u32,
        timeout: std::time::Duration,
    ) -> Result<(), GdbError> {
        let mut attach_rx = self.subscribe();
        self.attached_external.store(true, Ordering::SeqCst);
        if let Err(e) = self
            .raw_cmd_timeout(&format!("-target-attach {pid}"), timeout)
            .await
        {
            self.attached_external.store(false, Ordering::SeqCst);
            if matches!(e, GdbError::Timeout { .. }) {
                self.force_kill().await;
            }
            return Err(e);
        }
        // Drain GDB's asynchronous initial attach `*stopped` notification so callers
        // subscribing after `attach()` only see subsequent execution stops.
        let _ = tokio::time::timeout(std::time::Duration::from_secs(2), async {
            while let Ok(ev) = attach_rx.recv().await {
                if matches!(ev, GdbAsyncEvent::Stopped { .. }) {
                    break;
                }
            }
        })
        .await;
        Ok(())
    }

    pub async fn detach(&self) -> Result<(), GdbError> {
        self.detach_with_timeout(Self::default_detach_timeout())
            .await
    }

    pub async fn detach_with_timeout(&self, timeout: std::time::Duration) -> Result<(), GdbError> {
        let res = self.raw_cmd_timeout("-target-detach", timeout).await;
        self.attached_external.store(false, Ordering::SeqCst);
        if let Err(e) = res {
            if matches!(e, GdbError::Timeout { .. }) {
                self.force_kill().await;
            }
            return Err(e);
        }
        Ok(())
    }

    /// Immediately kills and reaps the GDB child process without waiting for `-gdb-exit`
    /// (used when `-target-attach` / `-target-detach` hangs, `WI-102`).
    pub async fn force_kill(&self) {
        self.exited.store(true, Ordering::SeqCst);
        let child_opt = self.child_handle.lock().unwrap().take();
        if let Some(mut child) = child_opt {
            let _ = child.kill().await;
            let _ = child.wait().await;
        }
        let drained: Vec<_> = self
            .pending
            .lock()
            .unwrap()
            .drain()
            .map(|(_, tx)| tx)
            .collect();
        for tx in drained {
            let _ = tx.send(Err(GdbError::ProcessExited));
        }
    }

    /// Adds a secondary inferior inside the same GDB process (`multi-inferior` pooling).
    pub async fn add_inferior(&self) -> Result<String, GdbError> {
        let (_, dict) = self.raw_cmd("-add-inferior").await?;
        dict.get("inferior")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .ok_or_else(|| GdbError::UnexpectedResponse {
                cmd: "-add-inferior".into(),
                detail: "missing 'inferior' id".into(),
            })
    }

    pub async fn break_insert(&self, spec: &BreakSpec) -> Result<(u32, String), GdbError> {
        let st = self.break_insert_status(spec).await?;
        Ok((st.number, st.location))
    }

    /// Like `break_insert`, but also reports whether GDB left the breakpoint *pending*
    /// (`addr="<PENDING>"`): the location did not resolve in any loaded object, e.g. because the
    /// GDB cannot read the target's debug info or the file/line does not exist yet.
    /// Records the GDB major version (from `gdb --version`) for capability decisions.
    pub fn set_version_major(&self, major: u32) {
        self.version_major.store(major, Ordering::Relaxed);
    }

    /// Whether non-stopping tracepoints can use `dprintf` with type-agnostic `$_as_string()`
    /// arguments: needs GDB >= 14 (Python-backed `$_as_string` is slow on GDB 8.x, and GDB 12.1
    /// prints garbage after the first `printf %s` of an `$_as_string` result; 14.2 and 16.3 are
    /// verified clean) and a working Python convenience function. Probed once per GDB.
    pub async fn supports_fast_trace(&self) -> bool {
        *self
            .fast_trace
            .get_or_init(|| async {
                let major = self.version_major.load(Ordering::Relaxed);
                if major < 14 {
                    return false;
                }
                matches!(self.evaluate_expression("$_as_string(42)").await, Ok(v) if v.contains("42"))
            })
            .await
    }

    /// `-dprintf-insert -f [-c cond] <loc> <format> <args...>` (non-stopping printf breakpoint).
    pub async fn dprintf_insert_status(
        &self,
        spec: &BreakSpec,
        format: &str,
        args: &[String],
    ) -> Result<BreakInsertStatus, GdbError> {
        let mut cmd = String::from("-dprintf-insert -f");
        if let Some(cond) = &spec.condition {
            cmd.push_str(" -c ");
            cmd.push_str(&escape_mi_string(cond));
        }
        cmd.push(' ');
        cmd.push_str(&escape_mi_string(&spec.location));
        cmd.push(' ');
        cmd.push_str(&escape_mi_string(format));
        for a in args {
            cmd.push(' ');
            cmd.push_str(&escape_mi_string(a));
        }
        let (_, dict) = self.raw_cmd(&cmd).await?;
        parse_bkpt_result(&cmd, spec, &dict)
    }

    /// `-break-watch [-r|-a] [-l] <expr>` plus an optional condition (`WI-028`). `expr` may start
    /// with `-l ` to watch the address instead of the expression.
    pub async fn watch_insert_status(
        &self,
        spec: &BreakSpec,
        access: mpidbg_protocol::WatchAccess,
    ) -> Result<BreakInsertStatus, GdbError> {
        use mpidbg_protocol::WatchAccess;
        let mut expr = spec.location.trim();
        if let Some(rest) = expr.strip_prefix("-l ") {
            // MI `-break-watch` has no portable location option (GDB 16 rejects `-l`/`-location`),
            // so use the console command and read the new breakpoint number from `$bpnum`.
            expr = rest.trim();
            let verb = match access {
                WatchAccess::Write => "watch",
                WatchAccess::Read => "rwatch",
                WatchAccess::Access => "awatch",
            };
            self.raw_cmd(&format!(
                "-interpreter-exec console {}",
                escape_mi_string(&format!("{verb} -l {expr}"))
            ))
            .await?;
            let n = self.evaluate_expression("$bpnum").await?;
            let number: u32 = n.trim().parse().map_err(|_| GdbError::UnexpectedResponse {
                cmd: "watch -l".into(),
                detail: format!("unexpected $bpnum `{n}`"),
            })?;
            if let Some(c) = &spec.condition {
                self.raw_cmd(&format!("-break-condition {number} {c}"))
                    .await?;
            }
            return Ok(BreakInsertStatus {
                number,
                location: format!("-location {expr}"),
                pending: false,
            });
        }
        let mut cmd = String::from("-break-watch");
        match access {
            WatchAccess::Write => {}
            WatchAccess::Read => cmd.push_str(" -r"),
            WatchAccess::Access => cmd.push_str(" -a"),
        }
        cmd.push(' ');
        cmd.push_str(&escape_mi_string(expr));
        let (_, dict) = self.raw_cmd(&cmd).await?;
        let wpt = ["wpt", "hw-rwpt", "hw-awpt"]
            .iter()
            .find_map(|k| dict.get(*k))
            .ok_or_else(|| GdbError::UnexpectedResponse {
                cmd: cmd.clone(),
                detail: "missing wpt tuple".into(),
            })?;
        let number = wpt.get_u64_auto("number").unwrap_or(spec.id as u64) as u32;
        if let Some(c) = &spec.condition {
            self.raw_cmd(&format!("-break-condition {number} {c}"))
                .await?;
        }
        Ok(BreakInsertStatus {
            number,
            location: wpt.get_str("exp").unwrap_or(expr).to_string(),
            pending: false,
        })
    }

    pub async fn break_insert_status(
        &self,
        spec: &BreakSpec,
    ) -> Result<BreakInsertStatus, GdbError> {
        let mut cmd = String::from("-break-insert -f");
        if spec.temporary {
            cmd.push_str(" -t");
        }
        if let Some(cond) = &spec.condition {
            cmd.push_str(" -c ");
            cmd.push_str(&escape_mi_string(cond));
        }
        cmd.push(' ');
        cmd.push_str(&escape_mi_string(&spec.location));

        let (_, dict) = self.raw_cmd(&cmd).await?;
        parse_bkpt_result(&cmd, spec, &dict)
    }
}

/// Parses a `^done,bkpt={...}` (single tuple or multi-location list) insertion result.
fn parse_bkpt_result(
    cmd: &str,
    spec: &BreakSpec,
    dict: &MiDict,
) -> Result<BreakInsertStatus, GdbError> {
    {
        let cmd = cmd.to_string();
        let bkpt_val = dict
            .get("bkpt")
            .ok_or_else(|| GdbError::UnexpectedResponse {
                cmd: cmd.clone(),
                detail: "missing bkpt tuple".into(),
            })?;
        // Handle single tuple `{number="1",...}` or multiple-location list `[{number="1",...},...]`
        let tuple_val = match bkpt_val {
            MiValue::Tuple(_) => bkpt_val,
            MiValue::List(items) if !items.is_empty() => &items[0],
            _ => {
                return Err(GdbError::UnexpectedResponse {
                    cmd,
                    detail: "unexpected bkpt shape".into(),
                })
            }
        };
        let num = tuple_val.get_u64_auto("number").unwrap_or(spec.id as u64) as u32;
        let loc = tuple_val
            .get_str("original-location")
            .or_else(|| tuple_val.get_str("func"))
            .unwrap_or(&spec.location)
            .to_string();
        let pending = tuple_val.get_str("pending").is_some()
            || tuple_val.get_str("addr") == Some("<PENDING>");
        Ok(BreakInsertStatus {
            number: num,
            location: loc,
            pending,
        })
    }
}

impl GdbSession {
    pub async fn break_delete(&self, gdb_bkpt_num: u32) -> Result<(), GdbError> {
        self.raw_cmd(&format!("-break-delete {gdb_bkpt_num}"))
            .await?;
        Ok(())
    }

    pub async fn exec_run(&self) -> Result<(), GdbError> {
        self.raw_cmd("-exec-run").await?;
        Ok(())
    }

    pub async fn exec_continue(&self) -> Result<(), GdbError> {
        self.raw_cmd("-exec-continue").await?;
        Ok(())
    }

    pub async fn exec_next(&self) -> Result<(), GdbError> {
        self.raw_cmd("-exec-next").await?;
        Ok(())
    }

    pub async fn exec_step(&self) -> Result<(), GdbError> {
        self.raw_cmd("-exec-step").await?;
        Ok(())
    }

    /// Reverse execution (`-exec-continue --reverse`, ...); only meaningful on an `rr` replay target.
    pub async fn exec_reverse(&self, kind: mpidbg_protocol::ReverseKind) -> Result<(), GdbError> {
        use mpidbg_protocol::ReverseKind::*;
        let cmd = match kind {
            Continue => "-exec-continue --reverse",
            Next => "-exec-next --reverse",
            Step => "-exec-step --reverse",
            Finish => "-exec-finish --reverse",
        };
        self.raw_cmd(cmd).await?;
        Ok(())
    }

    /// Connects to an `rr replay -s <port>` debug server (retrying while it starts) (`WI-022`).
    pub async fn connect_rr(
        &self,
        port: u16,
        exe: Option<&std::path::Path>,
    ) -> Result<(), GdbError> {
        if let Some(exe) = exe {
            let _ = self
                .raw_cmd(&format!(
                    "-file-exec-and-symbols {}",
                    escape_mi_string(&exe.to_string_lossy())
                ))
                .await;
        }
        let mut last = None;
        for _ in 0..200 {
            match self
                .raw_cmd(&format!("-target-select extended-remote 127.0.0.1:{port}"))
                .await
            {
                Ok(_) => return Ok(()),
                Err(e) => {
                    last = Some(e);
                    tokio::time::sleep(std::time::Duration::from_millis(100)).await;
                }
            }
        }
        Err(last.unwrap())
    }

    /// Loads an executable and ELF core dump (`mpidbg core`) and returns the terminating signal
    /// name reported by GDB (e.g. `Some("SIGSEGV")`), or `None` for non-signal snapshots such as
    /// `gcore` outputs.
    pub async fn open_core(&self, exe: &Path, core: &Path) -> Result<Option<String>, GdbError> {
        let mut rx = self.subscribe();
        let timeout = Self::default_attach_timeout();
        if let Err(e) = self
            .raw_cmd_timeout(
                &format!(
                    "-file-exec-and-symbols {}",
                    escape_mi_string(&exe.to_string_lossy())
                ),
                timeout,
            )
            .await
        {
            if matches!(e, GdbError::Timeout { .. }) {
                self.force_kill().await;
            }
            return Err(e);
        }
        let cmd = format!("-target-select core {}", escape_gdb_unquoted_path(core));
        if let Err(e) = self.raw_cmd_timeout(&cmd, timeout).await {
            if matches!(e, GdbError::Timeout { .. }) {
                self.force_kill().await;
            }
            return Err(e);
        }
        let mut console = String::new();
        while let Ok(ev) = rx.try_recv() {
            if let GdbAsyncEvent::ConsoleOutput(s) = ev {
                console.push_str(&s);
            }
        }
        // Console records can race slightly behind the MI result token on loaded hosts.
        if parse_core_terminated_signal(&console).is_none() {
            let _ = tokio::time::timeout(std::time::Duration::from_millis(50), async {
                while let Ok(ev) = rx.recv().await {
                    if let GdbAsyncEvent::ConsoleOutput(s) = ev {
                        console.push_str(&s);
                        if parse_core_terminated_signal(&console).is_some() {
                            break;
                        }
                    }
                }
            })
            .await;
        }
        Ok(parse_core_terminated_signal(&console))
    }

    pub async fn exec_finish(&self) -> Result<(), GdbError> {
        self.raw_cmd("-exec-finish").await?;
        Ok(())
    }

    /// Whether a running inferior is in the middle of a step. A signal stop would end the step, and
    /// `-exec-continue` afterwards would run past the line the user is waiting for.
    pub fn is_stepping(&self) -> bool {
        self.stepping.load(Ordering::SeqCst)
    }

    /// Interrupts a running inferior by delivering `SIGINT` directly to `target_pid`
    /// (if attached externally) or to GDB's isolated process group.
    pub fn interrupt(&self, target_pid: Option<u32>) -> Result<(), GdbError> {
        #[cfg(unix)]
        unsafe {
            let rc = if let Some(pid) = target_pid {
                libc::kill(pid as i32, libc::SIGINT)
            } else if self.gdb_pid > 0 {
                libc::kill(-(self.gdb_pid as i32), libc::SIGINT)
            } else {
                0
            };
            if rc != 0 {
                return Err(GdbError::Io(std::io::Error::last_os_error()));
            }
        }
        Ok(())
    }

    /// `-thread-info`: `(gdb thread id, LWP id if known, thread name)` for every thread.
    /// Runs a CLI command through `-interpreter-exec console` and returns its console output.
    pub async fn console_capture(&self, cmd: &str) -> Result<String, GdbError> {
        let mut rx = self.subscribe();
        self.raw_cmd(&format!(
            "-interpreter-exec console {}",
            crate::escape_mi_string(cmd)
        ))
        .await?;
        // Console stream records precede the `^done` the reader already dispatched.
        let mut out = String::new();
        while let Ok(ev) = rx.try_recv() {
            if let GdbAsyncEvent::ConsoleOutput(t) = ev {
                out.push_str(&t);
            }
        }
        Ok(out)
    }

    /// Disassembles `count` instructions starting at `$pc` (works on live targets and core files,
    /// on both `x86_64` and `aarch64`).
    pub async fn disassemble_around_pc(&self, count: u32) -> Result<Vec<String>, GdbError> {
        let n = count.clamp(1, 128);
        let raw = self.console_capture(&format!("x/{n}i $pc")).await?;
        let mut lines: Vec<String> = raw
            .lines()
            .map(|l| l.trim_end_matches('\r').replace('\t', "    "))
            .filter(|l| !l.trim().is_empty())
            .collect();
        if lines.is_empty() {
            let fallback = self.console_capture("disassemble $pc,+64").await?;
            lines = fallback
                .lines()
                .map(|l| l.trim_end_matches('\r').replace('\t', "    "))
                .filter(|l| !l.trim().is_empty())
                .collect();
        }
        Ok(lines)
    }

    /// Reads general-purpose registers via `info registers` (portable across `x86_64`/`aarch64`
    /// and ELF core files).
    pub async fn read_registers(&self) -> Result<Vec<(String, String)>, GdbError> {
        let raw = self.console_capture("info registers").await?;
        Ok(parse_info_registers_output(&raw))
    }

    /// Device focus when the inferior is stopped in GPU code (`cuda-gdb` / `rocgdb`), else `None`.
    pub async fn gpu_focus(&self) -> Option<mpidbg_protocol::GpuFocusWire> {
        match self.flavor {
            GdbFlavor::CudaGdb => {
                let focus = self
                    .console_capture("cuda kernel block thread device sm warp lane")
                    .await
                    .ok()?;
                let focus = if focus.contains("lane") {
                    focus
                } else {
                    // Host stopped (e.g. interrupted in `cudaDeviceSynchronize`) while a kernel is still
                    // resident on the device: switch focus to it so the kernel and its thread are visible.
                    let kernels = self.console_capture("info cuda kernels").await.ok()?;
                    if !kernels.lines().any(|l| {
                        l.trim_start()
                            .starts_with(|c: char| c.is_ascii_digit() || c == '*')
                    }) {
                        return None;
                    }
                    self.console_capture("cuda kernel 0").await.ok()?;
                    let again = self
                        .console_capture("cuda kernel block thread device sm warp lane")
                        .await
                        .ok()?;
                    if !again.contains("lane") {
                        return None;
                    }
                    again
                };
                let warps = self.console_capture("info cuda warps").await.ok();
                let mut f = crate::gpu::parse_cuda_focus(&focus, warps.as_deref())?;
                if let Ok(frames) = self.stack_list_frames(Some(0), Some(0)).await {
                    if let Some(fr) = frames.first() {
                        f.kernel = Some(fr.func.split('<').next().unwrap_or(&fr.func).to_string());
                    }
                }
                Some(f)
            }
            GdbFlavor::RocGdb => {
                let (_, dict) = self.raw_cmd("-thread-info").await.ok()?;
                let cur = dict
                    .get("current-thread-id")
                    .and_then(|v| v.as_str())?
                    .to_string();
                let threads = dict.get("threads").and_then(|t| t.as_list())?;
                let is_wave = |t: &MiValue| {
                    t.get_str("target-id")
                        .is_some_and(|x| crate::gpu::parse_amdgpu_wave(x).is_some())
                };
                let mut t = threads
                    .iter()
                    .find(|t| t.get_str("id") == Some(cur.as_str()))?;
                if !is_wave(t) {
                    // Host thread stopped (e.g. interrupted in `hipDeviceSynchronize`) while a kernel's waves
                    // are still resident: select one so the kernel and lane are visible.
                    t = threads.iter().find(|t| is_wave(t))?;
                    let id = t.get_str("id")?.to_string();
                    self.raw_cmd(&format!("-thread-select {id}")).await.ok()?;
                }
                let tid = t.get_str("target-id")?;
                crate::gpu::parse_amdgpu_wave(tid)?;
                let kernel = t
                    .as_dict()
                    .and_then(|d| d.get("frame"))
                    .and_then(|f| f.get_str("func"))
                    .map(str::to_string);
                let lane = self.evaluate_expression("$_lane").await.ok();
                let exec = self.evaluate_expression("$exec").await.ok();
                let pos = self.evaluate_expression("$_lane_workgroup_pos").await.ok();
                crate::gpu::amdgpu_focus(
                    tid,
                    lane.as_deref(),
                    exec.as_deref(),
                    pos.as_deref(),
                    kernel.as_deref(),
                )
            }
            GdbFlavor::GnuGdb | GdbFlavor::OneApiGdb => None,
        }
    }

    pub async fn thread_list(&self) -> Result<Vec<(String, Option<u32>, String)>, GdbError> {
        let (_, dict) = self.raw_cmd("-thread-info").await?;
        let mut out = Vec::new();
        let items: Vec<&MiValue> = match dict.get("threads") {
            Some(MiValue::List(items)) => items.iter().collect(),
            Some(MiValue::KeyedList(pairs)) => pairs.iter().map(|(_, v)| v).collect(),
            _ => Vec::new(),
        };
        for t in items {
            let Some(id) = t.get_str("id") else { continue };
            let lwp = t.get_str("target-id").and_then(|s| {
                s.split("LWP ").nth(1).and_then(|r| {
                    r.trim_end_matches(')')
                        .split_whitespace()
                        .next()?
                        .parse::<u32>()
                        .ok()
                })
            });
            out.push((
                id.to_string(),
                lwp,
                t.get_str("name").unwrap_or("").to_string(),
            ));
        }
        Ok(out)
    }

    /// GDB's currently selected thread id (`-thread-info`).
    pub async fn current_thread_id(&self) -> Option<String> {
        let (_, dict) = self.raw_cmd("-thread-info").await.ok()?;
        dict.get("current-thread-id")
            .and_then(|v| v.as_str())
            .map(str::to_string)
    }

    /// `-thread-select <id>`.
    pub async fn select_thread(&self, id: &str) -> Result<(), GdbError> {
        self.raw_cmd(&format!("-thread-select {id}"))
            .await
            .map(|_| ())
    }

    /// `-stack-list-frames --thread <id> <low> <high>` for one GDB thread.
    pub async fn stack_list_frames_thread(
        &self,
        thread_id: &str,
        low: u32,
        high: u32,
    ) -> Result<Vec<StackFrameWire>, GdbError> {
        self.stack_list_frames_cmd(format!(
            "-stack-list-frames --thread {thread_id} {low} {high}"
        ))
        .await
    }

    pub async fn stack_list_frames(
        &self,
        low: Option<u32>,
        high: Option<u32>,
    ) -> Result<Vec<StackFrameWire>, GdbError> {
        let cmd = match (low, high) {
            (Some(l), Some(h)) => format!("-stack-list-frames {l} {h}"),
            _ => "-stack-list-frames".to_string(),
        };
        self.stack_list_frames_cmd(cmd).await
    }

    /// Selects stack frame `level` (`-stack-select-frame <level>`) (`WI-031`).
    pub async fn stack_select_frame(&self, level: u32) -> Result<(), GdbError> {
        self.raw_cmd(&format!("-stack-select-frame {level}"))
            .await?;
        Ok(())
    }

    /// Queries the currently selected stack frame (`-stack-info-frame`) (`WI-031`).
    pub async fn stack_info_frame(&self) -> Result<StackFrameWire, GdbError> {
        let (_, dict) = self.raw_cmd("-stack-info-frame").await?;
        if let Some(frame_val) = dict.get("frame") {
            if let Some(f) = parse_frame_value(frame_val) {
                return Ok(f);
            }
        }
        let frames = self.stack_list_frames(Some(0), Some(0)).await?;
        frames
            .into_iter()
            .next()
            .ok_or_else(|| GdbError::UnexpectedResponse {
                cmd: "-stack-info-frame".into(),
                detail: "missing frame field".into(),
            })
    }

    async fn stack_list_frames_cmd(&self, cmd: String) -> Result<Vec<StackFrameWire>, GdbError> {
        let (_, dict) = self.raw_cmd(&cmd).await?;
        let stack_val = dict
            .get("stack")
            .ok_or_else(|| GdbError::UnexpectedResponse {
                cmd: cmd.clone(),
                detail: "missing stack field".into(),
            })?;

        let mut frames = Vec::new();
        match stack_val {
            MiValue::KeyedList(pairs) => {
                for (_, val) in pairs {
                    if let Some(f) = parse_frame_value(val) {
                        frames.push(f);
                    }
                }
            }
            MiValue::List(items) => {
                for val in items {
                    if let Some(f) = parse_frame_value(val) {
                        frames.push(f);
                    }
                }
            }
            _ => {}
        }
        Ok(frames)
    }

    pub async fn stack_list_variables(&self) -> Result<Vec<LocalVar>, GdbError> {
        let cmd = "-stack-list-variables --simple-values";
        let (_, dict) = self.raw_cmd(cmd).await?;
        let mut out = Vec::new();
        if let Some(MiValue::List(items)) = dict.get("variables") {
            for item in items {
                if let Some(name) = item.get_str("name") {
                    out.push(LocalVar {
                        name: name.to_string(),
                        var_type: item.get_str("type").map(|s| s.to_string()),
                        value: item.get_str("value").map(|s| s.to_string()),
                        is_arg: item.get_str("arg") == Some("1"),
                    });
                }
            }
        }
        Ok(out)
    }

    pub async fn evaluate_expression(&self, expr: &str) -> Result<String, GdbError> {
        let cmd = format!("-data-evaluate-expression {}", escape_mi_string(expr));
        let (_, dict) = self.raw_cmd(&cmd).await?;
        dict.get("value")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .ok_or_else(|| GdbError::UnexpectedResponse {
                cmd,
                detail: "missing 'value' field".into(),
            })
    }

    /// Assigns `lhs = rhs` in the selected frame via `set variable`, then evaluates `lhs` to
    /// return the confirmed new value.
    pub async fn assign_variable(&self, lhs: &str, rhs: &str) -> Result<String, GdbError> {
        let console_cmd = format!("set variable {lhs} = {rhs}");
        let mi_cmd = format!(
            "-interpreter-exec console {}",
            escape_mi_string(&console_cmd)
        );
        let _ = self.raw_cmd(&mi_cmd).await?;
        self.evaluate_expression_compat(lhs).await
    }

    /// `evaluate_expression`, plus Fortran array-inquiry intrinsics (`lbound`/`ubound`/`size`/
    /// `shape`) answered from the runtime type when this GDB lacks them (GDB < 11).
    pub async fn evaluate_expression_compat(&self, expr: &str) -> Result<String, GdbError> {
        match self.evaluate_expression(expr).await {
            Ok(v) => Ok(v),
            Err(err) => {
                let Some((kind, array, dim)) = crate::fortran::parse_inquiry(expr) else {
                    return Err(err);
                };
                let Ok(ty) = self.query_dynamic_type(&array).await else {
                    return Err(err);
                };
                crate::fortran::parse_dims(&ty)
                    .and_then(|dims| crate::fortran::eval_inquiry(kind, &dims, dim))
                    .ok_or(err)
            }
        }
    }

    /// Resolves the live dynamic DWARF type of an expression (including runtime-allocated
    /// Fortran `allocatable` / `pointer` array lower & upper bounds, e.g. `real(kind=8) (0:5,-1:4)`).
    pub async fn query_dynamic_type(&self, expr: &str) -> Result<String, GdbError> {
        let create_cmd = format!("-var-create - * {}", escape_mi_string(expr));
        let (_, dict) = self.raw_cmd(&create_cmd).await?;
        let var_name = dict
            .get("name")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        let dyn_type = dict
            .get("type")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        if let Some(vn) = var_name {
            let _ = self
                .raw_cmd(&format!("-var-delete {}", escape_mi_string(&vn)))
                .await;
        }
        dyn_type.ok_or_else(|| GdbError::UnexpectedResponse {
            cmd: create_cmd,
            detail: "missing 'type' field in -var-create".into(),
        })
    }

    pub async fn read_memory_bytes(&self, addr: u64, count: usize) -> Result<Vec<u8>, GdbError> {
        let cmd = format!("-data-read-memory-bytes 0x{addr:x} {count}");
        let (_, dict) = self.raw_cmd(&cmd).await?;
        let mem_list = dict
            .get("memory")
            .and_then(|v| v.as_list())
            .ok_or_else(|| GdbError::UnexpectedResponse {
                cmd: cmd.clone(),
                detail: "missing memory list".into(),
            })?;
        let mut bytes = Vec::with_capacity(count);
        for region in mem_list {
            if let Some(hex) = region.get_str("contents") {
                for i in (0..hex.len()).step_by(2) {
                    if i + 2 <= hex.len() {
                        if let Ok(b) = u8::from_str_radix(&hex[i..i + 2], 16) {
                            bytes.push(b);
                        }
                    }
                }
            }
        }
        Ok(bytes)
    }

    pub async fn shutdown(&self) -> Result<(), GdbError> {
        let _ = self
            .raw_cmd_timeout("-gdb-exit", std::time::Duration::from_secs(3))
            .await;
        self.force_kill().await;
        Ok(())
    }
}

impl Drop for GdbSession {
    fn drop(&mut self) {
        #[cfg(unix)]
        if !self.attached_external.load(Ordering::SeqCst) && self.gdb_pid > 0 {
            unsafe {
                let _ = libc::kill(-(self.gdb_pid as i32), libc::SIGKILL);
            }
        }
    }
}

/// `Some(true)` for a step, `Some(false)` for a plain resume, `None` if `cmd` does not resume the inferior.
fn is_step_command(cmd: &str) -> Option<bool> {
    let verb = cmd.split_whitespace().next()?;
    match verb {
        "-exec-continue" | "-exec-run" => Some(cmd.contains("--reverse")),
        "-exec-interrupt" | "-exec-arguments" => None,
        v if v.starts_with("-exec-") => Some(true),
        _ => None,
    }
}

#[cfg(test)]
mod step_command_tests {
    use super::is_step_command;

    #[test]
    fn bug031_steps_are_told_from_plain_resumes() {
        assert_eq!(is_step_command("-exec-next"), Some(true));
        assert_eq!(is_step_command("-exec-finish"), Some(true));
        assert_eq!(is_step_command("-exec-continue --reverse"), Some(true));
        assert_eq!(is_step_command("-exec-continue"), Some(false));
        assert_eq!(is_step_command("-exec-interrupt"), None);
        assert_eq!(is_step_command("-stack-list-frames 0 1"), None);
    }
}

fn parse_frame_value(val: &MiValue) -> Option<StackFrameWire> {
    let _dict = val.as_dict()?;
    Some(StackFrameWire {
        level: val.get_u64_auto("level").unwrap_or(0) as u32,
        addr: val.get_u64_auto("addr").unwrap_or(0),
        func: val.get_str("func").unwrap_or("??").to_string(),
        file: val.get_str("file").map(|s| s.to_string()),
        fullname: val.get_str("fullname").map(|s| s.to_string()),
        line: val.get_u64_auto("line").map(|n| n as u32),
    })
}

fn parse_stop_reason(results: &MiDict) -> StopReason {
    match results.get("reason").and_then(|v| v.as_str()) {
        Some("breakpoint-hit") => {
            let bkpt_id = results
                .get("bkptno")
                .and_then(|v| v.as_str())
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or(0);
            StopReason::BreakpointHit { bkpt_id }
        }
        Some(
            r @ ("watchpoint-trigger" | "read-watchpoint-trigger" | "access-watchpoint-trigger"),
        ) => {
            // write: wpt + value={old,new}; read: hw-rwpt + value="v"; access: hw-awpt + value={old,new} or value="v"
            let wpt = ["wpt", "hw-rwpt", "hw-awpt"]
                .iter()
                .find_map(|k| results.get(*k));
            let bkpt_id = wpt.and_then(|w| w.get_u64_auto("number")).unwrap_or(0) as u32;
            let expr = wpt
                .and_then(|w| w.get_str("exp"))
                .unwrap_or("?")
                .to_string();
            let value = results.get("value");
            let (old, new) = match value {
                Some(v) if v.as_dict().is_some() => (
                    v.get_str("old").map(str::to_string),
                    v.get_str("new").map(str::to_string),
                ),
                Some(v) => (None, v.as_str().map(str::to_string)),
                None => (None, None),
            };
            let _ = r;
            StopReason::WatchpointTrigger {
                bkpt_id,
                expr,
                old,
                new,
                scope_exit: false,
            }
        }
        Some("watchpoint-scope") => StopReason::WatchpointTrigger {
            bkpt_id: results
                .get("wpnum")
                .and_then(|v| v.as_str())
                .and_then(|s| s.parse().ok())
                .unwrap_or(0),
            expr: String::new(),
            old: None,
            new: None,
            scope_exit: true,
        },
        Some("end-stepping-range") | Some("function-finished") => StopReason::EndSteppingRange,
        Some("signal-received") => {
            let sig = results
                .get("signal-name")
                .and_then(|v| v.as_str())
                .unwrap_or("SIG?")
                .to_string();
            let meaning = results
                .get("signal-meaning")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            if sig == "SIGINT" {
                StopReason::Interrupted
            } else {
                StopReason::SignalReceived {
                    signal_name: sig,
                    meaning,
                }
            }
        }
        Some("exited-normally") => StopReason::ExitedNormally,
        Some("exited") => {
            let code = results
                .get("exit-code")
                .and_then(|v| v.as_str())
                .and_then(|s| i32::from_str_radix(s.trim_start_matches('0'), 8).ok())
                .unwrap_or(1);
            StopReason::Exited { code }
        }
        // GDB 8.2 `-target-attach` emits `*stopped,frame={...}` with no `reason` field
        None => StopReason::Interrupted,
        Some(other) => StopReason::Unknown(other.to_string()),
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    fn write_fake_gdb(name: &str, hang_on: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("mpidbg-fake-gdb-{}-{name}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("fake_gdb.sh");
        let script = format!(
            "#!/bin/sh\n\
             echo '(gdb) '\n\
             while IFS= read -r line; do\n\
               tok=$(printf '%s' \"$line\" | sed -E 's/^([0-9]+).*/\\1/')\n\
               case \"$line\" in\n\
                 *\"{hang_on}\"*) sleep 60 ;;\n\
                 *-gdb-exit*) printf '%s^exit\\n' \"$tok\"; exit 0 ;;\n\
                 *) printf '%s^done\\n(gdb) \\n' \"$tok\" ;;\n\
               esac\n\
             done\n"
        );
        std::fs::write(&path, script).unwrap();
        let mut perms = std::fs::metadata(&path).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&path, perms).unwrap();
        path
    }

    #[tokio::test]
    async fn wi102_hung_target_attach_times_out_and_kills_gdb() {
        let fake = write_fake_gdb("attach", "-target-attach");
        let sess = GdbSession::spawn(GdbConfig {
            program: fake.clone(),
            ..GdbConfig::default()
        })
        .await
        .expect("spawn fake gdb");
        let started = std::time::Instant::now();
        let err = sess
            .attach_with_timeout(12345, std::time::Duration::from_millis(250))
            .await
            .expect_err("hung attach must time out");
        assert!(
            matches!(err, GdbError::Timeout { ref cmd, .. } if cmd.contains("-target-attach")),
            "expected Timeout, got {err:?}"
        );
        assert!(
            started.elapsed() < std::time::Duration::from_secs(3),
            "attach timeout took too long: {:?}",
            started.elapsed()
        );
        // Shutdown must also return immediately without hanging.
        let _ = sess.shutdown().await;
        let _ = std::fs::remove_dir_all(fake.parent().unwrap());
    }

    #[tokio::test]
    async fn wi102_hung_target_detach_times_out_and_kills_gdb() {
        let fake = write_fake_gdb("detach", "-target-detach");
        let sess = GdbSession::spawn(GdbConfig {
            program: fake.clone(),
            ..GdbConfig::default()
        })
        .await
        .expect("spawn fake gdb");
        let started = std::time::Instant::now();
        let err = sess
            .detach_with_timeout(std::time::Duration::from_millis(250))
            .await
            .expect_err("hung detach must time out");
        assert!(
            matches!(err, GdbError::Timeout { ref cmd, .. } if cmd.contains("-target-detach")),
            "expected Timeout, got {err:?}"
        );
        assert!(
            started.elapsed() < std::time::Duration::from_secs(3),
            "detach timeout took too long: {:?}",
            started.elapsed()
        );
        let _ = sess.shutdown().await;
        let _ = std::fs::remove_dir_all(fake.parent().unwrap());
    }

    #[test]
    fn parses_core_terminated_signal_from_gdb_console() {
        assert_eq!(
            parse_core_terminated_signal(
                "Core was generated by `./app 3'.\nProgram terminated with signal SIGSEGV, Segmentation fault.\n"
            ),
            Some("SIGSEGV".into())
        );
        assert_eq!(
            parse_core_terminated_signal("Program terminated with signal SIGABRT, Aborted.\n"),
            Some("SIGABRT".into())
        );
        assert_eq!(
            parse_core_terminated_signal("Program terminated with signal 6, Aborted.\n"),
            Some("SIGABRT".into())
        );
        assert_eq!(
            parse_core_terminated_signal("[New LWP 12345]\nCore was generated by `./app 0'.\n"),
            None
        );
    }

    #[test]
    fn parses_info_registers_for_x86_64_and_aarch64() {
        let x86 = "\
rax            0x2a                42
rsp            0x7ffc12345670      0x7ffc12345670
rip            0x401234            0x401234 <main+20>
";
        let regs = parse_info_registers_output(x86);
        assert_eq!(regs.len(), 3);
        assert_eq!(regs[0], ("rax".into(), "0x2a 42".into()));
        assert_eq!(
            regs[1],
            ("rsp".into(), "0x7ffc12345670 0x7ffc12345670".into())
        );
        assert_eq!(
            regs[2],
            ("rip".into(), "0x401234 0x401234 <main+20>".into())
        );

        let arm = "\
x0             0x1                 1
sp             0xffffe0001000      0xffffe0001000
pc             0xaaaa00001234      0xaaaa00001234 <crash_here+16>
";
        let aregs = parse_info_registers_output(arm);
        assert_eq!(aregs.len(), 3);
        assert_eq!(aregs[0], ("x0".into(), "0x1 1".into()));
        assert_eq!(
            aregs[1],
            ("sp".into(), "0xffffe0001000 0xffffe0001000".into())
        );
    }
}

/// Parses GDB's `info registers` console output into `(name, normalized_value)` pairs.
pub fn parse_info_registers_output(console: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for line in console.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Some((name, rest)) = trimmed.split_once(char::is_whitespace) else {
            continue;
        };
        if !name
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_')
        {
            continue;
        }
        let val = rest.split_whitespace().collect::<Vec<_>>().join(" ");
        if !val.is_empty() {
            out.push((name.to_string(), val));
        }
    }
    out
}

/// Escapes a filesystem path for GDB commands that do not strip surrounding quotes
/// (such as `-target-select core <path>`).
fn escape_gdb_unquoted_path(path: &Path) -> String {
    let mut out = String::new();
    for ch in path.to_string_lossy().chars() {
        if matches!(ch, ' ' | '\t' | '\\' | '"' | '\'') {
            out.push('\\');
        }
        out.push(ch);
    }
    out
}

/// Extracts the terminating signal name (e.g. `"SIGSEGV"`) from GDB's core-load console output.
pub fn parse_core_terminated_signal(console: &str) -> Option<String> {
    const MARKER: &str = "Program terminated with signal ";
    for line in console.lines() {
        let Some(rest) = line.split_once(MARKER).map(|(_, r)| r) else {
            continue;
        };
        let token = rest
            .split(|c: char| c == ',' || c.is_whitespace() || c == '.')
            .find(|s| !s.is_empty())?;
        if token.starts_with("SIG") {
            return Some(token.to_string());
        }
        if let Ok(num) = token.parse::<i32>() {
            let mapped = match num {
                4 => "SIGILL",
                5 => "SIGTRAP",
                6 => "SIGABRT",
                7 => "SIGBUS",
                8 => "SIGFPE",
                9 => "SIGKILL",
                11 => "SIGSEGV",
                24 => "SIGXCPU",
                25 => "SIGXFSZ",
                31 => "SIGSYS",
                _ => continue,
            };
            return Some(mapped.to_string());
        }
    }
    None
}
