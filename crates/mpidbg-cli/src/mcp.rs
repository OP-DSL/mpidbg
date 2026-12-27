//! Model Context Protocol (MCP) stdio server (`mpidbg mcp`, `WI-091`, `WI-100`).
//!
//! Exposes `mpidbg --agent --json` and persistent `mpidbg session` workflows as typed JSON-RPC 2.0
//! tools over newline-delimited stdio, supporting concurrent tool calls, `notifications/cancelled`
//! cancellation (killing the child process group), `outputSchema` declarations, and structured
//! divergence data (`why-diverged --json`) without scraping Markdown.

use anyhow::{Context, Result};
use mpidbg_coord::offline::AgentDigestJson;
use mpidbg_coord::WhyDivergedReport;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{BufRead, Write};
use std::path::Path;
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::AsyncReadExt;
use tokio::process::Command;
use tokio::sync::{mpsc, watch, Mutex as AsyncMutex};

const MCP_PROTOCOL_VERSION: &str = "2025-06-18";

/// Longest stretch of raw debugger or child output a tool result passes back verbatim. The point of the tools is a
/// small structured answer for a model's context window; the raw text is only a fallback.
const MAX_RAW_BYTES: usize = 32 * 1024;

/// Longest session identifier (it becomes part of a Unix socket path, which is limited to about 100 bytes).
const MAX_SESSION_ID: usize = 40;

/// Sessions this server started and has not stopped: they are stopped when the client goes away, so a closed agent
/// window does not leave MPI ranks or an `srun` allocation behind for the session server's idle timeout.
static STARTED_SESSIONS: Mutex<Vec<String>> = Mutex::new(Vec::new());

type InFlightMap = Arc<AsyncMutex<HashMap<String, watch::Sender<bool>>>>;

#[derive(Debug, Deserialize)]
struct JsonRpcRequest {
    #[allow(dead_code)]
    jsonrpc: Option<String>,
    #[serde(default)]
    id: Option<Value>,
    method: String,
    #[serde(default)]
    params: Value,
}

#[derive(Debug, Serialize)]
struct JsonRpcResponse {
    jsonrpc: &'static str,
    id: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<JsonRpcError>,
}

#[derive(Debug, Serialize)]
struct JsonRpcError {
    code: i64,
    message: String,
}

enum SubcommandOutcome {
    Completed {
        ok: bool,
        stdout: String,
        stderr: String,
    },
    Cancelled,
}

fn var_entry_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "scope": { "type": "string" },
            "name": { "type": "string" },
            "values": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "ranks": { "type": "string" },
                        "value": { "type": "string" }
                    },
                    "required": ["ranks", "value"]
                }
            }
        },
        "required": ["scope", "name", "values"]
    })
}

/// Returns the static MCP `tools/list` catalog with strict input and output JSON schemas.
pub fn tool_definitions() -> Value {
    let var_array_schema = json!({ "type": "array", "items": var_entry_schema() });
    let nullable_string = json!({ "type": ["string", "null"] });
    let string_array = json!({ "type": "array", "items": { "type": "string" } });
    let triage_output_schema = json!({
        "type": "object",
        "properties": {
            "schema_version": { "type": "integer" },
            "outcome": { "type": "string" },
            "outcome_detail": { "type": "string" },
            "world_size": { "type": "integer" },
            "nodes": { "type": "integer" },
            "duration_s": { "type": "number" },
            "affected_ranks": nullable_string,
            "signal": nullable_string,
            "primary_location": nullable_string,
            "sites": string_array,
            "divergent_vars": var_array_schema,
            "divergent_globals": var_array_schema,
            "deadlock_summary": nullable_string,
            "mpi_state": { "type": "object" },
            "optimized_out_fraction": nullable_string,
            "stack_tree": { "type": "string" },
            "stderr_excerpt": string_array,
            "suggested_next_step": { "type": "string" },
            "suggestions": string_array
        },
        "required": ["schema_version", "outcome", "suggested_next_step"]
    });

    json!({
        "tools": [
            {
                "name": "triage_run",
                "description": "One-shot autonomous parallel MPI triage (`mpidbg --agent --json`). ALWAYS call this FIRST on any MPI crash, hang, deadlock, or non-zero exit before opening a session or reading raw logs. Returns structured JSON with outcome, primary_location, divergent_vars, divergent_globals, deadlock_summary, and suggested_next_step.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "launch_argv": {
                            "type": "array",
                            "items": { "type": "string" },
                            "minItems": 1,
                            "description": "Full MPI launcher command as argv array, e.g. [\"mpirun\", \"-np\", \"4\", \"./app\"] or [\"srun\", \"-n\", \"8\", \"./app\"]."
                        },
                        "msgq": {
                            "type": "boolean",
                            "default": true,
                            "description": "Load the PMPI message-queue & collective tracker (`--msgq`) for deadlock cycles, incomplete collectives, and call-site mismatches."
                        },
                        "heap": {
                            "type": "boolean",
                            "default": false,
                            "description": "Track per-rank heap high-water marks (`--heap`)."
                        },
                        "hang_timeout": {
                            "type": "integer",
                            "minimum": 1,
                            "default": 10,
                            "description": "Seconds without a stop/exit before interrupting and analyzing a hang."
                        },
                        "max_time": {
                            "type": "integer",
                            "minimum": 5,
                            "default": 120,
                            "description": "Overall cap in seconds for the triage run."
                        },
                        "cwd": {
                            "type": "string",
                            "description": "Optional working directory for launching the MPI job."
                        }
                    },
                    "required": ["launch_argv"]
                },
                "outputSchema": triage_output_schema
            },
            {
                "name": "triage_core",
                "description": "One-shot post-mortem triage of ELF core dumps (`mpidbg --agent --json core <exe> <cores...>`). Accepts individual core file paths and/or directories containing core files. Returns the same structured JSON digest as `triage_run`.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "exe": {
                            "type": "string",
                            "description": "Path to the executable that produced the core dumps."
                        },
                        "cores": {
                            "type": "array",
                            "items": { "type": "string" },
                            "minItems": 1,
                            "description": "Paths to ELF core files and/or directories containing core files."
                        },
                        "max_time": {
                            "type": "integer",
                            "minimum": 5,
                            "default": 60,
                            "description": "Overall cap in seconds for post-mortem triage."
                        },
                        "cwd": {
                            "type": "string",
                            "description": "Optional working directory."
                        }
                    },
                    "required": ["exe", "cores"]
                },
                "outputSchema": triage_output_schema
            },
            {
                "name": "session_start",
                "description": "Start a persistent background `mpidbg session` holding the MPI job stopped after MPI_Init (or opening ELF core files when `core: true`) so follow-up commands (`why_diverged`, `deadlock`, `session_exec`) run without relaunching mpirun/srun.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "session_id": {
                            "type": "string",
                            "description": "Short session identifier (letters, digits, -, _; at most 40). Defaults to an identifier unique to this MCP server process, so two agents never share or stop each other's session."
                        },
                        "launch_argv": {
                            "type": "array",
                            "items": { "type": "string" },
                            "minItems": 1,
                            "description": "Full MPI launcher command as argv array, or `[exe, core_or_dir, ...]` when `core` is true."
                        },
                        "core": {
                            "type": "boolean",
                            "default": false,
                            "description": "Open post-mortem ELF core files (`mpidbg session start --core -- <exe> <cores...>`) instead of launching a live MPI job."
                        },
                        "msgq": {
                            "type": "boolean",
                            "default": true,
                            "description": "Enable PMPI message-queue & collective tracking."
                        },
                        "heap": {
                            "type": "boolean",
                            "default": false,
                            "description": "Enable per-rank heap tracking."
                        },
                        "hang_timeout": {
                            "type": "integer",
                            "minimum": 1,
                            "default": 10,
                            "description": "Seconds before `continue` interrupts a hang and returns the hang summary."
                        },
                        "cwd": {
                            "type": "string",
                            "description": "Optional working directory."
                        }
                    },
                    "required": ["launch_argv"]
                },
                "outputSchema": {
                    "type": "object",
                    "properties": {
                        "ok": { "type": "boolean" },
                        "session_id": { "type": "string" },
                        "output": { "type": "string" },
                        "stderr": { "type": "string" },
                        "suggested_next_step": { "type": "string" }
                    },
                    "required": ["ok", "session_id", "output", "stderr", "suggested_next_step"]
                }
            },
            {
                "name": "session_exec",
                "description": "Execute one or more `;`-separated debugger commands (`break`, `continue`, `frame user`, `diff-ranks`, `outliers`, `provenance`, `print`, `locals`, `stree`) in a running `mpidbg session`. NOTE: this runs arbitrary debugger commands, including expression evaluation and function calls in the debugged processes, with the user's privileges: allow-list it as you would a shell.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "session_id": {
                            "type": "string",
                            "description": "Session identifier passed to `session_start` (defaults to this server's own session)."
                        },
                        "command": {
                            "type": "string",
                            "description": "Debugger command string, e.g. \"continue\" or \"break solver.c:42; continue; locals\"."
                        },
                        "timeout": {
                            "type": "integer",
                            "minimum": 1,
                            "description": "Optional hard return bound in seconds for `continue`."
                        }
                    },
                    "required": ["command"]
                },
                "outputSchema": {
                    "type": "object",
                    "properties": {
                        "ok": { "type": "boolean" },
                        "session_id": { "type": "string" },
                        "command": { "type": "string" },
                        "output": { "type": "string" },
                        "stderr": { "type": "string" },
                        "suggested_next_step": { "type": "string" }
                    },
                    "required": ["ok", "session_id", "command", "output", "stderr", "suggested_next_step"]
                }
            },
            {
                "name": "session_status",
                "description": "Query the current rank states (`stopped`, `running`, `faulting`, `exited`) of a running `mpidbg session`.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "session_id": {
                            "type": "string",
                            "description": "Defaults to this server's own session."
                        }
                    }
                },
                "outputSchema": {
                    "type": "object",
                    "properties": {
                        "ok": { "type": "boolean" },
                        "session_id": { "type": "string" },
                        "output": { "type": "string" },
                        "stderr": { "type": "string" }
                    },
                    "required": ["ok", "session_id", "output", "stderr"]
                }
            },
            {
                "name": "session_stop",
                "description": "Terminate a running `mpidbg session` and clean up its socket and target processes.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "session_id": {
                            "type": "string",
                            "description": "Defaults to this server's own session."
                        }
                    }
                },
                "outputSchema": {
                    "type": "object",
                    "properties": {
                        "ok": { "type": "boolean" },
                        "session_id": { "type": "string" },
                        "output": { "type": "string" },
                        "stderr": { "type": "string" }
                    },
                    "required": ["ok", "session_id", "output", "stderr"]
                }
            },
            {
                "name": "why_diverged",
                "description": "High-signal parallel divergence analysis (`why-diverged --json`) on a stopped `mpidbg session`: returns structured primary_location, sites, divergence_points, divergent_vars, divergent_globals, and suggested_next_step. Prefer calling this BEFORE inspecting raw message queues.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "session_id": {
                            "type": "string",
                            "description": "Defaults to this server's own session."
                        },
                        "scope": {
                            "type": "string",
                            "description": "Optional process set: a rank list in brackets such as \"[0-3]\", or a named set such as \"$faulting\" or \"@$faulting\". Nothing else is accepted."
                        }
                    }
                },
                "outputSchema": {
                    "type": "object",
                    "properties": {
                        "ok": { "type": "boolean" },
                        "session_id": { "type": "string" },
                        "outcome": { "type": "string" },
                        "primary_location": nullable_string,
                        "sites": string_array,
                        "divergence_points": { "type": "array", "items": { "type": "object" } },
                        "divergent_vars": var_array_schema,
                        "divergent_globals": var_array_schema,
                        "optimized_out_fraction": nullable_string,
                        "deadlock_summary": nullable_string,
                        "raw_output": { "type": "string" },
                        "stderr": { "type": "string" },
                        "suggested_next_step": { "type": "string" }
                    },
                    "required": ["ok", "session_id", "outcome", "divergent_vars", "divergent_globals", "raw_output", "stderr", "suggested_next_step"]
                }
            },
            {
                "name": "deadlock",
                "description": "Run MPI wait-for graph and collective mismatch analysis (`deadlock`) on a stopped `mpidbg session`, returning structured deadlock_summary and suggested_next_step.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "session_id": {
                            "type": "string",
                            "description": "Defaults to this server's own session."
                        }
                    }
                },
                "outputSchema": {
                    "type": "object",
                    "properties": {
                        "ok": { "type": "boolean" },
                        "session_id": { "type": "string" },
                        "outcome": { "type": "string" },
                        "primary_location": nullable_string,
                        "divergent_vars": var_array_schema,
                        "divergent_globals": var_array_schema,
                        "deadlock_summary": nullable_string,
                        "raw_output": { "type": "string" },
                        "stderr": { "type": "string" },
                        "suggested_next_step": { "type": "string" }
                    },
                    "required": ["ok", "session_id", "outcome", "divergent_vars", "divergent_globals", "raw_output", "stderr", "suggested_next_step"]
                }
            }
        ]
    })
}

fn kill_process_group(pid: Option<u32>) {
    if let Some(pid) = pid {
        // SAFETY: plain kill(2) on the process group created via `.process_group(0)`.
        unsafe {
            libc::kill(-(pid as libc::pid_t), libc::SIGKILL);
        }
    }
}

async fn run_mpidbg_subcommand(
    exe: &Path,
    args: &[String],
    cwd: Option<&str>,
    timeout_secs: u64,
    mut cancel_rx: watch::Receiver<bool>,
) -> Result<SubcommandOutcome> {
    if *cancel_rx.borrow() {
        return Ok(SubcommandOutcome::Cancelled);
    }
    let mut cmd = Command::new(exe);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        // a call that is abandoned (timeout, client gone) must not leave the child running
        .kill_on_drop(true)
        // its own process group, so a timeout or cancellation takes the launcher and ranks down with it
        .process_group(0);
    if let Some(dir) = cwd.filter(|s| !s.trim().is_empty()) {
        cmd.current_dir(dir);
    }
    // Failing to start and timing out are results of the tool call (`isError`), not JSON-RPC protocol errors.
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            return Ok(SubcommandOutcome::Completed {
                ok: false,
                stdout: String::new(),
                stderr: format!("failed to start {}: {e}", exe.display()),
            });
        }
    };
    let pid = child.id();
    let mut stdout_pipe = child.stdout.take();
    let mut stderr_pipe = child.stderr.take();
    let out_task = tokio::spawn(async move {
        let mut buf = Vec::new();
        if let Some(mut s) = stdout_pipe.take() {
            let _ = s.read_to_end(&mut buf).await;
        }
        buf
    });
    let err_task = tokio::spawn(async move {
        let mut buf = Vec::new();
        if let Some(mut s) = stderr_pipe.take() {
            let _ = s.read_to_end(&mut buf).await;
        }
        buf
    });

    let wait_cancel = async {
        loop {
            let cancelled = *cancel_rx.borrow_and_update();
            if cancelled {
                break;
            }
            if cancel_rx.changed().await.is_err() {
                std::future::pending::<()>().await;
            }
        }
    };

    tokio::select! {
        wait_res = child.wait() => {
            let status = wait_res.context("waiting for the mpidbg command")?;
            let out = out_task.await.unwrap_or_default();
            let err = err_task.await.unwrap_or_default();
            Ok(SubcommandOutcome::Completed {
                ok: status.success(),
                stdout: String::from_utf8_lossy(&out).into_owned(),
                stderr: String::from_utf8_lossy(&err).into_owned(),
            })
        }
        _ = tokio::time::sleep(Duration::from_secs(timeout_secs)) => {
            kill_process_group(pid);
            let _ = child.wait().await;
            out_task.abort();
            err_task.abort();
            Ok(SubcommandOutcome::Completed {
                ok: false,
                stdout: String::new(),
                stderr: format!(
                    "the mpidbg command timed out after {timeout_secs}s; it and its process group were killed"
                ),
            })
        }
        _ = wait_cancel => {
            kill_process_group(pid);
            let _ = child.wait().await;
            out_task.abort();
            err_task.abort();
            Ok(SubcommandOutcome::Cancelled)
        }
    }
}

/// Truncates `s` to at most [`MAX_RAW_BYTES`] on a character boundary, saying how much was dropped.
fn cap_text(s: &str) -> String {
    if s.len() <= MAX_RAW_BYTES {
        return s.to_string();
    }
    let mut end = MAX_RAW_BYTES;
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    format!(
        "{}\n... [{} more bytes not shown]",
        &s[..end],
        s.len() - end
    )
}

/// The session identifier of a call: the given one if it is well formed, else this server's own default.
fn session_id_of(args: &Value) -> std::result::Result<String, String> {
    match args.get("session_id") {
        None | Some(Value::Null) => Ok(default_session_id()),
        Some(Value::String(s)) => {
            let ok = !s.is_empty()
                && s.len() <= MAX_SESSION_ID
                && s.chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_');
            if ok {
                Ok(s.clone())
            } else {
                Err(format!(
                    "session_id must be 1-{MAX_SESSION_ID} characters of letters, digits, `-` or `_`"
                ))
            }
        }
        Some(_) => Err("session_id must be a string".into()),
    }
}

/// Unique to this server process, so two agents (or sub-agents) with their own `mpidbg mcp` never share a session.
fn default_session_id() -> String {
    format!("mcp-{}", std::process::id())
}

/// A non-empty array of strings for `key`.
fn string_array_of(args: &Value, key: &str) -> std::result::Result<Vec<String>, String> {
    let arr = args
        .get(key)
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty())
        .ok_or_else(|| format!("{key} must be a non-empty array of strings"))?;
    arr.iter()
        .enumerate()
        .map(|(i, v)| {
            v.as_str()
                .map(String::from)
                .ok_or_else(|| format!("{key}[{i}] must be a string, got {v}"))
        })
        .collect()
}

/// `launch_argv`: a non-empty array in which every element is a string.
fn launch_argv_of(args: &Value) -> std::result::Result<Vec<String>, String> {
    string_array_of(args, "launch_argv")
}

fn parse_agent_digest_tool_result(
    ok: bool,
    stdout: &str,
    stderr: &str,
    fallback_next: &str,
    error_next: &str,
) -> Value {
    match serde_json::from_str::<AgentDigestJson>(stdout.trim()) {
        Ok(digest) => {
            let deadlock_summary = summarize_deadlock_from_digest(&digest);
            let suggested_next_step = digest
                .suggestions
                .iter()
                .find(|s| !s.contains("mpidbg"))
                .cloned()
                .unwrap_or_else(|| fallback_next.to_string());
            let payload = json!({
                "schema_version": digest.schema_version,
                "outcome": digest.outcome,
                "outcome_detail": digest.outcome_detail,
                "world_size": digest.world_size,
                "nodes": digest.nodes,
                "duration_s": digest.duration_s,
                "affected_ranks": digest.affected_ranks,
                "signal": digest.signal,
                "primary_location": digest.primary_location,
                "sites": digest.sites,
                "divergent_vars": digest.divergent_vars,
                "divergent_globals": digest.divergent_globals,
                "deadlock_summary": deadlock_summary,
                "mpi_state": digest.mpi_state,
                "optimized_out_fraction": digest.optimized_out_fraction,
                "stack_tree": digest.stack_tree,
                "stderr_excerpt": digest.stderr_excerpt,
                "suggested_next_step": suggested_next_step,
                "suggestions": digest.suggestions,
            });
            wrap_tool_result(payload, false)
        }
        Err(e) => wrap_tool_result(
            json!({
                "outcome": "error",
                "error": format!("failed to parse --agent --json output: {e}"),
                "exit_ok": ok,
                "stdout": cap_text(stdout),
                "stderr": cap_text(stderr),
                "suggested_next_step": error_next,
            }),
            true,
        ),
    }
}

/// An optional boolean argument: absent means `default`, a value of another type is an error.
fn opt_bool(args: &Value, key: &str, default: bool) -> std::result::Result<bool, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Bool(b)) => Ok(*b),
        Some(v) => Err(format!("{key} must be a boolean, got {v}")),
    }
}

/// An optional integer argument with the minimum its schema declares.
fn opt_u64(args: &Value, key: &str, default: u64, min: u64) -> std::result::Result<u64, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => match v.as_u64() {
            Some(n) if n >= min => Ok(n),
            _ => Err(format!("{key} must be an integer >= {min}, got {v}")),
        },
    }
}

/// The `scope` of `why_diverged`: a rank list in brackets (`[0-3]`), or a named process set (`$faulting`,
/// `@$faulting`), and nothing else.
fn scope_of(args: &Value) -> std::result::Result<Option<String>, String> {
    let s = match args.get("scope") {
        None | Some(Value::Null) => return Ok(None),
        Some(Value::String(s)) => s.trim(),
        Some(v) => return Err(format!("scope must be a string, got {v}")),
    };
    if s.is_empty() {
        return Ok(None);
    }
    let name_ok = |n: &str| {
        !n.is_empty()
            && n.chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '$')
    };
    let list_ok = |l: &str| {
        !l.is_empty()
            && l.chars().all(|c| {
                c.is_ascii_digit()
                    || matches!(c, ',' | '-' | ' ' | '$' | '_')
                    || c.is_ascii_alphabetic()
            })
    };
    let normalized = if let Some(n) = s.strip_prefix('@') {
        name_ok(n).then(|| format!("@{n}"))
    } else if let Some(inner) = s.strip_prefix('[').and_then(|r| r.strip_suffix(']')) {
        list_ok(inner).then(|| format!("[{inner}]"))
    } else if s.starts_with('$') {
        name_ok(s).then(|| format!("[{s}]"))
    } else {
        None
    };
    normalized.map(Some).ok_or_else(|| {
        "scope must be a rank list in brackets such as \"[0-3]\", or a named set such as \"$faulting\"".into()
    })
}

fn remember_session(id: &str) {
    if let Ok(mut v) = STARTED_SESSIONS.lock() {
        if !v.iter().any(|s| s == id) {
            v.push(id.to_string());
        }
    }
}

fn forget_session(id: &str) {
    if let Ok(mut v) = STARTED_SESSIONS.lock() {
        v.retain(|s| s != id);
    }
}

fn summarize_deadlock_from_digest(d: &AgentDigestJson) -> Option<String> {
    if let Some(c) = d.mpi_state.deadlock_cycles.first() {
        return Some(c.clone());
    }
    if let Some(ic) = d.mpi_state.incomplete_collectives.first() {
        return Some(ic.clone());
    }
    if let Some(cm) = d.mpi_state.collective_mismatches.first() {
        return Some(cm.clone());
    }
    if let Some(wr) = d.mpi_state.wrong_round_matches.first() {
        return Some(wr.clone());
    }
    None
}

fn summarize_deadlock_text(raw: &str) -> Option<String> {
    let mut parts = Vec::new();
    for line in raw.lines() {
        let t = line.trim();
        if t.starts_with("DEADLOCK:")
            || t.starts_with("cycle #")
            || t.starts_with("INCOMPLETE COLLECTIVE:")
            || t.starts_with("COLLECTIVE CALL-SITE MISMATCH")
            || t.starts_with("COLLECTIVE PARAMETER MISMATCH")
            || t.contains("WRONG-ROUND")
        {
            parts.push(t.to_string());
        }
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join(" | "))
    }
}

fn build_why_diverged_payload(id: &str, ok: bool, stdout: &str, stderr: &str) -> (Value, bool) {
    let parsed = ok
        .then(|| serde_json::from_str::<WhyDivergedReport>(stdout.trim()).ok())
        .flatten();
    if let Some(rep) = parsed {
        let next = if rep.primary_location.is_some() {
            "Read the source file around `primary_location` and trace why `divergent_vars` / `divergent_globals` differ across ranks before inspecting raw MPI queues."
        } else {
            "No call-stack divergence was reported (the ranks may be at the same call site): inspect `divergent_vars` or call `deadlock` to check wait-for cycles and collective mismatches."
        };
        let payload = json!({
            "ok": true,
            "session_id": id,
            "outcome": "diverged_analysis",
            "primary_location": rep.primary_location,
            "sites": rep.sites,
            "divergence_points": rep.divergence_points,
            "divergent_vars": rep.divergent_vars,
            "divergent_globals": rep.divergent_globals,
            "optimized_out_fraction": rep.optimized_out_fraction,
            "deadlock_summary": Value::Null,
            "raw_output": cap_text(rep.text.trim()),
            "stderr": cap_text(stderr.trim()),
            "suggested_next_step": next,
        });
        (payload, false)
    } else {
        let err_note = if ok {
            "Failed to parse structured JSON from `why-diverged --json`; inspect `raw_output` and `stderr`."
        } else {
            "The command failed: read `stderr`, and check with `session_status` that the session is running and the ranks are stopped."
        };
        let payload = json!({
            "ok": false,
            "session_id": id,
            "outcome": "error",
            "primary_location": Value::Null,
            "sites": [],
            "divergence_points": [],
            "divergent_vars": [],
            "divergent_globals": [],
            "optimized_out_fraction": Value::Null,
            "deadlock_summary": Value::Null,
            "raw_output": cap_text(stdout.trim()),
            "stderr": cap_text(stderr.trim()),
            "suggested_next_step": err_note,
        });
        (payload, true)
    }
}

fn wrap_tool_result(structured: Value, is_error: bool) -> Value {
    let text = structured.to_string();
    json!({
        "content": [{ "type": "text", "text": text }],
        "structuredContent": structured,
        "isError": is_error,
    })
}

/// A tool result for a call whose arguments were rejected.
fn bad_args(msg: impl Into<String>) -> Result<Option<Value>> {
    Ok(Some(wrap_tool_result(json!({ "error": msg.into() }), true)))
}

async fn handle_tool_call(
    exe: &Path,
    params: &Value,
    cancel_rx: watch::Receiver<bool>,
) -> Result<Option<Value>> {
    let name = params
        .get("name")
        .and_then(Value::as_str)
        .context("tools/call missing string `name`")?;
    let args = params
        .get("arguments")
        .cloned()
        .unwrap_or_else(|| json!({}));

    match name {
        "triage_run" => {
            let launch_argv = match launch_argv_of(&args) {
                Ok(v) => v,
                Err(e) => return bad_args(e),
            };
            let (msgq, heap, hang_timeout, max_time) = match (
                opt_bool(&args, "msgq", true),
                opt_bool(&args, "heap", false),
                opt_u64(&args, "hang_timeout", 10, 1),
                opt_u64(&args, "max_time", 120, 5),
            ) {
                (Ok(a), Ok(b), Ok(c), Ok(d)) => (a, b, c, d),
                (Err(e), ..) | (_, Err(e), ..) | (_, _, Err(e), _) | (_, _, _, Err(e)) => {
                    return bad_args(e)
                }
            };
            let cwd = args.get("cwd").and_then(Value::as_str);

            let out_dir = match mpidbg_protocol::secure_runtime_dir() {
                Ok(d) => d,
                Err(e) => {
                    return bad_args(format!(
                        "no private runtime directory for the report files: {e}"
                    ))
                }
            };
            let stamp = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let out_base = out_dir.join(format!("mcp-triage-{}-{stamp}", std::process::id()));

            let mut cli_args = vec![
                "--agent".into(),
                "--json".into(),
                "--hang-timeout".into(),
                hang_timeout.to_string(),
                "--max-time".into(),
                max_time.to_string(),
                "-o".into(),
                out_base.to_string_lossy().into_owned(),
                "run".into(),
            ];
            if msgq {
                cli_args.push("--msgq".into());
            }
            if heap {
                cli_args.push("--heap".into());
            }
            cli_args.push("--".into());
            cli_args.extend(launch_argv);

            let outcome =
                run_mpidbg_subcommand(exe, &cli_args, cwd, max_time.saturating_add(30), cancel_rx)
                    .await?;
            for ext in ["md", "html", "json", "digest.json"] {
                let _ = std::fs::remove_file(format!("{}.{ext}", out_base.display()));
            }
            let (ok, stdout, stderr) = match outcome {
                SubcommandOutcome::Cancelled => return Ok(None),
                SubcommandOutcome::Completed { ok, stdout, stderr } => (ok, stdout, stderr),
            };

            Ok(Some(parse_agent_digest_tool_result(
                ok,
                &stdout,
                &stderr,
                "Review primary_location and divergent_vars above, then call `session_start` to inspect the job interactively.",
                "Check launch_argv and stderr; ensure the binary exists and mpirun/srun is in PATH.",
            )))
        }
        "triage_core" => {
            let core_exe = match args.get("exe").and_then(Value::as_str) {
                Some(s) if !s.trim().is_empty() && !s.starts_with('-') => s.to_string(),
                _ => return bad_args("exe must be a non-empty executable path"),
            };
            let cores = match string_array_of(&args, "cores") {
                Ok(v)
                    if v.iter()
                        .all(|c| !c.trim().is_empty() && !c.starts_with('-')) =>
                {
                    v
                }
                Ok(_) => return bad_args("cores entries must be non-empty paths"),
                Err(e) => return bad_args(e),
            };
            let max_time = match opt_u64(&args, "max_time", 60, 5) {
                Ok(n) => n,
                Err(e) => return bad_args(e),
            };
            let cwd = args.get("cwd").and_then(Value::as_str);

            let out_dir = match mpidbg_protocol::secure_runtime_dir() {
                Ok(d) => d,
                Err(e) => {
                    return bad_args(format!(
                        "no private runtime directory for the report files: {e}"
                    ))
                }
            };
            let stamp = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let out_base = out_dir.join(format!("mcp-core-{}-{stamp}", std::process::id()));

            let mut cli_args = vec![
                "--offline".into(),
                "--agent".into(),
                "--json".into(),
                "--max-time".into(),
                max_time.to_string(),
                "-o".into(),
                out_base.to_string_lossy().into_owned(),
                "core".into(),
                core_exe,
            ];
            cli_args.extend(cores);

            let outcome =
                run_mpidbg_subcommand(exe, &cli_args, cwd, max_time.saturating_add(30), cancel_rx)
                    .await?;
            for ext in ["md", "html", "json", "digest.json"] {
                let _ = std::fs::remove_file(format!("{}.{ext}", out_base.display()));
            }
            let (ok, stdout, stderr) = match outcome {
                SubcommandOutcome::Cancelled => return Ok(None),
                SubcommandOutcome::Completed { ok, stdout, stderr } => (ok, stdout, stderr),
            };

            Ok(Some(parse_agent_digest_tool_result(
                ok,
                &stdout,
                &stderr,
                "Review primary_location, signal, and stack_tree above, or call `session_start` with `core: true` to inspect locals, disassembly, and registers.",
                "Check exe, cores, and stderr; ensure valid ELF core files match the executable.",
            )))
        }
        "session_start" => {
            let id = match session_id_of(&args) {
                Ok(i) => i,
                Err(e) => return bad_args(e),
            };
            let id = id.as_str();
            let launch_argv = match launch_argv_of(&args) {
                Ok(v) => v,
                Err(e) => return bad_args(e),
            };
            let (core, msgq, heap, hang_timeout) = match (
                opt_bool(&args, "core", false),
                opt_bool(&args, "msgq", true),
                opt_bool(&args, "heap", false),
                opt_u64(&args, "hang_timeout", 10, 1),
            ) {
                (Ok(co), Ok(a), Ok(b), Ok(c)) => (co, a, b, c),
                (Err(e), ..) | (_, Err(e), ..) | (_, _, Err(e), _) | (_, _, _, Err(e)) => {
                    return bad_args(e)
                }
            };
            let cwd = args.get("cwd").and_then(Value::as_str);

            let mut cli_args = vec![
                "session".into(),
                "start".into(),
                "--id".into(),
                id.into(),
                "--hang-timeout".into(),
                hang_timeout.to_string(),
            ];
            if core {
                if launch_argv.len() < 2 {
                    return bad_args(
                        "when core is true, launch_argv must be [exe, core_or_dir, ...]",
                    );
                }
                cli_args.push("--core".into());
            } else {
                if msgq {
                    cli_args.push("--msgq".into());
                }
                if heap {
                    cli_args.push("--heap".into());
                }
            }
            cli_args.push("--".into());
            cli_args.extend(launch_argv);

            let (ok, stdout, stderr) =
                match run_mpidbg_subcommand(exe, &cli_args, cwd, 120, cancel_rx).await? {
                    SubcommandOutcome::Cancelled => return Ok(None),
                    SubcommandOutcome::Completed { ok, stdout, stderr } => (ok, stdout, stderr),
                };
            if ok {
                remember_session(id);
            }
            Ok(Some(wrap_tool_result(
                json!({
                    "ok": ok,
                    "session_id": id,
                    "output": cap_text(stdout.trim()),
                    "stderr": cap_text(stderr.trim()),
                    "suggested_next_step": if ok {
                        "Set a breakpoint or call `session_exec` with command `continue`, then call `why_diverged`."
                    } else {
                        "Inspect stderr; verify the launcher command and that no stale session with this id is stuck."
                    }
                }),
                !ok,
            )))
        }
        "session_exec" => {
            let id = match session_id_of(&args) {
                Ok(i) => i,
                Err(e) => return bad_args(e),
            };
            let id = id.as_str();
            let command = args
                .get("command")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            if command.is_empty() {
                return Ok(Some(wrap_tool_result(
                    json!({ "error": "command must be non-empty" }),
                    true,
                )));
            }
            if command.starts_with('-') {
                return bad_args("command must not start with `-`");
            }
            let timeout = match args.get("timeout") {
                None | Some(Value::Null) => None,
                Some(v) => match v.as_u64().filter(|n| *n >= 1) {
                    Some(n) => Some(n),
                    None => return bad_args(format!("timeout must be an integer >= 1, got {v}")),
                },
            };
            let mut cli_args = vec!["session".into(), "exec".into(), "--id".into(), id.into()];
            if let Some(t) = timeout {
                cli_args.push("--timeout".into());
                cli_args.push(t.to_string());
            }
            cli_args.push(command.into());
            let wall = timeout.map(|t| t.saturating_add(30)).unwrap_or(120);
            let (ok, stdout, stderr) =
                match run_mpidbg_subcommand(exe, &cli_args, None, wall, cancel_rx).await? {
                    SubcommandOutcome::Cancelled => return Ok(None),
                    SubcommandOutcome::Completed { ok, stdout, stderr } => (ok, stdout, stderr),
                };
            let next = if stdout.contains("No stop or exit within the hang timeout") {
                "The job hung and is now stopped: call `why_diverged` first to inspect the branch and variable divergence, then `deadlock` if needed."
            } else if stdout
                .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                .any(|w| matches!(w, "FAULT" | "SIGSEGV" | "SIGABRT"))
            {
                "A rank faulted: call `why_diverged` or `session_exec` with `[$faulting] provenance`."
            } else {
                "Call `why_diverged` to compare stopped ranks, or `session_stop` when finished."
            };
            Ok(Some(wrap_tool_result(
                json!({
                    "ok": ok,
                    "session_id": id,
                    "command": command,
                    "output": cap_text(stdout.trim()),
                    "stderr": cap_text(stderr.trim()),
                    "suggested_next_step": next,
                }),
                !ok,
            )))
        }
        "session_status" => {
            let id = match session_id_of(&args) {
                Ok(i) => i,
                Err(e) => return bad_args(e),
            };
            let id = id.as_str();
            let cli_args = vec!["session".into(), "status".into(), "--id".into(), id.into()];
            let (ok, stdout, stderr) =
                match run_mpidbg_subcommand(exe, &cli_args, None, 30, cancel_rx).await? {
                    SubcommandOutcome::Cancelled => return Ok(None),
                    SubcommandOutcome::Completed { ok, stdout, stderr } => (ok, stdout, stderr),
                };
            Ok(Some(wrap_tool_result(
                json!({
                    "ok": ok,
                    "session_id": id,
                    "output": cap_text(stdout.trim()),
                    "stderr": cap_text(stderr.trim()),
                }),
                !ok,
            )))
        }
        "session_stop" => {
            let id = match session_id_of(&args) {
                Ok(i) => i,
                Err(e) => return bad_args(e),
            };
            let id = id.as_str();
            let cli_args = vec!["session".into(), "stop".into(), "--id".into(), id.into()];
            let (ok, stdout, stderr) =
                match run_mpidbg_subcommand(exe, &cli_args, None, 30, cancel_rx).await? {
                    SubcommandOutcome::Cancelled => return Ok(None),
                    SubcommandOutcome::Completed { ok, stdout, stderr } => (ok, stdout, stderr),
                };
            if ok {
                forget_session(id);
            }
            Ok(Some(wrap_tool_result(
                json!({
                    "ok": ok,
                    "session_id": id,
                    "output": cap_text(stdout.trim()),
                    "stderr": cap_text(stderr.trim()),
                }),
                !ok,
            )))
        }
        "why_diverged" => {
            let id = match session_id_of(&args) {
                Ok(i) => i,
                Err(e) => return bad_args(e),
            };
            let id = id.as_str();
            let cmd_str = match scope_of(&args) {
                Ok(Some(s)) => format!("{s} why-diverged --json"),
                Ok(None) => "why-diverged --json".to_string(),
                Err(e) => return bad_args(e),
            };
            let cli_args = vec![
                "session".into(),
                "exec".into(),
                "--id".into(),
                id.into(),
                cmd_str,
            ];
            let (ok, stdout, stderr) =
                match run_mpidbg_subcommand(exe, &cli_args, None, 60, cancel_rx).await? {
                    SubcommandOutcome::Cancelled => return Ok(None),
                    SubcommandOutcome::Completed { ok, stdout, stderr } => (ok, stdout, stderr),
                };
            let (payload, is_err) = build_why_diverged_payload(id, ok, &stdout, &stderr);
            Ok(Some(wrap_tool_result(payload, is_err)))
        }
        "deadlock" => {
            let id = match session_id_of(&args) {
                Ok(i) => i,
                Err(e) => return bad_args(e),
            };
            let id = id.as_str();
            let cli_args = vec![
                "session".into(),
                "exec".into(),
                "--id".into(),
                id.into(),
                "deadlock".into(),
            ];
            let (ok, stdout, stderr) =
                match run_mpidbg_subcommand(exe, &cli_args, None, 60, cancel_rx).await? {
                    SubcommandOutcome::Cancelled => return Ok(None),
                    SubcommandOutcome::Completed { ok, stdout, stderr } => (ok, stdout, stderr),
                };
            let summary = summarize_deadlock_text(&stdout);
            let next = if !ok {
                "The command failed: read `stderr`, and check with `session_status` that the session is running."
            } else if summary.is_some() {
                "Call `why_diverged` (if not already run) to see the user-code branch condition and divergent variables that caused this deadlock, rather than drilling into low-level MPI queue internals."
            } else {
                "No wait-for cycle was found in the tracked queues (a session started with msgq=false has no queue data to analyse); call `why_diverged` to see where ranks are stopped."
            };
            Ok(Some(wrap_tool_result(
                json!({
                    "ok": ok,
                    "session_id": id,
                    "outcome": if !ok { "error" } else if summary.is_some() { "deadlock" } else { "no_deadlock_detected" },
                    "primary_location": Value::Null,
                    "divergent_vars": [],
                    "divergent_globals": [],
                    "deadlock_summary": summary,
                    "raw_output": cap_text(stdout.trim()),
                    "stderr": cap_text(stderr.trim()),
                    "suggested_next_step": next,
                }),
                !ok,
            )))
        }
        other => anyhow::bail!("unknown tool `{other}`"),
    }
}

fn request_id_key(id: &Value) -> String {
    serde_json::to_string(id).unwrap_or_default()
}

fn send_response(out_tx: &mpsc::UnboundedSender<String>, resp: &JsonRpcResponse) {
    if let Ok(line) = serde_json::to_string(resp) {
        let _ = out_tx.send(line);
    }
}

/// Processes a single JSON-RPC 2.0 request line, spawning `tools/call` concurrently so slow calls
/// never block control requests or `notifications/cancelled`.
async fn dispatch_message(
    exe: &Path,
    req: JsonRpcRequest,
    out_tx: &mpsc::UnboundedSender<String>,
    in_flight: &InFlightMap,
    tasks: &mut Vec<tokio::task::JoinHandle<()>>,
) {
    if req.method == "notifications/cancelled" {
        if let Some(req_id) = req.params.get("requestId") {
            let key = request_id_key(req_id);
            if let Some(tx) = in_flight.lock().await.remove(&key) {
                let _ = tx.send(true);
            }
        }
        return;
    }

    let Some(id) = req.id else {
        return;
    };

    match req.method.as_str() {
        "initialize" => send_response(
            out_tx,
            &JsonRpcResponse {
                jsonrpc: "2.0",
                id,
                result: Some(json!({
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {
                        "tools": { "listChanged": false }
                    },
                    "serverInfo": {
                        "name": "mpidbg",
                        "version": env!("CARGO_PKG_VERSION"),
                    }
                })),
                error: None,
            },
        ),
        "ping" => send_response(
            out_tx,
            &JsonRpcResponse {
                jsonrpc: "2.0",
                id,
                result: Some(json!({})),
                error: None,
            },
        ),
        "tools/list" => send_response(
            out_tx,
            &JsonRpcResponse {
                jsonrpc: "2.0",
                id,
                result: Some(tool_definitions()),
                error: None,
            },
        ),
        "tools/call" => {
            let key = request_id_key(&id);
            let (cancel_tx, cancel_rx) = watch::channel(false);
            in_flight.lock().await.insert(key.clone(), cancel_tx);

            let exe = exe.to_path_buf();
            let params = req.params;
            let out_tx = out_tx.clone();
            let in_flight = Arc::clone(in_flight);
            tasks.retain(|h| !h.is_finished());
            let handle = tokio::spawn(async move {
                let res = handle_tool_call(&exe, &params, cancel_rx).await;
                let removed = in_flight.lock().await.remove(&key);
                if removed.is_none() {
                    // Request was cancelled while finishing; per MCP spec, emit no response.
                    return;
                }
                match res {
                    Ok(Some(result)) => send_response(
                        &out_tx,
                        &JsonRpcResponse {
                            jsonrpc: "2.0",
                            id,
                            result: Some(result),
                            error: None,
                        },
                    ),
                    Ok(None) => {}
                    Err(e) => send_response(
                        &out_tx,
                        &JsonRpcResponse {
                            jsonrpc: "2.0",
                            id,
                            result: None,
                            error: Some(JsonRpcError {
                                code: -32602,
                                message: format!("{e:#}"),
                            }),
                        },
                    ),
                }
            });
            tasks.push(handle);
        }
        other => send_response(
            out_tx,
            &JsonRpcResponse {
                jsonrpc: "2.0",
                id,
                result: None,
                error: Some(JsonRpcError {
                    code: -32601,
                    message: format!("Method not found: {other}"),
                }),
            },
        ),
    }
}

/// Runs the newline-delimited JSON-RPC 2.0 MCP server on stdin/stdout until EOF.
pub async fn run_mcp_stdio() -> Result<()> {
    let exe = std::env::current_exe().context("locating current mpidbg executable")?;
    let (line_tx, mut line_rx) = mpsc::unbounded_channel::<String>();
    std::thread::spawn(move || {
        let stdin = std::io::stdin();
        let mut reader = stdin.lock();
        let mut buf = Vec::new();
        loop {
            buf.clear();
            // `lines()` would end the server silently at the first line that is not UTF-8
            match reader.read_until(b'\n', &mut buf) {
                Ok(0) | Err(_) => break,
                Ok(_) => {
                    let line = String::from_utf8_lossy(&buf).into_owned();
                    if line_tx.send(line).is_err() {
                        break;
                    }
                }
            }
        }
    });

    let (out_tx, mut out_rx) = mpsc::unbounded_channel::<String>();
    let writer_handle = std::thread::spawn(move || {
        let mut stdout = std::io::stdout();
        while let Some(line) = out_rx.blocking_recv() {
            if writeln!(stdout, "{line}").is_err() || stdout.flush().is_err() {
                break;
            }
        }
    });

    let in_flight: InFlightMap = Arc::new(AsyncMutex::new(HashMap::new()));
    let mut tasks = Vec::new();

    while let Some(line) = line_rx.recv().await {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        match serde_json::from_str::<Value>(trimmed) {
            Err(e) => send_response(
                &out_tx,
                &JsonRpcResponse {
                    jsonrpc: "2.0",
                    id: Value::Null,
                    result: None,
                    error: Some(JsonRpcError {
                        code: -32700,
                        message: format!("Parse error: {e}"),
                    }),
                },
            ),
            // valid JSON that is not a request object (a batch array, no `method`): -32600, not a parse error
            Ok(v) => match serde_json::from_value::<JsonRpcRequest>(v.clone()) {
                Ok(req) => dispatch_message(&exe, req, &out_tx, &in_flight, &mut tasks).await,
                Err(e) => send_response(
                    &out_tx,
                    &JsonRpcResponse {
                        jsonrpc: "2.0",
                        id: v.get("id").cloned().unwrap_or(Value::Null),
                        result: None,
                        error: Some(JsonRpcError {
                            code: -32600,
                            message: format!("Invalid Request: {e}"),
                        }),
                    },
                ),
            },
        }
    }

    // The client has gone away (stdin closed): cancel in-flight calls and wait briefly for cleanup.
    for (_, tx) in in_flight.lock().await.drain() {
        let _ = tx.send(true);
    }
    let _ = tokio::time::timeout(Duration::from_secs(5), async {
        for h in tasks {
            let _ = h.await;
        }
    })
    .await;

    // Stop any sessions this server started.
    let leftover: Vec<String> = STARTED_SESSIONS
        .lock()
        .map(|v| v.clone())
        .unwrap_or_default();
    for id in leftover {
        let args = vec!["session".into(), "stop".into(), "--id".into(), id];
        let (_tx, rx) = watch::channel(false);
        let _ = run_mpidbg_subcommand(&exe, &args, None, 30, rx).await;
    }

    drop(out_tx);
    let _ = writer_handle.join();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mcp_tool_catalog_exposes_all_eight_typed_tools_with_output_schemas() {
        let catalog = tool_definitions();
        let tools = catalog["tools"].as_array().expect("tools array");
        let names: Vec<&str> = tools.iter().filter_map(|t| t["name"].as_str()).collect();
        assert_eq!(
            names,
            vec![
                "triage_run",
                "triage_core",
                "session_start",
                "session_exec",
                "session_status",
                "session_stop",
                "why_diverged",
                "deadlock",
            ]
        );
        for t in tools {
            assert!(t["description"].as_str().is_some_and(|s| !s.is_empty()));
            assert_eq!(t["inputSchema"]["type"], "object");
            assert_eq!(t["outputSchema"]["type"], "object");
            assert!(t["outputSchema"]["properties"].is_object());
            assert!(t["outputSchema"]["required"].is_array());
        }
    }

    #[test]
    fn scope_accepts_rank_lists_and_named_sets_and_nothing_else() {
        let scope = |v: Value| scope_of(&json!({ "scope": v }));
        assert_eq!(scope(json!("[0-3]")), Ok(Some("[0-3]".into())));
        assert_eq!(scope(json!("$faulting")), Ok(Some("[$faulting]".into())));
        assert_eq!(scope(json!("@$faulting")), Ok(Some("@$faulting".into())));
        assert_eq!(scope(json!("[$faulting]")), Ok(Some("[$faulting]".into())));
        assert_eq!(scope(json!("")), Ok(None));
        assert_eq!(scope_of(&json!({})), Ok(None));
        for bad in [
            "[0]; kill",
            "[0]\nkill",
            "0-3",
            "[0] why-diverged; quit",
            "@a;b",
            "[a'b]",
            "x",
        ] {
            assert!(scope(json!(bad)).is_err(), "{bad:?} must be rejected");
        }
        assert!(scope(json!(3)).is_err());
    }

    #[test]
    fn arguments_are_validated_not_silently_defaulted() {
        assert_eq!(
            launch_argv_of(&json!({ "launch_argv": ["mpirun", "-np", "4", "./app"] })),
            Ok(vec![
                "mpirun".into(),
                "-np".into(),
                "4".into(),
                "./app".into()
            ])
        );
        assert!(launch_argv_of(&json!({ "launch_argv": ["mpirun", "-np", 4, "./app"] })).is_err());
        assert!(launch_argv_of(&json!({ "launch_argv": [] })).is_err());
        assert!(launch_argv_of(&json!({})).is_err());

        assert_eq!(opt_u64(&json!({}), "hang_timeout", 10, 1), Ok(10));
        assert_eq!(
            opt_u64(&json!({ "hang_timeout": 5 }), "hang_timeout", 10, 1),
            Ok(5)
        );
        assert!(opt_u64(&json!({ "hang_timeout": 0 }), "hang_timeout", 10, 1).is_err());
        assert!(opt_u64(&json!({ "hang_timeout": "5" }), "hang_timeout", 10, 1).is_err());
        assert_eq!(opt_bool(&json!({}), "msgq", true), Ok(true));
        assert!(opt_bool(&json!({ "msgq": "yes" }), "msgq", true).is_err());

        assert_eq!(
            session_id_of(&json!({ "session_id": "a-b_1" })),
            Ok("a-b_1".into())
        );
        assert_eq!(session_id_of(&json!({})), Ok(default_session_id()));
        assert!(default_session_id().starts_with("mcp-"));
        assert!(session_id_of(&json!({ "session_id": "a.b" })).is_err());
        assert!(session_id_of(&json!({ "session_id": "../x" })).is_err());
        assert!(session_id_of(&json!({ "session_id": "a".repeat(MAX_SESSION_ID + 1) })).is_err());
    }

    #[test]
    fn raw_output_is_capped_on_a_character_boundary() {
        assert_eq!(cap_text("short"), "short");
        let long = "é".repeat(MAX_RAW_BYTES);
        let capped = cap_text(&long);
        assert!(capped.len() < long.len());
        assert!(capped.contains("more bytes not shown"));
    }

    #[test]
    fn builds_why_diverged_payload_from_structured_json_report() {
        let rep = WhyDivergedReport {
            primary_location: Some("solve (solver.c) — 4 ranks [0-3]".into()),
            sites: vec!["[0-2] (3 rank(s)) at line 42: `MPI_Allreduce`".into()],
            divergence_points: Vec::new(),
            divergent_vars: vec![mpidbg_coord::command_engine::WhyDivergedVarEntry {
                scope: "solve".into(),
                name: "active".into(),
                values: vec![mpidbg_coord::command_engine::WhyDivergedVarBucket {
                    ranks: "[0-2]".into(),
                    value: "1".into(),
                }],
            }],
            divergent_globals: vec![mpidbg_coord::command_engine::WhyDivergedVarEntry {
                scope: "global".into(),
                name: "g_step".into(),
                values: vec![mpidbg_coord::command_engine::WhyDivergedVarBucket {
                    ranks: "[3]".into(),
                    value: "4".into(),
                }],
            }],
            optimized_out_fraction: Some("1/4".into()),
            text: "=== Call-Stack Divergence in `solve` ===".into(),
        };
        let raw_json = serde_json::to_string(&rep).unwrap();
        let (payload, is_err) = build_why_diverged_payload("s1", true, &raw_json, "");
        assert!(!is_err);
        assert_eq!(
            payload["primary_location"].as_str(),
            Some("solve (solver.c) — 4 ranks [0-3]")
        );
        assert_eq!(payload["divergent_vars"][0]["name"], "active");
        assert_eq!(payload["divergent_globals"][0]["name"], "g_step");
        assert_eq!(payload["optimized_out_fraction"], "1/4");

        let dl = "INCOMPLETE COLLECTIVE: MPI_Barrier on MPI_COMM_WORLD (seq #1)\nDEADLOCK: 4 ranks can never proceed: [0-3]\n";
        let sum = summarize_deadlock_text(dl).unwrap();
        assert!(sum.contains("INCOMPLETE COLLECTIVE") && sum.contains("DEADLOCK:"));
    }

    #[tokio::test]
    async fn cancellation_kills_child_process_group_promptly() {
        let exe = std::path::PathBuf::from("/bin/sh");
        let args = vec!["-c".into(), "sleep 30".into()];
        let (cancel_tx, cancel_rx) = watch::channel(false);
        let started = std::time::Instant::now();
        let handle =
            tokio::spawn(
                async move { run_mpidbg_subcommand(&exe, &args, None, 60, cancel_rx).await },
            );
        tokio::time::sleep(Duration::from_millis(100)).await;
        cancel_tx.send(true).unwrap();
        let outcome = handle.await.unwrap().unwrap();
        assert!(matches!(outcome, SubcommandOutcome::Cancelled));
        assert!(started.elapsed() < Duration::from_secs(5));
    }
}
