//! Model Context Protocol (MCP) stdio server (`mpidbg mcp`, `WI-091`).
//!
//! Exposes `mpidbg --agent --json` and persistent `mpidbg session` workflows as typed JSON-RPC 2.0
//! tools over newline-delimited stdio, returning structured JSON (`outcome`, `primary_location`,
//! `divergent_vars`, `divergent_globals`, `deadlock_summary`, `suggested_next_step`) designed to
//! steer coding agents toward the highest-signal divergence first.

use anyhow::{Context, Result};
use mpidbg_coord::offline::AgentDigestJson;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::Mutex;
use std::time::Duration;
use tokio::process::Command;

const MCP_PROTOCOL_VERSION: &str = "2024-11-05";

/// Longest stretch of raw debugger or child output a tool result passes back verbatim. The point of the tools is a
/// small structured answer for a model's context window; the raw text is only a fallback.
const MAX_RAW_BYTES: usize = 32 * 1024;

/// Longest session identifier (it becomes part of a Unix socket path, which is limited to about 100 bytes).
const MAX_SESSION_ID: usize = 40;

/// Sessions this server started and has not stopped: they are stopped when the client goes away, so a closed agent
/// window does not leave MPI ranks or an `srun` allocation behind for the session server's idle timeout.
static STARTED_SESSIONS: Mutex<Vec<String>> = Mutex::new(Vec::new());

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

/// Returns the static MCP `tools/list` catalog with strict JSON schemas.
pub fn tool_definitions() -> Value {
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
                }
            },
            {
                "name": "session_start",
                "description": "Start a persistent background `mpidbg session` holding the MPI job stopped after MPI_Init so follow-up commands (`why_diverged`, `deadlock`, `session_exec`) run without relaunching mpirun/srun.",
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
                            "description": "Full MPI launcher command as argv array."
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
                }
            },
            {
                "name": "why_diverged",
                "description": "High-signal parallel divergence analysis (`why-diverged`) on a stopped `mpidbg session`: returns structured primary_location, divergent_vars, divergent_globals, and suggested_next_step. Prefer calling this BEFORE inspecting raw message queues.",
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
                }
            }
        ]
    })
}

async fn run_mpidbg_subcommand(
    exe: &PathBuf,
    args: &[String],
    cwd: Option<&str>,
    timeout_secs: u64,
) -> Result<(bool, String, String)> {
    let mut cmd = Command::new(exe);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        // a call that is abandoned (timeout, client gone) must not leave the child running
        .kill_on_drop(true)
        // its own process group, so a timeout can take the launcher and the ranks down with it
        .process_group(0);
    if let Some(dir) = cwd.filter(|s| !s.trim().is_empty()) {
        cmd.current_dir(dir);
    }
    // Failing to start and timing out are results of the tool call (`isError`), not JSON-RPC protocol errors.
    let child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            return Ok((
                false,
                String::new(),
                format!("failed to start {}: {e}", exe.display()),
            ))
        }
    };
    let pid = child.id();
    match tokio::time::timeout(Duration::from_secs(timeout_secs), child.wait_with_output()).await {
        Ok(out) => {
            let out = out.context("waiting for the mpidbg command")?;
            Ok((
                out.status.success(),
                String::from_utf8_lossy(&out.stdout).into_owned(),
                String::from_utf8_lossy(&out.stderr).into_owned(),
            ))
        }
        Err(_) => {
            if let Some(pid) = pid {
                // SAFETY: plain kill(2) on the process group created above.
                unsafe {
                    libc::kill(-(pid as libc::pid_t), libc::SIGKILL);
                }
            }
            Ok((
                false,
                String::new(),
                format!(
                    "the mpidbg command timed out after {timeout_secs}s; it and its process group were killed"
                ),
            ))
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

/// `launch_argv`: a non-empty array in which every element is a string. A model that sends a number among the
/// strings gets an error instead of a launcher command with the argument silently missing.
fn launch_argv_of(args: &Value) -> std::result::Result<Vec<String>, String> {
    let arr = args
        .get("launch_argv")
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty())
        .ok_or("launch_argv must be a non-empty array of strings")?;
    arr.iter()
        .enumerate()
        .map(|(i, v)| {
            v.as_str()
                .map(String::from)
                .ok_or_else(|| format!("launch_argv[{i}] must be a string, got {v}"))
        })
        .collect()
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
/// `@$faulting`), and nothing else. The value is placed in front of `why-diverged` in a command line that the
/// session server splits at `;` and newlines, so anything more would let a "read-only" tool run any command.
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

fn parse_why_diverged_text(raw: &str) -> (Option<String>, Value, Value) {
    let mut primary_location: Option<String> = None;
    let mut divergent_vars: Vec<Value> = Vec::new();
    let mut divergent_globals: Vec<Value> = Vec::new();
    let mut in_locals = false;
    let mut in_globals = false;
    let mut current_scope = String::new();

    for line in raw.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("=== Call-Stack Divergence in `") {
            if primary_location.is_none() {
                primary_location = Some(rest.trim_end_matches(" ===").replace('`', ""));
            }
            in_locals = false;
            in_globals = false;
        } else if t.starts_with("Divergent Variables in `") {
            current_scope = t
                .strip_prefix("Divergent Variables in `")
                .and_then(|s| s.split_once('`'))
                .map(|(f, _)| f.to_string())
                .unwrap_or_else(|| "frame".into());
            in_locals = true;
            in_globals = false;
        } else if t.starts_with("Divergent Variables in Innermost") {
            current_scope = "innermost_user".into();
            in_locals = true;
            in_globals = false;
        } else if t.starts_with("Divergent Globals") {
            in_locals = false;
            in_globals = true;
        } else if t.starts_with("Uniform Variables") || t.starts_with("---") || t.starts_with("===")
        {
            in_locals = false;
            in_globals = false;
        } else if in_locals {
            if let Some((ranks, rest)) = t.split_once("]: ") {
                if ranks.starts_with('[') {
                    if let Some((name, val)) = rest.split_once(" = ") {
                        divergent_vars.push(json!({
                            "scope": current_scope,
                            "name": name.trim(),
                            "ranks": format!("{ranks}]"),
                            "value": val.trim(),
                        }));
                    }
                }
            }
        } else if in_globals {
            if let Some((name, rest)) = t.split_once(": ") {
                let mut vals = Vec::new();
                for tok in rest.split_whitespace() {
                    if let Some((ranks, val)) = tok.split_once('=') {
                        if ranks.starts_with('[') && ranks.ends_with(']') {
                            vals.push(json!({ "ranks": ranks, "value": val }));
                        }
                    }
                }
                if !vals.is_empty() {
                    divergent_globals.push(json!({
                        "name": name.trim(),
                        "values": vals,
                    }));
                }
            }
        } else if primary_location.is_none() && t.starts_with('[') && t.contains("]: #") {
            primary_location = Some(t.to_string());
        }
    }

    (
        primary_location,
        Value::Array(divergent_vars),
        Value::Array(divergent_globals),
    )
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

fn wrap_tool_result(structured: Value, is_error: bool) -> Value {
    let text = structured.to_string();
    json!({
        "content": [{ "type": "text", "text": text }],
        "structuredContent": structured,
        "isError": is_error,
    })
}

/// A tool result for a call whose arguments were rejected.
fn bad_args(msg: impl Into<String>) -> Result<Value> {
    Ok(wrap_tool_result(json!({ "error": msg.into() }), true))
}

async fn handle_tool_call(exe: &PathBuf, params: &Value) -> Result<Value> {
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

            // The digest files hold debuggee memory and strings: they go into the private runtime directory, and
            // if there is none (it refuses a directory owned by someone else) the call fails instead of writing
            // them somewhere world-readable.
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

            let (ok, stdout, stderr) =
                run_mpidbg_subcommand(exe, &cli_args, cwd, max_time.saturating_add(30)).await?;
            // Clean up temporary report files after reading stdout JSON.
            for ext in ["md", "html", "json", "digest.json"] {
                let _ = std::fs::remove_file(format!("{}.{ext}", out_base.display()));
            }

            match serde_json::from_str::<AgentDigestJson>(stdout.trim()) {
                Ok(digest) => {
                    let deadlock_summary = summarize_deadlock_from_digest(&digest);
                    // The digest's own suggestions are command lines for the `mpidbg` CLI (`diff-run`, `--repeat`),
                    // which this server does not expose: offer the first one only if it names no CLI command.
                    let suggested_next_step = digest
                        .suggestions
                        .iter()
                        .find(|s| !s.contains("mpidbg"))
                        .cloned()
                        .unwrap_or_else(|| {
                            "Review primary_location and divergent_vars above, then call `session_start` to inspect the job interactively."
                                .into()
                        });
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
                    Ok(wrap_tool_result(payload, false))
                }
                Err(e) => Ok(wrap_tool_result(
                    json!({
                        "outcome": "error",
                        "error": format!("failed to parse --agent --json output: {e}"),
                        "exit_ok": ok,
                        "stdout": cap_text(&stdout),
                        "stderr": cap_text(&stderr),
                        "suggested_next_step": "Check launch_argv and stderr; ensure the binary exists and mpirun/srun is in PATH."
                    }),
                    true,
                )),
            }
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
            let (msgq, heap, hang_timeout) = match (
                opt_bool(&args, "msgq", true),
                opt_bool(&args, "heap", false),
                opt_u64(&args, "hang_timeout", 10, 1),
            ) {
                (Ok(a), Ok(b), Ok(c)) => (a, b, c),
                (Err(e), ..) | (_, Err(e), _) | (_, _, Err(e)) => return bad_args(e),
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
            if msgq {
                cli_args.push("--msgq".into());
            }
            if heap {
                cli_args.push("--heap".into());
            }
            cli_args.push("--".into());
            cli_args.extend(launch_argv);

            let (ok, stdout, stderr) = run_mpidbg_subcommand(exe, &cli_args, cwd, 120).await?;
            if ok {
                remember_session(id);
            }
            Ok(wrap_tool_result(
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
            ))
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
                return Ok(wrap_tool_result(
                    json!({ "error": "command must be non-empty" }),
                    true,
                ));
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
            let (ok, stdout, stderr) = run_mpidbg_subcommand(exe, &cli_args, None, wall).await?;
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
            Ok(wrap_tool_result(
                json!({
                    "ok": ok,
                    "session_id": id,
                    "command": command,
                    "output": cap_text(stdout.trim()),
                    "stderr": cap_text(stderr.trim()),
                    "suggested_next_step": next,
                }),
                !ok,
            ))
        }
        "session_status" => {
            let id = match session_id_of(&args) {
                Ok(i) => i,
                Err(e) => return bad_args(e),
            };
            let id = id.as_str();
            let cli_args = vec!["session".into(), "status".into(), "--id".into(), id.into()];
            let (ok, stdout, stderr) = run_mpidbg_subcommand(exe, &cli_args, None, 30).await?;
            Ok(wrap_tool_result(
                json!({
                    "ok": ok,
                    "session_id": id,
                    "output": cap_text(stdout.trim()),
                    "stderr": cap_text(stderr.trim()),
                }),
                !ok,
            ))
        }
        "session_stop" => {
            let id = match session_id_of(&args) {
                Ok(i) => i,
                Err(e) => return bad_args(e),
            };
            let id = id.as_str();
            let cli_args = vec!["session".into(), "stop".into(), "--id".into(), id.into()];
            let (ok, stdout, stderr) = run_mpidbg_subcommand(exe, &cli_args, None, 30).await?;
            if ok {
                forget_session(id);
            }
            Ok(wrap_tool_result(
                json!({
                    "ok": ok,
                    "session_id": id,
                    "output": cap_text(stdout.trim()),
                    "stderr": cap_text(stderr.trim()),
                }),
                !ok,
            ))
        }
        "why_diverged" => {
            let id = match session_id_of(&args) {
                Ok(i) => i,
                Err(e) => return bad_args(e),
            };
            let id = id.as_str();
            let cmd_str = match scope_of(&args) {
                Ok(Some(s)) => format!("{s} why-diverged"),
                Ok(None) => "why-diverged".to_string(),
                Err(e) => return bad_args(e),
            };
            let cli_args = vec![
                "session".into(),
                "exec".into(),
                "--id".into(),
                id.into(),
                cmd_str,
            ];
            let (ok, stdout, stderr) = run_mpidbg_subcommand(exe, &cli_args, None, 60).await?;
            let (primary_location, divergent_vars, divergent_globals) =
                parse_why_diverged_text(&stdout);
            let next = if !ok {
                "The command failed: read `stderr`, and check with `session_status` that the session is running and the ranks are stopped."
            } else if primary_location.is_some() {
                "Read the source file around `primary_location` and trace why `divergent_vars` / `divergent_globals` differ across ranks before inspecting raw MPI queues."
            } else {
                "No call-stack divergence was reported (the ranks may be at the same call site): inspect `divergent_vars` or call `deadlock` to check wait-for cycles and collective mismatches."
            };
            Ok(wrap_tool_result(
                json!({
                    "ok": ok,
                    "session_id": id,
                    "outcome": if ok { "diverged_analysis" } else { "error" },
                    "primary_location": primary_location,
                    "divergent_vars": divergent_vars,
                    "divergent_globals": divergent_globals,
                    "deadlock_summary": Value::Null,
                    "raw_output": cap_text(stdout.trim()),
                    "stderr": cap_text(stderr.trim()),
                    "suggested_next_step": next,
                }),
                !ok,
            ))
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
            let (ok, stdout, stderr) = run_mpidbg_subcommand(exe, &cli_args, None, 60).await?;
            let summary = summarize_deadlock_text(&stdout);
            let next = if !ok {
                "The command failed: read `stderr`, and check with `session_status` that the session is running."
            } else if summary.is_some() {
                "Call `why_diverged` (if not already run) to see the user-code branch condition and divergent variables that caused this deadlock, rather than drilling into low-level MPI queue internals."
            } else {
                "No wait-for cycle was found in the tracked queues (a session started with msgq=false has no queue data to analyse); call `why_diverged` to see where ranks are stopped."
            };
            Ok(wrap_tool_result(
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
            ))
        }
        other => anyhow::bail!("unknown tool `{other}`"),
    }
}

/// Processes a single JSON-RPC 2.0 request line and returns `Some(response)` for requests
/// (or `None` for notifications with no `id`).
async fn dispatch_request(exe: &PathBuf, req: JsonRpcRequest) -> Option<JsonRpcResponse> {
    let id = req.id?;
    let resp = match req.method.as_str() {
        "initialize" => JsonRpcResponse {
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
        "ping" => JsonRpcResponse {
            jsonrpc: "2.0",
            id,
            result: Some(json!({})),
            error: None,
        },
        "tools/list" => JsonRpcResponse {
            jsonrpc: "2.0",
            id,
            result: Some(tool_definitions()),
            error: None,
        },
        "tools/call" => match handle_tool_call(exe, &req.params).await {
            Ok(result) => JsonRpcResponse {
                jsonrpc: "2.0",
                id,
                result: Some(result),
                error: None,
            },
            Err(e) => JsonRpcResponse {
                jsonrpc: "2.0",
                id,
                result: None,
                error: Some(JsonRpcError {
                    code: -32602,
                    message: format!("{e:#}"),
                }),
            },
        },
        other => JsonRpcResponse {
            jsonrpc: "2.0",
            id,
            result: None,
            error: Some(JsonRpcError {
                code: -32601,
                message: format!("Method not found: {other}"),
            }),
        },
    };
    Some(resp)
}

/// Runs the newline-delimited JSON-RPC 2.0 MCP server on stdin/stdout until EOF.
pub async fn run_mcp_stdio() -> Result<()> {
    let exe = std::env::current_exe().context("locating current mpidbg executable")?;
    let (line_tx, mut line_rx) = tokio::sync::mpsc::unbounded_channel::<String>();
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

    let mut stdout = std::io::stdout();
    while let Some(line) = line_rx.recv().await {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let resp = match serde_json::from_str::<Value>(trimmed) {
            Err(e) => Some(JsonRpcResponse {
                jsonrpc: "2.0",
                id: Value::Null,
                result: None,
                error: Some(JsonRpcError {
                    code: -32700,
                    message: format!("Parse error: {e}"),
                }),
            }),
            // valid JSON that is not a request object (a batch array, no `method`): -32600, not a parse error
            Ok(v) => match serde_json::from_value::<JsonRpcRequest>(v.clone()) {
                Ok(req) => dispatch_request(&exe, req).await,
                Err(e) => Some(JsonRpcResponse {
                    jsonrpc: "2.0",
                    id: v.get("id").cloned().unwrap_or(Value::Null),
                    result: None,
                    error: Some(JsonRpcError {
                        code: -32600,
                        message: format!("Invalid Request: {e}"),
                    }),
                }),
            },
        };
        if let Some(r) = resp {
            let out = serde_json::to_string(&r)?;
            writeln!(stdout, "{out}")?;
            stdout.flush()?;
        }
    }
    // The client has gone away (stdin closed): stop the sessions this server started.
    let leftover: Vec<String> = STARTED_SESSIONS
        .lock()
        .map(|v| v.clone())
        .unwrap_or_default();
    for id in leftover {
        let args = vec!["session".into(), "stop".into(), "--id".into(), id];
        let _ = run_mpidbg_subcommand(&exe, &args, None, 30).await;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mcp_tool_catalog_exposes_all_seven_typed_tools() {
        let catalog = tool_definitions();
        let tools = catalog["tools"].as_array().expect("tools array");
        let names: Vec<&str> = tools.iter().filter_map(|t| t["name"].as_str()).collect();
        assert_eq!(
            names,
            vec![
                "triage_run",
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
        // anything that could become a second command, or is not a process set, is refused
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
        // a number among the strings is an error, not an argument that silently disappears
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
    fn parses_why_diverged_and_deadlock_outputs_into_structured_fields() {
        let sample = "\
=== Call-Stack Divergence in `solve` (solver.c) — 4 ranks [0-3] ===
  ├─► [0-2] (3 rank(s)) at line 42: `MPI_Allreduce`
  ├─► [3] (1 rank(s)) at line 48: `finish`
  Divergent Variables in `solve`:
    [0-2]: active = 1
    [3]: active = 0
  Divergent Globals (program variables that differ across ranks):
    g_step: [0-2]=5 [3]=4
";
        let (loc, vars, globs) = parse_why_diverged_text(sample);
        assert_eq!(loc.as_deref(), Some("solve (solver.c) — 4 ranks [0-3]"));
        assert_eq!(vars.as_array().unwrap().len(), 2);
        assert_eq!(globs.as_array().unwrap().len(), 1);

        let dl = "INCOMPLETE COLLECTIVE: MPI_Barrier on MPI_COMM_WORLD (seq #1)\nDEADLOCK: 4 ranks can never proceed: [0-3]\n";
        let sum = summarize_deadlock_text(dl).unwrap();
        assert!(sum.contains("INCOMPLETE COLLECTIVE") && sum.contains("DEADLOCK:"));
    }
}
