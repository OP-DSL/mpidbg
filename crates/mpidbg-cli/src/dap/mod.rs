//! Debug Adapter Protocol (`DAP`) stdio server (`mpidbg dap`, `WI-095`).
//!
//! Speaks standard `Content-Length`-framed JSON over stdin/stdout (logs go to stderr), bridging
//! VS Code Remote-SSH directly to `SessionController` / `CommandEngine` while exposing custom
//! `mpidbg/*` requests and events for the Parallel Stack Tree, Cross-Rank Sparklines, and MPI
//! Message Queues / Deadlock Graph panels.

use anyhow::{bail, Context, Result};
use mpidbg_coord::SessionEvent;
use mpidbg_protocol::RankSet;
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use std::sync::atomic::{AtomicI64, Ordering};
use std::time::Duration;
use tokio::sync::{broadcast, mpsc};

mod handlers;
mod types;

use handlers::DapSession;
pub use types::*;

/// Upper bound on a single incoming DAP frame (16 MiB) to guard against corrupt headers.
pub const MAX_DAP_FRAME_BYTES: usize = 16 * 1024 * 1024;

/// Thread-safe handle for writing sequenced DAP responses and events to stdout.
#[derive(Clone)]
pub struct DapWriter {
    tx: mpsc::UnboundedSender<Value>,
    next_seq: std::sync::Arc<AtomicI64>,
}

impl DapWriter {
    pub fn new(tx: mpsc::UnboundedSender<Value>) -> Self {
        Self {
            tx,
            next_seq: std::sync::Arc::new(AtomicI64::new(1)),
        }
    }

    fn alloc_seq(&self) -> i64 {
        self.next_seq.fetch_add(1, Ordering::Relaxed)
    }

    pub fn send_response(&self, request_seq: i64, command: &str, body: Option<Value>) {
        let resp = DapResponse {
            seq: self.alloc_seq(),
            msg_type: "response",
            request_seq,
            success: true,
            command: command.to_string(),
            message: None,
            body,
        };
        if let Ok(v) = serde_json::to_value(resp) {
            let _ = self.tx.send(v);
        }
    }

    pub fn send_error(&self, request_seq: i64, command: &str, message: impl Into<String>) {
        let resp = DapResponse {
            seq: self.alloc_seq(),
            msg_type: "response",
            request_seq,
            success: false,
            command: command.to_string(),
            message: Some(message.into()),
            body: None,
        };
        if let Ok(v) = serde_json::to_value(resp) {
            let _ = self.tx.send(v);
        }
    }

    pub fn send_event(&self, event: &str, body: Option<Value>) {
        let evt = DapEvent {
            seq: self.alloc_seq(),
            msg_type: "event",
            event: event.to_string(),
            body,
        };
        if let Ok(v) = serde_json::to_value(evt) {
            let _ = self.tx.send(v);
        }
    }

    pub fn send_output(&self, category: &str, output: &str) {
        self.send_event(
            "output",
            Some(json!({
                "category": category,
                "output": output,
            })),
        );
    }
}

/// Reads one `Content-Length`-framed JSON message from `reader`.
/// Returns `Ok(None)` cleanly on EOF before a header begins.
pub fn read_dap_frame<R: BufRead>(reader: &mut R) -> Result<Option<Value>> {
    let mut content_length: Option<usize> = None;
    let mut saw_header = false;
    loop {
        let mut line = String::new();
        let n = reader
            .read_line(&mut line)
            .context("reading DAP header line")?;
        if n == 0 {
            if !saw_header {
                return Ok(None);
            }
            bail!("unexpected EOF in DAP message headers");
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        saw_header = true;
        if let Some((name, val)) = trimmed.split_once(':') {
            if name.trim().eq_ignore_ascii_case("content-length") {
                let len: usize = val
                    .trim()
                    .parse()
                    .with_context(|| format!("invalid DAP Content-Length: `{}`", val.trim()))?;
                if len > MAX_DAP_FRAME_BYTES {
                    bail!("DAP frame length {len} exceeds maximum {MAX_DAP_FRAME_BYTES}");
                }
                content_length = Some(len);
            }
        }
    }
    let len = content_length.context("DAP message missing Content-Length header")?;
    let mut buf = vec![0u8; len];
    reader
        .read_exact(&mut buf)
        .context("reading DAP message payload")?;
    let value: Value = serde_json::from_slice(&buf).context("parsing DAP JSON payload")?;
    Ok(Some(value))
}

/// Encodes a JSON value into a `Content-Length`-framed DAP wire message.
pub fn encode_dap_frame(value: &Value) -> Result<Vec<u8>> {
    let payload = serde_json::to_vec(value).context("serializing DAP message")?;
    let header = format!("Content-Length: {}\r\n\r\n", payload.len());
    let mut out = Vec::with_capacity(header.len() + payload.len());
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(&payload);
    Ok(out)
}

async fn recv_session_event(
    rx: &mut Option<broadcast::Receiver<SessionEvent>>,
) -> Result<SessionEvent, broadcast::error::RecvError> {
    match rx {
        Some(r) => r.recv().await,
        None => std::future::pending().await,
    }
}

/// Runs the `mpidbg dap` server over stdin/stdout until `disconnect`, `terminate`, or stdin EOF.
pub async fn run_dap_stdio() -> Result<()> {
    let (out_tx, mut out_rx) = mpsc::unbounded_channel::<Value>();
    let writer = DapWriter::new(out_tx);

    let writer_handle = std::thread::spawn(move || {
        let stdout = std::io::stdout();
        let mut out = stdout.lock();
        while let Some(msg) = out_rx.blocking_recv() {
            let Ok(frame) = encode_dap_frame(&msg) else {
                continue;
            };
            if out.write_all(&frame).is_err() {
                break;
            }
            if out.flush().is_err() {
                break;
            }
        }
    });

    let (req_tx, mut req_rx) = mpsc::unbounded_channel::<DapRequest>();
    let reader_writer = writer.clone();
    std::thread::spawn(move || {
        let stdin = std::io::stdin();
        let mut reader = BufReader::new(stdin.lock());
        loop {
            match read_dap_frame(&mut reader) {
                Ok(Some(val)) => match serde_json::from_value::<DapRequest>(val) {
                    Ok(req) => {
                        if req_tx.send(req).is_err() {
                            break;
                        }
                    }
                    Err(e) => {
                        reader_writer.send_output("console", &format!("DAP parse error: {e}\n"));
                    }
                },
                Ok(None) => break,
                Err(e) => {
                    reader_writer.send_output("console", &format!("DAP framing error: {e}\n"));
                    break;
                }
            }
        }
    });

    let mut session = DapSession::new(mpidbg_coord::locate_daemon_binary());
    let mut should_exit = false;

    while !should_exit {
        tokio::select! {
            maybe_req = req_rx.recv() => {
                let Some(req) = maybe_req else {
                    break;
                };
                should_exit = session.handle_request(req, &writer).await;
            }
            evt_res = recv_session_event(session.events_rx_mut()) => {
                match evt_res {
                    Ok(evt) => {
                        handle_session_event(evt, &mut session, &writer).await;
                    }
                    Err(broadcast::error::RecvError::Lagged(n)) => {
                        writer.send_output(
                            "console",
                            &format!("[mpidbg] event stream lagged; {n} event(s) dropped\n"),
                        );
                        session.emit_state_changed(&writer, "lagged");
                    }
                    Err(broadcast::error::RecvError::Closed) => {
                        session.clear_events_rx();
                    }
                }
            }
        }
    }

    session.shutdown_on_exit().await;
    drop(writer);
    let _ = writer_handle.join();
    Ok(())
}

async fn handle_session_event(first: SessionEvent, session: &mut DapSession, writer: &DapWriter) {
    let mut batch = vec![first];
    if matches!(batch[0], SessionEvent::RanksStopped { .. }) {
        // Coalesce multi-rank breakpoint/step bursts into one clean DAP `stopped` event.
        tokio::time::sleep(Duration::from_millis(30)).await;
        if let Some(rx) = session.events_rx_mut() {
            while let Ok(more) = rx.try_recv() {
                batch.push(more);
            }
        }
    } else if let Some(rx) = session.events_rx_mut() {
        while let Ok(more) = rx.try_recv() {
            batch.push(more);
        }
    }

    let mut stopped_ranks = RankSet::empty();
    let mut stop_reason: Option<&'static str> = None;
    let mut stop_desc: Option<String> = None;
    let mut fault_event: Option<(RankSet, String)> = None;
    let mut state_reason: Option<&'static str> = None;
    let mut saw_exit = false;

    for evt in batch {
        match evt {
            SessionEvent::TargetOutput {
                ranks,
                is_stderr,
                line,
            } => {
                let prefix = if ranks.len() > 1 {
                    mpidbg_core::format_rank_ranges(&ranks)
                } else {
                    ranks
                        .iter()
                        .next()
                        .map(|r| format!("[{r}]"))
                        .unwrap_or_default()
                };
                let category = if is_stderr { "stderr" } else { "stdout" };
                let text = if prefix.is_empty() {
                    format!("{line}\n")
                } else {
                    format!("{prefix} {line}\n")
                };
                writer.send_output(category, &text);
            }
            SessionEvent::RanksStopped {
                ranks,
                reason,
                top_frame: _,
            } => {
                stopped_ranks.union_assign(&ranks);
                let (r_str, desc) = match reason {
                    mpidbg_protocol::StopReason::BreakpointHit { bkpt_id } => {
                        ("breakpoint", format!("breakpoint #{bkpt_id}"))
                    }
                    mpidbg_protocol::StopReason::WatchpointTrigger {
                        bkpt_id,
                        expr,
                        old,
                        new,
                        scope_exit,
                    } => {
                        let d = if scope_exit {
                            format!("watchpoint #{bkpt_id} ({expr}) left scope")
                        } else {
                            format!(
                                "watchpoint #{bkpt_id} ({expr}): {} -> {}",
                                old.as_deref().unwrap_or("?"),
                                new.as_deref().unwrap_or("?")
                            )
                        };
                        ("data breakpoint", d)
                    }
                    mpidbg_protocol::StopReason::EndSteppingRange => ("step", "step".into()),
                    mpidbg_protocol::StopReason::SignalReceived {
                        signal_name,
                        meaning,
                    } => {
                        let cat = if matches!(signal_name.as_str(), "SIGINT" | "SIGSTOP") {
                            "pause"
                        } else {
                            "exception"
                        };
                        (cat, format!("{signal_name}: {meaning}"))
                    }
                    mpidbg_protocol::StopReason::StartupHold => ("entry", "startup hold".into()),
                    mpidbg_protocol::StopReason::HeapError { kind, summary, .. } => {
                        ("exception", format!("heap error ({kind}): {summary}"))
                    }
                    _ => ("pause", "stopped".into()),
                };
                // Prefer exception / breakpoint over plain pause / step when coalescing.
                let rank_prio = |s: &str| match s {
                    "exception" => 4,
                    "breakpoint" | "data breakpoint" => 3,
                    "step" => 2,
                    "entry" => 1,
                    _ => 0,
                };
                if stop_reason.is_none_or(|cur| rank_prio(r_str) >= rank_prio(cur)) {
                    stop_reason = Some(r_str);
                    stop_desc = Some(desc);
                }
                state_reason = Some("stopped");
            }
            SessionEvent::FaultAutoFocused {
                faulting,
                signal_name,
            } => {
                fault_event = Some((faulting, signal_name));
                state_reason = Some("fault");
            }
            SessionEvent::RanksExited { ranks, .. } => {
                saw_exit = true;
                writer.send_output(
                    "console",
                    &format!(
                        "[mpidbg] ranks {} exited\n",
                        mpidbg_core::format_rank_ranges(&ranks)
                    ),
                );
                state_reason = Some("exited");
            }
            SessionEvent::TraceHit {
                ranks,
                bkpt_id,
                values,
            } => {
                writer.send_output(
                    "console",
                    &format!(
                        "[trace #{bkpt_id} {}] {values}\n",
                        mpidbg_core::format_rank_ranges(&ranks)
                    ),
                );
            }
            SessionEvent::BarrierComplete { bkpt_id, ranks } => {
                writer.send_output(
                    "console",
                    &format!(
                        "[barrier #{bkpt_id}] complete on {}\n",
                        mpidbg_core::format_rank_ranges(&ranks)
                    ),
                );
                state_reason = Some("barrier");
            }
            SessionEvent::NodeDisconnected { ranks, reason } => {
                writer.send_output(
                    "console",
                    &format!(
                        "[mpidbg] node disconnected for {}: {reason}\n",
                        mpidbg_core::format_rank_ranges(&ranks)
                    ),
                );
                state_reason = Some("disconnected");
            }
            SessionEvent::Notice { ranks, message } => {
                writer.send_output(
                    "console",
                    &format!(
                        "[mpidbg {}] {message}\n",
                        mpidbg_core::format_rank_ranges(&ranks)
                    ),
                );
            }
        }
    }

    if !session.is_configured() {
        if let Some(r) = state_reason {
            session.emit_state_changed(writer, r);
        }
        return;
    }

    // If a fault auto-focused while we were running, prioritize emitting an exception stop.
    if let Some((faulting, sig)) = fault_event {
        session.invalidate_caches();
        let rep = faulting.iter().next().unwrap_or(0);
        let all_stopped = session
            .session()
            .is_some_and(|s| s.with_psets(|ps| ps.running().is_empty()));
        writer.send_event(
            "stopped",
            Some(json!({
                "reason": "exception",
                "description": sig,
                "text": format!(
                    "Fault on {}: {sig}",
                    mpidbg_core::format_rank_ranges(&faulting)
                ),
                "threadId": i64::from(rep) + 1,
                "allThreadsStopped": all_stopped,
                "preserveFocusHint": false,
            })),
        );
        session.emit_state_changed(writer, "fault");
        return;
    }

    if let Some(reason) = stop_reason {
        // Ignore raw StartupHold events that occurred before configurationDone.
        session.invalidate_caches();
        let rep = stopped_ranks.iter().next().unwrap_or(0);
        let all_stopped = session
            .session()
            .is_some_and(|s| s.with_psets(|ps| ps.running().is_empty()));
        writer.send_event(
            "stopped",
            Some(json!({
                "reason": reason,
                "description": stop_desc.clone().unwrap_or_else(|| reason.to_string()),
                "text": format!(
                    "{} ({})",
                    stop_desc.unwrap_or_else(|| reason.to_string()),
                    mpidbg_core::format_rank_ranges(&stopped_ranks)
                ),
                "threadId": i64::from(rep) + 1,
                "allThreadsStopped": all_stopped,
                "preserveFocusHint": false,
            })),
        );
        session.emit_state_changed(writer, reason);
    } else if let Some(r) = state_reason {
        session.emit_state_changed(writer, r);
    }

    if saw_exit {
        let all_exited = session.session().is_some_and(|s| {
            let world = s.with_psets(|ps| ps.world_size());
            s.exited_ranks().len() >= u64::from(world)
        });
        if all_exited {
            let exit_code = session
                .session()
                .and_then(|s| s.exit_statuses().get(&0).cloned())
                .and_then(|st| st.strip_prefix("status ")?.parse::<i64>().ok())
                .unwrap_or(0);
            writer.send_event("exited", Some(json!({ "exitCode": exit_code })));
            writer.send_event("terminated", None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn dap_framing_roundtrips_and_handles_extra_headers_and_utf8() {
        let msg = json!({
            "seq": 1,
            "type": "request",
            "command": "evaluate",
            "arguments": { "expression": "σ_val // ▁▃▆█" }
        });
        let encoded = encode_dap_frame(&msg).unwrap();
        let mut cursor = Cursor::new(encoded);
        let decoded = read_dap_frame(&mut cursor).unwrap().unwrap();
        assert_eq!(decoded, msg);
        assert!(read_dap_frame(&mut cursor).unwrap().is_none());

        // Case-insensitive header + extra Content-Type header + chunked payload.
        let body = r#"{"seq":2,"type":"request","command":"initialize","arguments":{}}"#;
        let raw = format!(
            "Content-Type: application/vscode-jsonrpc; charset=utf-8\r\ncontent-length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        let mut c2 = Cursor::new(raw.into_bytes());
        let d2 = read_dap_frame(&mut c2).unwrap().unwrap();
        assert_eq!(d2["command"], "initialize");
    }

    #[test]
    fn dap_framing_rejects_oversized_frame() {
        let raw = format!("Content-Length: {}\r\n\r\n", MAX_DAP_FRAME_BYTES + 1);
        let mut cursor = Cursor::new(raw.into_bytes());
        assert!(read_dap_frame(&mut cursor).is_err());
    }
}
