//! DDT-inspired split-pane terminal UI (`ratatui` + `crossterm`, zero `libncurses` dependency).
//!
//! Architecture:
//! - `state`: pure UI model + keyboard/mouse controller (`UiAction`s).
//! - `ui`: pure renderer of `TuiAppState` (headless `TestBackend`-tested).
//! - `snapshot`: plain-data capture of coordinator state from the shared `CommandEngine`.
//! - `run_tui`: async event loop. The `CommandEngine` lives in a dedicated worker task so
//!   long-running commands (`continue` waiting for a breakpoint) never stall rendering; `F6`
//!   interrupts out-of-band through the `SessionController` handle.

pub mod compare;
pub mod highlight;
pub mod keymap;
pub mod snapshot;
pub mod state;
pub mod ui;

use anyhow::Result;
use crossterm::{
    event::{self, DisableMouseCapture, EnableMouseCapture, Event, KeyEventKind},
    execute, queue,
    terminal::{
        disable_raw_mode, enable_raw_mode, BeginSynchronizedUpdate, EndSynchronizedUpdate,
        EnterAlternateScreen, LeaveAlternateScreen,
    },
};
use mpidbg_coord::{
    parse_debug_command, CommandEngine, CommandOutcome, DebugCommand, SessionController,
    SessionEvent,
};
use ratatui::{backend::CrosstermBackend, Terminal};
use snapshot::{capture_snapshot, RefreshPlan, SessionSnapshot};
use state::{TuiAppState, UiAction};
use std::collections::VecDeque;
use std::io::{self, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::{broadcast, mpsc};

/// Target frame interval (60 FPS cap). Frames are only drawn when state changed.
pub const FRAME_INTERVAL: Duration = Duration::from_micros(16_667);

/// Request sent from the UI loop to the engine worker task.
#[derive(Debug)]
pub enum WorkerRequest {
    Exec {
        line: String,
        /// Overrides the refresh plan inferred from the command kind.
        plan: Option<RefreshPlan>,
    },
    Refresh(RefreshPlan),
}

/// Response from the engine worker task.
#[allow(clippy::large_enum_variant)] // short-lived messages on an unbounded channel; boxing buys nothing
pub enum WorkerResponse {
    Output {
        echo: Option<String>,
        result: std::result::Result<CommandOutcome, String>,
    },
    Snapshot {
        snap: SessionSnapshot,
        jump_to_stop: bool,
        session: Option<Arc<SessionController>>,
    },
    Quit(String),
}

/// Infers which tree-wide queries must be re-issued after executing `line`.
pub fn refresh_plan_for(line: &str) -> RefreshPlan {
    let Ok(Some(scoped)) = parse_debug_command(line) else {
        return RefreshPlan::LIGHT;
    };
    match scoped.cmd {
        DebugCommand::Run { .. }
        | DebugCommand::Attach { .. }
        | DebugCommand::Continue
        | DebugCommand::Interrupt
        | DebugCommand::Next
        | DebugCommand::Step
        | DebugCommand::Finish
        | DebugCommand::Until { .. }
        | DebugCommand::Wait { .. }
        | DebugCommand::Detach
        | DebugCommand::Kill => RefreshPlan::FULL,
        DebugCommand::Focus { .. }
        | DebugCommand::FocusTreeNode { .. }
        | DebugCommand::Outliers { .. } => RefreshPlan {
            stack_tree: false,
            locals: true,
            jump_to_stop: true,
            msgq: false,
            heap_overlay: false,
            disas: false,
            regs: false,
        },
        DebugCommand::StackTree { .. } => RefreshPlan {
            stack_tree: true,
            locals: false,
            jump_to_stop: false,
            msgq: false,
            heap_overlay: false,
            disas: false,
            regs: false,
        },
        DebugCommand::Locals
        | DebugCommand::Assign { .. }
        | DebugCommand::Display { .. }
        | DebugCommand::Undisplay { .. } => RefreshPlan {
            stack_tree: false,
            locals: true,
            jump_to_stop: false,
            msgq: false,
            heap_overlay: false,
            disas: false,
            regs: false,
        },
        _ => RefreshPlan::LIGHT,
    }
}

async fn engine_worker(
    mut engine: CommandEngine,
    mut rx: mpsc::UnboundedReceiver<WorkerRequest>,
    tx: mpsc::UnboundedSender<WorkerResponse>,
) {
    // Initial snapshot so a session passed via `mpidbg run/attach` renders immediately.
    let snap = capture_snapshot(&engine, RefreshPlan::FULL).await;
    let _ = tx.send(WorkerResponse::Snapshot {
        snap,
        jump_to_stop: true,
        session: engine.session().cloned(),
    });

    while let Some(req) = rx.recv().await {
        let plan = match req {
            WorkerRequest::Exec { line, plan } => {
                let echo = Some(format!("{}{line}", engine.prompt()));
                match engine.execute_line(&line).await {
                    Ok(CommandOutcome::Quit(msg)) => {
                        let _ = tx.send(WorkerResponse::Quit(msg));
                        return;
                    }
                    Ok(out) => {
                        let _ = tx.send(WorkerResponse::Output {
                            echo,
                            result: Ok(out),
                        });
                    }
                    Err(err) => {
                        let _ = tx.send(WorkerResponse::Output {
                            echo,
                            result: Err(format!("{err:#}")),
                        });
                    }
                }
                plan.unwrap_or_else(|| refresh_plan_for(&line))
            }
            WorkerRequest::Refresh(plan) => plan,
        };
        let snap = capture_snapshot(&engine, plan).await;
        if tx
            .send(WorkerResponse::Snapshot {
                snap,
                jump_to_stop: plan.jump_to_stop,
                session: engine.session().cloned(),
            })
            .is_err()
        {
            break;
        }
    }

    // UI went away without `quit`: never orphan the parallel job (the active session and every named job).
    engine.shutdown_all().await;
}

/// Restores the terminal on drop (normal exit, `?` error, or panic unwind).
struct TerminalGuard;

impl TerminalGuard {
    fn enter() -> Result<Self> {
        enable_raw_mode()?;
        execute!(io::stdout(), EnterAlternateScreen, EnableMouseCapture)?;
        Ok(Self)
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        let _ = disable_raw_mode();
        let _ = execute!(
            io::stdout(),
            DisableMouseCapture,
            LeaveAlternateScreen,
            crossterm::cursor::Show
        );
    }
}

/// UI-side dispatcher: serializes commands to the single engine worker and coalesces refreshes.
struct Dispatcher {
    tx: mpsc::UnboundedSender<WorkerRequest>,
    busy: bool,
    queue: VecDeque<WorkerRequest>,
    pending_refresh: Option<RefreshPlan>,
}

impl Dispatcher {
    fn exec(&mut self, state: &mut TuiAppState, line: String, plan: Option<RefreshPlan>) {
        self.queue.push_back(WorkerRequest::Exec { line, plan });
        self.pump(state);
    }

    fn refresh(&mut self, state: &mut TuiAppState, plan: RefreshPlan) {
        self.pending_refresh = Some(self.pending_refresh.unwrap_or_default().merge(plan));
        self.pump(state);
    }

    fn pump(&mut self, state: &mut TuiAppState) {
        if self.busy {
            return;
        }
        let next = self
            .queue
            .pop_front()
            .or_else(|| self.pending_refresh.take().map(WorkerRequest::Refresh));
        if let Some(req) = next {
            state.busy = match &req {
                WorkerRequest::Exec { line, .. } => Some(line.clone()),
                WorkerRequest::Refresh(_) => Some("refreshing".into()),
            };
            self.busy = self.tx.send(req).is_ok();
        } else {
            state.busy = None;
        }
    }
}

/// Launches the interactive split-pane TUI on the current terminal.
pub async fn run_tui(engine: CommandEngine) -> Result<()> {
    let keymap = keymap::KeyMap::load();
    // `mpidbg run` already placed the ranks (`--start-at`, default: right after MPI_Init).
    let (req_tx, req_rx) = mpsc::unbounded_channel();
    let (resp_tx, mut resp_rx) = mpsc::unbounded_channel();
    let worker = tokio::spawn(engine_worker(engine, req_rx, resp_tx));

    // Terminal input on a dedicated OS thread (crossterm `read` is blocking).
    let (input_tx, mut input_rx) = mpsc::unbounded_channel::<Event>();
    let stop_input = Arc::new(AtomicBool::new(false));
    let input_thread = {
        let stop = stop_input.clone();
        std::thread::spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                match event::poll(Duration::from_millis(50)) {
                    Ok(true) => match event::read() {
                        Ok(ev) => {
                            if input_tx.send(ev).is_err() {
                                break;
                            }
                        }
                        Err(_) => break,
                    },
                    Ok(false) => {}
                    Err(_) => break,
                }
            }
        })
    };

    let guard = TerminalGuard::enter()?;
    // One `write(2)` per frame: `Stdout` is line-buffered and ratatui never emits newlines, so
    // without this a large frame would reach the SSH client in ~1 KiB fragments (tearing).
    let out = io::BufWriter::with_capacity(1 << 18, io::stdout());
    let mut terminal = Terminal::new(CrosstermBackend::new(out))?;
    terminal.hide_cursor()?;

    let mut state = TuiAppState::new();
    for w in &keymap.warnings {
        state.push_console_output(&format!("keys.conf: {w}"));
    }
    state.keymap = keymap;
    let mut disp = Dispatcher {
        tx: req_tx,
        busy: true, // initial snapshot in flight
        queue: VecDeque::new(),
        pending_refresh: None,
    };
    state.busy = Some("connecting".into());

    let mut session: Option<Arc<SessionController>> = None;
    let mut events: Option<broadcast::Receiver<SessionEvent>> = None;
    let mut ticker = tokio::time::interval(FRAME_INTERVAL);
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let mut dirty = true;
    let mut frame_no: u64 = 0;
    let mut quit_msg: Option<String> = None;
    let mut quit_requested = false;

    loop {
        tokio::select! {
            _ = ticker.tick() => {
                frame_no += 1;
                if state.busy.is_some() && frame_no.is_multiple_of(6) {
                    state.spinner_tick += 1;
                    dirty = true;
                }
                // `run --heap`: heap counters are readable while ranks run; refresh every ~2 s.
                if state.heap_view.is_some() && frame_no.is_multiple_of(120) && !disp.busy {
                    disp.refresh(&mut state, RefreshPlan::LIGHT);
                }
                if dirty {
                    // Synchronized update: terminals that support DEC mode 2026 present the whole
                    // diff atomically, eliminating tearing/flicker over SSH (no-op elsewhere).
                    queue!(terminal.backend_mut(), BeginSynchronizedUpdate)?;
                    terminal.draw(|f| ui::draw(f, &mut state))?;
                    queue!(terminal.backend_mut(), EndSynchronizedUpdate)?;
                    terminal.backend_mut().flush()?;
                    dirty = false;
                }
            }
            Some(ev) = input_rx.recv() => {
                dirty = true;
                let action = match ev {
                    Event::Key(k) if k.kind != KeyEventKind::Release => state.handle_key_event(k),
                    Event::Mouse(m) => state.handle_mouse_event(m),
                    // Resize: ratatui's `draw` autoresizes and diff-renders; never `clear()`
                    // here, which is what causes visible flicker on resize.
                    _ => UiAction::None,
                };
                match action {
                    UiAction::None => {}
                    UiAction::Quit => {
                        if !quit_requested {
                            quit_requested = true;
                            interrupt_out_of_band(&session, &mut state);
                            disp.exec(&mut state, "quit".into(), None);
                        }
                    }
                    UiAction::ExecuteCommand(line) => {
                        if line == "interrupt" && disp.busy {
                            interrupt_out_of_band(&session, &mut state);
                        } else if disp.busy && matches!(line.as_str(), "continue" | "next" | "step" | "finish") {
                            // Queued stepping keys would each wait out a (possibly blocked) step.
                            state.push_console_output(&format!(
                                "busy with `{}`: `{line}` ignored (F6 interrupts running ranks)",
                                state.busy.clone().unwrap_or_default()
                            ));
                        } else {
                            disp.exec(&mut state, line, None);
                        }
                    }
                    UiAction::FocusStackNode { ranks, .. } => {
                        // State already moved Source to the selected frame; just sync engine focus
                        // and refetch locals for the branch's ranks without jumping to the leaf.
                        let expr = mpidbg_core::format_rank_ranges(&ranks);
                        disp.exec(
                            &mut state,
                            format!("focus {expr}"),
                            Some(RefreshPlan {
                                stack_tree: false,
                                locals: true,
                                jump_to_stop: false,
                                msgq: false,
                                heap_overlay: false,
                                disas: false,
                                regs: false,
                            }),
                        );
                    }
                    UiAction::ShowMessageQueues => {
                        state.push_console_output("F8: collecting MPI message queues + wait-for graph...");
                        disp.refresh(&mut state, RefreshPlan::MSGQ);
                    }
                    UiAction::ShowHeapView => {
                        state.push_console_output("H/F9: collecting heap/site/GPU memory summary...");
                        disp.refresh(&mut state, RefreshPlan::HEAP_OVERLAY);
                    }
                    UiAction::ShowDisassembly => {
                        state.push_console_output("D: disassembling instructions around $pc...");
                        disp.refresh(&mut state, RefreshPlan::DISAS);
                    }
                    UiAction::ShowRegisters => {
                        state.push_console_output("R: collecting cross-rank registers...");
                        disp.refresh(&mut state, RefreshPlan::REGS);
                    }
                    UiAction::ToggleBreakpoint { file, line } => {
                        let cmd = state.breakpoint_toggle_command(&file, line);
                        disp.exec(&mut state, cmd, None);
                    }
                }
            }
            Some(resp) = resp_rx.recv() => {
                dirty = true;
                match resp {
                    WorkerResponse::Output { echo, result } => {
                        if let Some(e) = echo {
                            state.push_console_output(&e);
                        }
                        match result {
                            Ok(CommandOutcome::Output(text)) => state.push_console_output(&text),
                            Ok(_) => {}
                            Err(e) => state.push_console_output(&format!("error: {e}")),
                        }
                    }
                    WorkerResponse::Snapshot { snap, jump_to_stop, session: s } => {
                        let changed = match (&session, &s) {
                            (Some(a), Some(b)) => !Arc::ptr_eq(a, b),
                            (None, None) => false,
                            _ => true,
                        };
                        if changed {
                            events = s.as_ref().map(|x| x.subscribe_events());
                            session = s;
                        }
                        state.apply_snapshot(snap, jump_to_stop);
                        disp.busy = false;
                        disp.pump(&mut state);
                    }
                    WorkerResponse::Quit(msg) => {
                        quit_msg = Some(msg);
                        break;
                    }
                }
            }
            ev = recv_session_event(&mut events) => {
                dirty = true;
                match ev {
                    Ok(SessionEvent::TargetOutput { line, is_stderr, .. }) => {
                        let prefix = if is_stderr { "stderr| " } else { "stdout| " };
                        state.push_console_output(&format!("{prefix}{line}"));
                    }
                    Ok(SessionEvent::RanksStopped { .. })
                    | Ok(SessionEvent::RanksExited { .. }) => {
                        // Asynchronous stops (e.g. while idle after a `continue` timeout).
                        if !disp.busy {
                            disp.refresh(&mut state, RefreshPlan::FULL);
                        }
                    }
                    Ok(SessionEvent::TraceHit { ranks, bkpt_id, values }) => {
                        state.push_console_output(&format!(
                            "trace#{bkpt_id} {}: {values}",
                            mpidbg_core::format_rank_ranges(&ranks)
                        ));
                    }
                    Ok(SessionEvent::BarrierComplete { bkpt_id, ranks }) => {
                        state.push_console_output(&format!(
                            "Barrierpoint #{bkpt_id} complete: {} held together",
                            mpidbg_core::format_rank_ranges(&ranks)
                        ));
                        disp.refresh(&mut state, RefreshPlan::FULL);
                    }
                    Ok(SessionEvent::FaultAutoFocused { faulting, signal_name }) => {
                        state.push_console_output(&format!(
                            "!! {signal_name} on ranks {} — auto-focused $faulting",
                            mpidbg_core::format_rank_ranges(&faulting)
                        ));
                        disp.refresh(&mut state, RefreshPlan::FULL);
                    }
                    Ok(SessionEvent::NodeDisconnected { ranks, reason }) => {
                        state.push_console_output(&format!(
                            "error: node daemon for ranks {} disconnected: {reason}",
                            mpidbg_core::format_rank_ranges(&ranks)
                        ));
                        disp.refresh(&mut state, RefreshPlan::LIGHT);
                    }
                    Ok(SessionEvent::Notice { message, .. }) => {
                        state.push_console_output(&format!("note: {message}"));
                    }
                    Err(broadcast::error::RecvError::Lagged(_)) => {
                        disp.refresh(&mut state, RefreshPlan::FULL);
                    }
                    Err(broadcast::error::RecvError::Closed) => {
                        events = None;
                    }
                }
            }
            else => break,
        }
    }

    stop_input.store(true, Ordering::Relaxed);
    drop(terminal);
    drop(guard);
    let _ = input_thread.join();
    drop(disp);
    let _ = worker.await;
    // A normal quit leaves the terminal clean; only messages that carry information (e.g. a clean detach) are shown.
    if let Some(msg) =
        quit_msg.filter(|m| !m.is_empty() && m != "Session terminated." && m != "Goodbye.")
    {
        println!("{msg}");
    }
    Ok(())
}

async fn recv_session_event(
    rx: &mut Option<broadcast::Receiver<SessionEvent>>,
) -> std::result::Result<SessionEvent, broadcast::error::RecvError> {
    match rx {
        Some(r) => r.recv().await,
        None => std::future::pending().await,
    }
}

/// `F6` / quit while the engine is blocked waiting on a stop: pause running ranks directly so the
/// pending `wait_until_target_stopped_or_exited` returns promptly.
fn interrupt_out_of_band(session: &Option<Arc<SessionController>>, state: &mut TuiAppState) {
    if let Some(sess) = session.clone() {
        let running = sess.with_psets(|ps| ps.running().clone());
        if !running.is_empty() {
            state.push_console_output(&format!(
                "Interrupting ranks {} …",
                mpidbg_core::format_rank_ranges(&running)
            ));
            tokio::spawn(async move {
                sess.interrupt_ranks(&running).await;
            });
        }
    }
}

#[cfg(test)]
mod tests;
