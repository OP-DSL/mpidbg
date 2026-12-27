//! Frame renderer for the DDT-inspired split-pane layout (`docs/ARCHITECTURE.md` Section 4).
//!
//! Rendering is a pure function of `TuiAppState` (plus recording pane rectangles for mouse
//! hit-testing), so it is exercised headlessly through `ratatui::backend::TestBackend`.

use crate::highlight::highlight_code_line;
use crate::state::{
    build_inline_sparkline, is_non_finite_str, ActivePane, InputMode, TuiAppState,
    SOURCE_GUTTER_WIDTH,
};
use mpidbg_core::format_rank_ranges;
use ratatui::{
    layout::{Constraint, Direction, Layout, Rect},
    style::{Color, Modifier, Style},
    text::{Line, Span},
    widgets::{Block, Borders, Clear, Paragraph},
    Frame,
};
use std::path::Path;

const SPINNER: [char; 10] = ['⠋', '⠙', '⠹', '⠸', '⠼', '⠴', '⠦', '⠧', '⠇', '⠏'];

/// Renders one complete TUI frame and records pane rectangles in `state.layout_rects`.
pub fn draw(frame: &mut Frame<'_>, state: &mut TuiAppState) {
    let area = frame.area();
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1), // title bar
            // rank heatmap + process group tabs (+ heap line with `run --heap`)
            Constraint::Length(
                4 + u16::from(state.heap_view.is_some()) + u16::from(!state.gpu_focus.is_empty()),
            ),
            Constraint::Min(6),    // stack tree | source | locals
            Constraint::Length(8), // console + prompt
            Constraint::Length(1), // key hints
        ])
        .split(area);

    draw_title_bar(frame, state, rows[0]);
    draw_rank_bar(frame, state, rows[1]);

    let panes = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Percentage(28),
            Constraint::Percentage(44),
            Constraint::Percentage(28),
        ])
        .split(rows[2]);
    state.layout_rects.stack_pane = panes[0];
    state.layout_rects.source_pane = panes[1];
    state.layout_rects.locals_pane = panes[2];
    state.layout_rects.console_pane = rows[3];

    draw_stack_tree(frame, state, panes[0]);
    draw_source(frame, state, panes[1]);
    draw_locals(frame, state, panes[2]);
    draw_console(frame, state, rows[3]);
    draw_key_hints(frame, state, rows[4]);
    if state.msgq_view.is_some() {
        draw_msgq_overlay(frame, state, area);
    }
    if state.heap_overlay_view.is_some() {
        draw_heap_overlay(frame, state, area);
    }
    if state.breakpoints_overlay.is_some() {
        draw_breakpoints_overlay(frame, state, area);
    }
    if state.disas_overlay_view.is_some() {
        draw_disas_overlay(frame, state, area);
    }
    if state.regs_overlay_view.is_some() {
        draw_regs_overlay(frame, state, area);
    }
    if state.compare.is_some() {
        draw_compare_overlay(frame, state, area);
    }
}

/// Cross-Process Comparison modal (`WI-025`): histogram over bins, or sortable per-rank table.
fn draw_compare_overlay(frame: &mut Frame<'_>, state: &mut TuiAppState, area: Rect) {
    use crate::compare::{CompareMode, CompareSort};
    let w = area.width.saturating_sub(8).clamp(20, 110);
    let h = area.height.saturating_sub(4).max(6);
    let rect = Rect::new(
        area.x + (area.width - w) / 2,
        area.y + (area.height - h) / 2,
        w,
        h,
    );
    let inner_h = h.saturating_sub(4) as usize; // borders + header line + footer line
    let list = Rect::new(rect.x + 1, rect.y + 2, w.saturating_sub(2), inner_h as u16);
    state.layout_rects.compare_list = list;
    let Some(cv) = state.compare.as_mut() else {
        return;
    };
    if cv.selected < cv.scroll {
        cv.scroll = cv.selected;
    } else if cv.selected >= cv.scroll + inner_h.max(1) {
        cv.scroll = cv.selected + 1 - inner_h.max(1);
    }
    let sel = Style::default().add_modifier(Modifier::REVERSED);
    let hot = Style::default().fg(Color::Red).add_modifier(Modifier::BOLD);
    let max_count = cv
        .bins
        .iter()
        .map(|b| b.ranks.len())
        .max()
        .unwrap_or(1)
        .max(1);
    let bar_w = (w as usize).saturating_sub(48).clamp(8, 40);
    let mut lines: Vec<Line> = Vec::new();
    let (mode_name, count_label) = match cv.mode {
        CompareMode::Histogram => ("histogram", format!("{} bins", cv.bins.len())),
        CompareMode::Table => ("per-rank", format!("{} ranks", cv.rows.len())),
    };
    lines.push(Line::from(Span::styled(
        format!(
            "{}{} · {} ranks · {mode_name} ({count_label})",
            cv.name,
            cv.var_type
                .as_deref()
                .map(|t| format!(" ({t})"))
                .unwrap_or_default(),
            cv.total_ranks
        ),
        Style::default().fg(Color::Cyan),
    )));
    for i in cv.scroll..(cv.scroll + inner_h).min(cv.len()) {
        let (text, special) = match cv.mode {
            CompareMode::Histogram => {
                let b = &cv.bins[i];
                let n = b.ranks.len();
                let bar = "█".repeat(((n * bar_w as u64).div_ceil(max_count)) as usize);
                let mut ranks = format_rank_ranges(&b.ranks);
                if ranks.chars().count() > 24 {
                    ranks = format!("{}…]", ranks.chars().take(22).collect::<String>());
                }
                (
                    format!("{:<24} {:>6}  {:<bw$} {ranks}", b.label, n, bar, bw = bar_w),
                    b.special,
                )
            }
            CompareMode::Table => {
                let r = &cv.rows[i];
                (format!("rank {:>6}  {}", r.rank, r.text), r.special)
            }
        };
        let style = if i == cv.selected {
            sel
        } else if special {
            hot
        } else {
            Style::default()
        };
        lines.push(Line::from(Span::styled(text, style)));
    }
    let sort = if cv.sort == CompareSort::Rank {
        "rank"
    } else {
        "value"
    };
    let title = format!(
        " Cross-Process Comparison · [Esc] close [Tab] histogram/table [s] sort ({sort}) [Enter/click] focus ranks "
    );
    frame.render_widget(Clear, rect);
    frame.render_widget(
        Paragraph::new(lines).block(
            Block::default()
                .title(title)
                .borders(Borders::ALL)
                .border_style(
                    Style::default()
                        .fg(Color::Cyan)
                        .add_modifier(Modifier::BOLD),
                ),
        ),
        rect,
    );
}

/// `B` / `F7`: Interactive Breakpoints, Watchpoints, Barrierpoints & Tracepoints overlay.
fn draw_breakpoints_overlay(frame: &mut Frame<'_>, state: &mut TuiAppState, area: Rect) {
    use mpidbg_protocol::{BreakKind, WatchAccess};
    let w = area.width.saturating_sub(6).clamp(24, 110);
    let h = area.height.saturating_sub(4).max(6);
    let rect = Rect::new(
        area.x + (area.width - w) / 2,
        area.y + (area.height - h) / 2,
        w,
        h,
    );
    let inner_h = h.saturating_sub(2) as usize;
    let Some(ov) = state.breakpoints_overlay.as_mut() else {
        return;
    };
    if ov.selected < ov.scroll {
        ov.scroll = ov.selected;
    } else if ov.selected >= ov.scroll + inner_h.max(1) {
        ov.scroll = ov.selected + 1 - inner_h.max(1);
    }
    let sel_style = Style::default().add_modifier(Modifier::REVERSED);
    let lines: Vec<Line> = if state.breakpoints.is_empty() {
        vec![Line::from(Span::styled(
            "(no breakpoints or watchpoints set — press [a] to add break or [w] to add watch)",
            Style::default().fg(Color::DarkGray),
        ))]
    } else {
        state
            .breakpoints
            .iter()
            .enumerate()
            .skip(ov.scroll)
            .take(inner_h)
            .map(|(i, bp)| {
                let kind = match &bp.kind {
                    BreakKind::Stop => "break",
                    BreakKind::Barrier => "barrier",
                    BreakKind::Trace { .. } => "trace",
                    BreakKind::Watch {
                        access: WatchAccess::Write,
                    } => "watch",
                    BreakKind::Watch {
                        access: WatchAccess::Read,
                    } => "rwatch",
                    BreakKind::Watch {
                        access: WatchAccess::Access,
                    } => "awatch",
                };
                let temp = if bp.temporary { " [temp]" } else { "" };
                let cond = bp
                    .condition
                    .as_deref()
                    .map(|c| format!("  if {c}"))
                    .unwrap_or_default();
                let extra = match &bp.kind {
                    BreakKind::Trace { exprs } if !exprs.is_empty() => {
                        format!("  [{}]", exprs.join(", "))
                    }
                    _ => String::new(),
                };
                let text = format!(
                    "#{:<3} {kind:<7}{temp}  {}{extra}{cond}",
                    bp.id, bp.location
                );
                let style = if i == ov.selected {
                    sel_style
                } else {
                    Style::default()
                };
                Line::from(Span::styled(text, style))
            })
            .collect()
    };
    frame.render_widget(Clear, rect);
    frame.render_widget(
        Paragraph::new(lines).block(
            Block::default()
                .title(" B/F7 · Breakpoints & Watchpoints · [Esc] close [Enter] jump [d] delete [a] break [w] watch ")
                .borders(Borders::ALL)
                .border_style(
                    Style::default()
                        .fg(Color::Cyan)
                        .add_modifier(Modifier::BOLD),
                ),
        ),
        rect,
    );
}

/// `D`: Disassembly around `$pc` overlay.
fn draw_disas_overlay(frame: &mut Frame<'_>, state: &TuiAppState, area: Rect) {
    let Some(view) = &state.disas_overlay_view else {
        return;
    };
    let w = area.width.saturating_sub(4).max(24);
    let h = area.height.saturating_sub(4).max(6);
    let rect = Rect::new(
        area.x + (area.width - w) / 2,
        area.y + (area.height - h) / 2,
        w,
        h,
    );
    let lines: Vec<Line> = view
        .lines
        .iter()
        .skip(state.disas_overlay_scroll)
        .take(h.saturating_sub(2) as usize)
        .map(|l| {
            let t = l.trim_start();
            let style = if t.starts_with("=>") {
                Style::default()
                    .fg(Color::Yellow)
                    .add_modifier(Modifier::BOLD)
            } else if t.starts_with('[') && t.ends_with(':') {
                Style::default()
                    .fg(Color::Cyan)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default()
            };
            Line::from(Span::styled(l.clone(), style))
        })
        .collect();
    frame.render_widget(Clear, rect);
    frame.render_widget(
        Paragraph::new(lines).block(
            Block::default()
                .title(" D · Disassembly around $pc · [Esc] close [r] refresh [↑↓] scroll ")
                .borders(Borders::ALL)
                .border_style(
                    Style::default()
                        .fg(Color::Cyan)
                        .add_modifier(Modifier::BOLD),
                ),
        ),
        rect,
    );
}

/// `R`: Cross-rank Registers overlay.
fn draw_regs_overlay(frame: &mut Frame<'_>, state: &TuiAppState, area: Rect) {
    let Some(view) = &state.regs_overlay_view else {
        return;
    };
    let w = area.width.saturating_sub(4).max(24);
    let h = area.height.saturating_sub(4).max(6);
    let rect = Rect::new(
        area.x + (area.width - w) / 2,
        area.y + (area.height - h) / 2,
        w,
        h,
    );
    let lines: Vec<Line> = view
        .lines
        .iter()
        .skip(state.regs_overlay_scroll)
        .take(h.saturating_sub(2) as usize)
        .map(|l| {
            let style = if l.contains("(differs)") {
                Style::default()
                    .fg(Color::Yellow)
                    .add_modifier(Modifier::BOLD)
            } else if l.starts_with("    [") {
                Style::default().fg(Color::Cyan)
            } else {
                Style::default()
            };
            Line::from(Span::styled(l.clone(), style))
        })
        .collect();
    frame.render_widget(Clear, rect);
    frame.render_widget(
        Paragraph::new(lines).block(
            Block::default()
                .title(" R · Registers (cross-rank) · [Esc] close [r] refresh [↑↓] scroll ")
                .borders(Borders::ALL)
                .border_style(
                    Style::default()
                        .fg(Color::Cyan)
                        .add_modifier(Modifier::BOLD),
                ),
        ),
        rect,
    );
}

/// `H` / `F9`: Memory / Heap usage, allocation sites, and GPU memory overlay.
fn draw_heap_overlay(frame: &mut Frame<'_>, state: &TuiAppState, area: Rect) {
    let Some(view) = &state.heap_overlay_view else {
        return;
    };
    let w = area.width.saturating_sub(4).max(20);
    let h = area.height.saturating_sub(4).max(6);
    let rect = Rect::new(
        area.x + (area.width - w) / 2,
        area.y + (area.height - h) / 2,
        w,
        h,
    );
    let lines: Vec<Line> = view
        .lines
        .iter()
        .skip(state.heap_overlay_scroll)
        .take(h.saturating_sub(2) as usize)
        .map(|l| {
            let style = if l.contains("LEAK") || l.contains("anomaly") {
                Style::default().fg(Color::Red).add_modifier(Modifier::BOLD)
            } else if l.starts_with("Heap") || l.starts_with("GPU") || l.starts_with("Top ") {
                Style::default()
                    .fg(Color::Cyan)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default()
            };
            Line::from(Span::styled(l.clone(), style))
        })
        .collect();
    frame.render_widget(Clear, rect);
    frame.render_widget(
        Paragraph::new(lines).block(
            Block::default()
                .title(" H/F9 · Memory / Heap & GPU Summary · [Esc] close [r] refresh [↑↓] scroll ")
                .borders(Borders::ALL)
                .border_style(
                    Style::default()
                        .fg(Color::Cyan)
                        .add_modifier(Modifier::BOLD),
                ),
        ),
        rect,
    );
}

/// `F8`: MPI Message Queues & Deadlock Cycle overlay (`WI-011`).
fn draw_msgq_overlay(frame: &mut Frame<'_>, state: &TuiAppState, area: Rect) {
    let Some(view) = &state.msgq_view else { return };
    let w = area.width.saturating_sub(4).max(20);
    let h = area.height.saturating_sub(4).max(6);
    let rect = Rect::new(
        area.x + (area.width - w) / 2,
        area.y + (area.height - h) / 2,
        w,
        h,
    );
    let bad = Style::default().fg(Color::Red).add_modifier(Modifier::BOLD);
    let lines: Vec<Line> = view
        .lines
        .iter()
        .skip(state.msgq_scroll)
        .take(h.saturating_sub(2) as usize)
        .map(|l| {
            let rank_of = l
                .strip_prefix("rank ")
                .and_then(|r| r.split(':').next())
                .and_then(|r| r.parse::<u32>().ok());
            let style = if l.starts_with("DEADLOCK")
                || l.starts_with("cycle #")
                || l.contains(" waits on ")
                || rank_of.is_some_and(|r| view.deadlocked.contains(r))
            {
                bad
            } else if l.starts_with("No deadlock") {
                Style::default()
                    .fg(Color::Green)
                    .add_modifier(Modifier::BOLD)
            } else if l.contains("unexpected") {
                Style::default().fg(Color::Yellow)
            } else if l.starts_with("Message queues") || l.starts_with("note") {
                Style::default().fg(Color::Cyan)
            } else {
                Style::default()
            };
            Line::from(Span::styled(l.clone(), style))
        })
        .collect();
    let border = if view.deadlocked.is_empty() {
        Color::Green
    } else {
        Color::Red
    };
    let title = format!(
        " F8 · MPI Message Queues & Deadlock Cycle — {} · [Esc] close [r] refresh [↑↓] scroll ",
        view.summary
    );
    frame.render_widget(Clear, rect);
    frame.render_widget(
        Paragraph::new(lines).block(
            Block::default()
                .title(title)
                .borders(Borders::ALL)
                .border_style(Style::default().fg(border).add_modifier(Modifier::BOLD)),
        ),
        rect,
    );
}

fn pane_block(title: String, active: bool) -> Block<'static> {
    let border_style = if active {
        Style::default()
            .fg(Color::Cyan)
            .add_modifier(Modifier::BOLD)
    } else {
        Style::default().fg(Color::DarkGray)
    };
    Block::default()
        .title(title)
        .borders(Borders::ALL)
        .border_style(border_style)
}

fn draw_title_bar(frame: &mut Frame<'_>, state: &TuiAppState, area: Rect) {
    let session = if state.world_size == 0 {
        "no session (`:run mpirun -np N ./app` or `:attach <jobid>`)".to_string()
    } else {
        format!(
            "{} ranks / {} node{}",
            state.world_size,
            state.num_nodes,
            if state.num_nodes == 1 { "" } else { "s" }
        )
    };
    let focus_stopped = (&state.focused_ranks & &state.stopped_ranks).len();
    let focus_running = (&state.focused_ranks & &state.running_ranks).len();
    let mut spans = vec![
        Span::styled(
            format!(" {} ", state.title),
            Style::default().add_modifier(Modifier::BOLD),
        ),
        Span::raw(format!("─ {session} ─ Focus: ")),
        Span::styled(
            state.focused_name.clone(),
            Style::default().add_modifier(Modifier::BOLD),
        ),
        Span::raw(format!(
            " [{focus_stopped} stopped, {focus_running} running"
        )),
    ];
    let faulting = state.faulting_ranks.len();
    if faulting > 0 {
        spans.push(Span::styled(
            format!(", {faulting} faulting"),
            Style::default()
                .fg(Color::LightRed)
                .add_modifier(Modifier::BOLD),
        ));
    }
    spans.push(Span::raw("] "));
    if let Some(cmd) = &state.busy {
        spans.push(Span::styled(
            format!(" {} {cmd} ", SPINNER[state.spinner_tick % SPINNER.len()]),
            Style::default().fg(Color::Yellow),
        ));
    }
    frame.render_widget(
        Paragraph::new(Line::from(spans)).style(Style::default().bg(Color::Blue).fg(Color::White)),
        area,
    );
}

const CELL_FAULT: u8 = 1;
const CELL_STOPPED: u8 = 2;
const CELL_RUNNING: u8 = 4;
const CELL_EXITED: u8 = 8;
const CELL_FOCUS: u8 = 16;

/// Bins `world_size` ranks into `cells` heatmap cells with one sequential pass over each state
/// bitmap (O(ranks), no per-rank random lookups). Worst state wins within a cell:
/// faulting > stopped > running > exited.
pub fn rank_heatmap_cells(state: &TuiAppState, cells: usize) -> Vec<(char, Color, bool)> {
    let ws = state.world_size.max(1) as u64;
    let cells = cells.max(1);
    let mut flags = vec![0u8; cells];
    let cell_of = |r: u32| ((r as u64 * cells as u64) / ws).min(cells as u64 - 1) as usize;
    let live_stop = state
        .stopped_ranks
        .difference(&state.exited_ranks)
        .difference(&state.faulting_ranks);
    let live_run = state
        .running_ranks
        .difference(&state.exited_ranks)
        .difference(&state.faulting_ranks)
        .difference(&live_stop);
    for (set, bit) in [
        (&state.faulting_ranks, CELL_FAULT),
        (&live_stop, CELL_STOPPED),
        (&live_run, CELL_RUNNING),
        (&state.exited_ranks, CELL_EXITED),
    ] {
        for r in set.iter().take_while(|&r| (r as u64) < ws) {
            flags[cell_of(r)] |= bit;
        }
    }
    if state.focused_ranks.is_empty() {
        flags.iter_mut().for_each(|f| *f |= CELL_FOCUS);
    } else {
        for r in state.focused_ranks.iter().take_while(|&r| (r as u64) < ws) {
            flags[cell_of(r)] |= CELL_FOCUS;
        }
    }
    flags
        .into_iter()
        .map(|f| {
            let (ch, color) = if f & CELL_FAULT != 0 {
                ('█', Color::LightRed)
            } else if f & CELL_STOPPED != 0 {
                ('█', Color::Yellow)
            } else if f & CELL_RUNNING != 0 {
                ('░', Color::Green)
            } else if f & CELL_EXITED != 0 {
                ('·', Color::DarkGray)
            } else {
                (' ', Color::DarkGray)
            };
            (ch, color, f & CELL_FOCUS != 0)
        })
        .collect()
}

fn draw_rank_bar(frame: &mut Frame<'_>, state: &mut TuiAppState, area: Rect) {
    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(Color::DarkGray));
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.height == 0 || inner.width < 12 {
        state.layout_rects.top_bar = area;
        return;
    }

    // Line 1: rank heatmap `Ranks: 0[██████░░]15`
    let mut heat: Vec<Span<'static>> = vec![Span::raw("Ranks: ")];
    if state.world_size == 0 {
        heat.push(Span::styled("(none)", Style::default().fg(Color::DarkGray)));
    } else {
        let last = state.world_size - 1;
        let lo_label = "0[".to_string();
        let hi_label = format!("]{last}");
        let fixed = 7 + lo_label.chars().count() + hi_label.chars().count();
        let cells = (inner.width as usize).saturating_sub(fixed + 1).max(1);
        let cells = cells.min(state.world_size as usize);
        heat.push(Span::raw(lo_label));
        for (ch, color, in_focus) in rank_heatmap_cells(state, cells) {
            let mut st = Style::default().fg(color);
            if !in_focus {
                st = st.add_modifier(Modifier::DIM);
            }
            heat.push(Span::styled(ch.to_string(), st));
        }
        heat.push(Span::raw(hi_label));
    }

    // Line 2: Process Group tabs (clickable)
    let mut tabs: Vec<Span<'static>> = vec![Span::raw("Groups: ")];
    let mut x = inner.x + 8;
    let mut tab_rects = Vec::new();
    for (name, set) in &state.pset_groups {
        let focused = *name == state.focused_name;
        let label = format!(
            "[{}{}({})]",
            if focused { "*" } else { "" },
            name,
            set.len()
        );
        let w = label.chars().count() as u16;
        if x + w > inner.x + inner.width {
            break;
        }
        tab_rects.push((Rect::new(x, inner.y + 1, w, 1), name.clone()));
        let st = if focused {
            Style::default()
                .fg(Color::Black)
                .bg(Color::Cyan)
                .add_modifier(Modifier::BOLD)
        } else if name == "$faulting" && !set.is_empty() {
            Style::default().fg(Color::LightRed)
        } else {
            Style::default()
        };
        tabs.push(Span::styled(label, st));
        tabs.push(Span::raw(" "));
        x += w + 1;
    }
    state.layout_rects.top_bar = area;
    state.layout_rects.group_tabs = tab_rects;

    let mut bar_lines = vec![Line::from(heat), Line::from(tabs)];
    if let Some(hv) = &state.heap_view {
        let leak = !hv.anomalies.is_empty();
        let mut spans = vec![
            Span::raw("Heap:   "),
            Span::styled(
                hv.spark.clone(),
                Style::default().fg(if leak { Color::LightRed } else { Color::Green }),
            ),
            Span::styled(
                format!("  {}", hv.summary),
                Style::default().fg(Color::DarkGray),
            ),
        ];
        if leak {
            spans.push(Span::styled(
                format!("  LEAK? {}", format_rank_ranges(&hv.anomalies)),
                Style::default()
                    .fg(Color::LightRed)
                    .add_modifier(Modifier::BOLD),
            ));
        }
        bar_lines.push(Line::from(spans));
    }
    if !state.gpu_focus.is_empty() {
        let mut spans = vec![Span::styled(
            "GPU:    ",
            Style::default().fg(Color::Magenta),
        )];
        for (i, (rs, line)) in state.gpu_focus.iter().enumerate() {
            if i > 0 {
                spans.push(Span::styled(" │ ", Style::default().fg(Color::DarkGray)));
            }
            spans.push(Span::styled(
                format!("{} ", format_rank_ranges(rs)),
                Style::default()
                    .fg(Color::Yellow)
                    .add_modifier(Modifier::BOLD),
            ));
            spans.push(Span::raw(line.clone()));
        }
        bar_lines.push(Line::from(spans));
    }
    frame.render_widget(Paragraph::new(bar_lines), inner);
}

fn draw_stack_tree(frame: &mut Frame<'_>, state: &mut TuiAppState, area: Rect) {
    let active = state.active_pane == ActivePane::StackTree;
    let block = pane_block(" Parallel Stack Tree ".into(), active);
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.height == 0 {
        return;
    }
    if state.visible_tree_rows.is_empty() {
        let msg = if state.world_size == 0 {
            "(no session)"
        } else {
            "(no stopped ranks — F6 to pause)"
        };
        frame.render_widget(
            Paragraph::new(Span::styled(msg, Style::default().fg(Color::DarkGray))),
            inner,
        );
        return;
    }

    state.ensure_stack_selection_visible(inner.height as usize);
    let nodes = state.stack_tree.nodes();
    let file_labels = state.stack_tree.disambiguated_file_labels();
    let mut lines = Vec::with_capacity(inner.height as usize);
    for (idx, row) in state
        .visible_tree_rows
        .iter()
        .enumerate()
        .skip(state.stack_scroll)
        .take(inner.height as usize)
    {
        let Some(node) = nodes.get(row.node_id) else {
            continue;
        };
        let glyph = if row.has_children {
            if row.is_collapsed {
                "▶ "
            } else {
                "▼ "
            }
        } else {
            "─►"
        };
        // ★ marks a minority divergent branch (fewer than half of its parent's ranks).
        let parent_len = state
            .tree_parents
            .get(row.node_id)
            .copied()
            .flatten()
            .and_then(|p| nodes.get(p))
            .map(|p| p.ranks.len());
        let outlier = parent_len.is_some_and(|pl| node.ranks.len() * 2 < pl);
        let selected = idx == state.selected_tree_idx;

        let mut spans = vec![
            Span::raw("  ".repeat(row.depth)),
            Span::styled(glyph, Style::default().fg(Color::DarkGray)),
            Span::raw(" "),
            Span::styled(
                node.key.func.clone(),
                Style::default().add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                if node.threads > node.ranks.len() {
                    format!(
                        " {} ({} ranks, {} thr)",
                        state
                            .tree_rank_labels
                            .get(row.node_id)
                            .map(String::as_str)
                            .unwrap_or("[]"),
                        node.ranks.len(),
                        node.threads
                    )
                } else {
                    format!(
                        " {} ({})",
                        state
                            .tree_rank_labels
                            .get(row.node_id)
                            .map(String::as_str)
                            .unwrap_or("[]"),
                        node.ranks.len()
                    )
                },
                Style::default().fg(Color::Cyan),
            ),
        ];
        if !node.stopped_here.is_empty() {
            spans.push(Span::styled(" ●", Style::default().fg(Color::Yellow)));
        }
        if outlier {
            spans.push(Span::styled(" ★", Style::default().fg(Color::LightRed)));
        }
        if let (Some(f), Some(ln)) = (&node.key.file, node.primary_line()) {
            let short = file_labels
                .get(f)
                .map(String::as_str)
                .unwrap_or_else(|| f.rsplit('/').next().unwrap_or(f));
            spans.push(Span::styled(
                format!(" {short}:{ln}"),
                Style::default().fg(Color::DarkGray),
            ));
        }
        let mut line = Line::from(spans);
        if selected {
            line = line.style(if active {
                Style::default().bg(Color::Cyan).fg(Color::Black)
            } else {
                Style::default().add_modifier(Modifier::REVERSED)
            });
        }
        lines.push(line);
    }
    frame.render_widget(Paragraph::new(lines), inner);
}

fn draw_source(frame: &mut Frame<'_>, state: &mut TuiAppState, area: Rect) {
    let active = state.active_pane == ActivePane::Source;
    state.last_source_height = area.height;
    let title = if state.current_file_key.is_some() {
        source_title(
            &state.current_display_file,
            state.cursor_line,
            area.width.saturating_sub(2) as usize,
        )
    } else {
        " Source ".to_string()
    };
    let block = pane_block(title, active);
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.height == 0 {
        return;
    }

    let Some(key) = state.current_file_key.clone() else {
        frame.render_widget(
            Paragraph::new(Span::styled(
                "(no source — select a stack frame)",
                Style::default().fg(Color::DarkGray),
            )),
            inner,
        );
        return;
    };
    let Some(total) = state.current_source_lines().map(|l| l.len() as u32) else {
        frame.render_widget(
            Paragraph::new(Span::styled(
                format!("(source unavailable: {})", state.current_display_file),
                Style::default().fg(Color::DarkGray),
            )),
            inner,
        );
        return;
    };

    // Keep the cursor inside the viewport for the actual pane height.
    let vh = inner.height as u32;
    if state.cursor_line < state.scroll_top_line {
        state.scroll_top_line = state.cursor_line.max(1);
    } else if state.cursor_line >= state.scroll_top_line + vh {
        state.scroll_top_line = state.cursor_line + 1 - vh;
    }

    let ext = Path::new(&state.current_display_file)
        .extension()
        .map(|e| e.to_string_lossy().into_owned())
        .unwrap_or_default();
    let empty_counts = Default::default();
    let stopped = state
        .stopped_counts_by_file
        .get(&key)
        .unwrap_or(&empty_counts);
    let empty_set = Default::default();
    let bps = state.breakpoints_by_file.get(&key).unwrap_or(&empty_set);
    let faulting = state.faulting_lines_by_file.get(&key).unwrap_or(&empty_set);

    let src_lines = state.current_source_lines().expect("checked above");
    let mut lines = Vec::with_capacity(inner.height as usize);
    let code_width = inner.width.saturating_sub(SOURCE_GUTTER_WIDTH) as usize;
    for ln in state.scroll_top_line..(state.scroll_top_line + vh).min(total + 1) {
        let code = &src_lines[(ln - 1) as usize];
        let bp = if bps.contains(&ln) {
            Span::styled("●", Style::default().fg(Color::LightRed))
        } else {
            Span::raw(" ")
        };
        let badge = match stopped.get(&ln) {
            Some(cnt) => {
                let color = if faulting.contains(&ln) {
                    Color::LightRed
                } else {
                    Color::Yellow
                };
                Span::styled(
                    format!("►{cnt:<3}"),
                    Style::default().fg(color).add_modifier(Modifier::BOLD),
                )
            }
            None => Span::raw("    "),
        };
        let num_style = if stopped.contains_key(&ln) {
            Style::default().fg(Color::Yellow)
        } else {
            Style::default().fg(Color::DarkGray)
        };
        let mut spans = vec![bp, badge, Span::styled(format!("{ln:>5} "), num_style)];
        // Truncate long lines on char boundaries before highlighting (cheap at 60 FPS).
        let shown: String = code.chars().take(code_width).collect();
        spans.extend(highlight_code_line(&shown, &ext));
        let mut line = Line::from(spans);
        if ln == state.cursor_line {
            line = line.style(if active {
                Style::default().bg(Color::DarkGray)
            } else {
                Style::default().add_modifier(Modifier::UNDERLINED)
            });
        }
        lines.push(line);
    }
    frame.render_widget(Paragraph::new(lines), inner);
}

/// ` Source: <path>:<line> `, left-ellipsizing the path (`…/dir/file.c:42`) so the file name and
/// current line stay visible for deep cluster paths in narrow panes.
pub fn source_title(path: &str, line: u32, max_width: usize) -> String {
    let full = format!(" Source: {path}:{line} ");
    if full.chars().count() <= max_width {
        return full;
    }
    let fixed = format!(" Source: …:{line} ").chars().count();
    let keep = max_width.saturating_sub(fixed);
    let tail: String = {
        let chars: Vec<char> = path.chars().collect();
        chars[chars.len().saturating_sub(keep)..].iter().collect()
    };
    format!(" Source: …{tail}:{line} ")
}

fn draw_locals(frame: &mut Frame<'_>, state: &mut TuiAppState, area: Rect) {
    let active = state.active_pane == ActivePane::Locals;
    let title = if state.focused_ranks.is_empty() {
        " Locals & Sparklines ".to_string()
    } else {
        format!(" Locals {} ", format_rank_ranges(&state.focused_ranks))
    };
    let block = pane_block(title, active);
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.height == 0 {
        return;
    }

    let locals = state.focused_locals();
    if locals.is_empty() {
        frame.render_widget(
            Paragraph::new(Span::styled(
                "(no locals for focused stopped ranks)",
                Style::default().fg(Color::DarkGray),
            )),
            inner,
        );
        return;
    }

    let spark_w = (inner.width as usize).saturating_sub(4).clamp(4, 32);
    let mut lines: Vec<Line<'static>> = Vec::new();
    let mut first_line_of_selected = 0usize;
    for (vi, cv) in locals.iter().enumerate() {
        let selected = vi == state.selected_local_idx;
        if selected {
            first_line_of_selected = lines.len();
        }
        let name_style = if cv.is_arg {
            Style::default()
                .fg(Color::LightBlue)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().add_modifier(Modifier::BOLD)
        };
        let mut head = if cv.buckets.len() == 1 {
            let (rs, val) = &cv.buckets[0];
            let vstyle = if is_non_finite_str(val) {
                Style::default()
                    .fg(Color::LightRed)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default()
            };
            let mut spans = vec![
                Span::styled(cv.name.clone(), name_style),
                Span::raw(" = "),
                Span::styled(val.clone(), vstyle),
            ];
            if rs.len() > 1 {
                spans.push(Span::styled(
                    format!(" {}", format_rank_ranges(rs)),
                    Style::default().fg(Color::DarkGray),
                ));
            }
            Line::from(spans)
        } else {
            let mut spans = vec![Span::styled(cv.name.clone(), name_style), Span::raw(" ")];
            match state.local_stats.get(&cv.name) {
                Some(ls) => {
                    let has_nan = !ls.summary.nan.is_empty() || !ls.summary.inf.is_empty();
                    let spark: String = ls.spark.chars().take(spark_w).collect();
                    spans.push(Span::styled(
                        spark,
                        Style::default().fg(if has_nan {
                            Color::LightRed
                        } else {
                            Color::Green
                        }),
                    ));
                }
                None => match build_inline_sparkline(&cv.buckets, &state.focused_ranks, spark_w) {
                    Some((spark, has_nan)) => spans.push(Span::styled(
                        spark,
                        Style::default().fg(if has_nan {
                            Color::LightRed
                        } else {
                            Color::Green
                        }),
                    )),
                    None => spans.push(Span::styled(
                        format!("({} distinct values)", cv.buckets.len()),
                        Style::default().fg(Color::Yellow),
                    )),
                },
            }
            Line::from(spans)
        };
        if selected {
            head = head.style(if active {
                Style::default().bg(Color::Cyan).fg(Color::Black)
            } else {
                Style::default().add_modifier(Modifier::REVERSED)
            });
        }
        lines.push(head);

        if let Some(ls) = state.local_stats.get(&cv.name) {
            let s = &ls.summary;
            if let (Some((mn, mnr)), Some((mx, mxr))) = (s.min, s.max) {
                lines.push(Line::styled(
                    format!(
                        "  min={mn:.3e} (r{mnr}) max={mx:.3e} (r{mxr}) μ={:.3e}",
                        s.mean
                    ),
                    Style::default().fg(Color::DarkGray),
                ));
            }
            let outl = s.outliers();
            if !outl.is_empty() {
                let tag = if !s.nan.is_empty() {
                    "NaN!"
                } else if !s.inf.is_empty() {
                    "Inf!"
                } else {
                    "outl"
                };
                lines.push(Line::from(vec![
                    Span::styled(
                        format!("  {tag} {}", format_rank_ranges(&outl)),
                        Style::default()
                            .fg(Color::LightRed)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(
                        "  [o] focus $outliers",
                        Style::default().fg(Color::DarkGray),
                    ),
                ]));
            }
        }
        if cv.buckets.len() > 1 {
            const MAX_BUCKETS: usize = 4;
            for (rs, val) in cv.buckets.iter().take(MAX_BUCKETS) {
                let vstyle = if is_non_finite_str(val) {
                    Style::default()
                        .fg(Color::LightRed)
                        .add_modifier(Modifier::BOLD)
                } else {
                    Style::default()
                };
                lines.push(Line::from(vec![
                    Span::styled(
                        format!("  {}: ", format_rank_ranges(rs)),
                        Style::default().fg(Color::Cyan),
                    ),
                    Span::styled(val.clone(), vstyle),
                ]));
            }
            if cv.buckets.len() > MAX_BUCKETS {
                lines.push(Line::styled(
                    format!("  … {} more", cv.buckets.len() - MAX_BUCKETS),
                    Style::default().fg(Color::DarkGray),
                ));
            }
        }
    }

    let h = inner.height as usize;
    if first_line_of_selected < state.locals_scroll {
        state.locals_scroll = first_line_of_selected;
    } else if first_line_of_selected >= state.locals_scroll + h {
        state.locals_scroll = first_line_of_selected + 1 - h;
    }
    let visible: Vec<Line<'static>> = lines
        .into_iter()
        .skip(state.locals_scroll)
        .take(h)
        .collect();
    frame.render_widget(Paragraph::new(visible), inner);
}

fn draw_console(frame: &mut Frame<'_>, state: &TuiAppState, area: Rect) {
    let active = state.active_pane == ActivePane::Console;
    let block = pane_block(" Console ".into(), active);
    let inner = block.inner(area);
    frame.render_widget(block, area);
    if inner.height == 0 {
        return;
    }
    let out_h = inner.height.saturating_sub(1) as usize;
    let start = state.console_lines.len().saturating_sub(out_h);
    let mut lines: Vec<Line<'_>> = state
        .console_lines
        .iter()
        .skip(start)
        .map(|l| {
            if l.starts_with("error:") {
                Line::styled(l.as_str(), Style::default().fg(Color::LightRed))
            } else if l.starts_with("dbg(") {
                Line::styled(l.as_str(), Style::default().fg(Color::Cyan))
            } else {
                Line::raw(l.as_str())
            }
        })
        .collect();
    while lines.len() < out_h {
        lines.insert(0, Line::raw(""));
    }

    let prompt_line = if state.input_mode == InputMode::CommandInput {
        Line::from(vec![
            Span::styled(
                state.prompt.clone(),
                Style::default()
                    .fg(Color::Cyan)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::raw(state.cmd_input.clone()),
            Span::styled("█", Style::default().fg(Color::Cyan)),
        ])
    } else {
        Line::from(vec![
            Span::styled(state.prompt.clone(), Style::default().fg(Color::DarkGray)),
            Span::styled(
                "(press : to type a command)",
                Style::default().fg(Color::DarkGray),
            ),
        ])
    };
    lines.push(prompt_line);
    frame.render_widget(Paragraph::new(lines), inner);
}

/// Bottom key-hint bar; every `[key] Label` is also a mouse button (a click acts as the key press).
/// Labels show the first key bound to each action, so they follow the user's `keys.conf`.
fn draw_key_hints(frame: &mut Frame<'_>, state: &mut TuiAppState, area: Rect) {
    use crate::keymap::Action;
    let key = Style::default().fg(Color::Black).bg(Color::Gray);
    let mut spans = Vec::new();
    let mut buttons = Vec::new();
    let mut x = area.x;
    let enter = ("Enter".to_string(), "Focus/Break", "enter");
    let mut items: Vec<(String, &str, &str)> = Vec::new();
    for a in [
        Action::Continue,
        Action::Interrupt,
        Action::Next,
        Action::Step,
        Action::Finish,
        Action::MsgQueues,
        Action::PaneNext,
    ] {
        items.push((state.keymap.primary_label(a), a.label(), a.name()));
    }
    items.push(enter);
    for a in [
        Action::Outliers,
        Action::Compare,
        Action::Command,
        Action::Quit,
    ] {
        items.push((state.keymap.primary_label(a), a.label(), a.name()));
    }
    for (k, label, name) in items {
        let k_txt = format!("[{k}]");
        let l_txt = format!(" {label}  ");
        let w = (k_txt.chars().count() + l_txt.chars().count()) as u16;
        // Clickable region excludes the 2 trailing spaces.
        let hit = w
            .saturating_sub(2)
            .min((area.x + area.width).saturating_sub(x));
        buttons.push((
            Rect {
                x,
                y: area.y,
                width: hit,
                height: 1,
            },
            name.to_string(),
        ));
        x = x.saturating_add(w);
        spans.push(Span::styled(k_txt, key));
        spans.push(Span::raw(l_txt));
    }
    state.layout_rects.hint_buttons = buttons;
    frame.render_widget(Paragraph::new(Line::from(spans)), area);
}
