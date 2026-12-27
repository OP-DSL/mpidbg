//! Headless `TestBackend` regression suite for the WI-009 split-pane TUI.

use super::*;
use crate::highlight::highlight_code_line;
use crate::state::{build_inline_sparkline, ActivePane, InputMode, SOURCE_GUTTER_WIDTH};
use crossterm::event::{KeyCode, KeyEvent, KeyModifiers, MouseButton, MouseEvent, MouseEventKind};
use mpidbg_coord::CollapsedVar;
use mpidbg_core::ParallelStackTree;
use mpidbg_protocol::{BreakSpec, RankSet, StackFrameWire};
use ratatui::{backend::TestBackend, buffer::Buffer, layout::Rect, Terminal};
use std::collections::HashMap;
use std::time::Instant;

fn fr(level: u32, func: &str, file: Option<&str>, line: Option<u32>) -> StackFrameWire {
    StackFrameWire {
        level,
        addr: 0x400000 + level as u64 * 0x10,
        func: func.into(),
        file: file.map(|f| f.to_string()),
        fullname: file.map(|f| format!("/src/{f}")),
        line,
    }
}

fn outliers() -> RankSet {
    let mut s = RankSet::singleton(7);
    s.insert(12);
    s
}

fn majority(world: u32) -> RankSet {
    RankSet::from_range(0, world - 1).difference(&outliers())
}

fn synthetic_source(n: usize, tag: &str) -> String {
    (1..=n)
        .map(|i| match i {
            141 => "    resid = norm2(du); // residual".to_string(),
            145 => "    MPI_Allreduce(&r, &g, 1, MPI_DOUBLE, MPI_MAX, comm);".to_string(),
            88 => "  call precondition_kernel(du) ! Fortran-style".to_string(),
            _ => format!("    int {tag}_{i} = {i};"),
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// 16 ranks: 14 stopped in `timestep` at solver.c:145, ranks 7 & 12 diverged into
/// `precondition` at precond.c:88 (with a NaN residual).
fn synthetic_snapshot(world: u32) -> SessionSnapshot {
    let maj = majority(world);
    let out = outliers();
    let mut tree = ParallelStackTree::new();
    tree.insert_trace(
        &maj,
        &[
            fr(0, "timestep", Some("solver.c"), Some(145)),
            fr(1, "main", Some("solver.c"), Some(40)),
        ],
    );
    tree.insert_trace(
        &out,
        &[
            fr(0, "precondition", Some("precond.c"), Some(88)),
            fr(1, "timestep", Some("solver.c"), Some(143)),
            fr(2, "main", Some("solver.c"), Some(40)),
        ],
    );
    tree.finalize_order();

    let mut frames = HashMap::new();
    for r in maj.iter() {
        frames.insert(r, fr(0, "timestep", Some("solver.c"), Some(145)));
    }
    for r in out.iter() {
        frames.insert(r, fr(0, "precondition", Some("precond.c"), Some(88)));
    }

    let all = RankSet::from_range(0, world - 1);
    SessionSnapshot {
        world_size: world,
        num_nodes: 2,
        focused_name: "$all".into(),
        focused: all.clone(),
        stopped: all.clone(),
        running: RankSet::empty(),
        faulting: RankSet::empty(),
        exited: RankSet::empty(),
        groups: vec![
            ("$all".into(), all.clone()),
            ("$stopped".into(), all.clone()),
            ("$running".into(), RankSet::empty()),
            ("$faulting".into(), RankSet::empty()),
            ("$outliers".into(), out.clone()),
        ],
        frames,
        breakpoints: vec![BreakSpec {
            id: 1,
            location: "solver.c:141".into(),
            condition: None,
            temporary: false,
            kind: Default::default(),
        }],
        stack_tree: Some(tree),
        locals: Some(vec![
            CollapsedVar {
                name: "iter".into(),
                var_type: Some("int".into()),
                is_arg: false,
                buckets: vec![(all.clone(), "48".into())],
            },
            CollapsedVar {
                name: "resid".into(),
                var_type: Some("double".into()),
                is_arg: false,
                buckets: vec![(maj.clone(), "1.5e-06".into()), (out.clone(), "nan".into())],
            },
        ]),
        prompt: "dbg($all)> ".into(),
        heap: None,
        msgq: None,
        heap_overlay: None,
        disas_overlay: None,
        regs_overlay: None,
        gpu: Vec::new(),
    }
}

fn loaded_state(world: u32) -> TuiAppState {
    let mut st = TuiAppState::new();
    st.insert_cached_source("/src/solver.c", &synthetic_source(200, "s"));
    st.insert_cached_source("/src/precond.c", &synthetic_source(120, "p"));
    st.apply_snapshot(synthetic_snapshot(world), true);
    st
}

fn render(term: &mut Terminal<TestBackend>, st: &mut TuiAppState) -> Buffer {
    term.draw(|f| ui::draw(f, st)).expect("draw");
    term.backend().buffer().clone()
}

fn row_text(buf: &Buffer, area: Rect, y: u16) -> String {
    (area.x..area.x + area.width)
        .map(|x| buf[(x, y)].symbol().to_string())
        .collect()
}

fn pane_text(buf: &Buffer, area: Rect) -> Vec<String> {
    (area.y..area.y + area.height)
        .map(|y| row_text(buf, area, y))
        .collect()
}

fn full_text(buf: &Buffer) -> String {
    let a = buf.area;
    pane_text(buf, a).join("\n")
}

fn key(code: KeyCode) -> KeyEvent {
    KeyEvent::new(code, KeyModifiers::NONE)
}

fn click(x: u16, y: u16) -> MouseEvent {
    MouseEvent {
        kind: MouseEventKind::Down(MouseButton::Left),
        column: x,
        row: y,
        modifiers: KeyModifiers::NONE,
    }
}

#[test]
fn renders_full_ddt_layout_headless() {
    let mut term = Terminal::new(TestBackend::new(160, 45)).unwrap();
    let mut st = loaded_state(16);
    let buf = render(&mut term, &mut st);
    let text = full_text(&buf);

    assert!(text.contains("mpidbg v0.1"), "{text}");
    assert!(text.contains("16 ranks / 2 nodes"));
    assert!(text.contains("Focus: $all [16 stopped, 0 running]"));
    assert!(text.contains("Ranks: 0[████████████████]15"), "{text}");
    assert!(text.contains("[*$all(16)]"));
    assert!(text.contains("[$outliers(2)]"));
    assert!(text.contains("Parallel Stack Tree"));
    assert!(text.contains("Source: /src/solver.c:145"));
    assert!(text.contains("Locals"));
    assert!(text.contains("Console"));
    assert!(text.contains("[c] Cont"), "{text}");
    // Divergent minority branch gets the ★ outlier marker.
    let tree = pane_text(&buf, st.layout_rects.stack_pane).join("\n");
    assert!(tree.contains("main [0-15] (16)"), "{tree}");
    assert!(tree.contains("precondition [7, 12] (2) ● ★"), "{tree}");
}

#[test]
fn source_gutter_shows_breakpoint_dots_and_stopped_rank_counts() {
    let mut term = Terminal::new(TestBackend::new(160, 45)).unwrap();
    let mut st = loaded_state(16);
    let buf = render(&mut term, &mut st);
    let src = pane_text(&buf, st.layout_rects.source_pane);

    let l145 = src
        .iter()
        .find(|l| l.contains("  145 "))
        .expect("line 145 visible");
    assert!(l145.contains("►14"), "stopped badge missing: {l145}");
    assert!(l145.contains("MPI_Allreduce"));
    let l141 = src
        .iter()
        .find(|l| l.contains("  141 "))
        .expect("line 141 visible");
    assert!(l141.contains("●"), "breakpoint dot missing: {l141}");
    assert!(!l141.contains("►"));

    // Navigate to precond.c: the 2 outlier ranks show `►2` on line 88.
    st.jump_to_source("/src/precond.c", 88);
    let buf = render(&mut term, &mut st);
    let src = pane_text(&buf, st.layout_rects.source_pane);
    let l88 = src
        .iter()
        .find(|l| l.contains("   88 "))
        .expect("line 88 visible");
    assert!(l88.contains("►2"), "{l88}");

    // Faulting ranks' lines are still badged (rendered in red).
    let mut snap = synthetic_snapshot(16);
    snap.faulting = outliers();
    st.apply_snapshot(snap, false);
    assert!(st.faulting_lines_by_file["precond.c"].contains(&88));
}

#[test]
fn selecting_stack_branch_focuses_pset_and_updates_source_and_locals() {
    let mut term = Terminal::new(TestBackend::new(160, 45)).unwrap();
    let mut st = loaded_state(16);
    render(&mut term, &mut st);
    assert_eq!(st.active_pane, ActivePane::StackTree);

    // Rows: main, timestep, precondition
    assert_eq!(st.visible_tree_rows.len(), 3);
    st.handle_key_event(key(KeyCode::Down));
    st.handle_key_event(key(KeyCode::Char('j')));
    let action = st.handle_key_event(key(KeyCode::Enter));
    match action {
        UiAction::FocusStackNode { ranks, .. } => assert_eq!(ranks, outliers()),
        other => panic!("unexpected action {other:?}"),
    }
    // Immediate local update (no round-trip to the coordinator required).
    assert_eq!(st.focused_ranks, outliers());
    assert_eq!(st.focused_name, "[7, 12]");
    assert_eq!(st.current_file_key.as_deref(), Some("precond.c"));
    assert_eq!(st.cursor_line, 88);

    let buf = render(&mut term, &mut st);
    let text = full_text(&buf);
    assert!(text.contains("Source: /src/precond.c:88"), "{text}");
    assert!(text.contains("Focus: [7, 12] [2 stopped, 0 running]"));
    let locals = pane_text(&buf, st.layout_rects.locals_pane).join("\n");
    assert!(locals.contains("Locals [7, 12]"), "{locals}");
    assert!(locals.contains("resid = nan"), "{locals}");
    assert!(!locals.contains("1.5e-06"), "{locals}");

    // Back to the majority branch (`timestep`): its primary line in solver.c.
    st.handle_key_event(key(KeyCode::Up));
    st.handle_key_event(key(KeyCode::Enter));
    assert_eq!(st.focused_ranks.len(), 16);
    assert_eq!(st.current_file_key.as_deref(), Some("solver.c"));
    assert_eq!(st.cursor_line, 143);
}

#[test]
fn mouse_clicks_focus_tree_rows_toggle_gutter_breakpoints_and_tabs() {
    let mut term = Terminal::new(TestBackend::new(160, 45)).unwrap();
    let mut st = loaded_state(16);
    render(&mut term, &mut st);

    // Click 3rd stack-tree row (precondition).
    let sp = st.layout_rects.stack_pane;
    match st.handle_mouse_event(click(sp.x + 4, sp.y + 3)) {
        UiAction::FocusStackNode { ranks, .. } => assert_eq!(ranks, outliers()),
        other => panic!("unexpected {other:?}"),
    }

    // Back on solver.c, click the gutter of line 141 (existing bp -> delete) and 145 (-> break).
    st.jump_to_source("/src/solver.c", 145);
    render(&mut term, &mut st);
    let src = st.layout_rects.source_pane;
    let y_for = |ln: u32, st: &TuiAppState| src.y + 1 + (ln - st.scroll_top_line) as u16;
    let a = st.handle_mouse_event(click(src.x + 1, y_for(141, &st)));
    assert_eq!(
        a,
        UiAction::ToggleBreakpoint {
            file: "solver.c".into(),
            line: 141
        }
    );
    assert_eq!(st.breakpoint_toggle_command("solver.c", 141), "delete 1");
    let b = st.handle_mouse_event(click(src.x + SOURCE_GUTTER_WIDTH, y_for(145, &st)));
    assert_eq!(
        b,
        UiAction::ToggleBreakpoint {
            file: "solver.c".into(),
            line: 145
        }
    );
    assert_eq!(
        st.breakpoint_toggle_command("/src/solver.c", 145),
        "break solver.c:145"
    );
    // Clicking code text (right of the gutter) only moves the cursor.
    let c = st.handle_mouse_event(click(src.x + SOURCE_GUTTER_WIDTH + 6, y_for(150, &st)));
    assert_eq!(c, UiAction::None);
    assert_eq!(st.cursor_line, 150);

    // Process group tab click focuses that pset through the engine.
    let (tab, name) = st
        .layout_rects
        .group_tabs
        .iter()
        .find(|(_, n)| n == "$outliers")
        .cloned()
        .expect("tab");
    assert_eq!(
        st.handle_mouse_event(click(tab.x + 1, tab.y)),
        UiAction::ExecuteCommand(format!("focus {name}"))
    );
}

#[test]
fn keyboard_function_keys_and_command_prompt() {
    let mut term = Terminal::new(TestBackend::new(120, 36)).unwrap();
    let mut st = loaded_state(16);
    assert_eq!(
        st.handle_key_event(key(KeyCode::F(5))),
        UiAction::ExecuteCommand("continue".into())
    );
    assert_eq!(
        st.handle_key_event(key(KeyCode::F(6))),
        UiAction::ExecuteCommand("interrupt".into())
    );
    assert_eq!(
        st.handle_key_event(key(KeyCode::F(10))),
        UiAction::ExecuteCommand("next".into())
    );
    assert_eq!(
        st.handle_key_event(KeyEvent::new(KeyCode::F(11), KeyModifiers::SHIFT)),
        UiAction::ExecuteCommand("finish".into())
    );
    st.handle_key_event(key(KeyCode::Tab));
    assert_eq!(st.active_pane, ActivePane::Source);
    st.handle_key_event(key(KeyCode::BackTab));
    assert_eq!(st.active_pane, ActivePane::StackTree);

    st.handle_key_event(key(KeyCode::Char(':')));
    assert_eq!(st.input_mode, InputMode::CommandInput);
    for ch in "print resid".chars() {
        st.handle_key_event(key(KeyCode::Char(ch)));
    }
    let buf = render(&mut term, &mut st);
    let console = pane_text(&buf, st.layout_rects.console_pane).join("\n");
    assert!(console.contains("dbg($all)> print resid█"), "{console}");
    assert_eq!(
        st.handle_key_event(key(KeyCode::Enter)),
        UiAction::ExecuteCommand("print resid".into())
    );
    assert_eq!(st.input_mode, InputMode::Normal);

    // Locals pane: Enter prints the selected variable across focused ranks.
    st.active_pane = ActivePane::Locals;
    st.handle_key_event(key(KeyCode::Down));
    assert_eq!(
        st.handle_key_event(key(KeyCode::Enter)),
        UiAction::ExecuteCommand("print resid".into())
    );
    assert_eq!(st.handle_key_event(key(KeyCode::Char('q'))), UiAction::Quit);
}

#[test]
fn survives_arbitrary_resizes_without_panics_or_stale_rects() {
    let mut term = Terminal::new(TestBackend::new(160, 45)).unwrap();
    let mut st = loaded_state(16);
    for (w, h) in [
        (160, 45),
        (80, 24),
        (240, 70),
        (60, 20),
        (40, 12),
        (20, 6),
        (1, 1),
        (132, 43),
    ] {
        term.backend_mut().resize(w, h);
        let buf = render(&mut term, &mut st);
        assert_eq!(buf.area, Rect::new(0, 0, w, h));
        for r in [
            st.layout_rects.stack_pane,
            st.layout_rects.source_pane,
            st.layout_rects.locals_pane,
            st.layout_rects.console_pane,
        ] {
            assert!(r.right() <= w && r.bottom() <= h, "{r:?} outside {w}x{h}");
        }
        if w >= 80 && h >= 24 {
            let text = full_text(&buf);
            assert!(text.contains("Parallel Stack Tree"), "{w}x{h}");
            // Cursor stays visible in the resized Source pane.
            assert!(text.contains(&format!("{:>5} ", st.cursor_line)), "{w}x{h}");
        }
    }
}

#[test]
fn renders_4096_rank_divergent_session_within_60fps_budget() {
    let world = 4096u32;
    let mut st = TuiAppState::new();
    st.insert_cached_source("/src/solver.c", &synthetic_source(5000, "s"));
    st.insert_cached_source("/src/precond.c", &synthetic_source(120, "p"));
    let mut snap = synthetic_snapshot(world);
    // 64 divergent leaf branches under `timestep`, each with a strided rank set.
    let mut tree = ParallelStackTree::new();
    for b in 0..64u32 {
        let ranks = RankSet::from_strided_range(b, world - 1, 64);
        let leaf = format!("kernel_{b}");
        tree.insert_trace(
            &ranks,
            &[
                fr(0, &leaf, Some("solver.c"), Some(1000 + b)),
                fr(1, "timestep", Some("solver.c"), Some(145)),
                fr(2, "main", Some("solver.c"), Some(40)),
            ],
        );
    }
    tree.finalize_order();
    snap.stack_tree = Some(tree);
    for r in 0..world {
        snap.frames
            .insert(r, fr(0, "kernel", Some("solver.c"), Some(1000 + r % 64)));
    }
    st.apply_snapshot(snap, true);
    st.active_pane = ActivePane::Source;

    let mut term = Terminal::new(TestBackend::new(200, 60)).unwrap();
    render(&mut term, &mut st);
    let frames = 240;
    let t0 = Instant::now();
    for i in 0..frames {
        // Scroll the source & move tree selection every frame: worst case full-pane repaint.
        st.handle_key_event(key(if i % 40 < 20 {
            KeyCode::Down
        } else {
            KeyCode::Up
        }));
        st.selected_tree_idx = (i as usize) % st.visible_tree_rows.len();
        term.draw(|f| ui::draw(f, &mut st)).unwrap();
    }
    let per_frame = t0.elapsed() / frames;
    eprintln!("4096-rank 200x60 frame render: {per_frame:?}/frame");
    assert!(
        per_frame < FRAME_INTERVAL,
        "render {per_frame:?}/frame exceeds 60 FPS budget"
    );
    let text = full_text(term.backend().buffer());
    assert!(text.contains("Ranks: 0["), "{text}");
    assert!(text.contains("]4095"));
}

#[test]
fn refresh_plans_follow_command_kinds() {
    assert_eq!(refresh_plan_for("continue"), RefreshPlan::FULL);
    assert_eq!(refresh_plan_for("[$outliers] step"), RefreshPlan::FULL);
    assert!(refresh_plan_for("focus $outliers").locals);
    assert!(!refresh_plan_for("focus $outliers").stack_tree);
    assert_eq!(refresh_plan_for("break solver.c:12"), RefreshPlan::LIGHT);
    assert_eq!(
        refresh_plan_for("not a command at all ((("),
        RefreshPlan::LIGHT
    );
    assert!(refresh_plan_for("stree").stack_tree);
}

#[test]
fn snapshot_without_session_resets_panes() {
    let mut st = loaded_state(16);
    st.apply_snapshot(
        SessionSnapshot {
            focused_name: "(detached)".into(),
            stack_tree: Some(ParallelStackTree::new()),
            locals: Some(Vec::new()),
            prompt: "dbg(detached)> ".into(),
            ..Default::default()
        },
        true,
    );
    assert!(st.visible_tree_rows.is_empty());
    assert!(st.focused_locals().is_empty());
    assert!(st.stopped_counts_by_file.is_empty());
    let mut term = Terminal::new(TestBackend::new(100, 30)).unwrap();
    let text = full_text(&render(&mut term, &mut st));
    assert!(text.contains("no session"), "{text}");
}

#[test]
fn highlighter_and_sparkline_helpers() {
    let spans = highlight_code_line("  call MPI_Barrier(comm) ! sync", "f90");
    let joined: String = spans.iter().map(|s| s.content.as_ref()).collect();
    assert_eq!(joined, "  call MPI_Barrier(comm) ! sync");
    assert!(spans.iter().any(|s| s.content == "MPI_Barrier"));
    assert!(spans.iter().any(|s| s.content == "! sync"));
    let c = highlight_code_line("int x = 3; // c", "c");
    assert!(c.iter().any(|s| s.content == "// c"));

    let mut a = RankSet::from_range(0, 3);
    a.remove(2);
    let buckets = vec![
        (a, "1.0".to_string()),
        (RankSet::singleton(2), "NaN".to_string()),
    ];
    let (spark, nan) = build_inline_sparkline(&buckets, &RankSet::empty(), 8).unwrap();
    assert!(nan);
    assert!(spark.contains('!'));
}

#[test]
fn source_title_keeps_file_and_line_visible_for_deep_paths() {
    let deep = "/home/user/projects/solver/build/app/cli_iter_test.c";
    assert_eq!(ui::source_title("/src/a.c", 7, 80), " Source: /src/a.c:7 ");
    let t = ui::source_title(deep, 4, 40);
    assert!(t.chars().count() <= 40, "{t}");
    assert!(t.ends_with("cli_iter_test.c:4 "), "{t}");
    assert!(t.starts_with(" Source: …"), "{t}");

    let mut st = loaded_state(16);
    st.insert_cached_source(deep, &synthetic_source(20, "d"));
    st.jump_to_source(deep, 4);
    let mut term = Terminal::new(TestBackend::new(120, 36)).unwrap();
    let text = full_text(&render(&mut term, &mut st));
    assert!(text.contains("cli_iter_test.c:4 "), "{text}");
}

#[test]
fn rank_heatmap_bins_states_with_worst_state_precedence() {
    let mut st = TuiAppState::new();
    st.world_size = 8;
    st.stopped_ranks = RankSet::from_range(0, 3);
    st.running_ranks = RankSet::from_range(4, 5);
    st.exited_ranks = RankSet::from_range(6, 7);
    st.faulting_ranks = RankSet::singleton(2);
    st.focused_ranks = RankSet::from_range(0, 1);
    let cells = ui::rank_heatmap_cells(&st, 8);
    let chars: String = cells.iter().map(|c| c.0).collect();
    assert_eq!(chars, "████░░··");
    assert_eq!(cells[2].1, ratatui::style::Color::LightRed);
    assert_eq!(cells[0].1, ratatui::style::Color::Yellow);
    assert!(cells[0].2 && cells[1].2 && !cells[2].2);
    // 4 cells for 8 ranks: the faulting rank dominates its stopped neighbour.
    let binned = ui::rank_heatmap_cells(&st, 4);
    assert_eq!(binned[1].1, ratatui::style::Color::LightRed);
    assert_eq!(binned[3].0, '·');
}

#[test]
fn locals_show_cross_rank_stats_nan_badge_and_one_key_outliers() {
    let mut term = Terminal::new(TestBackend::new(160, 45)).unwrap();
    let mut st = loaded_state(16);
    let buf = render(&mut term, &mut st);
    let locals = pane_text(&buf, st.layout_rects.locals_pane).join("\n");
    // `resid` differs across ranks: stats line + NaN badge naming ranks 7 and 12.
    assert!(locals.contains("min=1.500e-6 (r0)"), "{locals}");
    assert!(locals.contains("NaN! [7, 12]"), "{locals}");
    assert!(locals.contains("[o] focus $outliers"), "{locals}");
    let ls = &st.local_stats["resid"];
    assert_eq!(ls.spark.chars().nth(7), Some('!'));
    assert_eq!(ls.spark.chars().nth(12), Some('!'));
    // `iter` is identical on all ranks: no stats entry.
    assert!(!st.local_stats.contains_key("iter"));

    st.active_pane = ActivePane::Locals;
    st.handle_key_event(key(KeyCode::Down)); // select `resid`
    assert_eq!(
        st.handle_key_event(key(KeyCode::Char('o'))),
        UiAction::ExecuteCommand("outliers resid".into())
    );
    assert_eq!(
        st.handle_key_event(KeyEvent::new(KeyCode::Char('S'), KeyModifiers::SHIFT)),
        UiAction::ExecuteCommand("stats resid".into())
    );
    assert!(refresh_plan_for("outliers resid").locals);
    assert!(refresh_plan_for("outliers resid").jump_to_stop);
    assert_eq!(refresh_plan_for("stats resid"), RefreshPlan::LIGHT);

    // After focusing the outlier branch, stats are recomputed for the focused subset only.
    st.active_pane = ActivePane::StackTree;
    st.selected_tree_idx = 2;
    st.activate_selected_stack_row();
    let s = &st.local_stats["resid"].summary;
    assert_eq!(s.count, 0);
    assert_eq!(format_rank_ranges_for_test(&s.nan), "[7, 12]");
}

fn format_rank_ranges_for_test(s: &RankSet) -> String {
    mpidbg_core::format_rank_ranges(s)
}

#[test]
fn heap_line_shows_sparkline_and_leak_badge() {
    let mut term = Terminal::new(TestBackend::new(160, 45)).unwrap();
    let mut st = loaded_state(16);
    let mut snap = synthetic_snapshot(16);
    snap.heap = Some(crate::snapshot::HeapView {
        spark: "▁▁▁█▁▁▁▁".into(),
        summary: "median 2.0 MiB · max 200.0 MiB (r3)".into(),
        anomalies: RankSet::singleton(3),
    });
    st.apply_snapshot(snap, false);
    let text = full_text(&render(&mut term, &mut st));
    assert!(
        text.contains("Heap:   ▁▁▁█▁▁▁▁  median 2.0 MiB · max 200.0 MiB (r3)  LEAK? [3]"),
        "{text}"
    );
    // Without heap tracking the rank bar keeps its compact height.
    st.apply_snapshot(synthetic_snapshot(16), false);
    let text = full_text(&render(&mut term, &mut st));
    assert!(!text.contains("Heap:"));
}

#[test]
fn f8_opens_message_queue_deadlock_overlay() {
    let mut term = Terminal::new(TestBackend::new(160, 45)).unwrap();
    let mut st = loaded_state(16);
    assert_eq!(
        st.handle_key_event(key(KeyCode::F(8))),
        UiAction::ShowMessageQueues
    );
    let mut snap = synthetic_snapshot(16);
    snap.msgq = Some(crate::snapshot::MsgQueueView {
        summary: "wait-for cycle 0 -> 1 -> 0 (MPI_Recv) — deadlocked ranks [0-1]".into(),
        deadlocked: RankSet::from_range(0, 1),
        lines: vec![
            "DEADLOCK: 2 ranks can never proceed: [0-1]".into(),
            "cycle #1 (2 ranks): 0 -> 1 -> 0".into(),
            "       0 waits on 1    MPI_Recv <- 1 tag 5 (MPI_COMM_WORLD)".into(),
            String::new(),
            "rank 0: blocked in MPI_Recv".into(),
            "    posted recv  <- 1    tag 5             4 B  MPI_COMM_WORLD  [waiting]".into(),
        ],
    });
    st.apply_snapshot(snap, false);
    let buf = render(&mut term, &mut st);
    let text = full_text(&buf);
    assert!(
        text.contains("F8 · MPI Message Queues & Deadlock Cycle — wait-for cycle 0 -> 1 -> 0"),
        "{text}"
    );
    assert!(text.contains("cycle #1 (2 ranks): 0 -> 1 -> 0"), "{text}");
    // Cycle lines are highlighted red.
    let (x, y) = (0..buf.area.height)
        .find_map(|y| {
            let row: String = (0..buf.area.width)
                .map(|x| buf[(x, y)].symbol().to_string())
                .collect();
            row.find("cycle #1")
                .map(|i| (row[..i].chars().count() as u16, y))
        })
        .unwrap();
    assert_eq!(buf[(x, y)].fg, ratatui::style::Color::Red);
    // The overlay owns the keyboard (F5 does not continue) until Esc closes it.
    assert_eq!(st.handle_key_event(key(KeyCode::F(5))), UiAction::None);
    st.handle_key_event(key(KeyCode::Esc));
    assert!(st.msgq_view.is_none());
    assert!(!full_text(&render(&mut term, &mut st)).contains("Deadlock Cycle"));
}

#[test]
fn gpu_focus_line_shows_rank_device_sm_warp_lane() {
    let mut term = Terminal::new(TestBackend::new(240, 45)).unwrap();
    let mut st = loaded_state(16);
    let mut snap = synthetic_snapshot(16);
    snap.gpu = vec![
        (RankSet::singleton(0), "saxpy_mpi_kernel · CUDA dev 0 sm 0 warp 0 lane 0 · block (0,0,0) thread (0,0,0) · active lanes 0xffffffff (32/32)".into()),
        (RankSet::singleton(1), "saxpy_mpi_kernel · CUDA dev 1 sm 2 warp 0 lane 5".into()),
    ];
    st.apply_snapshot(snap, false);
    let text = full_text(&render(&mut term, &mut st));
    assert!(
        text.contains(
            "GPU:    [0] saxpy_mpi_kernel · CUDA dev 0 sm 0 warp 0 lane 0 · block (0,0,0)"
        ),
        "{text}"
    );
    assert!(
        text.contains("│ [1] saxpy_mpi_kernel · CUDA dev 1 sm 2 warp 0 lane 5"),
        "{text}"
    );
    st.apply_snapshot(synthetic_snapshot(16), false);
    assert!(!full_text(&render(&mut term, &mut st)).contains("GPU:"));
}

/// Same stacks as `synthetic_snapshot`, inserted in the opposite order so node ids differ.
fn reversed_tree(world: u32) -> ParallelStackTree {
    let maj = majority(world);
    let out = outliers();
    let mut tree = ParallelStackTree::new();
    tree.insert_trace(
        &out,
        &[
            fr(0, "precondition", Some("precond.c"), Some(88)),
            fr(1, "timestep", Some("solver.c"), Some(143)),
            fr(2, "main", Some("solver.c"), Some(40)),
        ],
    );
    tree.insert_trace(
        &maj,
        &[
            fr(0, "timestep", Some("solver.c"), Some(145)),
            fr(1, "main", Some("solver.c"), Some(40)),
        ],
    );
    tree.finalize_order();
    tree
}

#[test]
fn stack_tree_collapse_and_selection_survive_refresh_with_renumbered_nodes() {
    let mut term = Terminal::new(TestBackend::new(160, 45)).unwrap();
    let mut st = loaded_state(16);
    render(&mut term, &mut st);
    assert_eq!(st.visible_tree_rows.len(), 3);

    // Select the outlier `precondition` row (2), then go back up and collapse the row above it.
    st.handle_key_event(key(KeyCode::Down));
    st.handle_key_event(key(KeyCode::Down));
    let sel_func = |st: &TuiAppState| {
        let id = st.visible_tree_rows[st.selected_tree_idx].node_id;
        st.stack_tree.nodes()[id].key.func.clone()
    };
    assert_eq!(sel_func(&st), "precondition");
    st.handle_key_event(key(KeyCode::Up));
    st.handle_key_event(key(KeyCode::Char(' ')));
    assert_eq!(st.collapsed_paths.len(), 1);
    let rows_before = st.visible_tree_rows.len();
    assert!(rows_before < 3 || st.collapsed_nodes.len() == 1);

    // Refresh with a tree whose ids are different: collapse state must stay on the same call site.
    let mut snap = synthetic_snapshot(16);
    snap.stack_tree = Some(reversed_tree(16));
    st.apply_snapshot(snap, false);
    assert_eq!(st.collapsed_paths.len(), 1);
    assert_eq!(st.collapsed_nodes.len(), 1);
    assert_eq!(st.visible_tree_rows.len(), rows_before);
    let collapsed_id = *st.collapsed_nodes.iter().next().unwrap();
    let collapsed_func = st.stack_tree.nodes()[collapsed_id].key.func.clone();
    assert!(!sel_func(&st).is_empty());
    assert_eq!(collapsed_func, "timestep");

    // Expanding again clears the remembered path too.
    let idx = st
        .visible_tree_rows
        .iter()
        .position(|r| r.node_id == collapsed_id)
        .unwrap();
    st.selected_tree_idx = idx;
    st.handle_key_event(key(KeyCode::Char(' ')));
    assert!(st.collapsed_paths.is_empty() && st.collapsed_nodes.is_empty());
}

#[test]
fn comparison_modal_shows_histogram_table_sort_and_focuses_ranks() {
    let mut term = Terminal::new(TestBackend::new(160, 45)).unwrap();
    let mut st = loaded_state(16);
    st.active_pane = ActivePane::Locals;
    st.handle_key_event(key(KeyCode::Down)); // `resid`
    assert_eq!(st.handle_key_event(key(KeyCode::Char('v'))), UiAction::None);
    let buf = render(&mut term, &mut st);
    let text = full_text(&buf);
    assert!(text.contains("Cross-Process Comparison"), "{text}");
    assert!(text.contains("resid (double)"), "{text}");
    assert!(
        text.contains("1.5000e-6") || text.contains("1.5000e-06"),
        "{text}"
    );
    assert!(text.contains("nan"), "{text}");
    assert!(text.contains("[7, 12]"), "{text}");

    // Histogram: bins are [1.5e-6 -> 14 ranks], [nan -> 7,12]. Enter on the NaN bin focuses them.
    st.handle_key_event(key(KeyCode::Down));
    assert_eq!(
        st.handle_key_event(key(KeyCode::Enter)),
        UiAction::ExecuteCommand("focus [7, 12]".into())
    );
    assert!(st.compare.is_none());

    // Table mode, sorted by value: finite values first, NaNs last; click a row to focus that rank.
    st.handle_key_event(key(KeyCode::Char('v')));
    st.handle_key_event(key(KeyCode::Tab));
    st.handle_key_event(key(KeyCode::Char('s')));
    let buf = render(&mut term, &mut st);
    let list = st.layout_rects.compare_list;
    let first = row_text(&buf, list, list.y);
    assert!(
        first.contains("rank      0") && first.contains("1.5e-06"),
        "{first}"
    );
    let last_y = list.y + 15;
    let last = row_text(&buf, list, last_y);
    assert!(last.contains("nan"), "{last}");
    let act = st.handle_mouse_event(click(list.x + 3, last_y));
    assert!(matches!(act, UiAction::ExecuteCommand(c) if c == "focus [12]"));
    assert!(st.compare.is_none());
}

#[test]
fn bottom_hint_buttons_are_clickable() {
    let mut term = Terminal::new(TestBackend::new(160, 45)).unwrap();
    let mut st = loaded_state(16);
    render(&mut term, &mut st);
    let btn = |st: &TuiAppState, label: &str| {
        let (r, _) = st
            .layout_rects
            .hint_buttons
            .iter()
            .find(|(_, l)| l == label)
            .expect(label)
            .clone();
        r
    };
    for (label, want) in [
        ("continue", "continue"),
        ("interrupt", "interrupt"),
        ("next", "next"),
        ("step", "step"),
        ("finish", "finish"),
    ] {
        let r = btn(&st, label);
        // Click the last cell of the label text as well as the first.
        for x in [r.x, r.x + r.width - 1] {
            assert_eq!(
                st.handle_mouse_event(click(x, r.y)),
                UiAction::ExecuteCommand(want.into()),
                "{label}"
            );
        }
    }
    let r = btn(&st, "msgq");
    assert_eq!(
        st.handle_mouse_event(click(r.x + 2, r.y)),
        UiAction::ShowMessageQueues
    );
    let r = btn(&st, "quit");
    assert_eq!(st.handle_mouse_event(click(r.x, r.y)), UiAction::Quit);
}

#[test]
fn source_follows_stop_even_when_focus_excludes_stopped_ranks() {
    let mut st = loaded_state(16);
    st.jump_to_source("/src/precond.c", 10);
    let mut snap = crate::snapshot::SessionSnapshot {
        world_size: 16,
        focused: RankSet::singleton(3), // focused rank is not stopped
        stopped: RankSet::singleton(5),
        ..Default::default()
    };
    snap.frames.insert(
        5,
        mpidbg_protocol::StackFrameWire {
            level: 0,
            addr: 0,
            func: "solve".into(),
            file: Some("solver.c".into()),
            fullname: Some("/src/solver.c".into()),
            line: Some(150),
        },
    );
    st.apply_snapshot(snap, true);
    assert_eq!(st.cursor_line, 150);
    assert!(st.current_display_file.ends_with("solver.c"));
}

#[test]
fn gdb_letter_keys_drive_execution_and_follow_custom_bindings() {
    let mut st = loaded_state(16);
    for (c, want) in [
        ('c', "continue"),
        ('n', "next"),
        ('s', "step"),
        ('f', "finish"),
        ('p', "interrupt"),
    ] {
        assert_eq!(
            st.handle_key_event(key(KeyCode::Char(c))),
            UiAction::ExecuteCommand(want.into()),
            "{c}"
        );
    }
    // Pane navigation keys (j/k) are untouched; `c` is `continue` even with the Locals pane focused.
    st.active_pane = ActivePane::Locals;
    assert_eq!(
        st.handle_key_event(key(KeyCode::Char('c'))),
        UiAction::ExecuteCommand("continue".into())
    );
    // A user config remaps keys, and the hint bar follows.
    st.keymap.apply_config("next = j\nstep = ctrl-s\n");
    assert_eq!(
        st.handle_key_event(key(KeyCode::Char('j'))),
        UiAction::ExecuteCommand("next".into())
    );
    assert_eq!(
        st.handle_key_event(KeyEvent::new(KeyCode::Char('s'), KeyModifiers::CONTROL)),
        UiAction::ExecuteCommand("step".into())
    );
    assert_eq!(st.handle_key_event(key(KeyCode::Char('n'))), UiAction::None);
    let mut term = Terminal::new(TestBackend::new(160, 45)).unwrap();
    let text = full_text(&render(&mut term, &mut st));
    assert!(
        text.contains("[j] Next") && text.contains("[^s] Step"),
        "{text}"
    );
}

#[test]
fn run_to_cursor_ptrinfo_watch_and_heap_overlay() {
    let mut st = loaded_state(4);
    st.jump_to_source("/src/solver.c", 12);
    assert_eq!(
        st.handle_key_event(key(KeyCode::Char('r'))),
        UiAction::ExecuteCommand("until solver.c:12".into())
    );
    assert_eq!(
        st.handle_key_event(key(KeyCode::F(4))),
        UiAction::ExecuteCommand("until solver.c:12".into())
    );

    // Locals shortcuts: P -> ptrinfo, w -> watch.
    st.active_pane = ActivePane::Locals;
    let first_var = st.focused_locals()[0].name.clone();
    assert_eq!(
        st.handle_key_event(KeyEvent::new(KeyCode::Char('P'), KeyModifiers::SHIFT)),
        UiAction::ExecuteCommand(format!("ptrinfo {first_var}"))
    );
    assert_eq!(
        st.handle_key_event(key(KeyCode::Char('w'))),
        UiAction::ExecuteCommand(format!("watch {first_var}"))
    );

    // Heap overlay opens with H / F9, renders, refreshes with r, closes with Esc.
    assert_eq!(
        st.handle_key_event(KeyEvent::new(KeyCode::Char('H'), KeyModifiers::SHIFT)),
        UiAction::ShowHeapView
    );
    st.heap_overlay_view = Some(crate::snapshot::HeapOverlayView {
        lines: vec![
            "Heap usage (4 ranks):".into(),
            "  [0-3]: 4.0 KiB live".into(),
        ],
    });
    let mut term = Terminal::new(TestBackend::new(120, 32)).unwrap();
    let text = full_text(&render(&mut term, &mut st));
    assert!(text.contains("Memory / Heap & GPU Summary"), "{text}");
    assert!(text.contains("4.0 KiB live"), "{text}");
    assert_eq!(
        st.handle_key_event(key(KeyCode::Char('r'))),
        UiAction::ShowHeapView
    );
    assert_eq!(st.handle_key_event(key(KeyCode::Esc)), UiAction::None);
    assert!(st.heap_overlay_view.is_none());
}

#[test]
fn breakpoints_disas_and_regs_overlays_interact_and_render() {
    use mpidbg_protocol::{BreakKind, BreakSpec, WatchAccess};

    let mut st = loaded_state(4);
    let mut snap = synthetic_snapshot(4);
    snap.breakpoints = vec![
        BreakSpec {
            id: 1,
            location: "/src/solver.c:25".into(),
            condition: Some("rank == 1".into()),
            temporary: false,
            kind: BreakKind::Stop,
        },
        BreakSpec {
            id: 2,
            location: "resid".into(),
            condition: None,
            temporary: false,
            kind: BreakKind::Watch {
                access: WatchAccess::Write,
            },
        },
    ];
    st.apply_snapshot(snap, false);

    // Breakpoints overlay: open with B, navigate with j, delete with d, jump with Enter, add with a.
    assert_eq!(
        st.handle_key_event(KeyEvent::new(KeyCode::Char('B'), KeyModifiers::SHIFT)),
        UiAction::None
    );
    assert!(st.breakpoints_overlay.is_some());
    let mut term = Terminal::new(TestBackend::new(120, 32)).unwrap();
    let text = full_text(&render(&mut term, &mut st));
    assert!(text.contains("Breakpoints & Watchpoints"), "{text}");
    assert!(text.contains("/src/solver.c:25"), "{text}");
    assert!(text.contains("watch"), "{text}");
    assert!(text.contains("if rank == 1"), "{text}");

    st.handle_key_event(key(KeyCode::Char('j')));
    assert_eq!(
        st.handle_key_event(key(KeyCode::Char('d'))),
        UiAction::ExecuteCommand("delete 2".into())
    );
    st.handle_key_event(key(KeyCode::Char('k')));
    assert_eq!(st.handle_key_event(key(KeyCode::Enter)), UiAction::None);
    assert!(st.breakpoints_overlay.is_none());
    assert_eq!(st.active_pane, ActivePane::Source);
    assert_eq!(st.cursor_line, 25);

    // Reopen and press `a` to prefill `:break `.
    st.handle_key_event(key(KeyCode::F(7)));
    st.handle_key_event(key(KeyCode::Char('a')));
    assert!(st.breakpoints_overlay.is_none());
    assert_eq!(st.input_mode, InputMode::CommandInput);
    assert_eq!(st.cmd_input, "break ");
    st.handle_key_event(key(KeyCode::Esc));

    // Disassembly overlay: open with D, render, refresh with r, close with Esc.
    assert_eq!(
        st.handle_key_event(KeyEvent::new(KeyCode::Char('D'), KeyModifiers::SHIFT)),
        UiAction::ShowDisassembly
    );
    st.disas_overlay_view = Some(crate::snapshot::DisasOverlayView {
        lines: vec!["[0-3]:".into(), "  => 0x401000 <main+4>: nop".into()],
    });
    let dtext = full_text(&render(&mut term, &mut st));
    assert!(dtext.contains("Disassembly around $pc"), "{dtext}");
    assert!(dtext.contains("=> 0x401000 <main+4>: nop"), "{dtext}");
    assert_eq!(
        st.handle_key_event(key(KeyCode::Char('r'))),
        UiAction::ShowDisassembly
    );
    assert_eq!(st.handle_key_event(key(KeyCode::Esc)), UiAction::None);
    assert!(st.disas_overlay_view.is_none());

    // Registers overlay: open with R, render, refresh with r, close with Esc.
    assert_eq!(
        st.handle_key_event(KeyEvent::new(KeyCode::Char('R'), KeyModifiers::SHIFT)),
        UiAction::ShowRegisters
    );
    st.regs_overlay_view = Some(crate::snapshot::RegsOverlayView {
        lines: vec![
            "  rax      (differs):".into(),
            "    [0]: 0x0 0".into(),
            "    [1]: 0x1 1".into(),
        ],
    });
    let rtext = full_text(&render(&mut term, &mut st));
    assert!(rtext.contains("Registers (cross-rank)"), "{rtext}");
    assert!(rtext.contains("rax      (differs):"), "{rtext}");
    assert_eq!(
        st.handle_key_event(key(KeyCode::Char('r'))),
        UiAction::ShowRegisters
    );
    assert_eq!(st.handle_key_event(key(KeyCode::Esc)), UiAction::None);
    assert!(st.regs_overlay_view.is_none());
}
