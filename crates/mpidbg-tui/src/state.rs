//! Pure state model & interaction controller for the DDT-inspired split-pane TUI.

use crate::keymap::Action;
use crate::snapshot::SessionSnapshot;
use crossterm::event::{KeyCode, KeyEvent, KeyModifiers, MouseButton, MouseEvent, MouseEventKind};
use mpidbg_coord::CollapsedVar;
use mpidbg_core::{format_rank_ranges, CallSiteKey, ParallelStackTree};
use mpidbg_protocol::RankSet;
use ratatui::layout::Rect;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fs;
use std::path::Path;

/// Width (in terminal cells) of the Source Viewer gutter: `●` + `►NNN` + 5-digit line number + space.
pub const SOURCE_GUTTER_WIDTH: u16 = 11;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActivePane {
    StackTree,
    Source,
    Locals,
    Console,
}

impl ActivePane {
    pub fn next(self) -> Self {
        match self {
            Self::StackTree => Self::Source,
            Self::Source => Self::Locals,
            Self::Locals => Self::Console,
            Self::Console => Self::StackTree,
        }
    }

    pub fn prev(self) -> Self {
        match self {
            Self::StackTree => Self::Console,
            Self::Source => Self::StackTree,
            Self::Locals => Self::Source,
            Self::Console => Self::Locals,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputMode {
    Normal,
    CommandInput,
}

/// Action requested by user keyboard/mouse interaction.
#[derive(Debug, Clone, PartialEq)]
pub enum UiAction {
    None,
    ExecuteCommand(String),
    FocusStackNode {
        node_id: usize,
        ranks: RankSet,
    },
    ToggleBreakpoint {
        file: String,
        line: u32,
    },
    /// `F8`: fetch message queues + deadlock analysis and open the overlay.
    ShowMessageQueues,
    /// `H` / `F9`: fetch heap usage, sites, and GPU memory summary and open the overlay.
    ShowHeapView,
    /// `D`: fetch disassembly around `$pc` and open the overlay.
    ShowDisassembly,
    /// `R`: fetch cross-rank registers and open the overlay.
    ShowRegisters,
    Quit,
}

/// Interactive state of the Breakpoints & Watchpoints overlay (`B` / `F7`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BreakpointsOverlayState {
    pub selected: usize,
    pub scroll: usize,
}

#[derive(Debug, Clone)]
pub struct LocalStats {
    pub spark: String,
    pub summary: mpidbg_core::StatsSummary,
}

#[derive(Debug, Clone)]
pub struct VisibleStackRow {
    pub node_id: usize,
    pub depth: usize,
    pub has_children: bool,
    pub is_collapsed: bool,
}

#[derive(Debug, Clone, Default)]
pub struct PaneRects {
    pub top_bar: Rect,
    pub group_tabs: Vec<(Rect, String)>,
    pub stack_pane: Rect,
    pub source_pane: Rect,
    pub locals_pane: Rect,
    pub console_pane: Rect,
    /// Inner list area of the comparison modal (first row at `y`), for click-to-focus.
    pub compare_list: Rect,
    /// Clickable key-hint buttons on the bottom bar: (area, key label).
    pub hint_buttons: Vec<(Rect, String)>,
}

pub struct TuiAppState {
    /// Key bindings (GDB-style letters + function keys by default; `keys.conf` overrides).
    pub keymap: crate::keymap::KeyMap,
    pub title: String,
    pub world_size: u32,
    pub num_nodes: usize,
    pub active_pane: ActivePane,
    pub input_mode: InputMode,

    // Rank & Process Group (`pset`) state
    pub focused_name: String,
    pub focused_ranks: RankSet,
    pub stopped_ranks: RankSet,
    pub running_ranks: RankSet,
    pub faulting_ranks: RankSet,
    pub exited_ranks: RankSet,
    pub pset_groups: Vec<(String, RankSet)>,

    // Parallel Stack Tree pane
    pub stack_tree: ParallelStackTree,
    /// Collapsed node ids of the *current* tree (derived from `collapsed_paths` on every refresh).
    pub collapsed_nodes: HashSet<usize>,
    /// Collapse state keyed by the root-to-node call-site path, so it survives the node-id
    /// renumbering that happens whenever the tree is rebuilt after a step/continue.
    pub collapsed_paths: HashSet<Vec<CallSiteKey>>,
    pub visible_tree_rows: Vec<VisibleStackRow>,
    pub selected_tree_idx: usize,
    pub stack_scroll: usize,
    /// Per-node render cache rebuilt once per tree (not per frame): rank label + parent id.
    pub tree_rank_labels: Vec<String>,
    pub tree_parents: Vec<Option<usize>>,

    // Source Viewer pane (cached in memory for zero-flicker 60 FPS rendering)
    pub source_cache: HashMap<String, Vec<String>>,
    pub current_file_key: Option<String>,
    pub current_display_file: String,
    pub cursor_line: u32,
    pub scroll_top_line: u32,
    pub last_source_height: u16,
    pub stopped_counts_by_file: HashMap<String, BTreeMap<u32, u32>>,
    pub faulting_lines_by_file: HashMap<String, HashSet<u32>>,
    pub breakpoints_by_file: HashMap<String, HashSet<u32>>,
    /// `(file_key, line)` -> breakpoint id, so gutter clicks on an existing `●` emit `delete <id>`.
    pub breakpoint_ids: HashMap<(String, u32), u32>,
    /// Full list of active breakpoints/watchpoints/tracepoints/barrierpoints (`B` / `F7`).
    pub breakpoints: Vec<mpidbg_protocol::BreakSpec>,
    pub breakpoints_overlay: Option<BreakpointsOverlayState>,

    // Locals & Sparklines pane
    pub all_locals: Vec<CollapsedVar>,
    pub selected_local_idx: usize,
    /// Cross-rank stats (sparkline + summary) per focused multi-valued local, recomputed only when
    /// locals or focus change (never per frame).
    pub local_stats: HashMap<String, LocalStats>,
    /// Live heap view (`run --heap`).
    pub heap_view: Option<crate::snapshot::HeapView>,
    /// Open `F8` MPI Message Queues & Deadlock Cycle overlay and its scroll offset.
    pub msgq_view: Option<crate::snapshot::MsgQueueView>,
    /// Open `H`/`F9` Memory / Heap overlay and its scroll offset.
    pub heap_overlay_view: Option<crate::snapshot::HeapOverlayView>,
    pub heap_overlay_scroll: usize,
    /// Open `D` Disassembly overlay and its scroll offset.
    pub disas_overlay_view: Option<crate::snapshot::DisasOverlayView>,
    pub disas_overlay_scroll: usize,
    /// Open `R` cross-rank Registers overlay and its scroll offset.
    pub regs_overlay_view: Option<crate::snapshot::RegsOverlayView>,
    pub regs_overlay_scroll: usize,
    /// Open Cross-Process Comparison modal (`v` in the Locals pane).
    pub compare: Option<crate::compare::CompareView>,
    /// Device focus `(Rank, Device, SM, Warp, Lane)` of focused GPU-stopped ranks (`WI-015`).
    pub gpu_focus: Vec<(RankSet, String)>,
    pub msgq_scroll: usize,

    // Console & Command prompt pane
    pub cmd_input: String,
    pub cmd_history: Vec<String>,
    pub history_idx: Option<usize>,
    pub console_lines: VecDeque<String>,
    pub layout_rects: PaneRects,
    pub prompt: String,
    /// Command currently executing in the engine worker (shown with a spinner).
    pub busy: Option<String>,
    pub spinner_tick: usize,
    pub locals_scroll: usize,
}

impl Default for TuiAppState {
    fn default() -> Self {
        Self::new()
    }
}

impl TuiAppState {
    pub fn new() -> Self {
        let mut console = VecDeque::new();
        console.push_back(
            "mpidbg TUI ready — press `:` to enter commands, `Tab` to switch panes, `q` to quit."
                .into(),
        );
        Self {
            keymap: crate::keymap::KeyMap::default(),
            title: "mpidbg v0.1".into(),
            world_size: 0,
            num_nodes: 0,
            active_pane: ActivePane::StackTree,
            input_mode: InputMode::Normal,
            focused_name: "$all".into(),
            focused_ranks: RankSet::empty(),
            stopped_ranks: RankSet::empty(),
            running_ranks: RankSet::empty(),
            faulting_ranks: RankSet::empty(),
            exited_ranks: RankSet::empty(),
            pset_groups: Vec::new(),
            stack_tree: ParallelStackTree::new(),
            collapsed_nodes: HashSet::new(),
            collapsed_paths: HashSet::new(),
            visible_tree_rows: Vec::new(),
            selected_tree_idx: 0,
            stack_scroll: 0,
            tree_rank_labels: Vec::new(),
            tree_parents: Vec::new(),
            source_cache: HashMap::new(),
            current_file_key: None,
            current_display_file: "(no source loaded)".into(),
            cursor_line: 1,
            scroll_top_line: 1,
            last_source_height: 20,
            stopped_counts_by_file: HashMap::new(),
            faulting_lines_by_file: HashMap::new(),
            breakpoints_by_file: HashMap::new(),
            breakpoint_ids: HashMap::new(),
            breakpoints: Vec::new(),
            breakpoints_overlay: None,
            all_locals: Vec::new(),
            selected_local_idx: 0,
            local_stats: HashMap::new(),
            heap_view: None,
            msgq_view: None,
            heap_overlay_view: None,
            heap_overlay_scroll: 0,
            disas_overlay_view: None,
            disas_overlay_scroll: 0,
            regs_overlay_view: None,
            regs_overlay_scroll: 0,
            compare: None,
            gpu_focus: Vec::new(),
            msgq_scroll: 0,
            cmd_input: String::new(),
            cmd_history: Vec::new(),
            history_idx: None,
            console_lines: console,
            layout_rects: PaneRects::default(),
            prompt: "dbg(detached)> ".into(),
            busy: None,
            spinner_tick: 0,
            locals_scroll: 0,
        }
    }

    pub fn push_console_output(&mut self, text: &str) {
        for line in text.lines() {
            if self.console_lines.len() >= 500 {
                self.console_lines.pop_front();
            }
            self.console_lines.push_back(line.to_string());
        }
    }

    pub fn normalize_file_key(path_or_name: &str) -> String {
        Path::new(path_or_name)
            .file_name()
            .map(|b| b.to_string_lossy().into_owned())
            .unwrap_or_else(|| path_or_name.to_string())
    }

    /// Inserts or updates cached source lines for `path_or_name` (used by disk loader & headless tests).
    pub fn insert_cached_source(&mut self, path_or_name: &str, content: &str) {
        let lines: Vec<String> = content.lines().map(String::from).collect();
        let key = Self::normalize_file_key(path_or_name);
        self.source_cache.insert(key, lines.clone());
        self.source_cache.insert(path_or_name.to_string(), lines);
    }

    /// Loads `path` into `source_cache` once if not already cached, then jumps the Source Viewer to `line`.
    pub fn jump_to_source(&mut self, path_or_name: &str, line: u32) {
        let key = Self::normalize_file_key(path_or_name);
        if !self.source_cache.contains_key(&key) {
            if let Ok(content) = fs::read_to_string(path_or_name) {
                self.insert_cached_source(path_or_name, &content);
            }
        }
        self.current_file_key = Some(key);
        self.current_display_file = path_or_name.to_string();
        let total = self
            .current_source_lines()
            .map(|l| l.len() as u32)
            .unwrap_or(1)
            .max(1);
        self.cursor_line = line.clamp(1, total);
        self.ensure_cursor_visible();
    }

    pub fn current_source_lines(&self) -> Option<&Vec<String>> {
        let k = self.current_file_key.as_ref()?;
        self.source_cache
            .get(&self.current_display_file)
            .or_else(|| self.source_cache.get(k))
    }

    pub fn ensure_cursor_visible(&mut self) {
        let vh = (self.last_source_height.saturating_sub(2) as u32).max(5);
        if self.cursor_line < self.scroll_top_line {
            self.scroll_top_line = self.cursor_line.saturating_sub(2).max(1);
        } else if self.cursor_line >= self.scroll_top_line + vh {
            self.scroll_top_line = self.cursor_line.saturating_sub(vh / 2).max(1);
        }
    }

    /// Applies a fresh coordinator snapshot. When `jump_to_stop` is set, the Source Viewer follows
    /// the lowest focused stopped rank's innermost frame (DDT behaviour after continue/step).
    pub fn apply_snapshot(&mut self, snap: SessionSnapshot, jump_to_stop: bool) {
        self.world_size = snap.world_size;
        self.num_nodes = snap.num_nodes;
        self.focused_name = snap.focused_name;
        self.focused_ranks = snap.focused;
        self.stopped_ranks = snap.stopped;
        self.running_ranks = snap.running;
        self.faulting_ranks = snap.faulting;
        self.exited_ranks = snap.exited;
        self.pset_groups = snap.groups;
        self.prompt = snap.prompt;
        self.heap_view = snap.heap;
        self.gpu_focus = snap.gpu;
        if let Some(v) = snap.msgq {
            self.msgq_view = Some(v);
            self.msgq_scroll = 0;
        }
        if let Some(v) = snap.heap_overlay {
            self.heap_overlay_view = Some(v);
            self.heap_overlay_scroll = 0;
        }
        if let Some(v) = snap.disas_overlay {
            self.disas_overlay_view = Some(v);
            self.disas_overlay_scroll = 0;
        }
        if let Some(v) = snap.regs_overlay {
            self.regs_overlay_view = Some(v);
            self.regs_overlay_scroll = 0;
        }

        // Stopped-rank badges (`►N`) and faulting lines, keyed by normalized file basename.
        self.stopped_counts_by_file.clear();
        self.faulting_lines_by_file.clear();
        for (rank, fr) in &snap.frames {
            if !self.stopped_ranks.contains(*rank) || self.exited_ranks.contains(*rank) {
                continue;
            }
            let (Some(path), Some(ln)) = (fr.fullname.as_deref().or(fr.file.as_deref()), fr.line)
            else {
                continue;
            };
            let key = Self::normalize_file_key(path);
            *self
                .stopped_counts_by_file
                .entry(key.clone())
                .or_default()
                .entry(ln)
                .or_insert(0) += 1;
            if self.faulting_ranks.contains(*rank) {
                self.faulting_lines_by_file
                    .entry(key)
                    .or_default()
                    .insert(ln);
            }
        }

        self.breakpoints_by_file.clear();
        self.breakpoint_ids.clear();
        self.breakpoints = snap.breakpoints.clone();
        if let Some(ov) = self.breakpoints_overlay.as_mut() {
            let n = self.breakpoints.len();
            ov.selected = if n == 0 { 0 } else { ov.selected.min(n - 1) };
        }
        for bp in &snap.breakpoints {
            if let Some((fpart, lpart)) = bp.location.rsplit_once(':') {
                if let Ok(ln) = lpart.trim().parse::<u32>() {
                    let key = Self::normalize_file_key(fpart.trim());
                    self.breakpoints_by_file
                        .entry(key.clone())
                        .or_default()
                        .insert(ln);
                    self.breakpoint_ids.insert((key, ln), bp.id);
                }
            }
        }

        if let Some(tree) = snap.stack_tree {
            self.set_stack_tree(tree);
        }
        if let Some(locals) = snap.locals {
            self.all_locals = locals;
            let n = self.focused_locals().len();
            if self.selected_local_idx >= n {
                self.selected_local_idx = n.saturating_sub(1);
            }
        }
        self.recompute_local_stats();

        if jump_to_stop {
            let mut best: Option<(u32, String, u32)> = None;
            let mut candidates = if self.focused_ranks.is_empty() {
                self.stopped_ranks.clone()
            } else {
                &self.focused_ranks & &self.stopped_ranks
            };
            // The focused group may not contain the ranks that just stopped (e.g. it is narrowed
            // to ranks still running): follow any stopped rank rather than leaving the view stale.
            if candidates.is_empty() {
                candidates = self.stopped_ranks.clone();
            }
            for r in candidates.iter() {
                if let Some(fr) = snap.frames.get(&r) {
                    if let (Some(p), Some(ln)) =
                        (fr.fullname.as_deref().or(fr.file.as_deref()), fr.line)
                    {
                        best = Some((r, p.to_string(), ln));
                        break;
                    }
                }
            }
            if let Some((_, path, ln)) = best {
                self.jump_to_source(&path, ln);
            }
        }
    }

    /// Recomputes `local_stats` for focused locals that differ across ranks (or are NaN/Inf).
    pub fn recompute_local_stats(&mut self) {
        self.local_stats.clear();
        let world = self.world_size.max(1);
        for cv in self.focused_locals() {
            let single_finite = cv.buckets.len() == 1
                && !matches!(
                    mpidbg_core::parse_gdb_numeric(&cv.buckets[0].1),
                    mpidbg_core::ParsedValue::Nan | mpidbg_core::ParsedValue::Inf
                );
            if single_finite {
                continue;
            }
            let w = mpidbg_core::stats_from_buckets(
                &cv.name,
                &cv.buckets,
                world,
                mpidbg_core::DEFAULT_STATS_BINS,
            );
            if w.count == 0 && w.nan_ranks.is_empty() && w.inf_ranks.is_empty() {
                continue; // non-numeric (structs, strings, pointers)
            }
            let spark = mpidbg_core::sparkline(&w, 32);
            self.local_stats.insert(
                cv.name.clone(),
                LocalStats {
                    spark,
                    summary: mpidbg_core::summarize(&w),
                },
            );
        }
    }

    /// Translates a gutter toggle into the engine command that plants or removes the breakpoint.
    pub fn breakpoint_toggle_command(&self, file: &str, line: u32) -> String {
        let key = Self::normalize_file_key(file);
        match self.breakpoint_ids.get(&(key.clone(), line)) {
            Some(id) => format!("delete {id}"),
            None => format!("break {key}:{line}"),
        }
    }

    /// Keeps the selected Parallel Stack Tree row inside a viewport of `height` rows.
    pub fn ensure_stack_selection_visible(&mut self, height: usize) {
        let h = height.max(1);
        if self.selected_tree_idx < self.stack_scroll {
            self.stack_scroll = self.selected_tree_idx;
        } else if self.selected_tree_idx >= self.stack_scroll + h {
            self.stack_scroll = self.selected_tree_idx + 1 - h;
        }
        let max_scroll = self.visible_tree_rows.len().saturating_sub(h);
        self.stack_scroll = self.stack_scroll.min(max_scroll);
    }

    /// Root-to-node `CallSiteKey` path of `id` in the current tree (needs `tree_parents`).
    fn node_path(&self, id: usize) -> Vec<CallSiteKey> {
        let nodes = self.stack_tree.nodes();
        let mut path = Vec::new();
        let mut cur = Some(id);
        while let Some(c) = cur {
            let Some(n) = nodes.get(c) else { break };
            path.push(n.key.clone());
            cur = self.tree_parents.get(c).copied().flatten();
        }
        path.reverse();
        path
    }

    pub fn set_stack_tree(&mut self, tree: ParallelStackTree) {
        // Remember the selection by path (ids are reassigned with every fetched tree).
        let selected_path = self
            .visible_tree_rows
            .get(self.selected_tree_idx)
            .map(|r| self.node_path(r.node_id));
        self.stack_tree = tree;
        let nodes = self.stack_tree.nodes();
        self.tree_rank_labels = nodes
            .iter()
            .map(|n| {
                let full = format_rank_ranges(&n.ranks);
                if full.chars().count() > 28 {
                    let head: String = full.chars().take(26).collect();
                    format!("{head}…]")
                } else {
                    full
                }
            })
            .collect();
        self.tree_parents = vec![None; nodes.len()];
        for n in nodes {
            for &c in &n.children {
                if let Some(slot) = self.tree_parents.get_mut(c) {
                    *slot = Some(n.id);
                }
            }
        }
        // Re-derive id-based collapse state from the path-keyed set; drop paths that vanished.
        let mut by_path: HashMap<Vec<CallSiteKey>, usize> = HashMap::new();
        for id in 0..self.stack_tree.nodes().len() {
            by_path.insert(self.node_path(id), id);
        }
        self.collapsed_paths.retain(|p| by_path.contains_key(p));
        self.collapsed_nodes = self.collapsed_paths.iter().map(|p| by_path[p]).collect();
        self.rebuild_visible_tree();
        // Restore the selection on the same path, else its deepest surviving ancestor.
        if let Some(mut path) = selected_path {
            let mut found = None;
            while !path.is_empty() {
                if let Some(&id) = by_path.get(&path) {
                    if let Some(i) = self.visible_tree_rows.iter().position(|r| r.node_id == id) {
                        found = Some(i);
                        break;
                    }
                }
                path.pop();
            }
            if let Some(i) = found {
                self.selected_tree_idx = i;
            }
        }
        if self.selected_tree_idx >= self.visible_tree_rows.len() {
            self.selected_tree_idx = self.visible_tree_rows.len().saturating_sub(1);
        }
    }

    pub fn rebuild_visible_tree(&mut self) {
        self.visible_tree_rows.clear();
        let roots: Vec<usize> = self.stack_tree.roots().to_vec();
        for r in roots {
            self.append_visible_subtree(r, 0);
        }
    }

    fn append_visible_subtree(&mut self, node_id: usize, depth: usize) {
        let Some(node) = self.stack_tree.nodes().get(node_id) else {
            return;
        };
        let has_children = !node.children.is_empty();
        let is_collapsed = self.collapsed_nodes.contains(&node_id);
        let children = node.children.clone();
        self.visible_tree_rows.push(VisibleStackRow {
            node_id,
            depth,
            has_children,
            is_collapsed,
        });
        if has_children && !is_collapsed {
            for cid in children {
                self.append_visible_subtree(cid, depth + 1);
            }
        }
    }

    /// Returns `all_locals` filtered to `self.focused_ranks` so focusing a stack branch
    /// updates the Locals pane instantaneously.
    pub fn focused_locals(&self) -> Vec<CollapsedVar> {
        if self.focused_ranks.is_empty() {
            return self.all_locals.clone();
        }
        let mut out = Vec::new();
        for cv in &self.all_locals {
            let mut filtered_buckets = Vec::new();
            for (rs, val) in &cv.buckets {
                let inter = rs & &self.focused_ranks;
                if !inter.is_empty() {
                    filtered_buckets.push((inter, val.clone()));
                }
            }
            if !filtered_buckets.is_empty() {
                out.push(CollapsedVar {
                    name: cv.name.clone(),
                    var_type: cv.var_type.clone(),
                    is_arg: cv.is_arg,
                    buckets: filtered_buckets,
                });
            }
        }
        out
    }

    /// Activates (`Enter` / click) the currently selected `ParallelStackTree` row:
    /// focuses its `RankSet`, jumps Source Viewer to its file & primary line, and updates Locals!
    pub fn activate_selected_stack_row(&mut self) -> UiAction {
        let Some(row) = self.visible_tree_rows.get(self.selected_tree_idx) else {
            return UiAction::None;
        };
        let node_id = row.node_id;
        let Some(node) = self.stack_tree.nodes().get(node_id).cloned() else {
            return UiAction::None;
        };

        let range_expr = format_rank_ranges(&node.ranks);
        self.focused_name = range_expr;
        self.focused_ranks = node.ranks.clone();
        self.recompute_local_stats();

        if let Some(path) = node.fullname.as_deref().or(node.key.file.as_deref()) {
            let ln = node.primary_line().unwrap_or(1);
            self.jump_to_source(path, ln);
        }

        UiAction::FocusStackNode {
            node_id,
            ranks: node.ranks,
        }
    }

    pub fn handle_key_event(&mut self, key: KeyEvent) -> UiAction {
        if key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('c') {
            return UiAction::Quit;
        }

        if self.input_mode == InputMode::CommandInput {
            return match key.code {
                KeyCode::Esc => {
                    self.input_mode = InputMode::Normal;
                    self.history_idx = None;
                    UiAction::None
                }
                KeyCode::Enter => {
                    let line = self.cmd_input.trim().to_string();
                    self.cmd_input.clear();
                    self.input_mode = InputMode::Normal;
                    self.history_idx = None;
                    if line.is_empty() {
                        UiAction::None
                    } else {
                        self.cmd_history.push(line.clone());
                        UiAction::ExecuteCommand(line)
                    }
                }
                KeyCode::Backspace => {
                    self.cmd_input.pop();
                    UiAction::None
                }
                KeyCode::Up => {
                    if !self.cmd_history.is_empty() {
                        let next_i = match self.history_idx {
                            Some(i) => i.saturating_sub(1),
                            None => self.cmd_history.len() - 1,
                        };
                        self.history_idx = Some(next_i);
                        self.cmd_input = self.cmd_history[next_i].clone();
                    }
                    UiAction::None
                }
                KeyCode::Down => {
                    if let Some(i) = self.history_idx {
                        if i + 1 < self.cmd_history.len() {
                            self.history_idx = Some(i + 1);
                            self.cmd_input = self.cmd_history[i + 1].clone();
                        } else {
                            self.history_idx = None;
                            self.cmd_input.clear();
                        }
                    }
                    UiAction::None
                }
                KeyCode::Char(ch) => {
                    self.cmd_input.push(ch);
                    UiAction::None
                }
                _ => UiAction::None,
            };
        }

        // Comparison modal owns the keyboard while open.
        if let Some(cv) = self.compare.as_mut() {
            use crate::compare::{CompareMode, CompareSort};
            let page = 10;
            match key.code {
                KeyCode::Esc | KeyCode::Char('q') | KeyCode::Char('v') => self.compare = None,
                KeyCode::Up | KeyCode::Char('k') => cv.selected = cv.selected.saturating_sub(1),
                KeyCode::Down | KeyCode::Char('j') => cv.select(cv.selected + 1),
                KeyCode::PageUp => cv.selected = cv.selected.saturating_sub(page),
                KeyCode::PageDown => cv.select(cv.selected + page),
                KeyCode::Tab | KeyCode::Char('t') => {
                    cv.mode = if cv.mode == CompareMode::Histogram && !cv.rows.is_empty() {
                        CompareMode::Table
                    } else {
                        CompareMode::Histogram
                    };
                    cv.selected = 0;
                    cv.scroll = 0;
                }
                KeyCode::Char('s') => {
                    cv.sort = if cv.sort == CompareSort::Rank {
                        CompareSort::Value
                    } else {
                        CompareSort::Rank
                    };
                    cv.resort();
                }
                KeyCode::Enter => {
                    if let Some(cmd) = cv.selected_focus_command() {
                        self.compare = None;
                        return UiAction::ExecuteCommand(cmd);
                    }
                }
                _ => {}
            }
            return UiAction::None;
        }

        // `F8` overlay owns the keyboard while open.
        if self.msgq_view.is_some() {
            let len = self.msgq_view.as_ref().map(|v| v.lines.len()).unwrap_or(0);
            match key.code {
                KeyCode::Esc | KeyCode::F(8) | KeyCode::Char('q') => self.msgq_view = None,
                KeyCode::Up | KeyCode::Char('k') => {
                    self.msgq_scroll = self.msgq_scroll.saturating_sub(1)
                }
                KeyCode::Down | KeyCode::Char('j') => {
                    self.msgq_scroll = (self.msgq_scroll + 1).min(len.saturating_sub(1))
                }
                KeyCode::PageUp => self.msgq_scroll = self.msgq_scroll.saturating_sub(10),
                KeyCode::PageDown => {
                    self.msgq_scroll = (self.msgq_scroll + 10).min(len.saturating_sub(1))
                }
                KeyCode::Char('r') => return UiAction::ShowMessageQueues,
                _ => {}
            }
            return UiAction::None;
        }

        // `H` / `F9` Memory / Heap overlay owns the keyboard while open.
        if self.heap_overlay_view.is_some() {
            let len = self
                .heap_overlay_view
                .as_ref()
                .map(|v| v.lines.len())
                .unwrap_or(0);
            match key.code {
                KeyCode::Esc | KeyCode::F(9) | KeyCode::Char('q') | KeyCode::Char('H') => {
                    self.heap_overlay_view = None
                }
                KeyCode::Up | KeyCode::Char('k') => {
                    self.heap_overlay_scroll = self.heap_overlay_scroll.saturating_sub(1)
                }
                KeyCode::Down | KeyCode::Char('j') => {
                    self.heap_overlay_scroll =
                        (self.heap_overlay_scroll + 1).min(len.saturating_sub(1))
                }
                KeyCode::PageUp => {
                    self.heap_overlay_scroll = self.heap_overlay_scroll.saturating_sub(10)
                }
                KeyCode::PageDown => {
                    self.heap_overlay_scroll =
                        (self.heap_overlay_scroll + 10).min(len.saturating_sub(1))
                }
                KeyCode::Char('r') => return UiAction::ShowHeapView,
                _ => {}
            }
            return UiAction::None;
        }

        // `B` / `F7` Breakpoints & Watchpoints overlay owns the keyboard while open.
        if self.breakpoints_overlay.is_some() {
            let len = self.breakpoints.len();
            let selected = self
                .breakpoints_overlay
                .as_ref()
                .map(|o| o.selected)
                .unwrap_or(0);
            match key.code {
                KeyCode::Esc | KeyCode::F(7) | KeyCode::Char('q') | KeyCode::Char('B') => {
                    self.breakpoints_overlay = None;
                }
                KeyCode::Up | KeyCode::Char('k') => {
                    if let Some(ov) = self.breakpoints_overlay.as_mut() {
                        ov.selected = ov.selected.saturating_sub(1);
                    }
                }
                KeyCode::Down | KeyCode::Char('j') => {
                    if len > 0 {
                        if let Some(ov) = self.breakpoints_overlay.as_mut() {
                            ov.selected = (ov.selected + 1).min(len - 1);
                        }
                    }
                }
                KeyCode::PageUp => {
                    if let Some(ov) = self.breakpoints_overlay.as_mut() {
                        ov.selected = ov.selected.saturating_sub(10);
                    }
                }
                KeyCode::PageDown => {
                    if len > 0 {
                        if let Some(ov) = self.breakpoints_overlay.as_mut() {
                            ov.selected = (ov.selected + 10).min(len - 1);
                        }
                    }
                }
                KeyCode::Char('d') | KeyCode::Delete | KeyCode::Backspace => {
                    if let Some(bp) = self.breakpoints.get(selected) {
                        let id = bp.id;
                        return UiAction::ExecuteCommand(format!("delete {id}"));
                    }
                }
                KeyCode::Enter => {
                    if let Some(bp) = self.breakpoints.get(selected).cloned() {
                        if let Some((fpart, lpart)) = bp.location.rsplit_once(':') {
                            if let Ok(ln) = lpart.trim().parse::<u32>() {
                                self.breakpoints_overlay = None;
                                self.jump_to_source(fpart.trim(), ln);
                                self.active_pane = ActivePane::Source;
                            }
                        }
                    }
                }
                KeyCode::Char('a') => {
                    self.breakpoints_overlay = None;
                    self.input_mode = InputMode::CommandInput;
                    self.cmd_input = "break ".into();
                }
                KeyCode::Char('w') => {
                    self.breakpoints_overlay = None;
                    self.input_mode = InputMode::CommandInput;
                    self.cmd_input = "watch ".into();
                }
                _ => {}
            }
            return UiAction::None;
        }

        // `D` Disassembly overlay owns the keyboard while open.
        if self.disas_overlay_view.is_some() {
            let len = self
                .disas_overlay_view
                .as_ref()
                .map(|v| v.lines.len())
                .unwrap_or(0);
            match key.code {
                KeyCode::Esc | KeyCode::Char('q') | KeyCode::Char('D') => {
                    self.disas_overlay_view = None;
                }
                KeyCode::Up | KeyCode::Char('k') => {
                    self.disas_overlay_scroll = self.disas_overlay_scroll.saturating_sub(1);
                }
                KeyCode::Down | KeyCode::Char('j') => {
                    self.disas_overlay_scroll =
                        (self.disas_overlay_scroll + 1).min(len.saturating_sub(1));
                }
                KeyCode::PageUp => {
                    self.disas_overlay_scroll = self.disas_overlay_scroll.saturating_sub(10);
                }
                KeyCode::PageDown => {
                    self.disas_overlay_scroll =
                        (self.disas_overlay_scroll + 10).min(len.saturating_sub(1));
                }
                KeyCode::Char('r') => return UiAction::ShowDisassembly,
                _ => {}
            }
            return UiAction::None;
        }

        // `R` cross-rank Registers overlay owns the keyboard while open.
        if self.regs_overlay_view.is_some() {
            let len = self
                .regs_overlay_view
                .as_ref()
                .map(|v| v.lines.len())
                .unwrap_or(0);
            match key.code {
                KeyCode::Esc | KeyCode::Char('q') | KeyCode::Char('R') => {
                    self.regs_overlay_view = None;
                }
                KeyCode::Up | KeyCode::Char('k') => {
                    self.regs_overlay_scroll = self.regs_overlay_scroll.saturating_sub(1);
                }
                KeyCode::Down | KeyCode::Char('j') => {
                    self.regs_overlay_scroll =
                        (self.regs_overlay_scroll + 1).min(len.saturating_sub(1));
                }
                KeyCode::PageUp => {
                    self.regs_overlay_scroll = self.regs_overlay_scroll.saturating_sub(10);
                }
                KeyCode::PageDown => {
                    self.regs_overlay_scroll =
                        (self.regs_overlay_scroll + 10).min(len.saturating_sub(1));
                }
                KeyCode::Char('r') => return UiAction::ShowRegisters,
                _ => {}
            }
            return UiAction::None;
        }

        // Normal-mode global shortcuts come from the (configurable) key map.
        if let Some(action) = self.keymap.lookup(&key) {
            // Locals-pane actions only apply there; elsewhere the key falls through.
            let locals_only = matches!(
                action,
                Action::Outliers
                    | Action::Compare
                    | Action::Stats
                    | Action::PtrInfo
                    | Action::Watch
            );
            if !locals_only || self.active_pane == ActivePane::Locals {
                return self.run_action(action);
            }
        }

        // Pane-specific navigation
        match self.active_pane {
            ActivePane::StackTree => match key.code {
                KeyCode::Up | KeyCode::Char('k') => {
                    self.selected_tree_idx = self.selected_tree_idx.saturating_sub(1);
                    UiAction::None
                }
                KeyCode::Down | KeyCode::Char('j') => {
                    if self.selected_tree_idx + 1 < self.visible_tree_rows.len() {
                        self.selected_tree_idx += 1;
                    }
                    UiAction::None
                }
                KeyCode::Char(' ') | KeyCode::Left | KeyCode::Right => {
                    if let Some(row) = self.visible_tree_rows.get(self.selected_tree_idx) {
                        if row.has_children {
                            let nid = row.node_id;
                            let path = self.node_path(nid);
                            if self.collapsed_nodes.remove(&nid) {
                                self.collapsed_paths.remove(&path);
                            } else {
                                self.collapsed_nodes.insert(nid);
                                self.collapsed_paths.insert(path);
                            }
                            self.rebuild_visible_tree();
                        }
                    }
                    UiAction::None
                }
                KeyCode::Enter => self.activate_selected_stack_row(),
                _ => UiAction::None,
            },
            ActivePane::Source => {
                let max_line = self
                    .current_source_lines()
                    .map(|l| l.len() as u32)
                    .unwrap_or(1)
                    .max(1);
                match key.code {
                    KeyCode::Up | KeyCode::Char('k') => {
                        self.cursor_line = self.cursor_line.saturating_sub(1).max(1);
                        self.ensure_cursor_visible();
                        UiAction::None
                    }
                    KeyCode::Down | KeyCode::Char('j') => {
                        self.cursor_line = (self.cursor_line + 1).min(max_line);
                        self.ensure_cursor_visible();
                        UiAction::None
                    }
                    KeyCode::PageUp => {
                        self.cursor_line = self.cursor_line.saturating_sub(15).max(1);
                        self.ensure_cursor_visible();
                        UiAction::None
                    }
                    KeyCode::PageDown => {
                        self.cursor_line = (self.cursor_line + 15).min(max_line);
                        self.ensure_cursor_visible();
                        UiAction::None
                    }
                    KeyCode::Char('b') | KeyCode::Enter => {
                        if let Some(fk) = &self.current_file_key {
                            return UiAction::ToggleBreakpoint {
                                file: fk.clone(),
                                line: self.cursor_line,
                            };
                        }
                        UiAction::None
                    }
                    _ => UiAction::None,
                }
            }
            ActivePane::Locals => {
                let count = self.focused_locals().len();
                match key.code {
                    KeyCode::Up | KeyCode::Char('k') => {
                        self.selected_local_idx = self.selected_local_idx.saturating_sub(1);
                        UiAction::None
                    }
                    KeyCode::Down | KeyCode::Char('j') => {
                        if self.selected_local_idx + 1 < count {
                            self.selected_local_idx += 1;
                        }
                        UiAction::None
                    }
                    KeyCode::Enter => match self.focused_locals().get(self.selected_local_idx) {
                        Some(cv) => UiAction::ExecuteCommand(format!("print {}", cv.name)),
                        None => UiAction::None,
                    },
                    _ => UiAction::None,
                }
            }
            ActivePane::Console => match key.code {
                KeyCode::Enter | KeyCode::Char('i') => {
                    self.input_mode = InputMode::CommandInput;
                    UiAction::None
                }
                _ => UiAction::None,
            },
        }
    }

    /// Runs a keymap action (shared by key presses and bottom-bar button clicks).
    pub fn run_action(&mut self, action: Action) -> UiAction {
        match action {
            Action::MsgQueues => UiAction::ShowMessageQueues,
            Action::HeapView => UiAction::ShowHeapView,
            Action::BreakpointsView => {
                self.breakpoints_overlay = Some(BreakpointsOverlayState {
                    selected: 0,
                    scroll: 0,
                });
                UiAction::None
            }
            Action::DisassemblyView => UiAction::ShowDisassembly,
            Action::RegistersView => UiAction::ShowRegisters,
            Action::RunToCursor => {
                if let Some(fk) = &self.current_file_key {
                    UiAction::ExecuteCommand(format!("until {fk}:{}", self.cursor_line))
                } else {
                    UiAction::None
                }
            }
            Action::Quit => UiAction::Quit,
            Action::Command => {
                self.input_mode = InputMode::CommandInput;
                self.cmd_input.clear();
                UiAction::None
            }
            Action::PaneNext => {
                self.active_pane = self.active_pane.next();
                UiAction::None
            }
            Action::PanePrev => {
                self.active_pane = self.active_pane.prev();
                UiAction::None
            }
            Action::Continue => UiAction::ExecuteCommand("continue".into()),
            Action::Interrupt => UiAction::ExecuteCommand("interrupt".into()),
            Action::Next => UiAction::ExecuteCommand("next".into()),
            Action::Step => UiAction::ExecuteCommand("step".into()),
            Action::Finish => UiAction::ExecuteCommand("finish".into()),
            Action::Outliers
            | Action::Compare
            | Action::Stats
            | Action::PtrInfo
            | Action::Watch => {
                // Locals-pane commands act on the selected variable.
                let Some(cv) = self.focused_locals().get(self.selected_local_idx).cloned() else {
                    return UiAction::None;
                };
                match action {
                    Action::Outliers => UiAction::ExecuteCommand(format!("outliers {}", cv.name)),
                    Action::Stats => UiAction::ExecuteCommand(format!("stats {}", cv.name)),
                    Action::PtrInfo => UiAction::ExecuteCommand(format!("ptrinfo {}", cv.name)),
                    Action::Watch => UiAction::ExecuteCommand(format!("watch {}", cv.name)),
                    _ => {
                        self.compare = Some(crate::compare::CompareView::build(
                            &cv.name,
                            cv.var_type.clone(),
                            &cv.buckets,
                        ));
                        UiAction::None
                    }
                }
            }
        }
    }

    /// Bottom-bar button click: a keymap action name, or `enter`.
    pub fn press_hint_button(&mut self, name: &str) -> UiAction {
        if name == "enter" {
            return self.handle_key_event(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        }
        match Action::from_name(name) {
            // Locals-pane buttons make sense only when that pane has the focus.
            Some(
                a @ (Action::Outliers
                | Action::Compare
                | Action::Stats
                | Action::PtrInfo
                | Action::Watch),
            ) => {
                self.active_pane = ActivePane::Locals;
                self.run_action(a)
            }
            Some(a) => self.run_action(a),
            None => UiAction::None,
        }
    }

    pub fn handle_mouse_event(&mut self, mouse: MouseEvent) -> UiAction {
        let x = mouse.column;
        let y = mouse.row;
        let contains = |r: Rect| x >= r.x && x < r.x + r.width && y >= r.y && y < r.y + r.height;

        if self.compare.is_some() {
            if let MouseEventKind::Down(MouseButton::Left) = mouse.kind {
                let list = self.layout_rects.compare_list;
                if contains(list) {
                    if let Some(cv) = self.compare.as_mut() {
                        let idx = cv.scroll + (y - list.y) as usize;
                        if idx < cv.len() {
                            cv.select(idx);
                            if let Some(cmd) = cv.selected_focus_command() {
                                self.compare = None;
                                return UiAction::ExecuteCommand(cmd);
                            }
                        }
                    }
                }
            }
            return UiAction::None;
        }

        match mouse.kind {
            MouseEventKind::Down(MouseButton::Left) => {
                // 0. Bottom key-hint buttons act exactly like the corresponding key press.
                if let Some((_, label)) = self
                    .layout_rects
                    .hint_buttons
                    .iter()
                    .find(|(r, _)| contains(*r))
                {
                    let label = label.clone();
                    return self.press_hint_button(&label);
                }
                // 1. Check Process Group tabs in top bar
                for (tab_rect, group_name) in &self.layout_rects.group_tabs {
                    if contains(*tab_rect) {
                        return UiAction::ExecuteCommand(format!("focus {group_name}"));
                    }
                }
                // 2. Stack Tree click -> focus pane + select & activate branch!
                let sp = self.layout_rects.stack_pane;
                if contains(sp) {
                    self.active_pane = ActivePane::StackTree;
                    if y > sp.y && y + 1 < sp.y + sp.height {
                        let clicked_row = self.stack_scroll + (y - sp.y - 1) as usize;
                        if clicked_row < self.visible_tree_rows.len() {
                            self.selected_tree_idx = clicked_row;
                            return self.activate_selected_stack_row();
                        }
                    }
                    return UiAction::None;
                }
                // 3. Source Viewer click -> focus pane; clicking gutter toggles breakpoint!
                let src = self.layout_rects.source_pane;
                if contains(src) {
                    self.active_pane = ActivePane::Source;
                    if y > src.y && y + 1 < src.y + src.height {
                        let clicked_line = self.scroll_top_line + (y - src.y - 1) as u32;
                        let max_line = self
                            .current_source_lines()
                            .map(|l| l.len() as u32)
                            .unwrap_or(1)
                            .max(1);
                        if clicked_line <= max_line {
                            self.cursor_line = clicked_line;
                            // Leftmost columns of the Source inner area are the breakpoint/stop/line gutter
                            if x < src.x + 1 + SOURCE_GUTTER_WIDTH {
                                if let Some(fk) = &self.current_file_key {
                                    return UiAction::ToggleBreakpoint {
                                        file: fk.clone(),
                                        line: clicked_line,
                                    };
                                }
                            }
                        }
                    }
                    return UiAction::None;
                }
                if contains(self.layout_rects.locals_pane) {
                    self.active_pane = ActivePane::Locals;
                    return UiAction::None;
                }
                if contains(self.layout_rects.console_pane) {
                    self.active_pane = ActivePane::Console;
                    self.input_mode = InputMode::CommandInput;
                    return UiAction::None;
                }
                UiAction::None
            }
            MouseEventKind::ScrollUp => {
                if contains(self.layout_rects.source_pane) {
                    self.scroll_top_line = self.scroll_top_line.saturating_sub(3).max(1);
                    self.cursor_line = self.cursor_line.saturating_sub(3).max(1);
                } else if contains(self.layout_rects.stack_pane) {
                    self.selected_tree_idx = self.selected_tree_idx.saturating_sub(1);
                }
                UiAction::None
            }
            MouseEventKind::ScrollDown => {
                if contains(self.layout_rects.source_pane) {
                    let max_line = self
                        .current_source_lines()
                        .map(|l| l.len() as u32)
                        .unwrap_or(1)
                        .max(1);
                    self.scroll_top_line = (self.scroll_top_line + 3).min(max_line);
                    self.cursor_line = (self.cursor_line + 3).min(max_line);
                } else if contains(self.layout_rects.stack_pane)
                    && self.selected_tree_idx + 1 < self.visible_tree_rows.len()
                {
                    self.selected_tree_idx += 1;
                }
                UiAction::None
            }
            _ => UiAction::None,
        }
    }
}

/// Builds a compact Unicode Sparkline (`▁▂▃▄▅▆▇█`) across per-rank numeric values when >1 distinct
/// numeric value or `NaN`/`Inf` is present across ranks.
pub fn build_inline_sparkline(
    buckets: &[(RankSet, String)],
    focused: &RankSet,
    max_width: usize,
) -> Option<(String, bool)> {
    if buckets.len() <= 1 && !buckets.iter().any(|(_, v)| is_non_finite_str(v)) {
        return None;
    }

    let mut per_rank: BTreeMap<u32, f64> = BTreeMap::new();
    let mut has_nan_or_inf = false;
    for (rs, raw_val) in buckets {
        let tok = raw_val.split_whitespace().next().unwrap_or(raw_val);
        if is_non_finite_str(tok) {
            has_nan_or_inf = true;
            for r in rs.iter() {
                if focused.is_empty() || focused.contains(r) {
                    per_rank.insert(r, f64::NAN);
                }
            }
        } else if let Ok(v) = tok.parse::<f64>() {
            if !v.is_finite() {
                has_nan_or_inf = true;
            }
            for r in rs.iter() {
                if focused.is_empty() || focused.contains(r) {
                    per_rank.insert(r, v);
                }
            }
        } else {
            return None;
        }
    }

    if per_rank.len() < 2 {
        return None;
    }

    let finite_vals: Vec<f64> = per_rank
        .values()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    let (min_v, max_v) = if finite_vals.is_empty() {
        (0.0, 1.0)
    } else {
        let lo = finite_vals.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = finite_vals
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        (lo, hi)
    };

    const BARS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
    let vals: Vec<f64> = per_rank.values().copied().collect();
    let bins = vals.len().min(max_width.max(4));
    let mut spark = String::with_capacity(bins * 3);
    for b in 0..bins {
        let start = b * vals.len() / bins;
        let end = ((b + 1) * vals.len() / bins).max(start + 1);
        let slice = &vals[start..end];
        if slice.iter().any(|v| !v.is_finite()) {
            spark.push('!');
        } else {
            let bucket_max = slice.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let idx = if (max_v - min_v).abs() < f64::EPSILON {
                3
            } else {
                (((bucket_max - min_v) / (max_v - min_v)) * 7.0).round() as usize
            };
            spark.push(BARS[idx.min(7)]);
        }
    }
    Some((spark, has_nan_or_inf))
}

pub fn is_non_finite_str(s: &str) -> bool {
    let low = s.trim().to_ascii_lowercase();
    low == "nan" || low == "-nan" || low == "inf" || low == "-inf" || low == "+inf"
}
