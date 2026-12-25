//! Call-path prefix tree (`STAT` / Linaro DDT *Parallel Stack View* style).
//!
//! Merges per-rank stack traces (from root `main`/`MAIN__` down to leaf `PC`)
//! into a single tree annotated with `RankSet` (`RoaringBitmap`) bitmaps at
//! every frame node, immediately exposing control-flow divergence.
//!
//! Design insight:
//! Each node is keyed by `(func, file, caller_line)` rather than the frame's own
//! internal `line`. This guarantees:
//! 1. `main` stays a single unified root across all ranks even when ranks branch
//!    at different lines inside `main`!
//! 2. Two distinct calls to `MPI_Send` from `main:100` vs `main:200` still split
//!    cleanly as distinct children of `main`.
//! 3. Ranks caught on adjacent lines inside the same leaf spin-loop coalesce into
//!    one leaf node while recording the observed source line range for Source View.

use crate::format_rank_ranges;
use mpidbg_protocol::{RankSet, StackFrameWire};
use std::collections::{BTreeSet, HashMap};

/// Normalized call-edge identity used to merge equivalent frames across ranks.
/// Instruction `addr` is intentionally excluded so ASLR offsets across nodes/ranks
/// never prevent merging.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CallSiteKey {
    pub func: String,
    pub file: Option<String>,
    /// Source line in the *parent* frame that invoked this frame (if known).
    pub caller_line: Option<u32>,
}

/// Lexically normalizes a source path (collapses `.`, `..`, duplicate `/`, strips leading `./`)
/// while preserving directory components so same-basename files in different directories
/// (`a/util.c` vs `b/util.c`) stay distinct (`WI-103`).
pub fn clean_source_path(raw: &str) -> String {
    let abs = raw.starts_with('/');
    let mut parts: Vec<&str> = Vec::new();
    for comp in raw.split('/') {
        match comp {
            "" | "." => {}
            ".." => {
                if let Some(&last) = parts.last() {
                    if last != ".." {
                        parts.pop();
                    } else if !abs {
                        parts.push("..");
                    }
                } else if !abs {
                    parts.push("..");
                }
            }
            c => parts.push(c),
        }
    }
    if abs {
        format!("/{}", parts.join("/"))
    } else if parts.is_empty() {
        raw.to_string()
    } else {
        parts.join("/")
    }
}

/// True when `shorter` equals `longer` or is a clean path-boundary suffix of `longer`
/// (e.g. `main.c` or `src/main.c` is a suffix of `/repo/src/main.c`, whereas `a/util.c` is NOT a
/// suffix of `b/util.c`).
fn is_path_suffix(shorter: &str, longer: &str) -> bool {
    if shorter == longer {
        return true;
    }
    longer
        .strip_suffix(shorter)
        .is_some_and(|prefix| prefix.ends_with('/'))
}

/// Returns the last `n` slash-separated components of `path`.
pub fn trailing_path_components(path: &str, n: usize) -> String {
    let comps: Vec<&str> = path.split('/').filter(|c| !c.is_empty()).collect();
    if comps.len() <= n {
        comps.join("/")
    } else {
        comps[comps.len() - n..].join("/")
    }
}

/// Computes the shortest unambiguous display label for each source path in `paths`:
/// unique basenames shorten to `file.c`, while colliding basenames expand to the minimum trailing
/// directory components needed to distinguish them (`a/util.c` vs `b/util.c`, `WI-103`).
pub fn disambiguate_source_paths<'a>(
    paths: impl IntoIterator<Item = &'a str>,
) -> HashMap<String, String> {
    let mut by_base: HashMap<String, BTreeSet<String>> = HashMap::new();
    for p in paths {
        let clean = clean_source_path(p);
        let base = clean.rsplit('/').next().unwrap_or(&clean).to_string();
        by_base.entry(base).or_default().insert(clean);
    }
    let mut out = HashMap::new();
    for (base, group) in by_base {
        if group.len() <= 1 {
            for p in group {
                out.insert(p, base.clone());
            }
            continue;
        }
        let max_depth = group
            .iter()
            .map(|p| p.split('/').filter(|c| !c.is_empty()).count())
            .max()
            .unwrap_or(1);
        let mut chosen_k = max_depth;
        for k in 2..=max_depth {
            let mut seen = std::collections::HashSet::new();
            if group
                .iter()
                .all(|p| seen.insert(trailing_path_components(p, k)))
            {
                chosen_k = k;
                break;
            }
        }
        for p in group {
            let label = trailing_path_components(&p, chosen_k);
            out.insert(p, label);
        }
    }
    out
}

impl CallSiteKey {
    pub fn from_wire(f: &StackFrameWire, caller_line: Option<u32>) -> Self {
        // Prefer full DWARF path when available so two files with the same basename in different
        // directories (`a/util.c` vs `b/util.c`) never collide (`WI-103`). Mixed unwinder/GDB
        // traces where one side only has a bare basename (`main.c` vs `src/main.c`) are coalesced
        // unambiguously during tree insertion.
        let file = f
            .fullname
            .as_deref()
            .or(f.file.as_deref())
            .map(clean_source_path);
        Self {
            func: normalize_func_name(&f.func),
            file,
            caller_line,
        }
    }
}

fn normalize_func_name(raw: &str) -> String {
    let trimmed = raw.strip_suffix("@plt").unwrap_or(raw);
    // Normalize glibc internal aliases like `__GI___nanosleep` -> `nanosleep` if desired,
    // while keeping MPI / PMPI and user symbols intact.
    if let Some(rest) = trimmed.strip_prefix("__GI___") {
        return rest.to_string();
    }
    if let Some(rest) = trimmed.strip_prefix("__GI_") {
        return rest.to_string();
    }
    trimmed.to_string()
}

fn is_pre_main_boilerplate(func: &str) -> bool {
    matches!(
        func,
        "_start"
            | "__libc_start_main"
            | "__libc_start_call_main"
            | "clone"
            | "clone3"
            | "start_thread"
    )
}

/// Functions that raise an error and abort or unwind (`WI-073`): PETSc's `PetscError` and its error handlers,
/// LAMMPS's `Error::one` / `Error::all` (also `universe_one` / `universe_all`). The frame that called one of them is
/// where the failure is; the handler itself is plumbing.
pub fn is_error_raise_func(func: &str) -> bool {
    let raw = func.trim().strip_suffix("@plt").unwrap_or(func.trim());
    let f = normalize_func_name(raw);
    // `LAMMPS_NS::Error::one(char const*, int, std::string const&)`: compare the name without its signature
    let name = f.split('(').next().unwrap_or(&f);
    name == "PetscError"
        || (name.starts_with("Petsc") && name.ends_with("ErrorHandler"))
        || [
            "Error::one",
            "Error::all",
            "Error::universe_one",
            "Error::universe_all",
        ]
        .iter()
        .any(|s| name.ends_with(s))
}

/// True if `func` is part of the Itanium C++ ABI exception-throwing or stack-unwinding runtime (`WI-063`).
pub fn is_cpp_unwind_func(func: &str) -> bool {
    let raw = func.trim().strip_suffix("@plt").unwrap_or(func.trim());
    let f = normalize_func_name(raw);
    raw.starts_with("_Unwind_")
        || f.starts_with("_Unwind_")
        || matches!(
            f.as_str(),
            "__gxx_personality_v0"
                | "__clang_call_terminate"
                | "__cxa_throw"
                | "__cxa_rethrow"
                | "__cxa_begin_catch"
                | "__cxa_end_catch"
                | "__cxa_call_unexpected"
                | "__cxa_allocate_exception"
                | "std::terminate"
        )
}

/// True if `func` is a demangled C++ destructor (`Foo::~Foo`, `(anonymous namespace)::Foo::~Foo`, or `~Foo`) (`WI-063`).
pub fn is_cpp_destructor_func(func: &str) -> bool {
    let trimmed = func.trim();
    trimmed.contains("::~") || trimmed.starts_with('~')
}

/// A C++ destructor reached during exception unwinding (`WI-063`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnwindDestructorSite {
    pub destructor: String,
    pub collective: Option<String>,
    pub ranks: RankSet,
}

/// True if `func` is a known C/C++/Fortran runtime, signal trampoline, syscall, MPI/PMPI, UCX,
/// OpenMP, or Python C-interpreter plumbing function rather than user application code (`WI-031`).
pub fn is_system_or_mpi_func(func: &str) -> bool {
    let raw = func.trim().strip_suffix("@plt").unwrap_or(func.trim());
    let f = normalize_func_name(raw);
    if f.is_empty() || f == "??" || is_pre_main_boilerplate(&f) || f.starts_with('[') {
        return true;
    }
    if is_error_raise_func(&f) || is_cpp_unwind_func(raw) {
        return true;
    }
    if matches!(
        f.as_str(),
        "__restore_rt"
            | "__kernel_rt_sigreturn"
            | "<signal handler called>"
            | "syscall"
            | "epoll_wait"
            | "epoll_pwait"
            | "poll"
            | "ppoll"
            | "select"
            | "pselect"
            | "nanosleep"
            | "clock_nanosleep"
            | "usleep"
            | "sleep"
            | "sched_yield"
            | "ioctl"
            | "read"
            | "write"
            | "recv"
            | "send"
            | "recvfrom"
            | "sendto"
            | "recvmsg"
            | "sendmsg"
            | "wait4"
            | "waitpid"
            | "abort"
            | "raise"
            | "kill"
            | "exit"
            | "_exit"
            | "_Exit"
            | "pause"
            | "futex"
            | "__lll_lock_wait"
            | "__cxa_throw"
            | "__cxa_rethrow"
            | "__cxa_allocate_exception"
            | "__cxa_begin_catch"
            | "__cxa_end_catch"
            | "std::terminate"
            | "coll_begin"
            | "coll_end"
            | "op_add"
            | "op_done"
            | "tracker_init"
            | "set_blocked"
    ) {
        return true;
    }
    let prefixes = [
        "MPI_",
        "PMPI_",
        "mpi_",
        "pmpi_",
        "OMPI_",
        "ompi_",
        "mca_",
        "opal_",
        "orte_",
        "prte_",
        "pmix_",
        "PMIx_",
        "MPIR_",
        "MPID_",
        "MPIDI_",
        "MPIDU_",
        "MPII_",
        "MPIC_",
        "MPL_",
        "ucp_",
        "uct_",
        "ucs_",
        "ucm_",
        "fi_",
        "ofi_",
        "psm2_",
        "psm3_",
        "oshmem_",
        "GOMP_",
        "gomp_",
        "__kmp_",
        "__kmpc_",
        "__GI_",
        "__libc_",
        "__pthread_",
        "pthread_",
        "_Unwind_",
        "crash_guard",
        "cg_",
        "mqt_",
        "mpidbg_",
        "_Py",
        "PyObject_",
        "PyEval_",
        "pyrun_",
        "cfunction_call",
        "method_vectorcall",
    ];
    prefixes
        .iter()
        .any(|p| raw.starts_with(p) || f.starts_with(p))
}

/// True if `path` points inside a system, compiler runtime, or MPI library source tree rather than user code (`WI-031`).
pub fn is_system_or_mpi_file(path: &str) -> bool {
    let p = path.to_ascii_lowercase();
    let markers = [
        "/glibc",
        "/sysdeps/",
        "/nptl/",
        "/usr/include/c++/",
        "/libstdc++",
        "/libgcc",
        "/libgomp",
        "/libomp",
        "/openmpi",
        "/ompi/",
        "/opal/",
        "/orte/",
        "/prrte/",
        "/mpich",
        "/ucx",
        "/pmix",
        "shims/crash_guard",
        "shims/pmpi_tracker",
        "shims/heap_tracker",
        "crash_guard",
        "msgq_tracker",
        "heap_tracker",
    ];
    markers.iter().any(|m| p.contains(m))
}

/// True if `frame` represents user application code rather than MPI/libc/runtime internals (`WI-031`).
pub fn is_user_frame(frame: &StackFrameWire) -> bool {
    if is_system_or_mpi_func(&frame.func) {
        return false;
    }
    if let Some(fl) = &frame.file {
        if is_system_or_mpi_file(fl) {
            return false;
        }
    }
    if let Some(full) = &frame.fullname {
        if is_system_or_mpi_file(full) {
            return false;
        }
    }
    true
}

/// Finds the index of the innermost user frame in a leaf-to-root (`level 0..N`) stack trace (`WI-031`).
/// Prefers user frames with DWARF `file` info, falling back to any user frame (e.g. `main`).
pub fn find_innermost_user_frame(frames: &[StackFrameWire]) -> Option<usize> {
    frames
        .iter()
        .position(|f| is_user_frame(f) && (f.file.is_some() || f.fullname.is_some()))
        .or_else(|| frames.iter().position(is_user_frame))
}

/// One child branch at a divergence point in `ParallelStackTree` (`WI-032`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DivergenceBranch {
    pub node_id: usize,
    pub ranks: RankSet,
    pub func: String,
    pub file: Option<String>,
    /// Line in the parent (LCA) frame where this branch was called (`call @line`).
    pub caller_line: Option<u32>,
    /// Representative leaf location where ranks on this branch are currently stopped/blocked.
    pub leaf_summary: String,
}

/// A Lowest Common Ancestor (LCA) branching point in `ParallelStackTree` where ranks split (`WI-032`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DivergencePoint {
    pub node_id: usize,
    pub func: String,
    pub file: Option<String>,
    pub fullname: Option<String>,
    pub ranks: RankSet,
    pub is_user_frame: bool,
    pub branches: Vec<DivergenceBranch>,
}

#[derive(Debug, Clone)]
pub struct StackTreeNode {
    pub id: usize,
    pub depth: usize,
    pub key: CallSiteKey,
    /// Full path to source file (from first contributing trace that resolved it), used by TUI Source View.
    pub fullname: Option<String>,
    /// Observed source lines within this frame across contributing ranks.
    pub lines: BTreeSet<u32>,
    /// All ranks whose call stack passes through this node.
    pub ranks: RankSet,
    /// Subset of `ranks` whose innermost frame (`level == 0`) stops at this exact node.
    pub stopped_here: RankSet,
    /// `(rank, thread)` pairs passing through this node (equals the rank count for main threads).
    pub threads: u64,
    pub children: Vec<usize>,
}

impl StackTreeNode {
    /// Representative line inside this frame (useful for jumping the TUI Source Pane).
    pub fn primary_line(&self) -> Option<u32> {
        self.lines.iter().next().copied()
    }

    pub fn display_location(&self) -> String {
        let short = self
            .key
            .file
            .as_deref()
            .map(|f| f.rsplit('/').next().unwrap_or(f));
        self.display_location_with_file(short)
    }

    pub fn display_location_with_labels(&self, labels: &HashMap<String, String>) -> String {
        let label = self.key.file.as_deref().map(|f| {
            labels
                .get(f)
                .map(String::as_str)
                .unwrap_or_else(|| f.rsplit('/').next().unwrap_or(f))
        });
        self.display_location_with_file(label)
    }

    fn display_location_with_file(&self, display_file: Option<&str>) -> String {
        let line_part = if self.lines.is_empty() {
            None
        } else if self.lines.len() == 1 {
            Some(format!("{}", self.lines.iter().next().unwrap()))
        } else {
            let first = self.lines.iter().next().unwrap();
            let last = self.lines.iter().next_back().unwrap();
            Some(format!("{first}-{last}"))
        };

        let base = match (display_file, line_part) {
            (Some(file), Some(lp)) => format!("{} ({file}:{lp})", self.key.func),
            (Some(file), None) => format!("{} ({file})", self.key.func),
            _ => self.key.func.clone(),
        };

        if let Some(cl) = self.key.caller_line {
            format!("{base} [call @{cl}]")
        } else {
            base
        }
    }
}

#[derive(Debug, Default, Clone)]
pub struct ParallelStackTree {
    nodes: Vec<StackTreeNode>,
    roots: Vec<usize>,
    child_lookup: HashMap<(Option<usize>, CallSiteKey), usize>,
    total_ranks: RankSet,
}

impl ParallelStackTree {
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts a stack trace (ordered innermost `level = 0` to outermost `level = N-1`,
    /// matching GDB's `-stack-list-frames` and `mpidbg-unwind` convention) shared by `ranks`.
    pub fn insert_trace(&mut self, ranks: &RankSet, leaf_to_root_frames: &[StackFrameWire]) {
        self.insert_thread_trace(ranks, leaf_to_root_frames, 1, None);
    }

    /// Inserts `threads_per_rank` identical thread stacks for each rank in `ranks`, optionally
    /// under a synthetic grouping root (e.g. `[OpenMP workers]`) so non-main threads never merge
    /// into the ranks' `main` paths (`WI-016`).
    pub fn insert_thread_trace(
        &mut self,
        ranks: &RankSet,
        leaf_to_root_frames: &[StackFrameWire],
        threads_per_rank: u64,
        group_root: Option<&str>,
    ) {
        if ranks.is_empty() || leaf_to_root_frames.is_empty() {
            return;
        }
        let weight = ranks.len() * threads_per_rank.max(1);
        let grouped: Vec<StackFrameWire>;
        let leaf_to_root_frames: &[StackFrameWire] = match group_root {
            Some(label) => {
                let mut v: Vec<StackFrameWire> = leaf_to_root_frames
                    .iter()
                    .filter(|f| !is_pre_main_boilerplate(&f.func))
                    .cloned()
                    .collect();
                v.push(StackFrameWire {
                    level: u32::MAX,
                    addr: 0,
                    func: label.to_string(),
                    file: None,
                    fullname: None,
                    line: None,
                });
                grouped = v;
                &grouped
            }
            None => leaf_to_root_frames,
        };
        self.total_ranks.union_assign(ranks);

        // Reverse to root -> leaf order and trim all pre-main C/Fortran runtime frames if `main`/`MAIN__` is present.
        let has_main = leaf_to_root_frames
            .iter()
            .any(|f| f.func == "main" || f.func == "MAIN__");

        let mut root_to_leaf: Vec<&StackFrameWire> = if has_main {
            leaf_to_root_frames
                .iter()
                .rev()
                .skip_while(|f| f.func != "main" && f.func != "MAIN__")
                .collect()
        } else {
            leaf_to_root_frames
                .iter()
                .rev()
                .filter(|f| !is_pre_main_boilerplate(&f.func))
                .collect()
        };

        if root_to_leaf.is_empty() {
            root_to_leaf.push(&leaf_to_root_frames[0]);
        }

        let mut parent: Option<usize> = None;
        let mut prev_frame_line: Option<u32> = None;
        let last_idx = root_to_leaf.len() - 1;

        for (depth, frame) in root_to_leaf.into_iter().enumerate() {
            let key = CallSiteKey::from_wire(frame, prev_frame_line);
            let lookup_key = (parent, key.clone());
            let matched = if let Some(&existing) = self.child_lookup.get(&lookup_key) {
                Some(existing)
            } else if let Some(ref new_file) = key.file {
                // Coalesce mixed unwinder/GDB paths when one is an unambiguous suffix of the other
                // (e.g. `main.c` vs `src/main.c` or `/repo/src/main.c`), while keeping distinct
                // directories (`a/util.c` vs `b/util.c`) separate (`WI-071`, `WI-103`).
                let siblings: &[usize] = match parent {
                    Some(pid) => &self.nodes[pid].children,
                    None => &self.roots,
                };
                let mut suffix_matches = siblings.iter().copied().filter(|&cid| {
                    let existing = &self.nodes[cid].key;
                    existing.func == key.func
                        && existing.caller_line == key.caller_line
                        && existing.file.as_deref().is_some_and(|ef| {
                            is_path_suffix(new_file, ef) || is_path_suffix(ef, new_file)
                        })
                });
                match (suffix_matches.next(), suffix_matches.next()) {
                    (Some(only), None) => Some(only),
                    _ => None,
                }
            } else {
                None
            };

            let node_id = if let Some(existing) = matched {
                let upgrade_file = {
                    let n = &self.nodes[existing];
                    match (&n.key.file, &key.file) {
                        (Some(ef), Some(nf)) if nf.len() > ef.len() && is_path_suffix(ef, nf) => {
                            Some(nf.clone())
                        }
                        _ => None,
                    }
                };
                if let Some(longer) = upgrade_file {
                    let old_key = self.nodes[existing].key.clone();
                    self.child_lookup.remove(&(parent, old_key));
                    self.nodes[existing].key.file = Some(longer);
                    let new_k = self.nodes[existing].key.clone();
                    self.child_lookup.insert((parent, new_k), existing);
                }
                let n = &mut self.nodes[existing];
                n.ranks.union_assign(ranks);
                n.threads += weight;
                if n.fullname.is_none() {
                    n.fullname = frame.fullname.clone();
                }
                if let Some(ln) = frame.line {
                    n.lines.insert(ln);
                }
                existing
            } else {
                let id = self.nodes.len();
                let mut lines = BTreeSet::new();
                if let Some(ln) = frame.line {
                    lines.insert(ln);
                }
                self.nodes.push(StackTreeNode {
                    id,
                    depth,
                    key,
                    fullname: frame.fullname.clone(),
                    lines,
                    ranks: ranks.clone(),
                    stopped_here: RankSet::empty(),
                    threads: weight,
                    children: Vec::new(),
                });
                self.child_lookup.insert(lookup_key, id);
                if let Some(pid) = parent {
                    self.nodes[pid].children.push(id);
                } else {
                    self.roots.push(id);
                }
                id
            };

            if depth == last_idx {
                self.nodes[node_id].stopped_here.union_assign(ranks);
            }
            parent = Some(node_id);
            prev_frame_line = frame.line;
        }
    }

    /// Sorts roots and every node's children by descending rank count (then function name)
    /// so majority execution paths appear first and outlier ranks stand out cleanly.
    pub fn finalize_order(&mut self) {
        let rank_counts: Vec<(u64, String)> = self
            .nodes
            .iter()
            .map(|n| (n.ranks.len(), n.key.func.clone()))
            .collect();

        let cmp = |&a: &usize, &b: &usize| {
            rank_counts[b]
                .0
                .cmp(&rank_counts[a].0)
                .then_with(|| rank_counts[a].1.cmp(&rank_counts[b].1))
        };

        self.roots.sort_by(cmp);
        for node in &mut self.nodes {
            node.children.sort_by(cmp);
        }
    }

    pub fn nodes(&self) -> &[StackTreeNode] {
        &self.nodes
    }

    pub fn roots(&self) -> &[usize] {
        &self.roots
    }

    pub fn total_ranks(&self) -> &RankSet {
        &self.total_ranks
    }

    /// Returns node IDs in visible top-to-bottom DFS order (used by TUI up/down selection).
    pub fn flatten_dfs(&self) -> Vec<usize> {
        let mut order = Vec::with_capacity(self.nodes.len());
        for &r in &self.roots {
            self.collect_dfs(r, &mut order);
        }
        order
    }

    fn collect_dfs(&self, node_id: usize, out: &mut Vec<usize>) {
        out.push(node_id);
        for &cid in &self.nodes[node_id].children {
            self.collect_dfs(cid, out);
        }
    }

    /// Exports the `RankSet` of any selected tree `node_id` so the CLI or TUI can
    /// immediately focus or define a `pset` on that divergent call branch.
    pub fn pset_for_node(&self, node_id: usize) -> Option<RankSet> {
        self.nodes.get(node_id).map(|n| n.ranks.clone())
    }

    /// Shortest unambiguous display labels for every source path in this tree (`WI-103`).
    pub fn disambiguated_file_labels(&self) -> HashMap<String, String> {
        disambiguate_source_paths(self.nodes.iter().filter_map(|n| n.key.file.as_deref()))
    }

    /// Identifies every branching node in the stack tree where ranks split into distinct execution
    /// paths (`WI-032`), sorted with user-code divergence points first.
    pub fn find_divergence_points(&self) -> Vec<DivergencePoint> {
        let labels = self.disambiguated_file_labels();
        let mut points = Vec::new();
        for &node_id in &self.flatten_dfs() {
            let node = &self.nodes[node_id];
            // Skip synthetic thread-group roots like `[OpenMP workers]`.
            if node.key.func.starts_with('[') {
                continue;
            }
            let num_branches = node.children.len() + usize::from(!node.stopped_here.is_empty());
            if num_branches < 2 {
                continue;
            }
            let mut branches = Vec::with_capacity(num_branches);
            if !node.stopped_here.is_empty() {
                branches.push(DivergenceBranch {
                    node_id,
                    ranks: node.stopped_here.clone(),
                    func: format!("{} (in-frame)", node.key.func),
                    file: node
                        .key
                        .file
                        .as_ref()
                        .map(|f| labels.get(f).cloned().unwrap_or_else(|| f.clone())),
                    caller_line: node.primary_line(),
                    leaf_summary: node.display_location_with_labels(&labels),
                });
            }
            for &cid in &node.children {
                let child = &self.nodes[cid];
                branches.push(DivergenceBranch {
                    node_id: cid,
                    ranks: child.ranks.clone(),
                    func: child.key.func.clone(),
                    file: child
                        .key
                        .file
                        .as_ref()
                        .map(|f| labels.get(f).cloned().unwrap_or_else(|| f.clone())),
                    caller_line: child.key.caller_line.or_else(|| child.primary_line()),
                    leaf_summary: self.describe_branch_leaf(cid, &labels),
                });
            }
            let user_frame = !is_system_or_mpi_func(&node.key.func)
                && node
                    .key
                    .file
                    .as_deref()
                    .is_none_or(|f| !is_system_or_mpi_file(f))
                && node
                    .fullname
                    .as_deref()
                    .is_none_or(|f| !is_system_or_mpi_file(f));
            points.push(DivergencePoint {
                node_id,
                func: node.key.func.clone(),
                file: node
                    .key
                    .file
                    .as_ref()
                    .map(|f| labels.get(f).cloned().unwrap_or_else(|| f.clone())),
                fullname: node.fullname.clone(),
                ranks: node.ranks.clone(),
                is_user_frame: user_frame,
                branches,
            });
        }
        // Sort user-code branch points ahead of internal MPI/runtime branch points, and outer->inner
        // among user frames (or inner->outer when looking for the tightest user split).
        points.sort_by(|a, b| {
            b.is_user_frame
                .cmp(&a.is_user_frame)
                .then_with(|| b.ranks.len().cmp(&a.ranks.len()))
        });
        points
    }

    fn describe_branch_leaf(&self, start_id: usize, labels: &HashMap<String, String>) -> String {
        let mut cur = start_id;
        let mut outermost_mpi: Option<String> = None;
        loop {
            let n = &self.nodes[cur];
            if outermost_mpi.is_none()
                && (n.key.func.starts_with("MPI_") || n.key.func.starts_with("PMPI_"))
            {
                outermost_mpi = Some(n.display_location_with_labels(labels));
            }
            if let Some(&first_child) = n.children.first() {
                cur = first_child;
            } else {
                return outermost_mpi.unwrap_or_else(|| n.display_location_with_labels(labels));
            }
        }
    }

    /// Finds C++ destructors reached during exception unwinding (`WI-063`): either beneath a live
    /// `_Unwind_*`/`__gxx_personality_v0`/`__cxa_throw` frame, or on ranks known to have thrown
    /// (`unwinding_ranks`, since Itanium Phase-2 unwinding invokes landing-pad destructors after
    /// popping `_Unwind_RaiseException` from the active stack).
    pub fn find_unwinding_destructors(
        &self,
        unwinding_ranks: &RankSet,
    ) -> Vec<UnwindDestructorSite> {
        let mut out = Vec::new();
        for &root_id in &self.roots {
            self.collect_unwind_destructors(root_id, false, unwinding_ranks, &mut out);
        }
        out
    }

    fn collect_unwind_destructors(
        &self,
        node_id: usize,
        in_unwind: bool,
        unwinding_ranks: &RankSet,
        out: &mut Vec<UnwindDestructorSite>,
    ) {
        let node = &self.nodes[node_id];
        let now_unwind = in_unwind || is_cpp_unwind_func(&node.key.func);
        let matching_ranks = if now_unwind {
            node.ranks.clone()
        } else if !unwinding_ranks.is_empty() {
            &node.ranks & unwinding_ranks
        } else {
            RankSet::empty()
        };
        if !matching_ranks.is_empty() && is_cpp_destructor_func(&node.key.func) {
            let collective = self.find_first_mpi_descendant(node_id);
            out.push(UnwindDestructorSite {
                destructor: node.display_location(),
                collective,
                ranks: matching_ranks,
            });
            return;
        }
        for &cid in &node.children {
            self.collect_unwind_destructors(cid, now_unwind, unwinding_ranks, out);
        }
    }

    fn find_first_mpi_descendant(&self, node_id: usize) -> Option<String> {
        let mut stack: Vec<usize> = self.nodes[node_id].children.clone();
        while let Some(cid) = stack.pop() {
            let n = &self.nodes[cid];
            let u = n.key.func.trim_start_matches('_').to_ascii_uppercase();
            if u.starts_with("MPI_") || u.starts_with("PMPI_") {
                return Some(n.key.func.clone());
            }
            stack.extend(n.children.iter().copied());
        }
        None
    }

    /// True if any frame in the tree is a live C++ unwinding runtime frame (`_Unwind_*`,
    /// `__gxx_personality_v0`, `__cxa_throw`, etc.).
    pub fn has_live_cpp_unwinding(&self) -> bool {
        self.nodes.iter().any(|n| is_cpp_unwind_func(&n.key.func))
    }

    /// Renders an indented human-readable ASCII/Unicode call tree.
    pub fn render_ascii(&self) -> String {
        let labels = self.disambiguated_file_labels();
        let mut out = String::new();
        for (i, &root_id) in self.roots.iter().enumerate() {
            let is_last = i + 1 == self.roots.len();
            self.fmt_node(root_id, "", is_last, true, false, &labels, &mut out);
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn fmt_node(
        &self,
        node_id: usize,
        prefix: &str,
        is_last: bool,
        is_root: bool,
        in_unwind: bool,
        labels: &HashMap<String, String>,
        out: &mut String,
    ) {
        let node = &self.nodes[node_id];
        let unwinding = in_unwind || is_cpp_unwind_func(&node.key.func);
        let connector = if is_root {
            ""
        } else if is_last {
            "└─► "
        } else {
            "├─► "
        };
        let unwind_badge = if unwinding { " [unwinding]" } else { "" };
        let stop_badge = if !node.stopped_here.is_empty() {
            format!(" ● ({} stopped)", node.stopped_here.len())
        } else {
            String::new()
        };
        out.push_str(&format!(
            "{prefix}{connector}{} — {} rank(s) {}{unwind_badge}{stop_badge}\n",
            node.display_location_with_labels(labels),
            node.ranks.len(),
            format_rank_ranges(&node.ranks),
        ));

        let child_prefix = if is_root {
            "  ".to_string()
        } else if is_last {
            format!("{prefix}    ")
        } else {
            format!("{prefix}│   ")
        };

        for (idx, &cid) in node.children.iter().enumerate() {
            let child_last = idx + 1 == node.children.len();
            self.fmt_node(
                cid,
                &child_prefix,
                child_last,
                false,
                unwinding,
                labels,
                out,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn frame(
        level: u32,
        func: &str,
        file: Option<&str>,
        line: Option<u32>,
        addr: u64,
    ) -> StackFrameWire {
        StackFrameWire {
            level,
            addr,
            func: func.into(),
            file: file.map(|s| s.into()),
            fullname: None,
            line,
        }
    }

    #[test]
    fn error_raise_handlers_are_plumbing_so_the_caller_is_the_user_frame() {
        for f in [
            "PetscError",
            "PetscTraceBackErrorHandler",
            "PetscAbortErrorHandler",
            "LAMMPS_NS::Error::one",
            "LAMMPS_NS::Error::all(char const*, int, std::string const&)",
            "LAMMPS_NS::Error::universe_one",
        ] {
            assert!(is_error_raise_func(f), "{f}");
            assert!(
                !is_user_frame(&frame(0, f, Some("err.c"), Some(418), 0x1000)),
                "{f}"
            );
        }
        for f in [
            "PetscErrorMessage",
            "DMPlexGetCellType",
            "main",
            "my::Error::warning",
            "Errors::one_of",
        ] {
            assert!(!is_error_raise_func(f), "{f}");
        }
        // PetscError at the leaf, called from the failing routine: that routine is the innermost user frame
        let trace = vec![
            frame(0, "PetscError", Some("err.c"), Some(418), 0x10),
            frame(1, "DMPlexGetCellType", Some("plex.c"), Some(1234), 0x20),
            frame(
                2,
                "DMPlexStratifyMigrationSF",
                Some("plex.c"),
                Some(456),
                0x30,
            ),
            frame(3, "main", Some("ex105.c"), Some(95), 0x40),
        ];
        assert_eq!(find_innermost_user_frame(&trace), Some(1));
    }

    #[test]
    fn merges_thousand_traces_under_unified_root_and_isolates_divergent_pset() {
        // Pre-build 1,000 individual rank traces (with distinct ASLR addresses and different branch lines in main!)
        // 998 ranks in MPI_Allreduce (called from main:53), 2 outlier ranks [7, 512] in divergent_boundary_loop (called from main:50)
        let inputs: Vec<(RankSet, Vec<StackFrameWire>)> = (0..1000u32)
            .map(|r| {
                let aslr = (r as u64) * 0x1000;
                let trace = if r == 7 || r == 512 {
                    vec![
                        frame(
                            0,
                            "divergent_boundary_loop",
                            Some("deadlock_p2p.c"),
                            Some(if r == 7 { 11 } else { 13 }),
                            0x400810,
                        ),
                        frame(1, "main", Some("deadlock_p2p.c"), Some(50), 0x400950),
                        frame(2, "__libc_start_main", None, None, 0x7f000000 + aslr),
                    ]
                } else {
                    vec![
                        frame(0, "PMPI_Allreduce", None, None, 0x7f100000 + aslr),
                        frame(1, "main", Some("deadlock_p2p.c"), Some(53), 0x400980),
                        frame(2, "__libc_start_main", None, None, 0x7f000000 + aslr),
                    ]
                };
                (RankSet::singleton(r), trace)
            })
            .collect();

        let t0 = Instant::now();
        let mut tree = ParallelStackTree::new();
        for (rs, trace) in &inputs {
            tree.insert_trace(rs, trace);
        }
        tree.finalize_order();
        let elapsed = t0.elapsed();
        assert!(
            elapsed.as_millis() < 50,
            "Expected < 50 ms for 1,000 traces, took {elapsed:?}"
        );

        // Verify `main` is a SINGLE unified root with all 1,000 ranks!
        assert_eq!(tree.roots().len(), 1);
        assert_eq!(tree.nodes()[tree.roots()[0]].ranks.len(), 1000);

        // Find the `divergent_boundary_loop` leaf node and export its pset!
        let outlier_node = tree
            .nodes()
            .iter()
            .find(|n| n.key.func == "divergent_boundary_loop")
            .expect("outlier branch present");
        let pset = tree.pset_for_node(outlier_node.id).unwrap();
        assert_eq!(format_rank_ranges(&pset), "[7, 512]");

        let rendered = tree.render_ascii();
        assert!(rendered.contains("PMPI_Allreduce [call @53] — 998 rank(s)"));
        assert!(rendered.contains(
            "divergent_boundary_loop (deadlock_p2p.c:11-13) [call @50] — 2 rank(s) [7, 512]"
        ));

        let divs = tree.find_divergence_points();
        assert_eq!(divs.len(), 1);
        assert_eq!(divs[0].func, "main");
        assert!(divs[0].is_user_frame);
        assert_eq!(divs[0].branches.len(), 2);
        assert_eq!(divs[0].branches[0].func, "PMPI_Allreduce");
        assert_eq!(divs[0].branches[0].caller_line, Some(53));
        assert_eq!(divs[0].branches[1].func, "divergent_boundary_loop");
        assert_eq!(divs[0].branches[1].caller_line, Some(50));
    }

    #[test]
    fn finds_innermost_user_frame_past_mpi_and_libc_frames() {
        let trace = vec![
            frame(
                0,
                "__GI___poll",
                Some("../sysdeps/unix/sysv/linux/poll.c"),
                Some(29),
                0x7f01,
            ),
            frame(1, "opal_progress", None, None, 0x7f02),
            frame(
                2,
                "ompi_coll_base_allreduce_intra_recursivedoubling",
                None,
                None,
                0x7f03,
            ),
            frame(3, "PMPI_Allreduce", None, None, 0x7f04),
            frame(4, "solve_timestep", Some("solver.c"), Some(142), 0x401000),
            frame(5, "main", Some("solver.c"), Some(210), 0x401200),
        ];
        assert_eq!(find_innermost_user_frame(&trace), Some(4));
        assert!(!is_user_frame(&trace[0]));
        assert!(!is_user_frame(&trace[3]));
        assert!(is_user_frame(&trace[4]));
    }

    #[test]
    fn wi063_marks_cpp_unwinding_frames_and_finds_destructor_collectives() {
        let mut tree = ParallelStackTree::new();
        tree.insert_trace(
            &RankSet::from_iter(0..3),
            &[
                frame(0, "MPI_Ibarrier", None, None, 0x7f01),
                frame(1, "assemble_step", Some("solver.cpp"), Some(88), 0x401100),
                frame(2, "main", Some("main.cpp"), Some(12), 0x401000),
            ],
        );
        tree.insert_trace(
            &RankSet::singleton(3),
            &[
                frame(0, "MPI_Barrier", None, None, 0x7f11),
                frame(
                    1,
                    "ScopedLock::~ScopedLock()",
                    Some("lock.hpp"),
                    Some(24),
                    0x401300,
                ),
                frame(2, "_Unwind_RaiseException", None, None, 0x7f12),
                frame(3, "__cxa_throw", None, None, 0x7f13),
                frame(4, "check_cell", Some("solver.cpp"), Some(41), 0x401200),
                frame(5, "assemble_step", Some("solver.cpp"), Some(84), 0x401100),
                frame(6, "main", Some("main.cpp"), Some(12), 0x401000),
            ],
        );
        tree.finalize_order();
        let ascii = tree.render_ascii();
        assert!(
            ascii.contains("__cxa_throw [call @41] — 1 rank(s) [3] [unwinding]"),
            "{ascii}"
        );
        assert!(
            ascii.contains("ScopedLock::~ScopedLock() (lock.hpp:24) — 1 rank(s) [3] [unwinding]"),
            "{ascii}"
        );
        assert!(
            !ascii.contains("MPI_Ibarrier — 3 rank(s) [0-2] [unwinding]"),
            "{ascii}"
        );
        assert!(tree.has_live_cpp_unwinding());
        let dtors = tree.find_unwinding_destructors(&RankSet::empty());
        assert_eq!(dtors.len(), 1);
        assert!(dtors[0].destructor.contains("~ScopedLock"));
        assert!(is_cpp_destructor_func(
            "(anonymous namespace)::ScopedSyncGuard::~ScopedSyncGuard"
        ));
        assert_eq!(dtors[0].collective.as_deref(), Some("MPI_Barrier"));
        assert_eq!(dtors[0].ranks, RankSet::singleton(3));
    }

    #[test]
    fn wi071_normalizes_file_paths_to_basename_across_unwinder_and_gdb() {
        let mut tree = ParallelStackTree::new();
        // Faulting ranks unwound by GDB report `src/main.c`; survivor rank unwound by fast unwinder reports `main.c`.
        tree.insert_trace(
            &RankSet::from_iter(1..4),
            &[
                frame(
                    0,
                    "reader_close",
                    Some("src/input_reader.c"),
                    Some(26),
                    0x402000,
                ),
                frame(1, "main", Some("src/main.c"), Some(69), 0x401000),
            ],
        );
        tree.insert_trace(
            &RankSet::singleton(0),
            &[
                frame(0, "PMPI_Finalize", None, None, 0x7f0001),
                frame(1, "main", Some("main.c"), Some(72), 0x401020),
            ],
        );
        tree.finalize_order();
        assert_eq!(tree.roots().len(), 1, "main should merge into one root");
        let divs = tree.find_divergence_points();
        assert_eq!(divs.len(), 1);
        assert_eq!(divs[0].func, "main");
        assert_eq!(divs[0].branches.len(), 2);
    }

    #[test]
    fn wi103_distinguishes_same_basename_sources_in_different_dirs() {
        let mut tree = ParallelStackTree::new();
        tree.insert_trace(
            &RankSet::singleton(0),
            &[
                StackFrameWire {
                    level: 0,
                    addr: 0x402000,
                    func: "helper".into(),
                    file: Some("util.c".into()),
                    fullname: Some("/work/proj/a/util.c".into()),
                    line: Some(12),
                },
                StackFrameWire {
                    level: 1,
                    addr: 0x401000,
                    func: "main".into(),
                    file: Some("main.c".into()),
                    fullname: Some("/work/proj/main.c".into()),
                    line: Some(30),
                },
            ],
        );
        tree.insert_trace(
            &RankSet::singleton(1),
            &[
                StackFrameWire {
                    level: 0,
                    addr: 0x403000,
                    func: "helper".into(),
                    file: Some("util.c".into()),
                    fullname: Some("/work/proj/b/util.c".into()),
                    line: Some(12),
                },
                StackFrameWire {
                    level: 1,
                    addr: 0x401000,
                    func: "main".into(),
                    file: Some("main.c".into()),
                    fullname: Some("/work/proj/main.c".into()),
                    line: Some(30),
                },
            ],
        );
        tree.finalize_order();
        assert_eq!(tree.roots().len(), 1, "main should stay a single root");
        let root = &tree.nodes()[tree.roots()[0]];
        assert_eq!(
            root.children.len(),
            2,
            "a/util.c and b/util.c must NOT merge into one child"
        );
        let rendered = tree.render_ascii();
        assert!(
            rendered.contains("a/util.c:12") && rendered.contains("b/util.c:12"),
            "rendered tree must disambiguate colliding basenames:\n{rendered}"
        );
        assert!(
            rendered.contains("main (main.c:30)"),
            "unique basename should stay compact:\n{rendered}"
        );
    }
}
