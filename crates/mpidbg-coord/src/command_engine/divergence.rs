use super::*;

/// Default rank-count threshold above which `why-diverged` inspects locals on representative ranks
/// per stack branch / leaf equivalence class rather than attaching GDB to every rank (`WI-089`).
/// Set `MPIDBG_REP_THRESHOLD=0` to always attach and inspect all ranks.
pub const DEFAULT_REP_THRESHOLD: usize = 16;

pub fn rep_threshold() -> usize {
    std::env::var("MPIDBG_REP_THRESHOLD")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(DEFAULT_REP_THRESHOLD)
}

pub(crate) fn pick_up_to(ranks: &RankSet, limit: usize) -> RankSet {
    let n = ranks.len() as usize;
    if limit == 0 || n <= limit {
        return ranks.clone();
    }
    let mut out = RankSet::empty();
    let vec: Vec<u32> = ranks.iter().collect();
    if limit == 1 {
        out.insert(vec[0]);
        return out;
    }
    out.insert(vec[0]);
    out.insert(vec[n - 1]);
    for i in 1..(limit - 1) {
        let idx = i * (n - 1) / (limit - 1);
        out.insert(vec[idx]);
    }
    out
}

/// Picks up to `per_branch` representative ranks from each branch of `dp` (plus any `always_include`
/// ranks such as faulting ranks) so large-scale `why-diverged` avoids attaching GDB to all ranks (`WI-089`).
pub fn select_branch_representatives(
    dp: &mpidbg_core::DivergencePoint,
    live: &RankSet,
    always_include: &RankSet,
    per_branch: usize,
) -> RankSet {
    let mut reps = RankSet::empty();
    for b in &dp.branches {
        let br = &b.ranks & live;
        reps.union_assign(&pick_up_to(&br, per_branch));
    }
    reps.union_assign(&(&dp.ranks & always_include));
    if reps.is_empty() {
        pick_up_to(&(&dp.ranks & live), per_branch.max(2))
    } else {
        reps
    }
}

/// Picks up to `per_leaf` representative ranks from each distinct *user-level* stack equivalence
/// class in `tree` (collapsing MPI/libc polling leaves into their innermost user caller so 64 ranks
/// spinning inside `opal_progress` do not spawn dozens of GDBs), capped at `max_total` (`WI-089`).
pub fn select_tree_representatives(
    tree: &ParallelStackTree,
    live: &RankSet,
    always_include: &RankSet,
    per_leaf: usize,
    max_total: usize,
) -> RankSet {
    let nodes = tree.nodes();
    let mut classes: Vec<RankSet> = Vec::new();
    // Prefer innermost user-frame nodes (a user node that has no user-frame children); fall back
    // to leaf `stopped_here` nodes when a trace has no user frames.
    let mut covered = RankSet::empty();
    for node in nodes {
        let is_user = !mpidbg_core::is_system_or_mpi_func(&node.key.func);
        let has_user_child = node.children.iter().any(|&cid| {
            nodes
                .get(cid)
                .is_some_and(|c| !mpidbg_core::is_system_or_mpi_func(&c.key.func))
        });
        if is_user && !has_user_child {
            let here = &node.ranks & live;
            if !here.is_empty() {
                covered.union_assign(&here);
                classes.push(here);
            }
        }
    }
    let uncovered = live.difference(&covered);
    if !uncovered.is_empty() {
        for node in nodes {
            let here = &node.stopped_here & &uncovered;
            if !here.is_empty() {
                classes.push(here);
            }
        }
    }
    let mut reps = live & always_include;
    let cap = if max_total == 0 {
        usize::MAX
    } else {
        max_total
    };
    for cls in classes {
        if reps.len() as usize >= cap {
            break;
        }
        let need = (cap - reps.len() as usize).min(per_leaf);
        reps.union_assign(&pick_up_to(&cls, need));
    }
    if reps.is_empty() {
        pick_up_to(live, per_leaf.max(2))
    } else {
        reps
    }
}

/// One branch of a [`DivergencePointJson`] inside [`WhyDivergedReport`].
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct DivergenceBranchJson {
    pub ranks: String,
    pub count: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub caller_line: Option<u32>,
    pub func: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leaf_summary: Option<String>,
}

/// One call-stack divergence point inside [`WhyDivergedReport`].
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct DivergencePointJson {
    pub func: String,
    pub file: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fullname: Option<String>,
    pub ranks: String,
    pub rank_count: u32,
    pub is_user_frame: bool,
    pub branches: Vec<DivergenceBranchJson>,
}

/// One rank-grouped value bucket inside [`WhyDivergedVarEntry`].
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct WhyDivergedVarBucket {
    pub ranks: String,
    pub value: String,
}

/// One divergent local or global variable inside [`WhyDivergedReport`].
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct WhyDivergedVarEntry {
    pub scope: String,
    pub name: String,
    pub values: Vec<WhyDivergedVarBucket>,
}

/// Structured divergence report returned by `why-diverged --json` and embedded in [`crate::offline::RootCause`].
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct WhyDivergedReport {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub primary_location: Option<String>,
    #[serde(default)]
    pub sites: Vec<String>,
    #[serde(default)]
    pub divergence_points: Vec<DivergencePointJson>,
    #[serde(default)]
    pub divergent_vars: Vec<WhyDivergedVarEntry>,
    #[serde(default)]
    pub divergent_globals: Vec<WhyDivergedVarEntry>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub optimized_out_fraction: Option<String>,
    pub text: String,
}

fn collect_var_entries(
    target: &mut Vec<WhyDivergedVarEntry>,
    scope: &str,
    divergent: &[CollapsedVar],
) {
    for cv in divergent {
        if cv.buckets.iter().all(|(_, v)| is_address_value(v)) {
            continue;
        }
        let values = cv
            .buckets
            .iter()
            .map(|(rs, val)| WhyDivergedVarBucket {
                ranks: format_rank_ranges(rs),
                value: val.clone(),
            })
            .collect();
        target.push(WhyDivergedVarEntry {
            scope: scope.to_string(),
            name: cv.name.clone(),
            values,
        });
    }
}

fn collect_global_entries(vars: &[CollapsedVar], max_lines: usize) -> Vec<WhyDivergedVarEntry> {
    let is_rank_id = |cv: &CollapsedVar| {
        cv.buckets.iter().all(|(rs, v)| {
            rs.len() == 1 && v.trim().parse::<u64>().ok() == rs.iter().next().map(u64::from)
        })
    };
    let mut div: Vec<&CollapsedVar> = vars
        .iter()
        .filter(|cv| cv.buckets.len() > 1 && !is_rank_id(cv))
        .collect();
    div.sort_by(|a, b| {
        a.buckets
            .len()
            .cmp(&b.buckets.len())
            .then_with(|| a.name.cmp(&b.name))
    });
    div.into_iter()
        .take(max_lines)
        .map(|cv| WhyDivergedVarEntry {
            scope: "global".into(),
            name: cv.name.clone(),
            values: cv
                .buckets
                .iter()
                .take(if cv.buckets.len() > 4 { 3 } else { 4 })
                .map(|(rs, v)| WhyDivergedVarBucket {
                    ranks: format_rank_ranges(rs),
                    value: v.clone(),
                })
                .collect(),
        })
        .collect()
}

/// Automated rank call-stack and variable divergence analysis returning both structured JSON data
/// and formatted text (`why-diverged`, `WI-032`, `WI-100`).
pub async fn analyze_why_diverged_structured(
    sess: &SessionController,
    target: &RankSet,
    cached_tree: Option<&ParallelStackTree>,
) -> Result<WhyDivergedReport> {
    use mpidbg_protocol::FrameSelector;

    let live = target.difference(&sess.exited_ranks());
    if live.is_empty() {
        return Ok(WhyDivergedReport {
            text: "No live ranks in scope to analyze for divergence.".into(),
            ..Default::default()
        });
    }
    let rep_limit = rep_threshold();
    // Faulting ranks are always inspected, but a mass fault (a memory-threshold stop marks every rank of the node
    // faulting) must not defeat the representative sampling: above the threshold a spread of them stands for all.
    let faulting = {
        let all_faulting = sess.with_psets(|ps| ps.faulting().clone());
        if rep_limit > 0 && all_faulting.len() as usize > rep_limit {
            pick_up_to(&all_faulting, rep_limit)
        } else {
            all_faulting
        }
    };

    let owned_tree;
    let tree = match cached_tree {
        Some(t) if !t.nodes().is_empty() => t,
        _ => {
            owned_tree = sess.fetch_parallel_stack_tree(&live, 32).await;
            &owned_tree
        }
    };

    let all_div = tree.find_divergence_points();
    let user_div: Vec<_> = all_div.iter().filter(|dp| dp.is_user_frame).collect();
    let chosen_div: Vec<&mpidbg_core::DivergencePoint> = if !user_div.is_empty() {
        user_div
    } else {
        all_div.iter().collect()
    };

    let mut out = Vec::new();
    let mut report = WhyDivergedReport::default();
    let mut reported_vars = false;
    let mut mutated_frame_ranks = RankSet::empty();

    for dp in chosen_div.into_iter().take(3) {
        let scoped_ranks = &dp.ranks & &live;
        if scoped_ranks.len() < 2 {
            continue;
        }
        let loc_str = dp.file.as_deref().unwrap_or("unknown");
        let scoped_range = format_rank_ranges(&scoped_ranks);
        if report.primary_location.is_none() {
            report.primary_location = Some(format!(
                "{} ({loc_str}) — {} ranks {scoped_range}",
                dp.func,
                scoped_ranks.len()
            ));
        }
        out.push(format!(
            "=== Call-Stack Divergence in `{}` ({loc_str}) — {} ranks {scoped_range} ===",
            dp.func,
            scoped_ranks.len(),
        ));

        let mut line_highlights: BTreeMap<u32, String> = BTreeMap::new();
        let mut branch_json = Vec::new();
        for b in &dp.branches {
            let br_ranks = &b.ranks & &live;
            if br_ranks.is_empty() {
                continue;
            }
            let r_str = format_rank_ranges(&br_ranks);
            let call_ln = b
                .caller_line
                .map(|l| {
                    line_highlights
                        .entry(l)
                        .and_modify(|s| s.push_str(&format!(", {r_str} -> {}", b.func)))
                        .or_insert_with(|| format!("{r_str} -> {}", b.func));
                    format!(" at line {l}")
                })
                .unwrap_or_default();
            let leaf_suffix = if !b.leaf_summary.is_empty() && b.leaf_summary != b.func {
                format!(" -> leaf {}", b.leaf_summary)
            } else {
                String::new()
            };
            let site_desc = format!(
                "{r_str} ({} rank(s)){call_ln}: `{}`{leaf_suffix}",
                br_ranks.len(),
                b.func
            );
            if !report.sites.contains(&site_desc) {
                report.sites.push(site_desc.clone());
            }
            out.push(format!("  ├─► {site_desc}"));
            branch_json.push(DivergenceBranchJson {
                ranks: r_str,
                count: br_ranks.len() as u32,
                caller_line: b.caller_line,
                func: b.func.clone(),
                leaf_summary: (!b.leaf_summary.is_empty() && b.leaf_summary != b.func)
                    .then(|| b.leaf_summary.clone()),
            });
        }
        report.divergence_points.push(DivergencePointJson {
            func: dp.func.clone(),
            file: loc_str.to_string(),
            fullname: dp.fullname.clone(),
            ranks: scoped_range,
            rank_count: scoped_ranks.len() as u32,
            is_user_frame: dp.is_user_frame,
            branches: branch_json,
        });

        // Select the common caller frame across ranks in `inspect_ranks` so local variables in
        // `dp.func` can be compared directly even when branches have different call-stack depths.
        // Above `rep_limit`, sample representatives per branch via the stack tree (`WI-089`) so
        // large jobs do not attach a full GDB process to every rank.
        let sampled = rep_limit > 0 && (scoped_ranks.len() as usize) > rep_limit;
        let inspect_ranks = if sampled {
            select_branch_representatives(dp, &live, &faulting, 2)
        } else {
            scoped_ranks.clone()
        };
        if sampled {
            out.push(format!(
                "  (locals sampled on {} representative rank(s) {} across {} branch(es) of {} ranks; set MPIDBG_REP_THRESHOLD=0 for all)",
                inspect_ranks.len(),
                format_rank_ranges(&inspect_ranks),
                dp.branches.len(),
                scoped_ranks.len()
            ));
        }
        let _ = sess
            .select_frame(&inspect_ranks, FrameSelector::Function(dp.func.clone()))
            .await;
        mutated_frame_ranks.union_assign(&inspect_ranks);
        let vars = fetch_collapsed_locals(sess, &inspect_ranks).await;
        let (opt_out, total_vars) = optimized_out_counts(&vars);
        let (readable_vars, unreadable_vars) = partition_unreadable_vars(vars);
        let (divergent, uniform): (Vec<_>, Vec<_>) =
            readable_vars.into_iter().partition(var_is_divergent);

        if !divergent.is_empty() {
            reported_vars = true;
            out.push(format!("  Divergent Variables in `{}`:", dp.func));
            push_divergent_vars(&mut out, &divergent);
            collect_var_entries(&mut report.divergent_vars, &dp.func, &divergent);
        }
        if !uniform.is_empty() {
            let summary: Vec<String> = uniform
                .iter()
                .filter_map(|cv| {
                    cv.buckets
                        .first()
                        .map(|(_, v)| format!("{} = {v}", cv.name))
                })
                .collect();
            out.push(format!(
                "  Uniform Variables in `{}`: {}",
                dp.func,
                summary.join(", ")
            ));
        }
        if !unreadable_vars.is_empty() {
            out.push(format!(
                "  Unreadable locals in `{}` (GDB): {}",
                dp.func,
                unreadable_vars.join(", ")
            ));
        }
        if opt_out > 0 && total_vars > 0 {
            if report.optimized_out_fraction.is_none() {
                report.optimized_out_fraction = Some(format!("{opt_out}/{total_vars}"));
            }
            out.push(format!(
                "  Optimized-out locals in `{}`: {opt_out}/{total_vars}",
                dp.func
            ));
        }

        // Try to resolve full path for `dp.file` from `dp.fullname`, `latest_frames`, or `dp.file`.
        let frames = sess.latest_frames();
        let file_path_str = dp
            .fullname
            .clone()
            .or_else(|| {
                scoped_ranks
                    .iter()
                    .find_map(|r| frames.get(&r).and_then(resolve_frame_path))
                    .map(|p| p.to_string_lossy().into_owned())
            })
            .or_else(|| dp.file.clone());
        let center_ln = line_highlights.keys().next().copied().unwrap_or(1);
        if let Some(f_str) = file_path_str {
            if let Some(src_win) =
                format_source_window_for_file(&f_str, center_ln, &line_highlights, 5)
            {
                out.push(src_win);
            }
        }
    }

    // Only query innermost user-frame locals when branch divergence did not already report
    // divergent variables (avoids redundant GDB attaches across all ranks/leaves, `WI-089`).
    if out.is_empty() || !reported_vars {
        let leaf_sampled = rep_limit > 0 && (live.len() as usize) > rep_limit;
        let leaf_inspect = if leaf_sampled {
            select_tree_representatives(tree, &live, &faulting, 2, rep_limit)
        } else {
            live.clone()
        };
        let leaf_buckets = sess
            .select_frame(&leaf_inspect, FrameSelector::InnermostUser)
            .await;
        let leaf_vars = fetch_collapsed_locals(sess, &leaf_inspect).await;
        let (leaf_opt_out, leaf_total_vars) = optimized_out_counts(&leaf_vars);
        let (leaf_readable, leaf_unreadable) = partition_unreadable_vars(leaf_vars);
        let leaf_divergent: Vec<_> = leaf_readable.into_iter().filter(var_is_divergent).collect();

        if out.is_empty() {
            out.push(format!(
                "=== No Call-Stack Branch Divergence Across {} Ranks {} ===",
                live.len(),
                format_rank_ranges(&live)
            ));
            if leaf_sampled {
                out.push(format!(
                    "  (locals sampled on {} representative rank(s) {} across {} ranks; set MPIDBG_REP_THRESHOLD=0 for all)",
                    leaf_inspect.len(),
                    format_rank_ranges(&leaf_inspect),
                    live.len()
                ));
            }
            let frame_summary = format_frame_buckets(leaf_buckets);
            if report.primary_location.is_none() {
                report.primary_location = frame_summary
                    .lines()
                    .find(|l| !l.trim().is_empty())
                    .map(|l| l.trim().to_string());
            }
            out.push(frame_summary);
        }

        if !leaf_divergent.is_empty() && !reported_vars {
            out.push("  Divergent Variables in Innermost User Frame(s):".into());
            push_divergent_vars(&mut out, &leaf_divergent);
            collect_var_entries(
                &mut report.divergent_vars,
                "innermost_user",
                &leaf_divergent,
            );
        } else if out.len() <= 2 && leaf_divergent.is_empty() {
            out.push(
                "  All local variables in the innermost user frame are identical across ranks."
                    .into(),
            );
        }
        if !leaf_unreadable.is_empty() {
            out.push(format!(
                "  Unreadable locals (GDB): {}",
                leaf_unreadable.join(", ")
            ));
        }
        if leaf_opt_out > 0 && leaf_total_vars > 0 {
            if report.optimized_out_fraction.is_none() {
                report.optimized_out_fraction = Some(format!("{leaf_opt_out}/{leaf_total_vars}"));
            }
            out.push(format!(
                "  Optimized-out locals: {leaf_opt_out}/{leaf_total_vars}"
            ));
        }
    } else if !mutated_frame_ranks.is_empty() {
        // Restore any representative ranks whose selected frame was moved to an LCA caller
        // back to their innermost user frame so follow-up commands (e.g. `provenance`, `locals`)
        // inspect the actual faulting/stopped statement without attaching any new GDBs.
        let _ = sess
            .select_frame(&mutated_frame_ranks, FrameSelector::InnermostUser)
            .await;
    }

    // Program state kept in globals that diverged between ranks (`WI-074`): a loop bound or level
    // count that one rank changed alone is invisible in the locals above. `MPIDBG_NO_GLOBALS=1`
    // leaves the section out (for timing comparisons, or a binary whose DWARF is too large).
    if live.len() >= 2 && std::env::var_os("MPIDBG_NO_GLOBALS").is_none() {
        let globals = fetch_collapsed_globals(sess, &live).await;
        out.extend(format_divergent_globals(&globals, 10));
        report.divergent_globals = collect_global_entries(&globals, 10);
    }

    report.text = out.join("\n");
    Ok(report)
}

/// Automated rank call-stack and variable divergence analysis (`why-diverged`, `WI-032`).
pub async fn analyze_why_diverged(
    sess: &SessionController,
    target: &RankSet,
    cached_tree: Option<&ParallelStackTree>,
) -> Result<String> {
    Ok(analyze_why_diverged_structured(sess, target, cached_tree)
        .await?
        .text)
}

/// Side-by-side frame and local variable comparison between two process sets (`diff-ranks`, `WI-032`).
pub async fn analyze_diff_ranks(
    sess: &SessionController,
    label_a: &str,
    ranks_a: &RankSet,
    label_b: &str,
    ranks_b: &RankSet,
) -> Result<String> {
    use mpidbg_protocol::FrameSelector;

    let mut combined = ranks_a.clone();
    combined.union_assign(ranks_b);
    let combined = combined.difference(&sess.exited_ranks());
    if combined.is_empty() {
        return Ok("No live stopped ranks in the specified process sets.".into());
    }

    // If any rank in `combined` is still at a system/MPI leaf frame #0, select InnermostUser
    // so `diff-ranks` compares user-code frames and variables out of the box.
    let needs_user_frame = {
        let frames = sess.latest_frames();
        combined.iter().any(|r| {
            frames
                .get(&r)
                .is_some_and(|fr| fr.level == 0 && !mpidbg_core::is_user_frame(fr))
        })
    };
    if needs_user_frame {
        let _ = sess
            .select_frame(&combined, FrameSelector::InnermostUser)
            .await;
    }

    let mut out = vec![format!(
        "=== Rank Comparison: {label_a} ({}) vs {label_b} ({}) ===",
        format_rank_ranges(ranks_a),
        format_rank_ranges(ranks_b)
    )];

    let frames = sess.latest_frames();
    let describe_frame_set = |rs: &RankSet| -> String {
        let mut groups: BTreeMap<String, RankSet> = BTreeMap::new();
        for r in rs.iter() {
            if let Some(fr) = frames.get(&r) {
                let loc = match (&fr.file, fr.line) {
                    (Some(f), Some(ln)) => format!("{f}:{ln}"),
                    (Some(f), None) => f.clone(),
                    _ => format!("0x{:x}", fr.addr),
                };
                let desc = format!("#{} {} ({loc})", fr.level, fr.func);
                groups
                    .entry(desc)
                    .and_modify(|s| {
                        s.insert(r);
                    })
                    .or_insert_with(|| RankSet::singleton(r));
            }
        }
        groups
            .into_iter()
            .map(|(d, s)| format!("{}: {d}", format_rank_ranges(&s)))
            .collect::<Vec<_>>()
            .join("; ")
    };

    out.push(format!(
        "  Frame {label_a}: {}",
        describe_frame_set(ranks_a)
    ));
    out.push(format!(
        "  Frame {label_b}: {}",
        describe_frame_set(ranks_b)
    ));

    let vars_a = fetch_collapsed_locals(sess, ranks_a).await;
    let vars_b = fetch_collapsed_locals(sess, ranks_b).await;

    let mut all_names: Vec<String> = Vec::new();
    for v in vars_a.iter().chain(vars_b.iter()) {
        if !all_names.contains(&v.name) {
            all_names.push(v.name.clone());
        }
    }

    let map_a: HashMap<&str, &CollapsedVar> = vars_a.iter().map(|v| (v.name.as_str(), v)).collect();
    let map_b: HashMap<&str, &CollapsedVar> = vars_b.iter().map(|v| (v.name.as_str(), v)).collect();

    let fmt_buckets = |cv: Option<&&CollapsedVar>| -> String {
        let Some(cv) = cv else {
            return "<not in frame>".into();
        };
        if cv.buckets.len() == 1 {
            cv.buckets[0].1.clone()
        } else {
            cv.buckets
                .iter()
                .map(|(rs, val)| format!("{}={val}", format_rank_ranges(rs)))
                .collect::<Vec<_>>()
                .join(", ")
        }
    };

    let mut diff_lines = Vec::new();
    let mut same_lines = Vec::new();
    for name in &all_names {
        let va = fmt_buckets(map_a.get(name.as_str()));
        let vb = fmt_buckets(map_b.get(name.as_str()));
        if va != vb {
            diff_lines.push(format!("    {name}: {label_a}={va}  |  {label_b}={vb}"));
        } else {
            same_lines.push(format!("{name}={va}"));
        }
    }

    if !diff_lines.is_empty() {
        out.push("  Differing Variables:".into());
        out.extend(diff_lines);
    } else {
        out.push("  Differing Variables: (none)".into());
    }
    if !same_lines.is_empty() {
        out.push(format!("  Identical Variables: {}", same_lines.join(", ")));
    }

    Ok(out.join("\n"))
}
