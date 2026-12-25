//! Differential run (`WI-060`): where does the program first compute something different at
//! another rank count?
//!
//! A silent wrong result that appears only at some rank counts leaves nothing to inspect at the
//! end of the run: no rank crashed or hung, and no variable differs between ranks, because the
//! defect is the same on every rank and depends on the decomposition. The same program at one
//! rank is correct. So the application's functions are traced in both runs (calls, and the sum
//! of scalar return values, reduced over ranks) and the two are compared function by function.
//!
//! The comparison names the first function, in the reference run's call order, whose results
//! differ. That is the earliest *symptom* of the defect, not necessarily the defect: if the bad
//! value is stored by one function and used by another, the user is the one that differs (the
//! agent then reads what that function reads).

use crate::command_engine::CommandEngine;
use anyhow::{bail, Context, Result};
use mpidbg_core::{format_rank_ranges, ParallelStackTree};
use mpidbg_protocol::{AggregatedPayload, LocalVarWire, RankSet, TraceAction};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fmt::Write as _;
use std::time::{Duration, Instant};

/// How one traced run is set up.
#[derive(Debug, Clone)]
pub struct TraceOptions {
    /// Trace functions whose name or file contains one of these (all when empty).
    pub terms: Vec<String>,
    pub max_funcs: u32,
    /// A function called this often stops being traced and is left out of the comparison.
    pub call_limit: u64,
    /// Length of one slice of the run; hot functions are retired between slices.
    pub slice: Duration,
    /// Cap on the whole traced run.
    pub max_time: Duration,
}

impl Default for TraceOptions {
    fn default() -> Self {
        Self {
            terms: Vec::new(),
            max_funcs: 1500,
            call_limit: 2000,
            slice: Duration::from_secs(2),
            max_time: Duration::from_secs(600),
        }
    }
}

/// One function, reduced over the ranks of a run.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TraceFunc {
    /// `name@file`.
    pub key: String,
    pub calls: u64,
    pub ranks_called: u64,
    pub rank_min: u64,
    pub rank_max: u64,
    /// Sum and sum of squares of the scalar return values over every call on every rank.
    pub sum: f64,
    pub sumsq: f64,
    /// Order of the first call (1 = first traced function called); 0 = never called.
    pub order: u64,
    /// Reached the call limit: the numbers are partial and are not compared.
    pub saturated: bool,
    /// Return values were captured (a scalar return, on an architecture that supports it).
    pub returns: bool,
    /// The sums are of a value written through a pointer parameter (`name->param@file`), not of
    /// the function's return values. Its calls duplicate the function's own.
    #[serde(default)]
    pub out: bool,
}

/// What a traced run recorded.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TraceData {
    pub np: u64,
    pub ranks_collected: u64,
    /// Functions traced, and how many matched before the cut at `max_funcs`.
    pub traced: u64,
    pub candidates: u64,
    pub with_returns: u64,
    /// Pointer parameters read back after each call.
    #[serde(default)]
    pub out_params: u64,
    /// The files whose functions were traced and how many of them each gave: `lmp_mpi 0`, `liblammps.so 1500`
    /// (`WI-076`).
    #[serde(default)]
    pub modules: Vec<String>,
    /// Every rank reached `MPI_Finalize`.
    pub complete: bool,
    pub elapsed_s: f64,
    pub slices: u64,
    pub notes: Vec<String>,
    pub funcs: Vec<TraceFunc>,
}

/// One line of the daemon's dump: `calls sum sumsq order saturated captured`, where `captured` is
/// 0 (nothing summed), 1 (return values) or 2 (a value written through a pointer).
struct Counters {
    calls: u64,
    sum: f64,
    sumsq: f64,
    order: u64,
    saturated: bool,
    returns: bool,
    out: bool,
}

fn parse_counters(s: &str) -> Option<Counters> {
    let p: Vec<&str> = s.split_whitespace().collect();
    if p.len() < 6 {
        return None;
    }
    Some(Counters {
        calls: p[0].parse().ok()?,
        sum: p[1].parse().ok()?,
        sumsq: p[2].parse().ok()?,
        order: p[3].parse().ok()?,
        saturated: p[4] != "0",
        returns: p[5] != "0",
        out: p[5] == "2",
    })
}

/// Adds up the buckets of one run: `ranks` ranks sharing the same counters per function.
pub fn aggregate(buckets: &[(u64, &[LocalVarWire])]) -> Vec<TraceFunc> {
    let mut by_key: HashMap<String, TraceFunc> = HashMap::new();
    for (ranks, vars) in buckets {
        for v in *vars {
            let Some(val) = v.value.as_deref() else {
                continue;
            };
            let Some(Counters {
                calls: n,
                sum: s,
                sumsq: q,
                order: o,
                saturated: sat,
                returns: ret,
                out,
            }) = parse_counters(val)
            else {
                continue;
            };
            let f = by_key.entry(v.name.clone()).or_insert_with(|| TraceFunc {
                key: v.name.clone(),
                rank_min: u64::MAX,
                ..TraceFunc::default()
            });
            f.calls += n * ranks;
            f.sum += s * *ranks as f64;
            f.sumsq += q * *ranks as f64;
            if n > 0 {
                f.ranks_called += ranks;
                if o > 0 {
                    f.order = if f.order == 0 { o } else { f.order.min(o) };
                }
            }
            f.rank_min = f.rank_min.min(n);
            f.rank_max = f.rank_max.max(n);
            f.saturated |= sat;
            f.returns |= ret;
            f.out |= out;
        }
    }
    let mut out: Vec<TraceFunc> = by_key
        .into_values()
        .map(|mut f| {
            if f.rank_min == u64::MAX {
                f.rank_min = 0;
            }
            f
        })
        .collect();
    out.sort_by(|a, b| (a.order == 0, a.order, &a.key).cmp(&(b.order == 0, b.order, &b.key)));
    out
}

/// Ranks with a `MPI_Finalize` frame on their stack.
fn ranks_in_finalize(tree: &ParallelStackTree) -> RankSet {
    let mut out = RankSet::empty();
    for n in tree.nodes() {
        let u = n.key.func.trim_start_matches('_').to_ascii_uppercase();
        if u.contains("FINALIZE") && !u.contains("FINALIZED") {
            out.union_assign(&n.ranks);
        }
    }
    out
}

/// Runs the launched job once with every selected function counted, and returns what it
/// recorded. The ranks run in slices (`opts.slice`); between slices the functions that reached
/// the call limit lose their breakpoints, which bounds the cost of tracing hot functions. The run
/// ends at `MPI_Finalize` on every rank.
pub async fn run_trace(engine: &mut CommandEngine, opts: &TraceOptions) -> Result<TraceData> {
    let sess = engine
        .session()
        .cloned()
        .context("a traced run needs a launched job (`run -- <launcher>`)")?;
    let started = Instant::now();
    let probe = Duration::from_secs(5);
    if let Some(text) = engine.offline_startup_phase(opts.max_time, probe).await? {
        bail!(
            "start-up did not finish: {}",
            text.lines().next().unwrap_or("")
        );
    }
    let all = sess.with_psets(|ps| ps.all().clone());
    let np = all.len();
    tracing::info!(np, "trace: ranks are past MPI_Init, setting up");

    // Counters and breakpoints, on every rank.
    let mut traced = 0u64;
    let mut candidates = 0u64;
    let mut with_returns = 0u64;
    let mut out_params = 0u64;
    let mut modules: Vec<String> = Vec::new();
    for (ranks, payload) in sess
        .trace(
            &all,
            TraceAction::Setup {
                terms: opts.terms.clone(),
                max_funcs: opts.max_funcs,
                call_limit: opts.call_limit,
            },
        )
        .await
    {
        match payload {
            AggregatedPayload::LocalsList { vars } => {
                for v in vars {
                    if v.name == "module" {
                        if let Some(m) = v.value.clone().filter(|m| !modules.contains(m)) {
                            modules.push(m);
                        }
                        continue;
                    }
                    let n = v.value.as_deref().and_then(|s| s.parse::<u64>().ok());
                    match (v.name.as_str(), n) {
                        ("functions", Some(n)) => traced = traced.max(n),
                        ("candidates", Some(n)) => candidates = candidates.max(n),
                        ("returns", Some(n)) => with_returns = with_returns.max(n),
                        ("out_params", Some(n)) => out_params = out_params.max(n),
                        _ => {}
                    }
                }
            }
            AggregatedPayload::Error { message } => {
                bail!(
                    "tracing could not be set up on ranks {}: {message}",
                    format_rank_ranges(&ranks)
                );
            }
            _ => {}
        }
    }

    tracing::info!(
        traced,
        candidates,
        with_returns,
        out_params,
        "trace: counters set"
    );
    // The run ends where every rank reaches MPI_Finalize (C and Fortran both end up in PMPI_Finalize).
    let mut notes = Vec::new();
    let mut complete = false;
    let mut slices = 0u64;
    let deadline = Instant::now() + opts.max_time;
    let brk = engine
        .execute_line("break PMPI_Finalize")
        .await
        .context("setting the breakpoint at the end of the run")?;
    tracing::info!(?brk, "trace: breakpoint set, running");
    sess.continue_ranks(&all).await;
    loop {
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            notes.push(format!(
                "stopped by --max-time after {:.0}s: the counts cover the run so far",
                opts.max_time.as_secs_f64()
            ));
            let running = sess.with_psets(|ps| ps.running().intersection(&all));
            sess.interrupt_ranks(&running).await;
            let _ = sess
                .wait_until_target_stopped_or_exited(&running, Duration::from_secs(15))
                .await;
            break;
        }
        match sess
            .wait_until_target_stopped_or_exited(&all, opts.slice.min(left))
            .await
        {
            Ok(()) => {
                let alive = &all - &sess.exited_ranks();
                tracing::info!(alive = alive.len(), "trace: all ranks stopped or exited");
                if alive.is_empty() {
                    notes.push("every rank exited before MPI_Finalize".into());
                    break;
                }
                tracing::info!("trace: reading the stacks");
                let tree = sess.fetch_parallel_stack_tree(&alive, 16).await;
                tracing::info!("trace: stacks read");
                let off = &alive - &ranks_in_finalize(&tree);
                complete = off.is_empty();
                if !complete {
                    notes.push(format!(
                        "ranks {} stopped somewhere other than MPI_Finalize",
                        format_rank_ranges(&off)
                    ));
                }
                break;
            }
            Err(_) => {
                slices += 1;
                tracing::info!(slices, "trace: slice over, retiring hot functions");
                let running = sess.with_psets(|ps| ps.running().intersection(&all));
                if running.is_empty() {
                    continue;
                }
                sess.interrupt_ranks(&running).await;
                let _ = sess
                    .wait_until_target_stopped_or_exited(&running, Duration::from_secs(15))
                    .await;
                let alive = &all - &sess.exited_ranks();
                tracing::info!(alive = alive.len(), "trace: saturating");
                for (ranks, p) in sess.trace(&alive, TraceAction::Saturate).await {
                    if let AggregatedPayload::Error { message } = p {
                        notes.push(format!(
                            "retiring hot functions failed on ranks {}: {message}",
                            format_rank_ranges(&ranks)
                        ));
                    }
                }
                // A rank may have reached the end between the check and the interrupt: leave it there.
                let resume_from = &running - &sess.exited_ranks();
                tracing::info!("trace: checking whether any rank reached the end");
                let tree = sess.fetch_parallel_stack_tree(&resume_from, 16).await;
                let resume = &resume_from - &ranks_in_finalize(&tree);
                tracing::info!(resume = resume.len(), "trace: resuming");
                if !resume.is_empty() {
                    sess.continue_ranks(&resume).await;
                }
            }
        }
    }

    // Read the counters of every rank that is still there.
    let alive = &all - &sess.exited_ranks();
    tracing::info!(alive = alive.len(), "trace: collecting");
    let mut owned: Vec<(u64, Vec<LocalVarWire>)> = Vec::new();
    let collect_wait = collect_timeout(traced);
    for (ranks, payload) in sess
        .trace_within(&alive, TraceAction::Collect, collect_wait)
        .await
    {
        match payload {
            AggregatedPayload::LocalsList { vars } => owned.push((ranks.len(), vars)),
            AggregatedPayload::Error { message } => {
                notes.push(format!(
                    "reading the counters failed on ranks {}: {message}",
                    format_rank_ranges(&ranks)
                ));
            }
            _ => {}
        }
    }
    let collected: u64 = owned.iter().map(|(n, _)| n).sum();
    if collected < np {
        if collected == 0 && !alive.is_empty() {
            // the ranks were there but did not answer in time: the usual cause is a very large set of functions
            notes.push(format!(
                "reading the counters of {traced} functions did not finish within {}s; trace fewer (`--match`, `--max-funcs`)",
                collect_wait.as_secs()
            ));
        } else {
            notes.push(format!(
                "counters were read from {collected} of {np} ranks (the others had already exited)"
            ));
        }
        complete = false;
    }
    let refs: Vec<(u64, &[LocalVarWire])> = owned.iter().map(|(n, v)| (*n, v.as_slice())).collect();
    Ok(TraceData {
        np,
        ranks_collected: collected,
        traced,
        candidates,
        with_returns,
        out_params,
        modules,
        complete,
        elapsed_s: started.elapsed().as_secs_f64(),
        slices,
        notes,
        funcs: aggregate(&refs),
    })
}

/// How long to wait for the counters of `traced` functions. Reading them back costs about `1e-4 * traced^2` seconds
/// (gdb finds a convenience variable by walking a list): 9 s for 300 functions, 50 s for 700, 120 s for 1,100.
pub fn collect_timeout(traced: u64) -> Duration {
    let n = traced as f64;
    Duration::from_secs_f64(30.0 + 2e-4 * n * n)
}

/// How a function's results differ between the two runs.
#[derive(Debug, Clone, PartialEq)]
pub enum Divergence {
    /// Called as often as in the reference run, but the return values add up differently.
    Value { calls: u64, ref_sum: f64, sum: f64 },
    /// Called a different number of times, and not just once more per extra rank.
    Count { ref_calls: u64, calls: u64 },
    /// Called once per rank in both runs, but the average return value differs.
    Mean { ref_mean: f64, mean: f64 },
}

#[derive(Debug, Clone, PartialEq)]
pub struct Finding {
    pub key: String,
    pub order: u64,
    pub what: Divergence,
    /// About a value written through a pointer parameter (`name->param@file`).
    pub out: bool,
}

/// The two runs side by side.
#[derive(Debug, Clone, Default)]
pub struct DiffReport {
    pub ref_np: u64,
    pub np: u64,
    pub ref_traced: u64,
    pub traced: u64,
    pub candidates: u64,
    pub with_returns: u64,
    pub out_params: u64,
    /// Files traced in the target run, with the number of functions each gave.
    pub modules: Vec<String>,
    pub complete: bool,
    pub notes: Vec<String>,
    pub compared: usize,
    pub identical: usize,
    pub scale_with_ranks: usize,
    pub hot: usize,
    /// Same call count, different return values: the strong evidence.
    pub strong: Vec<Finding>,
    /// A call count that more ranks do not explain (often decomposition-related).
    pub counts: Vec<Finding>,
    /// Per-rank functions whose mean return value differs (often legitimate).
    pub weak: Vec<Finding>,
    pub only_ref: Vec<String>,
    pub only_target: Vec<String>,
}

fn close(a: f64, b: f64, rtol: f64) -> bool {
    if a == b {
        return true;
    }
    if !a.is_finite() || !b.is_finite() {
        return a.is_nan() && b.is_nan();
    }
    (a - b).abs() <= rtol * a.abs().max(b.abs()) + 1e-12 * (1.0 + a.abs().max(b.abs()))
}

/// Compares the reference run with the run at the rank count that fails.
pub fn compare(reference: &TraceData, target: &TraceData, rtol: f64) -> DiffReport {
    let mut rep = DiffReport {
        ref_np: reference.np,
        np: target.np,
        ref_traced: reference.traced,
        traced: target.traced,
        candidates: target.candidates.max(reference.candidates),
        with_returns: target.with_returns,
        out_params: target.out_params,
        modules: target.modules.clone(),
        complete: reference.complete && target.complete,
        notes: reference
            .notes
            .iter()
            .map(|n| format!("reference run: {n}"))
            .chain(target.notes.iter().map(|n| format!("target run: {n}")))
            .collect(),
        ..DiffReport::default()
    };
    let tgt: HashMap<&str, &TraceFunc> = target.funcs.iter().map(|f| (f.key.as_str(), f)).collect();
    let ratio = target.np as f64 / reference.np.max(1) as f64;
    for a in &reference.funcs {
        let Some(b) = tgt.get(a.key.as_str()) else {
            if a.calls > 0 {
                rep.only_ref.push(a.key.clone());
            }
            continue;
        };
        match (a.calls > 0, b.calls > 0) {
            (false, false) => continue,
            (true, false) => {
                rep.only_ref.push(a.key.clone());
                continue;
            }
            (false, true) => continue, // listed from the target side below
            _ => {}
        }
        if a.saturated || b.saturated {
            rep.hot += 1;
            continue;
        }
        // A pointer parameter's calls are its function's calls: counted once, there.
        if !a.out {
            rep.compared += 1;
        }
        let captured = a.returns && b.returns;
        let mut diff: Option<Divergence> = None;
        if a.calls == b.calls {
            if captured && (!close(a.sum, b.sum, rtol) || !close(a.sumsq, b.sumsq, rtol)) {
                diff = Some(Divergence::Value {
                    calls: a.calls,
                    ref_sum: a.sum,
                    sum: b.sum,
                });
            }
        } else if reference.np != target.np && (b.calls as f64 - a.calls as f64 * ratio).abs() < 0.5
        {
            // Once more per extra rank (a per-rank setup call, a halo exchange): expected.
            if !a.out {
                rep.scale_with_ranks += 1;
            }
            if captured {
                let (ma, mb) = (a.sum / a.calls as f64, b.sum / b.calls as f64);
                if !close(ma, mb, rtol) {
                    diff = Some(Divergence::Mean {
                        ref_mean: ma,
                        mean: mb,
                    });
                }
            }
            if diff.is_none() {
                continue;
            }
        } else if a.out {
            continue; // the function's own entry reports the call counts
        } else {
            diff = Some(Divergence::Count {
                ref_calls: a.calls,
                calls: b.calls,
            });
        }
        match diff {
            Some(what) => {
                let f = Finding {
                    key: a.key.clone(),
                    order: a.order,
                    what,
                    out: a.out,
                };
                match f.what {
                    Divergence::Value { .. } => rep.strong.push(f),
                    Divergence::Count { .. } => rep.counts.push(f),
                    Divergence::Mean { .. } => rep.weak.push(f),
                }
            }
            None if !a.out => rep.identical += 1,
            None => {}
        }
    }
    let in_ref: std::collections::HashSet<&str> = reference
        .funcs
        .iter()
        .filter(|f| f.calls > 0)
        .map(|f| f.key.as_str())
        .collect();
    for b in &target.funcs {
        if b.calls > 0 && !in_ref.contains(b.key.as_str()) {
            rep.only_target.push(b.key.clone());
        }
    }
    rep
}

/// `name` and `(file)` of a `name@file` key.
fn split_key(key: &str) -> (&str, &str) {
    key.rsplit_once('@').unwrap_or((key, ""))
}

/// `ns::f<..>`: template arguments collapsed, so a C++ instantiation stays readable.
fn short_name(name: &str) -> String {
    let mut out = String::new();
    let mut depth = 0usize;
    for c in name.chars() {
        match c {
            '<' => {
                if depth == 0 {
                    out.push_str("<..>");
                }
                depth += 1;
            }
            '>' => depth = depth.saturating_sub(1),
            _ if depth == 0 => out.push(c),
            _ => {}
        }
    }
    out
}

/// `1 call`, `4 calls`.
fn calls(n: u64) -> String {
    if n == 1 {
        "1 call".into()
    } else {
        format!("{n} calls")
    }
}

fn num(x: f64) -> String {
    if x == 0.0 {
        return "0".into();
    }
    let a = x.abs();
    if (1e-4..1e12).contains(&a) {
        // About ten significant digits, without trailing zeros.
        let digits = (9 - a.log10().floor() as i32).clamp(0, 12) as usize;
        let s = format!("{x:.digits$}");
        if s.contains('.') {
            s.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            s
        }
    } else {
        format!("{x:.7e}")
    }
}

/// Two numbers printed with enough digits to tell them apart.
fn num_pair(a: f64, b: f64) -> (String, String) {
    let (x, y) = (num(a), num(b));
    if x != y {
        return (x, y);
    }
    (format!("{a:.14e}"), format!("{b:.14e}"))
}

fn finding_line(f: &Finding, rep: &DiffReport) -> String {
    let (name, file) = split_key(&f.key);
    // `name->param`: what the function wrote through its pointer parameter `param`.
    let (name, param) = match name.rsplit_once("->") {
        Some((n, p)) if f.out => (n, Some(p)),
        _ => (name, None),
    };
    let name = short_name(name);
    let what = match param {
        Some(p) => format!("the value written through `{p}`"),
        None => "return values".to_string(),
    };
    let at = if file.is_empty() {
        String::new()
    } else {
        format!(" ({file})")
    };
    let runs = format!("np={} vs np={}", rep.ref_np, rep.np);
    match &f.what {
        Divergence::Value {
            calls,
            ref_sum,
            sum,
        } => {
            let (x, y) = num_pair(*ref_sum, *sum);
            format!(
                "`{name}`{at}: {} in both runs, {what} add{} up to {x} vs {y} ({runs})",
                self::calls(*calls),
                if param.is_some() { "s" } else { "" }
            )
        }
        Divergence::Count { ref_calls, calls } => {
            format!(
                "`{name}`{at}: {} vs {} ({runs}), not the {}x that more ranks explain",
                self::calls(*ref_calls),
                self::calls(*calls),
                num(rep.np as f64 / rep.ref_np.max(1) as f64)
            )
        }
        Divergence::Mean { ref_mean, mean } => {
            let (x, y) = num_pair(*ref_mean, *mean);
            let what = match param {
                Some(p) => format!("mean value written through `{p}`"),
                None => "mean return value".to_string(),
            };
            format!("`{name}`{at}: called once per rank in both runs, {what} {x} vs {y} ({runs})")
        }
    }
}

/// The report the agent reads.
pub fn render(rep: &DiffReport, max_lines: usize) -> String {
    let mut s = String::new();
    let _ = writeln!(
        s,
        "# mpidbg Differential Run: np={} vs np={}",
        rep.ref_np, rep.np
    );
    let _ = writeln!(
        s,
        "- **Traced:** {} of {} functions ({} with scalar return values, {} pointer parameters read back); compared {} called in both runs: {} identical, {} scale with the rank count, {} differ.",
        rep.traced,
        rep.candidates.max(rep.traced),
        rep.with_returns,
        rep.out_params,
        rep.compared,
        rep.identical,
        rep.scale_with_ranks,
        rep.strong.len() + rep.counts.len() + rep.weak.len()
    );
    // More than the executable: the application's code is in shared libraries too (`WI-076`).
    if rep.modules.len() > 1 {
        let _ = writeln!(
            s,
            "- **Modules traced** (functions each): {}.",
            rep.modules
                .iter()
                .map(|m| m
                    .rsplit_once(' ')
                    .map_or(m.clone(), |(n, c)| format!("{n} ({c})")))
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
    if rep.hot > 0 {
        let _ = writeln!(
            s,
            "- **Not compared:** {} called more often than `--call-limit` and left out (raise it, or narrow `--match`).",
            if rep.hot == 1 {
                "1 function was".to_string()
            } else {
                format!("{} functions were", rep.hot)
            }
        );
    }
    if !rep.complete {
        let _ = writeln!(s, "- **Incomplete:** at least one run did not reach MPI_Finalize on every rank; read the numbers as partial.");
    }
    for n in &rep.notes {
        let _ = writeln!(s, "- {n}");
    }
    let _ = writeln!(
        s,
        "\n## First differences, in the reference run's call order"
    );
    if rep.strong.is_empty() {
        let _ = writeln!(
            s,
            "No traced function returned different values in the two runs. The difference is in a function that was not traced (`--match`, `--max-funcs`), in one called more than `--call-limit` times, or in data this does not cover (a struct, an array, a value written through a pointer parameter that is not a plain scalar)."
        );
    }
    let mut strong = rep.strong.clone();
    strong.sort_by_key(|f| (f.order == 0, f.order));
    for (i, f) in strong.iter().take(max_lines).enumerate() {
        let _ = writeln!(s, "{}. {}", i + 1, finding_line(f, rep));
    }
    if strong.len() > max_lines {
        let _ = writeln!(s, "   ... and {} more", strong.len() - max_lines);
    }
    if !rep.counts.is_empty() {
        let _ = writeln!(s, "\nCall counts that more ranks do not explain (weaker evidence: halo exchanges and neighbour loops legitimately depend on the decomposition):");
        let mut counts = rep.counts.clone();
        counts.sort_by_key(|f| (f.order == 0, f.order));
        for f in counts.iter().take(5) {
            let _ = writeln!(s, "- {}", finding_line(f, rep));
        }
        if counts.len() > 5 {
            let _ = writeln!(s, "- ... and {} more", counts.len() - 5);
        }
    }
    if !rep.weak.is_empty() {
        let _ = writeln!(s, "\nPer-rank functions whose average result differs (often legitimate, since each rank now holds a different part):");
        let mut weak = rep.weak.clone();
        weak.sort_by_key(|f| (f.order == 0, f.order));
        for f in weak.iter().take(4) {
            let _ = writeln!(s, "- {}", finding_line(f, rep));
        }
    }
    if !rep.only_target.is_empty() {
        let names: Vec<String> = rep
            .only_target
            .iter()
            .take(6)
            .map(|k| format!("`{}`", short_name(split_key(k).0)))
            .collect();
        let _ = writeln!(
            s,
            "\nCalled only at np={}: {}{}.",
            rep.np,
            names.join(", "),
            if rep.only_target.len() > 6 {
                ", ..."
            } else {
                ""
            }
        );
    }
    if !rep.only_ref.is_empty() {
        let names: Vec<String> = rep
            .only_ref
            .iter()
            .take(6)
            .map(|k| format!("`{}`", short_name(split_key(k).0)))
            .collect();
        let _ = writeln!(
            s,
            "Called only at np={}: {}{}.",
            rep.ref_np,
            names.join(", "),
            if rep.only_ref.len() > 6 { ", ..." } else { "" }
        );
    }
    let _ = writeln!(
        s,
        "\nA function that calls a differing function usually differs too; the earliest entries are symptoms, and the cause is in them or in what they read. Read the first one."
    );
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    fn var(name: &str, v: &str) -> LocalVarWire {
        LocalVarWire {
            name: name.into(),
            var_type: None,
            value: Some(v.into()),
            is_arg: false,
        }
    }

    fn f(key: &str, calls: u64, sum: f64, order: u64) -> TraceFunc {
        TraceFunc {
            key: key.into(),
            calls,
            ranks_called: 1,
            rank_min: calls,
            rank_max: calls,
            sum,
            sumsq: sum * sum,
            order,
            saturated: false,
            returns: true,
            out: false,
        }
    }

    fn out(key: &str, calls: u64, sum: f64, order: u64) -> TraceFunc {
        TraceFunc {
            out: true,
            ..f(key, calls, sum, order)
        }
    }

    fn run(np: u64, funcs: Vec<TraceFunc>) -> TraceData {
        TraceData {
            np,
            ranks_collected: np,
            traced: funcs.len() as u64,
            candidates: funcs.len() as u64,
            with_returns: funcs.iter().filter(|f| f.returns).count() as u64,
            complete: true,
            funcs,
            ..TraceData::default()
        }
    }

    #[test]
    fn the_wait_for_the_counters_grows_with_the_square_of_the_functions() {
        assert_eq!(collect_timeout(0).as_secs(), 30);
        // measured on liblammps: 300 functions took 9 s, 700 took 50 s, 1,100 took over 120 s
        assert!(collect_timeout(300).as_secs() >= 2 * 9);
        assert!(collect_timeout(700).as_secs() >= 2 * 50);
        assert!(collect_timeout(1100).as_secs() >= 2 * 120);
        assert!(collect_timeout(1500).as_secs() > collect_timeout(1100).as_secs());
    }

    #[test]
    fn the_report_lists_the_modules_only_when_the_code_is_in_libraries() {
        let r = run(1, vec![f("neighbor_avg@core.c", 240, 100.0, 1)]);
        let mut t = run(4, vec![f("neighbor_avg@core.c", 240, 90.0, 1)]);
        let plain = render(&compare(&r, &t, 1e-8), 12);
        assert!(!plain.contains("Modules traced"), "{plain}");
        t.modules = vec!["silent_lib_main 0".into(), "libsilentcore.so 4".into()];
        let text = render(&compare(&r, &t, 1e-8), 12);
        assert!(
            text.contains(
                "- **Modules traced** (functions each): silent_lib_main (0), libsilentcore.so (4)."
            ),
            "{text}"
        );
        // the list survives the trace file the two runs are exchanged through
        let json = serde_json::to_string(&t).unwrap();
        let back: TraceData = serde_json::from_str(&json).unwrap();
        assert_eq!(back.modules, t.modules);
        let old: TraceData = serde_json::from_str(&json.replace(
            "\"modules\":[\"silent_lib_main 0\",\"libsilentcore.so 4\"],",
            "",
        ))
        .unwrap();
        assert!(
            old.modules.is_empty(),
            "an older trace file has no module list"
        );
    }

    #[test]
    fn counters_add_up_over_ranks_and_keep_the_first_call_order() {
        let a = vec![var("g@a.c", "10 5 25 3 0 1"), var("h@a.c", "0 0 0 0 0 0")];
        let b = vec![var("g@a.c", "4 2 4 2 0 1"), var("h@a.c", "7 0 0 5 1 0")];
        // Two ranks share the first bucket, one rank has the second.
        let out = aggregate(&[(2, &a), (1, &b)]);
        let g = out.iter().find(|f| f.key == "g@a.c").unwrap();
        assert_eq!((g.calls, g.sum, g.sumsq), (24, 12.0, 54.0));
        assert_eq!((g.rank_min, g.rank_max, g.ranks_called), (4, 10, 3));
        assert_eq!(g.order, 2, "the earliest first call on any rank");
        assert!(g.returns && !g.saturated);
        let h = out.iter().find(|f| f.key == "h@a.c").unwrap();
        assert_eq!((h.calls, h.rank_min, h.order), (7, 0, 5));
        assert!(h.saturated && !h.returns);
        assert_eq!(out[0].key, "g@a.c", "called functions come first, by order");
    }

    #[test]
    fn a_value_that_differs_at_the_same_call_count_is_the_strong_signal() {
        let r = run(
            1,
            vec![
                f("setup@m.c", 1, 0.0, 1),
                f("neighbor_sum@m.c", 1000, 5000.0, 2),
                f("cell_source@m.c", 1000, 77.0, 3),
            ],
        );
        let t = run(
            4,
            vec![
                f("setup@m.c", 4, 0.0, 1),
                f("neighbor_sum@m.c", 1000, 4990.5, 2),
                f("cell_source@m.c", 1000, 77.0, 3),
            ],
        );
        let rep = compare(&r, &t, 1e-9);
        assert_eq!(rep.strong.len(), 1);
        assert_eq!(rep.strong[0].key, "neighbor_sum@m.c");
        assert_eq!(
            rep.strong[0].what,
            Divergence::Value {
                calls: 1000,
                ref_sum: 5000.0,
                sum: 4990.5
            }
        );
        assert_eq!(rep.scale_with_ranks, 1, "setup is called once per rank");
        assert_eq!(rep.identical, 1);
        assert!(rep.weak.is_empty());
    }

    #[test]
    fn a_count_that_more_ranks_do_not_explain_is_reported() {
        let r = run(1, vec![f("next@m.c", 12, 6.0, 1), f("tick@m.c", 3, 0.0, 2)]);
        let t = run(
            4,
            vec![f("next@m.c", 17, 4.0, 1), f("tick@m.c", 12, 0.0, 2)],
        );
        let rep = compare(&r, &t, 1e-9);
        assert!(rep.strong.is_empty(), "a count is not a value difference");
        assert_eq!(
            rep.counts,
            vec![Finding {
                key: "next@m.c".into(),
                order: 1,
                what: Divergence::Count {
                    ref_calls: 12,
                    calls: 17
                },
                out: false,
            }]
        );
        assert_eq!(
            rep.scale_with_ranks, 1,
            "tick: 3 calls became 12 = 4 ranks x 3"
        );
    }

    #[test]
    fn a_value_written_through_a_pointer_is_a_strong_finding_and_counted_once() {
        // A void function: only the out-parameter has sums.
        let mut v_r = f("computeVcm@c.c", 20, 0.0, 1);
        v_r.returns = false;
        let mut v_t = v_r.clone();
        v_t.calls = 20;
        let r = run(1, vec![v_r, out("computeVcm->vcm@c.c", 20, 40.0, 1)]);
        let t = run(4, vec![v_t, out("computeVcm->vcm@c.c", 20, 40.5, 1)]);
        let rep = compare(&r, &t, 1e-9);
        assert_eq!(rep.strong.len(), 1);
        assert!(rep.strong[0].out);
        assert_eq!(
            rep.compared, 1,
            "the out-parameter shares its function's calls"
        );
        let text = render(&rep, 20);
        assert!(
            text.contains("1. `computeVcm` (c.c): 20 calls in both runs, the value written through `vcm` adds up to 40 vs 40.5 (np=1 vs np=4)"),
            "{text}"
        );
    }

    #[test]
    fn call_counts_of_an_out_parameter_are_not_reported_twice() {
        let r = run(1, vec![out("g->x@c.c", 12, 6.0, 1)]);
        let t = run(4, vec![out("g->x@c.c", 17, 4.0, 1)]);
        let rep = compare(&r, &t, 1e-9);
        assert!(rep.counts.is_empty() && rep.strong.is_empty());
        assert_eq!((rep.compared, rep.identical), (0, 0));
    }

    #[test]
    fn the_dump_marks_what_the_sums_are_of() {
        let b = [
            var("f@a.c", "4 10 30 1 0 1"),
            var("f->p@a.c", "4 7 9 1 0 2"),
            var("h@a.c", "2 0 0 2 0 0"),
        ];
        let got = aggregate(&[(1, &b[..])]);
        let find = |k: &str| got.iter().find(|x| x.key == k).unwrap();
        assert!(find("f@a.c").returns && !find("f@a.c").out);
        assert!(find("f->p@a.c").returns && find("f->p@a.c").out);
        assert!(!find("h@a.c").returns);
    }

    #[test]
    fn per_rank_functions_with_a_different_mean_are_a_weaker_finding() {
        let r = run(1, vec![f("first@m.c", 1, 0.0, 1)]);
        let t = run(4, vec![f("first@m.c", 4, -3.0, 1)]);
        let rep = compare(&r, &t, 1e-9);
        assert!(rep.strong.is_empty());
        assert_eq!(rep.weak.len(), 1);
        assert!(matches!(rep.weak[0].what, Divergence::Mean { .. }));
    }

    #[test]
    fn hot_functions_and_rounding_noise_are_not_findings() {
        let mut hot_r = f("hot@m.c", 5000, 1.0, 2);
        hot_r.saturated = true;
        let hot_t = f("hot@m.c", 4000, 9.0, 2);
        let r = run(1, vec![f("sum@m.c", 10, 1.0e6, 1), hot_r]);
        let t = run(4, vec![f("sum@m.c", 10, 1.0e6 * (1.0 + 1e-13), 1), hot_t]);
        let rep = compare(&r, &t, 1e-9);
        assert_eq!(rep.hot, 1);
        assert!(rep.strong.is_empty() && rep.counts.is_empty() && rep.weak.is_empty());
        assert_eq!(rep.identical, 1);
    }

    #[test]
    fn functions_called_in_only_one_run_are_listed_not_compared() {
        let r = run(1, vec![f("serial_only@m.c", 2, 0.0, 1)]);
        let t = run(4, vec![f("halo@m.c", 8, 0.0, 1)]);
        let rep = compare(&r, &t, 1e-9);
        assert_eq!(rep.only_ref, ["serial_only@m.c"]);
        assert_eq!(rep.only_target, ["halo@m.c"]);
        assert_eq!(rep.compared, 0);
    }

    #[test]
    fn the_report_names_the_first_difference_with_both_values() {
        let r = run(1, vec![f("a@x.c", 4, 10.0, 1), f("b@x.c", 4, 20.0, 2)]);
        let t = run(4, vec![f("a@x.c", 4, 11.5, 1), f("b@x.c", 4, 20.0, 2)]);
        let rep = compare(&r, &t, 1e-9);
        let text = render(&rep, 10);
        assert!(
            text.contains("# mpidbg Differential Run: np=1 vs np=4"),
            "{text}"
        );
        assert!(
            text.contains("1. `a` (x.c): 4 calls in both runs, return values add up to 10 vs 11.5 (np=1 vs np=4)"),
            "{text}"
        );
        assert!(!text.contains("`b`"), "{text}");
    }

    #[test]
    fn a_clean_comparison_says_where_else_to_look() {
        let r = run(1, vec![f("a@x.c", 4, 10.0, 1)]);
        let t = run(4, vec![f("a@x.c", 4, 10.0, 1)]);
        let text = render(&compare(&r, &t, 1e-9), 10);
        assert!(
            text.contains("No traced function returned different values"),
            "{text}"
        );
        assert!(text.contains("1 identical"), "{text}");
    }

    #[test]
    fn value_differences_come_before_count_differences_in_the_report() {
        let r = run(
            1,
            vec![
                f("early_count@m.c", 12, 6.0, 1),
                f("late_value@m.c", 10, 5.0, 2),
            ],
        );
        let t = run(
            4,
            vec![
                f("early_count@m.c", 17, 4.0, 1),
                f("late_value@m.c", 10, 6.0, 2),
            ],
        );
        let text = render(&compare(&r, &t, 1e-9), 10);
        let value_at = text.find("`late_value`").expect(&text);
        let count_at = text.find("`early_count`").expect(&text);
        assert!(value_at < count_at, "{text}");
        assert!(text.contains("1. `late_value`"), "{text}");
        assert!(
            text.contains("Call counts that more ranks do not explain"),
            "{text}"
        );
    }

    #[test]
    fn template_arguments_are_collapsed_in_names() {
        assert_eq!(
            short_name("miniFE::dot<miniFE::Vector<double, int, int> >"),
            "miniFE::dot<..>"
        );
        assert_eq!(short_name("plain"), "plain");
        assert_eq!(short_name("a<b>::c<d>"), "a<..>::c<..>");
    }

    #[test]
    fn numbers_print_plainly() {
        assert_eq!(num(0.0), "0");
        assert_eq!(num(5000.0), "5000");
        assert_eq!(num(11.5), "11.5");
        assert_eq!(num(-3.25), "-3.25");
        assert_eq!(num(14236.95), "14236.95");
        assert_eq!(num(1.0e-7), "1.0000000e-7");
        assert_eq!(num(2.5e15), "2.5000000e15");
    }

    #[test]
    fn close_values_that_print_the_same_get_more_digits() {
        let (x, y) = num_pair(1.0000000001, 1.0000000002);
        assert_ne!(x, y);
        assert!(close(1.0, 1.0 + 1e-12, 1e-9));
        assert!(!close(1.0, 1.001, 1e-9));
        assert!(close(f64::NAN, f64::NAN, 1e-9));
    }
}
