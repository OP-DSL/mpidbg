use super::*;

/// Reads every rank's block of `spec.expr` from `sess` and stitches the global array. The inner
/// `Err` carries per-rank read errors to show as output.
pub async fn fetch_global(
    sess: &Arc<SessionController>,
    spec: &mpidbg_core::array::ArraySpec,
) -> Result<std::result::Result<mpidbg_core::array::Global, String>> {
    use mpidbg_core::array::{self, Block, GridSpec};
    // Which rank holds which block: cart coordinates, or row-major over `grid=PxQ`.
    let (grid_dims, placement): (Vec<usize>, Vec<(u32, Vec<usize>)>) = match &spec.grid {
        GridSpec::Dims(d) => {
            let n: usize = d.iter().product();
            let place = (0..n as u32)
                .map(|r| {
                    let mut rem = r as usize;
                    let mut c = vec![0; d.len()];
                    for k in (0..d.len()).rev() {
                        c[k] = rem % d[k];
                        rem /= d[k];
                    }
                    (r, c)
                })
                .collect();
            (d.clone(), place)
        }
        GridSpec::Cart(name) => {
            sess.refresh_topology().await;
            let topo = sess.with_psets(|ps| ps.topology().to_vec());
            let t = topo
                .iter()
                .find(|t| t.cart.is_some() && (name.is_empty() || t.name == *name))
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "no Cartesian communicator{} reported (launch with `run --msgq`)",
                        if name.is_empty() {
                            String::new()
                        } else {
                            format!(" named '{name}'")
                        }
                    )
                })?;
            let cart = t.cart.as_ref().unwrap();
            let place = (0..t.members.len())
                .filter_map(|l| {
                    let w = t.members[l]?;
                    let c = cart.coords.get(l)?.as_ref()?;
                    Some((w, c.iter().map(|x| *x as usize).collect()))
                })
                .collect();
            (cart.dims.iter().map(|d| *d as usize).collect(), place)
        }
    };
    let target = RankSet::from_iter(placement.iter().map(|(r, _)| *r));
    let stopped = sess.with_psets(|ps| ps.stopped().clone());
    let idle = &target - &stopped;
    if !idle.is_empty() {
        bail!(
            "ranks {} are not stopped; `interrupt` or break first",
            format_rank_ranges(&idle)
        );
    }
    let bytes = spec.block_bytes() as u64;
    let buckets = sess.read_arrays(&target, &spec.expr, bytes).await;
    let mut data: HashMap<u32, Vec<u8>> = HashMap::new();
    let mut errors = Vec::new();
    for (rs, p) in buckets {
        match p {
            AggregatedPayload::MemBytes(b) => {
                for r in rs.iter() {
                    data.insert(r, b.clone());
                }
            }
            AggregatedPayload::Error { message } => {
                errors.push(format!("{}: error: {message}", format_rank_ranges(&rs)))
            }
            _ => {}
        }
    }
    if !errors.is_empty() {
        return Ok(Err(errors.join("\n")));
    }
    let blocks: Vec<Block> = placement
        .into_iter()
        .filter_map(|(r, coords)| {
            data.get(&r).map(|b| Block {
                coords,
                values: spec.elem.decode(b),
            })
        })
        .collect();
    let g = array::stitch(spec, &grid_dims, &blocks).map_err(|e| anyhow::anyhow!(e))?;
    Ok(Ok(g))
}

pub fn sort_buckets<T>(mut buckets: Vec<(RankSet, T)>) -> Vec<(RankSet, T)> {
    buckets.sort_by_key(|(rs, _)| rs.iter().next().unwrap_or(u32::MAX));
    buckets
}

/// Collapses identical `EvaluateExpr` results across rank ranges deterministically:
/// `[0-6, 8-15]: iter = 10`
/// `[7]: iter = 9`
pub fn format_eval_buckets(expr: &str, buckets: Vec<(RankSet, AggregatedPayload)>) -> String {
    format_eval_buckets_with_fmt(expr, buckets, None)
}

/// Like [`format_eval_buckets`], optionally applying a GDB-style scalar format specifier
/// (`/x`, `/X`, `/d`, `/u`, `/o`, `/t`, `/c`) when values parse as integers.
pub fn format_eval_buckets_with_fmt(
    expr: &str,
    buckets: Vec<(RankSet, AggregatedPayload)>,
    fmt: Option<char>,
) -> String {
    let mut merged_vals: HashMap<String, RankSet> = HashMap::new();
    let mut merged_errs: HashMap<String, RankSet> = HashMap::new();

    for (rs, payload) in buckets {
        match payload {
            AggregatedPayload::EvalResult { value, .. } => {
                let shown = match fmt {
                    Some(spec) => format_value_with_spec(&value, spec),
                    None => value,
                };
                merged_vals
                    .entry(shown)
                    .and_modify(|acc| acc.union_assign(&rs))
                    .or_insert(rs);
            }
            AggregatedPayload::Error { message } => {
                merged_errs
                    .entry(message)
                    .and_modify(|acc| acc.union_assign(&rs))
                    .or_insert(rs);
            }
            _ => {}
        }
    }

    let mut ordered_lines: Vec<(u32, String)> = Vec::new();
    for (val, rs) in merged_vals {
        let min_r = rs.iter().next().unwrap_or(u32::MAX);
        ordered_lines.push((
            min_r,
            format!("{}: {expr} = {val}", format_rank_ranges(&rs)),
        ));
    }
    for (err, rs) in merged_errs {
        let min_r = rs.iter().next().unwrap_or(u32::MAX);
        ordered_lines.push((
            min_r,
            format!("{}: {expr} -> <error: {err}>", format_rank_ranges(&rs)),
        ));
    }
    ordered_lines.sort_by_key(|(min_r, _)| *min_r);
    if ordered_lines.is_empty() {
        return format!("(no active ranks evaluated `{expr}`)");
    }
    ordered_lines
        .into_iter()
        .map(|(_, l)| l)
        .collect::<Vec<_>>()
        .join("\n")
}

fn parse_gdb_int(raw: &str) -> Option<i128> {
    let tok = raw.split_whitespace().next()?;
    if let Some(neg) = tok.strip_prefix('-') {
        let mag = if let Some(h) = neg.strip_prefix("0x").or_else(|| neg.strip_prefix("0X")) {
            i128::from_str_radix(h, 16).ok()?
        } else {
            neg.parse::<i128>().ok()?
        };
        Some(-mag)
    } else if let Some(h) = tok.strip_prefix("0x").or_else(|| tok.strip_prefix("0X")) {
        i128::from_str_radix(h, 16).ok()
    } else if let Some(b) = tok.strip_prefix("0b").or_else(|| tok.strip_prefix("0B")) {
        i128::from_str_radix(b, 2).ok()
    } else {
        tok.parse::<i128>().ok()
    }
}

pub(super) fn format_value_with_spec(raw: &str, spec: char) -> String {
    let Some(val) = parse_gdb_int(raw) else {
        return raw.to_string();
    };
    let as_u64 = val as u64;
    match spec {
        'x' => format!("0x{as_u64:x}"),
        'X' => format!("0x{as_u64:X}"),
        'd' => format!("{val}"),
        'u' => format!("{as_u64}"),
        'o' => format!("0{as_u64:o}"),
        't' => format!("0b{as_u64:b}"),
        'c' => {
            let b = (as_u64 & 0xff) as u8;
            if b.is_ascii_graphic() || b == b' ' {
                format!("{val} '{}'", b as char)
            } else {
                format!("{val} '\\x{b:02x}'")
            }
        }
        _ => raw.to_string(),
    }
}

/// Formats raw memory bytes returned by `read_arrays` for `x` / `examine`, collapsed by `RankSet`.
pub(super) fn format_examined_bytes(
    bytes: &[u8],
    count: u32,
    format: ExamineFormat,
    unit: ExamineUnit,
) -> String {
    let u = unit.byte_size();
    let max_elems = (bytes.len() / u).min(count as usize);
    let cols = match unit {
        ExamineUnit::Byte | ExamineUnit::Half => 8,
        ExamineUnit::Word => 4,
        ExamineUnit::Giant => 2,
    };
    let mut out = String::new();
    for row in 0..max_elems.div_ceil(cols) {
        let start = row * cols;
        let end = (start + cols).min(max_elems);
        let mut cells = Vec::with_capacity(end - start);
        for idx in start..end {
            let chunk = &bytes[idx * u..(idx + 1) * u];
            let cell = match format {
                ExamineFormat::Hex => match u {
                    1 => format!("0x{:02x}", chunk[0]),
                    2 => format!("0x{:04x}", u16::from_le_bytes(chunk.try_into().unwrap())),
                    4 => format!("0x{:08x}", u32::from_le_bytes(chunk.try_into().unwrap())),
                    _ => format!("0x{:016x}", u64::from_le_bytes(chunk.try_into().unwrap())),
                },
                ExamineFormat::Unsigned => match u {
                    1 => format!("{}", chunk[0]),
                    2 => format!("{}", u16::from_le_bytes(chunk.try_into().unwrap())),
                    4 => format!("{}", u32::from_le_bytes(chunk.try_into().unwrap())),
                    _ => format!("{}", u64::from_le_bytes(chunk.try_into().unwrap())),
                },
                ExamineFormat::Signed => match u {
                    1 => format!("{}", chunk[0] as i8),
                    2 => format!("{}", i16::from_le_bytes(chunk.try_into().unwrap())),
                    4 => format!("{}", i32::from_le_bytes(chunk.try_into().unwrap())),
                    _ => format!("{}", i64::from_le_bytes(chunk.try_into().unwrap())),
                },
                ExamineFormat::Float => match u {
                    4 => format!("{}", f32::from_le_bytes(chunk.try_into().unwrap())),
                    8 => format!("{}", f64::from_le_bytes(chunk.try_into().unwrap())),
                    _ => format!("0x{:02x}", chunk[0]),
                },
                ExamineFormat::Binary => match u {
                    1 => format!("0b{:08b}", chunk[0]),
                    2 => format!("0b{:016b}", u16::from_le_bytes(chunk.try_into().unwrap())),
                    4 => format!("0b{:032b}", u32::from_le_bytes(chunk.try_into().unwrap())),
                    _ => format!("0b{:064b}", u64::from_le_bytes(chunk.try_into().unwrap())),
                },
                ExamineFormat::Char => {
                    let b = chunk[0];
                    if b.is_ascii_graphic() || b == b' ' {
                        format!("'{}'", b as char)
                    } else {
                        format!("'\\x{b:02x}'")
                    }
                }
            };
            cells.push(cell);
        }
        if row > 0 {
            out.push('\n');
        }
        out.push_str(&format!("  +{:04x}: {}", start * u, cells.join("  ")));
    }
    out
}

pub(super) fn format_examined_buckets(
    expr: &str,
    count: u32,
    format: ExamineFormat,
    unit: ExamineUnit,
    buckets: Vec<(RankSet, AggregatedPayload)>,
) -> String {
    let mut merged: HashMap<String, RankSet> = HashMap::new();
    let mut errors: HashMap<String, RankSet> = HashMap::new();
    for (rs, payload) in buckets {
        match payload {
            AggregatedPayload::MemBytes(bytes) => {
                let txt = format_examined_bytes(&bytes, count, format, unit);
                merged
                    .entry(txt)
                    .and_modify(|acc| acc.union_assign(&rs))
                    .or_insert(rs);
            }
            AggregatedPayload::Error { message } => {
                errors
                    .entry(message)
                    .and_modify(|acc| acc.union_assign(&rs))
                    .or_insert(rs);
            }
            _ => {}
        }
    }
    let mut ordered: Vec<(u32, String)> = Vec::new();
    for (txt, rs) in merged {
        let min_r = rs.iter().next().unwrap_or(u32::MAX);
        ordered.push((
            min_r,
            format!("{} ({expr}):\n{txt}", format_rank_ranges(&rs)),
        ));
    }
    for (err, rs) in errors {
        let min_r = rs.iter().next().unwrap_or(u32::MAX);
        ordered.push((
            min_r,
            format!("{}: {expr} -> <error: {err}>", format_rank_ranges(&rs)),
        ));
    }
    ordered.sort_by_key(|(m, _)| *m);
    if ordered.is_empty() {
        return format!("(no active ranks read `{expr}`)");
    }
    ordered
        .into_iter()
        .map(|(_, l)| l)
        .collect::<Vec<_>>()
        .join("\n")
}

/// A value that is only a pointer (`0x...`): different on every rank by construction and useless to compare.
pub(super) fn is_address_value(v: &str) -> bool {
    let t = v.trim();
    t.strip_prefix("0x")
        .map(|h| !h.is_empty() && h.chars().next().is_some_and(|c| c.is_ascii_hexdigit()))
        .unwrap_or(false)
        && !t.contains('<')
}

/// Lists divergent variables one line per distinct value, except variables whose values are all addresses: those
/// differ on every rank by construction, so they collapse into one line of names (keeps the agent digest short).
pub(super) fn push_divergent_vars(out: &mut Vec<String>, divergent: &[CollapsedVar]) {
    let mut address_only: Vec<&str> = Vec::new();
    for cv in divergent {
        if cv.buckets.iter().all(|(_, v)| is_address_value(v)) {
            address_only.push(&cv.name);
            continue;
        }
        for (rs, val) in &cv.buckets {
            out.push(format!(
                "    {}: {} = {}",
                format_rank_ranges(rs),
                cv.name,
                val
            ));
        }
    }
    if !address_only.is_empty() {
        out.push(format!(
            "    (pointers, differ per rank, addresses omitted): {}",
            address_only.join(", ")
        ));
    }
}

/// Function names that mean "this rank is inside MPI start-up".
pub(super) fn is_mpi_init_frame(func: &str) -> bool {
    let u = func.trim_start_matches('_').to_ascii_uppercase();
    let init = u.strip_prefix('P').unwrap_or(&u);
    (init.starts_with("MPI_INIT") && !init.starts_with("MPI_INITIALIZED"))
        || u.starts_with("OMPI_MPI_INIT")
        || u.starts_with("OMPI_INIT_F")
        || u.starts_with("MPIR_INIT")
        || u.starts_with("MPII_INIT")
}

/// An MPI call that cannot be running before `MPI_Init` has completed on this rank (`MPI_Barrier`,
/// `MPI_Recv`, `mpi_allreduce_`, ...). The few calls that are legal before `MPI_Init` do not count.
pub(super) fn is_mpi_after_init_frame(func: &str) -> bool {
    let u = func.trim_start_matches('_').to_ascii_uppercase();
    let name = u
        .strip_prefix('P')
        .filter(|r| r.starts_with("MPI_"))
        .unwrap_or(&u);
    name.starts_with("MPI_")
        && !is_mpi_init_frame(func)
        && ![
            "MPI_INITIALIZED",
            "MPI_FINALIZED",
            "MPI_GET_VERSION",
            "MPI_GET_LIBRARY_VERSION",
        ]
        .iter()
        .any(|legal| name.starts_with(legal))
}

/// Ranks with an `MPI_Init`/`MPI_Init_thread` frame on their stack (start-up still in progress).
pub(super) fn ranks_in_mpi_init(tree: &ParallelStackTree) -> RankSet {
    let mut out = RankSet::empty();
    for n in tree.nodes() {
        if is_mpi_init_frame(&n.key.func) {
            out.union_assign(&n.ranks);
        }
    }
    out
}

/// Ranks blocked in (or running) an MPI call that needs a completed `MPI_Init`. `MPI_Init` is
/// collective, so one such rank, with no rank still inside an init frame, shows that start-up has
/// finished everywhere, whatever the language binding did or did not wrap.
pub(super) fn ranks_in_mpi_after_init(tree: &ParallelStackTree) -> RankSet {
    let mut out = RankSet::empty();
    for n in tree.nodes() {
        if is_mpi_after_init_frame(&n.key.func) {
            out.union_assign(&n.ranks);
        }
    }
    out
}

fn is_optimized_out_val(v: &str) -> bool {
    let t = v.trim();
    t == "<optimized out>" || t.starts_with("<optimized out>")
}

/// Folds GDB's `var@entry` values into any matching `<optimized out>` base variable (`WI-064`)
/// and drops redundant `@entry` rows once folded.
pub fn fold_entry_vars(vars: Vec<CollapsedVar>) -> Vec<CollapsedVar> {
    let mut base_names: HashSet<String> = HashSet::new();
    let mut entry_vals: HashMap<String, HashMap<u32, String>> = HashMap::new();
    for cv in &vars {
        if let Some(base) = cv.name.strip_suffix("@entry") {
            let map = entry_vals.entry(base.to_string()).or_default();
            for (rs, val) in &cv.buckets {
                if !is_optimized_out_val(val) && !val.trim().is_empty() {
                    for r in rs.iter() {
                        map.insert(r, val.clone());
                    }
                }
            }
        } else {
            base_names.insert(cv.name.clone());
        }
    }

    let mut out = Vec::with_capacity(vars.len());
    for mut cv in vars {
        if let Some(base) = cv.name.strip_suffix("@entry") {
            if base_names.contains(base) {
                continue;
            }
            out.push(cv);
            continue;
        }
        if let Some(per_rank_entry) = entry_vals.get(&cv.name) {
            let has_opt = cv.buckets.iter().any(|(_, v)| is_optimized_out_val(v));
            if has_opt {
                let mut rebuilt: HashMap<String, RankSet> = HashMap::new();
                for (rs, val) in cv.buckets {
                    if is_optimized_out_val(&val) {
                        for r in rs.iter() {
                            let chosen = per_rank_entry
                                .get(&r)
                                .map(|ev| format!("{ev} (at entry)"))
                                .unwrap_or_else(|| val.clone());
                            rebuilt
                                .entry(chosen)
                                .and_modify(|acc| {
                                    acc.insert(r);
                                })
                                .or_insert_with(|| RankSet::singleton(r));
                        }
                    } else {
                        rebuilt
                            .entry(val)
                            .and_modify(|acc| acc.union_assign(&rs))
                            .or_insert(rs);
                    }
                }
                let mut vb: Vec<(RankSet, String)> =
                    rebuilt.into_iter().map(|(v, rs)| (rs, v)).collect();
                vb.sort_by_key(|(rs, _)| rs.iter().next().unwrap_or(u32::MAX));
                cv.buckets = vb;
            }
        }
        // Normalize verbose GDB unreadable-variable diagnostics (`<error reading variable...>`,
        // `Value cannot be represented as integer of 8 bytes`, etc.) to `<unreadable>` and merge
        // ranks so unreadable values never appear as per-rank-group error strings (`WI-071`).
        if cv
            .buckets
            .iter()
            .any(|(_, v)| crate::raise::is_unreadable_gdb_value(v))
        {
            let mut merged: HashMap<String, RankSet> = HashMap::new();
            for (rs, val) in cv.buckets {
                let norm = if crate::raise::is_unreadable_gdb_value(&val) {
                    "<unreadable>".to_string()
                } else {
                    val
                };
                merged
                    .entry(norm)
                    .and_modify(|acc| acc.union_assign(&rs))
                    .or_insert(rs);
            }
            let mut vb: Vec<(RankSet, String)> =
                merged.into_iter().map(|(v, rs)| (rs, v)).collect();
            vb.sort_by_key(|(rs, _)| rs.iter().next().unwrap_or(u32::MAX));
            cv.buckets = vb;
        }
        out.push(cv);
    }
    out
}

/// Splits variables that GDB could not read on *any* rank out of `vars` so callers can print one
/// concise `Unreadable locals (GDB): ...` line instead of repeating error strings per rank group
/// (`WI-071`).
pub fn partition_unreadable_vars(vars: Vec<CollapsedVar>) -> (Vec<CollapsedVar>, Vec<String>) {
    let mut readable = Vec::with_capacity(vars.len());
    let mut unreadable = Vec::new();
    for cv in vars {
        if !cv.buckets.is_empty()
            && cv
                .buckets
                .iter()
                .all(|(_, v)| crate::raise::is_unreadable_gdb_value(v))
        {
            unreadable.push(cv.name);
        } else {
            readable.push(cv);
        }
    }
    (readable, unreadable)
}

/// Counts `(still_optimized_out, total)` across non-`@entry` locals (`WI-064`).
pub fn optimized_out_counts(vars: &[CollapsedVar]) -> (usize, usize) {
    let mut opt = 0usize;
    let mut total = 0usize;
    for cv in vars {
        if cv.name.ends_with("@entry") {
            continue;
        }
        total += 1;
        if !cv.buckets.is_empty() && cv.buckets.iter().all(|(_, v)| is_optimized_out_val(v)) {
            opt += 1;
        }
    }
    (opt, total)
}

/// Fetches frame variables across `target`, collapses identical values per variable name, and
/// attempts `@entry` recovery for `<optimized out>` function arguments (`WI-064`).
pub async fn fetch_collapsed_locals(
    sess: &SessionController,
    target: &RankSet,
) -> Vec<CollapsedVar> {
    let mut vars = fold_entry_vars(collapse_var_buckets(sess.fetch_locals(target).await));

    // For function arguments still `<optimized out>` (e.g. `-O2` builds where GDB did not include
    // `arg@entry` in `-stack-list-variables`), probe `arg@entry` explicitly (bounded to 4 args).
    let mut probed = 0usize;
    for cv in &mut vars {
        if probed >= 4 {
            break;
        }
        if !cv.is_arg || cv.name.ends_with("@entry") {
            continue;
        }
        let mut opt_ranks = RankSet::empty();
        for (rs, val) in &cv.buckets {
            if is_optimized_out_val(val) {
                opt_ranks.union_assign(rs);
            }
        }
        if opt_ranks.is_empty() {
            continue;
        }
        probed += 1;
        let expr = format!("{}@entry", cv.name);
        let Ok(eval_buckets) = tokio::time::timeout(
            Duration::from_secs(2),
            sess.evaluate_expr(&opt_ranks, &expr),
        )
        .await
        else {
            continue;
        };
        let mut recovered: HashMap<u32, String> = HashMap::new();
        for (rs, payload) in eval_buckets {
            if let AggregatedPayload::EvalResult { value, .. } = payload {
                let trimmed = value.trim();
                if !trimmed.is_empty() && !is_optimized_out_val(trimmed) {
                    for r in rs.iter() {
                        recovered.insert(r, format!("{trimmed} (at entry)"));
                    }
                }
            }
        }
        if !recovered.is_empty() {
            let mut rebuilt: HashMap<String, RankSet> = HashMap::new();
            for (rs, val) in std::mem::take(&mut cv.buckets) {
                if is_optimized_out_val(&val) {
                    for r in rs.iter() {
                        let chosen = recovered.get(&r).cloned().unwrap_or_else(|| val.clone());
                        rebuilt
                            .entry(chosen)
                            .and_modify(|acc| {
                                acc.insert(r);
                            })
                            .or_insert_with(|| RankSet::singleton(r));
                    }
                } else {
                    rebuilt
                        .entry(val)
                        .and_modify(|acc| acc.union_assign(&rs))
                        .or_insert(rs);
                }
            }
            let mut vb: Vec<(RankSet, String)> =
                rebuilt.into_iter().map(|(v, rs)| (rs, v)).collect();
            vb.sort_by_key(|(rs, _)| rs.iter().next().unwrap_or(u32::MAX));
            cv.buckets = vb;
        }
    }

    vars
}

/// Fetches the program's integer-like globals across `target` (`WI-074`), collapsed like locals.
pub async fn fetch_collapsed_globals(
    sess: &SessionController,
    target: &RankSet,
) -> Vec<CollapsedVar> {
    collapse_var_buckets(sess.fetch_globals(target).await)
}

/// Globals that differ across ranks, one compact line each (`WI-074`). Variables that only hold
/// the rank number are dropped; variables with the fewest distinct values come first (replicated
/// state that broke on a few ranks); at most `max_lines` lines plus a count of the rest.
pub fn format_divergent_globals(vars: &[CollapsedVar], max_lines: usize) -> Vec<String> {
    let is_rank_id = |cv: &CollapsedVar| {
        cv.buckets.iter().all(|(rs, v)| {
            rs.len() == 1 && v.trim().parse::<u64>().ok() == rs.iter().next().map(u64::from)
        })
    };
    let mut div: Vec<&CollapsedVar> = vars
        .iter()
        .filter(|cv| cv.buckets.len() > 1 && !is_rank_id(cv))
        .collect();
    if div.is_empty() {
        return Vec::new();
    }
    div.sort_by(|a, b| {
        a.buckets
            .len()
            .cmp(&b.buckets.len())
            .then_with(|| a.name.cmp(&b.name))
    });
    let mut out =
        vec!["  Divergent Globals (program variables that differ across ranks):".to_string()];
    for cv in div.iter().take(max_lines) {
        let shown: Vec<String> = cv
            .buckets
            .iter()
            .take(if cv.buckets.len() > 4 { 3 } else { 4 })
            .map(|(rs, v)| format!("{}={v}", format_rank_ranges(rs)))
            .collect();
        let more = if cv.buckets.len() > 4 {
            format!(" ... ({} distinct values)", cv.buckets.len())
        } else {
            String::new()
        };
        out.push(format!("    {}: {}{more}", cv.name, shown.join(" ")));
    }
    if div.len() > max_lines {
        out.push(format!("    (+{} more)", div.len() - max_lines));
    }
    out
}

/// Whether ranks disagree about a variable. A value recovered from the entry registers (`7 (at entry)`) counts as
/// the plain value (`7`): the label says where the number came from, and must not by itself make ranks that agree
/// look divergent.
pub(super) fn var_is_divergent(v: &CollapsedVar) -> bool {
    let mut first: Option<&str> = None;
    for (_, val) in &v.buckets {
        let plain = val.strip_suffix(" (at entry)").unwrap_or(val);
        match first {
            None => first = Some(plain),
            Some(f) if f != plain => return true,
            _ => {}
        }
    }
    false
}

/// Collapses per-rank `LocalsList` payloads into one entry per variable name with its distinct values.
fn collapse_var_buckets(buckets: Vec<(RankSet, AggregatedPayload)>) -> Vec<CollapsedVar> {
    let buckets = sort_buckets(buckets);
    let mut order: Vec<String> = Vec::new();
    let mut meta: HashMap<String, (Option<String>, bool)> = HashMap::new();
    let mut by_var: HashMap<String, HashMap<String, RankSet>> = HashMap::new();

    for (rs, payload) in buckets {
        if let AggregatedPayload::LocalsList { vars } = payload {
            for LocalVarWire {
                name,
                var_type,
                value,
                is_arg,
            } in vars
            {
                if !meta.contains_key(&name) {
                    order.push(name.clone());
                    meta.insert(name.clone(), (var_type, is_arg));
                }
                let val_str = value.unwrap_or_else(|| "<optimized out>".into());
                by_var
                    .entry(name)
                    .or_default()
                    .entry(val_str)
                    .and_modify(|acc| acc.union_assign(&rs))
                    .or_insert_with(|| rs.clone());
            }
        }
    }

    order
        .into_iter()
        .map(|name| {
            let (var_type, is_arg) = meta.remove(&name).unwrap_or((None, false));
            let map = by_var.remove(&name).unwrap_or_default();
            let mut vb: Vec<(RankSet, String)> = map.into_iter().map(|(v, rs)| (rs, v)).collect();
            vb.sort_by_key(|(rs, _)| rs.iter().next().unwrap_or(u32::MAX));
            CollapsedVar {
                name,
                var_type,
                is_arg,
                buckets: vb,
            }
        })
        .collect()
}

pub(super) fn format_session_banner(sess: &SessionController, prefix: &str) -> String {
    let sched = sess
        .scheduler_job()
        .map(|j| format!(", {}", j.summary()))
        .unwrap_or_default();
    sess.with_psets(|ps| {
        format!(
            "{prefix}: ranks={} ({} total) across {} node(s), stopped={}, focused={}{sched}",
            format_rank_ranges(ps.all()),
            ps.world_size(),
            sess.coordinator().registered_nodes().len(),
            format_rank_ranges(ps.stopped()),
            ps.focused().0
        )
    })
}

pub(super) fn format_stop_summary(sess: &SessionController, target: &RankSet) -> String {
    let exited = sess.exited_ranks();
    let exit_status = sess.exit_statuses();
    let frames = sess.latest_frames();
    let gpu = sess.gpu_focus();
    let why = sess.fault_reasons();
    let notes = sess.stop_notes();
    let faulting = sess.with_psets(|ps| ps.faulting().clone());

    let mut loc_groups: HashMap<String, RankSet> = HashMap::new();
    for r in target.iter() {
        if exited.contains(r) {
            let how = exit_status
                .get(&r)
                .map(|h| format!("exited ({h})"))
                .unwrap_or_else(|| "exited".into());
            loc_groups
                .entry(how)
                .and_modify(|s| {
                    s.insert(r);
                })
                .or_insert_with(|| RankSet::singleton(r));
        } else if let Some(fr) = frames.get(&r) {
            let tag = match (&fr.file, fr.line) {
                (Some(f), Some(ln)) => format!("stopped in {} ({f}:{ln})", fr.func),
                _ => format!("stopped in {} (0x{:x})", fr.func, fr.addr),
            };
            let tag = match gpu.get(&r) {
                Some(g) => format!("{tag} [{}]", g.describe()),
                None => tag,
            };
            let tag = match notes.get(&r) {
                Some(n) => format!("{tag} — {n}"),
                None => tag,
            };
            let full_tag = if faulting.contains(r) {
                match why.get(&r) {
                    Some(w) => format!("FAULT {tag} — {w}"),
                    None => format!("FAULT {tag}"),
                }
            } else {
                tag
            };
            loc_groups
                .entry(full_tag)
                .and_modify(|s| {
                    s.insert(r);
                })
                .or_insert_with(|| RankSet::singleton(r));
        }
    }

    let mut ordered: Vec<(u32, String)> = loc_groups
        .into_iter()
        .map(|(desc, rs)| {
            let min_r = rs.iter().next().unwrap_or(u32::MAX);
            (min_r, format!("{}: {desc}", format_rank_ranges(&rs)))
        })
        .collect();
    ordered.sort_by_key(|(m, _)| *m);
    if ordered.is_empty() {
        "OK".into()
    } else {
        ordered
            .into_iter()
            .map(|(_, s)| s)
            .collect::<Vec<_>>()
            .join("\n")
    }
}

pub(super) fn format_ranks_overview(sess: &SessionController) -> String {
    let exited = sess.exited_ranks();
    let sched = sess
        .scheduler_job()
        .map(|j| format!(" | Job: {}", j.summary()))
        .unwrap_or_default();
    let header = sess.with_psets(|ps| {
        let (fname, fset) = ps.focused();
        format!(
            "Nodes: {} | World: {} | Focus: {fname} {} | Stopped: {} | Running: {} | Faulting: {} | Exited: {}{sched}",
            sess.coordinator().registered_nodes().len(),
            ps.world_size(),
            format_rank_ranges(fset),
            format_rank_ranges(ps.stopped()),
            format_rank_ranges(ps.running()),
            format_rank_ranges(ps.faulting()),
            format_rank_ranges(&exited),
        )
    });
    let all = sess.with_psets(|ps| ps.all().clone());
    let locs = format_stop_summary(sess, &all);
    format!("{header}\n{locs}")
}

pub fn render_numbered_stack_tree(tree: &ParallelStackTree) -> String {
    render_numbered_stack_tree_with_unwinding(tree, &RankSet::empty())
}

/// Renders the numbered parallel stack tree, tagging frames beneath `_Unwind_*` /
/// `__gxx_personality_v0` / `__cxa_throw` (or C++ destructors entered on `unwinding_ranks` after
/// a captured `__cxa_throw`) with `[unwinding]` (`WI-063`).
pub fn render_numbered_stack_tree_with_unwinding(
    tree: &ParallelStackTree,
    unwinding_ranks: &RankSet,
) -> String {
    if tree.nodes().is_empty() {
        return "(empty stack tree)\n".to_string();
    }
    let labels = tree.disambiguated_file_labels();
    let mut out = String::new();
    for &root_id in tree.roots() {
        render_numbered_node(
            tree,
            root_id,
            "",
            true,
            true,
            false,
            unwinding_ranks,
            &labels,
            &mut out,
        );
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn render_numbered_node(
    tree: &ParallelStackTree,
    node_id: usize,
    prefix: &str,
    is_last: bool,
    is_root: bool,
    in_unwind: bool,
    unwinding_ranks: &RankSet,
    labels: &HashMap<String, String>,
    out: &mut String,
) {
    use std::fmt::Write;
    let Some(node) = tree.nodes().get(node_id) else {
        return;
    };
    let is_unwind = in_unwind
        || mpidbg_core::is_cpp_unwind_func(&node.key.func)
        || (!unwinding_ranks.is_empty()
            && !(&node.ranks & unwinding_ranks).is_empty()
            && mpidbg_core::is_cpp_destructor_func(&node.key.func));
    let branch = if is_root {
        ""
    } else if is_last {
        "└─► "
    } else {
        "├─► "
    };
    let short_file = node.key.file.as_deref().map(|f| {
        labels
            .get(f)
            .map(String::as_str)
            .unwrap_or_else(|| f.rsplit('/').next().unwrap_or(f))
    });
    let loc = match (short_file, node.lines.first(), node.lines.last()) {
        (Some(f), Some(lo), Some(hi)) if lo == hi => format!(" ({f}:{lo})"),
        (Some(f), Some(lo), Some(hi)) => format!(" ({f}:{lo}-{hi})"),
        (Some(f), None, None) => format!(" ({f})"),
        _ => String::new(),
    };
    let unwind_badge = if is_unwind { " [unwinding]" } else { "" };
    let stopped_badge = if !node.stopped_here.is_empty() {
        format!(" ● ({} stopped)", node.stopped_here.len())
    } else {
        String::new()
    };
    let thread_badge = if node.threads > node.ranks.len() {
        format!(" ×{} threads", node.threads)
    } else {
        String::new()
    };
    let _ = writeln!(
        out,
        "{prefix}{branch}[#{node_id}] {}{loc} — {} rank(s) {}{unwind_badge}{thread_badge}{stopped_badge}",
        node.key.func,
        node.ranks.len(),
        format_rank_ranges(&node.ranks)
    );
    let child_prefix = if is_root {
        format!("{prefix}  ")
    } else if is_last {
        format!("{prefix}    ")
    } else {
        format!("{prefix}│   ")
    };
    for (idx, &cid) in node.children.iter().enumerate() {
        let last = idx + 1 == node.children.len();
        render_numbered_node(
            tree,
            cid,
            &child_prefix,
            last,
            false,
            is_unwind,
            unwinding_ranks,
            labels,
            out,
        );
    }
}

/// Resolves the primary source file & center line for `target` ranks, plus stopped-rank line counts
/// and breakpoint line markers for gutter display.
pub struct SourceContext {
    pub file_path: PathBuf,
    pub display_name: String,
    pub center_line: u32,
    pub lines: Vec<String>,
    pub stopped_counts_by_line: BTreeMap<u32, u32>,
    pub breakpoint_lines: HashSet<u32>,
}

pub fn resolve_source_context(
    sess: &SessionController,
    target: &RankSet,
    spec: Option<&str>,
) -> Result<SourceContext> {
    let frames = sess.latest_frames();

    let (file_path, center_line) = if let Some(s) = spec {
        if let Ok(line_only) = s.parse::<u32>() {
            let fr = find_best_source_frame(&frames, target)
                .context("No current source location available for focused ranks")?;
            let path = resolve_frame_path(fr).context("Source file path unknown")?;
            (path, line_only)
        } else if let Some((fpart, lpart)) = s.rsplit_once(':') {
            let ln: u32 = lpart.parse().unwrap_or(1);
            (PathBuf::from(fpart), ln)
        } else {
            (PathBuf::from(s), 1)
        }
    } else {
        let fr = find_best_source_frame(&frames, target)
            .context("No current source file/line on focused ranks")?;
        let path = resolve_frame_path(fr).context("Source file path not present in DWARF")?;
        (path, fr.line.unwrap_or(1))
    };

    let content = fs::read_to_string(&file_path)
        .with_context(|| format!("Unable to read source file `{}`", file_path.display()))?;
    let lines: Vec<String> = content.lines().map(String::from).collect();

    let base_name = file_path
        .file_name()
        .map(|b| b.to_string_lossy().into_owned())
        .unwrap_or_else(|| file_path.display().to_string());

    let mut stopped_counts_by_line: BTreeMap<u32, u32> = BTreeMap::new();
    let stopped = sess.with_psets(|ps| ps.stopped().clone());
    for r in stopped.iter() {
        if let Some(fr) = frames.get(&r) {
            let matches_file = fr
                .fullname
                .as_deref()
                .is_some_and(|p| Path::new(p) == file_path)
                || fr.file.as_deref() == Some(base_name.as_str());
            if matches_file {
                if let Some(ln) = fr.line {
                    *stopped_counts_by_line.entry(ln).or_insert(0) += 1;
                }
            }
        }
    }

    let mut breakpoint_lines = HashSet::new();
    for bp in sess.breakpoints() {
        if let Some((fpart, lpart)) = bp.location.rsplit_once(':') {
            if let Ok(ln) = lpart.parse::<u32>() {
                if Path::new(fpart) == file_path
                    || Path::new(fpart)
                        .file_name()
                        .is_some_and(|b| b.to_string_lossy() == base_name)
                {
                    breakpoint_lines.insert(ln);
                }
            }
        }
    }

    Ok(SourceContext {
        file_path,
        display_name: base_name,
        center_line,
        lines,
        stopped_counts_by_line,
        breakpoint_lines,
    })
}

fn find_best_source_frame<'a>(
    frames: &'a HashMap<u32, StackFrameWire>,
    target: &RankSet,
) -> Option<&'a StackFrameWire> {
    for r in target.iter() {
        if let Some(fr) = frames.get(&r) {
            if (fr.fullname.is_some() || fr.file.is_some()) && fr.line.is_some() {
                return Some(fr);
            }
        }
    }
    frames
        .values()
        .find(|fr| (fr.fullname.is_some() || fr.file.is_some()) && fr.line.is_some())
}

pub(super) fn resolve_frame_path(fr: &StackFrameWire) -> Option<PathBuf> {
    if let Some(full) = &fr.fullname {
        let p = PathBuf::from(full);
        if p.is_file() {
            return Some(p);
        }
    }
    if let Some(f) = &fr.file {
        let p = PathBuf::from(f);
        if p.is_file() {
            return Some(p);
        }
    }
    fr.fullname.as_ref().map(PathBuf::from)
}

pub(super) fn format_source_listing(
    sess: &SessionController,
    target: &RankSet,
    spec: Option<&str>,
    radius: u32,
) -> Result<String> {
    let ctx = resolve_source_context(sess, target, spec)?;
    if ctx.lines.is_empty() {
        return Ok(format!("{} (empty file)", ctx.file_path.display()));
    }
    let total = ctx.lines.len() as u32;
    let start = ctx.center_line.saturating_sub(radius).max(1);
    let end = (ctx.center_line + radius).min(total);

    let mut out = vec![format!(
        "--- {} (lines {start}..{end}) ---",
        ctx.file_path.display()
    )];
    for ln in start..=end {
        let bp = if ctx.breakpoint_lines.contains(&ln) {
            "●"
        } else {
            " "
        };
        let stop_badge = match ctx.stopped_counts_by_line.get(&ln) {
            Some(&cnt) => format!("►{cnt:<3}"),
            None => "    ".to_string(),
        };
        let code = &ctx.lines[(ln - 1) as usize];
        out.push(format!("{bp}{stop_badge} {ln:>4} | {code}"));
    }
    Ok(out.join("\n"))
}

pub(super) fn format_insert_errors(buckets: Vec<(RankSet, AggregatedPayload)>) -> Vec<String> {
    let mut out = Vec::new();
    for (rs, p) in sort_buckets(buckets) {
        match p {
            AggregatedPayload::Error { message } => {
                out.push(format!("{}: error: {message}", format_rank_ranges(&rs)))
            }
            AggregatedPayload::BreakInserted { resolved_loc, .. }
                if resolved_loc.contains("PENDING") =>
            {
                out.push(format!("{}: {resolved_loc}", format_rank_ranges(&rs)))
            }
            _ => {}
        }
    }
    out
}

/// Multi-line cross-rank statistics report used by `stats` / `outliers`.
pub fn format_stats_report(
    w: &mpidbg_protocol::VarStatsWire,
    s: &mpidbg_core::StatsSummary,
) -> String {
    let mut lines = Vec::new();
    let spark = mpidbg_core::sparkline(w, 48);
    lines.push(format!("{}: {spark}", w.expr));
    if s.count > 0 {
        let (mn, mnr) = s.min.unwrap();
        let (mx, mxr) = s.max.unwrap();
        lines.push(format!(
            "  n={}  min={mn:.6e} (r{mnr})  max={mx:.6e} (r{mxr})  mean={:.6e}  sd={:.6e}",
            s.count, s.mean, s.stddev
        ));
    }
    if !s.nan.is_empty() {
        lines.push(format!(
            "  NaN!  {} ({} rank(s))",
            format_rank_ranges(&s.nan),
            s.nan.len()
        ));
    }
    if !s.inf.is_empty() {
        lines.push(format!(
            "  Inf!  {} ({} rank(s))",
            format_rank_ranges(&s.inf),
            s.inf.len()
        ));
    }
    if !s.sigma_outliers.is_empty() {
        lines.push(format!(
            "  >{}σ  {}",
            mpidbg_core::var_stats::OUTLIER_SIGMA,
            format_rank_ranges(&s.sigma_outliers)
        ));
    }
    if !s.non_numeric.is_empty() {
        lines.push(format!(
            "  non-numeric on {}: {}",
            format_rank_ranges(&s.non_numeric),
            w.non_numeric_sample.as_deref().unwrap_or("")
        ));
    }
    if !s.errors.is_empty() {
        lines.push(format!(
            "  error on {}: {}",
            format_rank_ranges(&s.errors),
            w.error_sample.as_deref().unwrap_or("")
        ));
    }
    let outl = s.outliers();
    lines.push(if outl.is_empty() {
        "  outliers: none".to_string()
    } else {
        format!("  outliers: {}", format_rank_ranges(&outl))
    });
    lines.join("\n")
}

/// Formats `AggregatedPayload::FrameSelected` buckets collapsed across rank sets (`WI-031`).
pub fn format_frame_buckets(buckets: Vec<(RankSet, AggregatedPayload)>) -> String {
    let mut merged: HashMap<String, RankSet> = HashMap::new();
    for (rs, payload) in buckets {
        let desc = match payload {
            AggregatedPayload::FrameSelected { frame } => {
                let loc = match (&frame.file, frame.line) {
                    (Some(f), Some(ln)) => format!("{f}:{ln}"),
                    (Some(f), None) => f.clone(),
                    _ if frame.addr != 0 => format!("0x{:x}", frame.addr),
                    _ => "unknown".into(),
                };
                format!("#{} {} ({loc})", frame.level, frame.func)
            }
            AggregatedPayload::Error { message } => format!("<error: {message}>"),
            _ => continue,
        };
        merged
            .entry(desc)
            .and_modify(|acc| acc.union_assign(&rs))
            .or_insert(rs);
    }
    let mut ordered: Vec<(u32, String)> = merged
        .into_iter()
        .map(|(desc, rs)| {
            let min_r = rs.iter().next().unwrap_or(u32::MAX);
            (min_r, format!("{}: {desc}", format_rank_ranges(&rs)))
        })
        .collect();
    ordered.sort_by_key(|(m, _)| *m);
    if ordered.is_empty() {
        "(no stopped ranks in target scope)".into()
    } else {
        ordered
            .into_iter()
            .map(|(_, s)| s)
            .collect::<Vec<_>>()
            .join("\n")
    }
}

pub(super) fn format_source_window_for_file(
    file_hint: &str,
    center_line: u32,
    highlight_lines: &BTreeMap<u32, String>,
    radius: u32,
) -> Option<String> {
    let path = PathBuf::from(file_hint);
    let content = fs::read_to_string(&path).ok()?;
    let lines: Vec<&str> = content.lines().collect();
    if lines.is_empty() {
        return None;
    }
    let total = lines.len() as u32;
    let start = center_line.saturating_sub(radius).max(1);
    let end = (center_line + radius).min(total);
    let mut out = vec![format!(
        "  --- {} (lines {start}..{end}) ---",
        path.display()
    )];
    for ln in start..=end {
        let code = lines[(ln - 1) as usize];
        let tag = highlight_lines
            .get(&ln)
            .map(|s| format!("  // <-- {s}"))
            .unwrap_or_default();
        let marker = if highlight_lines.contains_key(&ln) {
            "►"
        } else {
            " "
        };
        out.push(format!("  {marker} {ln:>4} | {code}{tag}"));
    }
    Some(out.join("\n"))
}

/// Source files that can define the functions called from `stop_file`: the same directory and its usual neighbours
/// (`../include`, `../src`, `..`), the stop file first. Bounded: 200 files, 1.5 MB each.
fn provenance_sources(stop_file: &Path) -> Vec<mpidbg_core::provenance::SourceFile> {
    const EXTS: &[&str] = &["c", "h", "cc", "cpp", "cxx", "hpp", "hh", "cu", "cuh"];
    let dir = stop_file.parent().unwrap_or(Path::new("."));
    let mut dirs: Vec<PathBuf> = vec![dir.to_path_buf()];
    for rel in ["include", "inc", "../include", "../src", ".."] {
        dirs.push(dir.join(rel));
    }
    let mut seen: HashSet<PathBuf> = HashSet::new();
    let mut out = Vec::new();
    let mut push = |p: &Path, out: &mut Vec<mpidbg_core::provenance::SourceFile>| {
        let Ok(canon) = p.canonicalize() else { return };
        if !seen.insert(canon.clone()) || out.len() >= 200 {
            return;
        }
        let ok_ext = canon
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| EXTS.contains(&e));
        let small = fs::metadata(&canon).is_ok_and(|m| m.len() <= 1_500_000);
        if !(ok_ext && small) {
            return;
        }
        if let Ok(text) = fs::read_to_string(&canon) {
            let name = canon
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            out.push(mpidbg_core::provenance::SourceFile { name, text });
        }
    };
    push(stop_file, &mut out);
    for d in dirs {
        let Ok(rd) = fs::read_dir(&d) else { continue };
        let mut names: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|e| e.path())).collect();
        names.sort();
        for p in names {
            push(&p, &mut out);
        }
    }
    out
}

/// One gdb value as shown in the provenance block. A pointer (`0x...` from MI, `(type *) 0x...` from the CLI)
/// collapses to `NULL`, `invalid pointer 0x7e1` (below 64 KiB nothing is ever mapped: a header word or an index read
/// as an address) or `non-NULL`, so ranks that hold different valid addresses still group together.
pub(super) fn normalize_provenance_value(v: &str) -> String {
    let t = v.trim();
    let after = t.find("*) ").map_or(t, |p| t[p + 3..].trim_start());
    let (first, rest) = after.split_once(char::is_whitespace).unwrap_or((after, ""));
    let rest = rest.trim();
    if let Some(Ok(addr)) = first.strip_prefix("0x").map(|h| u64::from_str_radix(h, 16)) {
        return match addr {
            0 => "NULL".into(),
            a if a < 0x1_0000 => format!("invalid pointer 0x{a:x}"),
            _ if rest.is_empty() => "non-NULL".into(),
            _ => format!("non-NULL {rest}"),
        };
    }
    t.to_string()
}

/// `"NULL on [1-3]"`, `"8 on [1,3], 9 on [2]"`; `None` when no rank could evaluate the expression.
pub(super) fn compact_eval_values(buckets: Vec<(RankSet, AggregatedPayload)>) -> Option<String> {
    let mut by_value: Vec<(String, RankSet)> = Vec::new();
    for (rs, payload) in buckets {
        let AggregatedPayload::EvalResult { value, .. } = payload else {
            continue;
        };
        let v = normalize_provenance_value(&value);
        match by_value.iter_mut().find(|(x, _)| *x == v) {
            Some((_, acc)) => acc.union_assign(&rs),
            None => by_value.push((v, rs)),
        }
    }
    if by_value.is_empty() {
        return None;
    }
    by_value.sort_by_key(|(_, rs)| rs.iter().next().unwrap_or(u32::MAX));
    Some(
        by_value
            .iter()
            .map(|(v, rs)| format!("{v} on {}", format_rank_ranges(rs)))
            .collect::<Vec<_>>()
            .join(", "),
    )
}

/// Value provenance of the statement the ranks are stopped at (`WI-061`): the user-function calls whose results flow
/// into it (a backward slice over the source text of the frame's function), each with its per-rank return value
/// obtained by calling it in the stopped process when that is provably free of side effects.
pub async fn provenance_report(sess: &SessionController, target: &RankSet) -> Result<String> {
    use mpidbg_core::provenance::{eval_exprs, render, SourceIndex};
    let frames = sess.latest_frames();
    let fr = target
        .iter()
        .filter_map(|r| frames.get(&r))
        .find(|f| f.line.is_some() && (f.file.is_some() || f.fullname.is_some()))
        .context(
            "no source location on the focused ranks (is a user frame selected? try `frame user`)",
        )?;
    let path = resolve_frame_path(fr).context("source file path unknown")?;
    let line = fr.line.unwrap_or(1);
    let file_name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    if !path.is_file() {
        bail!("source file `{}` is not readable here", path.display());
    }
    let index = SourceIndex::new(provenance_sources(&path));
    let Some(slice) = index.backward_slice(&fr.func, &file_name, line) else {
        bail!(
            "no definition of `{}` found in the source files around {}",
            fr.func,
            path.display()
        );
    };
    let place = format!("{file_name}:{line} ({})", slice.func);
    if slice.calls.is_empty() {
        return Ok(format!(
            "No user-function calls feed {place}: its operands come from arguments and plain expressions."
        ));
    }
    // per-rank values: one inferior call per expression, bounded overall
    let started = std::time::Instant::now();
    let mut values: HashMap<String, String> = HashMap::new();
    for expr in eval_exprs(&slice).into_iter().take(10) {
        let Some(left) = Duration::from_secs(20).checked_sub(started.elapsed()) else {
            break;
        };
        if let Ok(buckets) = tokio::time::timeout(left, sess.evaluate_expr(target, &expr)).await {
            if let Some(v) = compact_eval_values(buckets) {
                values.insert(expr, v);
            }
        }
    }
    let lines = render(&slice, &|e| values.get(e).cloned());
    let mut out = vec![format!(
        "=== Value provenance of {place}: calls whose results feed it, evaluated now on {} ===",
        format_rank_ranges(target)
    )];
    out.extend(lines);
    Ok(out.join("\n"))
}

/// Collapses identical disassembly listings across rank sets deterministically (`disas [N]`).
pub fn format_disassembly_buckets(buckets: Vec<(RankSet, AggregatedPayload)>) -> String {
    let mut merged: HashMap<Vec<String>, RankSet> = HashMap::new();
    let mut errors: HashMap<String, RankSet> = HashMap::new();
    for (rs, payload) in buckets {
        match payload {
            AggregatedPayload::Disassembly { lines } => {
                merged
                    .entry(lines)
                    .and_modify(|acc| acc.union_assign(&rs))
                    .or_insert(rs);
            }
            AggregatedPayload::Error { message } => {
                errors
                    .entry(message)
                    .and_modify(|acc| acc.union_assign(&rs))
                    .or_insert(rs);
            }
            _ => {}
        }
    }
    let mut ordered: Vec<(u32, String)> = Vec::new();
    for (lines, rs) in merged {
        let min_r = rs.iter().next().unwrap_or(u32::MAX);
        let body = if lines.is_empty() {
            "  (no instructions)".to_string()
        } else {
            lines
                .into_iter()
                .map(|l| format!("  {l}"))
                .collect::<Vec<_>>()
                .join("\n")
        };
        ordered.push((min_r, format!("{}:\n{body}", format_rank_ranges(&rs))));
    }
    for (err, rs) in errors {
        let min_r = rs.iter().next().unwrap_or(u32::MAX);
        ordered.push((min_r, format!("{}: <error: {err}>", format_rank_ranges(&rs))));
    }
    ordered.sort_by_key(|(m, _)| *m);
    if ordered.is_empty() {
        return "(no active ranks disassembled)".into();
    }
    ordered
        .into_iter()
        .map(|(_, s)| s)
        .collect::<Vec<_>>()
        .join("\n")
}

/// Collapses register values across ranks, highlighting registers that differ (`regs [filter]`).
pub fn format_registers_buckets(
    buckets: Vec<(RankSet, AggregatedPayload)>,
    filter: Option<&str>,
) -> String {
    let filter_lc = filter.map(|f| f.trim().to_ascii_lowercase());
    let mut reg_order: Vec<String> = Vec::new();
    let mut per_reg: HashMap<String, HashMap<String, RankSet>> = HashMap::new();
    let mut errors: HashMap<String, RankSet> = HashMap::new();

    let mut sorted = buckets;
    sorted.sort_by_key(|(rs, _)| rs.iter().next().unwrap_or(u32::MAX));
    for (rs, payload) in sorted {
        match payload {
            AggregatedPayload::Registers { regs } => {
                for (name, val) in regs {
                    if let Some(ref f) = filter_lc {
                        if !name.to_ascii_lowercase().contains(f) {
                            continue;
                        }
                    }
                    if !per_reg.contains_key(&name) {
                        reg_order.push(name.clone());
                    }
                    per_reg
                        .entry(name)
                        .or_default()
                        .entry(val)
                        .and_modify(|acc| acc.union_assign(&rs))
                        .or_insert_with(|| rs.clone());
                }
            }
            AggregatedPayload::Error { message } => {
                errors
                    .entry(message)
                    .and_modify(|acc| acc.union_assign(&rs))
                    .or_insert(rs);
            }
            _ => {}
        }
    }

    let mut out = Vec::new();
    for name in reg_order {
        let Some(vals) = per_reg.remove(&name) else {
            continue;
        };
        let mut by_rank: Vec<(u32, RankSet, String)> = vals
            .into_iter()
            .map(|(v, rs)| (rs.iter().next().unwrap_or(u32::MAX), rs, v))
            .collect();
        by_rank.sort_by_key(|(m, _, _)| *m);
        if by_rank.len() == 1 {
            let (_, rs, v) = &by_rank[0];
            out.push(format!(
                "  {name:<8} = {v}  {}",
                format_rank_ranges(rs)
            ));
        } else {
            out.push(format!("  {name:<8} (differs):"));
            for (_, rs, v) in by_rank {
                out.push(format!("    {}: {v}", format_rank_ranges(&rs)));
            }
        }
    }
    let mut err_lines: Vec<(u32, String)> = errors
        .into_iter()
        .map(|(e, rs)| {
            (
                rs.iter().next().unwrap_or(u32::MAX),
                format!("{}: <error: {e}>", format_rank_ranges(&rs)),
            )
        })
        .collect();
    err_lines.sort_by_key(|(m, _)| *m);
    for (_, l) in err_lines {
        out.push(l);
    }
    if out.is_empty() {
        return match filter {
            Some(f) if !f.trim().is_empty() => format!("(no registers matched `{f}`)"),
            _ => "(no registers reported)".into(),
        };
    }
    out.join("\n")
}
