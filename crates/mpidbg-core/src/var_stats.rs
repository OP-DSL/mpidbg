//! Cross-rank variable statistics (`WI-010`, DDT-style Sparklines & Cross-Process Comparison).
//!
//! Leaf daemons turn one rank's evaluated value into a `VarStatsWire`; every tree level merges
//! them (parallel Welford / Chan et al.) so the coordinator receives a single constant-size
//! summary regardless of rank count: `count`, `mean`, `M2`, `min`/`max` with ranks, NaN/Inf rank
//! lists, a few low/high extremes for outlier detection, and a fixed rank-range binned series for
//! sparklines. Merging is associative and commutative, so the result does not depend on the
//! overlay tree's shape.

use mpidbg_protocol::{RankId, RankSet, StatsBin, VarStatsWire};

/// Lowest/highest samples kept per summary for `> 3 sigma` outlier detection.
pub const EXTREMES_KEPT: usize = 8;
/// Default sparkline resolution (bins over the rank range).
pub const DEFAULT_STATS_BINS: u32 = 64;
/// `|value - mean| > OUTLIER_SIGMA * stddev` flags an outlier.
pub const OUTLIER_SIGMA: f64 = 3.0;

/// Classification of a GDB-printed value.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ParsedValue {
    Finite(f64),
    Nan,
    Inf,
    NonNumeric,
}

/// Parses GDB value text: `3.5`, `-1e9`, `42`, `65 'A'`, `true`, `.TRUE.`, `nan(0x8000000000000)`,
/// `-nan(0x...)`, `inf`, `-inf`, `Infinity`. Pointers, structs, arrays and strings are non-numeric.
pub fn parse_gdb_numeric(value: &str) -> ParsedValue {
    let v = value.trim();
    let tok = v.split_whitespace().next().unwrap_or("");
    let low = tok.to_ascii_lowercase();
    let unsigned = low.trim_start_matches(['-', '+']);
    if unsigned.starts_with("nan") {
        return ParsedValue::Nan;
    }
    if unsigned == "inf" || unsigned == "infinity" {
        return ParsedValue::Inf;
    }
    match low.as_str() {
        "true" | ".true." => return ParsedValue::Finite(1.0),
        "false" | ".false." => return ParsedValue::Finite(0.0),
        _ => {}
    }
    // `65 'A'` (char) keeps its integer; anything else after the number (e.g. `{...}`) is not.
    let rest = v[tok.len()..].trim();
    if !rest.is_empty() && !rest.starts_with('\'') {
        return ParsedValue::NonNumeric;
    }
    match tok.parse::<f64>() {
        Ok(x) if x.is_nan() => ParsedValue::Nan,
        Ok(x) if x.is_infinite() => ParsedValue::Inf,
        Ok(x) => ParsedValue::Finite(x),
        Err(_) => ParsedValue::NonNumeric,
    }
}

fn bin_of(rank: RankId, world_size: u32, n_bins: u32) -> u32 {
    let world = world_size.max(rank + 1).max(1) as u64;
    let n = n_bins.max(1) as u64;
    ((rank as u64 * n) / world).min(n - 1) as u32
}

fn empty(expr: &str, world_size: u32, n_bins: u32) -> VarStatsWire {
    VarStatsWire {
        expr: expr.to_string(),
        count: 0,
        mean_bits: 0f64.to_bits(),
        m2_bits: 0f64.to_bits(),
        min_bits: f64::INFINITY.to_bits(),
        min_rank: 0,
        max_bits: f64::NEG_INFINITY.to_bits(),
        max_rank: 0,
        nan_ranks: Vec::new(),
        inf_ranks: Vec::new(),
        non_numeric_ranks: Vec::new(),
        non_numeric_sample: None,
        error_ranks: Vec::new(),
        error_sample: None,
        lows: Vec::new(),
        highs: Vec::new(),
        world_size,
        bins: Vec::new(),
        n_bins: n_bins.max(1),
    }
}

/// Leaf summary for one rank's evaluated value text.
pub fn leaf_from_value(
    expr: &str,
    rank: RankId,
    value: &str,
    world_size: u32,
    n_bins: u32,
) -> VarStatsWire {
    let mut w = empty(expr, world_size, n_bins);
    let bin = bin_of(rank, world_size, w.n_bins);
    match parse_gdb_numeric(value) {
        ParsedValue::Finite(x) => {
            w.count = 1;
            w.mean_bits = x.to_bits();
            w.min_bits = x.to_bits();
            w.min_rank = rank;
            w.max_bits = x.to_bits();
            w.max_rank = rank;
            w.lows = vec![(x.to_bits(), rank)];
            w.highs = vec![(x.to_bits(), rank)];
            w.bins = vec![StatsBin {
                bin,
                count: 1,
                min_bits: x.to_bits(),
                max_bits: x.to_bits(),
                non_finite: false,
            }];
        }
        ParsedValue::Nan | ParsedValue::Inf => {
            if parse_gdb_numeric(value) == ParsedValue::Nan {
                w.nan_ranks.push(rank);
            } else {
                w.inf_ranks.push(rank);
            }
            w.bins = vec![StatsBin {
                bin,
                count: 0,
                min_bits: f64::INFINITY.to_bits(),
                max_bits: f64::NEG_INFINITY.to_bits(),
                non_finite: true,
            }];
        }
        ParsedValue::NonNumeric => {
            w.non_numeric_ranks.push(rank);
            w.non_numeric_sample = Some(value.chars().take(80).collect());
        }
    }
    w
}

/// Builds a summary directly from rank-collapsed `(ranks, value)` buckets (TUI Locals pane):
/// each distinct value is parsed once and contributes a Welford group (`n = |ranks|`, `M2 = 0`).
pub fn from_buckets(
    expr: &str,
    buckets: &[(RankSet, String)],
    world_size: u32,
    n_bins: u32,
) -> VarStatsWire {
    let mut acc = empty(expr, world_size, n_bins);
    for (ranks, value) in buckets {
        let parsed = parse_gdb_numeric(value);
        let Some(first) = ranks.iter().next() else {
            continue;
        };
        let mut group = leaf_from_value(expr, first, value, world_size, n_bins);
        if let ParsedValue::Finite(_) = parsed {
            group.count = ranks.len();
            group.lows = ranks
                .iter()
                .take(EXTREMES_KEPT)
                .map(|r| (group.min_bits, r))
                .collect();
            group.highs = group.lows.clone();
        }
        let mut bins: Vec<StatsBin> = Vec::new();
        for r in ranks.iter() {
            let b = bin_of(r, world_size, group.n_bins);
            match bins.iter_mut().find(|x| x.bin == b) {
                Some(x) => x.count += u32::from(matches!(parsed, ParsedValue::Finite(_))),
                None => {
                    let mut nb = group.bins.first().cloned().unwrap_or(StatsBin {
                        bin: b,
                        count: 0,
                        min_bits: f64::INFINITY.to_bits(),
                        max_bits: f64::NEG_INFINITY.to_bits(),
                        non_finite: false,
                    });
                    nb.bin = b;
                    bins.push(nb);
                }
            }
        }
        if !group.bins.is_empty() {
            group.bins = bins;
        }
        let rank_list: Vec<RankId> = ranks.iter().collect();
        match parsed {
            ParsedValue::Nan => group.nan_ranks = rank_list,
            ParsedValue::Inf => group.inf_ranks = rank_list,
            ParsedValue::NonNumeric => group.non_numeric_ranks = rank_list,
            ParsedValue::Finite(_) => {}
        }
        merge(&mut acc, &group);
    }
    acc
}

/// Leaf summary for a rank whose evaluation failed.
pub fn leaf_from_error(
    expr: &str,
    rank: RankId,
    message: &str,
    world_size: u32,
    n_bins: u32,
) -> VarStatsWire {
    let mut w = empty(expr, world_size, n_bins);
    w.error_ranks.push(rank);
    w.error_sample = Some(message.chars().take(160).collect());
    w
}

fn merge_sorted_ranks(a: &mut Vec<RankId>, b: &[RankId]) {
    a.extend_from_slice(b);
    a.sort_unstable();
    a.dedup();
}

fn merge_extremes(a: &mut Vec<(u64, RankId)>, b: &[(u64, RankId)], highest: bool) {
    a.extend_from_slice(b);
    a.sort_by(|x, y| {
        let (fx, fy) = (f64::from_bits(x.0), f64::from_bits(y.0));
        let by_value = if highest {
            fy.total_cmp(&fx)
        } else {
            fx.total_cmp(&fy)
        };
        by_value.then(x.1.cmp(&y.1))
    });
    a.dedup_by_key(|e| e.1);
    a.truncate(EXTREMES_KEPT);
}

/// Merges `b` into `a` (associative & commutative; Chan et al. parallel variance).
pub fn merge(a: &mut VarStatsWire, b: &VarStatsWire) {
    if b.count > 0 {
        if a.count == 0 {
            a.count = b.count;
            a.mean_bits = b.mean_bits;
            a.m2_bits = b.m2_bits;
        } else {
            let (na, nb) = (a.count as f64, b.count as f64);
            let (ma, mb) = (f64::from_bits(a.mean_bits), f64::from_bits(b.mean_bits));
            let n = na + nb;
            let delta = mb - ma;
            let mean = ma + delta * nb / n;
            let m2 =
                f64::from_bits(a.m2_bits) + f64::from_bits(b.m2_bits) + delta * delta * na * nb / n;
            a.count += b.count;
            a.mean_bits = mean.to_bits();
            a.m2_bits = m2.to_bits();
        }
        let (amin, bmin) = (f64::from_bits(a.min_bits), f64::from_bits(b.min_bits));
        if bmin < amin || (bmin == amin && b.min_rank < a.min_rank) {
            a.min_bits = b.min_bits;
            a.min_rank = b.min_rank;
        }
        let (amax, bmax) = (f64::from_bits(a.max_bits), f64::from_bits(b.max_bits));
        if bmax > amax || (bmax == amax && b.max_rank < a.max_rank) {
            a.max_bits = b.max_bits;
            a.max_rank = b.max_rank;
        }
    }
    merge_sorted_ranks(&mut a.nan_ranks, &b.nan_ranks);
    merge_sorted_ranks(&mut a.inf_ranks, &b.inf_ranks);
    merge_sorted_ranks(&mut a.non_numeric_ranks, &b.non_numeric_ranks);
    merge_sorted_ranks(&mut a.error_ranks, &b.error_ranks);
    if a.non_numeric_sample.is_none() {
        a.non_numeric_sample = b.non_numeric_sample.clone();
    }
    if a.error_sample.is_none() {
        a.error_sample = b.error_sample.clone();
    }
    merge_extremes(&mut a.lows, &b.lows, false);
    merge_extremes(&mut a.highs, &b.highs, true);
    a.world_size = a.world_size.max(b.world_size);
    for bb in &b.bins {
        match a.bins.iter_mut().find(|x| x.bin == bb.bin) {
            Some(x) => {
                x.count += bb.count;
                if f64::from_bits(bb.min_bits) < f64::from_bits(x.min_bits) {
                    x.min_bits = bb.min_bits;
                }
                if f64::from_bits(bb.max_bits) > f64::from_bits(x.max_bits) {
                    x.max_bits = bb.max_bits;
                }
                x.non_finite |= bb.non_finite;
            }
            None => a.bins.push(bb.clone()),
        }
    }
    a.bins.sort_by_key(|x| x.bin);
}

/// Human-facing view of a merged summary.
#[derive(Debug, Clone, PartialEq)]
pub struct StatsSummary {
    pub count: u64,
    pub mean: f64,
    /// Population standard deviation.
    pub stddev: f64,
    pub min: Option<(f64, RankId)>,
    pub max: Option<(f64, RankId)>,
    pub nan: RankSet,
    pub inf: RankSet,
    /// Finite values beyond `OUTLIER_SIGMA` standard deviations of the mean.
    pub sigma_outliers: RankSet,
    pub non_numeric: RankSet,
    pub errors: RankSet,
}

impl StatsSummary {
    /// NaN ∪ Inf ∪ sigma outliers: the `$outliers` process set.
    pub fn outliers(&self) -> RankSet {
        let mut s = self.nan.union(&self.inf);
        s.union_assign(&self.sigma_outliers);
        s
    }
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = v.len();
    if n == 0 {
        0.0
    } else if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

fn to_set(v: &[RankId]) -> RankSet {
    let mut s = RankSet::empty();
    for &r in v {
        s.insert(r);
    }
    s
}

pub fn summarize(w: &VarStatsWire) -> StatsSummary {
    let mean = f64::from_bits(w.mean_bits);
    let stddev = if w.count > 0 {
        (f64::from_bits(w.m2_bits) / w.count as f64).max(0.0).sqrt()
    } else {
        0.0
    };
    let mut sigma_outliers = RankSet::empty();
    if w.count >= 3 && stddev > 0.0 {
        for &(bits, rank) in w.lows.iter().chain(w.highs.iter()) {
            let x = f64::from_bits(bits);
            if (x - mean).abs() > OUTLIER_SIGMA * stddev {
                sigma_outliers.insert(rank);
            }
        }
    }
    // Small jobs: the kept extremes cover every rank, so a robust median/MAD rule applies. The 3-sigma
    // rule cannot fire there (the largest possible z-score is (n-1)/sqrt(n), i.e. 1.5 for 4 ranks).
    if w.count >= 3 && (w.count as usize) <= 2 * EXTREMES_KEPT {
        let mut samples: Vec<(f64, RankId)> = Vec::new();
        for &(bits, rank) in w.lows.iter().chain(w.highs.iter()) {
            if !samples.iter().any(|&(_, r)| r == rank) {
                samples.push((f64::from_bits(bits), rank));
            }
        }
        if samples.len() as u64 == w.count {
            let med = median(samples.iter().map(|&(x, _)| x).collect());
            let mad = median(samples.iter().map(|&(x, _)| (x - med).abs()).collect());
            let thresh = if mad > 0.0 {
                3.0 * 1.4826 * mad
            } else {
                1e-9 * med.abs().max(1e-300)
            };
            let far: Vec<RankId> = samples
                .iter()
                .filter(|&&(x, _)| (x - med).abs() > thresh)
                .map(|&(_, r)| r)
                .collect();
            // Only a minority that differs from the bulk counts as outliers.
            if !far.is_empty() && far.len() * 2 < samples.len() {
                for r in far {
                    sigma_outliers.insert(r);
                }
            }
        }
    }
    StatsSummary {
        count: w.count,
        mean,
        stddev,
        min: (w.count > 0).then(|| (f64::from_bits(w.min_bits), w.min_rank)),
        max: (w.count > 0).then(|| (f64::from_bits(w.max_bits), w.max_rank)),
        nan: to_set(&w.nan_ranks),
        inf: to_set(&w.inf_ranks),
        sigma_outliers,
        non_numeric: to_set(&w.non_numeric_ranks),
        errors: to_set(&w.error_ranks),
    }
}

/// Unicode sparkline over the rank-range bins (`▁▂▃▄▅▆▇█`, `!` = NaN/Inf, space = no data),
/// resampled to at most `width` cells. Each cell shows the maximum of its bins.
pub fn sparkline(w: &VarStatsWire, width: usize) -> String {
    const BARS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
    let n_bins = w.n_bins.max(1) as usize;
    let world = w.world_size.max(1) as usize;
    // One cell per rank when ranks <= bins (bins are then sparse in the grid), else per bin.
    let cells = n_bins.min(world).min(width.max(1));
    if w.count == 0 && w.nan_ranks.is_empty() && w.inf_ranks.is_empty() {
        return String::new();
    }
    let (lo, hi) = if w.count > 0 {
        (f64::from_bits(w.min_bits), f64::from_bits(w.max_bits))
    } else {
        (0.0, 1.0)
    };
    let mut out = String::with_capacity(cells * 3);
    for c in 0..cells {
        // Cell `c` covers ranks [r0, r1); map that rank range onto the fixed bin grid.
        let r0 = c * world / cells;
        let r1 = ((c + 1) * world / cells).max(r0 + 1);
        let b0 = bin_of(r0 as RankId, w.world_size, w.n_bins) as usize;
        let b1 = bin_of((r1 - 1) as RankId, w.world_size, w.n_bins) as usize;
        let mut any = false;
        let mut non_finite = false;
        let mut vmax = f64::NEG_INFINITY;
        for b in w
            .bins
            .iter()
            .filter(|b| (b0..=b1).contains(&(b.bin as usize)))
        {
            any = true;
            non_finite |= b.non_finite;
            if b.count > 0 {
                vmax = vmax.max(f64::from_bits(b.max_bits));
            }
        }
        if !any {
            out.push(' ');
        } else if non_finite {
            out.push('!');
        } else if (hi - lo).abs() <= f64::EPSILON * hi.abs().max(1.0) {
            out.push(BARS[3]);
        } else {
            let idx = (((vmax - lo) / (hi - lo)) * 7.0).round().clamp(0.0, 7.0) as usize;
            out.push(BARS[idx]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format_rank_ranges;

    fn reduce(values: &[(RankId, &str)], world: u32) -> VarStatsWire {
        let mut acc: Option<VarStatsWire> = None;
        for &(r, v) in values {
            let leaf = leaf_from_value("x", r, v, world, 16);
            match &mut acc {
                Some(a) => merge(a, &leaf),
                None => acc = Some(leaf),
            }
        }
        acc.unwrap()
    }

    #[test]
    fn parses_gdb_value_forms() {
        assert_eq!(parse_gdb_numeric("3.5"), ParsedValue::Finite(3.5));
        assert_eq!(parse_gdb_numeric("-1e9"), ParsedValue::Finite(-1e9));
        assert_eq!(parse_gdb_numeric("65 'A'"), ParsedValue::Finite(65.0));
        assert_eq!(parse_gdb_numeric(".TRUE."), ParsedValue::Finite(1.0));
        assert_eq!(parse_gdb_numeric("nan(0x8000000000000)"), ParsedValue::Nan);
        assert_eq!(parse_gdb_numeric("-nan(0x8000000000000)"), ParsedValue::Nan);
        assert_eq!(parse_gdb_numeric("NaN"), ParsedValue::Nan);
        assert_eq!(parse_gdb_numeric("-inf"), ParsedValue::Inf);
        assert_eq!(parse_gdb_numeric("Infinity"), ParsedValue::Inf);
        assert_eq!(parse_gdb_numeric("{a = 1, b = 2}"), ParsedValue::NonNumeric);
        assert_eq!(
            parse_gdb_numeric("0x7ffd1234 \"hello\""),
            ParsedValue::NonNumeric
        );
        assert_eq!(
            parse_gdb_numeric("(double *) 0x601040 <buf>"),
            ParsedValue::NonNumeric
        );
    }

    #[test]
    fn welford_merge_matches_direct_statistics_and_is_order_independent() {
        let vals: Vec<(RankId, String)> = (0..16u32)
            .map(|r| (r, format!("{}", 1.0e-3 + 1.0e-5 * r as f64)))
            .collect();
        let refs: Vec<(RankId, &str)> = vals.iter().map(|(r, v)| (*r, v.as_str())).collect();
        let seq = reduce(&refs, 16);

        // Tree-shaped merge: two subtrees reduced independently, then combined in reverse order.
        let left = reduce(&refs[..5], 16);
        let mut right = reduce(&refs[5..], 16);
        merge(&mut right, &left);

        let (s1, s2) = (summarize(&seq), summarize(&right));
        let xs: Vec<f64> = (0..16).map(|r| 1.0e-3 + 1.0e-5 * r as f64).collect();
        let mean = xs.iter().sum::<f64>() / 16.0;
        let sd = (xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / 16.0).sqrt();
        for s in [&s1, &s2] {
            assert_eq!(s.count, 16);
            assert!((s.mean - mean).abs() < 1e-15, "{} vs {mean}", s.mean);
            assert!((s.stddev - sd).abs() < 1e-15);
            assert_eq!(s.min, Some((1.0e-3, 0)));
            assert_eq!(s.max.unwrap().1, 15);
            assert!(s.outliers().is_empty());
        }
        assert_eq!(seq.bins, right.bins);
        assert_eq!(seq.lows, right.lows);
        assert_eq!(seq.highs, right.highs);
    }

    #[test]
    fn flags_nan_rank_and_sigma_spike_as_outliers() {
        let mut vals: Vec<(RankId, String)> = (0..16u32)
            .map(|r| (r, format!("{}", 1.0 + r as f64 * 1e-3)))
            .collect();
        vals[11].1 = "nan(0x8000000000000)".into();
        let refs: Vec<(RankId, &str)> = vals.iter().map(|(r, v)| (*r, v.as_str())).collect();
        let s = summarize(&reduce(&refs, 16));
        assert_eq!(s.count, 15);
        assert_eq!(format_rank_ranges(&s.nan), "[11]");
        assert_eq!(format_rank_ranges(&s.outliers()), "[11]");

        vals[11].1 = "1000000000".into();
        let refs: Vec<(RankId, &str)> = vals.iter().map(|(r, v)| (*r, v.as_str())).collect();
        let w = reduce(&refs, 16);
        let s = summarize(&w);
        assert!(s.nan.is_empty());
        assert_eq!(s.max, Some((1e9, 11)));
        assert_eq!(format_rank_ranges(&s.sigma_outliers), "[11]");
        let spark = sparkline(&w, 16);
        assert_eq!(spark.chars().count(), 16);
        assert_eq!(spark.chars().nth(11), Some('█'));
        assert!(spark.chars().take(11).all(|c| c == '▁'));
    }

    #[test]
    fn small_job_minority_value_is_an_outlier() {
        let vals = ["256", "192", "256", "256"];
        let refs: Vec<(RankId, &str)> = vals
            .iter()
            .enumerate()
            .map(|(r, v)| (r as RankId, *v))
            .collect();
        let s = summarize(&reduce(&refs, 4));
        assert_eq!(format_rank_ranges(&s.outliers()), "[1]");
        // A 2-2 split has no minority; identical values have no outliers.
        let split: Vec<(RankId, &str)> = vec![(0, "1"), (1, "1"), (2, "2"), (3, "2")];
        assert!(summarize(&reduce(&split, 4)).outliers().is_empty());
        let same: Vec<(RankId, &str)> = (0..4).map(|r| (r as RankId, "7")).collect();
        assert!(summarize(&reduce(&same, 4)).outliers().is_empty());
    }

    #[test]
    fn sparkline_marks_non_finite_bins_and_downsamples() {
        let vals: Vec<(RankId, String)> = (0..4096u32)
            .map(|r| {
                (
                    r,
                    if r == 3000 {
                        "inf".to_string()
                    } else {
                        format!("{}", r % 7)
                    },
                )
            })
            .collect();
        let mut acc = leaf_from_value("x", vals[0].0, &vals[0].1, 4096, 64);
        for (r, v) in &vals[1..] {
            merge(&mut acc, &leaf_from_value("x", *r, v, 4096, 64));
        }
        assert_eq!(acc.bins.len(), 64);
        let s = sparkline(&acc, 32);
        assert_eq!(s.chars().count(), 32);
        assert_eq!(s.chars().filter(|&c| c == '!').count(), 1);
        assert_eq!(s.chars().nth(3000 * 32 / 4096), Some('!'));
        assert_eq!(format_rank_ranges(&summarize(&acc).inf), "[3000]");
    }

    #[test]
    fn bucket_builder_matches_per_rank_reduction() {
        let mut maj = RankSet::from_range(0, 15);
        maj.remove(11);
        let buckets = vec![
            (maj.clone(), "2.5".to_string()),
            (RankSet::singleton(11), "nan(0x8000000000000)".to_string()),
        ];
        let w = from_buckets("resid", &buckets, 16, 16);
        let per_rank: Vec<(RankId, String)> = (0..16u32)
            .map(|r| {
                (
                    r,
                    if r == 11 {
                        "nan(0x8000000000000)".into()
                    } else {
                        "2.5".into()
                    },
                )
            })
            .collect();
        let refs: Vec<(RankId, &str)> = per_rank.iter().map(|(r, v)| (*r, v.as_str())).collect();
        let direct = reduce(&refs, 16);
        assert_eq!(summarize(&w), summarize(&direct));
        assert_eq!(sparkline(&w, 16), sparkline(&direct, 16));
        assert_eq!(sparkline(&w, 16).chars().nth(11), Some('!'));
    }

    #[test]
    fn sparkline_with_fewer_ranks_than_bins_shows_every_rank() {
        // 16 ranks on the default 64-bin grid: rank r lands in bin 4r (sparse grid).
        let vals: Vec<(RankId, String)> = (0..16u32)
            .map(|r| (r, if r == 7 { "nan".into() } else { format!("{r}") }))
            .collect();
        let mut acc = leaf_from_value("x", 0, &vals[0].1, 16, DEFAULT_STATS_BINS);
        for (r, v) in &vals[1..] {
            merge(
                &mut acc,
                &leaf_from_value("x", *r, v, 16, DEFAULT_STATS_BINS),
            );
        }
        let s = sparkline(&acc, 32);
        assert_eq!(s.chars().count(), 16, "{s}");
        assert!(!s.contains(' '), "{s}");
        assert_eq!(s.chars().nth(7), Some('!'), "{s}");
        assert_eq!(s.chars().nth(15), Some('█'), "{s}");
        assert_eq!(s.chars().next(), Some('▁'), "{s}");
    }

    #[test]
    fn tracks_non_numeric_and_error_ranks() {
        let mut a = leaf_from_value("p", 0, "{x = 1}", 4, 4);
        merge(
            &mut a,
            &leaf_from_error("p", 1, "No symbol \"p\" in current context.", 4, 4),
        );
        merge(&mut a, &leaf_from_value("p", 2, "2", 4, 4));
        let s = summarize(&a);
        assert_eq!(s.count, 1);
        assert_eq!(format_rank_ranges(&s.non_numeric), "[0]");
        assert_eq!(format_rank_ranges(&s.errors), "[1]");
        assert!(a.error_sample.unwrap().contains("No symbol"));
    }
}
