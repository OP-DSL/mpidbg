//! Heap-usage analysis and sanitizer grouping for the CLI/TUI (`WI-018`).

use mpidbg_core::format_rank_ranges;
use mpidbg_protocol::{
    AggregatedPayload, HeapSampleWire, PointerInfoWire, RankSet, SanitizerReportWire,
};

/// A rank whose live heap exceeds both `LEAK_FACTOR x median` and `median + LEAK_MIN_BYTES` is
/// flagged. Median-based on purpose: with 8 ranks a single outlier can never pass a 3-sigma test.
pub const LEAK_FACTOR: f64 = 2.0;
pub const LEAK_MIN_BYTES: u64 = 1 << 20;

#[derive(Debug, Clone)]
pub struct HeapReport {
    pub samples: Vec<(u32, HeapSampleWire)>,
    pub median_live: u64,
    pub max_live: (u64, u32),
    pub total_live: u64,
    pub anomalies: RankSet,
    pub spark: String,
}

pub fn fmt_bytes(b: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut v = b as f64;
    let mut u = 0;
    while v >= 1024.0 && u + 1 < UNITS.len() {
        v /= 1024.0;
        u += 1;
    }
    if u == 0 {
        format!("{b} B")
    } else {
        format!("{v:.1} {}", UNITS[u])
    }
}

/// Strips leading custom-allocator frames from each site's `call_chain`, promotes the first
/// caller frame to `site.location`, and merges sites that now attribute to the same caller (`WI-083`).
pub fn normalize_custom_allocators(
    samples: &mut [(u32, HeapSampleWire)],
    custom_allocs: &[String],
) {
    if custom_allocs.is_empty() {
        return;
    }
    use std::collections::BTreeMap;
    for (_, sample) in samples.iter_mut() {
        if sample.top_sites.is_empty() {
            continue;
        }
        let mut merged: BTreeMap<(String, Vec<String>), mpidbg_protocol::HeapSiteWire> =
            BTreeMap::new();
        for mut st in std::mem::take(&mut sample.top_sites) {
            if !st.call_chain.is_empty() {
                let mut skip = 0usize;
                while skip + 1 < st.call_chain.len() {
                    let (fname, _, _) = parse_frame_parts(&st.call_chain[skip]);
                    if custom_allocs.iter().any(|p| func_matches(p, fname)) {
                        skip += 1;
                    } else {
                        break;
                    }
                }
                if skip > 0 {
                    st.call_chain.drain(0..skip);
                    st.location = st.call_chain[0].clone();
                }
            }
            let key = (st.location.clone(), st.call_chain.clone());
            merged
                .entry(key)
                .and_modify(|acc| {
                    acc.live_bytes = acc.live_bytes.saturating_add(st.live_bytes);
                    acc.cum_bytes = acc.cum_bytes.saturating_add(st.cum_bytes);
                    acc.allocs = acc.allocs.saturating_add(st.allocs);
                    acc.frees = acc.frees.saturating_add(st.frees);
                })
                .or_insert(st);
        }
        let mut out: Vec<mpidbg_protocol::HeapSiteWire> = merged.into_values().collect();
        out.sort_by(|a, b| {
            b.live_bytes
                .cmp(&a.live_bytes)
                .then_with(|| b.cum_bytes.cmp(&a.cum_bytes))
        });
        sample.top_sites = out;
    }
}

pub fn analyze_heap(samples: Vec<(u32, HeapSampleWire)>, world_size: u32) -> Option<HeapReport> {
    analyze_heap_with_custom_allocs(samples, world_size, &[])
}

pub fn analyze_heap_with_custom_allocs(
    mut samples: Vec<(u32, HeapSampleWire)>,
    world_size: u32,
    custom_allocs: &[String],
) -> Option<HeapReport> {
    if samples.is_empty() {
        return None;
    }
    normalize_custom_allocators(&mut samples, custom_allocs);
    samples.sort_by_key(|(r, _)| *r);
    let mut lives: Vec<u64> = samples.iter().map(|(_, s)| s.live_bytes).collect();
    lives.sort_unstable();
    let median_live = lives[lives.len() / 2];
    let (mut max_v, mut max_r) = (0u64, samples[0].0);
    let mut anomalies = RankSet::empty();
    for (r, s) in &samples {
        if s.live_bytes > max_v {
            max_v = s.live_bytes;
            max_r = *r;
        }
        if s.live_bytes as f64 > LEAK_FACTOR * median_live as f64
            && s.live_bytes.saturating_sub(median_live) > LEAK_MIN_BYTES
        {
            anomalies.insert(*r);
        }
    }
    let buckets: Vec<(RankSet, String)> = samples
        .iter()
        .map(|(r, s)| (RankSet::singleton(*r), s.live_bytes.to_string()))
        .collect();
    let w = mpidbg_core::stats_from_buckets(
        "heap.live",
        &buckets,
        world_size.max(1),
        mpidbg_core::DEFAULT_STATS_BINS,
    );
    Some(HeapReport {
        total_live: samples
            .iter()
            .fold(0u64, |acc, (_, s)| acc.saturating_add(s.live_bytes)),
        spark: mpidbg_core::sparkline(&w, 48),
        samples,
        median_live,
        max_live: (max_v, max_r),
        anomalies,
    })
}

/// Multi-line `heap` command report (current usage, cumulative bytes, anomalies, and top site hint).
pub fn format_heap_report(h: &HeapReport) -> String {
    let total_cum_alloc: u64 = h
        .samples
        .iter()
        .fold(0u64, |acc, (_, s)| acc.saturating_add(s.cum_alloc_bytes));
    let total_cum_free: u64 = h
        .samples
        .iter()
        .fold(0u64, |acc, (_, s)| acc.saturating_add(s.cum_free_bytes));
    let total_rss: u64 = h
        .samples
        .iter()
        .fold(0u64, |acc, (_, s)| acc.saturating_add(s.rss_bytes));
    let mut lines = vec![format!(
        "heap live: {}  ({} rank(s))",
        h.spark,
        h.samples.len()
    )];
    let mut summary = format!(
        "  median {} · max {} (r{}) · total {}",
        fmt_bytes(h.median_live),
        fmt_bytes(h.max_live.0),
        h.max_live.1,
        fmt_bytes(h.total_live)
    );
    if total_cum_alloc > 0 {
        summary.push_str(&format!(
            " · cum alloc {} / free {}",
            fmt_bytes(total_cum_alloc),
            fmt_bytes(total_cum_free)
        ));
    }
    if total_rss > 0 {
        summary.push_str(&format!(" · total RSS {}", fmt_bytes(total_rss)));
    }
    lines.push(summary);
    if h.samples.iter().any(|(_, s)| s.attached_after_start) {
        lines.push(
            "  Note: heap tracker attached to running process; allocations made before attach are not tracked.".into(),
        );
    }
    let trunc_ranks = h
        .samples
        .iter()
        .filter(|(_, s)| s.total_sites as usize > s.top_sites.len())
        .count();
    if trunc_ranks > 0 {
        let max_total = h
            .samples
            .iter()
            .map(|(_, s)| s.total_sites)
            .max()
            .unwrap_or(0);
        lines.push(format!(
            "  Note: per-rank site list truncated to top 24 on {trunc_ranks} rank(s) (up to {max_total} unique sites recorded; lower-volume sites omitted)."
        ));
    }
    if h.anomalies.is_empty() {
        lines.push("  no single-rank heap anomaly".into());
    } else {
        for r in h.anomalies.iter() {
            if let Some((_, s)) = h.samples.iter().find(|(x, _)| *x == r) {
                let ratio = if h.median_live > 0 {
                    format!("{:.0}x median", s.live_bytes as f64 / h.median_live as f64)
                } else {
                    "median is 0".into()
                };
                let site_hint = s
                    .top_sites
                    .first()
                    .map(|st| format!("; top site: {} ({})", st.location, fmt_bytes(st.live_bytes)))
                    .unwrap_or_default();
                lines.push(format!(
                    "  LEAK? rank {r}: live {} vs median {} ({ratio}); {} allocs / {} frees{site_hint}",
                    fmt_bytes(s.live_bytes),
                    fmt_bytes(h.median_live),
                    s.allocs,
                    s.frees
                ));
            }
        }
        lines.push(format!(
            "  anomalous ranks: {}",
            format_rank_ranges(&h.anomalies)
        ));
    }
    if h.samples.len() <= 16 {
        for (r, s) in &h.samples {
            let rss_col = if s.rss_bytes > 0 {
                format!("  rss {:>10}", fmt_bytes(s.rss_bytes))
            } else {
                String::new()
            };
            let cum_col = if s.cum_alloc_bytes > 0 {
                format!("  cum {:>10}", fmt_bytes(s.cum_alloc_bytes))
            } else {
                String::new()
            };
            lines.push(format!(
                "  [{r}]: live {:>10}  peak {:>10}{cum_col}{rss_col}  allocs {:>8}  frees {:>8}{}",
                fmt_bytes(s.live_bytes),
                fmt_bytes(s.peak_bytes),
                s.allocs,
                s.frees,
                if s.finished { "  (exited)" } else { "" }
            ));
        }
    }
    if let Some(gpu_txt) = format_gpu_memory_report(h) {
        lines.push(String::new());
        lines.push(gpu_txt);
    }
    lines.join("\n")
}

/// Formats per-device GPU memory usage and top host allocation sites (`cudaMalloc*`/`hipMalloc*`,
/// `WI-082`). Returns `None` if no rank recorded GPU allocations.
pub fn format_gpu_memory_report(h: &HeapReport) -> Option<String> {
    use std::collections::BTreeMap;

    let gpu_ranks: Vec<(u32, &mpidbg_protocol::GpuMemorySampleWire)> = h
        .samples
        .iter()
        .filter_map(|(r, s)| s.gpu_memory.as_ref().map(|g| (*r, g)))
        .collect();
    if gpu_ranks.is_empty() {
        return None;
    }

    let backend = gpu_ranks
        .iter()
        .map(|(_, g)| g.backend.as_str())
        .next()
        .unwrap_or("GPU");
    let total_live: u64 = gpu_ranks
        .iter()
        .fold(0u64, |a, (_, g)| a.saturating_add(g.total_live_bytes));
    let total_peak: u64 = gpu_ranks
        .iter()
        .fold(0u64, |a, (_, g)| a.saturating_add(g.total_peak_bytes));

    let mut lines = vec![format!(
        "=== GPU Memory ({backend}, {} rank(s)) ===",
        gpu_ranks.len()
    )];
    lines.push(format!(
        "  total live {} · sum of peaks {}",
        fmt_bytes(total_live),
        fmt_bytes(total_peak)
    ));

    // Per-device breakdown
    struct DevAgg {
        ranks: RankSet,
        total_live: u64,
        max_live: u64,
        max_rank: u32,
        max_peak: u64,
        total_managed: u64,
        total_pinned: u64,
        allocs: u64,
        frees: u64,
    }
    let mut by_dev: BTreeMap<u32, DevAgg> = BTreeMap::new();
    for (r, g) in &gpu_ranks {
        for d in &g.devices {
            let e = by_dev.entry(d.device_id).or_insert_with(|| DevAgg {
                ranks: RankSet::empty(),
                total_live: 0,
                max_live: 0,
                max_rank: *r,
                max_peak: 0,
                total_managed: 0,
                total_pinned: 0,
                allocs: 0,
                frees: 0,
            });
            e.ranks.insert(*r);
            e.total_live = e.total_live.saturating_add(d.live_bytes);
            if d.live_bytes > e.max_live {
                e.max_live = d.live_bytes;
                e.max_rank = *r;
            }
            if d.peak_bytes > e.max_peak {
                e.max_peak = d.peak_bytes;
            }
            e.total_managed = e.total_managed.saturating_add(d.managed_live_bytes);
            e.total_pinned = e.total_pinned.saturating_add(d.pinned_live_bytes);
            e.allocs = e.allocs.saturating_add(d.allocs);
            e.frees = e.frees.saturating_add(d.frees);
        }
    }
    for (dev_id, agg) in by_dev {
        let mut extras = String::new();
        if agg.total_managed > 0 {
            extras.push_str(&format!(", managed {}", fmt_bytes(agg.total_managed)));
        }
        if agg.total_pinned > 0 {
            extras.push_str(&format!(", pinned {}", fmt_bytes(agg.total_pinned)));
        }
        lines.push(format!(
            "  device {dev_id} (ranks {}): live {} (max {} r{}, peak {}, {} allocs / {} frees{extras})",
            format_rank_ranges(&agg.ranks),
            fmt_bytes(agg.total_live),
            fmt_bytes(agg.max_live),
            agg.max_rank,
            fmt_bytes(agg.max_peak),
            agg.allocs,
            agg.frees
        ));
    }

    // Per-site breakdown with rank-asymmetric GPU leak detection
    #[derive(PartialEq, Eq, PartialOrd, Ord)]
    struct GpuSiteKey {
        device_id: u32,
        alloc_kind: String,
        location: String,
    }
    struct GpuSiteAgg {
        total_live: u64,
        total_cum: u64,
        max_live: u64,
        max_rank: u32,
        allocs: u64,
        frees: u64,
        ranks: RankSet,
        per_rank_live: Vec<(u32, u64)>,
        chain: Vec<String>,
    }
    let mut by_site: BTreeMap<GpuSiteKey, GpuSiteAgg> = BTreeMap::new();
    for (r, g) in &gpu_ranks {
        for st in &g.top_sites {
            let key = GpuSiteKey {
                device_id: st.device_id,
                alloc_kind: st.alloc_kind.clone(),
                location: st.location.clone(),
            };
            let e = by_site.entry(key).or_insert_with(|| GpuSiteAgg {
                total_live: 0,
                total_cum: 0,
                max_live: 0,
                max_rank: *r,
                allocs: 0,
                frees: 0,
                ranks: RankSet::empty(),
                per_rank_live: Vec::new(),
                chain: st.call_chain.clone(),
            });
            e.total_live = e.total_live.saturating_add(st.live_bytes);
            e.total_cum = e.total_cum.saturating_add(st.cum_bytes);
            e.allocs = e.allocs.saturating_add(st.allocs);
            e.frees = e.frees.saturating_add(st.frees);
            e.ranks.insert(*r);
            e.per_rank_live.push((*r, st.live_bytes));
            if st.live_bytes > e.max_live {
                e.max_live = st.live_bytes;
                e.max_rank = *r;
                if !st.call_chain.is_empty() {
                    e.chain = st.call_chain.clone();
                }
            }
        }
    }
    let n_ranks = h.samples.len().max(1);
    let mut rows: Vec<(GpuSiteKey, GpuSiteAgg, RankSet, u64)> = by_site
        .into_iter()
        .map(|(k, agg)| {
            let mut vals = vec![0u64; n_ranks];
            for (idx, (_, lv)) in agg.per_rank_live.iter().enumerate() {
                if idx < vals.len() {
                    vals[idx] = *lv;
                }
            }
            vals.sort_unstable();
            let med = vals[(vals.len().saturating_sub(1)) / 2];
            let mut asym = RankSet::empty();
            for &(rk, lv) in &agg.per_rank_live {
                if (lv as f64) > LEAK_FACTOR * (med as f64)
                    && lv.saturating_sub(med) >= LEAK_MIN_BYTES
                {
                    asym.insert(rk);
                }
            }
            (k, agg, asym, med)
        })
        .collect();
    rows.sort_by(|a, b| {
        (!a.2.is_empty())
            .cmp(&(!b.2.is_empty()))
            .reverse()
            .then_with(|| b.1.max_live.cmp(&a.1.max_live))
            .then_with(|| b.1.total_cum.cmp(&a.1.total_cum))
    });
    if !rows.is_empty() {
        lines.push(format!(
            "  Top GPU allocation sites (showing {}/{}):",
            rows.len().min(10),
            rows.len()
        ));
        for (i, (k, agg, asym, med)) in rows.iter().take(10).enumerate() {
            let asym_tag = if !asym.is_empty() {
                format!(
                    "  [RANK-ASYMMETRIC GPU LEAK? {} vs median {}]",
                    format_rank_ranges(asym),
                    fmt_bytes(*med)
                )
            } else {
                String::new()
            };
            lines.push(format!(
                "    #{:<2} [dev {} {}] {} — max {} (r{}), total live {}, cum {}, ranks {}, {} allocs / {} frees{asym_tag}",
                i + 1,
                k.device_id,
                k.alloc_kind,
                k.location,
                fmt_bytes(agg.max_live),
                agg.max_rank,
                fmt_bytes(agg.total_live),
                fmt_bytes(agg.total_cum),
                format_rank_ranges(&agg.ranks),
                agg.allocs,
                agg.frees
            ));
            if agg.chain.len() > 1 {
                lines.push(format!("        chain: {}", agg.chain.join(" <- ")));
            }
        }
    }
    let trunc_ranks = gpu_ranks
        .iter()
        .filter(|(_, g)| g.total_sites as usize > g.top_sites.len())
        .count();
    if trunc_ranks > 0 {
        let max_total = gpu_ranks
            .iter()
            .map(|(_, g)| g.total_sites)
            .max()
            .unwrap_or(0);
        lines.push(format!(
            "  Note: GPU site list truncated to top 24 per rank on {trunc_ranks} rank(s) (up to {max_total} unique sites recorded)."
        ));
    }
    Some(lines.join("\n"))
}

/// Cross-rank heap allocation-site report (`heap sites`, `WI-077`): highlights sites that grow
/// disproportionately on a subset of ranks, followed by top live allocation sites.
pub fn format_heap_sites_report(h: &HeapReport) -> String {
    use std::collections::BTreeMap;

    let any_sites = h.samples.iter().any(|(_, s)| !s.top_sites.is_empty());
    if !any_sites {
        return "No allocation-site backtraces recorded (launch with `run --heap` and keep MPIDBG_HEAP_SITES=1).".into();
    }

    struct RankSiteEntry {
        rank: u32,
        live_bytes: u64,
        cum_bytes: u64,
        allocs: u64,
        frees: u64,
        call_chain: Vec<String>,
    }

    let mut by_loc: BTreeMap<String, Vec<RankSiteEntry>> = BTreeMap::new();
    for (r, s) in &h.samples {
        for site in &s.top_sites {
            by_loc
                .entry(site.location.clone())
                .or_default()
                .push(RankSiteEntry {
                    rank: *r,
                    live_bytes: site.live_bytes,
                    cum_bytes: site.cum_bytes,
                    allocs: site.allocs,
                    frees: site.frees,
                    call_chain: site.call_chain.clone(),
                });
        }
    }

    let n_ranks = h.samples.len().max(1);
    struct SiteSummary {
        location: String,
        call_chain: Vec<String>,
        total_live: u64,
        total_cum: u64,
        max_live: u64,
        max_rank: u32,
        median_live: u64,
        asymmetric_ranks: RankSet,
        total_allocs: u64,
        total_frees: u64,
    }

    let mut summaries: Vec<SiteSummary> = by_loc
        .into_iter()
        .map(|(loc, entries)| {
            let mut per_rank_live = vec![0u64; n_ranks];
            let mut total_live = 0u64;
            let mut total_cum = 0u64;
            let mut max_live = 0u64;
            let mut max_rank = entries[0].rank;
            let mut total_allocs = 0u64;
            let mut total_frees = 0u64;
            let mut best_chain = Vec::new();
            for (idx, e) in entries.iter().enumerate() {
                if idx < per_rank_live.len() {
                    per_rank_live[idx] = e.live_bytes;
                }
                total_live = total_live.saturating_add(e.live_bytes);
                total_cum = total_cum.saturating_add(e.cum_bytes);
                total_allocs = total_allocs.saturating_add(e.allocs);
                total_frees = total_frees.saturating_add(e.frees);
                if e.live_bytes > max_live
                    || (e.live_bytes == max_live && e.call_chain.len() > best_chain.len())
                {
                    max_live = e.live_bytes;
                    max_rank = e.rank;
                    best_chain = e.call_chain.clone();
                }
            }
            per_rank_live.sort_unstable();
            let median_live = per_rank_live[per_rank_live.len() / 2];
            let mut asym = RankSet::empty();
            for e in &entries {
                if (e.live_bytes as f64) > LEAK_FACTOR * (median_live as f64)
                    && e.live_bytes.saturating_sub(median_live) >= LEAK_MIN_BYTES
                {
                    asym.insert(e.rank);
                }
            }
            SiteSummary {
                location: loc,
                call_chain: best_chain,
                total_live,
                total_cum,
                max_live,
                max_rank,
                median_live,
                asymmetric_ranks: asym,
                total_allocs,
                total_frees,
            }
        })
        .collect();

    summaries.sort_by(|a, b| {
        (!a.asymmetric_ranks.is_empty())
            .cmp(&(!b.asymmetric_ranks.is_empty()))
            .reverse()
            .then_with(|| b.max_live.cmp(&a.max_live))
            .then_with(|| b.total_cum.cmp(&a.total_cum))
    });

    let mut lines = vec![format!(
        "=== Heap Allocation Sites ({} rank(s), {} unique site(s)) ===",
        h.samples.len(),
        summaries.len()
    )];
    if h.samples.iter().any(|(_, s)| s.attached_after_start) {
        lines.push(
            "  Note: heap tracker attached to running process; allocations made before attach are not tracked.".into(),
        );
    }
    let trunc_ranks = h
        .samples
        .iter()
        .filter(|(_, s)| s.total_sites as usize > s.top_sites.len())
        .count();
    if trunc_ranks > 0 {
        let max_total = h
            .samples
            .iter()
            .map(|(_, s)| s.total_sites)
            .max()
            .unwrap_or(0);
        lines.push(format!(
            "  Note: per-rank site list truncated to top 24 on {trunc_ranks} rank(s) (up to {max_total} unique sites recorded; lower-volume sites omitted)."
        ));
    }
    for (i, s) in summaries.iter().take(10).enumerate() {
        let asym_tag = if !s.asymmetric_ranks.is_empty() {
            format!(
                "  [RANK-ASYMMETRIC LEAK? {} vs median {}]",
                format_rank_ranges(&s.asymmetric_ranks),
                fmt_bytes(s.median_live)
            )
        } else {
            String::new()
        };
        lines.push(format!(
            "  #{:<2} {} — max {} (r{}), total live {}, cum {}, {} allocs / {} frees{asym_tag}",
            i + 1,
            s.location,
            fmt_bytes(s.max_live),
            s.max_rank,
            fmt_bytes(s.total_live),
            fmt_bytes(s.total_cum),
            s.total_allocs,
            s.total_frees
        ));
        if s.call_chain.len() > 1 {
            lines.push(format!("      chain: {}", s.call_chain.join(" <- ")));
        }
    }
    lines.join("\n")
}

/// Scope where a heap suppression rule matches (`WI-084`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeapSuppressScope {
    /// Match any stack frame (detect, alloc, free, or leak call chain).
    Any,
    /// Match only allocation-site frames (or leak call chain).
    Alloc,
    /// Match only free-site frames.
    Free,
    /// Match only detection-site frames.
    Detect,
}

/// One parsed suppression rule for `--heap-check` errors or exit leak sites (`WI-084`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HeapSuppressionRule {
    pub raw: String,
    /// Optional error kind filter (uppercase, e.g. `BUFFER_OVERFLOW`, `DOUBLE_FREE`, `LEAK`).
    pub kind: Option<String>,
    pub scope: HeapSuppressScope,
    /// Optional function pattern (exact/unqualified match, or `*` glob).
    pub func: Option<String>,
    /// Optional source file pattern (basename or suffix, or `*` glob).
    pub file: Option<String>,
    /// Optional exact line number paired with `file`.
    pub line: Option<u32>,
}

/// Collection of heap error & leak suppression rules (`WI-084`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HeapSuppressionList {
    pub rules: Vec<HeapSuppressionRule>,
}

fn glob_match(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let (mut star_p, mut star_t) = (None, 0usize);
    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star_p = Some(pi);
            pi += 1;
            star_t = ti;
        } else if let Some(sp) = star_p {
            pi = sp + 1;
            star_t += 1;
            ti = star_t;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

fn parse_frame_parts(frame: &str) -> (&str, Option<&str>, Option<u32>) {
    let trimmed = frame.trim();
    if let Some(open) = trimmed.rfind(" (") {
        if let Some(inner) = trimmed[open + 2..].strip_suffix(')') {
            let func = trimmed[..open].trim();
            if let Some(colon) = inner.rfind(':') {
                if let Ok(line) = inner[colon + 1..].parse::<u32>() {
                    return (func, Some(&inner[..colon]), Some(line));
                }
            }
            return (func, Some(inner), None);
        }
    }
    (trimmed, None, None)
}

fn func_matches(pattern: &str, func: &str) -> bool {
    if pattern.is_empty() || func.is_empty() {
        return false;
    }
    if pattern.contains('*') || pattern.contains('?') {
        return glob_match(pattern, func);
    }
    if func == pattern {
        return true;
    }
    // Match C++ signature `ns::foo(int)` against `ns::foo` or `foo`.
    let base = func.split('(').next().unwrap_or(func).trim();
    if base == pattern {
        return true;
    }
    base.rsplit("::").next().is_some_and(|unq| unq == pattern)
}

fn file_matches(pattern: &str, file: &str) -> bool {
    if pattern.is_empty() || file.is_empty() {
        return false;
    }
    if pattern.contains('*') || pattern.contains('?') {
        if glob_match(pattern, file) {
            return true;
        }
        let base = file.rsplit('/').next().unwrap_or(file);
        return glob_match(pattern, base);
    }
    if file == pattern {
        return true;
    }
    if file.ends_with(&format!("/{pattern}")) {
        return true;
    }
    file.rsplit('/').next().is_some_and(|base| base == pattern)
}

fn looks_like_source_file(s: &str) -> bool {
    const EXTS: &[&str] = &[
        ".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx", ".f", ".f90", ".f95", ".f03",
        ".f08", ".cu", ".cuh", ".rs", ".s", ".S",
    ];
    let lower = s.to_ascii_lowercase();
    EXTS.iter().any(|e| lower.ends_with(e))
}

fn split_file_line(spec: &str) -> (String, Option<u32>) {
    if let Some(colon) = spec.rfind(':') {
        if let Ok(line) = spec[colon + 1..].parse::<u32>() {
            return (spec[..colon].to_string(), Some(line));
        }
    }
    (spec.to_string(), None)
}

impl HeapSuppressionRule {
    /// Parses one suppression rule string (`WI-084`):
    /// - `func:<pat>` / `file:<path[:line]>` / `alloc:<pat>` / `free:<pat>` / `detect:<pat>`
    /// - Optional `kind:<KIND>,...` or `<KIND>:<clause>` prefix (e.g. `DOUBLE_FREE:func:legacy_free`
    ///   or `LEAK:alloc:opal_*`).
    /// - Bare shorthands: `foo.c:42` → file+line, `foo.c` → file, `my_func` → func.
    pub fn parse(raw: &str) -> Result<Self, String> {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            return Err("empty or comment suppression rule".to_string());
        }
        let mut kind: Option<String> = None;
        let mut scope = HeapSuppressScope::Any;
        let mut func: Option<String> = None;
        let mut file: Option<String> = None;
        let mut line: Option<u32> = None;

        // Support comma-separated clauses (e.g. `kind:DOUBLE_FREE,alloc:foo.c:12`) as well as
        // single clause (`func:opal_*`, `LEAK:alloc:opal_*`, `foo.c:42`, `my_fn`).
        for part in trimmed.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let mut rest = part;
            // Optional `<KIND>:` shorthand prefix (known uppercase kinds).
            if let Some((head, tail)) = rest.split_once(':') {
                let hu = head.to_ascii_uppercase();
                let is_known_kind = matches!(
                    hu.as_str(),
                    "BUFFER_OVERFLOW"
                        | "BUFFER_UNDERFLOW"
                        | "DOUBLE_FREE"
                        | "INVALID_FREE"
                        | "USE_AFTER_FREE_WRITE"
                        | "GUARD_PAGE_OVERFLOW"
                        | "GUARD_PAGE_UNDERFLOW"
                        | "FREE_PROTECT_UAF"
                        | "LEAK"
                        | "*"
                );
                if is_known_kind && !tail.is_empty() {
                    if hu != "*" {
                        kind = Some(hu);
                    }
                    rest = tail;
                }
            }

            if let Some(v) = rest.strip_prefix("kind:") {
                let vu = v.trim().to_ascii_uppercase();
                if vu.is_empty() {
                    return Err(format!("empty kind in suppression rule `{raw}`"));
                }
                if vu != "*" {
                    kind = Some(vu);
                }
                continue;
            }
            if let Some(v) = rest.strip_prefix("func:") {
                let v = v.trim();
                if v.is_empty() {
                    return Err(format!("empty func in suppression rule `{raw}`"));
                }
                func = Some(v.to_string());
                continue;
            }
            if let Some(v) = rest.strip_prefix("file:") {
                let v = v.trim();
                if v.is_empty() {
                    return Err(format!("empty file in suppression rule `{raw}`"));
                }
                let (f, l) = split_file_line(v);
                file = Some(f);
                line = l;
                continue;
            }
            if let Some(v) = rest.strip_prefix("line:") {
                let v = v.trim();
                let (f, l) = split_file_line(v);
                if l.is_none() {
                    return Err(format!(
                        "expected `file:line` after `line:` in suppression rule `{raw}`"
                    ));
                }
                file = Some(f);
                line = l;
                continue;
            }
            if let Some((sc, v)) = rest
                .strip_prefix("alloc:")
                .map(|v| (HeapSuppressScope::Alloc, v))
                .or_else(|| {
                    rest.strip_prefix("free:")
                        .map(|v| (HeapSuppressScope::Free, v))
                })
                .or_else(|| {
                    rest.strip_prefix("detect:")
                        .map(|v| (HeapSuppressScope::Detect, v))
                })
            {
                scope = sc;
                let v = v.trim();
                if v.is_empty() {
                    return Err(format!("empty target in suppression rule `{raw}`"));
                }
                if let Some(fv) = v.strip_prefix("func:") {
                    func = Some(fv.trim().to_string());
                } else if let Some(fv) = v.strip_prefix("file:") {
                    let (f, l) = split_file_line(fv.trim());
                    file = Some(f);
                    line = l;
                } else {
                    let (f, l) = split_file_line(v);
                    if l.is_some() || looks_like_source_file(&f) || f.contains('/') {
                        file = Some(f);
                        line = l;
                    } else {
                        func = Some(v.to_string());
                    }
                }
                continue;
            }

            // Bare shorthand.
            let (f, l) = split_file_line(rest);
            if l.is_some() || looks_like_source_file(&f) || f.contains('/') {
                file = Some(f);
                line = l;
            } else {
                func = Some(rest.to_string());
            }
        }

        if kind.is_none() && func.is_none() && file.is_none() {
            return Err(format!(
                "suppression rule `{raw}` must specify a function, file[:line], or kind"
            ));
        }
        Ok(Self {
            raw: trimmed.to_string(),
            kind,
            scope,
            func,
            file,
            line,
        })
    }

    fn matches_frame(&self, frame: &str) -> bool {
        let (ffunc, ffile, fline) = parse_frame_parts(frame);
        if let Some(pat) = &self.func {
            if !func_matches(pat, ffunc) {
                return false;
            }
        }
        if let Some(fpat) = &self.file {
            match ffile {
                Some(ff) if file_matches(fpat, ff) => {}
                _ => return false,
            }
        }
        if let Some(lreq) = self.line {
            if fline != Some(lreq) {
                return false;
            }
        }
        true
    }

    fn matches_stack(&self, stack: &[String]) -> bool {
        if self.func.is_none() && self.file.is_none() && self.line.is_none() {
            return true;
        }
        stack.iter().any(|f| self.matches_frame(f))
    }

    pub fn matches_heap_error(
        &self,
        kind: &str,
        alloc_stack: &[String],
        free_stack: &[String],
        detect_stack: &[String],
    ) -> bool {
        if let Some(k) = &self.kind {
            if !k.eq_ignore_ascii_case(kind) {
                return false;
            }
        }
        match self.scope {
            HeapSuppressScope::Any => {
                self.matches_stack(detect_stack)
                    || self.matches_stack(alloc_stack)
                    || self.matches_stack(free_stack)
            }
            HeapSuppressScope::Alloc => self.matches_stack(alloc_stack),
            HeapSuppressScope::Free => self.matches_stack(free_stack),
            HeapSuppressScope::Detect => self.matches_stack(detect_stack),
        }
    }

    pub fn matches_leak_site(&self, location: &str, call_chain: &[String]) -> bool {
        if let Some(k) = &self.kind {
            if !k.eq_ignore_ascii_case("LEAK") {
                return false;
            }
        }
        if matches!(
            self.scope,
            HeapSuppressScope::Free | HeapSuppressScope::Detect
        ) {
            return false;
        }
        if self.func.is_none() && self.file.is_none() && self.line.is_none() {
            return true;
        }
        if self.matches_frame(location) {
            return true;
        }
        call_chain.iter().any(|f| self.matches_frame(f))
    }
}

/// Splits `MPIDBG_HEAP_SUPPRESS` into individual rules or file specs (`BUG-026`).
/// Uses `;` or newline as separators (never `:`, because rules contain `:` such as `LEAK:alloc:opal_*`).
pub fn split_heap_suppress_env(val: &str) -> Vec<String> {
    val.split([';', '\n'])
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.starts_with('#'))
        .map(String::from)
        .collect()
}

fn looks_like_structured_rule(s: &str) -> bool {
    let Some((head, _)) = s.split_once(':') else {
        return false;
    };
    let hl = head.trim().to_ascii_lowercase();
    matches!(
        hl.as_str(),
        "kind"
            | "func"
            | "file"
            | "line"
            | "alloc"
            | "free"
            | "detect"
            | "buffer_overflow"
            | "buffer_underflow"
            | "double_free"
            | "invalid_free"
            | "use_after_free_write"
            | "guard_page_overflow"
            | "guard_page_underflow"
            | "free_protect_uaf"
            | "leak"
            | "*"
    )
}

impl HeapSuppressionList {
    pub fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }

    pub fn len(&self) -> usize {
        self.rules.len()
    }

    pub fn push_rule(&mut self, raw: &str) -> Result<HeapSuppressionRule, String> {
        let rule = HeapSuppressionRule::parse(raw)?;
        self.rules.push(rule.clone());
        Ok(rule)
    }

    pub fn load_str(&mut self, text: &str) -> Result<usize, String> {
        let mut added = 0usize;
        for (idx, line) in text.lines().enumerate() {
            let t = line.trim();
            if t.is_empty() || t.starts_with('#') {
                continue;
            }
            let r = HeapSuppressionRule::parse(t)
                .map_err(|e| format!("suppression line {}: {e}", idx + 1))?;
            self.rules.push(r);
            added += 1;
        }
        Ok(added)
    }

    pub fn load_from_file(&mut self, path: &std::path::Path) -> Result<usize, String> {
        let body = std::fs::read_to_string(path)
            .map_err(|e| format!("failed to read suppression file `{}`: {e}", path.display()))?;
        self.load_str(&body)
    }

    /// Loads either a suppression file (`file:<path>`, `@<path>`, or a path containing `/`)
    /// or parses `arg` as a single inline suppression rule (`WI-084`, `BUG-026`).
    /// A bare rule name that happens to match a file in CWD stays a rule unless `file:` or `@`
    /// explicitly marks it as a file.
    pub fn load_from_arg(&mut self, arg: &str) -> Result<usize, String> {
        let trimmed = arg.trim();
        if trimmed.is_empty() {
            return Ok(0);
        }
        if let Some(p) = trimmed.strip_prefix('@') {
            let p = p.trim();
            if p.is_empty() {
                return Err("empty file path after `@`".to_string());
            }
            return self.load_from_file(std::path::Path::new(p));
        }
        if let Some(rest) = trimmed.strip_prefix("file:") {
            let rest = rest.trim();
            if rest.is_empty() {
                return Err("empty path after `file:`".to_string());
            }
            let is_source_rule = rest.contains(',')
                || rest.contains('*')
                || rest.contains('?')
                || split_file_line(rest).1.is_some()
                || (looks_like_source_file(rest) && !std::path::Path::new(rest).is_file());
            if !is_source_rule {
                return self.load_from_file(std::path::Path::new(rest));
            }
        }
        if !looks_like_structured_rule(trimmed) && trimmed.contains('/') && !trimmed.contains(',') {
            return self.load_from_file(std::path::Path::new(trimmed));
        }
        self.push_rule(trimmed)?;
        Ok(1)
    }

    pub fn from_args(args: &[String]) -> Result<Self, String> {
        let mut list = Self::default();
        for a in args {
            list.load_from_arg(a)?;
        }
        Ok(list)
    }

    /// Returns the first matching rule string if the heap error is suppressed.
    pub fn matching_heap_error_rule(
        &self,
        kind: &str,
        alloc_stack: &[String],
        free_stack: &[String],
        detect_stack: &[String],
    ) -> Option<&str> {
        self.rules
            .iter()
            .find(|r| r.matches_heap_error(kind, alloc_stack, free_stack, detect_stack))
            .map(|r| r.raw.as_str())
    }

    /// Returns the first matching rule string if a leak site is suppressed.
    pub fn matching_leak_rule(&self, location: &str, call_chain: &[String]) -> Option<&str> {
        self.rules
            .iter()
            .find(|r| r.matches_leak_site(location, call_chain))
            .map(|r| r.raw.as_str())
    }

    pub fn to_file_text(&self) -> String {
        let mut out = String::from("# mpidbg heap suppression rules\n");
        for r in &self.rules {
            out.push_str(&r.raw);
            out.push('\n');
        }
        out
    }
}

/// Top-N caps and suppression filter for the offline exit memory leak report (`WI-078`, `WI-084`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LeakReportOptions {
    pub top_ranks: usize,
    pub top_locations: usize,
    pub top_call_paths: usize,
    pub suppressions: HeapSuppressionList,
}

impl Default for LeakReportOptions {
    fn default() -> Self {
        Self {
            top_ranks: 8,
            top_locations: 10,
            top_call_paths: 5,
            suppressions: HeapSuppressionList::default(),
        }
    }
}

/// Offline Memory Leak Report for a job that finished (`WI-078`): allocations still live at exit,
/// grouped by rank, allocation location, and full call path, bounded by `opts` so the `--agent`
/// digest stays well within its token budget. Returns `None` if no rank finished cleanly.
pub fn format_leak_report(h: &HeapReport, opts: &LeakReportOptions) -> Option<String> {
    use std::collections::BTreeMap;

    let finished_ranks: Vec<&(u32, HeapSampleWire)> =
        h.samples.iter().filter(|(_, s)| s.finished).collect();
    if finished_ranks.is_empty() {
        return None;
    }

    let total_live: u64 = finished_ranks
        .iter()
        .fold(0u64, |acc, (_, s)| acc.saturating_add(s.live_bytes));
    let total_gpu_live: u64 = finished_ranks
        .iter()
        .filter_map(|(_, s)| s.gpu_memory.as_ref())
        .fold(0u64, |acc, g| acc.saturating_add(g.total_live_bytes));
    if total_live == 0 && total_gpu_live == 0 {
        return Some(format!(
            "Memory Leak Report (at exit, {} finished rank(s)): 0 B still live (no leaks detected).",
            finished_ranks.len()
        ));
    }

    // Pre-pass: separate suppressed leak site bytes per rank so headline & per-rank totals
    // exclude suppressed bytes instead of inflating them (`BUG-027`).
    struct LocAgg {
        total_live: u64,
        max_live: u64,
        max_rank: u32,
        ranks: RankSet,
        unfreed_allocs: u64,
        per_rank_live: Vec<(u32, u64)>,
    }
    let mut by_loc: BTreeMap<String, LocAgg> = BTreeMap::new();
    let mut by_path: BTreeMap<String, (u64, u64, u32, RankSet)> = BTreeMap::new();
    let mut suppressed_by_rank: BTreeMap<u32, u64> = BTreeMap::new();
    let mut suppressed_sites: usize = 0;
    let mut suppressed_bytes: u64 = 0;
    for (r, s) in &finished_ranks {
        for st in &s.top_sites {
            if st.live_bytes == 0 {
                continue;
            }
            if opts
                .suppressions
                .matching_leak_rule(&st.location, &st.call_chain)
                .is_some()
            {
                suppressed_sites += 1;
                suppressed_bytes = suppressed_bytes.saturating_add(st.live_bytes);
                let e = suppressed_by_rank.entry(*r).or_insert(0);
                *e = e.saturating_add(st.live_bytes);
                continue;
            }
            let unfreed = st.allocs.saturating_sub(st.frees);
            let e = by_loc.entry(st.location.clone()).or_insert_with(|| LocAgg {
                total_live: 0,
                max_live: 0,
                max_rank: *r,
                ranks: RankSet::empty(),
                unfreed_allocs: 0,
                per_rank_live: Vec::new(),
            });
            e.total_live = e.total_live.saturating_add(st.live_bytes);
            e.unfreed_allocs = e.unfreed_allocs.saturating_add(unfreed);
            e.ranks.insert(*r);
            e.per_rank_live.push((*r, st.live_bytes));
            if st.live_bytes > e.max_live {
                e.max_live = st.live_bytes;
                e.max_rank = *r;
            }
            let chain_key = if st.call_chain.is_empty() {
                st.location.clone()
            } else {
                st.call_chain.join(" <- ")
            };
            let pe = by_path
                .entry(chain_key)
                .or_insert_with(|| (0, 0, *r, RankSet::empty()));
            pe.0 = pe.0.saturating_add(st.live_bytes);
            pe.3.insert(*r);
            if st.live_bytes > pe.1 {
                pe.1 = st.live_bytes;
                pe.2 = *r;
            }
        }
    }

    let eff_per_rank: Vec<(u32, &HeapSampleWire, u64, u64)> = finished_ranks
        .iter()
        .map(|(r, s)| {
            let sup = suppressed_by_rank.get(r).copied().unwrap_or(0);
            (*r, s, s.live_bytes.saturating_sub(sup), sup)
        })
        .collect();
    let eff_total_live: u64 = eff_per_rank
        .iter()
        .fold(0u64, |acc, (_, _, lv, _)| acc.saturating_add(*lv));
    let mut eff_vals: Vec<u64> = eff_per_rank.iter().map(|(_, _, lv, _)| *lv).collect();
    eff_vals.sort_unstable();
    let eff_median = eff_vals
        .get(eff_vals.len().saturating_sub(1) / 2)
        .copied()
        .unwrap_or(0);
    let (eff_max, eff_max_rank) = eff_per_rank
        .iter()
        .max_by(|a, b| a.2.cmp(&b.2).then_with(|| b.0.cmp(&a.0)))
        .map(|(r, _, lv, _)| (*lv, *r))
        .unwrap_or((0, 0));

    let mut lines = Vec::new();
    lines.push(format!(
        "=== Memory Leak Report at Exit ({} finished rank(s)) ===",
        finished_ranks.len()
    ));
    if finished_ranks.iter().any(|(_, s)| s.attached_after_start) {
        lines.push(
            "  Note: heap tracker attached to running process; allocations made before attach are not tracked.".into(),
        );
    }
    let trunc_ranks = finished_ranks
        .iter()
        .filter(|(_, s)| s.total_sites as usize > s.top_sites.len())
        .count();
    if trunc_ranks > 0 {
        let max_total = finished_ranks
            .iter()
            .map(|(_, s)| s.total_sites)
            .max()
            .unwrap_or(0);
        lines.push(format!(
            "  Note: per-rank site list truncated to top 24 on {trunc_ranks} rank(s) (up to {max_total} unique sites recorded; lower-volume sites omitted)."
        ));
    }
    if total_live == 0 && total_gpu_live > 0 {
        lines.push(format!(
            "  CPU heap still live: 0 B · GPU memory still live: {}",
            fmt_bytes(total_gpu_live)
        ));
    } else if suppressed_sites > 0 {
        lines.push(format!(
            "  total still live: {} ({} suppressed excluded) · median {} · max {} (r{})",
            fmt_bytes(eff_total_live),
            fmt_bytes(suppressed_bytes),
            fmt_bytes(eff_median),
            fmt_bytes(eff_max),
            eff_max_rank
        ));
    } else {
        lines.push(format!(
            "  total still live: {} · median {} · max {} (r{})",
            fmt_bytes(eff_total_live),
            fmt_bytes(eff_median),
            fmt_bytes(eff_max),
            eff_max_rank
        ));
    }
    if !h.anomalies.is_empty() && eff_total_live > 0 {
        lines.push(format!(
            "  asymmetric leaking rank(s): {}",
            format_rank_ranges(&h.anomalies)
        ));
    }

    // 1. Top leaking ranks
    let mut by_rank: Vec<(u32, &HeapSampleWire, u64, u64)> = eff_per_rank
        .into_iter()
        .filter(|(_, _, eff_live, _)| *eff_live > 0)
        .collect();
    by_rank.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
    if opts.top_ranks > 0 && !by_rank.is_empty() {
        lines.push(format!(
            "  Top leaking ranks (showing {}/{}):",
            by_rank.len().min(opts.top_ranks),
            by_rank.len()
        ));
        for (r, s, eff_live, sup_live) in by_rank.iter().take(opts.top_ranks) {
            let live_blocks = s.allocs.saturating_sub(s.frees);
            let top_site = s
                .top_sites
                .iter()
                .find(|st| {
                    st.live_bytes > 0
                        && opts
                            .suppressions
                            .matching_leak_rule(&st.location, &st.call_chain)
                            .is_none()
                })
                .map(|st| format!(" · top: {} ({})", st.location, fmt_bytes(st.live_bytes)))
                .unwrap_or_default();
            let sup_note = if *sup_live > 0 {
                format!(", {} suppressed", fmt_bytes(*sup_live))
            } else {
                String::new()
            };
            let flag = if h.anomalies.contains(*r) {
                "  [LEAK?]"
            } else {
                ""
            };
            lines.push(format!(
                "    [{r}]: live {} (peak {}, {live_blocks} unfreed allocs{sup_note}){top_site}{flag}",
                fmt_bytes(*eff_live),
                fmt_bytes(s.peak_bytes),
            ));
        }
    }

    let n_ranks = finished_ranks.len().max(1);
    let mut locs: Vec<(String, LocAgg, RankSet, u64)> = by_loc
        .into_iter()
        .map(|(loc, agg)| {
            let mut vals = vec![0u64; n_ranks];
            for (idx, (_, lv)) in agg.per_rank_live.iter().enumerate() {
                if idx < vals.len() {
                    vals[idx] = *lv;
                }
            }
            vals.sort_unstable();
            let med = vals[(vals.len().saturating_sub(1)) / 2];
            let mut asym = RankSet::empty();
            for &(rk, lv) in &agg.per_rank_live {
                if (lv as f64) > LEAK_FACTOR * (med as f64)
                    && lv.saturating_sub(med) >= LEAK_MIN_BYTES
                {
                    asym.insert(rk);
                }
            }
            (loc, agg, asym, med)
        })
        .collect();
    locs.sort_by(|a, b| {
        (!a.2.is_empty())
            .cmp(&(!b.2.is_empty()))
            .reverse()
            .then_with(|| b.1.max_live.cmp(&a.1.max_live))
            .then_with(|| b.1.total_live.cmp(&a.1.total_live))
    });

    if opts.top_locations > 0 && !locs.is_empty() {
        lines.push(format!(
            "  Top leaking locations (showing {}/{}):",
            locs.len().min(opts.top_locations),
            locs.len()
        ));
        for (i, (loc, agg, asym, med)) in locs.iter().take(opts.top_locations).enumerate() {
            let asym_tag = if !asym.is_empty() {
                format!(
                    "  [RANK-ASYMMETRIC LEAK? {} vs median {}]",
                    format_rank_ranges(asym),
                    fmt_bytes(*med)
                )
            } else {
                String::new()
            };
            lines.push(format!(
                "    #{:<2} {loc} — max {} (r{}), total {}, ranks {}, {} unfreed{asym_tag}",
                i + 1,
                fmt_bytes(agg.max_live),
                agg.max_rank,
                fmt_bytes(agg.total_live),
                format_rank_ranges(&agg.ranks),
                agg.unfreed_allocs
            ));
        }
    }

    // 3. Top leaking call paths
    let mut paths: Vec<(String, u64, u64, u32, RankSet)> = by_path
        .into_iter()
        .map(|(p, (tot, max, mr, rs))| (p, tot, max, mr, rs))
        .collect();
    paths.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| b.1.cmp(&a.1)));
    if opts.top_call_paths > 0 && !paths.is_empty() {
        lines.push(format!(
            "  Top leaking call paths (showing {}/{}):",
            paths.len().min(opts.top_call_paths),
            paths.len()
        ));
        for (i, (path, tot, max, mr, rs)) in paths.iter().take(opts.top_call_paths).enumerate() {
            lines.push(format!(
                "    #{:<2} max {} (r{}), total {}, ranks {}: {path}",
                i + 1,
                fmt_bytes(*max),
                mr,
                fmt_bytes(*tot),
                format_rank_ranges(rs),
            ));
        }
    }

    if suppressed_sites > 0 {
        lines.push(format!(
            "  Suppressed: {suppressed_sites} leak site record(s) ({}) matched --heap-suppress",
            fmt_bytes(suppressed_bytes)
        ));
    }
    if let Some(gpu_txt) = format_gpu_memory_report(h) {
        lines.push(gpu_txt);
    }

    Some(lines.join("\n"))
}

fn csv_escape(s: &str) -> String {
    if s.contains(',') || s.contains('"') || s.contains('\n') || s.contains('\r') {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

/// Renders allocations still live across ranks as RFC-4180 CSV (`WI-078`).
pub fn format_leak_report_csv(h: &HeapReport) -> String {
    format_leak_report_csv_filtered(h, &HeapSuppressionList::default())
}

/// Renders allocations still live across ranks as RFC-4180 CSV, omitting sites matched by
/// `suppressions` (`WI-078`, `WI-084`).
pub fn format_leak_report_csv_filtered(
    h: &HeapReport,
    suppressions: &HeapSuppressionList,
) -> String {
    let mut out = String::from(
        "rank,finished,rank_live_bytes,rank_peak_bytes,rank_cum_alloc_bytes,location,site_live_bytes,site_cum_bytes,site_allocs,site_frees,call_path\n",
    );
    let mut rows: Vec<(u64, String)> = Vec::new();
    for (r, s) in &h.samples {
        let mut emitted_site = false;
        for st in &s.top_sites {
            if st.live_bytes == 0 {
                continue;
            }
            if suppressions
                .matching_leak_rule(&st.location, &st.call_chain)
                .is_some()
            {
                emitted_site = true;
                continue;
            }
            emitted_site = true;
            let chain = if st.call_chain.is_empty() {
                st.location.clone()
            } else {
                st.call_chain.join(" <- ")
            };
            rows.push((
                st.live_bytes,
                format!(
                    "{r},{},{},{},{},{},{},{},{},{},{}\n",
                    s.finished,
                    s.live_bytes,
                    s.peak_bytes,
                    s.cum_alloc_bytes,
                    csv_escape(&st.location),
                    st.live_bytes,
                    st.cum_bytes,
                    st.allocs,
                    st.frees,
                    csv_escape(&chain)
                ),
            ));
        }
        if !emitted_site && s.live_bytes > 0 {
            rows.push((
                s.live_bytes,
                format!(
                    "{r},{},{},{},{},(no site),{},{},{},{},\n",
                    s.finished,
                    s.live_bytes,
                    s.peak_bytes,
                    s.cum_alloc_bytes,
                    s.live_bytes,
                    s.cum_alloc_bytes,
                    s.allocs,
                    s.frees
                ),
            ));
        }
    }
    rows.sort_by_key(|a| std::cmp::Reverse(a.0));
    for (_, line) in rows {
        out.push_str(&line);
    }
    out
}

/// Multi-line `sanitizers` command report (one entry per distinct finding).
pub fn format_sanitizer_report(groups: &[(RankSet, SanitizerReportWire)]) -> String {
    if groups.is_empty() {
        return "No sanitizer reports (run with `--sanitizers` and an ASan/UBSan build).".into();
    }
    let mut ranks = RankSet::empty();
    for (r, _) in groups {
        ranks.union_assign(r);
    }
    let mut lines = vec![format!(
        "{} distinct sanitizer finding(s) across {} rank(s) {}:",
        groups.len(),
        ranks.len(),
        format_rank_ranges(&ranks)
    )];
    for (i, (rs, rep)) in groups.iter().enumerate() {
        lines.push(format!(
            "#{} {} {} at {} — ranks {} ({})",
            i + 1,
            rep.tool,
            rep.kind,
            if rep.location.is_empty() {
                "?"
            } else {
                &rep.location
            },
            format_rank_ranges(rs),
            rs.len()
        ));
        if !rep.summary.is_empty() {
            lines.push(format!("   {}", rep.summary));
        }
    }
    lines.join("\n")
}

/// Formats `--heap-check` errors (including allocation, free, and detection stacks) for the
/// CLI and `--offline`/`--agent` digest (`WI-079`).
pub fn format_heap_error_details(
    errors: &std::collections::HashMap<u32, crate::session::HeapErrorInfo>,
) -> Vec<String> {
    format_heap_error_details_filtered(errors, &HeapSuppressionList::default())
}

/// Formats `--heap-check` errors after applying `suppressions` (`WI-079`, `WI-084`).
pub fn format_heap_error_details_filtered(
    errors: &std::collections::HashMap<u32, crate::session::HeapErrorInfo>,
    suppressions: &HeapSuppressionList,
) -> Vec<String> {
    use std::collections::BTreeMap;
    if errors.is_empty() {
        return Vec::new();
    }
    #[derive(PartialEq, Eq, PartialOrd, Ord)]
    struct HeapErrorKey {
        kind: String,
        alloc_stack: Vec<String>,
        free_stack: Vec<String>,
        detect_stack: Vec<String>,
    }
    // Group ranks by (kind, alloc_stack, free_stack, detect_stack) so ASLR addresses collapse cleanly.
    let mut grouped: BTreeMap<HeapErrorKey, (RankSet, String)> = BTreeMap::new();
    let mut suppressed_ranks = RankSet::empty();
    for (&r, info) in errors {
        if suppressions
            .matching_heap_error_rule(
                &info.kind,
                &info.alloc_stack,
                &info.free_stack,
                &info.detect_stack,
            )
            .is_some()
        {
            suppressed_ranks.insert(r);
            continue;
        }
        let key = HeapErrorKey {
            kind: info.kind.clone(),
            alloc_stack: info.alloc_stack.clone(),
            free_stack: info.free_stack.clone(),
            detect_stack: info.detect_stack.clone(),
        };
        grouped
            .entry(key)
            .and_modify(|(rs, _)| {
                rs.insert(r);
            })
            .or_insert_with(|| (RankSet::singleton(r), info.summary.clone()));
    }
    let mut lines = Vec::new();
    for (key, (rs, sample_summary)) in grouped {
        lines.push(format!(
            "HEAP CHECK ERROR ({}) on rank(s) {}: {sample_summary}",
            key.kind,
            format_rank_ranges(&rs)
        ));
        if !key.detect_stack.is_empty() {
            lines.push(format!("  detected at:  {}", key.detect_stack.join(" <- ")));
        }
        if !key.alloc_stack.is_empty() {
            lines.push(format!("  allocated at: {}", key.alloc_stack.join(" <- ")));
        }
        if !key.free_stack.is_empty() {
            lines.push(format!("  freed at:     {}", key.free_stack.join(" <- ")));
        }
    }
    if !suppressed_ranks.is_empty() {
        lines.push(format!(
            "Suppressed heap check error(s) on rank(s) {} (matched --heap-suppress)",
            format_rank_ranges(&suppressed_ranks)
        ));
    }
    lines
}

/// Formats cross-rank `ptrinfo <expr>` results (`WI-080`), grouping ranks with equivalent pointer
/// classifications (ignoring ASLR hex addresses) and flagging dangling or cross-rank mismatched
/// pointers.
pub fn format_ptrinfo_report(expr: &str, replies: &[(RankSet, AggregatedPayload)]) -> String {
    use std::collections::BTreeMap;

    let mut infos: Vec<(RankSet, PointerInfoWire)> = Vec::new();
    let mut errors: Vec<(RankSet, String)> = Vec::new();
    let mut total_ranks = 0u64;
    for (rs, payload) in replies {
        total_ranks += rs.len();
        match payload {
            AggregatedPayload::PointerInfo(pi) => infos.push((rs.clone(), pi.clone())),
            AggregatedPayload::Error { message } => errors.push((rs.clone(), message.clone())),
            _ => {}
        }
    }
    if infos.is_empty() && errors.is_empty() {
        return format!("ptrinfo `{expr}`: no ranks responded.");
    }

    // Group equivalent classifications across ranks (ignoring raw ASLR hex address).
    #[derive(PartialEq, Eq, PartialOrd, Ord)]
    struct GroupKey {
        dangling_first: bool, // false sorts before true -> we invert so dangling comes first
        kind: String,
        block_size: Option<u64>,
        offset: Option<i64>,
        alloc_stack: Vec<String>,
        free_stack: Vec<String>,
        norm_detail: String,
    }
    let normalize_detail = |pi: &PointerInfoWire| -> String {
        // Strip raw hex addresses from detail for cross-rank grouping while keeping symbol/size/offset.
        if pi.kind == "live heap"
            || pi.kind == "freed heap"
            || pi.kind == "fencepost"
            || pi.kind == "gpu"
            || pi.kind == "gpu (freed)"
        {
            match (pi.block_size, pi.offset) {
                (Some(sz), Some(off)) => format!("{sz} B block, offset {off:+}"),
                _ => pi.kind.clone(),
            }
        } else if pi.kind == "stack" {
            "thread stack".to_string()
        } else {
            pi.detail.clone()
        }
    };

    let mut groups: BTreeMap<GroupKey, (RankSet, PointerInfoWire)> = BTreeMap::new();
    let mut dangling_ranks = RankSet::empty();
    let mut distinct_kinds: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();

    for (rs, pi) in infos {
        if pi.dangling {
            dangling_ranks.union_assign(&rs);
        }
        distinct_kinds.insert(pi.kind.clone());
        let key = GroupKey {
            dangling_first: !pi.dangling,
            kind: pi.kind.clone(),
            block_size: if pi.kind == "stack" {
                None
            } else {
                pi.block_size
            },
            offset: if pi.kind == "stack" { None } else { pi.offset },
            alloc_stack: pi.alloc_stack.clone(),
            free_stack: pi.free_stack.clone(),
            norm_detail: normalize_detail(&pi),
        };
        groups
            .entry(key)
            .and_modify(|(acc, _)| acc.union_assign(&rs))
            .or_insert_with(|| (rs, pi));
    }

    let mut lines = vec![format!(
        "=== Pointer Info: `{expr}` ({total_ranks} rank(s)) ==="
    )];
    if !dangling_ranks.is_empty() {
        lines.push(format!(
            "  [DANGLING POINTER!] rank(s) {} hold a freed/fencepost/unmapped pointer!",
            format_rank_ranges(&dangling_ranks)
        ));
    }
    if distinct_kinds.len() > 1 {
        let kinds_list: Vec<&str> = distinct_kinds.iter().map(String::as_str).collect();
        lines.push(format!(
            "  [CROSS-RANK POINTER MISMATCH] ranks disagree on memory kind: {}",
            kinds_list.join(" vs ")
        ));
    }

    for (key, (rs, sample)) in groups {
        let addr_note = if rs.len() == 1 {
            format!("0x{:x}", sample.addr)
        } else if sample.addr == 0 {
            "0x0".to_string()
        } else {
            format!("0x{:x} (r{})", sample.addr, rs.iter().next().unwrap_or(0))
        };
        let badge = if sample.dangling { "  [DANGLING]" } else { "" };
        lines.push(format!(
            "  {}: {} — {} ({addr_note}){badge}",
            format_rank_ranges(&rs),
            key.kind,
            key.norm_detail
        ));
        if !sample.alloc_stack.is_empty() {
            lines.push(format!(
                "      allocated at: {}",
                sample.alloc_stack.join(" <- ")
            ));
        }
        if !sample.free_stack.is_empty() {
            lines.push(format!(
                "      freed at:     {}",
                sample.free_stack.join(" <- ")
            ));
        }
    }
    for (rs, msg) in errors {
        lines.push(format!("  {}: error — {msg}", format_rank_ranges(&rs)));
    }
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(live: u64) -> HeapSampleWire {
        HeapSampleWire {
            live_bytes: live,
            peak_bytes: live,
            allocs: 10,
            frees: 5,
            finished: false,
            cum_alloc_bytes: live,
            cum_free_bytes: 0,
            rss_bytes: 0,
            top_sites: Vec::new(),
            attached_after_start: false,
            gpu_memory: None,
            total_sites: 0,
        }
    }

    #[test]
    fn flags_single_rank_leak_among_eight() {
        let mut v: Vec<(u32, HeapSampleWire)> = (0..8).map(|r| (r, s(2 << 20))).collect();
        v[3].1 = s(200 << 20);
        let h = analyze_heap(v, 8).unwrap();
        assert_eq!(format_rank_ranges(&h.anomalies), "[3]");
        assert_eq!(h.max_live, (200 << 20, 3));
        assert_eq!(h.spark.chars().nth(3), Some('█'));
        let txt = format_heap_report(&h);
        assert!(
            txt.contains("LEAK? rank 3: live 200.0 MiB vs median 2.0 MiB (100x median)"),
            "{txt}"
        );
    }

    #[test]
    fn no_anomaly_for_uniform_or_tiny_differences() {
        let v: Vec<(u32, HeapSampleWire)> = (0..8).map(|r| (r, s(1000 + r as u64 * 100))).collect();
        assert!(analyze_heap(v, 8).unwrap().anomalies.is_empty());
    }

    #[test]
    fn wi077_and_wi081_heap_sites_and_threshold_parsing() {
        use mpidbg_protocol::{HeapSiteWire, MemThresholdKind, MemThresholdWire};

        let mut v: Vec<(u32, HeapSampleWire)> = (0..4)
            .map(|r| {
                let mut sample = s(1 << 20);
                sample.top_sites.push(HeapSiteWire {
                    location: "alloc_halo (halo.c:12)".into(),
                    call_chain: vec!["alloc_halo (halo.c:12)".into(), "step (solver.c:40)".into()],
                    live_bytes: if r == 2 { 64 << 20 } else { 1 << 20 },
                    cum_bytes: if r == 2 { 64 << 20 } else { 2 << 20 },
                    allocs: 100,
                    frees: if r == 2 { 0 } else { 50 },
                });
                if r == 2 {
                    sample.live_bytes = 64 << 20;
                }
                (r, sample)
            })
            .collect();
        let h = analyze_heap(std::mem::take(&mut v), 4).unwrap();
        let sites_txt = format_heap_sites_report(&h);
        assert!(sites_txt.contains("alloc_halo (halo.c:12)"), "{sites_txt}");
        assert!(
            sites_txt.contains("RANK-ASYMMETRIC LEAK? [2]"),
            "{sites_txt}"
        );
        assert!(sites_txt.contains("step (solver.c:40)"), "{sites_txt}");

        let t_pct = MemThresholdWire::parse("85%").unwrap();
        assert_eq!(t_pct.kind, MemThresholdKind::PercentTenths(850));
        assert!(!t_pct.warn_only);
        let t_warn = MemThresholdWire::parse("512MiB:warn").unwrap();
        assert_eq!(t_warn.kind, MemThresholdKind::Bytes(512 << 20));
        assert!(t_warn.warn_only);
        assert!(MemThresholdWire::parse("0%").is_err());
        assert!(MemThresholdWire::parse("nope").is_err());
    }

    #[test]
    fn wi078_offline_leak_report_and_csv_export() {
        use mpidbg_protocol::HeapSiteWire;

        // Running job (finished=false) produces no exit leak report.
        let running = analyze_heap(vec![(0, s(4 << 20)), (1, s(4 << 20))], 2).unwrap();
        assert!(format_leak_report(&running, &LeakReportOptions::default()).is_none());

        // Finished job (finished=true) produces grouped rank/location/call-path report + CSV.
        let mut samples = Vec::new();
        for r in 0..4u32 {
            let mut sample = s(if r == 1 { 16 << 20 } else { 256 << 10 });
            sample.finished = true;
            sample.top_sites.push(HeapSiteWire {
                location: "leak_grid_cells (heap_leak_sites.c:16)".into(),
                call_chain: vec![
                    "leak_grid_cells (heap_leak_sites.c:16)".into(),
                    "main (heap_leak_sites.c:66)".into(),
                ],
                live_bytes: if r == 1 { 16 << 20 } else { 0 },
                cum_bytes: if r == 1 { 16 << 20 } else { 0 },
                allocs: if r == 1 { 8 } else { 0 },
                frees: 0,
            });
            sample.top_sites.push(HeapSiteWire {
                location: "opal_hash_table_init2".into(),
                call_chain: vec!["opal_hash_table_init2".into()],
                live_bytes: 256 << 10,
                cum_bytes: 256 << 10,
                allocs: 12,
                frees: 0,
            });
            samples.push((r, sample));
        }
        let finished = analyze_heap(samples, 4).unwrap();
        let opts = LeakReportOptions {
            top_ranks: 2,
            top_locations: 3,
            top_call_paths: 2,
            suppressions: HeapSuppressionList::default(),
        };
        let txt = format_leak_report(&finished, &opts).unwrap();
        assert!(
            txt.contains("Memory Leak Report at Exit (4 finished rank(s))"),
            "{txt}"
        );
        assert!(txt.contains("Top leaking ranks (showing 2/4)"), "{txt}");
        assert!(txt.contains("[1]: live 16.0 MiB"), "{txt}");
        assert!(txt.contains("RANK-ASYMMETRIC LEAK? [1]"), "{txt}");
        assert!(
            txt.contains("leak_grid_cells (heap_leak_sites.c:16) <- main (heap_leak_sites.c:66)"),
            "{txt}"
        );

        let csv = format_leak_report_csv(&finished);
        assert!(csv.starts_with("rank,finished,rank_live_bytes,"), "{csv}");
        assert!(
            csv.contains(
                "1,true,16777216,16777216,16777216,leak_grid_cells (heap_leak_sites.c:16),16777216"
            ),
            "{csv}"
        );
    }

    #[test]
    fn wi079_and_wi080_heap_check_spec_errors_and_ptrinfo_formatting() {
        use mpidbg_protocol::validate_heap_check_spec;

        assert_eq!(validate_heap_check_spec("fast").unwrap(), "fast");
        assert_eq!(
            validate_heap_check_spec("balanced, interval=64, guard-after").unwrap(),
            "balanced,interval=64,guard-after"
        );
        assert_eq!(
            validate_heap_check_spec("thorough,free-protect").unwrap(),
            "thorough,free-protect"
        );
        assert!(validate_heap_check_spec("bogus").is_err());

        let mut errs = std::collections::HashMap::new();
        errs.insert(
            2,
            crate::session::HeapErrorInfo {
                kind: "DOUBLE_FREE".into(),
                summary: "DOUBLE_FREE at 0x555500001000 (offset +0 of 128-byte block)".into(),
                alloc_stack: vec!["alloc_buf (grid.c:14)".into(), "main (grid.c:50)".into()],
                free_stack: vec!["release_buf (grid.c:28)".into()],
                detect_stack: vec!["release_buf (grid.c:30)".into()],
            },
        );
        let elines = format_heap_error_details(&errs).join("\n");
        assert!(
            elines.contains("HEAP CHECK ERROR (DOUBLE_FREE) on rank(s) [2]"),
            "{elines}"
        );
        assert!(
            elines.contains("allocated at: alloc_buf (grid.c:14)"),
            "{elines}"
        );
        assert!(
            elines.contains("freed at:     release_buf (grid.c:28)"),
            "{elines}"
        );

        // WI-080: cross-rank ptrinfo flags rank 3's dangling freed pointer against ranks 0-2's live heap.
        let replies = vec![
            (
                RankSet::from_iter(0..3),
                AggregatedPayload::PointerInfo(PointerInfoWire {
                    expr: "p_buf".into(),
                    addr: 0x555500004000,
                    kind: "live heap".into(),
                    dangling: false,
                    block_addr: Some(0x555500004000),
                    block_size: Some(256),
                    offset: Some(0),
                    detail: "offset +0 of live 256-byte block".into(),
                    alloc_stack: vec!["alloc_buf (grid.c:14)".into()],
                    free_stack: Vec::new(),
                }),
            ),
            (
                RankSet::singleton(3),
                AggregatedPayload::PointerInfo(PointerInfoWire {
                    expr: "p_buf".into(),
                    addr: 0x555500008000,
                    kind: "freed heap".into(),
                    dangling: true,
                    block_addr: Some(0x555500008000),
                    block_size: Some(256),
                    offset: Some(0),
                    detail: "offset +0 of freed 256-byte block".into(),
                    alloc_stack: vec!["alloc_buf (grid.c:14)".into()],
                    free_stack: vec!["release_buf (grid.c:28)".into()],
                }),
            ),
        ];
        let ptxt = format_ptrinfo_report("p_buf", &replies);
        assert!(ptxt.contains("[DANGLING POINTER!] rank(s) [3]"), "{ptxt}");
        assert!(ptxt.contains("[CROSS-RANK POINTER MISMATCH]"), "{ptxt}");
        assert!(ptxt.contains("freed heap"), "{ptxt}");
        assert!(ptxt.contains("live heap"), "{ptxt}");
        assert!(ptxt.contains("release_buf (grid.c:28)"), "{ptxt}");
    }

    #[test]
    fn wi084_heap_error_and_leak_suppressions() {
        use mpidbg_protocol::HeapSiteWire;

        let mut list = HeapSuppressionList::default();
        let n = list
            .load_str(
                "\
# Suppress Open MPI internal allocations
LEAK:alloc:opal_*
# Suppress a specific legacy double-free by file:line
DOUBLE_FREE:file:legacy.c:42
# Suppress any error allocated inside helper_alloc
alloc:helper_alloc
",
            )
            .unwrap();
        assert_eq!(n, 3);

        // Matches DOUBLE_FREE at legacy.c:42, does not match BUFFER_OVERFLOW or legacy.c:99.
        assert!(list
            .matching_heap_error_rule(
                "DOUBLE_FREE",
                &["alloc_buf (grid.c:10)".into()],
                &["release (legacy.c:42)".into()],
                &["release (legacy.c:42)".into()],
            )
            .is_some());
        assert!(list
            .matching_heap_error_rule(
                "BUFFER_OVERFLOW",
                &["alloc_buf (grid.c:10)".into()],
                &[],
                &["write_halo (legacy.c:42)".into()],
            )
            .is_none());
        assert!(list
            .matching_heap_error_rule(
                "BUFFER_OVERFLOW",
                &["helper_alloc (pool.c:8)".into()],
                &[],
                &["caller (main.c:99)".into()],
            )
            .is_some());

        // Filter leak report & CSV: opal_* is suppressed while leak_user remains visible.
        let mut s0 = s(8 << 20);
        s0.finished = true;
        s0.top_sites.push(HeapSiteWire {
            location: "opal_hash_table_init2".into(),
            call_chain: vec!["opal_hash_table_init2".into()],
            live_bytes: 2 << 20,
            cum_bytes: 2 << 20,
            allocs: 4,
            frees: 0,
        });
        s0.top_sites.push(HeapSiteWire {
            location: "leak_user (app.c:55)".into(),
            call_chain: vec!["leak_user (app.c:55)".into()],
            live_bytes: 6 << 20,
            cum_bytes: 6 << 20,
            allocs: 2,
            frees: 0,
        });
        let rep = analyze_heap(vec![(0, s0)], 1).unwrap();
        let opts = LeakReportOptions {
            suppressions: list.clone(),
            ..Default::default()
        };
        let txt = format_leak_report(&rep, &opts).unwrap();
        assert!(!txt.contains("opal_hash_table_init2"), "{txt}");
        assert!(txt.contains("leak_user (app.c:55)"), "{txt}");
        assert!(txt.contains("Suppressed: 1 leak site record(s)"), "{txt}");

        let csv = format_leak_report_csv_filtered(&rep, &list);
        assert!(!csv.contains("opal_hash_table_init2"), "{csv}");
        assert!(csv.contains("leak_user (app.c:55)"), "{csv}");

        // Filter heap errors at report time.
        let mut errs = std::collections::HashMap::new();
        errs.insert(
            1,
            crate::session::HeapErrorInfo {
                kind: "DOUBLE_FREE".into(),
                summary: "suppressed".into(),
                alloc_stack: vec!["a (a.c:1)".into()],
                free_stack: vec!["f (legacy.c:42)".into()],
                detect_stack: vec!["f (legacy.c:42)".into()],
            },
        );
        errs.insert(
            2,
            crate::session::HeapErrorInfo {
                kind: "BUFFER_OVERFLOW".into(),
                summary: "real bug".into(),
                alloc_stack: vec!["real_alloc (app.c:10)".into()],
                free_stack: vec![],
                detect_stack: vec!["real_free (app.c:20)".into()],
            },
        );
        let filtered = format_heap_error_details_filtered(&errs, &list).join("\n");
        assert!(filtered.contains("real bug"), "{filtered}");
        assert!(!filtered.contains("DOUBLE_FREE"), "{filtered}");
        assert!(
            filtered.contains("Suppressed heap check error(s) on rank(s) [1]"),
            "{filtered}"
        );
    }

    #[test]
    fn wi083_custom_allocator_caller_promotion() {
        use mpidbg_protocol::HeapSiteWire;

        let mut sample = s(12 << 20);
        sample.finished = true;
        sample.top_sites.push(HeapSiteWire {
            location: "my_arena_alloc (arena.c:12)".into(),
            call_chain: vec![
                "my_arena_alloc (arena.c:12)".into(),
                "alloc_mesh (mesh.c:40)".into(),
                "main (mesh.c:90)".into(),
            ],
            live_bytes: 8 << 20,
            cum_bytes: 8 << 20,
            allocs: 4,
            frees: 0,
        });
        sample.top_sites.push(HeapSiteWire {
            location: "my_arena_alloc (arena.c:12)".into(),
            call_chain: vec![
                "my_arena_alloc (arena.c:12)".into(),
                "alloc_halo (halo.c:22)".into(),
                "main (mesh.c:92)".into(),
            ],
            live_bytes: 4 << 20,
            cum_bytes: 4 << 20,
            allocs: 2,
            frees: 0,
        });
        let custom = vec!["my_arena_alloc".to_string()];
        let rep = analyze_heap_with_custom_allocs(vec![(0, sample)], 1, &custom).unwrap();
        let sites_txt = format_heap_sites_report(&rep);
        assert!(sites_txt.contains("alloc_mesh (mesh.c:40)"), "{sites_txt}");
        assert!(sites_txt.contains("alloc_halo (halo.c:22)"), "{sites_txt}");
        assert!(!sites_txt.contains("my_arena_alloc"), "{sites_txt}");
    }

    #[test]
    fn wi082_gpu_memory_report_formatting() {
        use mpidbg_protocol::{GpuDeviceUsageWire, GpuMemorySampleWire, GpuSiteWire};

        let mut samples = Vec::new();
        for r in 0..4u32 {
            let mut sm = s(1 << 20);
            let live = if r == 1 { 8 << 20 } else { 1 << 20 };
            sm.gpu_memory = Some(GpuMemorySampleWire {
                backend: "CUDA".into(),
                total_live_bytes: live,
                total_peak_bytes: live,
                devices: vec![GpuDeviceUsageWire {
                    device_id: 0,
                    live_bytes: live,
                    peak_bytes: live,
                    cum_alloc_bytes: live,
                    cum_free_bytes: 0,
                    allocs: 2,
                    frees: 0,
                    managed_live_bytes: 256 << 10,
                    pinned_live_bytes: 0,
                }],
                top_sites: vec![GpuSiteWire {
                    device_id: 0,
                    alloc_kind: "device".into(),
                    location: "alloc_gpu_field (gpu_sim.cu:42)".into(),
                    call_chain: vec![
                        "alloc_gpu_field (gpu_sim.cu:42)".into(),
                        "main (gpu_sim.cu:88)".into(),
                    ],
                    live_bytes: live,
                    cum_bytes: live,
                    allocs: 1,
                    frees: 0,
                }],
                total_sites: 1,
            });
            samples.push((r, sm));
        }
        let rep = analyze_heap(samples, 4).unwrap();
        let gtxt = format_gpu_memory_report(&rep).unwrap();
        assert!(gtxt.contains("GPU Memory (CUDA, 4 rank(s))"), "{gtxt}");
        assert!(gtxt.contains("device 0"), "{gtxt}");
        assert!(gtxt.contains("alloc_gpu_field (gpu_sim.cu:42)"), "{gtxt}");
        assert!(gtxt.contains("RANK-ASYMMETRIC GPU LEAK? [1]"), "{gtxt}");
    }

    #[test]
    fn bug026_env_split_and_bare_rule_vs_file_prefix() {
        let parts = split_heap_suppress_env(
            "LEAK:alloc:opal_*; DOUBLE_FREE:func:release_stencil_buf\n# comment\nmy_fn",
        );
        assert_eq!(
            parts,
            vec![
                "LEAK:alloc:opal_*",
                "DOUBLE_FREE:func:release_stencil_buf",
                "my_fn",
            ]
        );
        // Bare name matching an existing file in CWD must stay a rule unless `file:` / `@` is used.
        let mut list = HeapSuppressionList::default();
        assert_eq!(list.load_from_arg("Cargo.toml").unwrap(), 1);
        assert_eq!(list.rules[0].raw, "Cargo.toml");
        // Structured rule containing `/` stays an inline rule, not a suppression file path.
        assert_eq!(list.load_from_arg("LEAK:file:src/solver.c").unwrap(), 1);
        // Explicit `file:` / `@` on a missing file errors clearly.
        assert!(list
            .load_from_arg("file:nonexistent_supp_file_xyz")
            .is_err());
        assert!(list.load_from_arg("@nonexistent_supp_file_xyz").is_err());
    }

    #[test]
    fn bug027_gpu_only_leak_suppressed_totals_and_truncation() {
        use mpidbg_protocol::{GpuDeviceUsageWire, GpuMemorySampleWire, GpuSiteWire, HeapSiteWire};

        // 1. GPU-only leak must NOT report "no leaks detected".
        let mut gpu_only = s(0);
        gpu_only.finished = true;
        gpu_only.gpu_memory = Some(GpuMemorySampleWire {
            backend: "CUDA".into(),
            total_live_bytes: 4 << 20,
            total_peak_bytes: 4 << 20,
            devices: vec![GpuDeviceUsageWire {
                device_id: 0,
                live_bytes: 4 << 20,
                peak_bytes: 4 << 20,
                cum_alloc_bytes: 4 << 20,
                cum_free_bytes: 0,
                managed_live_bytes: 0,
                pinned_live_bytes: 0,
                allocs: 1,
                frees: 0,
            }],
            top_sites: vec![GpuSiteWire {
                device_id: 0,
                alloc_kind: "device".into(),
                location: "alloc_gpu_only (gpu.cu:12)".into(),
                call_chain: vec!["alloc_gpu_only (gpu.cu:12)".into()],
                live_bytes: 4 << 20,
                cum_bytes: 4 << 20,
                allocs: 1,
                frees: 0,
            }],
            total_sites: 30,
        });
        let rep = analyze_heap(vec![(0, gpu_only)], 1).unwrap();
        let txt = format_leak_report(&rep, &LeakReportOptions::default()).unwrap();
        assert!(!txt.contains("no leaks detected"), "{txt}");
        assert!(txt.contains("GPU memory still live: 4.0 MiB"), "{txt}");
        assert!(txt.contains("alloc_gpu_only (gpu.cu:12)"), "{txt}");
        assert!(txt.contains("truncated to top 24"), "{txt}");

        // 2. Suppressed site bytes must be excluded from headline totals, and CPU site truncation stated.
        let mut cpu = s(6 << 20);
        cpu.finished = true;
        cpu.total_sites = 40;
        cpu.top_sites = vec![
            HeapSiteWire {
                location: "suppressed_cache (a.c:10)".into(),
                call_chain: vec!["suppressed_cache (a.c:10)".into()],
                live_bytes: 4 << 20,
                cum_bytes: 4 << 20,
                allocs: 1,
                frees: 0,
            },
            HeapSiteWire {
                location: "real_leak (a.c:20)".into(),
                call_chain: vec!["real_leak (a.c:20)".into()],
                live_bytes: 2 << 20,
                cum_bytes: 2 << 20,
                allocs: 1,
                frees: 0,
            },
        ];
        let rep2 = analyze_heap(vec![(0, cpu)], 1).unwrap();
        let mut supp = HeapSuppressionList::default();
        supp.load_from_arg("LEAK:alloc:suppressed_cache").unwrap();
        let opts = LeakReportOptions {
            suppressions: supp,
            ..Default::default()
        };
        let txt2 = format_leak_report(&rep2, &opts).unwrap();
        assert!(
            txt2.contains("total still live: 2.0 MiB (4.0 MiB suppressed excluded)"),
            "{txt2}"
        );
        assert!(txt2.contains("truncated to top 24"), "{txt2}");
        assert!(txt2.contains("40 unique sites recorded"), "{txt2}");
        assert!(txt2.contains("real_leak (a.c:20)"), "{txt2}");
        assert!(!txt2.contains("suppressed_cache"), "{txt2}");
    }
}
