//! Cross-Process Comparison model (`WI-025`): per-rank values of one variable, a histogram over
//! bins, and the rank sets behind each row so a selection can focus them.

use mpidbg_core::{format_rank_ranges, parse_gdb_numeric, ParsedValue};
use mpidbg_protocol::{RankId, RankSet};

/// Histogram bins shown (equal-width) when the variable has more distinct finite values.
pub const MAX_BINS: usize = 12;
/// Per-rank table rows kept; larger jobs only get the histogram.
pub const MAX_TABLE_ROWS: usize = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompareMode {
    Histogram,
    Table,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompareSort {
    Rank,
    Value,
}

#[derive(Debug, Clone)]
pub struct CompareBin {
    pub label: String,
    pub ranks: RankSet,
    /// Marks NaN/Inf/non-numeric bins so the UI can colour them.
    pub special: bool,
}

#[derive(Debug, Clone)]
pub struct CompareRow {
    pub rank: RankId,
    pub text: String,
    pub num: Option<f64>,
    pub special: bool,
}

#[derive(Debug, Clone)]
pub struct CompareView {
    pub name: String,
    pub var_type: Option<String>,
    pub bins: Vec<CompareBin>,
    /// Sorted per the current `sort`; empty when the job exceeds `MAX_TABLE_ROWS`.
    pub rows: Vec<CompareRow>,
    pub total_ranks: u64,
    pub mode: CompareMode,
    pub sort: CompareSort,
    pub selected: usize,
    pub scroll: usize,
}

fn fmt_num(v: f64) -> String {
    if v == v.trunc() && v.abs() < 1e15 {
        format!("{v:.0}")
    } else {
        format!("{v:.4e}")
    }
}

impl CompareView {
    /// Builds the view from value buckets (`(ranks, printed value)`), the form the engine returns.
    pub fn build(name: &str, var_type: Option<String>, buckets: &[(RankSet, String)]) -> Self {
        let mut finite: Vec<(f64, &RankSet)> = Vec::new();
        let mut bins: Vec<CompareBin> = Vec::new();
        let mut all = RankSet::empty();
        for (rs, text) in buckets {
            all = &all | rs;
            match parse_gdb_numeric(text) {
                ParsedValue::Finite(v) => finite.push((v, rs)),
                ParsedValue::Nan | ParsedValue::Inf | ParsedValue::NonNumeric => {
                    bins.push(CompareBin {
                        label: text.clone(),
                        ranks: rs.clone(),
                        special: true,
                    })
                }
            }
        }
        finite.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut numeric_bins: Vec<CompareBin> = Vec::new();
        let mut distinct: Vec<f64> = finite.iter().map(|f| f.0).collect();
        distinct.dedup();
        if distinct.len() <= MAX_BINS {
            for v in distinct {
                let mut ranks = RankSet::empty();
                for (x, rs) in &finite {
                    if *x == v {
                        ranks = &ranks | rs;
                    }
                }
                numeric_bins.push(CompareBin {
                    label: fmt_num(v),
                    ranks,
                    special: false,
                });
            }
        } else {
            let (lo, hi) = (finite[0].0, finite[finite.len() - 1].0);
            let width = (hi - lo) / MAX_BINS as f64;
            let mut sets = vec![RankSet::empty(); MAX_BINS];
            for (x, rs) in &finite {
                let i = (((x - lo) / width) as usize).min(MAX_BINS - 1);
                sets[i] = &sets[i] | rs;
            }
            for (i, ranks) in sets.into_iter().enumerate() {
                if ranks.is_empty() {
                    continue;
                }
                let a = lo + width * i as f64;
                numeric_bins.push(CompareBin {
                    label: format!("[{}, {})", fmt_num(a), fmt_num(a + width)),
                    ranks,
                    special: false,
                });
            }
        }
        numeric_bins.extend(bins);

        let mut rows = Vec::new();
        if all.len() as usize <= MAX_TABLE_ROWS {
            for (rs, text) in buckets {
                let (num, special) = match parse_gdb_numeric(text) {
                    ParsedValue::Finite(v) => (Some(v), false),
                    _ => (None, true),
                };
                for rank in rs.iter() {
                    rows.push(CompareRow {
                        rank,
                        text: text.clone(),
                        num,
                        special,
                    });
                }
            }
        }
        let mut view = CompareView {
            name: name.to_string(),
            var_type,
            bins: numeric_bins,
            rows,
            total_ranks: all.len(),
            mode: CompareMode::Histogram,
            sort: CompareSort::Rank,
            selected: 0,
            scroll: 0,
        };
        view.resort();
        view
    }

    pub fn resort(&mut self) {
        match self.sort {
            CompareSort::Rank => self.rows.sort_by_key(|r| r.rank),
            CompareSort::Value => self.rows.sort_by(|a, b| match (a.num, b.num) {
                (Some(x), Some(y)) => x.total_cmp(&y).then(a.rank.cmp(&b.rank)),
                (Some(_), None) => std::cmp::Ordering::Less,
                (None, Some(_)) => std::cmp::Ordering::Greater,
                (None, None) => a.text.cmp(&b.text).then(a.rank.cmp(&b.rank)),
            }),
        }
    }

    pub fn len(&self) -> usize {
        match self.mode {
            CompareMode::Histogram => self.bins.len(),
            CompareMode::Table => self.rows.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Ranks behind the selected histogram bin or table row.
    pub fn selected_ranks(&self) -> RankSet {
        match self.mode {
            CompareMode::Histogram => self.bins.get(self.selected).map(|b| b.ranks.clone()),
            CompareMode::Table => self
                .rows
                .get(self.selected)
                .map(|r| RankSet::from_range(r.rank, r.rank)),
        }
        .unwrap_or_else(RankSet::empty)
    }

    pub fn selected_focus_command(&self) -> Option<String> {
        let rs = self.selected_ranks();
        (!rs.is_empty()).then(|| format!("focus {}", format_rank_ranges(&rs)))
    }

    pub fn select(&mut self, idx: usize) {
        self.selected = idx.min(self.len().saturating_sub(1));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rs(a: u32, b: u32) -> RankSet {
        RankSet::from_range(a, b)
    }

    #[test]
    fn few_distinct_values_get_one_bin_each_and_nan_is_flagged() {
        let b = vec![
            (rs(0, 6), "1.5".to_string()),
            (rs(7, 7), "nan(0x8000000000000)".to_string()),
            (rs(8, 15), "2.5".to_string()),
        ];
        let v = CompareView::build("res", None, &b);
        assert_eq!(v.total_ranks, 16);
        assert_eq!(v.bins.len(), 3);
        assert_eq!(v.bins[0].label, "1.5000e0");
        assert!(v.bins[2].special && v.bins[2].ranks.contains(7));
        assert_eq!(v.rows.len(), 16);
    }

    #[test]
    fn many_values_are_binned_and_sort_by_value_orders_rows() {
        let b: Vec<_> = (0..40u32)
            .map(|i| (rs(i, i), format!("{}", (39 - i) * 10)))
            .collect();
        let mut v = CompareView::build("x", Some("int".into()), &b);
        assert!(v.bins.len() <= MAX_BINS && v.bins.len() >= 2);
        let total: u64 = v.bins.iter().map(|b| b.ranks.len()).sum();
        assert_eq!(total, 40);
        v.sort = CompareSort::Value;
        v.resort();
        assert_eq!(v.rows[0].rank, 39); // value 0
        assert_eq!(v.rows[39].rank, 0); // value 390
        v.mode = CompareMode::Table;
        v.select(2);
        assert_eq!(v.selected_focus_command().unwrap(), "focus [37]");
    }
}
