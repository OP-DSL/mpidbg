//! In-network equivalence-class aggregator (`(AggregatedPayload, RankSet)`).
//!
//! Collapses identical responses, stop events, ACKs, and stdout lines across
//! arbitrary subtrees into a compact list of unique payloads paired with `RoaringBitmap`
//! rank sets.

use mpidbg_protocol::{AggregatedPayload, RankSet};
use std::collections::HashMap;

#[derive(Debug, Default, Clone)]
pub struct EquivalenceAggregator {
    index_by_payload: HashMap<AggregatedPayload, usize>,
    /// `VarStats` buckets are *combined* (Welford merge) per expression, not equivalence-collapsed.
    stats_index_by_expr: HashMap<String, usize>,
    buckets: Vec<(RankSet, AggregatedPayload)>,
    covered_ranks: RankSet,
}

impl EquivalenceAggregator {
    pub fn new() -> Self {
        Self::default()
    }

    /// Merges a `(ranks, payload)` contribution into its matching equivalence class.
    pub fn insert(&mut self, ranks: RankSet, payload: AggregatedPayload) {
        if ranks.is_empty() {
            return;
        }
        self.covered_ranks.union_assign(&ranks);
        if let AggregatedPayload::VarStats(w) = &payload {
            if let Some(&idx) = self.stats_index_by_expr.get(&w.expr) {
                self.buckets[idx].0.union_assign(&ranks);
                if let AggregatedPayload::VarStats(acc) = &mut self.buckets[idx].1 {
                    crate::var_stats::merge(acc, w);
                }
            } else {
                let idx = self.buckets.len();
                self.stats_index_by_expr.insert(w.expr.clone(), idx);
                self.buckets.push((ranks, payload));
            }
            return;
        }
        if let Some(&idx) = self.index_by_payload.get(&payload) {
            self.buckets[idx].0.union_assign(&ranks);
        } else {
            let idx = self.buckets.len();
            self.index_by_payload.insert(payload.clone(), idx);
            self.buckets.push((ranks, payload));
        }
    }

    pub fn extend<I>(&mut self, iter: I)
    where
        I: IntoIterator<Item = (RankSet, AggregatedPayload)>,
    {
        for (ranks, payload) in iter {
            self.insert(ranks, payload);
        }
    }

    pub fn covered_ranks(&self) -> &RankSet {
        &self.covered_ranks
    }

    pub fn is_complete_for(&self, expected: &RankSet) -> bool {
        expected.difference(&self.covered_ranks).is_empty()
    }

    pub fn is_empty(&self) -> bool {
        self.buckets.is_empty()
    }

    pub fn len_buckets(&self) -> usize {
        self.buckets.len()
    }

    /// Attributes any `expected` ranks that failed to reply (due to timeout or node crash)
    /// to an explicit `NodeDisconnected` / `Error` bucket so callers never hang silently.
    pub fn fill_missing_disconnected(&mut self, expected: &RankSet, reason: &str) {
        let missing = expected - &self.covered_ranks;
        if !missing.is_empty() {
            self.insert(
                missing,
                AggregatedPayload::NodeDisconnected {
                    reason: reason.to_string(),
                },
            );
        }
    }

    pub fn into_buckets(mut self) -> Vec<(RankSet, AggregatedPayload)> {
        // Sort deterministically by lowest rank in each equivalence class (indices are not used
        // after this point, so reordering cannot desynchronize `stats_index_by_expr`).
        self.buckets
            .sort_by_key(|(rs, _)| rs.iter().next().unwrap_or(u32::MAX));
        self.buckets
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format_rank_ranges;

    #[test]
    fn combines_var_stats_across_subtrees_into_one_bucket() {
        let mut child_a = EquivalenceAggregator::new();
        let mut child_b = EquivalenceAggregator::new();
        for r in 0..8u32 {
            let v = if r == 5 {
                "nan".to_string()
            } else {
                format!("{r}")
            };
            let leaf = crate::var_stats::leaf_from_value("x", r, &v, 8, 8);
            let target = if r < 4 { &mut child_a } else { &mut child_b };
            target.insert(RankSet::singleton(r), AggregatedPayload::VarStats(leaf));
        }
        // Parent level merges the children's already-reduced buckets.
        let mut root = EquivalenceAggregator::new();
        root.extend(child_a.into_buckets());
        root.extend(child_b.into_buckets());
        let buckets = root.into_buckets();
        assert_eq!(buckets.len(), 1);
        assert_eq!(format_rank_ranges(&buckets[0].0), "[0-7]");
        let AggregatedPayload::VarStats(w) = &buckets[0].1 else {
            panic!("expected VarStats");
        };
        let s = crate::var_stats::summarize(w);
        assert_eq!(s.count, 7);
        assert_eq!(format_rank_ranges(&s.nan), "[5]");
        assert_eq!(s.max, Some((7.0, 7)));
    }

    #[test]
    fn merges_identical_payloads_across_subtrees() {
        let mut agg = EquivalenceAggregator::new();
        agg.insert(
            RankSet::from_range(0, 3),
            AggregatedPayload::EvalResult {
                expr: "iter".into(),
                value: "42".into(),
            },
        );
        agg.insert(
            RankSet::singleton(4),
            AggregatedPayload::EvalResult {
                expr: "iter".into(),
                value: "NaN".into(),
            },
        );
        agg.insert(
            RankSet::from_range(5, 7),
            AggregatedPayload::EvalResult {
                expr: "iter".into(),
                value: "42".into(),
            },
        );

        let expected = RankSet::from_range(0, 7);
        assert!(agg.is_complete_for(&expected));

        let buckets = agg.into_buckets();
        assert_eq!(buckets.len(), 2);
        assert_eq!(format_rank_ranges(&buckets[0].0), "[0-3, 5-7]");
        assert_eq!(format_rank_ranges(&buckets[1].0), "[4]");
    }
}
