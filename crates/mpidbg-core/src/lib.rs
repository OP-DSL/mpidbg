//! Core parallel reductions: Process Set algebra, Equivalence Aggregation,
//! Call-Path Prefix Tree, and Welford stats.

pub mod aggregator;
pub mod array;
pub mod deadlock;
pub mod provenance;
pub mod pset;
pub mod sanitizer;
pub mod stack_tree;
pub mod threads;
pub mod topology;
pub mod var_stats;

pub use aggregator::EquivalenceAggregator;
pub use deadlock::{
    analyze_deadlock, collective_history_mismatches, collective_site_mismatches, derive_unexpected,
    p2p_history_mismatches, wrong_round_matches, DeadlockReport, SiteMismatch, WaitEdge,
    ROUND_FINDING, SITE_FINDING,
};
pub use pset::{format_rank_ranges, split_thread_qualifier, PsetError, PsetRegistry};
pub use sanitizer::{parse_compute_sanitizer_log, parse_sanitizer_log};
pub use stack_tree::{
    find_innermost_user_frame, is_cpp_destructor_func, is_cpp_unwind_func, is_error_raise_func,
    is_system_or_mpi_file, is_system_or_mpi_func, is_user_frame, CallSiteKey, DivergenceBranch,
    DivergencePoint, ParallelStackTree, StackTreeNode, UnwindDestructorSite,
};
pub use threads::{classify_thread, group_label};
pub use topology::{build_topology, CartGrid, CommTopo, DimSel};
pub use var_stats::{
    from_buckets as stats_from_buckets, leaf_from_error, leaf_from_value, merge as merge_var_stats,
    parse_gdb_numeric, sparkline, summarize, ParsedValue, StatsSummary, DEFAULT_STATS_BINS,
};
