//! Head/login coordinator: WLM bootstrap, K-ary overlay tree root, and session state.

pub mod command_engine;
pub mod comms;
pub mod difftrace;
pub mod memory;
pub mod offline;
pub mod queues;
pub mod raise;
pub mod scheduler;
pub mod session;
pub mod tree;

pub use command_engine::{
    fetch_collapsed_locals, format_eval_buckets, parse_debug_command, resolve_source_context,
    split_command_words, CollapsedVar, CommandEngine, CommandOutcome, DebugCommand, ScopedCommand,
    SourceContext, StartAt, WhyDivergedReport,
};
pub use scheduler::SchedulerJobInfo;
pub use session::{
    find_mpir_breakpoint_symbol, locate_daemon_binary, query_slurm_job_nodes,
    rewrite_launch_command, rewrite_launch_command_with, LaunchOptions, RewrittenLaunch,
    SessionController, SessionEvent, ShutdownMode,
};
pub use tree::{
    LocalCommandHandler, TreeConfig, TreeCoordinator, TreeNodeAgent, DEFAULT_TREE_FANOUT,
};

/// Resolves a cluster node or login hostname (e.g. `SLURMD_NODENAME` or `hostname`)
/// to its primary non-loopback IPv4 fabric address, falling back to `127.0.0.1`.
pub fn resolve_cluster_host_ip(hostname: &str) -> String {
    use std::net::ToSocketAddrs;
    if let Ok(mut addrs) = (hostname, 0u16).to_socket_addrs() {
        if let Some(a) = addrs.find(|a| a.is_ipv4() && !a.ip().is_loopback()) {
            return a.ip().to_string();
        }
    }
    "127.0.0.1".to_string()
}
