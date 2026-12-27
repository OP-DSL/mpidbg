//! High-level distributed debug session controller (`SessionController`) shared by
//! the `gdb4hpc`-style CLI (`mpidbg-cli`), the `Ratatui` split-pane TUI (`mpidbg-tui`),
//! and automated integration tests.

use crate::resolve_cluster_host_ip;
use crate::tree::{TreeConfig, TreeCoordinator};
use anyhow::{bail, Context, Result};
use mpidbg_core::{ParallelStackTree, PsetRegistry};
use mpidbg_protocol::{
    encode_auth_token, AggregatedPayload, BreakKind, BreakSpec, DownstreamCmd, RankSet,
    StackFrameWire, StopReason, ThreadKind, ThreadScope, AUTH_TOKEN_ENV,
};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::env;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::{broadcast, watch};
use tokio::time::timeout;

mod attach;
mod controller;
mod launch_rewrite;

use controller::SessionSharedState;
use launch_rewrite::{
    abort_launch, discover_ranks_queue_aware, env_duration_secs, local_coord_hostname,
    STDERR_TAIL_LINES,
};

pub use attach::*;
pub use controller::*;
pub use launch_rewrite::*;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partial_sanitizer_reports_merge_into_complete_finding() {
        let rep = |loc: &str| mpidbg_protocol::SanitizerReportWire {
            tool: "AddressSanitizer".into(),
            kind: "heap-buffer-overflow".into(),
            location: loc.into(),
            summary: if loc.is_empty() {
                String::new()
            } else {
                "SUMMARY: x".into()
            },
            excerpt: String::new(),
        };
        let mut a = RankSet::from_range(0, 7);
        a.remove(1);
        a.remove(2);
        let mut g = vec![
            (a, rep("")),
            (RankSet::from_range(1, 2), rep("oob_write (m.c:23)")),
        ];
        merge_partial_sanitizer_reports(&mut g);
        assert_eq!(g.len(), 1);
        assert_eq!(g[0].0, RankSet::from_range(0, 7));
        assert_eq!(g[0].1.location, "oob_write (m.c:23)");

        // Same location, missing SUMMARY line (killed while writing the summary): also folds in.
        let mut partial_sum = rep("oob_write (m.c:23)");
        partial_sum.summary.clear();
        let mut g2 = vec![
            (RankSet::from_range(0, 2), partial_sum),
            (RankSet::from_range(3, 5), rep("oob_write (m.c:23)")),
        ];
        merge_partial_sanitizer_reports(&mut g2);
        assert_eq!(g2.len(), 1);
        assert_eq!(g2[0].0, RankSet::from_range(0, 5));
        assert_eq!(g2[0].1.summary, "SUMMARY: x");
    }

    #[test]
    fn parses_srun_queue_and_allocation_lines() {
        assert_eq!(
            parse_srun_alloc_line("srun: job 14891187 queued and waiting for resources"),
            Some(SrunAllocUpdate::Queued(14891187))
        );
        assert_eq!(
            parse_srun_alloc_line("srun: job 14891183 has been allocated resources"),
            Some(SrunAllocUpdate::Allocated(14891183))
        );
        assert_eq!(
            parse_srun_alloc_line("srun: error: Unable to allocate"),
            None
        );
        assert_eq!(parse_srun_alloc_line("rank 3: hello"), None);
        let mut st = SlurmAllocState::default();
        st.apply(SrunAllocUpdate::Queued(7));
        assert!(st.queued && !st.allocated && st.job_id == Some(7));
        st.apply(SrunAllocUpdate::Allocated(7));
        assert!(st.allocated);
    }

    #[test]
    fn rewrites_cray_ex_srun_with_separate_value_options() {
        let daemon = Path::new("/opt/mpidbg/mpidbg-daemon");
        let argv: Vec<String> = [
            "srun",
            "--overlap",
            "-C",
            "gpu",
            "--cpu-bind",
            "cores",
            "--hint",
            "nomultithread",
            "-m",
            "block:cyclic",
            "--mpi",
            "cray_shasta",
            "-n",
            "16",
            "./app",
            "-C",
            "x",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let rw = rewrite_launch_command(&argv, daemon, "10.0.0.1:9000", "s").unwrap();
        assert_eq!(rw.program, "srun");
        assert_eq!(rw.expected_ranks, Some(16));
        let shim = rw.args.iter().position(|a| a == "--rank-shim").unwrap();
        // Daemon shim is injected right before `./app`, and app args (`-C x`) stay after it.
        assert_eq!(rw.args[shim - 1], "/opt/mpidbg/mpidbg-daemon");
        assert_eq!(rw.args[shim - 2], "16");
        assert_eq!(&rw.args[rw.args.len() - 3..], ["./app", "-C", "x"]);

        let mpiexec: Vec<String> = ["mpiexec", "-genv", "OMP_NUM_THREADS", "4", "-n", "2", "./a"]
            .into_iter()
            .map(String::from)
            .collect();
        let rw = rewrite_launch_command(&mpiexec, daemon, "10.0.0.1:9000", "s").unwrap();
        assert_eq!(&rw.args[..4], ["-genv", "OMP_NUM_THREADS", "4", "-n"]);
        assert_eq!(rw.args.last().unwrap(), "./a");

        // Existing Slurm allocation targeted from a login node via space-separated `--jobid`.
        let srun_jobid: Vec<String> =
            ["srun", "--jobid", "123456", "--overlap", "-n", "4", "./app"]
                .into_iter()
                .map(String::from)
                .collect();
        let rw = rewrite_launch_command(&srun_jobid, daemon, "10.0.0.1:9000", "s").unwrap();
        assert_eq!(rw.program, "srun");
        assert_eq!(rw.expected_ranks, Some(4));
        let shim = rw.args.iter().position(|a| a == "--rank-shim").unwrap();
        assert_eq!(&rw.args[..5], ["--jobid", "123456", "--overlap", "-n", "4"]);
        assert_eq!(rw.args[shim - 1], "/opt/mpidbg/mpidbg-daemon");
        assert_eq!(rw.args.last().unwrap(), "./app");
    }

    #[test]
    fn rewrites_mpirun_srun_and_direct_commands_cleanly() {
        let daemon = Path::new("/opt/mpidbg/mpidbg-daemon");

        let mpirun_argv: Vec<String> = vec![
            "mpirun",
            "--mca",
            "ras",
            "^slurm",
            "--oversubscribe",
            "-np",
            "8",
            "./ring_c",
            "--iters",
            "5",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let rw = rewrite_launch_command(&mpirun_argv, daemon, "192.0.2.10:9000", "sid1").unwrap();
        assert_eq!(rw.program, "mpirun");
        assert_eq!(rw.expected_ranks, Some(8));
        assert_eq!(
            rw.args,
            vec![
                "--mca",
                "ras",
                "^slurm",
                "--oversubscribe",
                "-np",
                "8",
                "/opt/mpidbg/mpidbg-daemon",
                "--rank-shim",
                "--coord",
                "192.0.2.10:9000",
                "--session",
                "sid1",
                "--",
                "./ring_c",
                "--iters",
                "5"
            ]
        );

        let srun_argv: Vec<String> =
            vec!["srun", "-N", "2", "-n", "8", "-t", "00:02:00", "./ring_c"]
                .into_iter()
                .map(String::from)
                .collect();
        let rw_srun =
            rewrite_launch_command(&srun_argv, daemon, "192.0.2.11:9001", "sid2").unwrap();
        assert_eq!(rw_srun.program, "srun");
        assert_eq!(rw_srun.expected_ranks, Some(8));
        assert_eq!(rw_srun.args[6], "/opt/mpidbg/mpidbg-daemon");
        assert_eq!(rw_srun.args.last().unwrap(), "./ring_c");
    }
}
