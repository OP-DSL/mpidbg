//! Cluster-portable launch helpers shared by the live integration tests.
//!
//! - `cl` (Open MPI 5): single-node runs use `mpirun --mca plm isolated` on the current host.
//! - HPE Cray EX / Slurm-only sites (e.g. `komondor`, cray-mpich, no `mpirun`): single-node runs
//!   use `srun -N 1` (with `--overlap` when already inside an allocation).
//!
//! Partitions: `MPIDBG_TEST_PARTITION` (multi-node, default `cpu`) and
//! `MPIDBG_TEST_PARTITION_1N` (single-node, defaults to `MPIDBG_TEST_PARTITION`).
#![allow(dead_code)]

use std::path::Path;

pub fn in_path(prog: &str) -> bool {
    std::env::var_os("PATH")
        .map(|p| std::env::split_paths(&p).any(|d| d.join(prog).is_file()))
        .unwrap_or(false)
}

pub fn has_mpirun() -> bool {
    in_path("mpirun")
}

pub fn has_srun() -> bool {
    Path::new("/usr/bin/srun").is_file() || in_path("srun")
}

pub fn multinode_partition() -> String {
    std::env::var("MPIDBG_TEST_PARTITION").unwrap_or_else(|_| "cpu".into())
}

pub fn singlenode_partition() -> String {
    std::env::var("MPIDBG_TEST_PARTITION_1N").unwrap_or_else(|_| multinode_partition())
}

/// `srun` prefix for a bounded test step (adds `--overlap` inside an existing allocation).
pub fn srun_prefix(partition: &str, nodes: u32, ntasks: u32) -> Vec<String> {
    let mut v: Vec<String> = vec!["srun".into()];
    if std::env::var_os("SLURM_JOB_ID").is_some() {
        // Nested steps inherit the outer step's CPU binding (rejected by newer Slurm otherwise).
        v.push("--overlap".into());
        v.push("--cpu-bind=none".into());
        // The enclosing allocation may hold fewer CPUs than test ranks (e.g. `-n 1 -c 16`).
        v.push("--overcommit".into());
        if nodes == 1 {
            v.extend(nested_single_node_extra());
        }
    } else {
        v.extend(["-p".into(), partition.to_string()]);
    }
    v.extend([
        "-N".into(),
        nodes.to_string(),
        "-n".into(),
        ntasks.to_string(),
        "-t".into(),
        "00:02:00".into(),
    ]);
    v
}

/// Site-specific flags for nested single-node steps, e.g. ARCHER2 Slingshot needs
/// `--network=single_node_vni` or overcommitted cray-mpich steps hang in `MPI_Init`.
pub fn nested_single_node_extra() -> Vec<String> {
    std::env::var("MPIDBG_NESTED_SRUN_1N_EXTRA")
        .map(|v| v.split_whitespace().map(String::from).collect())
        .unwrap_or_default()
}

/// Single-node `np`-rank launch line for `prog_and_args`, preferring `mpirun` when installed.
pub fn single_node_launch(np: u32, prog_and_args: &[String]) -> Vec<String> {
    let mut v: Vec<String> = if has_mpirun() {
        [
            "mpirun",
            "--mca",
            "ras",
            "^slurm",
            "--mca",
            "plm",
            "isolated",
            "--oversubscribe",
            "-np",
        ]
        .iter()
        .map(|s| s.to_string())
        .chain([np.to_string()])
        .collect()
    } else {
        srun_prefix(&singlenode_partition(), 1, np)
    };
    v.extend_from_slice(prog_and_args);
    v
}
