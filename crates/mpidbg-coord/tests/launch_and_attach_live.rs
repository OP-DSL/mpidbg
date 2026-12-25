//! End-to-end live integration tests on `cl` for `WI-005`:
//! 1. `MPIR_Breakpoint` symbol inspection on `/usr/bin/srun`
//! 2. `mpidbg run -- mpirun -np 8 ./ring_c` (pre-main startup hold, breakpoint, eval, run-to-exit)
//! 3. `mpidbg run -- srun -p cpu -N 2 -n 8 ./ring_c` across 2 compute nodes (`MPIDBG_TEST_NODES=1` for one node)
//! 4. `mpidbg attach --job <SLURM_JOB_ID>` to an already-hung 8-rank 2-node `deadlock_p2p --divergent`
//!    Slurm job in `< 3 seconds` + Parallel Stack Tree inspection + clean detach leaving job alive!

#![cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]

mod common;

use mpidbg_coord::{
    find_mpir_breakpoint_symbol, locate_daemon_binary, SessionController, TreeConfig,
};
use mpidbg_core::format_rank_ranges;
use mpidbg_protocol::RankSet;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn ensure_fixtures_built(root: &Path) {
    let ring = root.join("tests/mpi_fixtures/bin/ring_c");
    let deadlock = root.join("tests/mpi_fixtures/bin/deadlock_p2p");
    if !ring.exists() || !deadlock.exists() {
        let st = Command::new("make")
            .current_dir(root.join("tests/mpi_fixtures"))
            .status()
            .expect("make mpi_fixtures");
        assert!(st.success(), "make mpi_fixtures failed");
    }
}

/// CPUs per node of the enclosing allocation (`SLURM_JOB_CPUS_PER_NODE`, e.g. `8(x2)`), if any.
fn enclosing_cpus_per_node() -> Option<u32> {
    std::env::var("SLURM_JOB_CPUS_PER_NODE")
        .ok()
        .and_then(|v| v.split(|c: char| !c.is_ascii_digit()).next()?.parse().ok())
}

/// Number of nodes for parts 2 and 3 (`MPIDBG_TEST_NODES`, default 2; `1` for single-node allocations).
fn test_nodes() -> u32 {
    std::env::var("MPIDBG_TEST_NODES")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|n| *n >= 1)
        .unwrap_or(2)
}

/// Attach budget for part 3 (BUG-016). The hung `deadlock_p2p` ranks busy-spin, so inside an allocation with fewer
/// than 2 spare CPUs per node over the ranks per node, the daemon step competes with them and Slurm starts it only
/// after ~3.2 s (0.3 s with spare CPUs): that measures Slurm step launch, not mpidbg. Use e.g.
/// `salloc -N 2 --ntasks-per-node=8` for the strict `< 3 s` check; starved
/// allocations get a 10 s budget.
fn attach_budget(nested: bool, ranks_per_node: u32) -> Duration {
    match enclosing_cpus_per_node() {
        Some(n) if nested && n < ranks_per_node + 2 => {
            println!(
                "NOTE: only {n} CPUs per node for {ranks_per_node} spinning ranks per node: attach budget relaxed to 10 s \
                 (give the allocation >= {} CPUs per node for the strict 3 s check)",
                ranks_per_node + 2
            );
            Duration::from_secs(10)
        }
        _ => Duration::from_secs(3),
    }
}

struct SlurmJobCancelGuard(u64);

impl Drop for SlurmJobCancelGuard {
    fn drop(&mut self) {
        let _ = Command::new("scancel").arg(self.0.to_string()).status();
    }
}

#[tokio::test]
async fn mpirun_and_multinode_srun_launch_plus_live_slurm_attach() {
    let root = repo_root();
    ensure_fixtures_built(&root);
    let daemon_bin = locate_daemon_binary();
    assert!(
        daemon_bin.is_file(),
        "Expected pre-built mpidbg-daemon binary at {}, run `cargo build --bins` first",
        daemon_bin.display()
    );

    // 0. Verify MPIR_Breakpoint inspection on Slurm `/usr/bin/srun` if present
    let srun_path = Path::new("/usr/bin/srun");
    if srun_path.is_file() {
        let sym = find_mpir_breakpoint_symbol(srun_path).expect("parse /usr/bin/srun ELF");
        assert!(sym.is_some(), "Expected MPIR_Breakpoint in /usr/bin/srun");
    }

    let ring_bin = root.join("tests/mpi_fixtures/bin/ring_c");
    let deadlock_bin = root.join("tests/mpi_fixtures/bin/deadlock_p2p");
    let all_8 = RankSet::from_range(0, 7);
    let nodes = test_nodes();

    // =========================================================================
    // 1. Wrapper Launch with `mpirun -np 8 ./ring_c`
    // =========================================================================
    // (`mpirun` on Open MPI sites; single-node `srun` on Slurm-only Cray EX sites)
    let mpirun_argv = common::single_node_launch(8, &[ring_bin.to_string_lossy().into_owned()]);

    let session_mpi =
        SessionController::launch_wrapped(&mpirun_argv, &daemon_bin, &[], TreeConfig::default())
            .await
            .expect("launch_wrapped mpirun -np 8 ring_c");

    // All 8 ranks must be held stopped BEFORE user MPI code runs!
    session_mpi.with_psets(|ps| {
        assert_eq!(ps.stopped(), &all_8, "All 8 mpirun ranks held at startup");
    });

    let mut ev_rx = session_mpi.subscribe_events();

    // Plant breakpoint at `main`, continue -> all 8 ranks hit `main`!
    let (bk_id, bk_buckets) = session_mpi
        .insert_breakpoint(&all_8, "main", None, false)
        .await;
    for (_, p) in &bk_buckets {
        assert!(
            matches!(p, mpidbg_protocol::AggregatedPayload::BreakInserted { .. }),
            "Expected BreakInserted, got {p:?}"
        );
    }
    assert_eq!(bk_id, 1);
    session_mpi.continue_ranks(&all_8).await;
    session_mpi
        .wait_until_all_stopped_or_exited(Duration::from_secs(15))
        .await
        .expect("all 8 ranks hit main breakpoint");
    session_mpi.with_psets(|ps| {
        assert_eq!(ps.stopped(), &all_8);
    });

    // Delete breakpoint, continue -> all 8 ranks finish MPI ring and exit cleanly!
    session_mpi.delete_breakpoint(&all_8, bk_id).await;
    session_mpi.continue_ranks(&all_8).await;
    session_mpi
        .wait_until_all_stopped_or_exited(Duration::from_secs(15))
        .await
        .expect("all 8 ranks run to normal completion");
    let _ = &mut ev_rx;
    assert_eq!(session_mpi.exited_ranks(), all_8);
    session_mpi
        .shutdown(mpidbg_coord::ShutdownMode::Detach)
        .await;

    // Only run multi-node Slurm tests when `sbatch` & `srun` are available on the cluster
    if !srun_path.is_file() {
        return;
    }

    // =========================================================================
    // 2. Multi-Node Wrapper Launch with `srun -p cpu -N 2 -n 8 ./ring_c`
    // =========================================================================
    // (inside an allocation this becomes a nested `--overlap` step of the enclosing job)
    let mut srun_argv = common::srun_prefix(&common::multinode_partition(), nodes, 8);
    srun_argv.push(ring_bin.to_string_lossy().into_owned());

    let session_srun =
        SessionController::launch_wrapped(&srun_argv, &daemon_bin, &[], TreeConfig::default())
            .await
            .expect("launch_wrapped srun -N 2 -n 8 ring_c");

    // Verify 2 distinct compute-node daemons (`euclid`, `hajos`) connected and held all 8 ranks!
    assert_eq!(
        session_srun.coordinator().registered_nodes().len(),
        nodes as usize,
        "Expected 1 elected mpidbg-daemon per compute node across {nodes} node(s)"
    );
    session_srun.with_psets(|ps| {
        assert_eq!(ps.stopped(), &all_8, "All 8 srun ranks held at startup");
    });

    // Plant breakpoint at `main`, continue -> all 8 ranks hit `main`, then delete & finish!
    let (sbk, _) = session_srun
        .insert_breakpoint(&all_8, "main", None, false)
        .await;
    session_srun.continue_ranks(&all_8).await;
    session_srun
        .wait_until_all_stopped_or_exited(Duration::from_secs(15))
        .await
        .expect("srun 8 ranks hit main");
    session_srun.delete_breakpoint(&all_8, sbk).await;
    session_srun.continue_ranks(&all_8).await;
    session_srun
        .wait_until_all_stopped_or_exited(Duration::from_secs(15))
        .await
        .expect("srun 8 ranks completed ring_c");
    assert_eq!(session_srun.exited_ranks(), all_8);
    session_srun
        .shutdown(mpidbg_coord::ShutdownMode::Detach)
        .await;

    // =========================================================================
    // 3. Live Slurm Job Attach (`mpidbg attach --job <ID>`) in < 3 seconds!
    // =========================================================================
    // Outside an allocation: submit the hung job with `sbatch`. Inside one (batch runs on queue-
    // starved sites such as komondor), run it as a nested 2-node step of the enclosing job and
    // attach to that job instead of queueing a second allocation.
    let enclosing_job: Option<u64> = std::env::var("SLURM_JOB_ID")
        .ok()
        .and_then(|v| v.parse().ok());
    let mut nested_step: Option<std::process::Child> = None;
    let mut _job_guard: Option<SlurmJobCancelGuard> = None;
    let job_id: u64 = if let Some(jid) = enclosing_job {
        let mut argv = common::srun_prefix(&common::multinode_partition(), nodes, 8);
        argv.extend([
            deadlock_bin.to_string_lossy().into_owned(),
            "--divergent".into(),
            "--timeout".into(),
            "45".into(),
        ]);
        nested_step = Some(
            Command::new(&argv[0])
                .args(&argv[1..])
                .spawn()
                .expect("spawn nested deadlock_p2p step"),
        );
        jid
    } else {
        let wrap_cmd = format!(
            "srun -n 8 {} --divergent --timeout 45",
            deadlock_bin.display()
        );
        let partition = common::multinode_partition();
        let sbatch_out = Command::new("sbatch")
            .args([
                "--parsable",
                "-p",
                partition.as_str(),
                "-N",
                nodes.to_string().as_str(),
                "-n",
                "8",
                "-t",
                "00:02:00",
                "--wrap",
                &wrap_cmd,
            ])
            .output()
            .expect("sbatch deadlock_p2p");
        assert!(sbatch_out.status.success(), "sbatch failed");
        let id: u64 = String::from_utf8_lossy(&sbatch_out.stdout)
            .trim()
            .split(';')
            .next()
            .unwrap()
            .parse()
            .expect("parse sbatch job_id");
        _job_guard = Some(SlurmJobCancelGuard(id));
        id
    };

    // Wait for Slurm job to transition to RUNNING and enter MPI_Allreduce / divergent_boundary_loop
    for _ in 0..30 {
        let sq = Command::new("squeue")
            .args(["-h", "-j", &job_id.to_string(), "-o", "%T"])
            .output()
            .unwrap();
        if String::from_utf8_lossy(&sq.stdout).trim() == "RUNNING" {
            break;
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    // Give srun step 2.0s to pass MPI_Init + MPI_Barrier across euclid & hajos
    tokio::time::sleep(Duration::from_millis(2000)).await;

    let budget = attach_budget(enclosing_job.is_some(), 8_u32.div_ceil(nodes));
    let t_attach = Instant::now();
    let attached = SessionController::attach_slurm_job(job_id, &daemon_bin, TreeConfig::default())
        .await
        .expect("attach_slurm_job across 2 compute nodes");
    let attach_elapsed = t_attach.elapsed();
    println!("Live {nodes}-node 8-rank Slurm attach completed in {attach_elapsed:?}");
    assert!(
        attach_elapsed < budget,
        "Expected live Slurm attach < {budget:?}, took {attach_elapsed:?}"
    );
    attached.with_psets(|ps| {
        assert_eq!(ps.stopped(), &all_8, "All 8 attached ranks paused");
    });

    // Fetch Parallel Stack Tree across the 2 compute nodes!
    let tree = attached.fetch_parallel_stack_tree(&all_8, 32).await;
    println!(
        "=== Attached 2-Node Parallel Stack Tree ===\n{}",
        tree.render_ascii()
    );
    let outlier = tree
        .nodes()
        .iter()
        .find(|n| n.key.func == "divergent_boundary_loop")
        .expect("divergent_boundary_loop visible in attached stack tree");
    assert_eq!(format_rank_ranges(&outlier.ranks), "[7]");

    // Clean detach (`detach_cleanly = true`) must leave the Slurm job RUNNING!
    attached.shutdown(mpidbg_coord::ShutdownMode::Detach).await;
    tokio::time::sleep(Duration::from_millis(400)).await;
    if let Some(mut step) = nested_step {
        assert!(
            step.try_wait().expect("poll nested step").is_none(),
            "Expected nested deadlock step to keep running after clean detach"
        );
        let _ = step.kill();
        let _ = step.wait();
    } else {
        let sq_after = Command::new("squeue")
            .args(["-h", "-j", &job_id.to_string(), "-o", "%T"])
            .output()
            .unwrap();
        assert_eq!(
            String::from_utf8_lossy(&sq_after.stdout).trim(),
            "RUNNING",
            "Expected Slurm job {job_id} to remain RUNNING after clean detach"
        );
    }
}
