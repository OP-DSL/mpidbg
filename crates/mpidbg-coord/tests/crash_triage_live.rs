//! End-to-end live integration test on `cl` for `WI-007`:
//! - 8-rank 2-node Slurm launch of `rank_segfault 5` (`euclid`, `hajos`) with `libmpidbg_crash_guard.so`
//! - Verifies zero `core*` files written to `/home`, rank 5 held at exact faulting PC/line
//!   (`compute_flux_cell` at `rank_segfault.c:9`), surviving ranks `[0-4, 6-7]` paused before
//!   Slurm tears down the job, `$faulting == [5]` auto-focused, and local variable `safe_val`
//!   inspectable inside the faulting frame!
//! - Also verifies `MPI_Abort(MPI_COMM_WORLD, 42)` interception on rank 2 of 4 ranks.

#![cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]

mod common;

use mpidbg_coord::{locate_daemon_binary, SessionController, SessionEvent, TreeConfig};
use mpidbg_core::format_rank_ranges;
use mpidbg_protocol::{AggregatedPayload, RankSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn count_core_files(dir: &Path) -> usize {
    let Ok(rd) = fs::read_dir(dir) else {
        return 0;
    };
    rd.flatten()
        .filter(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            name == "core" || name.starts_with("core.")
        })
        .count()
}

#[tokio::test]
async fn triages_multinode_rank5_sigsegv_and_mpi_abort_without_core_storms() {
    let root = repo_root();
    let st = Command::new("make")
        .current_dir(root.join("tests/mpi_fixtures"))
        .status()
        .expect("make mpi_fixtures");
    assert!(st.success());
    let segfault_bin = root.join("tests/mpi_fixtures/bin/rank_segfault");

    let daemon_bin = locate_daemon_binary();
    assert!(
        daemon_bin.is_file(),
        "Expected mpidbg-daemon at {}, run `cargo build --bins` first",
        daemon_bin.display()
    );
    let crash_so = daemon_bin.with_file_name("libmpidbg_crash_guard.so");
    assert!(
        crash_so.is_file(),
        "Expected libmpidbg_crash_guard.so alongside mpidbg-daemon at {}",
        crash_so.display()
    );

    let cwd = std::env::current_dir().unwrap();
    let cores_before_root = count_core_files(&root);
    let cores_before_cwd = count_core_files(&cwd);

    let all_8 = RankSet::from_range(0, 7);
    let srun_exists = Path::new("/usr/bin/srun").is_file();

    let launch_argv: Vec<String> = if srun_exists {
        let mut v = vec![
            "srun".into(),
            "-p".into(),
            common::multinode_partition(),
            "-N".into(),
            // MPIDBG_TEST_NODES=1 runs the triage on a single node (e.g. queue-starved sites)
            std::env::var("MPIDBG_TEST_NODES").unwrap_or_else(|_| "2".into()),
            "-n".into(),
            "8".into(),
            "-t".into(),
            "00:02:00".into(),
        ];
        if std::env::var_os("SLURM_JOB_ID").is_some() {
            v.insert(1, "--overlap".into());
            v.insert(2, "--cpu-bind=none".into());
            v.insert(3, "--overcommit".into());
            if std::env::var("MPIDBG_TEST_NODES").ok().as_deref() == Some("1") {
                for (k, f) in common::nested_single_node_extra().into_iter().enumerate() {
                    v.insert(4 + k, f);
                }
            }
        }
        v.push(segfault_bin.to_string_lossy().into_owned());
        v.push("5".into());
        v
    } else {
        vec![
            "mpirun".into(),
            "--oversubscribe".into(),
            "-np".into(),
            "8".into(),
            segfault_bin.to_string_lossy().into_owned(),
            "5".into(),
        ]
    };

    let session =
        SessionController::launch_wrapped(&launch_argv, &daemon_bin, &[], TreeConfig::default())
            .await
            .expect("launch_wrapped rank_segfault 5");

    let mut ev_rx = session.subscribe_events();

    // Resume all 8 ranks WITHOUT GDB attached — native execution speed under `libmpidbg_crash_guard.so`!
    session.continue_ranks(&all_8).await;

    // Wait until rank 5 faults AND `SessionController` auto-pauses surviving ranks `[0-4, 6-7]`!
    let wait_deadline = tokio::time::Instant::now() + Duration::from_secs(15);
    let mut saw_fault_autofocus = false;
    loop {
        while let Ok(ev) = ev_rx.try_recv() {
            if let SessionEvent::FaultAutoFocused {
                faulting,
                signal_name,
            } = ev
            {
                assert_eq!(faulting, RankSet::singleton(5));
                assert_eq!(signal_name, "SIGSEGV");
                saw_fault_autofocus = true;
            }
        }
        let all_paused_and_focused = session.with_psets(|ps| {
            ps.faulting() == &RankSet::singleton(5)
                && ps.focused().0 == "$faulting"
                && ps.focused().1 == &RankSet::singleton(5)
                && ps.stopped() == &all_8
        });
        if all_paused_and_focused && saw_fault_autofocus {
            break;
        }
        assert!(
            tokio::time::Instant::now() < wait_deadline,
            "Timed out waiting for rank 5 SIGSEGV triage & survivor freeze: stopped={:?}, faulting={:?}, exited={:?}",
            session.with_psets(|ps| ps.stopped().clone()).0,
            session.with_psets(|ps| ps.faulting().clone()).0,
            session.exited_ranks().0
        );
        tokio::time::sleep(Duration::from_millis(40)).await;
    }

    // 1. Verify zero core files were written to `/home`
    assert_eq!(
        count_core_files(&root),
        cores_before_root,
        "Zero core files in repo root"
    );
    assert_eq!(
        count_core_files(&cwd),
        cores_before_cwd,
        "Zero core files in cwd"
    );

    // 2. Verify rank 5 is held at the exact faulting PC/line (`compute_flux_cell` at `rank_segfault.c:9`)
    let frames_map = session.latest_frames();
    let r5_top = frames_map.get(&5).expect("rank 5 top_frame recorded");
    assert_eq!(r5_top.func, "compute_flux_cell");
    assert_eq!(r5_top.file.as_deref(), Some("rank_segfault.c"));
    assert_eq!(r5_top.line, Some(9));

    let stree = session.fetch_parallel_stack_tree(&all_8, 16).await;
    println!(
        "=== 2-Node Crash Triage Stack Tree ($faulting = {}) ===\n{}",
        format_rank_ranges(&RankSet::singleton(5)),
        stree.render_ascii()
    );
    let flux_node = stree
        .nodes()
        .iter()
        .find(|n| n.key.func == "compute_flux_cell")
        .expect("compute_flux_cell visible in ParallelStackTree");
    assert_eq!(flux_node.ranks, RankSet::singleton(5));
    assert!(
        flux_node.lines.contains(&9),
        "Expected line 9 in compute_flux_cell lines: {:?}",
        flux_node.lines
    );

    // 3. Verify live local variable evaluation inside rank 5's faulting frame (`safe_val = (5+1)*3.14 = 18.84`)
    let eval_buckets = session
        .evaluate_expr(&RankSet::singleton(5), "safe_val")
        .await;
    assert_eq!(eval_buckets.len(), 1);
    match &eval_buckets[0].1 {
        AggregatedPayload::EvalResult { value, .. } => {
            let parsed: f64 = value.parse().expect("parse safe_val float");
            assert!(
                (parsed - 18.84).abs() < 1e-6,
                "Expected safe_val == 18.84 in rank 5 faulting frame, got {parsed}"
            );
        }
        other => panic!("Expected EvalResult for safe_val, got {other:?}"),
    }

    session
        .shutdown(mpidbg_coord::ShutdownMode::Terminate)
        .await;

    // 4. Also verify `MPI_Abort(MPI_COMM_WORLD, 42)` interception on rank 2 of 4 ranks!
    let tmp_dir = std::env::temp_dir().join(format!("mpidbg_abort_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).unwrap();
    let abort_src = tmp_dir.join("mpi_abort_rank2.c");
    let abort_bin = tmp_dir.join("mpi_abort_rank2");
    fs::write(
        &abort_src,
        r#"#include <mpi.h>
#include <unistd.h>
static void trigger_domain_abort(int bad_cell) {
    if (bad_cell == 2) {
        MPI_Abort(MPI_COMM_WORLD, 42);
    }
}
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Barrier(MPI_COMM_WORLD);
    trigger_domain_abort(rank);
    MPI_Barrier(MPI_COMM_WORLD);
    MPI_Finalize();
    return 0;
}
"#,
    )
    .unwrap();
    // HPE Cray PE refuses `mpicc` ("use cc/CC/ftn"): its `cc` driver links cray-mpich itself.
    let mpi_cc = if std::env::var_os("CRAYPE_VERSION").is_some() {
        "cc"
    } else {
        "mpicc"
    };
    let cc_st = Command::new(mpi_cc)
        .args([
            "-g",
            "-O0",
            "-fno-omit-frame-pointer",
            abort_src.to_str().unwrap(),
            "-o",
            abort_bin.to_str().unwrap(),
        ])
        .status()
        .expect("mpicc mpi_abort_rank2");
    assert!(cc_st.success());

    let abort_argv = common::single_node_launch(4, &[abort_bin.to_string_lossy().into_owned()]);
    let all_4 = RankSet::from_range(0, 3);
    let abort_sess =
        SessionController::launch_wrapped(&abort_argv, &daemon_bin, &[], TreeConfig::default())
            .await
            .expect("launch_wrapped mpi_abort_rank2");
    abort_sess.continue_ranks(&all_4).await;

    let abort_deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    loop {
        let ok = abort_sess.with_psets(|ps| {
            ps.faulting() == &RankSet::singleton(2)
                && ps.focused().0 == "$faulting"
                && ps.stopped() == &all_4
        });
        if ok {
            break;
        }
        assert!(
            tokio::time::Instant::now() < abort_deadline,
            "Timed out waiting for MPI_Abort interception on rank 2"
        );
        tokio::time::sleep(Duration::from_millis(40)).await;
    }
    let abort_frames = abort_sess.latest_frames();
    assert_eq!(
        abort_frames.get(&2).map(|f| f.func.as_str()),
        Some("trigger_domain_abort")
    );
    abort_sess
        .shutdown(mpidbg_coord::ShutdownMode::Terminate)
        .await;
    let _ = fs::remove_dir_all(&tmp_dir);
}
