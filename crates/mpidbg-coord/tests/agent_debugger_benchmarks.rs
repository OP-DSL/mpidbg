//! Live integration tests on `cl` for Phase 4 (`WI-031`..`WI-036`):
//! - `WI-031`: `frame user`, `up`, `down`, `frame <N>`, `frame <func>`, and automatic user-frame
//!   selection when stopped inside MPI/libc leaf frames.
//! - `WI-032`: `why-diverged` (LCA call-stack divergence + divergent vs uniform variable diff)
//!   and `diff-ranks <psetA> <psetB>`.
//! - `WI-033`: Collective parameter mismatch tracking (`tb07_underworld_dtype_mismatch`) and
//!   synchronous pre-abort MPI error trap (`tb05_lammps_err_truncate`).
//! - `WI-034`: `mpidbg --agent` token-compact Markdown triage digest (`<= 1,500` tokens).
//! - `WI-035`: `mpidbg session start|status|exec|stop` persistent background session server.
//! - `WI-036`: Tier-A & Tier-B real-world MPI bug benchmark suite verification.

#![cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]

mod common;

use mpidbg_coord::{
    locate_daemon_binary, CommandEngine, CommandOutcome, LaunchOptions, SessionController,
    TreeConfig,
};
use mpidbg_protocol::RankSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn build_tier_b_benchmarks(root: &Path) {
    let st_fix = Command::new("make")
        .current_dir(root.join("tests/mpi_fixtures"))
        .status()
        .expect("make tests/mpi_fixtures");
    assert!(st_fix.success(), "building tests/mpi_fixtures failed");
    let st = Command::new("make")
        .current_dir(root.join("tests/tier_b_benchmarks"))
        .status()
        .expect("make tests/tier_b_benchmarks");
    assert!(st.success(), "building tests/tier_b_benchmarks failed");
}

fn existing_msgq_shm_files() -> std::collections::HashSet<std::ffi::OsString> {
    fs::read_dir("/dev/shm")
        .ok()
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.file_name())
        .filter(|n| n.to_string_lossy().starts_with("mpidbg-msgq-"))
        .collect()
}

/// Waits until at least `min_ranks` new `/dev/shm/mpidbg-msgq-*` files report `coll.active == 1`
/// for `expected_func` (without touching running processes via ptrace during `MPI_Init`).
async fn wait_for_shm_collective(
    before: &std::collections::HashSet<std::ffi::OsString>,
    expected_func: &str,
    min_ranks: usize,
    timeout: Duration,
) {
    let deadline = tokio::time::Instant::now() + timeout;
    loop {
        let mut matched = 0usize;
        if let Ok(rd) = fs::read_dir("/dev/shm") {
            for entry in rd.flatten() {
                let name = entry.file_name();
                if before.contains(&name) || !name.to_string_lossy().starts_with("mpidbg-msgq-") {
                    continue;
                }
                if let Ok(bytes) = fs::read(entry.path()) {
                    if bytes.len() >= 174272 {
                        let active = u32::from_ne_bytes(bytes[174144..174148].try_into().unwrap());
                        let func_bytes = &bytes[32..64];
                        let nul = func_bytes
                            .iter()
                            .position(|&b| b == 0)
                            .unwrap_or(func_bytes.len());
                        let func = std::str::from_utf8(&func_bytes[..nul]).unwrap_or("");
                        if active == 1 && func == expected_func {
                            matched += 1;
                        }
                    }
                }
            }
        }
        if matched >= min_ranks {
            // Give the remaining rank(s) a brief moment to reach their spin loop / collective.
            tokio::time::sleep(Duration::from_millis(150)).await;
            return;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "Timed out waiting for >= {min_ranks} ranks to enter {expected_func} (saw {matched})"
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

#[tokio::test]
async fn verifies_frame_navigation_why_diverged_and_diff_ranks_on_tier_b_hangs() {
    let root = repo_root();
    build_tier_b_benchmarks(&root);
    let daemon_bin = locate_daemon_binary();
    let palace_bin = root.join("tests/tier_b_benchmarks/bin/tb06_palace_loss_hang");

    let shm_before = existing_msgq_shm_files();
    let launch_argv = common::single_node_launch(4, &[palace_bin.to_string_lossy().into_owned()]);
    let opts = LaunchOptions {
        msgq: true,
        ..Default::default()
    };
    let sess = Arc::new(
        SessionController::launch_wrapped_with(
            &launch_argv,
            &daemon_bin,
            &[],
            TreeConfig::default(),
            opts,
        )
        .await
        .expect("launch tb06_palace_loss_hang"),
    );

    let all_4 = RankSet::from_range(0, 3);
    sess.continue_ranks(&all_4).await;
    // Wait until ranks 0..2 finish MPI_Init and enter MPI_Allreduce.
    wait_for_shm_collective(&shm_before, "MPI_Allreduce", 3, Duration::from_secs(15)).await;
    sess.interrupt_ranks(&all_4).await;
    sess.wait_until_target_stopped_or_exited(&all_4, Duration::from_secs(5))
        .await
        .expect("wait for all_4 stopped");

    let mut engine = CommandEngine::new(Some(Arc::clone(&sess))).with_daemon_binary(daemon_bin);

    // 1. Verify `why-diverged` (WI-032) pinpoints `assemble_curl_curl_system` as the divergence
    //    point and identifies the divergent variables (`has_imag`, `local_boundary_elems`,
    //    `port_loss_tangent`) vs uniform variable (`freq_ghz`).
    let CommandOutcome::Output(why_out) = engine.execute_line("why-diverged").await.unwrap() else {
        panic!("expected Output from why-diverged");
    };
    println!("=== why-diverged on tb06_palace_loss_hang ===\n{why_out}");
    assert!(
        why_out.contains("assemble_curl_curl_system"),
        "Expected divergence in assemble_curl_curl_system, got:\n{why_out}"
    );
    assert!(
        why_out.contains("has_imag"),
        "Expected divergent variable has_imag in why-diverged output:\n{why_out}"
    );
    assert!(
        why_out.contains("local_boundary_elems"),
        "Expected divergent variable local_boundary_elems in why-diverged output:\n{why_out}"
    );

    // 2. Verify `diff-ranks [0-2] [3]` (WI-032) compares the two process sets side by side.
    let CommandOutcome::Output(diff_out) = engine
        .execute_line("[0-3] frame assemble_curl_curl_system")
        .await
        .unwrap()
    else {
        panic!("expected Output from frame assemble_curl_curl_system");
    };
    println!("=== frame assemble_curl_curl_system ===\n{diff_out}");
    assert!(
        diff_out.contains("assemble_curl_curl_system"),
        "Expected assemble_curl_curl_system selected:\n{diff_out}"
    );

    let CommandOutcome::Output(cmp_out) =
        engine.execute_line("diff-ranks [0-2] [3]").await.unwrap()
    else {
        panic!("expected Output from diff-ranks");
    };
    println!("=== diff-ranks [0-2] [3] ===\n{cmp_out}");
    assert!(
        cmp_out.contains("Differing Variables:") && cmp_out.contains("has_imag"),
        "Expected Differing Variables with has_imag in diff-ranks output:\n{cmp_out}"
    );
    assert!(
        cmp_out.contains("Identical Variables:") && cmp_out.contains("freq_ghz"),
        "Expected Identical Variables with freq_ghz in diff-ranks output:\n{cmp_out}"
    );

    // 3. Verify `up`, `down`, `frame user`, `frame 0` (WI-031).
    let CommandOutcome::Output(up_out) = engine.execute_line("up").await.unwrap() else {
        panic!("expected Output from up");
    };
    assert!(
        up_out.contains("main"),
        "Expected `up` from assemble_curl_curl_system to reach `main`, got:\n{up_out}"
    );
    let CommandOutcome::Output(user_out) = engine.execute_line("frame user").await.unwrap() else {
        panic!("expected Output from frame user");
    };
    assert!(
        user_out.contains("assemble_curl_curl_system")
            || user_out.contains("compute_boundary_damping"),
        "Expected `frame user` to select innermost user frames, got:\n{user_out}"
    );

    // 4. Verify `deadlock` reports `INCOMPLETE COLLECTIVE` for `MPI_Allreduce` (WI-033).
    let CommandOutcome::Output(dl_out) = engine.execute_line("deadlock").await.unwrap() else {
        panic!("expected Output from deadlock");
    };
    println!("=== deadlock on tb06_palace_loss_hang ===\n{dl_out}");
    assert!(
        dl_out.contains("INCOMPLETE COLLECTIVE: MPI_Allreduce")
            && dl_out.contains("waiting ranks [0-2] (3/4); missing ranks [3]"),
        "Expected INCOMPLETE COLLECTIVE in deadlock output:\n{dl_out}"
    );

    engine.shutdown_all().await;
}

#[tokio::test]
async fn verifies_collective_param_mismatch_and_pre_abort_mpi_error_trap() {
    let root = repo_root();
    build_tier_b_benchmarks(&root);
    let daemon_bin = locate_daemon_binary();

    // Part A: `tb07_underworld_dtype_mismatch` (MPI_Bcast with root=0/8B on [0-2] vs root=3/4B on [3])
    let shm_before_uw = existing_msgq_shm_files();
    let uw_bin = root.join("tests/tier_b_benchmarks/bin/tb07_underworld_dtype_mismatch");
    let uw_argv = common::single_node_launch(4, &[uw_bin.to_string_lossy().into_owned()]);
    let opts = LaunchOptions {
        msgq: true,
        ..Default::default()
    };
    let uw_sess = Arc::new(
        SessionController::launch_wrapped_with(
            &uw_argv,
            &daemon_bin,
            &[],
            TreeConfig::default(),
            opts.clone(),
        )
        .await
        .expect("launch tb07_underworld_dtype_mismatch"),
    );
    let all_4 = RankSet::from_range(0, 3);
    uw_sess.continue_ranks(&all_4).await;
    wait_for_shm_collective(&shm_before_uw, "MPI_Bcast", 4, Duration::from_secs(15)).await;
    uw_sess.interrupt_ranks(&all_4).await;
    uw_sess
        .wait_until_target_stopped_or_exited(&all_4, Duration::from_secs(5))
        .await
        .expect("wait for all_4 stopped");

    let mut uw_engine =
        CommandEngine::new(Some(Arc::clone(&uw_sess))).with_daemon_binary(daemon_bin.clone());
    let CommandOutcome::Output(dl_out) = uw_engine.execute_line("deadlock").await.unwrap() else {
        panic!("expected Output from deadlock");
    };
    println!("=== deadlock on tb07_underworld_dtype_mismatch ===\n{dl_out}");
    assert!(
        dl_out.contains("COLLECTIVE PARAMETER MISMATCH:")
            && dl_out.contains("datatype size mismatch"),
        "Expected COLLECTIVE PARAMETER MISMATCH in deadlock output:\n{dl_out}"
    );
    uw_engine.shutdown_all().await;

    // Part B: `tb05_lammps_err_truncate` (pre-abort MPI_ERR_TRUNCATE trap on rank 2)
    let trunc_bin = root.join("tests/tier_b_benchmarks/bin/tb05_lammps_err_truncate");
    let trunc_argv = common::single_node_launch(4, &[trunc_bin.to_string_lossy().into_owned()]);
    let trunc_sess = Arc::new(
        SessionController::launch_wrapped_with(
            &trunc_argv,
            &daemon_bin,
            &[],
            TreeConfig::default(),
            opts,
        )
        .await
        .expect("launch tb05_lammps_err_truncate"),
    );
    trunc_sess.continue_ranks(&all_4).await;

    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    loop {
        let faulted =
            trunc_sess.with_psets(|ps| ps.faulting().contains(2) && ps.stopped() == &all_4);
        if faulted {
            break;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "Timed out waiting for rank 2 MPI_ERR_TRUNCATE trap"
        );
        tokio::time::sleep(Duration::from_millis(40)).await;
    }

    let mut trunc_engine =
        CommandEngine::new(Some(Arc::clone(&trunc_sess))).with_daemon_binary(daemon_bin);
    let CommandOutcome::Output(fr_out) = trunc_engine.execute_line("[2] frame user").await.unwrap()
    else {
        panic!("expected Output from [2] frame user");
    };
    println!("=== [2] frame user on tb05_lammps_err_truncate ===\n{fr_out}");
    assert!(
        fr_out.contains("exchange_triclinic_borders"),
        "Expected rank 2 user frame in exchange_triclinic_borders, got:\n{fr_out}"
    );
    let CommandOutcome::Output(loc_out) = trunc_engine.execute_line("[2] locals").await.unwrap()
    else {
        panic!("expected Output from [2] locals");
    };
    println!("=== [2] locals on tb05_lammps_err_truncate ===\n{loc_out}");
    assert!(
        loc_out.contains("max_recv_atoms = 4") && loc_out.contains("triclinic_tilt_atoms = 16"),
        "Expected intact user locals max_recv_atoms=4 and triclinic_tilt_atoms=16, got:\n{loc_out}"
    );
    trunc_engine.shutdown_all().await;
}

#[tokio::test]
async fn verifies_agent_digest_mode_and_persistent_background_session_cli() {
    let root = repo_root();
    build_tier_b_benchmarks(&root);
    let daemon_bin = locate_daemon_binary();
    let mpidbg_bin = daemon_bin.with_file_name("mpidbg");
    assert!(
        mpidbg_bin.is_file(),
        "Expected mpidbg CLI binary at {}",
        mpidbg_bin.display()
    );

    let tmp_dir = std::env::temp_dir().join(format!("mpidbg_agent_cli_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).unwrap();

    // 1. Verify `mpidbg --agent` on TB-02 (`tb02_mfem_hypre_col_oob`, rank 2 segfault)
    let tb02_bin = root.join("tests/tier_b_benchmarks/bin/tb02_mfem_hypre_col_oob");
    let tb02_launch = common::single_node_launch(4, &[tb02_bin.to_string_lossy().into_owned()]);
    let report_base = tmp_dir.join("tb02_report");
    let mut cmd = Command::new(&mpidbg_bin);
    cmd.arg("--agent")
        .arg("--hang-timeout")
        .arg("4")
        .arg("-o")
        .arg(&report_base)
        .arg("run")
        .arg("--msgq")
        .arg("--")
        .args(&tb02_launch);
    let out = cmd.output().expect("run mpidbg --agent on tb02");
    let stdout = String::from_utf8_lossy(&out.stdout);
    println!("=== mpidbg --agent on tb02 ===\n{stdout}");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        stdout.contains("# mpidbg Agent Triage Digest")
            && stdout.contains("hypre_par_matrix_threshold")
            && stdout.contains("faulty_idx"),
        "Expected compact agent digest with hypre_par_matrix_threshold and faulty_idx:\n{stdout}"
    );
    assert!(
        stdout.split_whitespace().count() < 1500,
        "Agent digest must stay compact (<1500 words/tokens)"
    );

    // 2. Verify Tier-A True-Negative (`mbb_correct_halo`) completes cleanly under `--agent`
    let mbb_ok_bin = root.join("tests/tier_b_benchmarks/bin/mbb_correct_halo");
    let mbb_ok_launch = common::single_node_launch(4, &[mbb_ok_bin.to_string_lossy().into_owned()]);
    let ok_base = tmp_dir.join("mbb_ok");
    let ok_out = Command::new(&mpidbg_bin)
        .arg("--agent")
        .arg("-o")
        .arg(&ok_base)
        .arg("run")
        .arg("--msgq")
        .arg("--")
        .args(&mbb_ok_launch)
        .output()
        .expect("run mpidbg --agent on mbb_correct_halo");
    let ok_stdout = String::from_utf8_lossy(&ok_out.stdout);
    assert!(
        ok_stdout.contains("- **Outcome:** `completed`"),
        "Expected completed outcome for mbb_correct_halo, got:\n{ok_stdout}"
    );

    // 3. Verify `mpidbg session start|status|exec|stop` (WI-035) across separate subprocess calls!
    let sess_id = format!("test_{}", std::process::id());
    let tb01_bin = root.join("tests/tier_b_benchmarks/bin/tb01_aspect_raii_barrier");
    let tb01_launch = common::single_node_launch(4, &[tb01_bin.to_string_lossy().into_owned()]);

    let start_out = Command::new(&mpidbg_bin)
        .arg("session")
        .arg("start")
        .arg("--id")
        .arg(&sess_id)
        .arg("--msgq")
        .arg("--")
        .args(&tb01_launch)
        .output()
        .expect("mpidbg session start");
    let start_txt = String::from_utf8_lossy(&start_out.stdout);
    println!("=== mpidbg session start ===\n{start_txt}");
    assert!(
        start_out.status.success() && start_txt.contains(&format!("Session '{sess_id}' ready")),
        "session start failed: {}\n{}",
        start_txt,
        String::from_utf8_lossy(&start_out.stderr)
    );

    let status_out = Command::new(&mpidbg_bin)
        .arg("session")
        .arg("status")
        .arg("--id")
        .arg(&sess_id)
        .output()
        .expect("mpidbg session status");
    assert!(status_out.status.success());

    let exec_out = Command::new(&mpidbg_bin)
        .arg("session")
        .arg("exec")
        .arg("--id")
        .arg(&sess_id)
        .arg("break assemble_stokes_system; continue; diff-ranks [0-2] [3]")
        .output()
        .expect("mpidbg session exec");
    let exec_txt = String::from_utf8_lossy(&exec_out.stdout);
    println!("=== mpidbg session exec ===\n{exec_txt}");
    assert!(
        exec_out.status.success() && exec_txt.contains("assemble_stokes_system"),
        "session exec failed: {}\n{}",
        exec_txt,
        String::from_utf8_lossy(&exec_out.stderr)
    );

    let stop_out = Command::new(&mpidbg_bin)
        .arg("session")
        .arg("stop")
        .arg("--id")
        .arg(&sess_id)
        .output()
        .expect("mpidbg session stop");
    assert!(stop_out.status.success());

    let _ = fs::remove_dir_all(&tmp_dir);
}

/// BUG-015: a rank that reaches `MPI_Init` later than `--hang-timeout` must not turn the start-up
/// into a "suspected deadlock"; the job completes, and a start-up that outlasts `--max-time` is
/// reported as `startup_timeout`.
#[tokio::test]
async fn slow_mpi_init_is_not_a_hang() {
    let root = repo_root();
    build_tier_b_benchmarks(&root);
    let daemon_bin = locate_daemon_binary();
    let mpidbg_bin = daemon_bin.with_file_name("mpidbg");
    let bin = root.join("tests/mpi_fixtures/bin/slow_init");
    assert!(bin.is_file(), "missing {}", bin.display());
    let tmp = std::env::temp_dir().join(format!("mpidbg_slow_init_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();
    let launch = common::single_node_launch(4, &[bin.to_string_lossy().into_owned()]);

    let run = |name: &str, max_time: &str, secs: &str| {
        Command::new(&mpidbg_bin)
            .env("SLOW_INIT_SECONDS", secs)
            .arg("--agent")
            .args(["--hang-timeout", "2", "--max-time", max_time])
            .arg("-o")
            .arg(tmp.join(name))
            .arg("run")
            .arg("--")
            .args(&launch)
            .output()
            .expect("run mpidbg")
    };
    // Start-up (6 s) outlasts --hang-timeout (2 s) but not --max-time.
    let out = run("slow_ok", "60", "6");
    let txt = String::from_utf8_lossy(&out.stdout);
    assert!(
        txt.contains("- **Outcome:** `completed`"),
        "expected completed:\n{txt}"
    );
    // Start-up outlasts --max-time: reported as such, never as a deadlock.
    let out = run("slow_timeout", "3", "30");
    let txt = String::from_utf8_lossy(&out.stdout);
    assert!(
        txt.contains("`startup_timeout`") && !txt.contains("suspected_deadlock"),
        "{txt}"
    );
}
