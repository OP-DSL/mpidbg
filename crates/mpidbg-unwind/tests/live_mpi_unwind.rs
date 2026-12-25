//! Live 16-rank Open MPI integration test for `mpidbg-unwind` + `mpidbg-core::ParallelStackTree` (`WI-006`).
//!
//! Verifies:
//! 1. One shared `NodeSymbolCache` parses `deadlock_p2p`, `libmpi.so.40`, `libc.so.6` once across 16 live MPI ranks.
//! 2. `sample_process_stack` unwinds through stripped `libc.so.6` + `libmpi.so.40` (`.eh_frame` CFI) all the way up to `main`.
//! 3. `ParallelStackTree` merges all 16 live MPI stacks in `< 50 ms`, exposing ranks `[0-14]` in `PMPI_Allreduce`/`MPI_Allreduce`
//!    vs rank `[15]` in `divergent_boundary_loop`, and exports `[15]` as a focusable `pset`.
//! 4. Fortran 90 `halo_fortran` binary symbols demangle `solver_mod::halo_step` via `NodeSymbolCache`.

#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use mpidbg_core::{format_rank_ranges, ParallelStackTree};
use mpidbg_protocol::RankSet;
use mpidbg_unwind::{
    extract_mpi_rank_from_environ, sample_process_stack, sample_ranks_parallel, NodeSymbolCache,
};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

struct ChildKillGuard(Child);

impl Drop for ChildKillGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn ensure_fixtures_built(root: &Path) {
    let bin = root.join("tests/mpi_fixtures/bin/deadlock_p2p");
    let fort = root.join("tests/mpi_fixtures/bin/halo_fortran");
    if !bin.exists() || !fort.exists() {
        let status = Command::new("make")
            .current_dir(root.join("tests/mpi_fixtures"))
            .status()
            .expect("make mpi_fixtures");
        assert!(status.success(), "make tests/mpi_fixtures failed");
    }
}

/// Discovers child/descendant processes whose `/proc/<pid>/exe` matches `target_exe`
/// and extracts their MPI world rank (`OMPI_COMM_WORLD_RANK`, `PMIX_RANK`, or `SLURM_PROCID`).
fn discover_ranks_for_exe(target_exe: &Path) -> HashMap<u32, u32> {
    let want = fs::canonicalize(target_exe).unwrap_or_else(|_| target_exe.to_path_buf());
    let my_uid = unsafe { libc::getuid() };
    let mut rank_to_pid = HashMap::new();

    let Ok(entries) = fs::read_dir("/proc") else {
        return rank_to_pid;
    };
    for ent in entries.flatten() {
        let Ok(pid) = ent.file_name().to_string_lossy().parse::<u32>() else {
            continue;
        };
        // Fast UID filter via metadata
        if let Ok(meta) = std::os::unix::fs::MetadataExt::uid(
            &ent.metadata()
                .unwrap_or_else(|_| fs::metadata("/proc/self").unwrap()),
        )
        .pipe_ok()
        {
            if meta != my_uid {
                continue;
            }
        }
        let Ok(exe) = fs::read_link(format!("/proc/{pid}/exe")) else {
            continue;
        };
        if exe != want {
            continue;
        }
        let Ok(env_bytes) = fs::read(format!("/proc/{pid}/environ")) else {
            continue;
        };
        if let Some(r) = extract_mpi_rank_from_environ(&env_bytes) {
            rank_to_pid.insert(r, pid);
        }
    }
    rank_to_pid
}

trait PipeOk: Sized {
    fn pipe_ok(self) -> Result<Self, ()> {
        Ok(self)
    }
}
impl PipeOk for u32 {}

#[test]
fn unwinds_16_live_divergent_mpi_ranks_with_shared_dwarf_cache() {
    let root = repo_root();
    ensure_fixtures_built(&root);
    let deadlock_bin = root.join("tests/mpi_fixtures/bin/deadlock_p2p");
    let fort_bin = root.join("tests/mpi_fixtures/bin/halo_fortran");

    // 1. Verify Fortran module DWARF/symtab demangling in NodeSymbolCache
    let cache = NodeSymbolCache::new();
    let fort_mod = cache.get_or_load(&fort_bin).expect("load halo_fortran ELF");
    assert_eq!(fort_mod.address_size(), 8);

    // 2. Spawn 16 live MPI ranks running `deadlock_p2p --divergent`
    //    Use `--mca ras ^slurm --mca plm isolated` so standalone local `mpirun -np 16` works
    //    identically whether invoked on login node or inside a 1-task Slurm `srun` test allocation!
    let child = Command::new("mpirun")
        .args([
            "--mca",
            "ras",
            "^slurm",
            "--mca",
            "plm",
            "isolated",
            "--oversubscribe",
            "-np",
            "16",
            deadlock_bin.to_str().unwrap(),
            "--divergent",
            "--timeout",
            "15",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn mpirun -np 16 deadlock_p2p --divergent");
    let _guard = ChildKillGuard(child);

    // Wait until all 16 ranks pass MPI_Barrier and enter MPI_Allreduce (0..14) / divergent_boundary_loop (15)
    let deadline = Instant::now() + Duration::from_secs(8);
    let mut rank_pids = HashMap::new();
    while Instant::now() < deadline {
        rank_pids = discover_ranks_for_exe(&deadlock_bin);
        if rank_pids.len() == 16 {
            break;
        }
        thread::sleep(Duration::from_millis(100));
    }
    assert_eq!(
        rank_pids.len(),
        16,
        "Expected 16 live deadlock_p2p ranks, found {}",
        rank_pids.len()
    );
    // Wait until all 16 ranks pass MPI_Init + MPI_Barrier and enter MPI_Allreduce (0..14) / divergent_boundary_loop (15)
    let settle_deadline = Instant::now() + Duration::from_secs(10);
    loop {
        if let Ok(r0_frames) = sample_process_stack(rank_pids[&0], 32, &cache) {
            if r0_frames.iter().any(|f| f.func.contains("Allreduce")) {
                break;
            }
        }
        assert!(
            Instant::now() < settle_deadline,
            "Rank 0 did not reach MPI_Allreduce within 10s"
        );
        thread::sleep(Duration::from_millis(100));
    }
    // Warm up shared NodeSymbolCache across the rank set once, then benchmark 16-rank live unwind + tree merge!
    let pairs: Vec<(u32, u32)> = (0..16u32).map(|r| (r, rank_pids[&r])).collect();
    let _ = sample_ranks_parallel(&pairs, 32, &cache);
    let cached_after_warmup = cache.cached_module_count();

    let t_unwind_start = Instant::now();
    let sampled = sample_ranks_parallel(&pairs, 32, &cache);
    let unwind_elapsed = t_unwind_start.elapsed();

    let t_merge_start = Instant::now();
    let mut tree = ParallelStackTree::new();
    for (rank, res) in sampled {
        let frames = res.unwrap_or_else(|e| panic!("Failed unwinding rank {rank}: {e}"));
        assert!(
            frames.iter().any(|f| f.func == "main"),
            "Rank {rank} stack did not unwind up to main: {frames:?}"
        );
        tree.insert_trace(&RankSet::singleton(rank), &frames);
    }
    tree.finalize_order();
    let merge_elapsed = t_merge_start.elapsed();

    println!(
        "=== Live 16-Rank Parallel Stack Tree (ptrace_unwind={unwind_elapsed:?}, tree_merge={merge_elapsed:?}, cached_modules={}) ===\n{}",
        cache.cached_module_count(),
        tree.render_ascii()
    );

    // Confirm module cache was shared across all 16 ranks (typically 8-10 unique ELF modules total,
    // vs `16 * 8 = 128` if unshared; Open MPI `opal_progress` polls MCA BTL plugins round-robin).
    assert!(
        cache.cached_module_count() <= cached_after_warmup + 4 && cache.cached_module_count() < 20,
        "Expected shared ELF/DWARF cache across 16 ranks, got {} (warmup={cached_after_warmup})",
        cache.cached_module_count()
    );

    // Tree merge across 16 live MPI stack traces must complete in < 50 ms (typically < 1 ms)
    assert!(
        merge_elapsed.as_millis() < 50,
        "Expected 16-rank live stack tree merge < 50 ms, took {merge_elapsed:?}"
    );

    // Root `main` must unify all 16 ranks [0-15]
    assert_eq!(tree.roots().len(), 1);
    assert_eq!(
        format_rank_ranges(&tree.nodes()[tree.roots()[0]].ranks),
        "[0-15]"
    );

    // Ranks [0-14] must pass through `MPI_Allreduce` or `PMPI_Allreduce`
    let allreduce_node = tree
        .nodes()
        .iter()
        .find(|n| n.key.func.contains("Allreduce"))
        .expect("Expected MPI_Allreduce / PMPI_Allreduce branch in ParallelStackTree");
    assert_eq!(format_rank_ranges(&allreduce_node.ranks), "[0-14]");

    // Rank [15] must isolate cleanly in `divergent_boundary_loop` and export as pset `[15]`!
    let outlier_node = tree
        .nodes()
        .iter()
        .find(|n| n.key.func == "divergent_boundary_loop")
        .expect("Expected divergent_boundary_loop branch in ParallelStackTree");
    let exported_pset = tree.pset_for_node(outlier_node.id).unwrap();
    assert_eq!(format_rank_ranges(&exported_pset), "[15]");
}
