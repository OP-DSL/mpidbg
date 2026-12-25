//! `/proc`-based MPI rank discovery & Linux process state inspection (zero `-lpmix` dependency).

use mpidbg_unwind::extract_mpi_rank_from_environ;
use std::collections::HashMap;
use std::fs;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub struct LocalRankProc {
    pub rank: u32,
    pub pid: u32,
    pub exe_path: PathBuf,
}

fn is_infrastructure_comm_or_exe(comm: &str, exe_name: &str) -> bool {
    const INFRA: &[&str] = &[
        "srun",
        "salloc",
        "sbatch",
        "slurmstepd",
        "slurm_script",
        "bash",
        "sh",
        "zsh",
        "dash",
        "tcsh",
        "csh",
        "mpirun",
        "mpiexec",
        "orterun",
        "orted",
        "prterun",
        "prte",
        "prted",
        "hydra_pmi_proxy",
        "mpiexec.hydra",
        "gdb",
        "cuda-gdb",
        "rocgdb",
        "mpidbg",
        "mpidbg-daemon",
        "ssh",
        "sshd",
        "sleep",
    ];
    INFRA.contains(&comm) || INFRA.contains(&exe_name)
}

fn env_var_from_blob<'a>(env_bytes: &'a [u8], key_eq: &str) -> Option<&'a str> {
    for kv in env_bytes.split(|&b| b == 0) {
        if let Ok(s) = std::str::from_utf8(kv) {
            if let Some(val) = s.strip_prefix(key_eq) {
                return Some(val);
            }
        }
    }
    None
}

/// Discovers all user MPI application processes on the local compute node belonging to `slurm_job_id`.
pub fn discover_slurm_job_ranks(slurm_job_id: u64) -> Vec<LocalRankProc> {
    let job_str = slurm_job_id.to_string();
    discover_ranks_matching(|env_bytes| {
        env_var_from_blob(env_bytes, "SLURM_JOB_ID=") == Some(job_str.as_str())
            || env_var_from_blob(env_bytes, "SLURM_JOBID=") == Some(job_str.as_str())
    })
}

/// Same for a PBS job (`$PBS_JOBID` is `1234.server`; `1234` and `1234.server` name the same job).
pub fn discover_pbs_job_ranks(pbs_job_id: &str) -> Vec<LocalRankProc> {
    let want = mpidbg_coord::scheduler::pbs_job_key(pbs_job_id).to_string();
    discover_ranks_matching(|env_bytes| {
        env_var_from_blob(env_bytes, "PBS_JOBID=")
            .is_some_and(|v| mpidbg_coord::scheduler::pbs_job_key(v) == want)
    })
}

/// Scans `/proc` for this user's MPI rank processes whose environment satisfies `matches_job`.
fn discover_ranks_matching(matches_job: impl Fn(&[u8]) -> bool) -> Vec<LocalRankProc> {
    let my_uid = unsafe { libc::getuid() };
    let my_pid = std::process::id();

    // Map `rank -> (priority_score, LocalRankProc)` so if an application rank has a wrapper parent,
    // we pick the real MPI binary with PMIX_RANK / OMPI_COMM_WORLD_RANK / step task.
    let mut by_rank: HashMap<u32, (u8, LocalRankProc)> = HashMap::new();

    let Ok(entries) = fs::read_dir("/proc") else {
        return Vec::new();
    };
    for ent in entries.flatten() {
        let Ok(pid) = ent.file_name().to_string_lossy().parse::<u32>() else {
            continue;
        };
        if pid == my_pid {
            continue;
        }
        let Ok(meta) = ent.metadata() else {
            continue;
        };
        if meta.uid() != my_uid {
            continue;
        }

        let Ok(exe_path) = fs::read_link(format!("/proc/{pid}/exe")) else {
            continue;
        };
        let exe_name = exe_path
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        let comm = fs::read_to_string(format!("/proc/{pid}/comm"))
            .unwrap_or_default()
            .trim()
            .to_string();

        if is_infrastructure_comm_or_exe(&comm, &exe_name) {
            continue;
        }

        let Ok(env_bytes) = fs::read(format!("/proc/{pid}/environ")) else {
            continue;
        };

        if !matches_job(&env_bytes) {
            continue;
        }

        // Ignore our own `--overlap` attach step!
        if env_var_from_blob(&env_bytes, "MPIDBG_INTERNAL_DAEMON=") == Some("1") {
            continue;
        }

        let Some(rank) = extract_mpi_rank_from_environ(&env_bytes) else {
            continue;
        };

        let has_mpi_env = env_var_from_blob(&env_bytes, "PMIX_RANK=").is_some()
            || env_var_from_blob(&env_bytes, "OMPI_COMM_WORLD_RANK=").is_some()
            || env_var_from_blob(&env_bytes, "PMI_RANK=").is_some()
            || env_var_from_blob(&env_bytes, "PALS_RANKID=").is_some();
        let score: u8 = if has_mpi_env { 2 } else { 1 };

        let cand = LocalRankProc {
            rank,
            pid,
            exe_path,
        };
        match by_rank.get(&rank) {
            Some((prev_score, prev))
                if *prev_score > score || (*prev_score == score && prev.pid > pid) => {}
            _ => {
                by_rank.insert(rank, (score, cand));
            }
        }
    }

    let mut out: Vec<LocalRankProc> = by_rank.into_values().map(|(_, v)| v).collect();
    out.sort_by_key(|r| r.rank);
    out
}

/// Reads field 3 (`state`) of `/proc/<pid>/stat` (`'R'`, `'S'`, `'T'`, `'t'`, `'Z'`, etc.).
pub fn read_proc_state_char(pid: u32) -> Option<char> {
    let stat = fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    let rparen = stat.rfind(')')?;
    stat.get(rparen + 2..)?.chars().next()
}

/// Waits until `pid` enters stopped state (`'T'` or `'t'`) or exits.
pub fn wait_until_stopped_state(pid: u32, max_wait: Duration) -> bool {
    let deadline = Instant::now() + max_wait;
    while Instant::now() < deadline {
        match read_proc_state_char(pid) {
            Some('T') | Some('t') => return true,
            None | Some('Z') | Some('X') => return false,
            _ => thread::sleep(Duration::from_micros(500)),
        }
    }
    matches!(read_proc_state_char(pid), Some('T') | Some('t'))
}

/// Resolves an executable path on `$PATH` if it does not contain `'/'`.
pub fn resolve_exe_on_path(exe: &str) -> PathBuf {
    let p = Path::new(exe);
    if exe.contains('/') {
        return fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
    }
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let cand = dir.join(exe);
            if cand.is_file() {
                return fs::canonicalize(&cand).unwrap_or(cand);
            }
        }
    }
    p.to_path_buf()
}
