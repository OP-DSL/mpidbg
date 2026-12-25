//! Compute-node debug daemon (`1` instance per compute node managing `P` local MPI ranks).

pub mod msgq;
pub mod node_manager;
pub mod proc_discover;
pub mod pyframes;
pub mod rank_shim;
pub mod trace;

/// Lets this process (and everything it spawns afterwards) run on every CPU the job may use.
///
/// The node daemon is started by one rank's shim, so under Slurm's default task binding it inherits
/// that rank's single-core affinity mask, and so would every GDB it spawns: 128 GDBs starting on one
/// core take ~15 s. The kernel clips the requested mask to the job's cpuset/cgroup, so this cannot
/// leave the allocation. `MPIDBG_NO_WIDEN_AFFINITY=1` disables it.
#[cfg(target_os = "linux")]
pub fn widen_cpu_affinity() {
    if std::env::var_os("MPIDBG_NO_WIDEN_AFFINITY").is_some() {
        return;
    }
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        for cpu in 0..libc::CPU_SETSIZE as usize {
            libc::CPU_SET(cpu, &mut set);
        }
        let _ = libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
    }
}

#[cfg(not(target_os = "linux"))]
pub fn widen_cpu_affinity() {}

pub fn daemon_banner() -> &'static str {
    "mpidbg-daemon v0.1.0"
}
