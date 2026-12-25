//! Thread classification for Parallel Stack Trees (`WI-016`).
//!
//! MPI runtimes start helper threads (Open MPI/PMIx progress threads, UCX async threads, libfabric
//! and CUDA event handlers) that carry the *same* `comm` name as the application, so classification
//! looks at the stack itself.

use mpidbg_protocol::{StackFrameWire, ThreadKind};

const OPENMP_MARKERS: &[&str] = &[
    "gomp_thread_start",
    "__kmp_launch_worker",
    "__kmp_launch_thread",
    "__kmp_fork_barrier",
    "__kmp_invoke_microtask",
    "_omp_fn.",
    ".omp_outlined",
    "_cray$mt_",
    "omp_thread_start",
];

const SYSTEM_PREFIXES: &[&str] = &[
    "ucs_",
    "uct_",
    "ucp_",
    "pmix",
    "PMIx",
    "opal_progress",
    "opal_libevent",
    "event_base_loop",
    "event_process_active",
    "progress_engine",
    "fi_",
    "ofi_",
    "cxip_",
    "psm",
    "ibv_",
    "rdma_",
    "cuda",
    "cuEvent",
    "cudbg",
    "nvtx",
    "hsa_",
    "roc",
    "prte",
    "mca_",
    "pmi_",
    "PMI",
    "_pmi",
    "MPIDI_progress_thread",
    "hwloc_",
];

/// `[OpenMP workers]` / `[system threads]` / `[other threads]` grouping roots.
pub fn group_label(kind: ThreadKind) -> Option<&'static str> {
    match kind {
        ThreadKind::Main => None,
        ThreadKind::OpenMp => Some("[OpenMP workers]"),
        ThreadKind::User => Some("[other threads]"),
        ThreadKind::System => Some("[system threads]"),
    }
}

/// Classifies a thread from whether it is the process leader, its `comm` and its stack.
pub fn classify_thread(is_main: bool, comm: &str, frames: &[StackFrameWire]) -> ThreadKind {
    if is_main {
        return ThreadKind::Main;
    }
    if frames
        .iter()
        .any(|f| OPENMP_MARKERS.iter().any(|m| f.func.contains(m)))
    {
        return ThreadKind::OpenMp;
    }
    let c = comm.to_ascii_lowercase();
    if c.starts_with("cuda-")
        || c.starts_with("ucx")
        || c.starts_with("async")
        || c.starts_with("pmix")
    {
        return ThreadKind::System;
    }
    if frames
        .iter()
        .any(|f| SYSTEM_PREFIXES.iter().any(|p| f.func.starts_with(p)))
    {
        return ThreadKind::System;
    }
    ThreadKind::User
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f(func: &str) -> StackFrameWire {
        StackFrameWire {
            level: 0,
            addr: 0,
            func: func.into(),
            file: None,
            fullname: None,
            line: None,
        }
    }

    #[test]
    fn classifies_runtime_openmp_and_user_threads() {
        assert_eq!(classify_thread(true, "app", &[f("main")]), ThreadKind::Main);
        let gomp = [
            f("futex_wait"),
            f("gomp_team_barrier_wait_end"),
            f("gomp_thread_start"),
            f("start_thread"),
        ];
        assert_eq!(classify_thread(false, "app", &gomp), ThreadKind::OpenMp);
        let outlined = [f("compute"), f("main._omp_fn.0"), f("gomp_thread_start")];
        assert_eq!(classify_thread(false, "app", &outlined), ThreadKind::OpenMp);
        let kmp = [f("__kmp_launch_worker"), f("start_thread")];
        assert_eq!(classify_thread(false, "app", &kmp), ThreadKind::OpenMp);
        let pmix = [
            f("epoll_wait"),
            f("event_base_loop"),
            f("progress_engine"),
            f("start_thread"),
        ];
        assert_eq!(classify_thread(false, "app", &pmix), ThreadKind::System);
        let ucx = [
            f("epoll_wait"),
            f("ucs_event_set_wait"),
            f("ucs_async_thread_func"),
        ];
        assert_eq!(classify_thread(false, "app", &ucx), ThreadKind::System);
        assert_eq!(
            classify_thread(false, "cuda-EvtHandlr", &[f("poll")]),
            ThreadKind::System
        );
        let mine = [f("nanosleep"), f("my_logger_thread"), f("start_thread")];
        assert_eq!(classify_thread(false, "app", &mine), ThreadKind::User);
    }
}
