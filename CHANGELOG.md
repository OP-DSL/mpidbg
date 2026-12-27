# Changelog

All notable changes to `mpidbg` are documented in this file.

## [Unreleased]

### Added
- **Overlay transport encryption (`PROTOCOL_VERSION = 7`):** pure-Rust RFC 8439 ChaCha20-Poly1305 AEAD encryption enabled by default with authenticated mode negotiation and `MPIDBG_OVERLAY_ENCRYPT=0` HMAC-SHA256-only opt-out (zero OpenSSL or new crate dependencies).
- **Native `aarch64` `.eh_frame` CFI unwinding:** Linux `aarch64` out-of-process unwinding with `NT_ARM_PAC_MASK` stripping, `DW_CFA_AARCH64_negate_ra_state` sanitization, frame-pointer fallback, and `rt_sigreturn` recovery, exercised on native `ubuntu-24.04-arm` CI runners.
- **Post-mortem ELF core-file triage:** `mpidbg core <exe> <core-or-dir>...`, `mpidbg session start --core`, and MCP `triage_core` (8 typed MCP tools).
- **DDT/TotalView ergonomics:** CLI `disas [N]` and `regs [filter]` (`info regs`), distributed array `sub=`/`roi=`/`range=` strided slicing and `diff=<expr2>`, and interactive TUI overlays for Breakpoints & Watchpoints (`B`/`F7`), Disassembly (`D`), and Registers (`R`).
- **Fortran compiler validation & fixes:** verified Intel `ifx 2024.0.2` (Open MPI `5.0.11`, Intel MPI `2021.11`) and NVIDIA `nvfortran 23.11-0` (Open MPI `5.0.11`, NVHPC Open MPI `3.1.5`) across DWARF inspection, `run --msgq` (`use mpi` and `use mpi_f08`/`_f08ts_`), `ALLOCATE` heap tracking, and `INTEGER*8` ABI refusal; fixed `nvfortran -i8` DWARF `uses_mpi` detection via x86_64 `.plt`/`.text` call inspection, added `-integer-size 64` / `-integer-size:64` producer checks, and added Intel `ifx` `<mod>_mp_<proc>_` demangling.
- **VS Code Remote-SSH & DAP server (`mpidbg dap`):** Debug Adapter Protocol server over stdio bridging `SessionController` / `CommandEngine` (launch, Slurm/PBS attach, ELF core triage, breakpoints, single-rank stepping, collapsed locals, disassembly, Debug Console REPL) with custom `mpidbg/*` endpoints and a Remote-SSH VS Code extension (`editors/vscode/`) rendering Parallel Stack Tree, Cross-Rank Sparklines, and MPI Message Queues / Deadlock Graph webviews with zero X11 forwarding.

## [0.1.0] - 2026-12-25

Initial release of `mpidbg`, an open-source scalable parallel debugger for MPI programs on HPC clusters.

### Highlights
- **Core architecture:** Pure-Rust coordinator, K-ary overlay tree, node daemon, GDB/MI2 driver, DWARF/CFI `x86_64` stack unwinder, and `ratatui` terminal UI, paired with thin dependency-free C99/C11 preload shims (`libmpidbg_crash_guard.so`, `libmpidbg_heap_tracker.so`, `libmpidbg_heap_tracker_static.a`, and launch-compiled `PMPI` message-queue tracker). Drives `gdb`, `cuda-gdb`, and `rocgdb` strictly out-of-process over `--interpreter=mi2` with zero GPL linkage and zero forbidden host library dependencies.
- **Launch & attach:** Launches `mpirun`, `mpiexec`, and `srun` jobs across Open MPI 4/5, MPICH, and Cray MPICH; live attach for Slurm (`attach --job`) and experimental OpenPBS (`attach --pbs-job`). Read-only prefix installs supported (`scripts/install.sh`).
- **Whole-job debugging:** Process-set algebra (`$all`, `$stopped`, `$faulting`, `$outliers`, `comm(...)`, `cart[...]`), parallel stack tree (`stree`), cross-rank comparison/statistics/sparklines/histograms, conditional breakpoints, barrier/tracepoints, watchpoints, distributed array slicing/export, and `rr` reverse debugging.
- **Crash, hang & MPI deadlock triage:** Pre-teardown crash trapping (`crash_guard.so`), value provenance, unwound library error capture (`raise`), `msgq_tracker.c` with C and Fortran (`_`, `_f08_`, `_f08ts_`) wrappers covering point-to-point, `MPI_Probe`, `MPI_Sendrecv_replace`, collectives (`Scan`, `Exscan`, `Reduce_scatter*`), collective MPI-IO (scoped to `MPI_COMM_WORLD` group membership), one-sided RMA (including shared/dynamic windows), persistent requests, and communicator constructors. Pre-launch DWARF check rejects 8-byte default `INTEGER` Fortran binaries on 4-byte `MPI_Fint` MPI builds (`MPIDBG_ALLOW_FORTRAN_INT8=1` override).
- **Memory debugging:** Per-rank heap tracking across C, C++ (`new`/`std::vector`), Fortran (`ALLOCATE`), anonymous `mmap`/`munmap`, and custom pool allocators; offline exit leak reports with CSV export; `--heap-check` (`fast`, `balanced`, `thorough`, `guard-before`, `guard-after`, `free-protect`); suppressions; cross-rank `ptrinfo`; live attach injection (`attach --heap`, `heap enable`) and static-link archive (`mpidbg heap-link-flags`); per-device CUDA and ROCm/HIP GPU memory tracking; CUDA `compute-sanitizer` aggregation (`--gpu-memcheck`); pre-OOM `--mem-threshold`; and ASan/UBSan aggregation.
- **Python + MPI:** Merged native and Python frames for `mpi4py` across CPython 3.12, 3.13, 3.14, and free-threaded 3.14t (including worker-thread `co_tlbc`), gated in CI.
- **AI agent & MCP integration:** One-shot `--agent` (Markdown digest) and `--agent --json` (`schema_version = 1`), persistent `mpidbg session` server over `0600` `SO_PEERCRED` Unix sockets, differential tracing (`diff-run`), jittered race amplification (`--repeat --jitter`), built-in stdio MCP server (`mpidbg mcp`), and `skills/mpidbg/SKILL.md`.
- **Security & scale hardening:** `PROTOCOL_VERSION = 5` fixed-size 3-flight mutual HMAC-SHA256 overlay handshake and per-frame directional HMAC-SHA256 + sequence numbers (pure Rust, no OpenSSL); `SO_PEERCRED`-narrowed `PR_SET_PTRACER`; parent-death `SIGCONT` attach watchdog; `O_NOFOLLOW` marker/shm handling; strict per-node GDB spawn/LRU pool budgets with attach/detach/exit timeouts and frame/thread LWP restoration across eviction; unambiguous same-basename source disambiguation and multi-return `main()` exit-line analysis.
- **Packaging:** Release tarballs (`manylinux_2_28`), Python wheels, Tcl environment modulefile, Spack overlay recipe, and bundled `THIRD_PARTY_NOTICES`.

### Known Limitations & Experimental Support
- **Unencrypted overlay payloads:** Overlay traffic is mutually authenticated and integrity-protected per frame via HMAC-SHA256, but payloads are not encrypted (see `SECURITY.md`).
- **GPU CI:** NVIDIA CUDA (`cuda-gdb`, `compute-sanitizer`) and AMD ROCm (`rocgdb`, HIP heap tracking) are verified on real GPU hardware, not on hosted CI runners.
- **`aarch64` Linux (experimental):** Builds and smoke-tests ship, but the fast native unwinder is `x86_64` Linux only; `aarch64` falls back to GDB stacks and lacks automated ARM CI execution.
- **PBS attach (experimental):** Single-node OpenPBS is exercised in nightly CI; multi-node PBS (`pbsdsh`/`ssh`) and PBS Pro/Torque are unverified.
- **Fortran compilers:** `gfortran` and Cray Fortran are verified; `ifx` and `nvfortran` are untested.
- **MCP server:** Handles one call at a time without cancellation.
