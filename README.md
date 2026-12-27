<h1 align="center">mpidbg</h1>

<p align="center">
  <b>An open-source parallel debugger for MPI programs on HPC clusters.</b><br>
  Split-pane terminal UI, scriptable CLI, C / C++ / Fortran / Python, CUDA and ROCm.
</p>

<p align="center">
  <a href="https://github.com/OP-DSL/mpidbg/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/OP-DSL/mpidbg/actions/workflows/ci.yml/badge.svg"></a>
  <a href="https://github.com/OP-DSL/mpidbg/actions/workflows/mpi.yml"><img alt="MPI" src="https://github.com/OP-DSL/mpidbg/actions/workflows/mpi.yml/badge.svg"></a>
  <a href="LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-blue"></a>
  <img alt="Rust" src="https://img.shields.io/badge/core-Rust-orange">
  <img alt="MPI" src="https://img.shields.io/badge/MPI-Open%20MPI%20%7C%20Cray%20MPICH-green">
  <img alt="GPU" src="https://img.shields.io/badge/GPU-CUDA%20%7C%20ROCm-76b900">
</p>

<p align="center">
  <img src="docs/demos/svg/outliers.svg" alt="mpidbg terminal UI: 16 ranks stop at a breakpoint and one key focuses the single rank whose value is NaN" width="100%">
</p>

Debugging an MPI job usually means attaching `gdb` to one rank at a time and guessing which one matters.
`mpidbg` treats the whole job as one program: you set a breakpoint once, and every rank stops. Ranks that
look the same are grouped, ranks that differ stand out, and a crash, hang or deadlock is explained in terms of
ranks rather than processes.

It launches your normal command (`mpirun`, `srun`, ...) and drives the `gdb`, `cuda-gdb` or `rocgdb` already
installed on the cluster. Nothing has to be installed on the compute nodes beyond the debugger binaries.

## See it work

Every animation is a real session in the terminal UI, recorded on a cluster from a short script
([`docs/demos/`](docs/demos/)).

### Which of 16 ranks went wrong?

The animation at the top: sixteen ranks stop at a breakpoint after `:break rank_outlier.c:37` and `c`. The
Locals pane shows `residual` for every rank at once and flags `NaN! [8]`; one key (`o`) focuses just that rank
(the `$outliers` group).

### A crash in one rank out of four

<img src="docs/demos/svg/crash.svg" alt="mpidbg TUI: a SIGSEGV in rank 2 splits the stack tree, jumps the source pane to the faulting line and focuses that rank" width="100%">

One rank dereferences a null pointer. When it faults, the status bar counts it (`1 faulting`), the Parallel Stack
Tree splits into the three ranks waiting in `MPI_Barrier` and `corrupt` on rank 2 (marked with a star), the Source
pane jumps to the faulting line, and the console names the rank, signal and line. The other three ranks are
paused, not killed. `:print g_ptr` then shows the null pointer on the faulting rank.

### Finding an MPI deadlock

<img src="docs/demos/svg/deadlock.svg" alt="mpidbg TUI: pausing a hung job and opening the message-queue view, which shows the cycle 0 -> 3 -> 2 -> 1 -> 0" width="100%">

Every rank calls `MPI_Recv` before `MPI_Send`, so the job hangs. Press `p` to pause it (all four ranks sit in
`MPI_Recv`), then `m`: the message-queue view names the wait-for cycle (`0 -> 3 -> 2 -> 1 -> 0`) and what each
rank is waiting for (`MPI_Recv <- 3 tag 0`, ...). It also reports mismatched collectives and receives that are
waiting on the wrong tag.

### A fault inside a GPU kernel

<img src="docs/demos/svg/gpu.svg" alt="mpidbg TUI: a CUDA illegal address in rank 1 is shown with the kernel's device, block and thread" width="100%">

A CUDA kernel on rank 1 writes through a null device pointer. The fault is attributed to that rank alone; a `GPU:`
line shows the kernel, device, SM, warp, lane, block and thread, and the Locals pane shows the kernel thread's
variables. The same works for AMD GPUs through `rocgdb`.

## Features

| Area | What you get |
|---|---|
| **Whole-job control** | One command applies to a *process set*: `@[0-3,7] print x`, `focus $faulting`, set algebra over `$all`, `$stopped`, `$outliers`, ... |
| **Parallel stack tree** | Ranks are merged by call path (like STAT), so 1000 ranks in `MPI_Allreduce` and 2 stragglers read as two branches. |
| **Cross-rank values** | Per-rank `print`, statistics, outlier detection with NaN/Inf handling, sparklines, histograms; `compare` two runs or decompositions. |
| **MPI awareness** | Message queues (pending sends, posted receives, unexpected messages), wait-for-graph deadlock detection, communicators, Cartesian topologies, RMA windows. |
| **Crash and hang triage** | SIGSEGV/SIGABRT/SIGFPE/stack overflow/early exit are attributed to ranks; `interrupt` + `deadlock` explains a hang; `--offline` writes an HTML/JSON report from inside a batch job. |
| **Breakpoints that fit MPI** | Per-rank conditional breakpoints, barrier points, non-stopping tracepoints, watchpoints across rank sets. |
| **Languages** | C, C++, Fortran (`gfortran`, `nvfortran`, `flang`, `ifx`), Python (`mpi4py`, PyTorch) with native frames, OpenMP threads per rank. |
| **GPUs** | CUDA (`cuda-gdb`) and HIP/ROCm (`rocgdb`): device focus, kernel breakpoints, fault attribution to the offending rank. |
| **Arrays and memory** | Stitch distributed arrays and export slices (heatmap / NumPy); heap tracking, allocation sites & exit leak reports (`--heap`), zero-rebuild heap checks (`--heap-check`), `ptrinfo`, suppressions, pre-OOM guard (`--mem-threshold`), GPU memory (`heap gpu`, `--gpu-memcheck`), and ASan/UBSan aggregation. |
| **Reverse debugging & core files** | Record each rank with [`rr`](https://rr-project.org) and step *backwards*, or triage post-mortem ELF core dumps with `mpidbg core ./app cores/`. |
| **Terminal UI & VS Code** | Split-pane TUI (source, stack tree, locals, console, GDB-style keys) plus `mpidbg dap` and a Remote-SSH VS Code extension (`editors/vscode/`) with Parallel Stack Tree, Sparklines, and Message Queues panels. |

The [User Guide](docs/USER_GUIDE.md) documents every command.

## Built for use by AI agents

Debugging a parallel job is slow work that an AI coding agent can do well if the tool gives it short, predictable
text instead of a screen to look at. `mpidbg` is designed with that in mind:

- **No terminal needed.** `mpidbg --cli` is a plain line-mode REPL, `--batch -x session.dbg` runs a command file
  and exits (non-zero on error, `-cmd` to tolerate one), `--offline` triages a whole job from inside a batch
  script and writes `report.html` plus machine-readable `report.json`, **`mpidbg --agent`** prints a
  `< 1,500`-token Markdown triage digest (and **`mpidbg --agent --json`** emits a `schema_version = 1` JSON digest),
  and **`mpidbg mcp`** exposes typed JSON-RPC 2.0 MCP tools over stdio (`triage_run`, `session_*`, `why_diverged`, `deadlock`).
- **Persistent background sessions for multi-turn tool calls.** `mpidbg session start --id s1 -- mpirun ...` keeps
  the job alive in the background over a `0600` `SO_PEERCRED`-verified Unix socket so an agent can issue fast (~20–50 ms) `mpidbg session exec --id s1 "<cmd>"`
  calls (`why-diverged`, `diff-ranks [0-2] [3]`, `frame user`, `up`, `locals`, `deadlock`) without relaunching `mpirun`/`srun`.
- **Output that fits in a context window.** Ranks with identical results are grouped (`[0, 2-3]: x = 256`,
  `[1]: x = 192`), stacks are merged into a tree, `why-diverged` automatically pinpoints the user frame and local
  variables where ranks branched (with `@entry` recovery on `-O2` builds), and `outliers`, `deadlock` and crash triage return the answer ("rank 5",
  "cycle 0 -> 3 -> 2 -> 1 -> 0", `INCOMPLETE COLLECTIVE`, `COLLECTIVE PARAMETER MISMATCH`) rather than one log per process.

See the **[AI Agent Guide (`docs/AGENT_GUIDE.md`)](docs/AGENT_GUIDE.md)** and the installable **[`skills/mpidbg/SKILL.md`](skills/mpidbg/SKILL.md)** (Claude Code, Antigravity, Cursor, Codex).
- **Expected behaviour is executable.** [`tests/scenarios/`](tests/scenarios/) pairs each buggy program with a
  scripted session and the exact output the debugger must give.

## Quick start

You need `gdb` on the cluster (plus `cuda-gdb` or `rocgdb` for GPU codes) and Rust 1.90 or newer to build.
Tarball, Python wheel, Spack and environment modules: [`docs/INSTALL.md`](docs/INSTALL.md).
Build where your MPI lives, e.g. a login node:

```bash
git clone https://github.com/OP-DSL/mpidbg.git
cd mpidbg
curl https://sh.rustup.rs -sSf | sh          # once, user space, no root
cargo build --release --locked --bins        # -> target/release/{mpidbg,mpidbg-daemon}
export PATH="$PWD/target/release:$PATH"      # keep mpidbg and mpidbg-daemon next to each other
```

Compile your program with `-g` (and `-O0` or `-O1` for reliable locals), then wrap your normal launch line:

```bash
mpidbg run -- mpirun -np 8 ./app             # terminal UI
mpidbg run -- srun -n 16 ./app               # inside a Slurm allocation
mpidbg --cli run --msgq -- mpirun -np 8 ./app   # line-mode REPL, with MPI message-queue tracking
mpidbg attach --job 123456                   # attach to a job that is already running
mpidbg core ./app ./cores/                   # post-mortem triage of ELF core dumps
```

Ranks are held before `main`; set breakpoints and press `c` to continue. In the UI: `:` opens the command
prompt, `Tab` switches pane, `n`/`s`/`f` step, `o` in the Locals pane focuses the outliers, `m` shows message
queues, `q` quits. Every key is shown (and clickable) in the bar at the bottom.

Non-interactive use, for scripts and batch jobs:

```bash
mpidbg --batch -x session.dbg run -- srun -n 4 ./app
mpidbg --offline -o report --hang-timeout 30 run -- srun -n 64 ./app   # triage report, no terminal needed
```

## Where it runs

Developed and tested on real HPC clusters as well as CI:

| Platform | MPI / launcher | GPU |
|---|---|---|
| Linux `x86_64` (RHEL/Rocky, Ubuntu) | Open MPI 4.1 / 5.0 (`mpirun`, `srun`), MPICH (`mpiexec`) | NVIDIA CUDA (`cuda-gdb`, `compute-sanitizer`) |
| HPE Cray EX (SLES / RHEL) | Cray MPICH (`srun`), Cray PE | AMD ROCm (`rocgdb`, HIP) |

Launching works under any scheduler that starts MPI jobs with `mpirun`, `mpiexec` or `srun`. Attaching to a job that is already
running is supported for Slurm and, experimentally, PBS (OpenPBS / PBS Professional / Torque): see [`docs/PBS.md`](docs/PBS.md).

### Support matrix & current limitations

What has actually been run, and what has not:

- **Exercised:** `x86_64` and `aarch64` Linux; GDB 8.2 through GDB 16; Open MPI 3.1.5 (NVHPC), 4.1, and 5.0 (`mpirun`, `srun`), Intel MPI 2021.11, MPICH, and Cray MPICH on HPE Cray EX systems; Slurm launch and live attach; Yama `ptrace_scope=1` launch mode (CI); C, C++, and Fortran (`gfortran`, Cray Fortran, Intel `ifx` 2024.0.2, and NVIDIA `nvfortran` 23.11-0); NVIDIA CUDA (`cuda-gdb`, `compute-sanitizer`) and AMD ROCm (`rocgdb`, HIP); read-only prefix installs (`./scripts/install.sh`).
- **Not verified:** LLVM `flang` and anything beyond the tested Open MPI / Intel MPI / MPICH / Cray MPICH releases. Known GDB limitation: `nvfortran` pointer-to-section variables (`pview => line(2:4)`) are mis-read by GDB 8.2 and 16.
- **Architecture:** the fast native `.eh_frame` CFI stack unwinder (`mpidbg-unwind`) supports both Linux `x86_64` and Linux `aarch64` (including `rt_sigreturn` frame recovery and AAPCS64 frame-pointer fallback; set `MPIDBG_FORCE_GDB_STACKS=1` to force GDB backtraces). On `aarch64` Linux, CI builds and runs the unit tests, Open MPI scenario suite, and core CPU E2E suite on native `ubuntu-24.04-arm` runners.
- **Python stacks:** CPython `3.12`, `3.13`, `3.14`, and free-threaded `3.14t` (including worker-thread `co_tlbc` and tail-call interpreter frames) on `x86_64` are exercised live in CI (`tests/e2e_python_mpi.sh`). Other versions log a one-time warning (visible with `MPIDBG_DAEMON_LOG`) and show native frames only.
- **Fortran PMPI (`run --msgq`):** `use mpi` / `mpif.h`, `use mpi_f08`, and Cray `_f08ts_` bindings wrap point-to-point, `MPI_Probe`, `MPI_Sendrecv_replace`, collectives (including `MPI_Scan`, `MPI_Exscan`, and `MPI_Reduce_scatter*`), collective MPI-IO (recorded on `MPI_COMM_WORLD` when the file's group matches world's), one-sided RMA (including shared and dynamic windows), persistent requests, and communicator constructors. Default `INTEGER` must be 4 bytes on 4-byte `MPI_Fint` MPI builds (8-byte default `INTEGER` Fortran executables are detected via DWARF and refused before launch; set `MPIDBG_ALLOW_FORTRAN_INT8=1` to override when the 8-byte `INTEGER` code does not call MPI). A Fortran MPI library loaded with `dlopen(RTLD_LOCAL)` makes the tracker abort the program with a message instead of skipping calls.
- **Memory debugging:** per-rank heap tracking and call-site attribution across C, C++ (`new`/`std::vector`), Fortran (`ALLOCATE`), anonymous `mmap`/`munmap`, and custom pool allocators (`--heap`, `heap sites`, `--heap-custom-alloc`: build with `-fno-omit-frame-pointer` for multi-frame call chains); offline exit Memory Leak Reports with CSV export (`--leak-report-csv`, `--leak-report-top-*`); preloaded heap error checking without rebuild (`--heap-check fast|balanced|thorough|guard-before|guard-after|free-protect|interval=N`); heap error & leak suppressions (`--heap-suppress`, `heap suppress`); cross-rank pointer classification (`ptrinfo`); attach-time injection (`attach --heap`, `heap enable`) and static-link archive (`mpidbg heap-link-flags`); per-device CUDA and HIP GPU memory tracking (`heap gpu`, verified on NVIDIA CUDA 12.3 and AMD ROCm/HIP) and CUDA 12 `compute-sanitizer` cross-rank aggregation (`--gpu-memcheck`); pre-OOM node memory thresholds (`--mem-threshold 85%` / `16G`: the stop pauses every rank of the node); and ASan/UBSan aggregation (`--sanitizers`).
- **Security:** the overlay between daemons performs a 3-flight mutual HMAC-SHA256 handshake with authenticated mode negotiation and encrypts every frame by default using pure-Rust RFC 8439 ChaCha20-Poly1305 AEAD (`PROTOCOL_VERSION = 7`, zero OpenSSL dependency; set `MPIDBG_OVERLAY_ENCRYPT=0` for HMAC-SHA256 authentication only). See [`SECURITY.md`](SECURITY.md) for what is and is not protected.
- **PBS attach:** validated against single-node OpenPBS in nightly CI; multi-node PBS (`pbsdsh`/`ssh`) and PBS Pro/Torque are experimental.

## How it works

```
 mpidbg (front end: TUI / CLI)
   └─ coordinator ── K-ary overlay tree ── node daemons ── gdb / cuda-gdb / rocgdb  (one per rank, over GDB/MI)
```

- **Summaries travel up the tree, not raw data.** Each level merges equivalent results (same stack, same
  value), so the front end receives a small summary however many ranks there are. Process sets are compressed
  bitmaps.
- **GDB stays a separate process.** `mpidbg` speaks GDB/MI over pipes to the debugger the cluster already
  provides. That keeps GPL code out of this Apache-2.0 codebase, and supports whatever compilers and GPUs your
  `gdb` supports.
- **A Rust core with thin C shims.** No `ncurses`, `zmq`, `libdw` or `openssl` is needed on the cluster.

Details: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Tested against real bugs

[`tests/scenarios/`](tests/scenarios/) holds small buggy MPI and GPU programs (null write, failed `assert`,
divide by zero, stack overflow, early exit, busy-loop hang, receive deadlock, skipped collective, tag mismatch,
NaN divergence, CUDA illegal address, GPU kernel hang, ...). Each has a scripted debugging session and the output the
debugger must produce:

```bash
./tests/run_scenarios.sh                  # CPU scenarios (inside a Slurm allocation)
./tests/run_scenarios.sh gpu_kernel_hang  # GPU scenarios need a GPU node (CUDA or HIP)
```

## Documentation

- [Install Guide](docs/INSTALL.md): tarball, Python wheel, Spack, environment modules, and source builds
- [User Guide](docs/USER_GUIDE.md): build, run, every command, TUI keys, key bindings
- [AI Agent Guide](docs/AGENT_GUIDE.md): `--agent` triage mode, `mpidbg session` server, `why-diverged` / `diff-ranks` playbooks, and drop-in skill prompt
- [Architecture](docs/ARCHITECTURE.md): tree, wire protocol, GDB/MI driver
- [PBS support](docs/PBS.md): launching and attaching under OpenPBS / PBS Professional / Torque
- [Continuous integration](docs/CI.md): what runs on GitHub, what is gated, what is not covered
- [Security](SECURITY.md): multi-tenant cluster threat model and overlay authentication
- [Changelog](CHANGELOG.md): release notes

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for contributor guidelines and [`SECURITY.md`](SECURITY.md) for the multi-tenant cluster security model. Bug reports and feature requests are welcome via GitHub Issues.

## License

[Apache-2.0](LICENSE) (the unmodified text from <https://www.apache.org/licenses/LICENSE-2.0.txt>).
Copyright 2026 Istvan Reguly and mpidbg contributors. Third-party Rust crate notices are bundled as `THIRD_PARTY_NOTICES` in release tarballs and wheels. `gdb`, `cuda-gdb` and `rocgdb` are GPL programs that `mpidbg`
runs as separate processes; no GPL code is linked into it.
