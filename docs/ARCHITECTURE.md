# `mpidbg` System Architecture

> **Status:** Authoritative Baseline (Rust Core + Out-of-Process GDB/MI2 + Minimal Host Dependencies)
> **Related Docs:** [`SECURITY.md`](../SECURITY.md) | [`docs/INSTALL.md`](INSTALL.md) | [`docs/USER_GUIDE.md`](USER_GUIDE.md)

---

## 1. Core Architectural Invariants

Every component in this repository MUST adhere to four invariants:

1. **Language Stack (Rust Core + Thin C Shims):**
   - Coordinator, overlay tree router, node debug daemon, `GDB/MI` client, DWARF stack symbolizer, CLI, and DDT-inspired TUI are written in **Rust** (`tokio` + `ratatui` + `roaring` + `gimli` + `object`).
   - Only tiny runtime shims that *must* execute inside target C/Fortran processes (`LD_PRELOAD` crash/signal guard, heap tracker, optional `PMPI` request/communicator tracker) are written in **C99/C11** with zero external dependencies beyond standard `libc`/`libdl`.
2. **Debugger Coupling (Pure Out-of-Process `GDB/MI2`):**
   - Node daemons spawn the cluster's installed `gdb`, `cuda-gdb`, or `rocgdb` as child OS processes using `--interpreter=mi2 --nx --quiet`.
   - **Why `mi2` (not `mi3` or `DAP`):** Enterprise HPC OS images (such as Rocky Linux 8 / RHEL 8, shipping `GDB 8.2`) do not support `mi3` or built-in `DAP`. `GDB/MI2` works uniformly across `GDB 8.2`–`16.x`, NVIDIA `cuda-gdb`, AMD `rocgdb`, and Intel `gdb-oneapi`.
   - **Strict `GPLv3` Isolation:** Never link `libbfd`, `libopcodes`, or GDB C++ internals into `mpidbg` binaries, and do not depend on in-process GDB Python plugins. This keeps `mpidbg` cleanly licensed (`Apache-2.0`) so `mpidbg-daemon` can legally `dlopen()` any cluster MPI's `mqs_*` shared library (open-source or vendor-proprietary).
3. **Minimal Host-System Library Dependencies:**
   - Compiled `mpidbg` and `mpidbg-daemon` binaries must link **only** baseline POSIX/Linux glibc libraries (`libc`, `libm`, `libpthread`, `libdl`, `librt`)—or `musl` for fully static builds.
   - **Forbidden host `.so` link dependencies:** Do *not* link host `libncurses`, `libssl`/`openssl`, `libzmq`, `libdw`/`libelf`, `libunwind` (C), `libpmix` (compile-time link), or `MRNet`/`Dyninst`.
   - Optional cluster plugins (`libompi_dbg_msgq.so`, `libpmix.so`, `libompd.so`) may **only** be loaded dynamically via runtime `dlopen()` with graceful fallback when absent.
4. **Mid-Scale Simplicity, Exascale-Ready Data Structures:**
   - Default overlay topology is a **`K`-ary TCP/Unix tree (`K = 32`)**: for `<= 32` compute nodes (`~1,000–4,000` ranks), depth is `1` (direct coordinator $\leftrightarrow$ node daemon connections, trivial to operate and debug); above `32` nodes, internal node daemons forward and reduce subtrees automatically without changing wire messages.
   - Every overlay link runs a fixed-size 3-flight mutual HMAC-SHA256 handshake (`PROTOCOL_VERSION = 7`) with authenticated cipher mode negotiation, encrypting every frame by default with pure-Rust RFC 8439 ChaCha20-Poly1305 AEAD (`MPIDBG_OVERLAY_ENCRYPT=0` falls back to directional HMAC-SHA256 authentication only) before LZ4/bincode decoding — zero OpenSSL dependency (see [`SECURITY.md`](../SECURITY.md)).
   - All rank sets (`pset`) use compressed **`RoaringBitmap`** (`roaring` crate) from day one, and full execution coordinates carry `(JobId, Rank, ThreadId, GpuCoord)` so OpenMP, CUDA/ROCm warps/wavefronts, and multi-job comparisons require no protocol rewrite.

---

## 2. Crate & Directory Layout

```text
mpidbg/
├── docs/                     # Install, user, agent, architecture, PBS, CI guides & demos
├── packaging/                # Third-party notice generator, modulefile, Spack recipe, wheel builder
├── scripts/                  # install.sh
├── skills/                   # Installable agent skill (skills/mpidbg/SKILL.md)
├── Cargo.toml                # Rust workspace root
├── Cargo.lock                # Committed lockfile for reproducible --locked builds
├── crates/
│   ├── mpidbg-protocol/      # Wire messages, HMAC-SHA256 auth, pset RoaringBitmaps, ExecutionCoord
│   ├── mpidbg-core/          # Prefix-tree stack merger, Welford stats, pset algebra, Tarjan SCC
│   ├── mpidbg-gdbmi/         # Async tokio GDB/MI2 lexer, parser & process driver (gdb/cuda-gdb/rocgdb)
│   ├── mpidbg-unwind/        # Node-shared ELF/DWARF5 symbolizer (`gimli` + `object`) & `/proc` reader
│   ├── mpidbg-daemon/        # Compute-node daemon (1 per node: rank discovery, GDB pool, mqs_* loader)
│   ├── mpidbg-coord/         # Head/login coordinator (WLM bootstrap, K-ary tree root, session engine)
│   ├── mpidbg-tui/           # DDT-inspired split-pane terminal UI (`ratatui` + `crossterm`)
│   └── mpidbg-cli/           # Top-level `mpidbg` binary (TUI, REPL, `--offline`, `--agent`, `mcp`)
├── shims/
│   ├── crash_guard/          # Tiny C99 LD_PRELOAD fault-hold & core-storm preventer
│   ├── heap_tracker/         # Optional C99/C11 LD_PRELOAD / static heap & GPU memory tracker
│   └── pmpi_tracker/         # Optional C99/C11 LD_PRELOAD PMPI queue/communicator tracker (`run --msgq`)
└── tests/
    ├── mpi_fixtures/         # C, C++, Fortran, CUDA, and HIP MPI test targets
    ├── py_fixtures/          # Python + mpi4py frame-stitching fixtures
    ├── scenarios/            # Executable fault scenarios (.c/.cu/.scn)
    └── tier_a_mbb/           # Curated MPI-Bug-Bench diagnostic corpus
```

---

## 3. End-to-End Runtime Flow

```mermaid
flowchart LR
    subgraph Terminal["User SSH Session"]
        TUI["mpidbg TUI (Ratatui) / CLI REPL"]
    end

    subgraph Login["Login or Allocation Head Node"]
        Coord["mpidbg-coord (Tree Root, pset Engine, Wait-For Solver)"]
    end

    subgraph Nodes["Slurm Compute Nodes (1 mpidbg-daemon per Node)"]
        D0["Node 0 Daemon"]
        D1["Node 1..M Daemon"]
        Cache["Shared ELF/DWARF Cache (`gimli`)"]
        GDB["Lazy / Multi-Inferior GDB-MI2 Pool (`gdb` / `cuda-gdb` / `rocgdb`)"]
        MQS["`dlopen(libompi_dbg_msgq.so)`"]
        Ranks["Local MPI Ranks 0..P-1"]

        D0 --> Cache
        D0 --> GDB
        D0 --> MQS
        GDB --> Ranks
        MQS -.->|"Memory read callbacks"| GDB
    end

    TUI <-->|"In-process channel or local socket"| Coord
    Coord <-->|"K-ary Tree (bincode + LZ4)"| D0
    Coord <-->|"K-ary Tree (bincode + LZ4)"| D1
```

### Bootstrap Modes (Zero Compile-Time Host Library Dependencies)

1. **Wrapper Launch Mode (`mpidbg run -- mpirun -np 16 ./app` or `mpidbg run -- srun -n 16 ./app`):**
   - `mpidbg` starts the coordinator TCP listener (or SSH-forwarded port) and injects a lightweight wrapper (`mpidbg-launch-shim` or `LD_PRELOAD`) around target ranks.
   - On each compute node, rank-local wrappers elect **one** `mpidbg-daemon` per node via an atomic Unix domain socket lock (`/tmp/mpidbg-<job>-<uid>.sock`), register their `(PID, MPI_Rank, Local_Rank)` with the local node daemon, and pause on a stop barrier before `main` (or right inside `MPI_Init`) so breakpoints can be planted prior to execution.
   - Works identically across Open MPI 5 (`prterun`), Open MPI 4 (`orterun`), MPICH (`hydra`), and Slurm `srun` with **zero** compile-time `libpmix` dependency.
2. **Live Slurm Attach Mode (`mpidbg attach --job <SLURM_JOB_ID>`):**
   - Queries `scontrol show hostnames` for allocated nodes of `<SLURM_JOB_ID>`.
   - Launches `1` `mpidbg-daemon` per allocated node via `srun --jobid=<id> --overlap --ntasks-per-node=1 mpidbg-daemon ...` (with SSH fallback if `--overlap` is restricted).
   - Each node daemon scans `/proc/<pid>/environ` for processes owned by `$UID` belonging to `SLURM_JOB_ID`, extracting global MPI rank from `PMIX_RANK`, `OMPI_COMM_WORLD_RANK`, `PMI_RANK`, or `SLURM_PROCID`.
   - Also supports classic `MPIR_Breakpoint` proctable extraction against `srun` (verified on Slurm `23.11+`).

### Two-Tier Memory & Process Budget on Compute Nodes

Spawning `64`–`128` separate `gdb` processes simultaneously on a compute node—each parsing a `200 MB–1 GB` C++/Fortran/CUDA DWARF binary—can exhaust compute-node RAM and stall for tens of seconds. `mpidbg` controls node memory and startup latency through three layers:
1. **Node-Shared DWARF Symbolizer & Zero-GDB Reads (`mpidbg-unwind`):** Parses target ELF/DWARF sections **once per compute node** in Rust (`object` + `gimli`) for Parallel Stack Tree (`C5`) unwinding, symbolication, and divergent-global inspection via `/proc/<pid>/mem` without spawning GDB.
2. **Representative-Rank GDB Inspection (`why-diverged` / `--agent`):** Above `MPIDBG_REP_THRESHOLD` ranks (default `16`; `0` = inspect all), `why-diverged` uses the zero-GDB stack tree to pick representative ranks from each divergent branch / leaf equivalence class (plus all `$faulting` ranks) so a 2-branch 512-rank hang attaches GDB to 4 ranks instead of 512, while globals are still checked across 100% of ranks.
3. **Bounded Per-Node GDB Concurrency & LRU Pool (`mpidbg-daemon`):** Simultaneous GDB spawns are capped by a per-node semaphore (`MPIDBG_GDB_ATTACH_PAR`, default `4..=16`) after prewarming mapped files once into page cache. Active idle GDB sessions per node are capped by `MPIDBG_MAX_GDB_PER_NODE` (default `32`; `0` = unlimited): when full, the least-recently-used idle, unpinned rank (no breakpoints/watchpoints/faults/GPU/`rr`) is frozen with `SIGSTOP`, detached cleanly, and transparently re-attached if later inspected. Multi-inferior `GdbSession::add_inferior` is supported at the MI layer (`mpidbg-gdbmi`) as a future optimization.

---

## 4. DDT-Inspired TUI Specification (`mpidbg-tui`)

```text
┌─ mpidbg v0.1 ─ Job 4821 (16 ranks / 2 nodes) ─ Focus: $all [14 stopped, 2 running] ──┐
│ Ranks: [0██████████████13][14░░15]  Groups: [*all(16)] [$workers(14)] [$outliers(2)] │
├───────────────────────────┬──────────────────────────────────┬───────────────────────┤
│ Parallel Stack Tree       │ Source: src/solver.f90:142       │ Locals & Sparklines   │
│ ▼ main [0-15] (16)        │  139   do iter = 1, max_iter     │ iter     = 48 [0-15]  │
│   ▼ timestep [0-15] (16)  │  140     call halo_exchange(u)   │ dt       = 1.25e-4    │
│     ├─► MPI_Allreduce     │ ●141     resid = norm2(du)       │ resid    ▁▁▁▁▁▁▁█▁▁   │
│     │   solver.f90:145    │ ►142►14  if (resid < tol) exit   │   min=1.1e-6 (r0)     │
│     │   ranks [0-6,8-15]  │  143     call precondition(du)   │   max=NaN!   (r7,r12) │
│     └─► precondition      │  144   end do                    │ u(1:4,1) [alloc 128²] │
│         precond.f90:88    │ ►145►14  call MPI_Allreduce(...) │ gpu_dev  = 0..3       │
│         ranks [7,12] ★    │  146                             │                       │
├───────────────────────────┴──────────────────────────────────┴───────────────────────┤
│ [F5] Cont  [F6] Pause  [F10] Next  [F11] Step  [F8] MsgQueues  [Tab] Pane  [:] Cmd   │
│ dbg($all)> focus $outliers                                                           │
└──────────────────────────────────────────────────────────────────────────────────────┘
```

Key interactive bindings linking features together:
- Selecting any node in **Parallel Stack Tree** + pressing `Enter` focuses that branch's rank bitmap (`C5` $\rightarrow$ `C4`).
- Selecting a variable with `NaN` or an outlier bar in **Locals & Sparklines** opens Cross-Rank Comparison and lets the user create `$outliers` (`I2` $\rightarrow$ `C4`).
- Pressing `F8` opens the **MPI Message Queue & Deadlock Cycle Viewer** (`I1`) as an overlay (`Esc` closes, `r` refreshes); deadlocked ranks and cycle edges are red and `$deadlocked` becomes a process-set tab.
- Python ranks: when a thread's native stack contains `_PyEval_EvalFrameDefault` or a CPython 3.14+ tail-call interpreter frame (`_TAIL_CALL_*`), the daemon reads the CPython `3.12` / `3.13` / `3.14` / `3.14t` frame chain out of process (`/proc/<pid>/mem`, `_PyRuntime` thread list and `debug_offsets`, `co_linetable` / `co_tlbc` decoding) and splices `script.py:line func` frames in place of the eval frames, hiding CPython plumbing (`_Py*`, `pyrun_*`, vectorcall shims). The result is one tree: `<module> -> run -> Solver.step -> c_kernel -> MPI_Allreduce`. Other CPython versions fall back to native frames. The crash guard finds `MPI_Init_thread` in a `RTLD_LOCAL` libmpi (`mpi4py`).
- Thread-qualified scopes: `@[0-3].omp print x`, `[2].t3 bt`, `@$workers.main locals`. `.main` is the leader thread, `.omp` every OpenMP worker, `.tN` GDB thread N; values that differ between a rank's threads print as `t4=1, t5=2`. Qualifiers apply to `print`, `locals` and `bt` only (daemon `OnThread`).
- In the Locals pane, `v` opens the **Cross-Process Comparison** modal for the selected variable: a histogram over value bins (one bin per distinct value, or 12 equal-width bins), NaN/Inf/non-numeric bins in red, and a per-rank table (`Tab` toggles, `s` sorts by rank/value, jobs above 4096 ranks get the histogram only). `Enter` or a mouse click on a bin/row closes the modal and runs `focus <ranks>`.

### GPU device debugging
- **Debugger choice:** `mpidbg-gdbmi::select_gdb_for_exe` detects CUDA fat binaries / `libcudart` and HIP `.hip_fatbin` / `libamdhip64` and picks `cuda-gdb` / `rocgdb` (`PATH`, then `CUDA_HOME`/`ROCM_PATH`/default prefixes); `MPIDBG_GDB` still overrides. GPU ranks get their debugger attached *before* the first `continue` (`MPIDBG_GPU_LAZY=1` opts out) so device exceptions are trapped in the kernel.
- **Device focus:** after each stop the daemon queries `cuda kernel block thread device sm warp lane` + `info cuda warps` (CUDA) or the current wave thread's `target-id` (`AMDGPU Wave a:q:d:w (x,y,z)/n`) + `$_lane`, `$exec`, `$_lane_workgroup_pos` (rocgdb) and pushes a `GpuFocusWire` upward; the coordinator shows it in stop summaries (`[CUDA dev 0 sm 2 warp 0 lane 5 · block (1,0,0) thread (5,0,0) · active lanes 0xffffffff (32/32)]`), the `gpu [focus-args]` command (focus switch per rank set, e.g. `@[1] gpu block (1,0,0) thread (5,0,0)`), and a `GPU:` line in the TUI rank bar.
- **Faults:** `CUDA_EXCEPTION_*` stops are fatal like `SIGSEGV` (rank marked faulting, `$faulting` focus) and summaries carry the exception name; rocgdb reports device memory violations as `SIGSEGV` on the wave thread.
- **Stacks:** while focused on device code, the rank's stack is the kernel's device stack (listing host threads would move cuda-gdb's focus; rocgdb exposes every wave as a thread). cuda-gdb's `kernel<<<grid,block>>>` frame names are normalized.
- cuda-gdb 12.x (MI2) emits multi-location breakpoints as the invalid `bkpt={...},{...}`; the MI parser accepts the bare tuples as `locations`.

### MPI message queues & deadlock detection
- **`mqs_*` host (daemon, Rust FFI):** `crates/mpidbg-daemon/src/msgq.rs` `dlopen()`s the plugin named by the target's `MPIR_dll_name` (Open MPI `libompi_dbg_msgq.so`, MPICH `libtvmpich.so`; override `MPIDBG_MQS_DLL`) and implements the `mpi_interface.h` callbacks as `#[repr(C)]` / `extern "C"` Rust (no separate C adapter was needed). Type sizes/field offsets come from the MPI library's DWARF (`mpidbg-unwind::dwarf_types`, `gimli`), symbols from its ELF tables plus the per-process load bias, memory from `/proc/<pid>/mem` — no GDB round trips, works on running or stopped ranks. One `mqs_image` per process (ASLR). Calls are serialized (plugins are not thread-safe).
- **`PMPI` tracker (`run --msgq`):** `shims/pmpi_tracker/msgq_tracker.c` is compiled at launch against the job's own `mpi.h` (`MPIDBG_MPICC`, CrayPE `cc`, or `mpicc`; cached in `~/.cache/mpidbg/msgq/` keyed by toolchain) and publishes in-flight ops, wait semantics (all-of/any-of), the blocking call and per-channel send/receive counters in `/dev/shm/mpidbg-msgq-<session>-<pid>` (seqlock). Wraps both C and Fortran (`_`, `_f08_`, `_f08ts_`) entry points for point-to-point, `MPI_Probe`, `MPI_Sendrecv_replace`, collectives, collective MPI-IO, one-sided RMA, persistent requests, and communicator constructors.
- **Coordinator:** unexpected messages = per-channel *sent − received* not covered by a posted receive (Open MPI's plugin does not export that queue; Cray MPICH ch4 exports none). The wait-for analysis (`mpidbg-core::deadlock`) builds AND-of-OR wait clauses per blocked rank, drops operations whose counterpart is already queued, computes the progress fixed point (correct for `MPI_ANY_SOURCE` / `MPI_Waitany`) and renders Tarjan SCCs as cycles. CLI: `mqs`, `deadlock`; offline logbook names the cycle in the hang root cause.

### Distributed array slicer
`array` (`mpidbg-coord::command_engine`) parses an `ArraySpec` (`mpidbg-core::array`), maps ranks to block coordinates (cart communicator coordinates from the tracked topology, or row-major over `grid=PxQ`), and multicasts `DownstreamCmd::ReadArray{addr_expr, bytes}`; each daemon evaluates the address (`(unsigned long)(expr)` for C, falling back to the printed `0x..` address of `&u(1,1)` / `&module::u(0,0)` for Fortran frames) and returns `MemBytes` via `-data-read-memory-bytes`. `array::stitch` places each decoded block (C or Fortran memory order, halo stripped) into the global array; `render_heatmap` (block-mean downsampling, 10-level ramp, filter highlighting), `npy_bytes` (v1.0, native dtype) and `csv_string` render/export it. The PMPI shim also interposes the Fortran entry points (`mpi_init_`, `mpi_cart_create_`, `mpi_comm_set_name_`, ...) because Fortran bindings call `PMPI_*` directly.

### rr record/replay
`mpidbg record` runs the launcher with `--rr-record DIR` rank shims that `exec rr record -o DIR/rank-<R>`; `mpidbg replay DIR` fans out one shim per trace (`OMPI_COMM_WORLD_RANK=r`), each of which picks a free port, sends `REGISTER_RR rank pid port exe` to the node daemon and `exec`s `rr replay -s <port>`. The daemon registers a replay `ManagedRank` (`rr_port`), spawns GDB (`MPIDBG_RR_GDB`) and connects with `-target-select extended-remote`; everything else (breakpoints, stops, watchpoints, stacks via GDB) is the normal GDB path. `DownstreamCmd::Reverse(kind)` maps to `-exec-{continue,next,step,finish} --reverse`. `watch -l` uses the console `watch -l` + `$bpnum` because GDB 16's MI has no location option. Teardown shuts GDB down first so rr exits and reaps its tracee.

### Watchpoints
`BreakKind::Watch{access}` rides the normal `InsertBreak` path (`BreakSpec.location` holds the expression, `-l <expr>` watches the address). The daemon plants it with `-break-watch [-r|-a]` (+ `-break-condition`), maps GDB's `watchpoint-trigger` / `read-` / `access-` / `watchpoint-scope` stops to `StopReason::WatchpointTrigger{bkpt_id (global), expr, old, new, scope_exit}`, and the coordinator turns that into a per-rank stop note shown in the stop summary.

### Communicators, Cartesian topology, RMA windows
- **Shim (`msgq_tracker.c`, shm layout v2):** `comms[]` gains a parallel `topo[]` (this rank's rank in the communicator; Cartesian dims/periods/coords, up to 4-D) and a `wins[]` table (base, size, disp_unit, name). PMPI wrappers register communicators eagerly on creation (`MPI_Comm_dup/split/split_type/create/create_group`, `MPI_Cart_create/sub`) and track `MPI_Comm_set_name` and `MPI_Win_*`. Communicator ids hash the world-rank group; the k-th communicator over the same group gets a distinct id (creation is collective, so every member agrees). Attribute copy on `MPI_Comm_dup` is disabled so a dup is a separate slot.
- **Wire:** `MsgQueueWire.comm_info` (`CommInfoWire{id,name,size,local_rank,cart}`) and `windows`.
- **Coordinator:** `mpidbg-core::topology::build_topology` rebuilds each communicator's full membership (comm rank -> world rank) and grid coordinates from the per-rank views; no group list is shipped. `PsetRegistry` holds the topology and its grammar gains `comm('name')[ranks]` and `cart[('name')][dims]`; the command engine refreshes the topology (one message-queue round trip) before evaluating any expression that mentions `comm(` or `cart`. `comms [translate ..]` lists and translates (`crates/mpidbg-coord/src/comms.rs`).
- **Scope parsing:** `@scope cmd` ends the scope at the first whitespace outside brackets/parens/quotes.
